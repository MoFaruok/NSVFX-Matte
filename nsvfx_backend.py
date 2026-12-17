#!/usr/bin/env python
"""NSVFX backend — selected-object SAM2 tracking + optional SAM3/YOLO.

Runs under an external Python (ComfyUI env) that has torch + sam3 + ultralytics.

Modes:
  preview : single-frame mask from points/box/text (for the Qt panel red overlay)
  bake    : per-frame reference masks -> SAM2 video propagation
            -> matte PNG sequence + overlay/matte MP4
  pose    : YOLO pose estimation -> skeleton PNG sequence + MP4 + keypoints JSON

Job is passed as a JSON file:
  python nsvfx_backend.py --job path/to/job.json

Progress is reported on stdout as lines starting with NSVFX_PROGRESS {json}.
The final line starts with NSVFX_RESULT {json}.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

warnings.filterwarnings("ignore")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

PACKAGE_ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".mxf", ".avi", ".mkv", ".webm"}

PROGRESS_PREFIX = "NSVFX_PROGRESS "
RESULT_PREFIX = "NSVFX_RESULT "


# --------------------------------------------------------------------------
# config / portable paths
# --------------------------------------------------------------------------

def _load_machine_config() -> Dict[str, Any]:
    try:
        data = json.loads((PACKAGE_ROOT / "machine_config.json").read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


MACHINE_CONFIG = _load_machine_config()


def _resolve_tokens(value: str) -> str:
    from nsvfx_config import resolve_path
    return resolve_path(value, PACKAGE_ROOT, MACHINE_CONFIG)


def default_sam3_video_model() -> str:
    from nsvfx_config import find_model
    if find_model("sam3_model"):
        return find_model("sam3_model")
    models_root = Path(_resolve_tokens("@MODELS@"))
    for rel in ("sam3/sam3.pt", "sam3/sam3.1_multiplex_fp16.safetensors"):
        cand = models_root / rel
        if cand.is_file():
            return str(cand)
    return str(models_root / "sam3" / "sam3.pt")


def default_sam3_image_model() -> str:
    """The multiplex safetensors build has the proven interactive (click) path."""
    models_root = Path(_resolve_tokens("@MODELS@"))
    for rel in ("sam3/sam3.1_multiplex_fp16.safetensors", "sam3/sam3.pt"):
        cand = models_root / rel
        if cand.is_file():
            return str(cand)
    return str(models_root / "sam3" / "sam3.1_multiplex_fp16.safetensors")


def default_pose_model() -> str:
    from nsvfx_config import find_model
    if find_model("pose_model"):
        return find_model("pose_model")
    models_root = Path(_resolve_tokens("@MODELS@"))
    for name in ("yolo26x-pose.pt", "yolo11x-pose.pt", "yolov8x-pose.pt"):
        cand = models_root / "ultralytics" / name
        if cand.is_file():
            return str(cand)
    return str(models_root / "ultralytics" / "yolo26x-pose.pt")


def default_detect_model() -> str:
    """Instance-seg YOLO for precise auto object detection."""
    from nsvfx_config import find_model
    if find_model("detect_model"):
        return find_model("detect_model")
    models_root = Path(_resolve_tokens("@MODELS@"))
    for name in ("yolo26x-seg.pt", "yolov8x.pt", "yolov8n.pt"):
        cand = models_root / "ultralytics" / name
        if cand.is_file():
            return str(cand)
    return str(models_root / "ultralytics" / "yolo26x-seg.pt")


# --------------------------------------------------------------------------
# logging helpers
# --------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[NSVFX] {msg}", flush=True)


def report_progress(frame: int, total: int, stage: str = "") -> None:
    payload = {"frame": int(frame), "total": int(total), "stage": stage}
    print(PROGRESS_PREFIX + json.dumps(payload), flush=True)


def emit_result(payload: Dict[str, Any]) -> None:
    print(RESULT_PREFIX + json.dumps(payload, ensure_ascii=False), flush=True)


# --------------------------------------------------------------------------
# input resolution (video file / image folder / nuke-style pattern)
# --------------------------------------------------------------------------

def _pattern_to_regex(name_pattern: str) -> Tuple[re.Pattern, int]:
    """Convert a nuke-style filename pattern (sho10_%02d.jpg / shot.####.png)."""
    pad = 4
    m = re.search(r"%0(\d)d", name_pattern)
    if m:
        pad = int(m.group(1))
        rx = re.escape(name_pattern[: m.start()]) + r"(\d{%d})" % pad + re.escape(name_pattern[m.end():])
        return re.compile(rx + "$", re.IGNORECASE), pad
    m = re.search(r"#+", name_pattern)
    if m:
        pad = len(m.group(0))
        rx = re.escape(name_pattern[: m.start()]) + r"(\d{%d})" % pad + re.escape(name_pattern[m.end():])
        return re.compile(rx + "$", re.IGNORECASE), pad
    raise ValueError(f"Cannot parse frame pattern: {name_pattern}")


def resolve_input(src: str, first: int, last: int) -> Dict[str, Any]:
    """Resolve job input into a sam3-compatible resource + ordered frame list."""
    src = str(src)
    p = Path(src)
    first = int(first)
    last = int(last) if int(last) > 0 else first

    if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(p)) if cv2 else None
        fps = cap.get(cv2.CAP_PROP_FPS) if cap else 24.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap else 0
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap else 0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap else 0
        if cap:
            cap.release()
        total = n if n > 0 else (last - first + 1)
        total = min(total, last - first + 1) if last > first else total
        frame_numbers = list(range(first, first + total))
        return {
            "kind": "video", "resource": str(p), "files": [],
            "frame_numbers": frame_numbers, "width": w, "height": h,
            "fps": float(fps) if fps and fps > 1 else 24.0, "staging_dir": None,
        }

    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise ValueError(f"No image frames found in folder: {p}")
        files = files[first - 1: last] if last >= first else files[first - 1:]
        frame_numbers = list(range(first, first + len(files)))
        w, h = _image_size(files[0])
        return {
            "kind": "folder", "resource": str(p), "files": [str(f) for f in files],
            "frame_numbers": frame_numbers, "width": w, "height": h,
            "fps": 24.0, "staging_dir": None,
        }

    if ("%0" in src and "d" in src) or "#" in src:
        rx, _pad = _pattern_to_regex(p.name)
        folder = p.parent
        if not folder.is_dir():
            raise ValueError(f"Pattern folder not found: {folder}")
        matched: List[Tuple[int, Path]] = []
        for f in folder.iterdir():
            m = rx.match(f.name)
            if m:
                matched.append((int(m.group(1)), f))
        matched.sort(key=lambda t: t[0])
        selected = [(num, f) for num, f in matched if first <= num <= last]
        if not selected:
            raise ValueError(f"No frames match pattern {src} in range {first}-{last}")
        frame_numbers = [num for num, _ in selected]
        files = [f for _, f in selected]
        w, h = _image_size(files[0])

        # If the folder holds exactly this selection, sam3 can read it directly.
        folder_images = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if len(folder_images) == len(files) and all(
            folder_images[i].name == files[i].name for i in range(len(files))
        ):
            return {
                "kind": "folder", "resource": str(folder), "files": [str(f) for f in files],
                "frame_numbers": frame_numbers, "width": w, "height": h,
                "fps": 24.0, "staging_dir": None,
            }

        # Otherwise stage hard links (fallback: copy) into a temp folder.
        staging = Path(tempfile.mkdtemp(prefix="nsvfx_frames_"))
        for i, f in enumerate(files):
            dst = staging / ("f_%06d%s" % (i + 1, f.suffix.lower()))
            try:
                os.link(str(f), str(dst))
            except Exception:
                shutil.copy2(str(f), str(dst))
        return {
            "kind": "staging", "resource": str(staging), "files": [str(f) for f in files],
            "frame_numbers": frame_numbers, "width": w, "height": h,
            "fps": 24.0, "staging_dir": str(staging),
        }

    raise ValueError(f"Unsupported input: {src}")


def _image_size(path: Path) -> Tuple[int, int]:
    if cv2 is not None:
        img = cv2.imread(str(path))
        if img is not None:
            return int(img.shape[1]), int(img.shape[0])
    from PIL import Image
    with Image.open(str(path)) as im:
        return int(im.width), int(im.height)


def read_frame_bgr(info: Dict[str, Any], index: int) -> Optional[np.ndarray]:
    if info["kind"] in ("folder", "staging"):
        files = info["files"]
        if 0 <= index < len(files):
            return cv2.imread(files[index])
        return None
    cap = cv2.VideoCapture(info["resource"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def iter_frames_bgr(info: Dict[str, Any]):
    if info["kind"] in ("folder", "staging"):
        for i, f in enumerate(info["files"]):
            img = cv2.imread(f)
            if img is not None:
                yield i, img
    else:
        cap = cv2.VideoCapture(info["resource"])
        i = 0
        while i < len(info["frame_numbers"]):
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame
            i += 1
        cap.release()


def cleanup_staging(info: Dict[str, Any]) -> None:
    staging = info.get("staging_dir")
    if staging:
        shutil.rmtree(staging, ignore_errors=True)


# --------------------------------------------------------------------------
# perflib patch (triton kernels fail on some GPUs -> force CPU paths)
# --------------------------------------------------------------------------

def _patch_sam3_perflib() -> None:
    import torch  # noqa: F401
    try:
        from sam3.perflib import connected_components as cc_mod

        _orig_cc = cc_mod.connected_components_cpu

        def _cc_cpu_forced(input_tensor):
            dev = input_tensor.device
            t = input_tensor.detach().cpu()
            if t.shape[0] == 0:  # empty detection batch — triton handled this
                z = torch.zeros_like(t)
                return z.to(dev), z.to(dev)
            # skimage on 4K masks is very slow; run CC at reduced res and
            # scale the per-pixel component counts back up.
            h, w = t.shape[-2], t.shape[-1]
            long_side = max(h, w)
            if long_side > 1024:
                import cv2 as _cv2
                scale = 1024.0 / long_side
                sw, sh = max(int(w * scale), 1), max(int(h * scale), 1)
                squeeze = (t.dim() == 4)
                bt = t[:, 0] if squeeze else t  # (B, H, W)
                labels_list, counts_list = [], []
                for b in range(bt.shape[0]):
                    small = torch.from_numpy(_cv2.resize(
                        bt[b].numpy(), (sw, sh), interpolation=_cv2.INTER_NEAREST))
                    lb, cn = _orig_cc(small.to(t.dtype).unsqueeze(0))
                    lb2 = _cv2.resize(lb[0].numpy().astype(np.int32), (w, h),
                                      interpolation=_cv2.INTER_NEAREST)
                    cn2 = _cv2.resize(cn[0].float().numpy() / (scale * scale), (w, h),
                                      interpolation=_cv2.INTER_NEAREST)
                    labels_list.append(torch.from_numpy(lb2))
                    counts_list.append(torch.from_numpy(cn2))
                labels = torch.stack(labels_list)
                counts = torch.stack(counts_list)
                if squeeze:
                    labels = labels.unsqueeze(1)
                    counts = counts.unsqueeze(1)
                return labels.to(dev), counts.to(dev)
            labels, counts = _orig_cc(t)
            return labels.to(dev), counts.to(dev)

        cc_mod.connected_components = _cc_cpu_forced
    except Exception as exc:
        log(f"perflib patch (connected_components) skipped: {exc}")

    try:
        from sam3.perflib import nms as nms_mod

        def _generic_nms_cpu_forced(ious, scores, iou_threshold=0.5):
            return nms_mod.generic_nms_cpu(ious, scores, iou_threshold)

        nms_mod.generic_nms = _generic_nms_cpu_forced
    except Exception as exc:
        log(f"perflib patch (nms) skipped: {exc}")


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


# --------------------------------------------------------------------------
# SAM2 image predictor — the reliable click/box -> mask engine
# --------------------------------------------------------------------------

_SAM2_CACHE: Dict[str, Any] = {}

SAM2_CONFIGS = {
    "sam2_hiera_large.pt": "sam2_hiera_l.yaml",
    "sam2_hiera_base_plus_tmp.pt": "sam2_hiera_b+.yaml",
    "sam2.1_hiera_large": "sam2.1_hiera_l.yaml",
    "sam2.1_hiera_base_plus": "sam2.1_hiera_b+.yaml",
}


def default_click_model() -> str:
    from nsvfx_config import find_model
    if find_model("sam2_model"):
        return find_model("sam2_model")
    models_root = Path(_resolve_tokens("@MODELS@"))
    for rel in ("sam2/sam2_hiera_large.pt", "sam2/sam2_hiera_base_plus_tmp.pt"):
        cand = models_root / rel
        if cand.is_file():
            return str(cand)
    return str(models_root / "sam2" / "sam2_hiera_large.pt")


def _sam2_config_for(checkpoint: str) -> str:
    name = Path(checkpoint).name
    if name in SAM2_CONFIGS:
        return SAM2_CONFIGS[name]
    stem = Path(checkpoint).stem
    for key, cfg in SAM2_CONFIGS.items():
        if Path(key).stem == stem:
            return cfg
    return "sam2_hiera_l.yaml"


def _get_sam2_predictor(checkpoint: str, device: str):
    key = f"sam2::{checkpoint}::{device}"
    cached = _SAM2_CACHE.get(key)
    if cached is not None:
        return cached
    _patch_sam3_perflib()
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    log(f"Loading SAM2 image model: {checkpoint}")
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        model = build_sam2(_sam2_config_for(checkpoint), checkpoint, device=device)
    predictor = SAM2ImagePredictor(model)
    _SAM2_CACHE[key] = predictor
    return predictor


def _sam2_mask(
    predictor: Any,
    rgb: np.ndarray,
    obj: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Click/box -> best mask + tight bbox via SAM2 image predictor."""
    height, width = rgb.shape[:2]
    points = obj.get("points") or []
    labels = list(obj.get("labels") or [])
    if points and not labels:
        labels = [1] * len(points)
    boxes = [list(map(float, b)) for b in (obj.get("boxes") or [])]

    point_coords = np.asarray(points, dtype=np.float32) if points else None
    point_labels = np.asarray(labels, dtype=np.int32) if labels else None
    prompt_boxes: List[Optional[np.ndarray]] = (
        [np.asarray(b, dtype=np.float32) for b in boxes] or [None]
    )

    predictor.set_image(rgb)
    seed = obj.get('_correction_seed')
    mask_hint = {}
    if seed is not None:
        size = predictor.model.sam_prompt_encoder.mask_input_size
        logits = (cv2.resize(seed.astype(np.float32), tuple(reversed(size)), interpolation=cv2.INTER_LINEAR)*2 - 1)*8
        mask_hint['mask_input'] = logits[None]
    fg = [p for p, lb in zip(points, labels) if int(lb) == 1] if point_coords is not None else []
    bg = [p for p, lb in zip(points, labels) if int(lb) != 1] if point_coords is not None else []

    # Box-only prompts: SAM2's single best mask is usually the right
    # choice — multimask ranking rewards box-filling blobs. BUT on hard
    # shots (camouflage, motion blur, low contrast) even the single best
    # mask can explode into a box-filling blob. Guard: measure how much of
    # the box the mask fills; if it nearly fills it, retry with multimask
    # and keep the best candidate that does NOT fill the box.
    box_only = bool(boxes) and not points
    multimask = not box_only

    def _fill_ratio(candidate: np.ndarray, b) -> float:
        x1, y1, x2, y2 = (int(round(float(v))) for v in b)
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, width), min(y2, height)
        box_area = max((x2 - x1) * (y2 - y1), 1)
        inter = int(candidate[y1:y2, x1:x2].sum())
        return inter / float(box_area)

    def _candidates_from(masks_np, scores_np) -> List[Tuple[float, np.ndarray]]:
        masks_array = np.asarray(masks_np)
        if masks_array.ndim == 2:
            masks_array = masks_array[None, ...]
        scores_array = np.asarray(scores_np, dtype=np.float32).reshape(-1)
        out: List[Tuple[float, np.ndarray]] = []
        for i in range(masks_array.shape[0]):
            candidate = (np.asarray(masks_array[i]) > 0).astype(np.uint8)
            if candidate.shape[:2] != (height, width):
                candidate = cv2.resize(candidate, (width, height), interpolation=cv2.INTER_NEAREST)
            conf = float(scores_array[i]) if i < len(scores_array) else 0.0
            out.append((conf, candidate))
        return out

    ranked: List[Tuple[float, np.ndarray]] = []
    for prompt_box in prompt_boxes:
        masks_np, scores_np, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=prompt_box,
            multimask_output=multimask,
            **mask_hint,
        )
        candidates = _candidates_from(masks_np, scores_np)
        if box_only and prompt_box is not None and candidates:
            fill0 = _fill_ratio(candidates[0][1], prompt_box)
            if fill0 > 0.85:
                log(f"box-only mask fills {fill0:.0%} of the box — retrying with multimask")
                retry = _candidates_from(*predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=prompt_box,
                    multimask_output=True,
                )[:2])
                non_filling = [c for c in retry if _fill_ratio(c[1], prompt_box) <= 0.85]
                if non_filling:
                    candidates = non_filling
                elif retry:
                    # every hypothesis fills the box — keep the smallest one
                    candidates = sorted(retry, key=lambda c: float(c[1].mean()))[:1]
        for conf, candidate in candidates:
            rank = _rank_candidate(candidate, fg, bg, boxes, conf)
            if rank is not None:
                ranked.append(rank)
    if not ranked:
        return None, None
    if seed is None:
        ranked.sort(key=lambda item: item[0], reverse=True)
    else:
        def continuity(item):
            score, candidate = item
            iou = np.count_nonzero(seed & candidate) / max(1, np.count_nonzero(seed | candidate))
            return iou, score
        ranked.sort(key=continuity, reverse=True)
    best = ranked[0][1]
    ys, xs = np.where(best > 0)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return best, bbox


# --------------------------------------------------------------------------
# SAM3 image model — interactive click/box path (multiplex build, fallback)
# --------------------------------------------------------------------------

_IMAGE_MODEL_CACHE: Dict[str, Any] = {}


def _get_image_processor(checkpoint: str, device: str):
    """Load SAM3 image model with instance interactivity (SAM-style clicks).

    Multiplex .safetensors checkpoints need torch.load patched to return the
    already-decoded state dict (quoted from MoFaruok backend).
    """
    key = f"image::{checkpoint}::{device}"
    cached = _IMAGE_MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    import torch
    _patch_sam3_perflib()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    orig_torch_load = torch.load
    sd = None
    if checkpoint.lower().endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(checkpoint)

        def _patched_torch_load(f, *args, **kwargs):
            fname = getattr(f, "name", str(f))
            if fname == checkpoint or fname.endswith(".safetensors"):
                return sd
            return orig_torch_load(f, *args, **kwargs)

    try:
        if sd is not None:
            torch.load = _patched_torch_load
        log(f"Loading SAM3 image model from {checkpoint}")
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            model = build_sam3_image_model(
                checkpoint_path=checkpoint,
                load_from_HF=False,
                enable_segmentation=True,
                enable_inst_interactivity=True,
                device=device,
            )
        processor = Sam3Processor(model, resolution=1008, device=device, confidence_threshold=0.3)
    finally:
        torch.load = orig_torch_load

    _IMAGE_MODEL_CACHE[key] = (model, processor)
    return model, processor


def _prep_for_model(bgr: np.ndarray) -> np.ndarray:
    """Stretch flat LOG plates to full contrast before feeding SAM.

    VFX plates (AlexaV3LogC etc.) are dark/flat; SAM was trained on normal
    contrast photos and falls apart on log images without this.
    """
    f = bgr.astype(np.float32)
    lo = np.percentile(f, 1.0)
    hi = np.percentile(f, 99.5)
    f = np.clip((f - lo) / max(hi - lo, 1e-3), 0.0, 1.0)
    f = f ** (1.0 / 1.8)  # lift log shadows
    return (f * 255.0).astype(np.uint8)


def _stage_preprocessed_frames(info: Dict[str, Any], out_dir: Path, max_side: int = 1920) -> Dict[str, Any]:
    """Write log-normalized (and optionally downscaled) frames for the SAM3 session."""
    staging = Path(tempfile.mkdtemp(prefix="nsvfx_norm_"))
    files_out: List[str] = []
    total = len(info["frame_numbers"])
    src_w, src_h = int(info["width"]), int(info["height"])
    scale = min(1.0, float(max_side) / max(src_w, src_h)) if max_side > 0 else 1.0
    log(f"Normalizing {total} frames for the model (log -> contrast"
        + (f", scale {scale:.2f}" if scale < 1.0 else "") + ")...")
    for i, frame in iter_frames_bgr(info):
        prepped = _prep_for_model(frame)
        if scale < 1.0:
            prepped = cv2.resize(prepped, (int(src_w * scale), int(src_h * scale)),
                                 interpolation=cv2.INTER_AREA)
        dst = staging / ("%06d.jpg" % (i + 1))
        cv2.imwrite(str(dst), prepped, [cv2.IMWRITE_JPEG_QUALITY, 95])
        files_out.append(str(dst))
        if (i + 1) % 10 == 0 or i + 1 == total:
            report_progress(i + 1, total, "normalize")
    new_info = dict(info)
    new_info.update({
        "kind": "staging", "resource": str(staging), "files": files_out,
        "staging_dir": str(staging),
        "width": int(src_w * scale), "height": int(src_h * scale),
    })
    return new_info


def _rank_candidate(
    mask01: np.ndarray,
    fg: Sequence[Sequence[float]],
    bg: Sequence[Sequence[float]],
    boxes: Sequence[Sequence[float]],
    confidence: float,
) -> Optional[Tuple[float, np.ndarray]]:
    """Score a candidate mask against the user's clicks/boxes.

    Distance-based (soft) matching: a positive click near the mask edge still
    counts — SAM antialiased borders can exclude the exact clicked pixel.
    """
    h, w = mask01.shape[:2]
    area = float(mask01.mean())
    if area < 1e-5 or area > 0.8:
        return None
    # Trust the model's predicted-IoU first; punish only oversized blobs.
    score = float(confidence) * 3.0
    if area > 0.4:
        score -= (area - 0.4) * 10.0
    scale = max(h, w) / 1000.0
    if fg:
        # distance from each fg point to the nearest mask pixel
        inv = (mask01 == 0).astype(np.uint8)
        dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3)  # dist to mask for outside px
        for x, y in fg:
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < w and 0 <= yi < h):
                return None
            d = 0.0 if mask01[yi, xi] > 0 else float(dist[yi, xi])
            if d > 120 * scale:
                return None  # way outside — not our object
            score += 2.0 * max(0.0, 1.0 - d / (120 * scale))
    for x, y in bg:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < w and 0 <= yi < h and mask01[yi, xi] > 0:
            score -= 3.0
    for x1, y1, x2, y2 in boxes:
        box_mask = np.zeros_like(mask01)
        box_mask[max(int(y1), 0): max(int(y2), 1), max(int(x1), 0): max(int(x2), 1)] = 1
        inter = float(np.logical_and(mask01, box_mask).sum())
        union = float(np.logical_or(mask01, box_mask).sum()) + 1e-6
        score += 2.0 * (inter / union)
    return score, mask01


def _image_model_mask(
    processor: Any,
    rgb: np.ndarray,
    obj: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Click/box -> best mask + tight bbox.

    `processor` here is a dict of engines: {"sam2": predictor, "sam3": processor}.
    SAM2 is primary (proven on log plates); SAM3 multiplex is the fallback and
    also serves text-only prompts.
    """
    if processor.get("selected_engine"):
        from nsvfx_sam import image_mask
        return image_mask(rgb, obj, processor["selected_engine"], processor["checkpoint"], processor["device"])
    has_geometry = bool(obj.get("points") or obj.get("boxes"))
    if has_geometry and processor.get("sam2") is not None:
        mask, bbox = _sam2_mask(processor["sam2"], rgb, obj)
        if mask is not None:
            return mask, bbox
        log("SAM2 click pass failed — trying SAM3 interactive fallback")
    if processor.get("sam3") is None and not processor.get("_sam3_attempted"):
        processor["_sam3_attempted"] = True
        try:
            processor["sam3"] = processor["_sam3_loader"]()
        except Exception as exc:
            log(f"SAM3 image model unavailable: {exc}")
    if processor.get("sam3") is not None:
        return _sam3_interactive_mask(processor["sam3"], rgb, obj)
    if processor.get("sam2") is None:
        raise RuntimeError("No click engine available (SAM2 and SAM3 both failed to load)")
    return None, None


def _correct_selected_mask(processor, rgb, prompt):
    """Apply only model-predicted changes associated with an artist's clicks."""
    seed = prompt['_prompt_mask']
    if processor.get('selected_engine') == 'sam3.1':
        return _correct_multiplex_mask(processor, rgb, prompt, seed)
    candidate, _ = _image_model_mask(processor, rgb, dict(prompt, _correction_seed=seed))
    if candidate is None:
        return seed
    points = prompt.get('points') or []
    labels = prompt.get('labels') or [1]*len(points)
    return _apply_clicked_changes(seed, candidate, points, labels)


def _correct_multiplex_mask(processor, rgb, prompt, seed):
    """Use the point-only multiplex head on local crops of a saved mask."""
    h, w = seed.shape
    radius = max(48, round(min(h, w) * .105))
    points = prompt.get('points') or []
    labels = prompt.get('labels') or [1] * len(points)
    clicks = [(x, y, label) for (x, y), label in zip(points, labels)
              if 0 <= round(x) < w and 0 <= round(y) < h]
    pending = [c for c in clicks if seed[round(c[1]), round(c[0])] != c[2]]
    corrected = seed.copy()
    while pending:
        x, y, _ = pending[0]
        nearby = [c for c in pending if max(abs(c[0]-x), abs(c[1]-y)) <= radius * .85]
        pending = [c for c in pending if c not in nearby]
        cx = round(sum(c[0] for c in nearby) / len(nearby))
        cy = round(sum(c[1] for c in nearby) / len(nearby))
        x0, x1 = max(0, cx-radius), min(w, cx+radius+1)
        y0, y1 = max(0, cy-radius), min(h, cy+radius+1)
        area = np.s_[y0:y1, x0:x1]
        local_seed = seed[area]
        if not local_seed.any():
            continue
        local_clicks = [(x-x0, y-y0, label) for x, y, label in clicks
                        if x0 <= round(x) < x1 and y0 <= round(y) < y1]
        if not any(label == 1 for _, _, label in local_clicks):
            _, _, _, inside = cv2.minMaxLoc(cv2.distanceTransform(local_seed, cv2.DIST_L2, 5))
            local_clicks.append((*inside, 1))
        local_points = [[x, y] for x, y, _ in local_clicks]
        local_labels = [label for _, _, label in local_clicks]
        candidate, _ = _image_model_mask(processor, rgb[area], {'points': local_points, 'labels': local_labels})
        if candidate is not None and np.any(candidate & local_seed):
            applied = _apply_clicked_changes(local_seed, candidate, local_points, local_labels)
            changed = applied != local_seed
            corrected[area][changed] = applied[changed]
    return corrected


def _apply_clicked_changes(seed, candidate, points, labels):
    h, w = seed.shape
    corrected = seed.copy()
    for label, changes in ((1, (candidate > 0) & (seed == 0)),
                           (0, (candidate == 0) & (seed > 0))):
        clicks = []
        for (x, y), value in zip(points, labels):
            x, y = int(round(x)), int(round(y))
            if value == label and 0 <= x < w and 0 <= y < h and seed[y, x] != label:
                clicks.append((x, y))
        if not clicks or not changes.any():
            continue
        _, regions = cv2.connectedComponents(changes.astype(np.uint8), connectivity=8)
        touched = set()
        for x, y in clicks:
            touched.update(np.unique(regions[max(0, y-2):y+3, max(0, x-2):x+3]).tolist())
        touched.discard(0)
        if touched:
            corrected[np.isin(regions, list(touched))] = label
    return corrected


def _sam3_interactive_mask(
    processor: Any,
    rgb: np.ndarray,
    obj: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Click/box -> best mask + tight bbox using SAM3's interactive decoder."""
    import torch
    from PIL import Image

    height, width = rgb.shape[:2]
    points = obj.get("points") or []
    labels = list(obj.get("labels") or [])
    if points and not labels:
        labels = [1] * len(points)
    fg = [p for p, lb in zip(points, labels) if int(lb) == 1]
    bg = [p for p, lb in zip(points, labels) if int(lb) != 1]
    boxes = [list(map(float, b)) for b in (obj.get("boxes") or [])]

    state = processor.set_image(Image.fromarray(rgb[..., :3]))

    has_geometry = bool(fg or boxes)
    if has_geometry and getattr(processor.model, "inst_interactive_predictor", None) is not None:
        coords = [[float(x), float(y)] for x, y in fg] + [[float(x), float(y)] for x, y in bg]
        lbs = [1] * len(fg) + [0] * len(bg)
        point_coords = np.asarray(coords, dtype=np.float32) if coords else None
        point_labels = np.asarray(lbs, dtype=np.int32) if lbs else None
        prompt_boxes: List[Optional[np.ndarray]] = (
            [np.asarray(b, dtype=np.float32) for b in boxes] or [None]
        )
        ranked: List[Tuple[float, np.ndarray]] = []
        with torch.inference_mode():
            for prompt_box in prompt_boxes:
                masks_np, scores_np, _ = processor.model.predict_inst(
                    state,
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=prompt_box,
                    multimask_output=True,
                    normalize_coords=False,
                )
                masks_array = np.asarray(masks_np)
                if masks_array.ndim == 4 and masks_array.shape[0] == 1:
                    masks_array = masks_array[0]
                if masks_array.ndim == 2:
                    masks_array = masks_array[None, ...]
                scores_array = np.asarray(scores_np, dtype=np.float32).reshape(-1)
                for i in range(masks_array.shape[0]):
                    candidate = (np.asarray(masks_array[i]) > 0).astype(np.uint8)
                    if candidate.shape[:2] != (height, width):
                        candidate = cv2.resize(candidate, (width, height), interpolation=cv2.INTER_NEAREST)
                    conf = float(scores_array[i]) if i < len(scores_array) else 0.0
                    rank = _rank_candidate(candidate, fg, bg, boxes, conf)
                    if rank is not None:
                        ranked.append(rank)
        if not ranked:
            return None, None
        ranked.sort(key=lambda item: item[0], reverse=True)
        best = ranked[0][1]
        ys, xs = np.where(best > 0)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        return best, bbox

    # Text-only fallback on the image model (grounding decoder).
    text = (obj.get("text") or "").strip()
    if not text:
        return None, None
    state = processor.set_text_prompt(text, state)
    masks = state.get("masks")
    if masks is None or masks.numel() == 0:
        return None, None
    scores = state.get("scores")
    best_idx = int(scores.argmax()) if scores is not None and scores.numel() > 0 else 0
    prob = masks[best_idx, 0].detach().float().cpu().numpy()
    best = (prob > 0.5).astype(np.uint8)
    if best.shape[:2] != (height, width):
        best = cv2.resize(best, (width, height), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(best > 0)
    if len(xs) == 0:
        return None, None
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return best, bbox


# --------------------------------------------------------------------------
# SAM3 video predictor — box/text semantic path + propagation
# --------------------------------------------------------------------------

_VIDEO_PREDICTOR_CACHE: Dict[str, Any] = {}


def _get_video_predictor(checkpoint: str, device: str):
    key = f"video::{checkpoint}::{device}"
    if key in _VIDEO_PREDICTOR_CACHE:
        return _VIDEO_PREDICTOR_CACHE[key]
    _patch_sam3_perflib()
    from sam3.model_builder import build_sam3_video_predictor

    log(f"Loading SAM3 video predictor from {checkpoint}")
    predictor = build_sam3_video_predictor(checkpoint_path=checkpoint, gpus_to_use=None)

    # Tuned defaults quoted from comfyui-easy-sam3 Sam3VideoSegmentation.
    m = predictor.model
    m.assoc_iou_thresh = 0.1
    m.det_nms_thresh = 0.1
    m.hotstart_delay = 0  # >0 buffers frames and can retroactively delete short-clip outputs
    m.hotstart_unmatch_thresh = 8
    m.hotstart_dup_thresh = 8
    m.suppress_unmatched_only_within_hotstart = True
    m.min_trk_keep_alive = -1
    m.max_trk_keep_alive = 30
    m.init_trk_keep_alive = 30
    m.suppress_overlapping_based_on_recent_occlusion_threshold = 0.7
    m.suppress_det_close_to_boundary = False
    m.fill_hole_area = 16
    m.recondition_every_nth_frame = 16
    m.masklet_confirmation_enable = False
    m.decrease_trk_keep_alive_for_empty_masklets = False
    m.image_size = 1008
    _VIDEO_PREDICTOR_CACHE[key] = predictor
    return predictor


def _norm_box_xywh(box_xyxy: Sequence[float], w: int, h: int) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    return [x1 / max(w, 1), y1 / max(h, 1),
            max(x2 - x1, 1.0) / max(w, 1), max(y2 - y1, 1.0) / max(h, 1)]


def _masks_from_outputs(outputs: Dict[str, Any]) -> Tuple[List[int], Optional[np.ndarray]]:
    obj_ids = outputs.get("out_obj_ids", None)
    masks = outputs.get("out_binary_masks", None)
    if obj_ids is None:
        obj_ids = []
    if masks is not None:
        masks = np.asarray(masks)
        if masks.ndim == 2:
            masks = masks[None, ...]
    return list(obj_ids), masks


def _pick_best_obj_id(
    masks: np.ndarray,
    obj_ids: List[int],
    ref_box_xyxy: Optional[Tuple[int, int, int, int]],
    click_points: Sequence[Sequence[float]],
) -> Optional[int]:
    """Choose which detected obj_id is the user's target on the prompt frame."""
    if not obj_ids or masks is None or masks.shape[0] == 0:
        return None
    best_id, best_score = None, -1e9
    for k, oid in enumerate(obj_ids):
        if k >= masks.shape[0]:
            break
        m = masks[k] > 0
        score = float(m.mean()) * -0.5  # prefer tighter masks slightly
        if ref_box_xyxy is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in ref_box_xyxy]
            box_mask = np.zeros_like(m)
            box_mask[max(y1, 0): max(y2, 1), max(x1, 0): max(x2, 1)] = True
            inter = float(np.logical_and(m, box_mask).sum())
            union = float(np.logical_or(m, box_mask).sum()) + 1e-6
            score += 10.0 * (inter / union)
        for x, y in click_points:
            xi, yi = int(round(x)), int(round(y))
            if 0 <= yi < m.shape[0] and 0 <= xi < m.shape[1] and m[yi, xi]:
                score += 5.0
        if score > best_score:
            best_score, best_id = score, int(oid)
    return best_id


def run_video_bake(
    info: Dict[str, Any],
    objects: List[Dict[str, Any]],
    prompt_index: int,
    checkpoint: str,
    device: str,
    score_thresh: float = 0.3,
    new_det_thresh: float = 0.35,
    norm_size: Optional[Tuple[int, int]] = None,
) -> Dict[int, Dict[int, np.ndarray]]:
    """One SAM3 video session; per object: box/text prompt -> propagation.

    `norm_size` = (width, height) of the ORIGINAL plate, used to normalize
    prompt boxes/points (which are in original pixel coordinates) when the
    model itself runs on downscaled frames.

    Returns {frame_index: {obj_id: mask uint8 HxW}} keyed by OUR obj ids.
    """
    import torch
    from nsvfx_temporal import fill_small_holes

    predictor = _get_video_predictor(checkpoint, device)
    predictor.model.score_threshold_detection = float(score_thresh)
    predictor.model.new_det_thresh = float(new_det_thresh)

    response = predictor.handle_request(
        request=dict(type="start_session", resource_path=info["resource"])
    )
    session_id = response.get("session_id")
    if session_id is None:
        raise RuntimeError("SAM3 failed to start a video session")

    w = int(info.get("width") or 0)
    h = int(info.get("height") or 0)
    norm_w, norm_h = norm_size if norm_size else (w, h)
    total = len(info["frame_numbers"])
    single_frame = total <= 1
    results: Dict[int, Dict[int, np.ndarray]] = {}

    try:
        predictor.model.to(device)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        ctx = torch.autocast("cuda", dtype=dtype) if device == "cuda" else _nullctx()
        with ctx:
            for obj_i, obj in enumerate(objects):
                our_obj_id = int(obj.get("obj_id") or (obj_i + 1))
                text = (obj.get("text") or "").strip() or None
                ref_box = obj.get("_derived_box")  # xyxy pixels from click pass
                click_points = obj.get("points") or []

                boxes = None
                box_labels = None
                if ref_box is not None:
                    boxes = [_norm_box_xywh(ref_box, norm_w, norm_h)]
                    box_labels = [1]
                elif obj.get("boxes"):
                    boxes = [_norm_box_xywh(b, norm_w, norm_h) for b in obj["boxes"]]
                    box_labels = [1] * len(boxes)

                if text is None and boxes is None:
                    log(f"Object {our_obj_id} has no prompt — skipped")
                    continue

                # Selection references are in ORIGINAL plate pixels; model
                # masks may be at reduced resolution — scale for matching.
                sx = w / max(norm_w, 1)
                sy = h / max(norm_h, 1)
                sel_box = ([ref_box[0] * sx, ref_box[1] * sy,
                            ref_box[2] * sx, ref_box[3] * sy] if ref_box is not None else None)
                sel_points = [[p[0] * sx, p[1] * sy] for p in click_points]

                resp = predictor.handle_request(
                    request=dict(
                        type="add_prompt",
                        session_id=session_id,
                        frame_index=int(prompt_index),
                        text=text,
                        bounding_boxes=boxes,
                        bounding_box_labels=box_labels,
                    )
                )
                outs = resp.get("outputs") or {}
                det_ids, det_masks = _masks_from_outputs(outs)
                log(f"Object {our_obj_id} ({obj.get('name', 'object')}): "
                    f"{len(det_ids)} match(es) on prompt frame")

                keep_all = bool(obj.get("keep_all_matches")) or (text is not None and ref_box is None and not obj.get("boxes"))

                # --- temporal IoU chain: detection ids switch between frames,
                # so track the target by overlap with the previous frame's mask.
                chain_prev: List[Optional[np.ndarray]] = [None]
                chain_last_frame: List[int] = [int(prompt_index)]

                def _chain_select(frame_idx: int, ids: List[int], masks: np.ndarray) -> Optional[np.ndarray]:
                    prev = chain_prev[0]
                    if prev is None or abs(frame_idx - chain_last_frame[0]) > 1:
                        # new propagation run (direction switch) — restart from prompt frame
                        prev = (results.get(int(prompt_index)) or {}).get(our_obj_id)
                    if prev is None:
                        # prompt frame itself: pick by box/click
                        chosen = _pick_best_obj_id(masks, ids, sel_box, sel_points)
                        if chosen is None and ids:
                            chosen = int(ids[0])
                        if chosen is None:
                            return None
                        k = list(ids).index(chosen) if chosen in ids else 0
                        return (masks[k] > 0).astype(np.uint8)
                    best_mask, best_iou = None, 0.0
                    prev_b = prev > 0
                    for k in range(min(len(ids), masks.shape[0])):
                        cand = masks[k] > 0
                        inter = float(np.logical_and(cand, prev_b).sum())
                        union = float(np.logical_or(cand, prev_b).sum()) + 1e-6
                        iou = inter / union
                        if iou > best_iou:
                            best_iou, best_mask = iou, cand
                    if best_mask is None or best_iou < 0.005:
                        return None  # occluded / lost this frame — keep chain alive
                    return best_mask.astype(np.uint8)

                def _store(frame_idx: int, ids: List[int], masks: Optional[np.ndarray]) -> None:
                    if masks is None or masks.shape[0] == 0:
                        if os.environ.get("NSVFX_DEBUG"):
                            log(f"store f{frame_idx}: EMPTY (ids={ids})")
                        return
                    slot = results.setdefault(int(frame_idx), {})
                    if keep_all:
                        for k in range(min(len(ids), masks.shape[0])):
                            mask = fill_small_holes((masks[k] > 0).astype(np.uint8))
                            if our_obj_id in slot:
                                slot[our_obj_id] = np.maximum(slot[our_obj_id], mask)
                            else:
                                slot[our_obj_id] = mask
                        chain_prev[0] = slot.get(our_obj_id)
                        chain_last_frame[0] = int(frame_idx)
                        return
                    picked = _chain_select(int(frame_idx), ids, masks)
                    if os.environ.get("NSVFX_DEBUG"):
                        log(f"store f{frame_idx}: ids={ids} picked={'yes' if picked is not None else 'NO'}"
                            f" prev={'set' if chain_prev[0] is not None else 'none'}")
                    if picked is not None:
                        slot[our_obj_id] = fill_small_holes(picked)
                        chain_prev[0] = picked
                        chain_last_frame[0] = int(frame_idx)

                _store(int(prompt_index), det_ids, det_masks)

                if not single_frame:
                    for resp in predictor.handle_stream_request(
                        request=dict(
                            type="propagate_in_video",
                            session_id=session_id,
                            propagation_direction="both",
                            start_frame_index=int(prompt_index),
                            max_frame_num_to_track=None,
                        )
                    ):
                        frame_idx = int(resp.get("frame_index", 0))
                        pouts = resp.get("outputs") or {}
                        pids, pmasks = _masks_from_outputs(pouts)
                        _store(frame_idx, pids, pmasks)
                        report_progress(
                            (obj_i * total) + frame_idx + 1,
                            total * len(objects),
                            "bake",
                        )
    finally:
        try:
            predictor.handle_request(request=dict(type="close_session", session_id=session_id))
        except Exception:
            pass
        try:
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass
    return results


def run_video_bake_sam2(
    info: Dict[str, Any],
    objects: List[Dict[str, Any]],
    prompt_index: int,
    checkpoint: str,
    device: str,
) -> Dict[int, Dict[int, np.ndarray]]:
    """SAM2 video propagation — prompt is the SAM2 image mask itself.

    Reference masks share the same object ID across annotated frames.
    Corrections guide reacquisition; identity still needs visual review.

    `info` must point to the staged (normalized, possibly downscaled) frames.
    Prompt masks arrive at ORIGINAL plate resolution and are resized to the
    model resolution here.

    Returns {frame_index: {obj_id: mask uint8 HxW at model resolution}}.
    """
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    from nsvfx_temporal import check_reference_transition, fill_small_holes

    key = f"sam2vid::{checkpoint}::{device}"
    predictor = _SAM2_CACHE.get(key)
    if predictor is None:
        _patch_sam3_perflib()
        log(f"Loading SAM2 video model: {checkpoint}")
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            predictor = build_sam2_video_predictor(_sam2_config_for(checkpoint), checkpoint, device=device)
        _SAM2_CACHE[key] = predictor

    model_w, model_h = int(info["width"]), int(info["height"])
    total = len(info["frame_numbers"])
    results: Dict[int, Dict[int, np.ndarray]] = {}

    # Long clips otherwise keep every decoded frame and tracking memory on
    # the GPU, causing OOM and an unintended fallback to a different tracker.
    state = predictor.init_state(video_path=info["resource"],
                                 offload_video_to_cpu=True,
                                 offload_state_to_cpu=True)
    try:
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        ctx = torch.autocast("cuda", dtype=dtype) if device == "cuda" else _nullctx()
        with ctx:
            anchors = {}
            for obj_i, obj in enumerate(objects):
                oid = int(obj.get("obj_id") or (obj_i + 1))
                prompts = dict(obj.get("_keyframe_masks") or {})
                if not prompts and obj.get("_prompt_mask") is not None:
                    prompts[int(prompt_index)] = obj["_prompt_mask"]
                for index, mask in sorted(prompts.items()):
                    m = (np.asarray(mask) > 0)
                    if m.shape[:2] != (model_h, model_w):
                        m = cv2.resize(m.astype(np.uint8), (model_w, model_h),
                                       interpolation=cv2.INTER_NEAREST) > 0
                    m = fill_small_holes(m.astype(np.uint8)) > 0
                    if not m.any():
                        raise ValueError(f"Object {oid}: empty selection on frame {info['frame_numbers'][index]}")
                    predictor.add_new_mask(state, int(index), oid, m)
                    anchors.setdefault(int(index), {})[oid] = m.astype(np.uint8)
                    log(f"Object {oid}: reference set on frame {info['frame_numbers'][index]}")

            # bidirectional propagation: reverse pass FIRST (frames before the
            # prompt), then forward — exactly like the SAM2 reference examples.
            # Without the reverse pass, every frame before the prompt is black.
            start_index = min(anchors) if anchors else int(prompt_index)
            for reverse in (True, False):
                for frame_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                        state, start_frame_idx=start_index, reverse=reverse):
                    slot = results.setdefault(int(frame_idx), {})
                    ml = mask_logits
                    if hasattr(ml, "detach"):
                        ml = ml.detach().float().cpu().numpy()
                    ml = np.asarray(ml)
                    if ml.ndim == 4:
                        ml = ml[:, 0]
                    for k, oid_t in enumerate(obj_ids):
                        if k >= ml.shape[0]:
                            break
                        # never overwrite a good mask with an empty one
                        m = fill_small_holes((ml[k] > 0.0).astype(np.uint8))
                        oid = int(oid_t)
                        if oid not in slot or m.any():
                            slot[oid] = m
                    check_reference_transition(info, anchors, slot, int(frame_idx), reverse)
                    report_progress(int(frame_idx) + 1, total,
                                    "track (back)" if reverse else "track")
            for index, masks in anchors.items():
                results.setdefault(index, {}).update(masks)
    finally:
        try:
            predictor.reset_state(state)
        except Exception:
            pass
        try:
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass
    return results


# --------------------------------------------------------------------------
# matte refinement (guided filter + morphology + feather)
# --------------------------------------------------------------------------

def _guided_filter(guide_gray: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    guide = guide_gray.astype(np.float32)
    srcf = src.astype(np.float32)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, (radius, radius))
    mean_p = cv2.boxFilter(srcf, cv2.CV_32F, (radius, radius))
    corr_i = cv2.boxFilter(guide * guide, cv2.CV_32F, (radius, radius))
    corr_ip = cv2.boxFilter(guide * srcf, cv2.CV_32F, (radius, radius))
    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_32F, (radius, radius))
    mean_b = cv2.boxFilter(b, cv2.CV_32F, (radius, radius))
    return mean_a * guide + mean_b


def refine_mask(mask_u8: np.ndarray, guide_bgr: Optional[np.ndarray], opts: Dict[str, Any]) -> np.ndarray:
    """mask_u8: 0/1 or 0/255 HxW. Returns float matte 0..1."""
    m = mask_u8.astype(np.float32)
    if m.max() > 1.5:
        m /= 255.0
    from nsvfx_temporal import fill_small_holes_soft
    # Close pinholes without binarizing: keep soft values from temporal blending.
    m = fill_small_holes_soft(m)

    erode_px = int(opts.get("erode", 0) or 0)
    dilate_px = int(opts.get("dilate", 0) or 0)
    blur_px = float(opts.get("blur", 0) or 0)
    use_guided = bool(opts.get("guided", True))

    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m = cv2.erode(m, k)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        m = cv2.dilate(m, k)

    if use_guided and guide_bgr is not None and guide_bgr.shape[:2] == m.shape[:2]:
        scale = 0.5 if max(m.shape) > 2000 else 1.0
        if scale != 1.0:
            small_m = cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            small_g = cv2.resize(guide_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            small_m, small_g = m, guide_bgr
        gray = cv2.cvtColor(small_g, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        radius = max(4, int(min(small_m.shape[:2]) * 0.01))
        # Original default (0.02) kept: tests showed it does not carve holes.
        # Raise guided_eps only if you want softer, less image-driven edges.
        eps = float(opts.get("guided_eps", 0.02)) ** 2
        soft = _guided_filter(gray, small_m, radius, eps=eps)
        soft = np.clip(soft, 0.0, 1.0)
        gate = cv2.dilate(small_m, np.ones((radius, radius), np.float32))
        soft = soft * np.clip(gate * 2.0, 0.0, 1.0)
        # Pixels well inside the raw mask stay fully opaque no matter what
        # the guide image looks like; only the boundary is allowed to fade.
        core = cv2.erode(small_m, np.ones((3, 3), np.float32))
        soft = np.where(core > 0, np.maximum(soft, small_m), soft)
        if scale != 1.0:
            soft = cv2.resize(soft, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR)
        m = soft

    if blur_px > 0:
        k = int(blur_px) * 2 + 1
        m = cv2.GaussianBlur(m, (k, k), 0)
    return np.clip(m, 0.0, 1.0)


def _gap_fill_and_smooth(
    results: Dict[int, Dict[int, np.ndarray]],
    total: int,
    obj_ids: List[int],
    ema_strength: float = 0.25,
    max_gap: int = 1,
    frame_info: Optional[Dict[str, Any]] = None,
    prompt_index: Optional[int] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
    protected_frames=None,
) -> Dict[int, Dict[int, np.ndarray]]:
    """Motion-aligned neighbours; never mix masks at old screen positions.

    Keep the legacy arguments for callers, but no longer interpolate long
    gaps or apply recursive EMA. Recovery is limited to one verified frame.
    Without source images there is no safe motion estimate: keep raw masks.
    """
    if frame_info is None:
        return results
    from nsvfx_temporal import stabilize_masks
    return stabilize_masks(
        results, total, obj_ids, iter_frames_bgr(frame_info),
        strength=ema_strength, frame_numbers=frame_info["frame_numbers"],
        prompt_index=prompt_index, diagnostics=diagnostics,
        protected_frames=protected_frames,
        recover_gaps=max_gap > 0,
        on_progress=lambda frame, count: report_progress(frame, count, "stabilize"),
    )


def _load_mask_png_prompt(obj: Dict[str, Any], w: int, h: int) -> bool:
    """If the object carries a precise detection mask (from YOLO-seg),
    load it as the prompt mask directly — skips the SAM2 image pass."""
    path = obj.get("mask_png")
    if not path:
        return False
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return False
    if m.ndim == 3 and m.shape[2] == 1:
        m = m[:, :, 0]  # Ultralytics' imread wrapper retains a singleton channel.
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    from nsvfx_temporal import fill_small_holes
    mask = fill_small_holes((m > 127).astype(np.uint8))
    if not mask.any():
        return False
    ys, xs = np.where(mask > 0)
    obj["_prompt_mask"] = mask
    obj["_derived_box"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    return True


# --------------------------------------------------------------------------
# writers
# --------------------------------------------------------------------------

def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_matte_png(path: Path, matte: np.ndarray) -> None:
    _ensure_dir(path.parent)
    cv2.imwrite(str(path), (np.clip(matte, 0, 1) * 255.0).astype(np.uint8))


def _mp4_writer(path: Path, w: int, h: int, fps: float):
    """Open an mp4 writer, trying several codecs. Returns None on failure."""
    _ensure_dir(path.parent)
    w, h, fps = int(w), int(h), float(fps)
    for fourcc in ("mp4v", "avc1", "H264", "X264"):
        try:
            wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
            if wr is not None and wr.isOpened():
                return wr
            if wr is not None:
                wr.release()
        except Exception:
            continue
    print("[NSVFX] WARNING: could not open mp4 writer for %s "
          "(tried mp4v/avc1/H264/X264). PNG output is unaffected." % path)
    try:
        path.unlink(missing_ok=True)
    except Exception:
        pass
    return None


def overlay_red(frame_bgr: np.ndarray, matte: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    m = np.clip(matte, 0, 1)[..., None]
    red = np.zeros_like(frame_bgr)
    red[..., 2] = 255
    out = frame_bgr.astype(np.float32) * (1 - m * alpha) + red.astype(np.float32) * (m * alpha)
    return out.astype(np.uint8)


# --------------------------------------------------------------------------
# pose engine (YOLO pose)
# --------------------------------------------------------------------------

COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]

POSE_COLORS = [
    (0, 255, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255),
    (200, 0, 255), (0, 255, 128), (255, 128, 0),
]


def _load_pose_model(path: str):
    from ultralytics import YOLO
    if not Path(path).is_file():
        raise FileNotFoundError("YOLO pose model not found. Run SETUP_NSVFX.cmd to select existing models.")
    log(f"Loading pose model: {path}")
    return YOLO(path)


def run_pose(
    info: Dict[str, Any],
    out_dir: Path,
    model_path: str,
    conf: float = 0.25,
    masks_by_frame: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Pose per frame. When masks exist, pose runs on masked crops (hard shots)."""
    model = _load_pose_model(model_path)
    pose_dir = _ensure_dir(out_dir / "pose")
    frame_numbers = info["frame_numbers"]
    w, h = int(info["width"]), int(info["height"])
    fps = float(info.get("fps") or 24.0)

    skel_mp4 = _mp4_writer(pose_dir / "NSVFX_pose_skeleton.mp4", w, h, fps)
    overlay_mp4 = _mp4_writer(pose_dir / "NSVFX_pose_overlay.mp4", w, h, fps)
    keypoints: Dict[str, Any] = {}

    total = len(frame_numbers)
    for index, frame in iter_frames_bgr(info):
        frame_num = frame_numbers[index] if index < len(frame_numbers) else index + 1
        canvas = np.zeros((h, w, 3), np.uint8)
        people: List[Dict[str, Any]] = []

        crops: List[Tuple[int, int, np.ndarray]] = []
        if masks_by_frame and index in masks_by_frame and masks_by_frame[index]:
            for oid, mask in sorted(masks_by_frame[index].items()):
                ys, xs = np.where(mask > 0)
                if len(xs) < 50:
                    continue
                pad = int(0.08 * max(w, h))
                x1 = max(int(xs.min()) - pad, 0)
                y1 = max(int(ys.min()) - pad, 0)
                x2 = min(int(xs.max()) + pad, w)
                y2 = min(int(ys.max()) + pad, h)
                crops.append((x1, y1, frame[y1:y2, x1:x2].copy()))
        else:
            crops.append((0, 0, frame))

        for x1, y1, crop in crops:
            results = model.predict(crop, conf=conf, verbose=False, device=device)
            for res in results:
                if res.keypoints is None or res.keypoints.xy is None:
                    continue
                kps = res.keypoints.xy.cpu().numpy()
                confs = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None
                boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else []
                for pi in range(kps.shape[0]):
                    pts = kps[pi].copy()
                    pts[:, 0] += x1
                    pts[:, 1] += y1
                    person_conf = confs[pi].tolist() if confs is not None else [1.0] * len(pts)
                    bbox = boxes[pi].tolist() if pi < len(boxes) else []
                    people.append({
                        "keypoints": [[float(x), float(y)] for x, y in pts],
                        "scores": [float(c) for c in person_conf],
                        "bbox": [float(v) for v in bbox],
                    })
                    color = POSE_COLORS[pi % len(POSE_COLORS)]
                    _draw_skeleton(canvas, pts, person_conf, color)
                    _draw_skeleton(frame, pts, person_conf, color)

        keypoints[str(frame_num)] = people
        cv2.imwrite(str(pose_dir / ("NSVFX_pose.%04d.png" % frame_num)), canvas)
        if skel_mp4 is not None:
            skel_mp4.write(canvas)
        if overlay_mp4 is not None:
            overlay_mp4.write(frame)
        report_progress(index + 1, total, "pose")

    if skel_mp4 is not None:
        skel_mp4.release()
    if overlay_mp4 is not None:
        overlay_mp4.release()
    kps_path = pose_dir / "NSVFX_keypoints.json"
    kps_path.write_text(json.dumps({
        "width": w, "height": h, "fps": fps,
        "model": model_path, "frames": keypoints,
    }, ensure_ascii=False), encoding="utf-8")
    return {
        "pose_dir": str(pose_dir),
        "skeleton_mp4": str(pose_dir / "NSVFX_pose_skeleton.mp4") if skel_mp4 is not None else None,
        "overlay_mp4": str(pose_dir / "NSVFX_pose_overlay.mp4") if overlay_mp4 is not None else None,
        "keypoints_json": str(kps_path),
        "people_total": sum(len(v) for v in keypoints.values()),
    }


def _draw_skeleton(canvas: np.ndarray, pts: np.ndarray, confs, color) -> None:
    thick = max(2, canvas.shape[1] // 960)
    dot = max(3, canvas.shape[1] // 640)
    for a, b in COCO_SKELETON:
        if a < len(pts) and b < len(pts):
            if confs is None or (confs[a] > 0.3 and confs[b] > 0.3):
                pa = (int(pts[a][0]), int(pts[a][1]))
                pb = (int(pts[b][0]), int(pts[b][1]))
                cv2.line(canvas, pa, pb, color, thick, cv2.LINE_AA)
    for i, p in enumerate(pts):
        if confs is None or confs[i] > 0.3:
            cv2.circle(canvas, (int(p[0]), int(p[1])), dot, (255, 255, 255), -1, cv2.LINE_AA)


# --------------------------------------------------------------------------
# job runners
# --------------------------------------------------------------------------

def _objects_from_job(job: Dict[str, Any]) -> List[Dict[str, Any]]:
    objects = job.get("objects")
    if job.get("selection_explicit") and not objects:
        raise ValueError("No objects selected. Click an object, or Ctrl+click several objects.")
    if isinstance(objects, list) and objects:
        out = []
        seen = set()
        for i, obj in enumerate(objects):
            if not obj.get("enabled", True):
                continue
            o = dict(obj)
            o.setdefault("obj_id", i + 1)
            o["obj_id"] = int(o["obj_id"])
            if o["obj_id"] <= 0 or o["obj_id"] in seen:
                raise ValueError("Each selected object must have a unique positive Object ID")
            seen.add(o["obj_id"])
            o.setdefault("name", f"object_{i + 1}")
            out.append(o)
        if not out:
            raise ValueError("No objects selected")
        return out
    return [{
        "obj_id": 1,
        "name": str(job.get("name") or "object_1"),
        "points": job.get("points") or [],
        "labels": job.get("labels") or [],
        "boxes": job.get("boxes") or [],
        "text": job.get("text") or "",
    }]


def _resolve_text_search(job, out_dir):
    """Text is an explicit new all-matches search, never silently ignored by saved picks."""
    if not job.get('text_search') or not str(job.get('text') or '').strip():
        return job, None
    out_dir = _resolve_tokens(str(out_dir))
    from nsvfx_text import merge_detections
    from nsvfx_selection import write_selection
    search = run_detect(dict(job, output_dir=str(Path(out_dir)/'_text_search')))
    detections = [det for det in search['detections'] if det.get('mask_png')]
    if not detections:
        raise ValueError('No instances matched the text search. Saved picks were not reused. Correct the prompt or select manually.')
    frame = int(job.get('prompt_frame', job.get('first', 1)))
    old = [obj for obj in job.get('objects') or [] if obj.get('keyframes') or obj.get('points') or obj.get('boxes') or obj.get('mask_png')]
    objects, bindings = merge_detections(old, detections, frame, frame, query=str(job['text']).strip())
    for obj in objects:
        if int(obj['obj_id']) in bindings.values():
            obj['search_query'] = str(job['text']).strip()
    resolved = dict(job, objects=objects, text_search=False)
    if str(job.get('mode') or 'bake') == 'bake':
        write_selection(out_dir, objects, frame)
    return resolved, {'query': job['text'], 'matched_instances': len(detections),
                      'object_ids': list(bindings.values()), 'engine': search.get('detect_engine', 'YOLO')}


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^\w\-]+", "_", str(name).strip())
    return cleaned or "object"


def _prepare_keyframe_masks(job, info, objects, prompt_index, device):
    """Resolve artist annotations on their own frames, preserving object IDs."""
    numbers = info["frame_numbers"]
    engines = None
    for obj in objects:
        prompts = {}
        if obj.get("points") or obj.get("boxes") or obj.get("mask_png"):
            prompts[int(obj.get("prompt_frame", numbers[prompt_index]))] = obj
        for keyframe in obj.get("keyframes") or []:
            number = int(keyframe["frame"])
            if number in prompts:
                raise ValueError(f"Duplicate reference for object {obj['obj_id']} on frame {number}")
            prompts[number] = keyframe
        masks = {}
        for number, prompt in sorted(prompts.items()):
            if number not in numbers:
                raise ValueError(f"Reference frame {number} is outside the selected input range")
            index = numbers.index(number)
            selection = dict(prompt)
            if selection.get("mask_png") and not selection.get('sam_refine'):
                if not _load_mask_png_prompt(selection, info["width"], info["height"]):
                    raise ValueError(f"Missing or empty selection mask on frame {number}: {selection['mask_png']}")
                mask = selection["_prompt_mask"]
                if selection.get('points'):
                    frame = read_frame_bgr(info, index)
                    if frame is None:
                        raise ValueError(f"Cannot read correction frame {number}")
                    if engines is None:
                        engines = _get_click_engines(job, device)
                    mask = _correct_selected_mask(engines, cv2.cvtColor(_prep_for_model(frame), cv2.COLOR_BGR2RGB), selection)
            else:
                if selection.get('sam_refine') and selection.get('mask_png'):
                    selection = _sam_prompt_from_detection(selection, info['width'], info['height'])
                if not (selection.get("points") or selection.get("boxes")):
                    raise ValueError(f"Add a point or box for the correction on frame {number}")
                frame = read_frame_bgr(info, index)
                if frame is None:
                    raise ValueError(f"Cannot read correction frame {number}")
                if engines is None:
                    engines = _get_click_engines(job, device)
                mask, _ = _image_model_mask(engines, cv2.cvtColor(_prep_for_model(frame), cv2.COLOR_BGR2RGB), selection)
                if prompt.get('sam_refine') and prompt.get('detection_label') == 'person' and mask is not None:
                    mask = _clean_person_reference(mask, selection)
                    _validate_reference_points(mask, prompt, obj.get('name') or obj['obj_id'], number)
                    mask = _restore_detection_interior(mask, prompt, info['width'], info['height'])
            if mask is None or not np.any(mask):
                raise ValueError(f"No target mask on frame {number}; correct the selection before baking")
            _validate_reference_points(mask, prompt, obj.get('name') or obj['obj_id'], number)
            masks[index] = mask.astype(np.uint8)
        if masks:
            obj["_keyframe_masks"] = masks
            obj["_prompt_mask"] = masks[min(masks, key=lambda i: abs(i - prompt_index))]
    return objects


def _validate_reference_points(mask, prompt, name, frame, strict=True):
    """Reject ignored artist foreground clicks before expensive propagation."""
    points = prompt.get('points') or []
    labels = prompt.get('labels') or [1]*len(points)
    if len(labels) != len(points):
        raise ValueError(f'{name}: every point needs a foreground/background label')
    binary = np.asarray(mask) > .5
    h, w = binary.shape
    missed = []
    for (x, y), label in zip(points, labels):
        if int(label) != 1:
            continue
        if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < w and 0 <= y < h):
            raise ValueError(f'{name}: foreground point outside frame {frame}')
        ix, iy = int(round(x)), int(round(y))
        # A two-pixel tolerance allows rounding at an antialiased boundary.
        if not binary[max(0, iy-2):min(h, iy+3), max(0, ix-2):min(w, ix+3)].any():
            missed.append((ix, iy))
    if missed and strict:
        positions = ', '.join(f'({x}, {y})' for x, y in missed[:4])
        if len(missed) > 4:
            positions += ', …'
        raise ValueError(f'{name}, frame {frame}: SAM ignored {len(missed)} foreground point(s) at {positions}. '
                         'Bake stopped before tracking. Preview and correct this object first; '
                         'keep each person as a separate object.')
    return len(missed)


def _restore_detection_interior(mask, prompt, width, height):
    """Use agreed detector interior as a limited core prior, never edge growth.

    This cannot reconstruct missing anatomy. It only restores nearby small
    omissions deep inside an already selected YOLO instance, with artist
    negative clicks taking precedence. Large model disagreements stay visible.
    """
    seed = dict(prompt)
    if not _load_mask_png_prompt(seed, width, height):
        return mask
    core = np.asarray(mask) > .5
    prior = seed['_prompt_mask'].astype(np.uint8)
    if np.count_nonzero(core & (prior > 0)) < .7*np.count_nonzero(prior):
        return mask
    margin = max(3., .003*min(width, height))
    deep = cv2.distanceTransform(prior, cv2.DIST_L2, 3) > margin
    near = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 3) < .02*min(width, height)
    repair = (deep & near & ~core).astype(np.uint8)
    for (x, y), label in zip(prompt.get('points') or [], prompt.get('labels') or []):
        if int(label) == 0:
            cv2.circle(repair, (int(round(x)), int(round(y))), max(6, int(2*margin)), 0, -1)
    added = int(repair.sum())
    if added > .05*max(1, np.count_nonzero(core)):
        log('Detection core prior skipped: model disagreement exceeds 5%; review this object')
        return mask
    if added:
        log(f'Detection core prior: restored {added} interior pixels; SAM edges retained')
    return (core | (repair > 0)).astype(np.uint8)


def _sam_prompt_from_detection(obj, width, height):
    """YOLO proposes identity; selected SAM resolves the complete visible object.

    Person proposals get a broader context window to avoid permanently
    cutting off low-contrast trousers at a too-short detector box. This never
    paints in hidden anatomy; image evidence and user points decide the mask.
    """
    seed = dict(obj)
    if not _load_mask_png_prompt(seed, width, height):
        raise ValueError('Missing YOLO seed mask; scan the current frame again')
    mask = seed['_prompt_mask']
    x1, y1, x2, y2 = [float(v) for v in (obj.get('detection_box') or seed['_derived_box'])]
    bw, bh = x2-x1, y2-y1
    person = str(obj.get('detection_label') or '').lower() == 'person'
    box = [max(0, x1-.10*bw), max(0, y1-.06*bh), min(width, x2+.10*bw),
           min(height, y2 + (.42 if person else .10)*bh)]
    points = [list(p) for p in (obj.get('points') or [])]
    labels = list(obj.get('labels') or [1]*len(points))
    def safe_auto_negative(point):
        xx, yy = point
        # Overlapping/partial detections are not reliable negative evidence
        # inside the selected detector box (they can be this person's face).
        if x1 <= xx <= x2 and y1 <= yy <= y2:
            return False
        if mask[min(height-1, max(0, int(yy))), min(width-1, max(0, int(xx)))]:
            return False
        return not any(lb == 1 and np.linalg.norm(np.asarray(p)-point) < .015*max(width, height)
                       for p, lb in zip(points, labels))
    distance = cv2.distanceTransform(mask.astype('uint8'), cv2.DIST_L2, 3)
    # Sample interior evidence from top/middle/bottom, independent of aspect.
    for lo, hi in ((.08, .32), (.32, .64), (.64, .96)):
        a, b = max(0, int(y1+bh*lo)), min(height, int(y1+bh*hi)+1)
        band = distance[a:b]
        if band.size and band.max() > 0:
            yy, xx = np.unravel_index(band.argmax(), band.shape)
            point = [float(xx), float(yy+a)]
            if all(label != 0 or np.linalg.norm(np.asarray(point)-np.asarray(p)) > .015*max(width, height)
                   for p, label in zip(points, labels)):
                points.append(point)
                labels.append(1)
    # A competing person's head is more informative than only their box centre.
    for path in obj.get('exclude_masks') or []:
        other = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if other is not None and other.ndim == 3:
            other = other[:, :, 0] if other.shape[2] == 1 else cv2.cvtColor(other, cv2.COLOR_BGR2GRAY)
        if other is None or other.shape != (height, width):
            continue
        ys, xs = np.where(other > 127)
        if not len(xs):
            continue
        top, bottom = int(ys.min()), int(ys.max())+1
        end = min(height, top+max(1, int((bottom-top)*.25)))
        band = cv2.distanceTransform((other[top:end] > 127).astype('uint8'), cv2.DIST_L2, 3)
        if not band.size or band.max() <= 0:
            continue
        yy, xx = np.unravel_index(band.argmax(), band.shape)
        point = [float(xx), float(yy+top)]
        if box[0] < point[0] < box[2] and box[1] < point[1] < box[3]:
            if safe_auto_negative(point):
                points.append(point)
                labels.append(0)
    for other in obj.get('exclude_boxes') or []:
        xx, yy = (other[0]+other[2])/2, (other[1]+other[3])/2
        if box[0] < xx < box[2] and box[1] < yy < box[3] and safe_auto_negative([xx, yy]):
            points.append([xx, yy])
            labels.append(0)
        if len(points) >= 12:
            break
    return {'points': points, 'labels': labels, 'boxes': [box]}


def _clean_person_reference(mask, prompt):
    """Remove remote tiny islands, while preserving explicit positive references."""
    binary = (np.asarray(mask) > .5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 2:
        return binary
    main = 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    keep = {main}
    for point, label in zip(prompt.get('points') or [], prompt.get('labels') or []):
        x, y = map(lambda v: int(round(v)), point)
        if label == 1 and 0 <= x < binary.shape[1] and 0 <= y < binary.shape[0] and labels[y, x]:
            keep.add(int(labels[y, x]))
    distance = cv2.distanceTransform((labels != main).astype(np.uint8), cv2.DIST_L2, 3)
    threshold = .015*max(binary.shape)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= .08*stats[main, cv2.CC_STAT_AREA] or float(distance[labels == index].min()) <= threshold:
            keep.add(index)
    cleaned = np.isin(labels, list(keep)).astype(np.uint8)
    removed = int(binary.sum()-cleaned.sum())
    if removed:
        log(f'Person reference: removed {removed} pixels in remote unanchored islands')
    return cleaned


def _load_prompt_frame_bgr(job: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any], int]:
    """Resolve input and read the prompt frame. Returns (bgr, info, prompt_index)."""
    src = str(job["input"])
    first = int(job.get("first", 1))
    last = int(job.get("last", 0))
    prompt_frame = int(job.get("prompt_frame", first))

    p = Path(src)
    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"Cannot read frame: {p}")
        h, w = img.shape[:2]
        info = {
            "kind": "folder", "resource": str(p.parent), "files": [str(p)],
            "frame_numbers": [first], "width": w, "height": h,
            "fps": 24.0, "staging_dir": None,
        }
        return img, info, 0

    info = resolve_input(src, first, last if last > 0 else first)
    frame_numbers = info["frame_numbers"]
    if prompt_frame not in frame_numbers:
        prompt_frame = frame_numbers[0]
    prompt_index = frame_numbers.index(prompt_frame)
    img = read_frame_bgr(info, prompt_index)
    if img is None:
        raise ValueError(f"Cannot read prompt frame {prompt_frame}")
    return img, info, prompt_index


def _get_click_engines(job: Dict[str, Any], device: str) -> Dict[str, Any]:
    """Load SAM2 first. Only load the much larger SAM3 image fallback if used."""
    if job.get("sam_engine"):
        from nsvfx_sam import selection, activate_source
        engine, checkpoint = selection(job)
        if engine != "sam2":
            activate_source()
            _patch_sam3_perflib()
            return {"selected_engine": engine, "checkpoint": checkpoint, "device": device}
        # Explicit selection forbids a silent fallback to another SAM family.
        return {"sam2": _get_sam2_predictor(checkpoint, device), "sam3": None, "_sam3_attempted": True}
    engines: Dict[str, Any] = {}
    try:
        engines["sam2"] = _get_sam2_predictor(
            str(job.get("sam2_model") or default_click_model()), device)
    except Exception as exc:
        log(f"SAM2 unavailable: {exc}")
        engines["sam2"] = None
    def load_sam3():
        _model, proc = _get_image_processor(
            str(job.get("sam3_image_model") or default_sam3_image_model()), device)
        return proc
    engines["sam3"] = None
    engines["_sam3_loader"] = load_sam3
    return engines


def run_preview(job: Dict[str, Any]) -> Dict[str, Any]:
    job, text_search = _resolve_text_search(dict(job, mode='preview'), job.get('output_dir') or '@CACHE@/preview')
    sam_info = _selected_sam_info(job)
    img, info, prompt_index = _load_prompt_frame_bgr(job)
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(_prep_for_model(img), cv2.COLOR_BGR2RGB)

    objects = _objects_from_job(job)
    device = str(job.get("device") or "cuda")
    # lazy: only load the SAM2/SAM3 image models when an object actually
    # needs click/box prompting (YOLO-seg mask prompts skip them entirely)
    processor = None

    refine_opts = job.get("refine") or {}
    do_refine = bool(refine_opts.get("enabled"))

    out_dir = _ensure_dir(Path(_resolve_tokens(str(job.get("output_dir") or "@CACHE@/preview"))))
    merged = np.zeros((h, w), np.float32)
    per_object: Dict[str, Any] = {}
    correction_warnings = []
    obj_index = 0
    for obj in objects:
        obj_index += 1
        if obj.get('keyframes'):
            from nsvfx_selection import references
            number = int(job.get('prompt_frame', job.get('first', 1)))
            ref = references(obj, number).get(number)
            if ref is None:
                raise ValueError(f'Add a reference for {obj["name"]} on frame {number}')
            obj = dict(obj, **ref)
        source = 'provided mask'
        if obj.get('sam_refine') and obj.get('mask_png'):
            if processor is None:
                processor = _get_click_engines(job, device)
            mask, bbox = _image_model_mask(processor, rgb, _sam_prompt_from_detection(obj, w, h))
            if obj.get('detection_label') == 'person' and mask is not None:
                mask = _clean_person_reference(mask, _sam_prompt_from_detection(obj, w, h))
                _validate_reference_points(mask, obj, obj.get('name') or obj.get('obj_id'), int(job.get('prompt_frame', 1)))
                mask = _restore_detection_interior(mask, obj, w, h)
            source = 'selected SAM refined YOLO seed'
        elif _load_mask_png_prompt(obj, w, h):
            mask, bbox = obj["_prompt_mask"], tuple(obj["_derived_box"])
            if obj.get('points'):
                if processor is None:
                    processor = _get_click_engines(job, device)
                mask = _correct_selected_mask(processor, rgb, obj)
                source = 'saved mask with local click correction'
                missed = _validate_reference_points(mask, obj, obj.get('name') or obj_index,
                                                    int(job.get('prompt_frame', 1)), strict=False)
                if missed:
                    correction_warnings.append(f"{obj.get('name') or obj_index}: {missed} positive clicks still outside the mask")
        else:
            if processor is None:
                processor = _get_click_engines(job, device)
            mask, bbox = _image_model_mask(processor, rgb, obj)
            source = 'selected SAM point/box'
        if mask is None:
            log(f"Preview: no mask for object {obj.get('name')}")
            continue
        matte = refine_mask(mask, img, refine_opts) if do_refine else mask.astype(np.float32)
        merged = np.maximum(merged, matte)
        name = _safe_name(obj.get("name") or f"object_{obj_index}")
        object_mask = out_dir / f"preview_{name}_{int(obj.get('obj_id') or obj_index)}.png"
        write_matte_png(object_mask, matte)
        per_object[str(obj.get("obj_id") or obj_index)] = {
            "name": name, "bbox": list(bbox) if bbox else None,
            "mask_png": str(object_mask),
            'source': source,
            "coverage_pct": round(float(np.mean(matte > 0.5)) * 100.0, 2),
        }

    if not per_object:
        raise ValueError("The selected SAM model returned no target mask. Correct the point or box and preview again.")
    mask_png = out_dir / "preview_mask.png"
    overlay_png = out_dir / "preview_overlay.png"
    write_matte_png(mask_png, merged)
    cv2.imwrite(str(overlay_png), overlay_red(img, merged))
    return {
        "ok": True, "mode": "preview",
        'text_search': text_search, 'selection_objects': job.get('objects') if text_search else None,
        "mask_png": str(mask_png), "overlay_png": str(overlay_png),
        "width": w, "height": h,
        "coverage_pct": round(float(np.mean(merged > 0.5)) * 100.0, 2),
        "objects": per_object,
        "correction_warnings": correction_warnings,
        "sam": sam_info,
    }


def _selected_sam_info(job):
    if not job.get("sam_engine"):
        return {"engine": "legacy automatic", "checkpoint": ""}
    from nsvfx_sam import selection
    engine, checkpoint = selection(job)
    return {"engine": engine, "checkpoint": checkpoint}


def run_bake(job: Dict[str, Any]) -> Dict[str, Any]:
    job, text_search = _resolve_text_search(dict(job, mode='bake'), job.get('output_dir') or '@CACHE@/bake')
    sam_info = _selected_sam_info(job)
    from nsvfx_assist import preflight as assist_preflight
    assist_preflight(job)
    crypto_enabled = (bool(job['export_exr']) and not bool(job.get('refined_crypto_requested'))
                      if 'export_exr' in job else bool(job.get('cryptomatte', False)))
    if crypto_enabled:
        import OpenEXR  # Preflight before allocating GPU models or rendering.
    from nsvfx_instances import catalog, write_crypto_exr, colored_overlay, LAYER
    img, info, prompt_index = _load_prompt_frame_bgr(job)
    frame_numbers = info["frame_numbers"]
    total = len(frame_numbers)
    w, h = int(info["width"]), int(info["height"])
    fps = float(job.get('fps') or info.get("fps") or 24.0)
    rgb = cv2.cvtColor(_prep_for_model(img), cv2.COLOR_BGR2RGB)
    prompt_frame = frame_numbers[prompt_index]

    out_dir = _ensure_dir(Path(_resolve_tokens(str(job.get("output_dir") or "@CACHE@/bake"))))
    objects = _objects_from_job(job)
    crypto_objects = catalog(objects)
    device = str(job.get("device") or "cuda")

    log(f"Bake: {total} frame(s) ({frame_numbers[0]}-{frame_numbers[-1]}), "
        f"{len(objects)} object(s), prompt on frame {prompt_frame}")

    # --- pass 1: resolve all references before allocating the video model.
    processor = None
    _prepare_keyframe_masks(job, info, objects, prompt_index, device)

    # --- pass 2: video propagation (on log-normalized frames when enabled)
    t0 = time.time()
    single_frame = total <= 1
    model_info = info
    if not single_frame:
        # The prompt masks are ready; release image models before allocating
        # the video predictor. Do not accumulate both models in 16GB VRAM.
        processor = None
        _IMAGE_MODEL_CACHE.clear()
        for key in list(_SAM2_CACHE):
            if key.startswith("sam2::"):
                del _SAM2_CACHE[key]
        import torch
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    if not single_frame and bool(job.get("normalize_log", True)):
        model_info = _stage_preprocessed_frames(
            info, out_dir, max_side=int(job.get("model_max_side", 1920)))
    if single_frame:
        results: Dict[int, Dict[int, np.ndarray]] = {prompt_index: {}}
        for i, obj in enumerate(objects):
            oid = int(obj.get("obj_id") or (i + 1))
            mask = (obj.get("_keyframe_masks") or {}).get(prompt_index)
            if mask is None:
                if processor is None:
                    processor = _get_click_engines(job, device)
                mask, _bbox = _image_model_mask(processor, rgb, obj)
            if mask is not None:
                results[prompt_index][oid] = mask.astype(np.uint8)
    elif job.get("sam_engine"):
        from nsvfx_sam import selection, activate_source, track_masks
        engine, checkpoint = selection(job)
        log(f"Selected engine: {engine}; checkpoint: {checkpoint}")
        try:
            if engine == "sam2":
                results = run_video_bake_sam2(model_info, objects, prompt_index, checkpoint, device)
            else:
                activate_source()
                _patch_sam3_perflib()
                results = track_masks(model_info, objects, prompt_index, engine, checkpoint, device, report_progress)
        except Exception:
            cleanup_staging(model_info)
            if model_info is not info:
                cleanup_staging(info)
            raise
    else:
        # Click-prompted objects track with SAM2 video (stable, no id switch).
        # Text-only objects still need SAM3 (concept detection).
        sam2_objects = [o for o in objects if o.get("_prompt_mask") is not None]
        sam3_objects = [o for o in objects if o.get("_prompt_mask") is None]
        results = {}
        if sam2_objects:
            try:
                results = run_video_bake_sam2(
                    model_info, sam2_objects, prompt_index,
                    checkpoint=str(job.get("sam2_model") or default_click_model()),
                    device=device,
                )
            except Exception as exc:
                raise RuntimeError(f"Selected-object tracking failed: {exc}. Selection was preserved; check the model/device and retry.") from exc
        if sam3_objects:
            sam3_res = run_video_bake(
                model_info, sam3_objects, prompt_index,
                checkpoint=str(job.get("sam3_video_model") or default_sam3_video_model()),
                device=device,
                score_thresh=float(job.get("score_threshold", 0.3)),
                new_det_thresh=float(job.get("new_det_thresh", 0.35)),
                norm_size=(w, h),
            )
            for f_idx, slot in sam3_res.items():
                results.setdefault(f_idx, {}).update(slot)
    log(f"Segmentation done in {time.time() - t0:.1f}s")

    # --- pass 3: temporal post-pass + refine + write
    refine_opts = job.get("refine") or {}
    do_refine = bool(refine_opts.get("enabled"))
    temporal_opts = job.get("temporal") or {}
    do_temporal = bool(temporal_opts.get("enabled", True)) and not single_frame
    t_strength = min(max(float(temporal_opts.get("strength", 0.25)), 0.0), 0.9)
    write_mp4 = bool(job.get("write_mp4", True))

    from nsvfx_temporal import tracking_health
    all_oids = sorted({int(o["obj_id"]) for o in objects})
    tracking = tracking_health(results, frame_numbers, all_oids)
    protected = {int(o["obj_id"]): set((o.get("_keyframe_masks") or {}).keys()) for o in objects}
    tracking["reference_frames"] = {str(oid): [frame_numbers[i] for i in sorted(indices)] for oid, indices in protected.items()}
    tracking["limitations"] = "Missing masks, area jumps and motion-aligned disagreement are review hints, not proof of identity or matte quality. Review occlusions, face/body omissions and ID changes visually."
    if do_temporal:
        results = _gap_fill_and_smooth(
            results, total, all_oids, ema_strength=t_strength,
            frame_info=model_info, prompt_index=prompt_index, diagnostics=tracking,
            protected_frames=protected)
        log("Temporal post-pass: motion-aligned smoothing (no recursive lag)")
    if tracking["review_count"]:
        log(f"Tracking: {tracking['review_count']} frame(s) need review; "
            f"{len(tracking['recovered_frames'])} isolated object-frame dropouts recovered")

    from nsvfx_assist import settings as assist_settings, run_assist
    assist = {"enabled": False, "tracker": "Off"}
    if assist_settings(job)['tracker'] != 'Off' and not single_frame:
        # SAM is finished; free model weights before the optional YOLO pass.
        # Its detections never replace any of the CPU SAM masks in results.
        import gc
        import torch
        import nsvfx_sam
        _IMAGE_MODEL_CACHE.clear()
        _SAM2_CACHE.clear()
        _VIDEO_PREDICTOR_CACHE.clear()
        nsvfx_sam._TRACKERS.clear()
        gc.collect()
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
        assist_job = dict(job, _assist_width=w, _assist_height=h)
        try:
            assist = run_assist(assist_job, model_info, objects, results, out_dir,
                                read_frame_bgr, iter_frames_bgr, report_progress)
        except Exception as exc:
            assist = {'enabled': False, 'tracker': assist_settings(job)['tracker'], 'error': str(exc)}
            log(f'YOLO assist failed; SAM matte output is preserved: {exc}')
        tracking['sam_review_frames'] = list(tracking['review_frames'])
        tracking['review_frames'] = sorted(set(tracking['review_frames']) | set(assist.get('review_frames', [])))
        tracking['review_count'] = len(tracking['review_frames'])
    elif assist_settings(job)['tracker'] != 'Off':
        assist = {'enabled': False, 'tracker': assist_settings(job)['tracker'],
                  'reason': 'YOLO tracking review needs at least two frames'}

    matte_dir = _ensure_dir(out_dir / "matte")
    prev_dir = _ensure_dir(out_dir / "preview")
    names = {int(o["obj_id"]): _safe_name(o.get("name")) for o in objects}
    for oid, name in list(names.items()):
        if sum(_safe_name(o.get("name")) == name for o in objects) > 1:
            names[oid] = f"{name}_id{oid}"
    per_obj_dir = {oid: _ensure_dir(matte_dir / names[oid]) for oid in names}
    crypto_dir = out_dir / "cryptomatte"
    overlap_pixels = 0

    overlay_mp4 = _mp4_writer(prev_dir / "NSVFX_overlay.mp4", w, h, fps) if write_mp4 else None
    matte_mp4 = _mp4_writer(prev_dir / "NSVFX_matte.mp4", w, h, fps) if write_mp4 else None

    masks_cache: Dict[int, Dict[int, np.ndarray]] = {}
    for index in range(total):
        frame_num = frame_numbers[index]
        slot = results.get(index, {})
        frame = read_frame_bgr(info, index)
        guide = _prep_for_model(frame) if (do_refine and frame is not None) else frame

        merged = np.zeros((h, w), np.float32)
        refined_slot: Dict[int, np.ndarray] = {}
        for oid, mask in slot.items():
            is_float = mask.dtype != np.uint8
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask, (w, h),
                                  interpolation=cv2.INTER_LINEAR if is_float else cv2.INTER_NEAREST)
            matte = refine_mask(mask, guide, refine_opts) if do_refine else mask.astype(np.float32)
            refined_slot[oid] = matte
            merged = np.maximum(merged, matte)
            obj_path = per_obj_dir.get(oid)
            if obj_path is not None:
                write_matte_png(obj_path / ("NSVFX_%s.%04d.png" % (names[oid], frame_num)), matte)

        write_matte_png(matte_dir / ("NSVFX_matte.%04d.png" % frame_num), merged)
        if crypto_enabled:
            stats = write_crypto_exr(crypto_dir / f"NSVFX_crypto.{frame_num:04d}.exr",
                                     refined_slot, crypto_objects, w, h)
            overlap_pixels += stats["overlap_pixels"]
        if overlay_mp4 is not None and frame is not None:
            overlay_mp4.write(colored_overlay(frame, refined_slot))
        if matte_mp4 is not None:
            matte_mp4.write(np.repeat((merged * 255).astype(np.uint8)[..., None], 3, axis=2))
        if job.get("pose"):
            masks_cache[index] = refined_slot
        report_progress(index + 1, total, "write")

    if overlay_mp4 is not None:
        overlay_mp4.release()
    if matte_mp4 is not None:
        matte_mp4.release()

    outputs: Dict[str, Any] = {
        "ok": True, "mode": "bake",
        "matte_dir": str(matte_dir),
        "matte_pattern": str(matte_dir / "NSVFX_matte.####.png"),
        "first": frame_numbers[0], "last": frame_numbers[-1],
        "width": w, "height": h, "fps": fps,
        "objects": {str(oid): {
            "name": names[oid],
            "pattern": str(per_obj_dir[oid] / ("NSVFX_%s.####.png" % names[oid])),
        } for oid in names},
        "seconds": round(time.time() - t0, 1),
        "tracking": tracking,
        "sam": sam_info,
        "tracking_assist": assist,
        'text_search': text_search,
        'instance_catalog': {str(k): {n: v for n, v in entry.items() if n != 'value'}
                             for k, entry in crypto_objects.items()},
    }
    if 'export_exr' in job:
        outputs['export_request'] = {'enabled': bool(job['export_exr']),
                                     'refined': bool(job.get('refined_crypto_requested'))}
    if write_mp4:
        outputs["overlay_mp4"] = str(prev_dir / "NSVFX_overlay.mp4")
        outputs["matte_mp4"] = str(prev_dir / "NSVFX_matte.mp4")
    if crypto_enabled:
        outputs["cryptomatte"] = {
            "pattern": str(crypto_dir / "NSVFX_crypto.####.exr"), "layer": LAYER,
            "objects": {str(k): {n: v for n, v in entry.items() if n != "value"}
                        for k, entry in crypto_objects.items()},
            "overlap_pixels": overlap_pixels,
            "coverage": "Visible AI masks; overlapping predictions normalized; not physical depth/transparency",
            "edges": "Tracking masks. Use the live Nuke Edge Refine after Cryptomatte selection for final alpha.",
        }

    if job.get("pose"):
        pose_opts = job["pose"] if isinstance(job["pose"], dict) else {}
        pose_out = run_pose(
            info, out_dir,
            model_path=str(pose_opts.get("model") or default_pose_model()),
            conf=float(pose_opts.get("conf", 0.25)),
            masks_by_frame=masks_cache,
            device=device,
        )
        outputs["pose"] = pose_out

    cleanup_staging(info)
    if model_info is not info:
        cleanup_staging(model_info)
    (out_dir / "nsvfx_report.json").write_text(
        json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    return outputs


def run_pose_job(job: Dict[str, Any]) -> Dict[str, Any]:
    first = int(job.get("first", 1))
    last = int(job.get("last", 0))
    info = resolve_input(str(job["input"]), first, last if last > 0 else first)
    out_dir = _ensure_dir(Path(_resolve_tokens(str(job.get("output_dir") or "@CACHE@/pose"))))
    pose_opts = job.get("pose") if isinstance(job.get("pose"), dict) else {}
    out = run_pose(
        info, out_dir,
        model_path=str((pose_opts or {}).get("model") or default_pose_model()),
        conf=float((pose_opts or {}).get("conf", 0.25)),
        masks_by_frame=None,
        device=str(job.get("device") or "cuda"),
    )
    cleanup_staging(info)
    out.update({"ok": True, "mode": "pose", "first": info["frame_numbers"][0],
                "last": info["frame_numbers"][-1]})
    return out


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def _is_low_conf_vest_duplicate(item, vests):
    if item['label'] != 'holster' or item['conf'] >= .35:
        return False
    mask = item['mask']
    area = np.count_nonzero(mask)
    for layer in vests:
        overlap = np.count_nonzero(mask & layer)
        if overlap >= .90 * area and overlap >= .65 * np.count_nonzero(mask | layer):
            return True
    return False


def _repair_tactical_person_masks(instances, contextual_people, vests):
    """Restore gear confirmed by both prompts while preserving existing IDs."""
    people = [item for item in instances if item['label'] == 'person']
    if not people or not contextual_people or not vests:
        return
    masks = [item['mask'] for item in people]
    vest = np.logical_or.reduce(vests)
    scores = np.array([
        [np.count_nonzero(mask & candidate) / np.count_nonzero(mask | candidate)
         for candidate in contextual_people]
        for mask in masks
    ])

    occupied = np.zeros_like(vest)
    vest_duplicates = []
    for item in instances:
        if _is_low_conf_vest_duplicate(item, vests):
            vest_duplicates.append(item)
        else:
            occupied |= item['mask']
    rejected = set()
    for i, (person, mask) in enumerate(zip(people, masks)):
        j = int(np.argmax(scores[i]))
        score = scores[i, j]
        rivals = max(np.delete(scores[i], j).max(initial=0),
                     np.delete(scores[:, j], i).max(initial=0))
        if score < .80 or score - rivals < .12:
            continue
        candidate = contextual_people[j]
        blocked = occupied.copy()
        confirmed_duplicates = []
        for item in vest_duplicates:
            accessory = item['mask']
            if np.count_nonzero(accessory & candidate) >= .90 * np.count_nonzero(accessory):
                confirmed_duplicates.append(id(item))
            else:
                blocked |= accessory
        added = candidate & vest & ~blocked
        if 0 < np.count_nonzero(added) <= .20 * np.count_nonzero(mask):
            person['mask'] = mask | added
            occupied |= added
            rejected.update(confirmed_duplicates)
    if rejected:
        instances[:] = [item for item in instances if id(item) not in rejected]


def _scan_concepts(img, requested, confidence, device):
    """Search the rendered plate with the locally installed SAM3 concept model."""
    import torch
    from PIL import Image
    from nsvfx_sam import activate_source, find_checkpoint
    checkpoint = find_checkpoint('sam3')
    if not checkpoint:
        raise FileNotFoundError('SAM3 text search requires a local sam3.pt. Use Points / Box or configure that checkpoint.')
    activate_source()
    _, processor = _get_image_processor(checkpoint, device)
    instances = []
    previous_confidence = processor.confidence_threshold
    processor.confidence_threshold = confidence
    try:
        amp = torch.autocast('cuda', dtype=torch.bfloat16) if device.startswith('cuda') else contextlib.nullcontext()
        with torch.inference_mode(), amp:
            state = processor.set_image(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            for label in requested:
                state = processor.set_text_prompt(label, state)
                masks = state['masks'].cpu().numpy()
                boxes = state['boxes'].float().cpu().tolist()
                scores = state['scores'].float().cpu().tolist()
                for mask, box, score in zip(masks, boxes, scores):
                    if mask.any():
                        instances.append({'label': label, 'conf': score, 'box': box,
                                          'mask': mask.reshape(img.shape[:2]).astype(bool, copy=False), 'source': 'concept',
                                          'sam_refine': False})
            tactical_person = 'person wearing a tactical vest'
            repair_person = 'person' in requested and 'rifle' in requested and any(
                item['label'] == 'person' for item in instances)
            check_holsters = tactical_person in requested and any(
                item['label'] == 'holster' and item['conf'] < .35 for item in instances)
            if repair_person:
                processor.confidence_threshold = max(confidence, .5)
                state = processor.set_text_prompt(tactical_person, state)
                people = state['masks'].cpu().numpy().astype(bool).reshape((-1, *img.shape[:2]))
            if repair_person or check_holsters:
                processor.confidence_threshold = max(confidence, .35)
                state = processor.set_text_prompt('tactical vest', state)
                vests = state['masks'].cpu().numpy().astype(bool).reshape((-1, *img.shape[:2]))
                if repair_person:
                    _repair_tactical_person_masks(instances, list(people), list(vests))
                elif check_holsters:
                    instances = [item for item in instances if not _is_low_conf_vest_duplicate(item, vests)]
    finally:
        processor.confidence_threshold = previous_confidence
    return instances, checkpoint


def run_detect(job: Dict[str, Any]) -> Dict[str, Any]:
    """Full-frame YOLO, optional detail tiles, and SAM3 concept search.

    Returns a list of detections (label / confidence / box) plus an
    annotated PNG so the Qt panel can let the user pick objects visually.
    Rendered panel plates retain their display colors for detection.
    """
    from ultralytics import YOLO

    img, info, prompt_index = _load_prompt_frame_bgr(job)
    h, w = img.shape[:2]
    prepped = img if job.get('detect_display_plate') else _prep_for_model(img)

    model_path = str(job.get("detect_model") or default_detect_model())
    if not Path(model_path).is_file():
        raise FileNotFoundError("YOLO segmentation model not found. Run SETUP_NSVFX.cmd to select existing models.")
    conf = float(job.get("detect_conf", 0.25))
    device = str(job.get("device") or "cuda")

    log(f"Detect: {model_path} (conf>={conf})")
    model = YOLO(model_path)
    from nsvfx_text import class_ids, concepts
    search_text = str(job.get('text') or '').strip() if job.get('text_search') else ''
    try:
        classes_filter = class_ids(search_text, model.names) if search_text else None
        use_concepts = False
    except ValueError:
        use_concepts = True
    scan = job.get('detect_sahi') or {}
    sliced = {'enabled': False}
    detect_engine = 'YOLO'
    duplicates_removed = 0
    if use_concepts:
        del model
        instances, model_path = _scan_concepts(img, concepts(search_text), conf, device)
        from nsvfx_sliced import deduplicate_instances
        instances, merge = deduplicate_instances(instances, w, h, concept_scan=True)
        duplicates_removed = merge['proposals'] - merge['instances']
        detect_engine = 'SAM3 text'
    else:
        full_size = int(job.get('detect_imgsz', scan.get('slice_size', 1024) if scan.get('enabled') else 1280))
        results = model.predict(prepped, conf=conf, verbose=False, device=device,
                                retina_masks=True, classes=classes_filter, imgsz=full_size)
        def standard_instances():
            res = results[0] if results else None
            if res is None or res.boxes is None:
                return
            names = res.names or {}
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            classes = res.boxes.cls.cpu().numpy().astype(int)
            masks = res.masks.data.cpu().numpy() if getattr(res, 'masks', None) is not None else None
            for i in np.argsort(-confs):
                mask = masks[i] if masks is not None and i < masks.shape[0] else None
                if mask is not None and mask.shape[:2] != (h, w):
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                yield {'label': str(names.get(int(classes[i]), f'class_{classes[i]}')),
                       'conf': float(confs[i]), 'box': boxes[i].tolist(), 'mask': mask, 'source': 'full_frame'}
        instances = list(standard_instances())
        del results
        if scan.get('enabled') and max(w, h) > int(scan.get('slice_size', 1024)):
            from nsvfx_sliced import sliced_instances
            instances, sliced = sliced_instances(prepped, model, conf, device, scan, classes_filter,
                progress=lambda done, total: report_progress(done, total, 'SAHI distant detail'),
                full_frame=instances)

    if isinstance(instances, list):
        from nsvfx_sliced import scene_priority
        instances.sort(key=lambda item: scene_priority(item, h))

    out_dir = _ensure_dir(Path(_resolve_tokens(str(job.get("output_dir") or "@CACHE@/detect"))))
    import uuid
    masks_dir = _ensure_dir(out_dir / "det_masks" / uuid.uuid4().hex[:12])

    detections: List[Dict[str, Any]] = []
    annotated = prepped.copy()
    if instances is not None:
        for rank, instance in enumerate(instances):
            x1, y1, x2, y2 = [float(v) for v in instance['box']]
            label = instance['label']
            score = instance['conf']
            det: Dict[str, Any] = {
                "id": int(rank),
                "label": label,
                "conf": round(score, 3),
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "source": instance.get('source', 'full_frame'),
                "sam_refine": instance.get('sam_refine', True),
            }
            if instance.get('alternate_labels'):
                det['alternate_labels'] = instance['alternate_labels']
            # save the precise YOLO-seg mask (full res) — becomes the SAM2
            # video prompt directly, much tighter than a raw box
            if instance.get('mask') is not None:
                m = instance['mask']
                mpath = masks_dir / ("det_%02d.png" % rank)
                cv2.imwrite(str(mpath), (np.clip(m, 0, 1) * 255).astype(np.uint8))
                det["mask_png"] = str(mpath)
            detections.append(det)
            color = (60, 220, 190)
            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
            tag = f"{label} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            cv2.rectangle(annotated, (int(x1), int(y1) - th - 12), (int(x1) + tw + 8, int(y1)), color, -1)
            cv2.putText(annotated, tag, (int(x1) + 4, int(y1) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 20, 18), 2)

    annotated_path = out_dir / "detect_annotated.png"
    cv2.imwrite(str(annotated_path), annotated)
    log(f"Detect: {len(detections)} object(s) found")
    return {
        "ok": True, "mode": "detect", "detect_model": model_path, "detect_engine": detect_engine,
        'sahi': sliced,
        'duplicates_removed': duplicates_removed,
        'text_search': {'query': search_text, 'matched_instances': len(detections)} if search_text else None,
        "detections": detections,
        "annotated_png": str(annotated_path),
        "width": w, "height": h,
        "prompt_frame": int(info["frame_numbers"][prompt_index]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="NSVFX backend")
    parser.add_argument("--job", help="Path to job JSON")
    parser.add_argument("--mode", choices=["preview", "bake", "pose", "detect"], default=None)
    args = parser.parse_args()

    if not args.job:
        parser.error("--job is required")
    job = json.loads(Path(args.job).read_text(encoding="utf-8-sig"))
    mode = args.mode or str(job.get("mode") or "bake")

    try:
        log(f"NSVFX backend starting — mode={mode}")
        if mode == "preview":
            result = run_preview(job)
        elif mode == "pose":
            result = run_pose_job(job)
        elif mode == "detect":
            result = run_detect(job)
        else:
            result = run_bake(job)
        emit_result(result)
        return 0
    except Exception as exc:
        traceback.print_exc()
        emit_result({"ok": False, "error": str(exc)})
        return 1


if __name__ == "__main__":
    sys.exit(main())
