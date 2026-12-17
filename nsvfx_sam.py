"""Explicit SAM engine selection. Nuke can import the registry without torch.

SAM3 source is scoped to the worker process. ComfyUI's installed packages are
not modified. Tracker checkpoints include shared detector vision weights;
these are mapped into the standalone tracker, with strict key/shape checks.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "engines/sam3_official"
ENGINE_LABELS = {"sam2": "SAM2", "sam3": "SAM3", "sam3.1": "SAM3.1"}
MODEL_FILES = {
    "sam2": ("sam2_hiera_large.pt", "sam2_hiera_base_plus_tmp.pt"),
    "sam3": ("sam3.pt",),
    "sam3.1": ("sam3.1_multiplex_fp16.safetensors", "sam3.1_multiplex.pt"),
}


def engine_choices():
    from nsvfx_config import machine_config
    if machine_config().get('portable'):
        return [label for key, label in ENGINE_LABELS.items() if find_checkpoint(key)] or ['SAM2']
    return list(ENGINE_LABELS.values())


def yolo_models():
    """Installed segmentation checkpoints only, in configured path priority."""
    from nsvfx_config import model_roots
    result = {}
    for folder in model_roots():
        for sub in ("", "ultralytics", "yolo", "checkpoints", "detection"):
            root = Path(folder) / sub
            if root.is_dir():
                for path in sorted(root.glob("yolo*-seg.pt")):
                    result.setdefault(path.name, str(path))
    def order(name):
        family = 0 if name.startswith("yolo26") else 1 if name.startswith("yolo11") else 2
        size = name.split("-seg")[0][-1]
        return family, "xlmsn".find(size) if size in "xlmsn" else 9, name
    return dict(sorted(result.items(), key=lambda item: order(item[0])))


def yolo_selection(value="Auto"):
    models = yolo_models()
    if value == "Auto":
        return next(iter(models.values()), "")
    if value not in models:
        raise FileNotFoundError(f"YOLO model {value} not found in your model folders")
    return models[value]


def engine_id(value):
    key = str(value or "sam2").strip().lower().replace(" ", "")
    if key not in ENGINE_LABELS:
        raise ValueError("Choose SAM2, SAM3 or SAM3.1")
    return key


def find_checkpoint(engine):
    from nsvfx_config import model_roots, machine_config, resolve_path
    engine = engine_id(engine)
    config_key = {"sam2": "sam2_model", "sam3": "sam3_model", "sam3.1": "sam31_model"}[engine]
    explicit = machine_config().get(config_key)
    if explicit and Path(resolve_path(explicit)).is_file():
        return resolve_path(explicit)
    for root in model_roots():
        for name in MODEL_FILES[engine]:
            for sub in ("", "sam2", "sam3", "sam3.1", "sams", "checkpoints", "diffusion_models"):
                path = Path(root) / sub / name
                if path.is_file():
                    return str(path)
    return ""


def selection(job):
    """Resolve once, never silently substitute another family."""
    engine = engine_id(job.get("sam_engine"))
    checkpoint = str(job.get("sam_checkpoint") or "")
    if not checkpoint:
        checkpoint = str(job.get("sam2_model") or "") if engine == "sam2" else ""
    checkpoint = checkpoint or find_checkpoint(engine)
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(f"{ENGINE_LABELS[engine]} model not found. Choose its checkpoint before opening the selection panel.")
    return engine, checkpoint


def activate_source():
    if not (SOURCE / "sam3/model_builder.py").is_file():
        raise RuntimeError("NSVFX SAM3 runtime is missing (engines/sam3_official).")
    loaded = sys.modules.get("sam3")
    if loaded and not Path(loaded.__file__).resolve().is_relative_to(SOURCE.resolve()):
        raise RuntimeError("Start a new NSVFX worker to change SAM engines.")
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))


def tracker_state(state, engine):
    """Extract the trained tracker and the exact shared vision encoder."""
    result = {}
    prefix = "tracker." if engine == "sam3" else "tracker.model."
    for key, value in state.items():
        if key.startswith(prefix):
            result[key[len(prefix):]] = value
        elif key.startswith("detector.backbone.vision_backbone."):
            result[key[len("detector."):]] = value
    return result


def build_tracker(engine, checkpoint, device="cuda"):
    import torch
    import os
    activate_source()
    from sam3 import model_builder
    if os.name == "nt" and not torch.backends.cuda.is_flash_attention_available():
        # Official multiplex decoder forces a Flash-only kernel which is not
        # compiled into this Windows torch build. Permit native math SDPA in
        # this SAM module only; leave ComfyUI/torch global functions intact.
        from sam3.model import decoder
        from torch.nn.attention import sdpa_kernel, SDPBackend
        decoder.sdpa_kernel = lambda _backend: sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
    if engine == "sam3":
        model = model_builder.build_tracker(apply_temporal_disambiguation=True, with_backbone=True)
    elif engine == "sam3.1":
        model = model_builder.build_sam3_multiplex_video_model(
            checkpoint_path=None, load_from_HF=False, device="cpu",
            use_fa3=False, use_rope_real=False, compile=False)
    else:
        raise ValueError("SAM2 uses its own model builder")
    if str(checkpoint).lower().endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(str(checkpoint), device="cpu")
    else:
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        state = state.get("model", state)
    state = tracker_state(state, engine)
    # Some fp16 safetensors omit complex-valued RoPE caches. These are
    # deterministic positional buffers generated by the official constructor,
    # not learned parameters. Keep them; all learned weights remain strict.
    for key, value in model.named_buffers():
        if key.endswith(".attn.freqs_cis") and key not in state:
            state[key] = value
    # Strict prevents seemingly successful inference with untrained/missing layers.
    model.load_state_dict(state, strict=True)
    del state
    if engine == "sam3.1":
        # The standalone TriHeadVisionOnly returns its semantic head flat;
        # the tracker expects all three necks as named dictionaries. Adapt
        # that interface without changing any learned tensors or predictions.
        import types
        forward = model.backbone.forward_image
        def grouped_forward(self, *args, **kwargs):
            out = forward(*args, **kwargs)
            semantic = {k: out.pop(k) for k in ("vision_features", "vision_mask", "vision_pos_enc", "backbone_fpn") if k in out}
            if semantic:
                out["sam3"] = semantic
            return out
        model.backbone.forward_image = types.MethodType(grouped_forward, model.backbone)
    return model.to(device).eval()


_TRACKERS = {}


def get_tracker(engine, checkpoint, device):
    key = (engine, str(checkpoint), device)
    if key not in _TRACKERS:
        _TRACKERS[key] = build_tracker(engine, checkpoint, device)
    return _TRACKERS[key]


def reset_tracker(model, state):
    if hasattr(model, "reset_state"):
        model.reset_state(state)
    else:
        model.clear_all_points_in_video(state)


def init_state(model, engine, path):
    # SAM3 uses mean/std=.5, unlike the ImageNet normalization in the
    # SAM2-compatible tracker's video_path convenience loader. Use the SAM3
    # loader for both families, then attach frames to the tracker state.
    from sam3.model.io_utils import load_video_frames
    images, height, width = load_video_frames(video_path=str(path), image_size=model.image_size,
        offload_video_to_cpu=True, async_loading_frames=False)
    state = model.init_state(video_height=height, video_width=width, num_frames=len(images),
                             offload_video_to_cpu=True, offload_state_to_cpu=True)
    state["images"] = images
    state.setdefault("user_refined_frames_per_obj", {})
    return state


def track_masks(info, objects, prompt_index, engine, checkpoint, device, progress=None):
    """Exact mask anchors, caller-owned IDs and bidirectional video tracking."""
    import numpy as np
    import cv2
    import torch
    from contextlib import nullcontext
    from nsvfx_temporal import check_reference_transition, fill_small_holes
    model = get_tracker(engine, checkpoint, device)
    state = init_state(model, engine, info["resource"])
    results, anchors = {}, {}
    try:
        with torch.inference_mode(), (torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()):
            for obj in objects:
                oid = int(obj["obj_id"])
                prompts = dict(obj.get("_keyframe_masks") or {})
                if not prompts and obj.get("_prompt_mask") is not None:
                    prompts[prompt_index] = obj["_prompt_mask"]
                if not prompts:
                    raise ValueError(f"Object {oid}: add a point, box or mask reference first")
                for index, mask in sorted(prompts.items()):
                    m = cv2.resize((np.asarray(mask) > 0).astype(np.uint8),
                                   (int(info["width"]), int(info["height"])), interpolation=cv2.INTER_NEAREST)
                    m = fill_small_holes(m)
                    if not m.any():
                        raise ValueError(f"Object {oid}: empty reference mask")
                    anchors.setdefault(int(index), {})[oid] = m
            if engine == "sam3.1":
                known, previous = set(), None
                for index, slot in sorted(anchors.items()):
                    if previous is not None:
                        # Multiplex correction APIs require a predicted state
                        # on the correction frame. Build it before reconditioning.
                        for item in model.propagate_in_video(state, start_frame_idx=previous,
                                max_frame_num_to_track=index - previous, reverse=False, tqdm_disable=True):
                            if progress:
                                progress(int(item[0]) + 1, len(info['frame_numbers']), 'prepare SAM3.1 correction')
                    fresh = [oid for oid in slot if oid not in known]
                    existing = [oid for oid in slot if oid in known]
                    for ids, correction in ((fresh, False), (existing, True)):
                        if ids:
                            # Official correction/append merges expect this
                            # frame's output on the GPU, even when the other
                            # tracking state is offloaded to CPU for long clips.
                            for storage in state.get('output_dict', {}).values():
                                frame_out = storage.get(index)
                                if frame_out:
                                    for key, value in frame_out.items():
                                        if isinstance(value, torch.Tensor):
                                            frame_out[key] = value.to(device)
                            masks = torch.as_tensor(np.stack([slot[oid] for oid in ids]), dtype=torch.bool)
                            model.add_new_masks(state, index, ids, masks, reconditioning=correction)
                    known.update(slot)
                    model.propagate_in_video_preflight(state)
                    previous = index
            else:
                for index, slot in sorted(anchors.items()):
                    for oid, mask in slot.items():
                        model.add_new_mask(state, index, oid, torch.as_tensor(mask, dtype=torch.bool))
                model.propagate_in_video_preflight(state)
            start = min(anchors)
            for reverse in (True, False):
                for item in model.propagate_in_video(state, start_frame_idx=start,
                        max_frame_num_to_track=None, reverse=reverse, tqdm_disable=True):
                    index, ids, _low, logits = item[:4]
                    masks = logits.detach().float().cpu().numpy()
                    if masks.ndim == 4:
                        masks = masks[:, 0]
                    slot = results.setdefault(int(index), {})
                    for oid, mask in zip(ids, masks):
                        slot[int(oid)] = fill_small_holes((mask > 0).astype(np.uint8))
                    check_reference_transition(info, anchors, slot, int(index), reverse)
                    if progress:
                        progress(int(index) + 1, len(info["frame_numbers"]), "track " + ENGINE_LABELS[engine])
            for index, slot in anchors.items():
                results.setdefault(index, {}).update(slot)
    finally:
        reset_tracker(model, state)
    return results


def image_mask(rgb, obj, engine, checkpoint, device):
    """Use the selected model's own interactive head for single-frame picking."""
    import numpy as np
    import cv2
    import torch
    import tempfile
    from contextlib import nullcontext
    from nsvfx_temporal import fill_small_holes
    points = [list(map(float, p)) for p in (obj.get("points") or [])]
    labels = list(obj.get("labels") or [1] * len(points))
    boxes = obj.get("boxes") or []
    if not points and not boxes:
        raise ValueError(f"{ENGINE_LABELS[engine]}: select the target with a point or box first")
    if len(boxes) > 1:
        raise ValueError("Use one box per object; add points to refine its selection")
    # SAM's prompt encoder uses labels 2/3 for opposite box corners.
    if boxes:
        x1, y1, x2, y2 = boxes[0]
        points = [[x1, y1], [x2, y2]] + points
        labels = [2, 3] + labels
    h, w = rgb.shape[:2]
    normalized = np.asarray(points, np.float32) / [w, h]
    model = get_tracker(engine, checkpoint, device)
    if engine == "sam3":
        # The image predictor evaluates the interactive masks directly. The
        # video prompt handler additionally gates object presence, which can
        # reject a perfectly usable first-frame interactive selection.
        from sam3.model.sam1_task_predictor import SAM3InteractiveImagePredictor
        predictor = SAM3InteractiveImagePredictor(model, max_hole_area=0, max_sprinkle_area=0)
        with torch.inference_mode(), (torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()):
            predictor.set_image(rgb)
            masks, scores, _ = predictor.predict(point_coords=np.asarray(points, np.float32),
                point_labels=np.asarray(labels, np.int32), multimask_output=True)
        mask = fill_small_holes(np.asarray(masks[int(np.argmax(scores))], np.uint8))
        predictor.reset_predictor()
        ys, xs = np.where(mask)
        return (mask, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)) if len(xs) else (None, None)
    with tempfile.TemporaryDirectory(prefix="nsvfx_sam_pick_") as folder:
        cv2.imwrite(str(Path(folder) / "000000.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 100])
        state = init_state(model, engine, folder)
        try:
            with torch.inference_mode(), (torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()):
                if engine == "sam3.1":
                    result = model.add_new_points(state, 0, 1,
                        torch.as_tensor(normalized, dtype=torch.float32), torch.as_tensor(labels, dtype=torch.int32),
                        clear_old_points=True, rel_coordinates=True)
                else:
                    # Both trackers accept relative source coordinates.
                    result = model.add_new_points_or_box(state, 0, 1,
                        points=np.asarray(normalized, np.float32), labels=np.asarray(labels, np.int32), rel_coordinates=True)
                mask = (result[3][0, 0].detach().float().cpu().numpy() > 0).astype(np.uint8)
                mask = fill_small_holes(mask)
        finally:
            reset_tracker(model, state)
    ys, xs = np.where(mask)
    if not len(xs):
        return None, None
    return mask, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
