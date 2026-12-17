"""Versioned selection storage, shared by the panel and tests."""
import copy
import json
from pathlib import Path

GEOMETRY = ("points", "labels", "boxes", "mask_png", "sam_refine", "detection_box", "detection_label", "exclude_boxes", "exclude_masks")


def references(obj, default_frame):
    result = {int(k["frame"]): copy.deepcopy(k) for k in obj.get("keyframes") or []}
    if any(obj.get(k) for k in ("points", "boxes", "mask_png")):
        number = int(obj.get("prompt_frame", default_frame))
        result.setdefault(number, dict({k: copy.deepcopy(obj[k]) for k in GEOMETRY if k in obj}, frame=number))
    return result


def save_reference(obj, frame, selection, default_frame):
    result = copy.deepcopy(obj)
    frames = references(result, default_frame)
    frames[int(frame)] = dict({k: copy.deepcopy(selection[k]) for k in GEOMETRY if k in selection}, frame=int(frame))
    for key in GEOMETRY:
        result.pop(key, None)
    result.pop("prompt_frame", None)
    result["keyframes"] = [frames[number] for number in sorted(frames)]
    return result


def load_selection(folder, fallback_frame):
    folder = Path(folder)
    path = folder / "nsvfx_selection.json"
    if not path.is_file():
        return [], int(fallback_frame)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    number = data.get("prompt_frame")
    if number is None:
        for name in ("nsvfx_panel_bake.json", "nsvfx_job.json", "nsvfx_panel_preview.json"):
            try:
                number = json.loads((folder / name).read_text(encoding="utf-8-sig")).get("prompt_frame")
            except (OSError, ValueError):
                continue
            if number is not None:
                break
    number = int(fallback_frame if number is None else number)
    objects = copy.deepcopy(data.get("objects") or [])
    for obj in objects:
        if any(obj.get(k) for k in ("points", "boxes", "mask_png")):
            obj.setdefault("prompt_frame", number)
    return objects, number


def write_selection(folder, objects, prompt_frame):
    path = Path(folder) / "nsvfx_selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps({"version": 2, "prompt_frame": int(prompt_frame), "objects": objects}, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)
