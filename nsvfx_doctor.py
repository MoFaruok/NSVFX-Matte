"""Offline checks; run with the AI Python, never Nuke Python."""
import importlib
import json
import sys
from pathlib import Path
from nsvfx_config import find_model, machine_config


def check():
    checks = {}
    for name in ("numpy", "cv2", "torch", "torchvision", "sam2.build_sam", "ultralytics"):
        try:
            module = importlib.import_module(name)
            checks[name] = {"ok": True, "version": getattr(module, "__version__", "")}
        except Exception as exc:
            checks[name] = {"ok": False, "error": str(exc)}
    cuda = False
    if checks["torch"]["ok"]:
        import torch
        cuda = torch.cuda.is_available()
        checks["gpu"] = {"ok": cuda, "name": torch.cuda.get_device_name(0) if cuda else "CUDA unavailable"}
    models = {key: find_model(key) for key in ("sam2_model", "detect_model", "pose_model", "sam3_model")}
    sam3 = {"ok": False}
    from nsvfx_sam import find_checkpoint, activate_source
    engines = {key: {"ok": bool(find_checkpoint(key)), "checkpoint": find_checkpoint(key)}
               for key in ("sam2", "sam3", "sam3.1")}
    try:
        activate_source()
        importlib.import_module("sam3.model_builder")
        sam3["ok"] = bool(models["sam3_model"])
    except Exception as exc:
        sam3["error"] = str(exc)
        for key in ("sam3", "sam3.1"):
            engines[key].update(ok=False, error=str(exc))
    from nsvfx_sliced import activate_runtime
    activate_runtime()
    for name in ("OpenEXR", "skimage", "lap", "shapely", "sahi.predict", "nsvfx_backend"):
        try:
            importlib.import_module(name)
            checks[name] = {"ok": True}
        except Exception as exc:
            checks[name] = {"ok": False, "error": str(exc)}
    if machine_config().get("sam31_model"):
        checks["sam3.1"] = {"ok": engines["sam3.1"]["ok"]}
    checks['sam3_source'] = {'ok': 'error' not in sam3}
    runtime_ok = all(c['ok'] for c in checks.values())
    models_ready = any(item['ok'] for item in engines.values()) and bool(models['detect_model'])
    core = runtime_ok and models_ready
    return {"ok": core, "runtime_ok": runtime_ok, "models_ready": models_ready,
            "python": sys.executable, "python_version": sys.version.split()[0],
            "checks": checks, "models": models, "text_selection": sam3,
            "pose": bool(models["pose_model"]), "cuda": cuda, "sam_engines": engines,
            "note": "Dependency/checkpoint checks only; no full-shot quality or GPU inference benchmark."}


if __name__ == "__main__":
    result = check()
    if "--output" in sys.argv:
        Path(sys.argv[sys.argv.index("--output") + 1]).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("NSVFX_CHECK " + json.dumps(result))
    sys.exit(0 if result["runtime_ok"] else 1)
