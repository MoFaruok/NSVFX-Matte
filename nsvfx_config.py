"""Shared, dependency-free path resolution for Nuke and the AI worker."""
import json
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent


def matte_only():
    return bool(machine_config().get('matte_only', False))


def restrict_job(job):
    if matte_only():
        job = dict(job, export_exr=False, cryptomatte=False, refined_crypto_requested=False,
                   pose={'enabled': False})
    return job


def worker_environment():
    """Put only NSVFX worker temporary files on the configured network cache."""
    env = dict(os.environ)
    folder = env.get('NSVFX_WORKER_TEMP')
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        env.update(TEMP=folder, TMP=folder, TMPDIR=folder)
        env['YOLO_CONFIG_DIR'] = str(Path(folder).parent / '_settings/ultralytics')
        env['TORCH_HOME'] = str(Path(folder).parent / '_settings/torch')
        env['HF_HOME'] = str(Path(folder).parent / '_settings/huggingface')
        env['TRITON_CACHE_DIR'] = str(Path(folder).parent / '_settings/triton')
    return env


def machine_config(root=None):
    try:
        value = json.loads((Path(root or PACKAGE_ROOT) / "machine_config.json").read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def resolve_path(value, root=None, config=None):
    root = Path(root or PACKAGE_ROOT)
    config = machine_config(root) if config is None else config
    def base(name, env, alias, default):
        raw = os.environ.get(env) or os.environ.get(alias) or str(config.get(name) or default)
        raw = os.path.expanduser(os.path.expandvars(raw.replace("@PACKAGE@", str(root))))
        path = Path(raw)
        return str(path if path.is_absolute() else root / path)
    models = base("models_root", "NSVFX_MODELS_ROOT", "NSVFX_MODELS", "models")
    cache = base("cache_root", "NSVFX_CACHE_ROOT", "NSVFX_CACHE", "cache")
    out = str(value).replace("@PACKAGE@", str(root)).replace("@MODELS@", models).replace("@CACHE@", cache)
    out = Path(os.path.expanduser(os.path.expandvars(out)))
    return str(out if out.is_absolute() else root / out)


def python_candidates(root=None):
    root = Path(root or PACKAGE_ROOT)
    config = machine_config(root)
    candidates = [str(root / "runtime/python.exe"), os.environ.get("NSVFX_PYTHON"),
                  config.get("python_exe"), str(root / "python_embeded/python.exe"),
                  str(root.parent / "python_embeded/python.exe"),
                  "C:/pinokio/api/comfy.git/app/env/Scripts/python.exe"]
    return list(dict.fromkeys(resolve_path(p, root, config) for p in candidates if p))


def get_python(root=None):
    return next((p for p in python_candidates(root) if Path(p).is_file()), "")


def model_roots(root=None):
    root = Path(root or PACKAGE_ROOT)
    config = machine_config(root)
    paths = [resolve_path("@MODELS@", root, config), str(root / "models")]
    paths += list(config.get("model_search_paths") or [])
    if config.get("portable"):
        return list(dict.fromkeys(resolve_path(p, root, config) for p in paths))
    try:
        paths.append(str(Path.home() / ".nuke/MoFaruok_AI_Matte/models"))
    except RuntimeError:
        pass
    paths += ["Y:/ComfyUI/ComfyUI_windows_portable/ComfyUI/Models",
              "C:/pinokio/api/comfy.git/app/models"]
    return list(dict.fromkeys(resolve_path(p, root, config) for p in paths))


MODEL_NAMES = {
    "sam2_model": ("sam2_hiera_large.pt", "sam2_hiera_base_plus_tmp.pt"),
    "detect_model": ("yolo26x-seg.pt", "yolo11x-seg.pt", "yolov8x-seg.pt"),
    "pose_model": ("yolo26x-pose.pt", "yolo11x-pose.pt", "yolov8x-pose.pt"),
    "sam3_model": ("sam3.pt",),
}


def find_model(key, root=None):
    config = machine_config(root)
    explicit = config.get(key)
    if explicit:
        path = resolve_path(explicit, root, config)
        if Path(path).is_file():
            return path
    subdirs = ("", "sam2", "sam3", "ultralytics", "yolo", "sams", "checkpoints")
    for folder in model_roots(root):
        for name in MODEL_NAMES[key]:
            for sub in subdirs:
                path = Path(folder) / sub / name
                if path.is_file():
                    return str(path)
    return ""
