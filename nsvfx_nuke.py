"""NSVFX — Nuke integration for the NSVFX AI Matte gizmo.

Green Group node that runs the external NSVFX backend (SAM2 click +
SAM2/SAM3 video propagation + optional pose) and wires the baked matte
sequence into an internal Read node, refined by MoFaruok_Hybrid_Matte
(Foundry ViTMatte) when available.

Portable: all paths resolve through machine_config.json tokens
(@PACKAGE@ / @MODELS@ / @CACHE@) or NSVFX_* env vars.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

import nuke  # type: ignore

PACKAGE_ROOT = Path(__file__).resolve().parent
DARK_CYAN = 0x0F5E59FF  # dark cyan-green (Node VFX & AI Studio)
# Node-graph icons are rendered at their native size. Keep the full-size
# studio artwork for the toolbar and use the existing 48px asset on nodes.
ICON = str(PACKAGE_ROOT / "NSVFX_node.png").replace(os.sep, "/")
VERSION = "1.5.0"


def repair_node_icons():
    """Migrate old NSVFX groups without changing masks, wiring or settings."""
    if not Path(ICON).is_file():
        return 0
    count = 0
    for node in nuke.allNodes('Group', recurseGroups=True):
        knobs = node.knobs()
        if not all(key in knobs for key in ('nsvfx_source', 'nsvfx_panel_btn', 'icon')):
            continue
        current = str(node['icon'].value() or '').replace('\\', '/')
        if current == ICON or Path(current).name.lower() not in ('nsvfx.png', 'nsvfx_icon.png', 'nsvfx_node.png'):
            continue
        node['icon'].setValue(ICON)
        count += 1
    return count


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------

def _machine_config() -> dict:
    try:
        data = json.loads((PACKAGE_ROOT / "machine_config.json").read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_python() -> str:
    from nsvfx_config import get_python as resolve_python
    return resolve_python()


def get_cache_root() -> Path:
    from nsvfx_config import resolve_path
    p = Path(resolve_path("@CACHE@"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def backend_script() -> str:
    return str(PACKAGE_ROOT / "nsvfx_backend.py")


def add_sam_controls(node):
    """Upgrade existing nodes without changing their saved selection."""
    add_workflow_controls(node)
    add_crypto_controls(node)
    if 'nsvfx_text' in node.knobs():
        node['nsvfx_text'].setLabel('find all matching text (optional)')
        node['nsvfx_text'].setTooltip('Enter comma-separated object names, e.g. person, rifle. Categories outside the YOLO vocabulary use the installed SAM3 text model. Clear text to bake checked objects.')
    if "nsvfx_sam_engine" in node.knobs():
        if "nsvfx_yolo_model" not in node.knobs():
            from nsvfx_sam import yolo_models
            node.addKnob(nuke.Enumeration_Knob("nsvfx_yolo_model", "YOLO scene scan", ["Auto"] + list(yolo_models())))
        add_assist_controls(node)
        return
    node.addKnob(nuke.Tab_Knob("nsvfx_sam_tab", "SAM model"))
    from nsvfx_sam import engine_choices
    node.addKnob(nuke.Enumeration_Knob("nsvfx_sam_engine", "SAM engine", engine_choices()))
    node["nsvfx_sam_engine"].setValue("SAM2")
    node["nsvfx_sam_engine"].setTooltip("The chosen model is used for click/box masks and video tracking. No automatic model substitution.")
    node.addKnob(nuke.File_Knob("nsvfx_sam_checkpoint", "model file (optional)"))
    node["nsvfx_sam_checkpoint"].setTooltip("Leave empty to find this SAM family in your configured model folders, including ComfyUI on C: and Y:.")
    node.addKnob(nuke.Text_Knob("nsvfx_sam_hint", "", "Choose SAM before opening the selection panel. Existing mattes stay cached until you Bake again."))
    from nsvfx_sam import yolo_models
    node.addKnob(nuke.Enumeration_Knob("nsvfx_yolo_model", "YOLO scene scan", ["Auto"] + list(yolo_models())))
    node["nsvfx_yolo_model"].setTooltip("YOLO finds candidate objects. SAM tracks the chosen objects. Models are discovered in your model folders.")
    add_assist_controls(node)


def add_assist_controls(node):
    configure_profile_controls(node)
    if 'nsvfx_yolo_tracker' in node.knobs():
        return
    node.addKnob(nuke.Enumeration_Knob('nsvfx_yolo_tracker', 'YOLO tracking assist', ['Off', 'ByteTrack', 'BoT-SORT']))
    node['nsvfx_yolo_tracker'].setValue('BoT-SORT')
    node['nsvfx_yolo_tracker'].setTooltip('Review SAM against YOLO object tracks after Bake. BoT-SORT compensates camera motion. Proposed corrections require artist review; no automatic identity switching. Extra scan time; no ReID model download.')


def configure_profile_controls(node):
    from nsvfx_config import matte_only
    if matte_only():
        for name, knob in node.knobs().items():
            if name.startswith('nsvfx_crypto') or name in ('nsvfx_pose', 'nsvfx_export_exr', 'nsvfx_exr_folder'):
                knob.setFlag(nuke.INVISIBLE)
        for name in ('nsvfx_pose', 'nsvfx_export_exr'):
            if name in node.knobs():
                node[name].setValue(False)


def add_workflow_controls(node):
    if 'nsvfx_panel_mode' in node.knobs():
        return
    node.addKnob(nuke.Tab_Knob('nsvfx_workflow_tab', 'Workflow'))
    node.addKnob(nuke.Enumeration_Knob('nsvfx_panel_mode', 'selection panel', ['Docked', 'Floating']))
    node.addKnob(nuke.Boolean_Knob('nsvfx_export_exr', 'Export EXR / Cryptomatte after Bake (slower)'))
    node['nsvfx_export_exr'].setValue(False)
    node['nsvfx_export_exr'].setTooltip('Off: matte and live Nuke refinement only, without EXR writing or packing. Export the existing Bake later from EXR / Crypto.')
    node.addKnob(nuke.Boolean_Knob('nsvfx_sahi', 'Small / distant objects (SAHI scan)'))
    node['nsvfx_sahi'].setValue(False)
    node['nsvfx_sahi'].setTooltip('Scan overlapping tiles plus the full frame using your existing YOLO segmentation model. Slower scanning; tracking and matting still use SAM / ViTMatte.')


def add_crypto_controls(node):
    if 'nsvfx_final_exr_active' not in node.knobs():
        active = nuke.Boolean_Knob('nsvfx_final_exr_active', '')
        active.setFlag(nuke.INVISIBLE)
        node.addKnob(active)
        active.setValue(bool(node['nsvfx_crypto_path'].value()) if 'nsvfx_crypto_path' in node.knobs() else False)
    if 'nsvfx_open_exr' not in node.knobs():
        node.addKnob(nuke.PyScript_Knob('nsvfx_open_exr', 'Open final EXR folder',
            'import nsvfx_nuke as n; n.open_exr_folder(nuke.thisNode())'))
    if 'nsvfx_exr_folder' not in node.knobs():
        folder = nuke.File_Knob('nsvfx_exr_folder', 'EXR output folder')
        node.addKnob(folder)
        default = _machine_config().get('output_root', '')
        if default:
            folder.setValue(str(Path(default)/node.name()).replace(os.sep, '/'))
    if 'nsvfx_crypto_refine' in node.knobs():
        node['nsvfx_crypto_refine'].setLabel('ViTMatte edges in EXR (per object)')
        return
    node.addKnob(nuke.Tab_Knob('nsvfx_crypto_tab', 'EXR / Crypto'))
    node.addKnob(nuke.Boolean_Knob('nsvfx_crypto_refine', 'ViTMatte edges in EXR (per object)'))
    node['nsvfx_crypto_refine'].setValue(True)
    node['nsvfx_crypto_refine'].setTooltip('Refine each independent object with ViTMatte, then pack all IDs into one float32 Cryptomatte EXR sequence. Intermediate alpha files are kept under _work. Edge Refine must be enabled.')
    node.addKnob(nuke.PyScript_Knob('nsvfx_crypto_export', 'Export refined EXR from existing Bake',
        'import nsvfx_nuke as n; n.export_existing_crypto(nuke.thisNode())'))
    node.addKnob(nuke.File_Knob('nsvfx_crypto_path', 'Cryptomatte EXR'))
    node.addKnob(nuke.Text_Knob('nsvfx_crypto_status', '', 'Bake first, or export existing tracked masks. No SAM rebake is needed to change edge settings.'))


def _sam_settings(node):
    from nsvfx_sam import selection, yolo_selection
    engine = str(node["nsvfx_sam_engine"].value()).lower() if "nsvfx_sam_engine" in node.knobs() else "sam2"
    override = str(node["nsvfx_sam_checkpoint"].value() or "") if "nsvfx_sam_checkpoint" in node.knobs() else ""
    engine, checkpoint = selection({"sam_engine": engine, "sam_checkpoint": override})
    yolo = str(node["nsvfx_yolo_model"].value()) if "nsvfx_yolo_model" in node.knobs() else "Auto"
    tracker = str(node['nsvfx_yolo_tracker'].value()) if 'nsvfx_yolo_tracker' in node.knobs() else 'Off'
    return {"sam_engine": engine, "sam_checkpoint": checkpoint, "detect_model": yolo_selection(yolo),
            'tracking_assist': {'tracker': tracker, 'smoothing_radius': 4}}


def choose_sam(node):
    """Small artist-facing chooser, before rendering/opening the pick panel."""
    add_sam_controls(node)
    from nsvfx_sam import yolo_models, yolo_selection
    yolo_options = ["Auto"] + list(yolo_models())
    panel = nuke.Panel("NSVFX — Choose SAM and YOLO")
    current_engine = str(node["nsvfx_sam_engine"].value())
    from nsvfx_sam import engine_choices
    sam_options = [current_engine] + [s for s in engine_choices() if s != current_engine]
    # nuke.Panel has no setValue(): its first enumeration item is the default.
    panel.addEnumerationPulldown("SAM engine", " ".join(sam_options))
    panel.addFilenameSearch("Model file (optional)", str(node["nsvfx_sam_checkpoint"].value() or ""))
    current_yolo = str(node["nsvfx_yolo_model"].value())
    if current_yolo not in yolo_options:
        yolo_options.append(current_yolo)
    panel.addEnumerationPulldown("YOLO scene scan", " ".join([current_yolo] + [s for s in yolo_options if s != current_yolo]))
    current_tracker = str(node['nsvfx_yolo_tracker'].value())
    panel.addEnumerationPulldown('YOLO tracking assist', ' '.join([current_tracker] + [s for s in ('Off', 'ByteTrack', 'BoT-SORT') if s != current_tracker]))
    panel.addBooleanCheckBox('Small distant objects (SAHI)', bool(node['nsvfx_sahi'].value()))
    panel.addButton("Cancel")
    panel.addButton("Open selection")
    if not panel.show():
        return False
    from nsvfx_sam import selection
    engine = str(panel.value("SAM engine"))
    override = str(panel.value("Model file (optional)") or "")
    try:
        selection({"sam_engine": engine, "sam_checkpoint": override})
        yolo_path = yolo_selection(str(panel.value("YOLO scene scan")))
        if str(panel.value('YOLO tracking assist')) != 'Off' and not yolo_path:
            raise FileNotFoundError('Choose a YOLO segmentation model, or set tracking assist to Off.')
    except (ValueError, OSError) as exc:
        nuke.message(str(exc))
        return False
    node["nsvfx_sam_engine"].setValue(engine)
    node["nsvfx_sam_checkpoint"].setValue(override)
    node["nsvfx_yolo_model"].setValues(yolo_options)
    node["nsvfx_yolo_model"].setValue(str(panel.value("YOLO scene scan")))
    node['nsvfx_yolo_tracker'].setValue(str(panel.value('YOLO tracking assist')))
    node['nsvfx_sahi'].setValue(bool(panel.value('Small distant objects (SAHI)')))
    return True


def _selected_nsvfx_node():
    try:
        current = nuke.thisNode()
        if "nsvfx_source" in current.knobs():
            return current
    except Exception:
        pass
    selected = [node for node in nuke.selectedNodes() if "nsvfx_source" in node.knobs()]
    if len(selected) == 1:
        return selected[0]
    nuke.message("Select one NSVFX node first.")
    return None


def open_setup():
    os.startfile(str(PACKAGE_ROOT / "SETUP_NSVFX.cmd"))


# --------------------------------------------------------------------------
# node helpers
# --------------------------------------------------------------------------

def _shot_cache_dir(source_path: str) -> Path:
    digest = hashlib.md5(source_path.encode("utf-8")).hexdigest()[:8]
    stem = Path(source_path.split("%0")[0].split("#")[0]).stem or "shot"
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[-40:]
    return get_cache_root() / f"{safe}_{digest}"


def _upstream_file_node(node):
    """Walk the input chain to the nearest upstream node carrying a file path
    (Read/ReadGeo/DeepRead...). Skips writers and tolerates Grade/Transform/
    Dot nodes sitting between the plate and the NSVFX group."""
    seen = set()
    cur = node.input(0) if node else None
    hops = 0
    while cur is not None and hops < 25:
        if id(cur) in seen:
            break
        seen.add(id(cur))
        if "file" in cur.knobs() and cur.Class() not in ("Write", "WriteGeo", "DeepWrite"):
            try:
                path = nuke.filename(cur) or cur["file"].value() or ""
            except Exception:
                path = cur["file"].value() or ""
            if path.strip():
                return cur
        try:
            cur = cur.input(0)
        except Exception:
            break
        hops += 1
    return None


def _find_source_path(node) -> str:
    """Resolve the plate path from the group's upstream Read node."""
    upstream = _upstream_file_node(node)
    if upstream is None:
        return ""
    try:
        return nuke.filename(upstream) or ""
    except Exception:
        return upstream["file"].value() or ""


def _frame_range(node):
    upstream = _upstream_file_node(node) or (node.input(0) if node else None)
    if upstream is not None:
        knobs = upstream.knobs()
        for kf, kl in (("first_frame", "last_frame"), ("first", "last"), ("origfirst", "origlast")):
            if kf in knobs and kl in knobs:
                try:
                    f, l = int(upstream[kf].value()), int(upstream[kl].value())
                    if l >= f:
                        return f, l
                except Exception:
                    continue
    try:
        return int(nuke.root()["first_frame"].value()), int(nuke.root()["last_frame"].value())
    except Exception:
        return 1, 100


def sync_from_input(node) -> bool:
    """Auto-read source path / frame range / cache dir from the connected plate.

    Called on inputChange (knobChanged) and before panel/bake, so the user
    never has to set the source path manually.
    Returns True when a plate is connected.
    """
    add_crypto_controls(node)
    src = _find_source_path(node)
    if not src:
        _ensure_hybrid_wiring(node)
        return False
    try:
        previous_source = str(node['nsvfx_source'].value() or '')
        previous_cache = str(node['nsvfx_cache'].value() or '')
        cache_dir = Path(previous_cache) if previous_cache and previous_source == src else _shot_cache_dir(src)
        node["nsvfx_source"].setValue(src)
        first, last = _frame_range(node)
        node["nsvfx_first"].setValue(first)
        node["nsvfx_last"].setValue(last)
        pf = int(node["nsvfx_prompt_frame"].value())
        if pf < first or pf > last:
            node["nsvfx_prompt_frame"].setValue(first)
        node["nsvfx_cache"].setValue(str(cache_dir))

        # keep the internal matte Read range in sync
        with node.begin():
            for n in nuke.allNodes("Read"):
                if n.name() == "NSVFX_MATTE_READ":
                    n["file"].setValue(
                        str(cache_dir / "matte" / "NSVFX_matte.####.png").replace(os.sep, "/"))
                    n["first"].setValue(first)
                    n["last"].setValue(last)
                    n["origfirst"].setValue(first)
                    n["origlast"].setValue(last)
                    break
    except Exception as exc:
        print("[NSVFX] sync_from_input: %s" % exc)
    _ensure_hybrid_wiring(node)
    _fix_hybrid_colorspace(node)
    return True


def _fix_hybrid_colorspace(node) -> None:
    try:
        hybrid = node.node('NSVFX_EDGE_REFINE')
        if hybrid is not None:
            from nsvfx_refine import configure_colorspace
            configure_colorspace(hybrid)
    except Exception as exc:
        print('[NSVFX] colorspace fix: %s' % exc)

def _ensure_hybrid_wiring(node) -> None:
    """Bypass the Hybrid ViTMatte stage when the plate input is missing,
    so the group never shows an ERROR state. Restores it when a plate
    is connected again."""
    try:
        from nsvfx_display import prepare_group
        prepare_group(node)
    except Exception as exc:
        print("[NSVFX] hybrid wiring: %s" % exc)


def auto_sync_guard(node) -> None:
    """Cheap per-UI-update check: re-sync ONLY if the connected plate path
    actually changed. Keeps 'source plate (auto)' following whichever Read
    the artist plugs in, without loops or overhead."""
    try:
        src = _find_source_path(node)
        cur = str(node["nsvfx_source"].value() or "")
        if src and src != cur:
            sync_from_input(node)
    except Exception:
        pass


def _read_knobs(node) -> dict:
    from nsvfx_config import restrict_job
    k = lambda name, default=None: node[name].value() if name in node.knobs() else default
    quality = str(k("nsvfx_quality", "High (2560)"))
    max_side = {"Fast (1920)": 1920, "High (2560)": 2560, "Max (Full Res)": 0}.get(quality, 2560)
    return restrict_job({
        **_sam_settings(node),
        "input": str(k("nsvfx_source", "") or ""),
        "first": int(k("nsvfx_first", 1)),
        "last": int(k("nsvfx_last", 0)),
        "prompt_frame": int(k("nsvfx_prompt_frame", 1)),
        "text": str(k("nsvfx_text", "") or ""),
        'text_search': bool(str(k('nsvfx_text', '') or '').strip()),
        'detect_sahi': {'enabled': bool(k('nsvfx_sahi', False)), 'slice_size': 1024, 'overlap': .2},
        'export_exr': bool(k('nsvfx_export_exr', False)),
        'refined_crypto_requested': bool(k('nsvfx_crypto_refine', True) and k('nsvfx_refine', False)),
        'cryptomatte': bool(k('nsvfx_export_exr', False) and not (k('nsvfx_crypto_refine', True) and k('nsvfx_refine', False))),
        # python-side refine is OFF by default — Hybrid ViTMatte does the
        # edge refinement live inside the group.
        "refine": {"enabled": False},
        "temporal": {"enabled": bool(k("nsvfx_temporal_on", True)),
                     "strength": float(k("nsvfx_temporal", 0.25))},
        "model_max_side": max_side,
        "write_mp4": True,
        "device": "cuda",
    })


# --------------------------------------------------------------------------
# group creation
# --------------------------------------------------------------------------

_KNOB_CHANGED_PY = (
    "import nuke\n"
    "if nuke.thisKnob().name() == 'inputChange':\n"
    "    import nsvfx_nuke as _n\n"
    "    _n.sync_from_input(nuke.thisNode())\n"
)

# Fires on UI updates; auto_sync_guard() is a cheap no-op unless the
# connected plate actually changed — this keeps 'source plate (auto)'
# always following the currently connected Read, per shot.
_UPDATE_UI_PY = (
    "import nuke\n"
    "try:\n"
    "    import nsvfx_nuke as _n\n"
    "    _n.auto_sync_guard(nuke.thisNode())\n"
    "except Exception:\n"
    "    pass\n"
)


def _build_group_internals(group, src: str, first: int, last: int) -> None:
    """Input -> (plate) ┐
                        ├-> MoFaruok_Hybrid_Matte -> Output
       matte Read ------┘   (fallback: Read -> Output directly)
    """
    group.begin()
    inp = nuke.nodes.Input()
    inp.setName("Input_Plate")
    inp.setXYpos(-200, -300)

    read = nuke.nodes.Read()
    read.setName("NSVFX_MATTE_READ")
    read["tile_color"].setValue(DARK_CYAN)
    read.setXYpos(150, -300)
    try:
        read["on_error"].setValue("black")  # never show an error state before baking
    except Exception:
        pass
    if src:
        cache = _shot_cache_dir(src)
        pattern = str(cache / "matte" / "NSVFX_matte.####.png").replace(os.sep, "/")
        read["file"].setValue(pattern)
        read["first"].setValue(first)
        read["last"].setValue(last)
        read["origfirst"].setValue(first)
        read["origlast"].setValue(last)
    read["colorspace"].setValue("linear")

    hybrid = None
    try:
        hybrid = nuke.nodes.MoFaruok_Hybrid_Matte()
        from nsvfx_refine import configure_bundled_models
        configure_bundled_models(hybrid)
        hybrid.setName("NSVFX_EDGE_REFINE")
        hybrid.setXYpos(-30, -100)
        hybrid.setInput(0, inp)
        hybrid.setInput(1, read)
        # wire the group's refine knobs into the Hybrid gizmo
        hybrid["disable"].setExpression("1 - parent.nsvfx_refine")
        hybrid["edge_thickness"].setExpression("parent.nsvfx_edge_thickness")
        hybrid["detail"].setExpression("parent.nsvfx_hq")
        hybrid["downrez"].setExpression("parent.nsvfx_downrez")
        hybrid["useGPU"].setExpression("parent.nsvfx_gpu")
        hybrid["view"].setValue(0)  # Final Result
    except Exception as exc:
        print("[NSVFX] MoFaruok_Hybrid_Matte not available (%s) — plain matte output." % exc)
        hybrid = None

    out = nuke.nodes.Output()
    out.setName("Output1")
    out.setXYpos(-30, 50)
    # no plate connected yet -> bypass the Hybrid so nothing can error out;
    # sync_from_input() wires it back in as soon as an input appears
    use_hybrid = hybrid is not None and group.input(0) is not None
    out.setInput(0, hybrid if use_hybrid else read)
    group.end()
    from nsvfx_display import prepare_group
    prepare_group(group)


def create_nsvfx_node():
    """Create the NSVFX group next to the selected plate node (silent, no popups)."""
    selected = nuke.selectedNode() if nuke.selectedNodes() else None
    group = nuke.nodes.Group()
    group.setName("NSVFX")
    group["tile_color"].setValue(DARK_CYAN)
    group["note_font_color"].setValue(0xFFFFFFFF)
    group["label"].setValue("NSVFX AI Matte")
    try:
        group["icon"].setValue(ICON)
    except Exception:
        pass
    if selected is not None:
        # auto-connect only — never reposition, so Tab-search drops the
        # node exactly at the cursor like any other Nuke node
        try:
            group.setInput(0, selected)
        except Exception:
            pass

    # --- Main tab (compact default view)
    group.addKnob(nuke.Tab_Knob("nsvfx_tab_main", "NSVFX"))
    group.addKnob(nuke.Text_Knob("nsvfx_header", "", f"<font color='#2dd4bf'>NODE VFX & AI STUDIO</font> — AI MATTE v{VERSION}"))
    group.addKnob(nuke.PyScript_Knob("nsvfx_panel_btn", "1. Open Selection Panel",
                                     "import nsvfx_nuke as n; n.open_panel(nuke.thisNode())"))
    group.addKnob(nuke.PyScript_Knob("nsvfx_bake_btn", "2. Bake Matte",
                                     "import nsvfx_nuke as n; n.bake_from_node(nuke.thisNode())"))
    group.addKnob(nuke.PyScript_Knob("nsvfx_sync_btn", "↻ Sync from input",
                                     "import nsvfx_nuke as n; n.sync_from_input(nuke.thisNode())"))
    group.addKnob(nuke.File_Knob("nsvfx_source", "source plate (auto)"))
    group.addKnob(nuke.Int_Knob("nsvfx_first", "first"))
    group.addKnob(nuke.Int_Knob("nsvfx_last", "last"))
    group.addKnob(nuke.Int_Knob("nsvfx_prompt_frame", "prompt frame"))
    group.addKnob(nuke.String_Knob("nsvfx_text", "text prompt (optional)"))

    # --- Edge Refine tab (Hybrid ViTMatte)
    group.addKnob(nuke.Tab_Knob("nsvfx_tab_refine", "Edge Refine"))
    group.addKnob(nuke.Boolean_Knob("nsvfx_refine", "Edge Refine (Hybrid ViTMatte)"))
    group["nsvfx_refine"].setValue(True)
    group.addKnob(nuke.Int_Knob("nsvfx_edge_thickness", "edge thickness"))
    group["nsvfx_edge_thickness"].setValue(8)
    group.addKnob(nuke.Boolean_Knob("nsvfx_hq", "high detail (hair / motion blur)"))
    group["nsvfx_hq"].setValue(True)
    group.addKnob(nuke.Enumeration_Knob("nsvfx_downrez", "downrez", ["1/1 (Full Res)", "1/2", "1/4"]))
    group["nsvfx_downrez"].setValue("1/2")
    group.addKnob(nuke.Boolean_Knob("nsvfx_gpu", "use GPU"))
    group["nsvfx_gpu"].setValue(True)

    # --- Advanced tab
    group.addKnob(nuke.Tab_Knob("nsvfx_tab_adv", "Advanced"))
    group.addKnob(nuke.Enumeration_Knob("nsvfx_quality", "tracking quality",
                                        ["Fast (1920)", "High (2560)", "Max (Full Res)"]))
    group["nsvfx_quality"].setValue("High (2560)")
    group.addKnob(nuke.Boolean_Knob("nsvfx_temporal_on", "motion-aligned smoothing (anti-flicker)"))
    group["nsvfx_temporal_on"].setValue(True)
    group.addKnob(nuke.Double_Knob("nsvfx_temporal", "smoothing strength"))
    group["nsvfx_temporal"].setValue(0.25)
    group["nsvfx_temporal"].setRange(0.0, 0.9)
    group["nsvfx_temporal"].setTooltip(
        "Align neighbouring mattes to image motion before smoothing. "
        "0 keeps raw tracking masks. Long losses remain empty for review.")
    group.addKnob(nuke.Boolean_Knob("nsvfx_pose", "pose pass (skeleton + keypoints)"))
    group.addKnob(nuke.File_Knob("nsvfx_cache", "cache dir"))
    group.addKnob(nuke.PyScript_Knob("nsvfx_cache_btn", "Open Cache Folder",
                                     "import nsvfx_nuke as n; n.open_cache_folder(nuke.thisNode())"))
    add_sam_controls(group)

    # auto-sync whenever the input connection changes (+ UI guard)
    group["knobChanged"].setValue(_KNOB_CHANGED_PY)
    try:
        group["updateUI"].setValue(_UPDATE_UI_PY)
    except Exception:
        pass

    # --- auto-fill from the plate
    src = _find_source_path(group)
    first, last = _frame_range(group)
    group["nsvfx_first"].setValue(first)
    group["nsvfx_last"].setValue(last)
    group["nsvfx_prompt_frame"].setValue(first)
    if src:
        group["nsvfx_source"].setValue(src)
        group["nsvfx_cache"].setValue(str(_shot_cache_dir(src)))

    _build_group_internals(group, src, first, last)
    return group


# --------------------------------------------------------------------------
# backend execution
# --------------------------------------------------------------------------

def _write_job(node, extra: dict) -> Path:
    job = _read_knobs(node)
    job.update(extra)
    cache_dir = Path(str(node["nsvfx_cache"].value() or _shot_cache_dir(job["input"])))
    cache_dir.mkdir(parents=True, exist_ok=True)
    job["output_dir"] = str(cache_dir)

    # merge stored selection (from the Qt panel)
    selection_path = cache_dir / "nsvfx_selection.json"
    objects = []
    if selection_path.is_file():
        try:
            from nsvfx_selection import load_selection
            objects, job["prompt_frame"] = load_selection(cache_dir, job["prompt_frame"])
        except Exception:
            objects = []
    if not objects and (job.get("text") or "").strip():
        objects = [{"obj_id": 1, "name": job["text"].strip().replace(" ", "_"), "text": job["text"].strip()}]
    if objects:
        job["objects"] = objects
    if job.get('text_search') and any(obj.get('search_query') == job.get('text', '').strip() for obj in objects):
        job['text_search'] = False  # already found; respect the artist's checkboxes
    if node["nsvfx_pose"].value() if "nsvfx_pose" in node.knobs() else False:
        job["pose"] = {"enabled": True}

    job = _prepare_bake_input(node, job)
    from nsvfx_config import restrict_job
    job = restrict_job(job)

    job_path = cache_dir / "nsvfx_job.json"
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    return job_path


def _run_backend(job_path: Path, title: str = "NSVFX", script=None) -> dict:
    python = get_python()
    if not python:
        nuke.message("AI Python not found. Run SETUP_NSVFX.cmd or use NSVFX > Setup / Check installation.")
        return {"ok": False, "error": "python not found"}

    cmd = [python, str(script or backend_script()), "--job", str(job_path)]
    from nsvfx_config import worker_environment
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=worker_environment(),
        text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    task = nuke.ProgressTask(title) if nuke.GUI else None
    result: dict = {"ok": False, "error": "no result"}
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("NSVFX_PROGRESS "):
            try:
                p = json.loads(line[len("NSVFX_PROGRESS "):])
                pct = int(100.0 * p.get("frame", 0) / max(p.get("total", 1), 1))
                if task is not None and task.isCancelled():
                    proc.kill()
                    break
                if task is not None:
                    task.setProgress(pct)
                    task.setMessage(f"{p.get('stage', '')} — frame {p.get('frame')}/{p.get('total')}")
            except Exception:
                pass
        elif line.startswith("NSVFX_RESULT "):
            try:
                result = json.loads(line[len("NSVFX_RESULT "):])
            except Exception:
                pass
        elif line.startswith("[NSVFX]"):
            print(line)
    proc.wait()
    del task
    return result


def bake_from_node(node=None):
    node = node or _selected_nsvfx_node()
    if node is None:
        return
    if not sync_from_input(node) and not str(node["nsvfx_source"].value() or "").strip():
        nuke.message("Connect the node input to a plate Read first\n"
                     "(the source path is picked up automatically).")
        return
    try:
        job_path = _write_job(node, {"mode": "bake"})
    except (ValueError, OSError, RuntimeError) as exc:
        nuke.message(str(exc))
        return
    result = _run_backend(job_path, "NSVFX — baking matte")
    if result.get("ok"):
        result = _complete_bake(node, result)
        secs = result.get("seconds", "?")
        review = int((result.get("tracking") or {}).get("review_count", 0))
        note = (f"\n\nTracking: {review} frame(s) need review. "
                "See tracking.review_frames in nsvfx_report.json." if review else "")
        if (result.get('tracking_assist') or {}).get('error'):
            note += '\n\nYOLO assist failed; SAM matte was kept: ' + str(result['tracking_assist']['error'])
        if result.get('refined_crypto_error'):
            note += '\n\nRefined EXR failed (tracking masks kept): ' + result['refined_crypto_error']
        elif (result.get('cryptomatte') or {}).get('refinement'):
            note += '\n\nEXR / Cryptomatte includes per-object ViTMatte edges.'
        output = (result.get('cryptomatte') or {}).get('pattern') or result.get('matte_pattern', '')
        nuke.message(f"Done! Matte baked in {secs}s.\n\n{output}{note}")
    else:
        nuke.message(f"NSVFX failed:\n{result.get('error', 'unknown')}")


def _update_group_read(node, result: dict) -> None:
    add_crypto_controls(node)
    node['nsvfx_final_exr_active'].setValue(bool(result.get('cryptomatte') and not result.get('refined_crypto_error')))
    pattern = str(result.get("matte_pattern") or "").replace(os.sep, "/")
    if not pattern:
        return
    first, last = int(result.get("first", 1)), int(result.get("last", 1))
    with node.begin():
        read = None
        for n in nuke.allNodes("Read"):
            if n.name() == "NSVFX_MATTE_READ":
                read = n
                break
        if read is None:
            read = nuke.nodes.Read()
            read.setName("NSVFX_MATTE_READ")
            for n in nuke.allNodes("Output"):
                n.setInput(0, read)
        read["file"].setValue(pattern)
        read["first"].setValue(first)
        read["last"].setValue(last)
        read["origfirst"].setValue(first)
        read["origlast"].setValue(last)
        read["colorspace"].setValue("linear")
        read["reload"].execute()

    if result.get('cryptomatte') and not result.get('refined_crypto_error'):
        _spawn_crypto_nodes(node, result)
    else:
        _spawn_output_read(node, pattern, first, last)
    from nsvfx_display import after_bake
    after_bake(node)


def _complete_bake(node, result):
    add_crypto_controls(node)
    request = result.get('export_request')
    want_exr = bool(request['enabled']) if request is not None else bool(node['nsvfx_export_exr'].value()) if 'nsvfx_export_exr' in node.knobs() else False
    want_refine = bool(request.get('refined')) if request is not None else bool(node['nsvfx_crypto_refine'].value())
    if want_exr and want_refine and not node['nsvfx_refine'].value():
        result['refined_crypto_error'] = 'Edge Refine was disabled during Bake. Enable it and export the existing Bake from EXR / Crypto.'
    elif want_exr and want_refine:
        try:
            from nsvfx_refine import export_refined_crypto
            result.update(export_refined_crypto(node, result))
        except Exception as exc:
            result['refined_crypto_error'] = str(exc)
            node['nsvfx_crypto_status'].setValue('Refined EXR failed; raw tracking kept: ' + str(exc))
    elif not want_exr:
        node['nsvfx_crypto_status'].setValue('EXR skipped for this Bake — export existing masks later if needed')
    _update_group_read(node, result)
    return result


def export_existing_crypto(node=None):
    node = node or _selected_nsvfx_node()
    if node is None:
        return
    add_crypto_controls(node)
    try:
        report = json.loads((Path(node['nsvfx_cache'].value())/'nsvfx_report.json').read_text(encoding='utf-8'))
        from nsvfx_refine import export_refined_crypto
        result = export_refined_crypto(node, report)
        _spawn_crypto_nodes(node, result)
        return result
    except Exception as exc:
        node['nsvfx_crypto_status'].setValue('Refined EXR failed: ' + str(exc))
        nuke.message('Refined EXR export failed:\n' + str(exc))


def _spawn_crypto_nodes(node, result):
    crypto = result['cryptomatte']
    add_crypto_controls(node)
    node['nsvfx_final_exr_active'].setValue(True)
    with node.parent():
        name = 'NSVFX_Crypto_EXR_' + node.name()
        read = nuke.toNode(name)
        if read is None:
            read = nuke.nodes.Read(name=name)
            read.setXYpos(node.xpos()+560, node.ypos())
        read['file'].setValue(str(crypto['pattern']).replace(os.sep, '/'))
        read['raw'].setValue(True)  # IDs are float data, never color transform them
        for key, value in (('first', result['first']), ('last', result['last']),
                           ('origfirst', result['first']), ('origlast', result['last'])):
            read[key].setValue(int(value))
        read['reload'].execute()
        refined = bool(crypto.get('refinement'))
        read['label'].setValue('ViTMatte → Cryptomatte EXR' if refined else 'Tracking masks → Cryptomatte EXR')
        read['tile_color'].setValue(DARK_CYAN)
        picker_name = 'NSVFX_Cryptomatte_' + node.name()
        picker = nuke.toNode(picker_name)
        new = picker is None
        if new:
            picker = nuke.nodes.Cryptomatte(name=picker_name)
            picker.setXYpos(read.xpos(), read.ypos()+120)
        picker.setInput(0, read)
        picker['cryptoLayer'].setValue(crypto.get('layer', 'cryptoNSVFX'))
        if new:
            picker['matteList'].setValue(', '.join(entry['name'] for entry in crypto['objects'].values()))
        picker['label'].setValue('Pick / Ctrl add objects — refined edges' if refined else 'Pick / Ctrl add objects — tracking masks')
        picker['tile_color'].setValue(DARK_CYAN)
    node['nsvfx_crypto_path'].setValue(str(crypto['pattern']).replace(os.sep, '/'))
    node['nsvfx_crypto_status'].setValue('EXR ready — per-object ViTMatte, float32 IDs / coverage' if refined else 'EXR ready — raw tracking masks (ViTMatte export disabled)')
    return read, picker


def _spawn_output_read(node, pattern: str, first: int, last: int) -> None:
    """Create/update a visible Read node for the matte in the Node Graph."""
    try:
        name = "NSVFX_Matte_" + node.name()
        target = None
        for r in nuke.allNodes("Read"):
            if r.name() == name:
                target = r
                break
        if target is None:
            target = nuke.nodes.Read()
            target.setName(name)
            target["tile_color"].setValue(DARK_CYAN)
            target.setXYpos(node.xpos() + 200, node.ypos())
            target["label"].setValue("NSVFX matte output")
        try:
            target["on_error"].setValue("black")
        except Exception:
            pass
        target["file"].setValue(pattern)
        target["first"].setValue(first)
        target["last"].setValue(last)
        target["origfirst"].setValue(first)
        target["origlast"].setValue(last)
        target["colorspace"].setValue("linear")
        target["reload"].execute()
    except Exception as exc:
        print("[NSVFX] could not create output Read: %s" % exc)


def open_cache_folder(node=None):
    node = node or _selected_nsvfx_node()
    if node is None:
        return
    cache = str(node["nsvfx_cache"].value() or "")
    if cache and Path(cache).is_dir():
        webbrowser.open(cache)
    else:
        webbrowser.open(str(get_cache_root()))


def open_exr_folder(node=None):
    node = node or _selected_nsvfx_node()
    if node is None:
        return
    path = str(node['nsvfx_crypto_path'].value() or '') if 'nsvfx_crypto_path' in node.knobs() else ''
    if path and Path(path).parent.is_dir():
        webbrowser.open(str(Path(path).parent))
    else:
        nuke.message('No final Cryptomatte EXR export yet. Bake or export existing masks first.')


# --------------------------------------------------------------------------
# Qt selection panel
# --------------------------------------------------------------------------

_PANEL_REF = {"panel": None}


def open_panel(node=None, mode=None, host=None):
    node = node or _selected_nsvfx_node()
    if node is None:
        return
    add_sam_controls(node)
    mode = mode or str(node['nsvfx_panel_mode'].value())
    existing = _PANEL_REF.get('panel')
    if existing is not None:
        try:
            if existing.busy():
                nuke.message('Finish the current NSVFX operation before opening another selection session. Dock / Float can move the existing session.')
                return
            if not existing.save_pending_reference():
                return
        except RuntimeError:
            existing = None
    if host is not None and not host.can_replace():
        return
    if not get_python():
        nuke.message("NSVFX AI engine not found. Run SETUP_NSVFX.cmd, or use NSVFX > Setup / Check installation.")
        return
    if not choose_sam(node):
        return
    has_input = sync_from_input(node)
    src = str(node["nsvfx_source"].value() or "").strip()
    if not src:
        nuke.message("Connect the node input to a plate Read first\n"
                     "(the source path is picked up automatically).")
        return

    # the panel always opens on the frame the user is parked on
    first_f, last_f = _frame_range(node)
    prompt_frame = int(min(max(int(nuke.frame()), first_f), last_f))
    try:
        node["nsvfx_prompt_frame"].setValue(prompt_frame)
    except Exception:
        pass
    cache_dir = Path(str(node["nsvfx_cache"].value() or _shot_cache_dir(src)))
    frame_dir = cache_dir / "_panel"
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_png = frame_dir / f"frame_{prompt_frame:04d}.png"

    upstream = node.input(0)
    if upstream is None:
        nuke.message("The node needs an input (connect it to the plate).")
        return
    write = None
    try:
        write = nuke.nodes.Write(file=str(frame_png).replace(os.sep, "/"), file_type="png")
        write.setInput(0, upstream)
        nuke.execute(write, prompt_frame, prompt_frame)
    except Exception as exc:
        nuke.message(f"Could not render the panel frame:\n{exc}")
        return
    finally:
        if write is not None:
            nuke.delete(write)
    if not frame_png.is_file():
        nuke.message("Frame render failed — make sure the input reads on this frame.")
        return

    import nsvfx_panel  # noqa: F401  (package module on plugin path)
    job = _read_knobs(node)
    job["output_dir"] = str(cache_dir)
    panel = nsvfx_panel.NSVFXPanel(
        node_name=node.fullName(),
        image_path=str(frame_png),
        job=job,
        python_exe=get_python(),
        backend=backend_script(),
        on_bake_done=lambda result: _on_panel_bake_done(node, result),
        render_frame=lambda number: _render_panel_frame(node, number, frame_dir),
        refine_preview=(lambda mask, number: _render_refined_preview(node, mask, number, frame_dir))
                       if node.node('NSVFX_EDGE_REFINE') is not None else None,
        prepare_bake=lambda data: _prepare_bake_input(node, data),
    )
    import nsvfx_dock
    try:
        if mode == 'Docked':
            if not nsvfx_dock.dock_widget(panel, host):
                panel.deleteLater()
                return
        else:
            nsvfx_dock.float_widget(panel)
    except Exception as exc:
        panel.deleteLater()
        nuke.message('Could not open the docked selection panel:\n' + str(exc) + '\nChoose Floating in the Workflow tab if needed.')
        return
    if existing is not None and existing is not panel:
        nsvfx_dock.retire_widget(existing)
    _PANEL_REF["panel"] = panel  # keep alive


def _render_refined_preview(node, mask, number, frame_dir):
    from nsvfx_refine import render_preview
    return render_preview(node, mask, int(number), frame_dir)


def _prepare_bake_input(node, job):
    """A reformatted plate must track in the same pixels the artist picked."""
    plate = node.input(0)
    source = _upstream_file_node(node)
    if plate is None or source is None:
        return job
    if (plate.width(), plate.height()) == (source.width(), source.height()):
        return job
    import uuid
    # Fresh directory prevents frames from a previous format leaking in.
    folder = Path(job['output_dir']) / '_input' / uuid.uuid4().hex[:10]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'plate.####.png'
    write = None
    try:
        with node.parent():
            write = nuke.nodes.Write(file=str(path).replace(os.sep, '/'), file_type='png')
        write.setInput(0, plate)
        write['channels'].setValue('rgb')
        nuke.execute(write, int(job['first']), int(job['last']))
    finally:
        if write is not None:
            nuke.delete(write)
    result = dict(job, input=str(path), fps=float(nuke.root()['fps'].value()))
    result['input_geometry'] = {'width': plate.width(), 'height': plate.height(), 'staged_by_nuke': True}
    return result


def _render_panel_frame(node, number, frame_dir):
    path = frame_dir / f"frame_{int(number):04d}.png"
    upstream = node.input(0)
    if upstream is None:
        raise ValueError("Connect a plate first")
    write = None
    try:
        write = nuke.nodes.Write(file=str(path).replace(os.sep, "/"), file_type="png")
        write.setInput(0, upstream)
        nuke.execute(write, int(number), int(number))
    finally:
        if write is not None:
            nuke.delete(write)
    if not path.is_file():
        raise ValueError(f"Frame {number} could not be rendered")
    return str(path)


def _on_panel_bake_done(node, result: dict) -> None:
    return nuke.executeInMainThreadWithResult(lambda: _complete_bake(node, result))
