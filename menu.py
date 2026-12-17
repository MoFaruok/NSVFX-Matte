# NSVFX menu.py
# Register on Nuke's built-in Nodes menu, under the NSVFX studio button.

import nuke
import os
from pathlib import Path
import shutil
from nsvfx_config import matte_only
_icon_source = Path(__file__).resolve().parent / 'NSVFX_icon.png'
_icon = str(_icon_source)
# Qt loads the toolbar artwork locally, even when the engine is on a UNC share.
if os.environ.get('NSVFX_CACHE_ROOT'):
    try:
        _icon_local = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'NSVFX' / 'icons' / _icon_source.name
        _icon_local.parent.mkdir(parents=True, exist_ok=True)
        if not _icon_local.is_file() or _icon_local.read_bytes() != _icon_source.read_bytes():
            shutil.copyfile(str(_icon_source), str(_icon_local))
        _icon = str(_icon_local).replace('\\', '/')
    except OSError as _icon_copy_error:
        nuke.tprint('[NSVFX] local toolbar icon copy skipped: %s' % _icon_copy_error)

try:
    import nsvfx_nuke as _nsvfx
    nuke.tprint("[NSVFX] backend module loaded.")
except Exception as _err:
    nuke.tprint("[NSVFX] WARNING: could not import nsvfx_nuke: %s" % _err)
    _nsvfx = None


if _nsvfx is not None:
    # Repair saved projects that still reference the old oversized artwork.
    try:
        _previous_icon_callback = getattr(nuke, '_nsvfx_icon_callback', None)
        if _previous_icon_callback is not None:
            nuke.removeOnScriptLoad(_previous_icon_callback)
        nuke._nsvfx_icon_callback = _nsvfx.repair_node_icons
        nuke.addOnScriptLoad(nuke._nsvfx_icon_callback)
        _nsvfx.repair_node_icons()
    except Exception as _icon_error:
        nuke.tprint('[NSVFX] icon migration skipped: %s' % _icon_error)
    try:
        import nsvfx_dock
        nsvfx_dock.register()
    except Exception as _dock_error:
        nuke.tprint('[NSVFX] dock registration failed: %s' % _dock_error)
    _toolbar = nuke.menu("Nodes")
    _studio = _toolbar.findItem('NSVFX')
    if _studio is None:
        _studio = _toolbar.addMenu('NSVFX', icon=_icon)
    _m = _studio.findItem('NSVFX') or _studio.addMenu('NSVFX', icon=_icon)
    _where = 'NSVFX/NSVFX'

    def _add_command(label, command, **kwargs):
        if _m.findItem(label) is None:
            _m.addCommand(label, command, **kwargs)

    _add_command(
        "NSVFX Matte (AI Roto)",
        "import nsvfx_nuke; nsvfx_nuke.create_nsvfx_node()",
        icon=_icon,
    )
    _add_command(
        "Open NSVFX Panel (selected node)",
        "import nsvfx_nuke; nsvfx_nuke.open_panel()",
        icon=_icon,
    )
    _add_command(
        "Open NSVFX Cache Folder",
        "import nsvfx_nuke; nsvfx_nuke.open_cache_folder()",
    )
    _add_command("Setup / Check installation", "import nsvfx_nuke; nsvfx_nuke.open_setup()")
    _add_command("Show red overlay", "import nsvfx_nuke,nsvfx_display; _n=nsvfx_nuke._selected_nsvfx_node(); _n and nsvfx_display.show_red(_n)")
    _add_command("Show matte (white / black)", "import nsvfx_nuke,nsvfx_display; _n=nsvfx_nuke._selected_nsvfx_node(); _n and nsvfx_display.show_matte(_n)")
    nuke.tprint("[NSVFX] menu registered at %s." % _where)
