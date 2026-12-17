"""Tiny local Nuke link. The full NSVFX package remains on the file server."""
import json
import os
from pathlib import Path
import re
import sys
import traceback
import nuke

_LINK_ROOT = Path(__file__).resolve().parent


def _status(message):
    try:
        (_LINK_ROOT / 'network_status.log').write_text(message + '\n', encoding='utf-8')
    except OSError:
        pass
    nuke.tprint('[NSVFX Network] ' + message)


def load_network_package():
    try:
        settings = json.loads((_LINK_ROOT / 'server.json').read_text(encoding='utf-8-sig'))
        server = Path(settings['server_root'])
        if not (server / 'menu.py').is_file() or not (server / 'runtime/python.exe').is_file():
            raise OSError('NSVFX server package is unavailable. Check the network/share connection.')
        safe = lambda text: re.sub(r'[^a-zA-Z0-9_.-]', '_', str(text))[:80] or 'unknown'
        computer = safe(os.environ.get('COMPUTERNAME', 'computer'))
        user = safe(os.environ.get('USERNAME', 'user'))
        cache = Path(settings['cache_root']) / safe(settings.get('tool_id', 'roto')) / computer / user
        temp = cache / '_temp'
        temp.mkdir(parents=True, exist_ok=True)
        os.environ['NSVFX_CACHE_ROOT'] = str(cache)
        os.environ['NSVFX_WORKER_TEMP'] = str(temp)
        os.environ['NSVFX_MODELS_ROOT'] = str(server / 'Nuke/Model')
        if str(server) not in sys.path:
            sys.path.insert(0, str(server))
        nuke.pluginAddPath(str(server).replace('\\', '/'))
        _status('INIT OK: shared package and workstation cache are available.')
        return True
    except Exception:
        _status('INIT FAILED:\n' + traceback.format_exc())
        return False


load_network_package()
