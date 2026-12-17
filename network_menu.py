"""Local menu-phase loader; explicitly executes the shared NSVFX menu."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
import nuke


def load_network_menu():
    log = Path(__file__).with_name('network_status.log')
    try:
        settings = json.loads(Path(__file__).with_name('server.json').read_text(encoding='utf-8-sig'))
        server = Path(settings['server_root'])
        path = server / 'menu.py'
        if not path.is_file():
            raise OSError('Shared menu.py is unavailable. Check the server connection.')
        if str(server) in sys.path:
            sys.path.remove(str(server))
        sys.path.insert(0, str(server))
        name = '_nsvfx_network_roto_menu'
        spec = importlib.util.spec_from_file_location(name, str(path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        if getattr(module, '_nsvfx', None) is None:
            raise RuntimeError('NSVFX Python integration did not import; see the Nuke Script Editor.')
        nodes = nuke.menu('Nodes')
        studio = nodes.findItem('NSVFX')
        submenu = studio.findItem('NSVFX') if studio is not None else None
        command = submenu.findItem('NSVFX Matte (AI Roto)') if submenu is not None else None
        if command is None:
            raise RuntimeError('The NSVFX Matte command is missing from the built-in Nodes menu.')
        message = ('MENU OK v2: Nodes > NSVFX > NSVFX > NSVFX Matte (AI Roto)'
                   '\nNuke: %s; user: %s; home: %s; icon: %s' % (
                       getattr(nuke, 'NUKE_VERSION_STRING', 'unknown'),
                       os.environ.get('USERNAME', 'unknown'), Path.home(),
                       getattr(module, '_icon', 'unknown')))
    except Exception:
        message = 'MENU FAILED:\n' + traceback.format_exc()
    try:
        with log.open('a', encoding='utf-8') as stream:
            stream.write(message + '\n')
    except OSError:
        pass
    nuke.tprint('[NSVFX Network] ' + message)


load_network_menu()
