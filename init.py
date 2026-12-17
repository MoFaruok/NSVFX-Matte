"""Register bundled Nuke-only edge assets without importing the AI runtime."""
from pathlib import Path
import nuke

_edge = Path(__file__).resolve().parent / "edge_refine"
if _edge.is_dir():
    nuke.pluginAddPath(str(_edge).replace("\\", "/"))
_weights = Path(__file__).resolve().parent / 'Nuke/Model/ViTMatte'
if _weights.is_dir():
    nuke.pluginAddPath(str(_weights).replace('\\', '/'))
