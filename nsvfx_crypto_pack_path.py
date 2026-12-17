"""Frame pattern resolution shared with Nuke, without external binary imports."""
import re


def frame_path(pattern, frame):
    pattern = re.sub(r'#+', lambda match: f'{int(frame):0{len(match.group())}d}', str(pattern))
    return re.sub(r'%0(\d+)d', lambda match: f'{int(frame):0{int(match.group(1))}d}', pattern)
