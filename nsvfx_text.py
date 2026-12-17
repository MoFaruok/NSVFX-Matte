"""Explicit text-to-all-instances search and stable selection merging."""
import copy
import re
from nsvfx_selection import references, save_reference
from nsvfx_instances import crypto_name

ALIASES = {'human': 'person', 'humans': 'person', 'people': 'person', 'persons': 'person',
           'بشر': 'person', 'البشر': 'person', 'اشخاص': 'person', 'أشخاص': 'person', 'الناس': 'person',
           'بندقية': 'rifle', 'البندقية': 'rifle', 'بنادق': 'rifle', 'rifles': 'rifle',
           'سلاح': 'gun', 'السلاح': 'gun', 'أسلحة': 'gun'}
IDENTITY_LABELS = {'person wearing a tactical vest': 'person',
                   'tow person wearing a tactical vest': 'person',
                   'black rifle sling strap': 'rifle sling'}


def concepts(text):
    result = []
    for part in re.split(r'[,،;]+', str(text).strip().lower()):
        part = re.sub(r'^(all|every|the|كل)\s+', '', part.strip()).strip()
        part = ALIASES.get(part, part)
        if part and part not in result:
            result.append(part)
    return result


def class_ids(text, names):
    requested = concepts(text)
    if not requested:
        return None
    names = names if isinstance(names, dict) else dict(enumerate(names))
    available = {str(name).lower(): int(index) for index, name in names.items()}
    missing = [name for name in requested if name not in available]
    if missing:
        raise ValueError('Text search in the installed YOLO model does not support: ' + ', '.join(missing)
                         + '. Use Points / Box for these objects; no substitute model was used.')
    return [available[name] for name in requested]


def box_iou(a, b):
    if not a or not b:
        return 0.0
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    total = max(0, a[2]-a[0])*max(0, a[3]-a[1]) + max(0, b[2]-b[0])*max(0, b[3]-b[1])-intersection
    return intersection/max(total, 1e-9)


def merge_detections(objects, detections, frame, base_frame, query=None):
    """A new explicit search includes every match; old nonmatches are retained disabled."""
    objects = copy.deepcopy(objects)
    matches = []
    for index, det in enumerate(detections):
        label = IDENTITY_LABELS.get(det['label'], det['label'])
        aliases = det.get('alternate_labels', ())
        for obj_index, obj in enumerate(objects):
            frames = references(obj, base_frame)
            ref = frames.get(int(frame)) or (frames[min(frames, key=lambda n: abs(n-int(frame)))] if frames else {})
            previous_label = ref.get('detection_label')
            same_label = not previous_label or IDENTITY_LABELS.get(previous_label, previous_label) == label
            if not same_label and previous_label not in aliases:
                continue
            box = ref.get('detection_box') or next(iter(ref.get('boxes') or []), None)
            score = box_iou(det.get('box'), box)
            if score >= (.5 if same_label else .82):
                matches.append((score, same_label, index, obj_index))
    assigned, used = {}, set()
    for score, same_label, index, obj_index in sorted(matches, reverse=True):
        if index not in assigned and obj_index not in used:
            assigned[index] = obj_index
            used.add(obj_index)
    excluded = {obj['obj_id'] for obj in objects
                if query and obj.get('search_query') == query and not obj.get('enabled', True)}
    for obj in objects:
        obj['enabled'] = False
    next_id = max([int(obj['obj_id']) for obj in objects] + [0])+1
    bindings = {}
    for index, det in enumerate(detections):
        obj_index = assigned.get(index)
        if obj_index is None:
            obj = {'obj_id': next_id, 'name': f"{det['label']}_{next_id}"}
            next_id += 1
            obj_index = len(objects)
            objects.append(obj)
        else:
            obj = objects[obj_index]
        old_ref = references(obj, base_frame).get(int(frame), {})
        others = [other for i, other in enumerate(detections) if i != index and other['label'] == det['label']]
        selection = {'points': old_ref.get('points') or [], 'labels': old_ref.get('labels') or [], 'boxes': [],
                     'mask_png': det['mask_png'], 'sam_refine': det.get('sam_refine', True), 'detection_box': det['box'],
                     'detection_label': det['label'], 'exclude_boxes': [other['box'] for other in others],
                     'exclude_masks': [other['mask_png'] for other in others if other.get('mask_png')]}
        obj = save_reference(obj, frame, selection, base_frame)
        obj['enabled'] = obj['obj_id'] not in excluded
        obj.setdefault('crypto_name', crypto_name(obj))
        objects[obj_index] = obj
        bindings[index] = int(obj['obj_id'])
    return objects, bindings
