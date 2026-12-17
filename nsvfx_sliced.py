"""Optional SAHI scans. No model downloads or changes to the ComfyUI environment."""
from pathlib import Path
import sys
import numpy as np


def activate_runtime():
    runtime = Path(__file__).parent/'engines'/'sahi_runtime'
    if not (runtime/'sahi/__init__.py').is_file():
        raise RuntimeError('SAHI runtime is missing. Disable Small / distant objects or restore engines/sahi_runtime.')
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))


def records(predictions, width, height, classes=None):
    """SAHI returns source-image coordinates, never stretch tile masks to plate size."""
    allowed = None if classes is None else set(classes)
    ordered = sorted(predictions, key=lambda p: (-float(p.score.value), p.category.id, p.bbox.to_xyxy()))
    for prediction in ordered:
        if allowed is not None and prediction.category.id not in allowed:
            continue
        box = np.asarray(prediction.bbox.to_xyxy(), dtype=np.float64)
        if not np.isfinite(box).all() or box.shape != (4,):
            raise ValueError('SAHI returned invalid source-image box coordinates')
        box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        mask = None
        if prediction.mask is not None:
            mask = np.asarray(prediction.mask.bool_mask)
            if mask.shape != (height, width):
                raise ValueError(f'SAHI mask coordinates are not on the original plate: {mask.shape}')
            mask = mask.astype(np.uint8)
        yield {'label': str(prediction.category.name), 'conf': float(prediction.score.value),
               'box': box.tolist(), 'mask': mask}


def scene_priority(item, height):
    """Prefer larger screen coverage, with a small weight for the lower frame."""
    x1, y1, x2, y2 = item['box']
    area = max(0., x2-x1) * max(0., y2-y1)
    return -area * (.8 + .2 * min(1., max(0., y2/height))), -item['conf']


def deduplicate_instances(instances, width, height, containment_threshold=.90, *, concept_scan=False):
    """Discard contained tile fragments using actual masks, not touching boxes.

    Keep full-instance masks before smaller fragments. Distinct visible masks
    remain independent even when their bounding boxes strongly overlap.
    """
    import cv2
    compact = []
    for item in instances:
        mask = item.get('mask')
        if mask is None:
            raise ValueError('SAHI segmentation did not return an instance mask')
        mask = (np.asarray(mask) > .5).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        if not w or not h:
            continue
        compact.append(dict(item, mask=mask[y:y+h, x:x+w].copy(),
                            origin=(x, y), area=int(mask.sum())))
    straps = {'belt', 'tactical belt', 'rifle sling', 'black rifle sling strap'}
    props = straps | {'rifle', 'holster', 'pistol holster', 'utility pouch', 'magazine pouch'}
    accepted = []
    def priority(item):
        if concept_scan:
            # Favor a specific accessory name over a weaker generic guess.
            score = item['conf'] + (.20 if item['label'] in ('holster', 'pistol holster') else 0.)
            return -score, -item['area'], item['label']
        return item.get('source') != 'full_frame', -item['area'], -item['conf'], item['label']

    for item in sorted(compact, key=priority):
        x, y = item['origin']
        h, w = item['mask'].shape
        duplicate = False
        for other in accepted:
            same_label = other['label'] == item['label']
            if not same_label and not (concept_scan and item['label'] in props and other['label'] in props):
                continue
            ox, oy = other['origin']
            oh, ow = other['mask'].shape
            left, top = max(x, ox), max(y, oy)
            right, bottom = min(x+w, ox+ow), min(y+h, oy+oh)
            if right <= left or bottom <= top:
                continue
            a = item['mask'][top-y:bottom-y, left-x:right-x]
            b = other['mask'][top-oy:bottom-oy, left-ox:right-ox]
            intersection = int(np.count_nonzero(a & b))
            containment = intersection/max(1, min(item['area'], other['area']))
            iou = intersection/max(1, item['area']+other['area']-intersection)
            # A tile may show just a torso inside a complete full-frame person.
            # Use the original mask overlap so adjacent people remain separate.
            threshold = (.72 if other.get('source') == 'full_frame'
                         and item.get('source') == 'tile' else containment_threshold)
            if not same_label:
                duplicate = iou >= .82
            elif concept_scan:
                similar_size = min(item['area'], other['area']) >= .50 * max(item['area'], other['area'])
                confident_strap = (item['label'] in straps and containment >= .95
                                   and other['conf'] - item['conf'] >= .15)
                duplicate = iou >= .65 or confident_strap or (similar_size and containment >= containment_threshold)
            else:
                duplicate = containment >= threshold or iou >= .65
            if duplicate:
                if not same_label:
                    aliases = other.setdefault('alternate_labels', [])
                    if item['label'] not in aliases:
                        aliases.append(item['label'])
                break
        if not duplicate:
            accepted.append(item)
    def expand():
        for item in sorted(accepted, key=lambda item: scene_priority(item, height)):
            x, y = item['origin']
            h, w = item['mask'].shape
            mask = np.zeros((height, width), np.uint8)
            mask[y:y+h, x:x+w] = item['mask']
            yield {k: v for k, v in dict(item, mask=mask).items() if k not in ('origin', 'area')}
    return expand(), {'proposals': len(compact), 'instances': len(accepted),
                      'discarded_tile_fragments': len(compact)-len(accepted)}


def touches_internal_edge(box, shape, shift, full_shape):
    """A truncated tile torso is not a new instance. Plate-edge objects remain."""
    h, w = shape[:2]
    full_h, full_w = full_shape[:2]
    sx, sy = shift
    margin = max(2., .008*max(h, w))
    x1, y1, x2, y2 = box
    return ((sx > 0 and x1 <= margin) or (sy > 0 and y1 <= margin) or
            (sx+w < full_w and x2 >= w-margin) or
            (sy+h < full_h and y2 >= h-margin))


def sliced_instances(bgr, yolo, confidence, device, options, classes=None, progress=None, full_frame=()):
    activate_runtime()
    import cv2
    import sahi
    from sahi.models.ultralytics import UltralyticsDetectionModel
    from sahi.predict import get_sliced_prediction
    h, w = bgr.shape[:2]
    size = int(options.get('slice_size', 1024))
    overlap = float(options.get('overlap', .2))
    if not 256 <= size <= 2048 or not 0 <= overlap <= .5:
        raise ValueError('SAHI slice size must be 256–2048; overlap must be 0–0.5')
    if str(getattr(yolo, 'task', '')) != 'segment':
        raise ValueError('Choose a YOLO segmentation (-seg.pt) model for SAHI object masks')
    class CompleteTileModel(UltralyticsDetectionModel):
        rejected_fragments = 0
        def _create_object_prediction_list_from_original_predictions(self, *args, **kwargs):
            super()._create_object_prediction_list_from_original_predictions(*args, **kwargs)
            for index, predictions in enumerate(self._object_prediction_list_per_image):
                complete = []
                for prediction in predictions:
                    shift = (prediction.bbox.shift_x, prediction.bbox.shift_y)
                    if touches_internal_edge(prediction.bbox.to_xyxy(), self._original_shapes[index], shift, (h, w)):
                        self.rejected_fragments += 1
                    else:
                        complete.append(prediction)
                self._object_prediction_list_per_image[index] = complete
    adapter = CompleteTileModel(model=yolo, confidence_threshold=confidence,
                                       device=device, image_size=size, load_at_init=True)
    # Native model supplied above: no .from_pretrained or automatic downloads.
    result = get_sliced_prediction(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), adapter,
        slice_height=min(size, h), slice_width=min(size, w),
        overlap_height_ratio=overlap, overlap_width_ratio=overlap,
        perform_standard_pred=False, postprocess_type='NMS',
        postprocess_match_metric='IOU', postprocess_match_threshold=.65,
        postprocess_class_agnostic=False, force_postprocess_type=True,
        batch_size=1, verbose=0, progress_callback=progress)
    from itertools import chain
    tile_instances = (dict(item, source='tile') for item in records(result.object_prediction_list, w, h, classes))
    instances, deduplication = deduplicate_instances(chain(full_frame, tile_instances), w, h)
    metadata = {'enabled': True, 'version': sahi.__version__, 'slice_size': size,
                'overlap': overlap, 'full_frame_pass': True,
                'merge': 'class-aware NMS IoU 0.65; mask containment 0.90 / mask IoU 0.65',
                'deduplication': deduplication,
                'discarded_internal_edge_fragments': adapter.rejected_fragments,
                'tile_policy': 'Full-frame objects plus complete tile instances; actual plate-edge clipping is allowed',
                'limitation': 'Small-object proposals only; inspect duplicates, partial bodies and missed classes before adding IDs.'}
    return instances, metadata
