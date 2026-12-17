"""Optional YOLO identity/box review alongside SAM; never replaces SAM masks.

Every run owns a fresh tracker. Identity binding requires unambiguous overlap
with artist reference masks. Later detections are proposals requiring review,
not proof of identity, and are never fed back into SAM automatically.
"""
import json
from pathlib import Path

TRACKERS = {"Off": None, "ByteTrack": "bytetrack", "BoT-SORT": "botsort"}


def settings(job):
    opts = dict(job.get("tracking_assist") or {})
    name = str(opts.get("tracker") or "Off")
    if name not in TRACKERS:
        raise ValueError("YOLO tracking: choose Off, ByteTrack or BoT-SORT")
    return dict(opts, tracker=name, smoothing_radius=max(0, min(8, int(opts.get("smoothing_radius", 4)))))


def preflight(job):
    import importlib.util
    opts = settings(job)
    if opts['tracker'] == 'Off':
        return
    if importlib.util.find_spec('lap') is None:
        raise RuntimeError('YOLO tracking needs the lap package in the AI Python. Automatic installation is disabled.')
    from nsvfx_sam import yolo_selection
    checkpoint = str(job.get('detect_model') or yolo_selection())
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError('Choose an installed YOLO segmentation model for tracking assist')


def tracker_config(name, path):
    """Explicit local config; appearance weights/downloads are disabled."""
    if name not in TRACKERS or name == "Off":
        raise ValueError("Choose ByteTrack or BoT-SORT")
    config = {"tracker_type": TRACKERS[name], "track_high_thresh": .25,
              "track_low_thresh": .1, "new_track_thresh": .25, "track_buffer": 30,
              "match_thresh": .8, "fuse_score": True}
    if name == "BoT-SORT":
        config.update(gmc_method="sparseOptFlow", proximity_thresh=.5,
                      appearance_thresh=.8, with_reid=False, model="auto")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # JSON is valid YAML, and keeps this small config dependency-free.
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return str(path)


def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    area = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return area / max(aa + bb - area, 1e-9)


def mask_box(mask, width, height):
    import numpy as np
    ys, xs = np.where(np.asarray(mask).squeeze() > .5)
    if not len(xs):
        return None
    h, w = mask.shape[:2]
    return [float(xs.min()) * width / w, float(ys.min()) * height / h,
            float(xs.max() + 1) * width / w, float(ys.max() + 1) * height / h]


def center_offset(matte_box, track_box):
    """Relative center offset in units of the tracked box width and height."""
    return [(matte_box[axis] + matte_box[axis + 2] - track_box[axis] - track_box[axis + 2])
            / (2 * max(1, track_box[axis + 2] - track_box[axis])) for axis in (0, 1)]


def reference_scores(reference, detections):
    """Compare actual segmentation coverage, not just surrounding boxes."""
    import cv2
    import numpy as np
    scores = []
    target = np.asarray(reference).squeeze() > .5
    h, w = target.shape
    scale = min(1., 384 / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    target = cv2.resize(target.astype('uint8'), size, interpolation=cv2.INTER_NEAREST) > 0
    for det in detections:
        mask = det.get('_mask')
        if mask is None:
            continue
        candidate = cv2.resize(np.asarray(mask).squeeze().astype('float32'), size,
                               interpolation=cv2.INTER_NEAREST) > .5
        score = float(np.logical_and(target, candidate).sum()) / max(1, int(np.logical_or(target, candidate).sum()))
        scores.append((score, det['key']))
    return sorted(scores, reverse=True)


def bind_references(anchor_scores, min_iou=.5, margin=.12):
    bindings, reasons = {}, {}
    for oid, anchors in anchor_scores.items():
        winners, failed = [], False
        for _index, scores in sorted(anchors.items()):
            if not scores or scores[0][0] < min_iou or (len(scores) > 1 and scores[0][0] - scores[1][0] < margin):
                failed = True
                continue
            winners.append(scores[0][1])
        if failed or not winners:
            reasons[str(oid)] = 'No unambiguous YOLO match on every reference; SAM kept unchanged'
        elif len(set(winners)) != 1:
            reasons[str(oid)] = 'YOLO identity differs between artist references; SAM kept unchanged'
        else:
            bindings[oid] = winners[0]
    return bindings, reasons


def smooth_boxes(records, radius):
    """Offline centered smoothing within consecutive portions of one ID only."""
    import numpy as np
    tracks = {}
    for row in records:
        row['box_smoothed'] = list(row['box'])
        tracks.setdefault(row['key'], []).append(row)
    for rows in tracks.values():
        chunks, chunk = [], []
        for row in sorted(rows, key=lambda r: r['index']):
            if chunk and (row['index'] != chunk[-1]['index'] + 1 or row['frame'] != chunk[-1]['frame'] + 1):
                chunks.append(chunk)
                chunk = []
            chunk.append(row)
        if chunk:
            chunks.append(chunk)
        for chunk in chunks:
            for i, row in enumerate(chunk):
                row['box_smoothed'] = np.mean([r['box'] for r in chunk[max(0, i-radius):i+radius+1]], axis=0).tolist()
    return records


def shot_signature(frame):
    import cv2
    small = cv2.resize(frame, (64, 36))
    hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256]*3)
    cv2.normalize(hist, hist, 1., 0., cv2.NORM_L1)
    return small, hist


def hard_cut(previous, current):
    import cv2
    import numpy as np
    return (cv2.compareHist(previous[1], current[1], cv2.HISTCMP_BHATTACHARYYA) > .75
            and float(np.abs(previous[0].astype('float32') - current[0]).mean()) > 50)


def reset_yolo(model):
    for tracker in getattr(getattr(model, 'predictor', None), 'trackers', []):
        tracker.reset()


def write_box_preview(info, observations, bindings, objects, path, iter_frames):
    """Diagnostic tracking video, explicitly not the production matte."""
    import cv2
    from nsvfx_instances import color_rgb
    w, h = int(info['width']), int(info['height'])
    scale = min(1., 960/max(w, h))
    pw, ph = max(2, int(w*scale)//2*2), max(2, int(h*scale)//2*2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), float(info.get('fps') or 24), (pw*2, ph))
    if not writer.isOpened():
        writer.release()
        return None
    by_frame = {}
    for row in observations:
        by_frame.setdefault(row['index'], []).append(row)
    names = {int(o['obj_id']): o.get('name', str(o['obj_id'])) for o in objects}
    artist_id = {key: oid for oid, key in bindings.items()}
    try:
        for index, frame in iter_frames(info):
            left = cv2.resize(frame, (pw, ph))
            right = left.copy()
            for row in by_frame.get(index, []):
                oid = artist_id.get(row['key'])
                if bindings and oid is None:
                    continue
                color = color_rgb(oid or row['track_id'])[::-1]
                label = names.get(oid, row['label']) + ' ID ' + row['key']
                for image, field in ((left, 'box'), (right, 'box_smoothed')):
                    x1, y1, x2, y2 = row[field]
                    a, b = (int(x1*pw/w), int(y1*ph/h)), (int(x2*pw/w), int(y2*ph/h))
                    cv2.rectangle(image, a, b, color, 2)
                    cv2.putText(image, label, (a[0], max(24, a[1]-5)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
            for image, title in ((left, 'Tracked boxes'), (right, 'Tracked + box smoothing')):
                cv2.rectangle(image, (0, 0), (pw, 28), (20, 20, 20), -1)
                cv2.putText(image, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
            writer.write(cv2.hconcat([left, right]))
    finally:
        writer.release()
    return str(path)


def review_masks(observations, bindings, objects, results, info):
    """Advisory flags only: never mutate results, fill masks or switch IDs."""
    from bisect import bisect_left

    by_key_frame = {(r['key'], r['index']): r for r in observations}
    reviews = []
    width, height = info['width'], info['height']
    for obj in objects:
        oid = int(obj['obj_id'])
        if oid not in bindings:
            continue
        anchors = obj.get('_keyframe_masks') or {}
        anchor_offsets = {}
        for index, mask in anchors.items():
            row = by_key_frame.get((bindings[oid], index))
            if row and row['confidence'] >= .5:
                box = mask_box(mask, width, height)
                if box is not None:
                    anchor_offsets[index] = center_offset(box, row['box'])
        calibrated = sorted(anchor_offsets)
        for index, number in enumerate(info['frame_numbers']):
            if index in anchors:
                continue
            row = by_key_frame.get((bindings[oid], index))
            if not row:
                continue  # YOLO missing is not evidence that SAM is wrong.
            mask = results.get(index, {}).get(oid)
            box = mask_box(mask, width, height) if mask is not None else None
            reason = 'SAM mask missing while YOLO sees the bound track' if box is None else None
            drift = None
            if box is not None:
                if overlap(box, row['box']) < .15:
                    reason = 'SAM and the bound YOLO track disagree; check target identity'
                elif calibrated and row['confidence'] >= .5:
                    insert = bisect_left(calibrated, index)
                    near = min(calibrated[max(0, insert - 1):insert + 1], key=lambda n: abs(n - index))
                    offset = center_offset(box, row['box'])
                    drift = [round(a - b, 4) for a, b in zip(offset, anchor_offsets[near])]
                    if max(map(abs, drift)) >= .25:
                        reason = 'Matte center drifted from the tracked object; check the mask and identity'
            if reason:
                review = {'obj_id': oid, 'frame': int(number), 'index': index,
                    'track_key': row['key'], 'class': row['label'], 'confidence': row['confidence'],
                    'box': list(row['box']), 'box_smoothed': list(row['box_smoothed']), 'reason': reason}
                if drift is not None:
                    review['center_drift_box_fraction'] = drift
                reviews.append(review)
    return reviews


def run_assist(job, info, objects, sam_masks, out_dir, read_frame, iter_frames, progress=None, model_factory=None):
    """Scan chronological frames; detect gaps/cuts; produce reviewed suggestions."""
    import gc
    import importlib.util
    import cv2
    import numpy as np
    opts = settings(job)
    if opts['tracker'] == 'Off':
        return {'enabled': False, 'tracker': 'Off'}
    preflight(job)
    if model_factory is None:
        from ultralytics import YOLO
        model_factory = YOLO
    from nsvfx_sam import yolo_selection
    checkpoint = str(job.get('detect_model') or yolo_selection())
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError('Choose an installed YOLO segmentation model for tracking assist')
    folder = Path(out_dir) / 'tracking_assist'
    config = tracker_config(opts['tracker'], folder / 'tracker.yaml')
    model = model_factory(checkpoint)
    w, h = int(info['width']), int(info['height'])
    anchor_scores = {int(o['obj_id']): {} for o in objects}
    anchors = {}
    for obj in objects:
        for index, mask in (obj.get('_keyframe_masks') or {}).items():
            anchors.setdefault(int(index), []).append((int(obj['obj_id']), mask))
    observations, resets = [], []
    segment, previous, last_number = 0, None, None
    predict_args = dict(conf=.1, imgsz=int(job.get('detect_imgsz', 1280)), retina_masks=True,
                        device=str(job.get('device') or 'cuda'), verbose=False)
    try:
        for index, frame in iter_frames(info):
            number = int(info['frame_numbers'][index])
            signature = shot_signature(frame)
            gap = last_number is not None and number != last_number + 1
            cut = previous is not None and hard_cut(previous, signature)
            if gap or cut:
                reset_yolo(model)
                segment += 1
                resets.append({'frame': number, 'reason': 'frame gap' if gap else 'possible hard cut'})
            output = model.track(frame, tracker=config, persist=True, **predict_args)
            result = output[0] if output else None
            detections = []
            if result is not None and result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.cpu().numpy().astype(int)
                classes = result.boxes.cls.cpu().numpy().astype(int)
                scores = result.boxes.conf.cpu().numpy()
                masks = (result.masks.data.cpu().numpy()
                         if index in anchors and getattr(result, 'masks', None) is not None else None)
                for k, track_id in enumerate(ids):
                    x1, y1, x2, y2 = map(float, boxes[k])
                    record = {'key': f'{segment}:{track_id}', 'track_id': int(track_id), 'segment': segment,
                        'index': int(index), 'frame': number, 'box': [x1, y1, x2, y2],
                        'center_normalized': [(x1 + x2) / w - 1, 1 - (y1 + y2) / h],
                        'class_id': int(classes[k]), 'label': str(result.names.get(int(classes[k]), classes[k])),
                        'confidence': round(float(scores[k]), 4)}
                    observations.append(record)
                    detections.append(dict(record, _mask=masks[k] if masks is not None and k < len(masks) else None))
            for oid, reference in anchors.get(index, []):
                anchor_scores[oid][index] = reference_scores(reference, detections)
            previous, last_number = signature, number
            if progress:
                progress(index + 1, len(info['frame_numbers']), 'YOLO ' + opts['tracker'] + ' review')
        smooth_boxes(observations, opts['smoothing_radius'])
        bindings, unbound = bind_references(anchor_scores)
        reviews = review_masks(observations, bindings, objects, sam_masks, info)
        # Generate a few optional correction candidates only where SAM needs
        # review. Predict runs independently; it cannot alter stored track IDs.
        proposals = []
        if reviews:
            model.clear_callback('on_predict_start')
            model.clear_callback('on_predict_postprocess_end')
            for review in reviews[:min(20, max(0, int(opts.get('max_proposals', 12))))]:
                frame = read_frame(info, review['index'])
                output = model.predict(frame, **predict_args)
                res = output[0] if output else None
                if res is None or res.boxes is None or getattr(res, 'masks', None) is None:
                    continue
                boxes = res.boxes.xyxy.cpu().numpy()
                classes = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy()
                ranked = sorted([(overlap(box, review['box']), k) for k, box in enumerate(boxes)
                                 if str(res.names.get(int(classes[k]), classes[k])) == review['class']], reverse=True)
                if not ranked or ranked[0][0] < .65 or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < .15):
                    continue
                k = ranked[0][1]
                mask = res.masks.data[k].cpu().numpy()
                target_w, target_h = int(job.get('_assist_width', w)), int(job.get('_assist_height', h))
                mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
                path = folder / f"proposal_object_{review['obj_id']}_frame_{review['frame']:04d}.png"
                cv2.imwrite(str(path), ((mask > .5)*255).astype('uint8'))
                scale = [target_w/w, target_h/h, target_w/w, target_h/h]
                proposals.append(dict(review, mask_png=str(path), requires_artist_review=True,
                    box=[v*s for v, s in zip(review['box'], scale)],
                    box_smoothed=[v*s for v, s in zip(review['box_smoothed'], scale)]))
        preview = None
        if job.get('write_mp4', True) and opts.get('write_preview', True):
            if progress:
                progress(0, len(info['frame_numbers']), 'write YOLO box preview')
            preview = write_box_preview(info, observations, bindings, objects, folder/'box_review.mp4', iter_frames)
        report = {'enabled': True, 'tracker': opts['tracker'], 'detect_model': checkpoint, 'preview_mp4': preview,
            'smoothing_radius': opts['smoothing_radius'], 'smoothing_scope': 'boxes only; offline centered; no SAM alpha changes',
            'center_normalized_space': 'Frame-relative XY, right and up positive, frame bounds -1 to 1',
            'bindings': {str(k): v for k, v in bindings.items()}, 'unbound': unbound,
            'review_frames': sorted({r['frame'] for r in reviews}), 'reviews': reviews,
            'proposals': proposals, 'resets': resets, 'observations': observations,
            'limitations': 'Advisory YOLO IDs can switch. Artist must verify suggested identity. No automatic SAM mask replacement. ReID disabled.'}
        folder.mkdir(parents=True, exist_ok=True)
        report_path = folder / 'report.json'
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
        summary = {k: v for k, v in report.items() if k not in ('observations', 'reviews')}
        summary.update(report_path=str(report_path), track_count=len({r['key'] for r in observations}), review_items=reviews[:200])
        return summary
    finally:
        del model
        gc.collect()
