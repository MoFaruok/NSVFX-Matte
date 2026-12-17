"""Motion-aligned matte stabilization. No AI models or GPU are required here."""

from collections import deque

import cv2
import numpy as np


def fill_small_holes(mask, max_area_frac=0.005, min_area=16, max_area_image_frac=0.0004):
    """Fill only SMALL enclosed holes of a binary mask.

    Tracker/SAM thresholding leaves pinholes on low-contrast gear, fabric
    folds and motion blur. Background connected to the outside (gaps between
    limbs, occlusions, the image border) stays open. A hole is closed only if
    its area is below BOTH max_area_frac of the object area and
    max_area_image_frac of the whole frame, so large real gaps (arm akimbo,
    rifle silhouette) are never filled. Works on the object's bounding box.
    """
    m = (np.asarray(mask) > 0.5).astype(np.uint8)
    rows = np.flatnonzero(m.any(axis=1))
    if not len(rows):
        return m
    cols = np.flatnonzero(m.any(axis=0))
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    # A zero ring around the crop makes the outside one connected region.
    crop = cv2.copyMakeBorder(m[y0:y1, x0:x1], 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = crop.copy()
    cv2.floodFill(flood, np.zeros((crop.shape[0] + 2, crop.shape[1] + 2), np.uint8), (0, 0), 1)
    holes = (flood == 0)
    if not holes.any():
        return m
    limit = max(min_area, min(int(max_area_frac * int(m.sum())),
                              int(max_area_image_frac * m.shape[0] * m.shape[1])))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
    small = np.zeros(count, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < limit
    out = m.copy()
    out[y0:y1, x0:x1][small[labels][1:-1, 1:-1]] = 1
    return out


def fill_small_holes_soft(mask, **kwargs):
    """Same as fill_small_holes, but for soft (float) mattes: only the pixels
    of closed holes are raised to 1; every other value is left untouched."""
    arr = np.asarray(mask, dtype=np.float32)
    added = (fill_small_holes(arr, **kwargs) > 0) & (arr <= 0.5)
    if not added.any():
        return arr
    out = arr.copy()
    out[added] = 1.0
    return out


def _gray(frame, max_side=640):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, max_side / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)
    return gray


def _flow_pair(left, right):
    """Backward sampling maps and agreement tests, in both directions."""
    if left.shape != right.shape:
        return None
    forward = cv2.calcOpticalFlowFarneback(left, right, None, 0.5, 4, 21, 4, 7, 1.5, 0)
    backward = cv2.calcOpticalFlowFarneback(right, left, None, 0.5, 4, 21, 4, 7, 1.5, 0)
    h, w = left.shape
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    def mapping(target, source, flow, inverse):
        mx, my = x + flow[..., 0], y + flow[..., 1]
        inv = cv2.remap(inverse, mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT)
        warped = cv2.remap(source, mx, my, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)
        consistent = np.linalg.norm(flow + inv, axis=2) < 1.5
        photo = np.abs(target.astype(np.float32) - warped.astype(np.float32)) < 25
        inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        return flow, (consistent & photo & inside).astype(np.float32)

    # left->right samples the right-hand image into the left image's space.
    return mapping(left, right, forward, backward), mapping(right, left, backward, forward)


def _warp(mask, mapping, shape):
    flow, reliable = mapping
    h, w = shape
    fh, fw = flow.shape[:2]
    flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
    flow[..., 0] *= w / fw
    flow[..., 1] *= h / fh
    reliable = cv2.resize(reliable, (w, h), interpolation=cv2.INTER_LINEAR) > 0.99
    source = np.asarray(mask, dtype=np.float32)
    if source.shape != shape:
        source = cv2.resize(source, (w, h), interpolation=cv2.INTER_LINEAR)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = x + flow[..., 0], y + flow[..., 1]
    reliable &= (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    return cv2.remap(source, mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT), reliable


def _overlap(a, b):
    a, b = a > 0.5, b > 0.5
    return np.logical_and(a, b).sum() / max(int(np.logical_or(a, b).sum()), 1)


def check_reference_transition(info, anchors, slot, index, reverse):
    """Stop severe reference collapse while the object is still visible nearby."""
    previous = index + 1 if reverse else index - 1
    if previous not in anchors or not info.get('kind'):
        return
    numbers = info['frame_numbers']
    if abs(numbers[index] - numbers[previous]) != 1:
        return
    candidates = []
    for oid, reference in anchors[previous].items():
        if oid in anchors.get(index, {}):
            continue
        area = int(np.count_nonzero(reference))
        mask = slot.get(oid)
        if area >= max(64, .0002*reference.size) and (mask is None or np.count_nonzero(mask) < .35*area):
            candidates.append((oid, reference, mask))
    if not candidates:
        return
    from nsvfx_backend import read_frame_bgr
    left, right = read_frame_bgr(info, previous), read_frame_bgr(info, index)
    if left is None or right is None:
        return
    gray = _gray(right)
    pair = _flow_pair(_gray(left), gray)
    if pair is None:
        return
    for oid, reference, mask in candidates:
        warped, reliable = _warp(reference, pair[1], gray.shape)
        foreground = warped > .5
        original = cv2.resize(reference.astype(np.uint8), gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
        count = np.count_nonzero(foreground)
        if count < max(16, .7*np.count_nonzero(original)):
            continue
        support = foreground & reliable
        if np.count_nonzero(support) < .8*count:
            continue
        retained = 0 if mask is None else np.count_nonzero(
            support & (cv2.resize(mask, gray.shape[::-1], interpolation=cv2.INTER_NEAREST) > .5))
        if retained < .35*np.count_nonzero(support):
            raise ValueError(f'Bake stopped: object ID {oid} loses its visible matte between reference '
                             f'{numbers[previous]} and frame {numbers[index]}. Check that ID for a duplicate '
                             'or incomplete reference and add a correction before retrying.')


def tracking_health(results, frame_numbers, obj_ids):
    """Report raw misses; interpolated output must not hide tracking failures."""
    objects = {}
    review_frames = set()
    for oid in obj_ids:
        missing, jumps = [], []
        previous_area = None
        for index, number in enumerate(frame_numbers):
            mask = results.get(index, {}).get(oid)
            area = int(np.count_nonzero(mask > 0.5)) if mask is not None else 0
            if area == 0:
                missing.append(int(number))
            elif previous_area and (area / previous_area > 4 or area / previous_area < 0.25):
                jumps.append(int(number))
            previous_area = area or None
        review_frames.update(missing + jumps)
        objects[str(oid)] = {"missing_frames": missing, "area_jump_frames": jumps}
    return {"objects": objects, "review_frames": sorted(review_frames),
            "review_count": len(review_frames), "recovered_frames": []}


def stabilize_masks(results, total, obj_ids, frames, strength=0.25,
                    frame_numbers=None, prompt_index=None, diagnostics=None,
                    recover_gaps=True, on_progress=None, protected_frames=None):
    """Blend raw neighbours after flow alignment, without recursive EMA lag.

    Only isolated, empty predictions can be recovered. Both neighbouring
    masks must agree after motion alignment, and their foreground must have
    reliable image correspondence. Long gaps/occlusions stay empty for review.
    The same evidence can restore an enclosed, transient hole in a visible mask.
    Memory use for video/flow is bounded to three frames, independent of length.
    """
    strength = min(max(float(strength), 0.0), 0.9)
    if strength == 0:
        return results
    frame_numbers = list(range(total)) if frame_numbers is None else frame_numbers
    out = {}
    window = deque()
    flow_cache = {}
    edge_kernel = np.ones((3, 3), np.uint8)

    def process(index, current, previous=None, following=None):
        if on_progress is not None:
            on_progress(index + 1, total)
        slot = results.get(index, {})
        out[index] = dict(slot)
        for oid in obj_ids:
            protected = index == prompt_index or index in (protected_frames or {}).get(oid, ())
            mask = slot.get(oid)
            present = mask is not None and np.any(mask > 0.5)
            neighbours = []
            for neighbour in (previous, following):
                if neighbour is None:
                    continue
                ni, ng = neighbour
                if abs(frame_numbers[ni] - frame_numbers[index]) != 1:
                    continue
                other = results.get(ni, {}).get(oid)
                if other is None or not np.any(other > 0.5):
                    continue
                key = (min(index, ni), max(index, ni))
                if key not in flow_cache:
                    flow_cache[key] = _flow_pair(ng, current) if ni < index else _flow_pair(current, ng)
                pair = flow_cache[key]
                if pair is None:
                    continue
                mapping = pair[1] if ni < index else pair[0]
                shape = mask.shape if mask is not None else other.shape
                aligned, valid = _warp(other, mapping, shape)
                foreground = aligned > 0.5
                coverage = float(valid[foreground].mean()) if foreground.any() else 0.0
                neighbours.append((aligned, valid, coverage))
                if diagnostics is not None and present and ni > index:
                    # Area alone misses flickering holes: compare the masks
                    # in the same image space, using reliable correspondence.
                    region = ((np.asarray(mask) > .5) | foreground) & valid
                    union_area = np.count_nonzero((np.asarray(mask) > .5) | foreground)
                    reliable_count = np.count_nonzero(region)
                    if reliable_count >= 64 and reliable_count >= .6*union_area:
                        error = float(np.mean(np.abs(np.asarray(mask, np.float32)[region]-aligned[region])))
                        record = {'obj_id': int(oid), 'frames': [int(frame_numbers[index]), int(frame_numbers[ni])],
                                  'motion_aligned_error': round(error, 6)}
                        diagnostics.setdefault('motion_checks', []).append(record)
                        if error > .08:
                            diagnostics.setdefault('flicker_candidates', []).append(record)
                            review = set(diagnostics.get('review_frames', []))
                            review.update(record['frames'])
                            diagnostics['review_frames'] = sorted(review)
                            diagnostics['review_count'] = len(review)
            # Measure reference discontinuities, but never alter artist anchors.
            if protected:
                continue
            if not present:
                # Do not fabricate matte during an occlusion or across a cut.
                if not recover_gaps or len(neighbours) != 2 or min(n[2] for n in neighbours) < 0.8:
                    continue
                a, av, _ = neighbours[0]
                b, bv, _ = neighbours[1]
                if _overlap(a, b) < 0.7:
                    continue
                recovered = (0.5 * (a + b) * (av & bv)).astype(np.float32)
                if recovered.max() <= 0.5:
                    continue
                out[index][oid] = recovered
                if diagnostics is not None:
                    diagnostics["recovered_frames"].append(
                        {"obj_id": int(oid), "frame": int(frame_numbers[index])})
                continue
            current_mask = np.asarray(mask, dtype=np.float32)
            numerator = current_mask.copy()
            denominator = np.ones_like(current_mask)
            agreeing = []
            for aligned, valid, _ in neighbours:
                # A conflicting track or scene change must never pull the matte.
                overlap = _overlap(current_mask, aligned)
                if overlap < 0.5:
                    continue
                weight = valid.astype(np.float32) * strength
                numerator += weight * aligned
                denominator += weight
                if overlap >= .7:
                    agreeing.append((aligned >= .95) & valid)
            smoothed = numerator / denominator
            if len(agreeing) == 2:
                supported = (current_mask <= .5) & agreeing[0] & agreeing[1]
                enclosed = fill_small_holes(current_mask, max_area_frac=.02, max_area_image_frac=.002)
                restored = supported & (enclosed > 0)
                # Recover single-pixel edge dropouts without hardening the edge.
                adjacent = cv2.dilate((current_mask > .5).astype(np.uint8), edge_kernel) > 0
                edge = supported & adjacent & ~restored
                smoothed[edge] = np.maximum(smoothed[edge], .75)
                smoothed[restored] = 1.
                if diagnostics is not None and restored.any():
                    diagnostics.setdefault('recovered_core_holes', []).append({
                        'obj_id': int(oid), 'frame': int(frame_numbers[index]),
                        'pixels': int(np.count_nonzero(restored))})
            out[index][oid] = smoothed
        # Small interior holes from tracker thresholding/blending are
        # filled after stabilization; artist reference frames are untouched.
        for oid in obj_ids:
            if index == prompt_index or index in (protected_frames or {}).get(oid, ()):
                continue
            final = out[index].get(oid)
            if final is not None:
                out[index][oid] = fill_small_holes_soft(final)
        for key in list(flow_cache):
            if key[1] <= index:
                del flow_cache[key]

    for index, frame in frames:
        if index >= total:
            break
        if frame is None:
            continue
        window.append((index, _gray(frame)))
        if len(window) == 2:
            process(window[0][0], window[0][1], following=window[1])
        elif len(window) == 3:
            process(window[1][0], window[1][1], previous=window[0], following=window[2])
            window.popleft()
    if window:
        last = window[-1]
        previous = window[-2] if len(window) > 1 else None
        process(last[0], last[1], previous=previous)
    # A failed frame read must not discard existing masks.
    for index, slot in results.items():
        out.setdefault(index, dict(slot))
    return out
