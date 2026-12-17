"""Stream per-object Nuke ViTMatte float alphas into lossless Cryptomatte EXR."""
from pathlib import Path
import argparse
import json
import numpy as np
import OpenEXR
from nsvfx_instances import catalog, write_crypto_exr, LAYER
from nsvfx_crypto_pack_path import frame_path


def read_alpha(path, width, height):
    if Path(path).suffix.lower() != '.exr':
        import cv2
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'Missing instance support: {path}')
        if image.ndim == 3:
            image = image[:, :, 0]
        if image.shape != (height, width):
            raise ValueError(f'Wrong support dimensions: {path}')
        return image.astype(np.float32)/255
    with OpenEXR.File(str(path), separate_channels=True) as image:
        channels = image.channels()
        key = next((key for key in ('A', 'alpha', 'Y') if key in channels), None)
        if key is None:
            raise ValueError(f'Missing alpha channel: {path}')
        alpha = np.array(channels[key].pixels, dtype=np.float32, copy=True)
    if alpha.shape != (height, width):
        raise ValueError(f'Wrong refined alpha dimensions in {path}: {alpha.shape}, expected {(height, width)}')
    if not np.isfinite(alpha).all():
        raise ValueError(f'Non-finite refined alpha: {path}')
    return np.clip(alpha, 0, 1)


def partition_preview_alpha(masks, union, relative_cutoff=.001):
    """Keep the combined preview exactly; use individual mattes as ID weights."""
    ids = sorted(masks)
    values = np.stack([masks[oid] for oid in ids])
    if relative_cutoff:
        # Suppress numerical ID crosstalk, not the visible hair/edge alpha.
        values[values < values.max(axis=0)[None]*float(relative_cutoff)] = 0
    total = values.sum(axis=0)
    weights = values / np.maximum(total, 1e-20)[None]
    missing = (total <= 1e-20) & (union > 0)
    if missing.any():
        import cv2
        # No growth: only assign IDs inside alpha already present in ViTMatte.
        distances = np.stack([cv2.distanceTransform((values[i] <= .01).astype(np.uint8), cv2.DIST_L2, 3)
                              for i in range(len(ids))])
        winner = distances.argmin(axis=0)
        for i in range(len(ids)):
            weights[i][missing] = (winner[missing] == i)
    return {oid: weights[i]*union for i, oid in enumerate(ids)}


def preserve_contact_coverage(union, raw_supports):
    """Restore opaque interior contact coverage confirmed by the raw bake."""
    import cv2
    kernel = np.ones((3, 3), np.uint8)
    raw_union = np.zeros(union.shape, np.float32)
    contacts = np.zeros(union.shape, np.uint16)
    for raw in raw_supports:
        raw_union = np.maximum(raw_union, raw)
        contacts += cv2.dilate((raw >= .95).astype(np.uint8), kernel)
    interior = cv2.erode((raw_union >= .95).astype(np.uint8), kernel)
    restore = (interior > 0) & (contacts >= 2) & (union + 1e-4 < raw_union)
    repaired = union.copy()
    repaired[restore] = raw_union[restore]
    return repaired, int(np.count_nonzero(restore))


def pack(job, progress=None):
    if job.get('ownership_mode') == 'visible_supports':
        raise ValueError('Experimental shared-alpha ownership is not a production export mode. Export per-object ViTMatte alphas.')
    objects = job['objects']
    entries = catalog(objects)
    width, height = int(job['width']), int(job['height'])
    frames = job.get('frames') or list(range(int(job['first']), int(job['last'])+1))
    if not frames:
        raise ValueError('No refined frames to export')
    overlap = seam_pixels = 0
    raw_patterns = [obj['raw_pattern'] for obj in objects if obj.get('raw_pattern')]
    pattern = str(job['pattern'])
    for index, frame in enumerate(frames):
        masks = {int(obj['obj_id']): read_alpha(frame_path(obj['pattern'], frame), width, height) for obj in objects}
        union = None
        if job.get('union_pattern'):
            union = read_alpha(frame_path(job['union_pattern'], frame), width, height)
            if len(raw_patterns) >= 2:
                union, repaired = preserve_contact_coverage(union, (
                    read_alpha(frame_path(raw, frame), width, height) for raw in raw_patterns))
                seam_pixels += repaired
            masks = partition_preview_alpha(masks, union, relative_cutoff=float(job.get('identity_cutoff', .001)))
        metrics = write_crypto_exr(frame_path(pattern, frame), masks, entries, width, height,
            metadata={'nsvfx/edges': 'Foundry ViTMatte per-object alpha; float32',
                      'nsvfx/refinement': json.dumps(job.get('refinement') or {}, sort_keys=True)},
            pixel_aspect=float(job.get('pixel_aspect', 1)), union_alpha=union)
        overlap += metrics['overlap_pixels']
        if progress:
            progress(index+1, len(frames), 'pack refined Cryptomatte')
    result = {'ok': True, 'pattern': pattern, 'layer': LAYER, 'first': int(frames[0]), 'last': int(frames[-1]),
              'objects': {str(k): {key: value for key, value in entry.items() if key != 'value'} for k, entry in entries.items()},
              'overlap_pixels': overlap, 'edges': 'Foundry ViTMatte refined per object before Cryptomatte encoding',
              'refinement': job.get('refinement') or {}, 'width': width, 'height': height,
              'coverage': 'Visible refined alpha; overlapping predictions normalized to a shared coverage budget'}
    if job.get('union_pattern'):
        result['preview_match'] = 'Combined selection equals ViTMatte union preview; per-object refined alphas assign IDs'
    if seam_pixels:
        result['contact_seam_pixels'] = seam_pixels
        result['preview_match'] = 'ViTMatte union with opaque contact coverage retained from the raw bake'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    try:
        job = json.loads(Path(args.job).read_text(encoding='utf-8-sig'))
        def progress(frame, total, stage):
            print('NSVFX_PROGRESS ' + json.dumps(dict(frame=frame, total=total, stage=stage)), flush=True)
        result = pack(job, progress)
    except Exception as exc:
        result = {'ok': False, 'error': str(exc)}
    print('NSVFX_RESULT ' + json.dumps(result), flush=True)
    raise SystemExit(0 if result.get('ok') else 1)
