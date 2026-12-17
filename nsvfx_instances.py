"""Stable instance identities, display colors and lossless Cryptomatte export.

The EXR stores inferred visible segmentation coverage. It does not invent
hidden surfaces or renderer-level transparency. Overlapping predictions are
normalized to a coverage budget of one, without claiming physical depth.
"""
import colorsys
import json
import math
from pathlib import Path
import re
import struct


LAYER = "cryptoNSVFX"


def murmur32(text):
    """MurmurHash3 x86_32, UTF-8 and seed zero, per Cryptomatte's standard."""
    data = str(text).encode("utf-8")
    h = 0
    def rot(x, n):
        return ((x << n) | (x >> (32 - n))) & 0xffffffff
    for i in range(0, len(data) - len(data) % 4, 4):
        k = int.from_bytes(data[i:i + 4], "little")
        k = rot(k * 0xcc9e2d51 & 0xffffffff, 15) * 0x1b873593 & 0xffffffff
        h = rot(h ^ k, 13)
        h = (h * 5 + 0xe6546b64) & 0xffffffff
    tail = data[len(data) - len(data) % 4:]
    if tail:
        k = int.from_bytes(tail, "little")
        k = rot(k * 0xcc9e2d51 & 0xffffffff, 15) * 0x1b873593 & 0xffffffff
        h ^= k
    h ^= len(data)
    h ^= h >> 16
    h = h * 0x85ebca6b & 0xffffffff
    h ^= h >> 13
    h = h * 0xc2b2ae35 & 0xffffffff
    return (h ^ (h >> 16)) & 0xffffffff


def encoded_id(name):
    bits = murmur32(name)
    if ((bits >> 23) & 255) in (0, 255):
        bits ^= 1 << 23
    return struct.unpack("<f", struct.pack("<I", bits))[0], f"{bits:08x}"


def color_rgb(oid):
    hue = (int(oid) * 0.618033988749895 + .04) % 1
    return tuple(round(c * 255) for c in colorsys.hsv_to_rgb(hue, .72, .94))


def crypto_name(obj):
    oid = int(obj.get("obj_id") or obj.get("id") or 1)
    label = re.sub(r"[^\w.-]+", "_", str(obj.get("name") or "object"))[:100]
    return str(obj.get("crypto_name") or f"{label}__{oid:04d}")


def catalog(objects):
    result = {}
    hashes = {}
    for obj in objects:
        oid = int(obj["obj_id"])
        if oid <= 0 or oid in result:
            raise ValueError("Object IDs must be unique positive integers")
        name = crypto_name(obj)
        value, bits = encoded_id(name)
        if bits in hashes:
            raise ValueError("Cryptomatte identity collision; rename one object")
        hashes[bits] = name
        result[oid] = {"name": name, "label": str(obj.get("name") or name),
                       "value": value, "hex": bits, "color": color_rgb(oid)}
    return result


def write_crypto_exr(path, masks, objects, width, height, metadata=None, pixel_aspect=1.0, union_alpha=None):
    """Rank coverage in row tiles, retaining every overlapping ID losslessly.

    There are enough channel pairs for all objects; no top-N truncation. Zero
    coverage is encoded with ID zero. RGB is an ID preview, not plate color.
    """
    import numpy as np
    import OpenEXR
    entries = objects if isinstance(objects, dict) else catalog(objects)
    ordered = sorted(entries)
    count = len(ordered)
    if not count:
        raise ValueError("Select at least one object")
    h, w = int(height), int(width)
    # Channel depth follows simultaneous pixel contributors, not scene ID count.
    active = np.zeros((h, w), np.uint16)
    for oid in ordered:
        if oid in masks:
            m = np.asarray(masks[oid])
            if m.shape != (h, w):
                raise ValueError(f'Object {oid}: wrong mask dimensions')
            active += (m > 0).astype(np.uint16)
    ranks_needed = max(1, int(active.max()))
    del active
    # Keep sequence channels stable even when overlap depth changes over time.
    # Empty ranks compress efficiently; only populate contributing ranks.
    layers = max(1, math.ceil(count / 2))
    channels = {f"{LAYER}{i:02d}.{c}": np.zeros((h, w), np.float32)
                for i in range(layers) for c in "RGBA"}
    rgb = np.zeros((h, w, 3), np.float32)
    union = np.zeros((h, w), np.float32)
    overlap_pixels = 0
    id_values = np.array([entries[o]["value"] for o in ordered], np.float32)
    palette = np.array([entries[o]["color"] for o in ordered], np.float32) / 255
    for y in range(0, h, 128):
        end = min(h, y + 128)
        values = np.zeros((count, end - y, w), np.float32)
        for i, oid in enumerate(ordered):
            if oid in masks:
                m = np.asarray(masks[oid])
                if m.shape != (h, w):
                    raise ValueError(f"Object {oid}: wrong mask dimensions")
                tile = np.asarray(m[y:end], np.float32)
                if not np.isfinite(tile).all():
                    raise ValueError(f"Object {oid}: non-finite coverage")
                values[i] = np.clip(tile, 0, 1)
        union[y:end] = values.max(axis=0)
        total = values.sum(axis=0)
        overlap_pixels += int(np.count_nonzero(total > 1.00001))
        values /= np.maximum(total, 1)[None]
        rgb[y:end] = np.einsum("nhw,nc->hwc", values, palette)
        ranks = np.argsort(-values, axis=0, kind="stable")
        for rank in range(ranks_needed):
            indices = ranks[rank]
            coverage = np.take_along_axis(values, indices[None], axis=0)[0]
            id_chan, cov_chan = ("R", "G") if rank % 2 == 0 else ("B", "A")
            channels[f"{LAYER}{rank // 2:02d}.{id_chan}"][y:end] = np.where(coverage > 0, id_values[indices], 0)
            channels[f"{LAYER}{rank // 2:02d}.{cov_chan}"][y:end] = coverage
    channels.update({c: np.ascontiguousarray(rgb[:, :, i]) for i, c in enumerate("RGB")})
    if union_alpha is not None:
        union = np.asarray(union_alpha, np.float32)
        if union.shape != (h, w) or not np.isfinite(union).all():
            raise ValueError('Invalid refined union alpha')
        union = np.clip(union, 0, 1)
    channels["A"] = union
    manifest = {e["name"]: e["hex"] for e in entries.values()}
    prefix = "cryptomatte/" + encoded_id(LAYER)[1][:7] + "/"
    header = {"compression": OpenEXR.ZIP_COMPRESSION,
              "pixelAspectRatio": float(pixel_aspect),
              prefix + "name": LAYER, prefix + "hash": "MurmurHash3_32",
              prefix + "conversion": "uint32_to_float32",
              prefix + "manifest": json.dumps(manifest, ensure_ascii=True, sort_keys=True),
              "nsvfx/coverage": "AI visible masks; overlap normalized, no physical depth inferred"}
    header.update({str(k): str(v) for k, v in (metadata or {}).items() if str(k).startswith('nsvfx/')})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.exr")
    OpenEXR.File(header, channels).write(str(temp))
    temp.replace(path)
    return {"overlap_pixels": overlap_pixels, "layers": layers}


def colored_overlay(frame_bgr, masks, opacity=.5):
    import numpy as np
    frame = frame_bgr.astype(np.float32).copy()
    h, w = frame.shape[:2]
    weight = np.zeros((h, w), np.float32)
    rgb = np.zeros_like(frame)
    for oid, mask in sorted(masks.items()):
        m = np.clip(mask, 0, 1).astype(np.float32)
        weight += m
        rgb += m[..., None] * np.array(color_rgb(oid)[::-1], np.float32)
    rgb /= np.maximum(weight, 1)[..., None]
    amount = np.minimum(weight, 1)[..., None] * opacity
    return np.clip(frame * (1 - amount) + rgb * amount, 0, 255).astype(np.uint8)
