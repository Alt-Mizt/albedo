"""Selective native-resolution detail tile refinement for P0 Turbo rendering.

Computes per-tile perceptual gradient saliency on the upscaled linear HDR base frame,
packs the highest-detail regions into 1..N tight axis-aligned pixel boxes with bounded
coverage, renders only those native 1:1 crops via persistent-data Cycles (zero BVH
rebuild, direct 0016 SHM readback), and blends them in scene-linear HDR with a smooth
feathered tile mask for zero rectangular seams.
"""

from __future__ import annotations

import contextlib
import math
import os
import secrets
import shutil
import struct
import tempfile
import time
from collections import deque
from typing import Any

import numpy as np

try:
    import bpy  # type: ignore[import-not-found]
except Exception:
    bpy = None  # type: ignore[assignment]

try:
    import OpenImageIO as _OIIO  # type: ignore[import-not-found]
except Exception:
    _OIIO = None

from .shm import DTYPE_F32, HEADER_FMT, HEADER_SIZE, SHM_MAGIC, get_shm_dir, read_shm_frame

if bpy is not None:
    from .utils import configure_cycles_metalrt, load_image_rgba_f32
else:
    configure_cycles_metalrt = None  # type: ignore[assignment]
    load_image_rgba_f32 = None  # type: ignore[assignment]

__all__ = [
    "compute_tile_saliency",
    "select_refinement_boxes",
    "feather_composite_linear",
    "run_selective_native_refinement",
]

# Precomputed 4096-entry exact IEC 61966-2-1 sRGB transfer LUT (16 KiB, fits in L1 cache).
_SRGB_LUT_SIZE = 4096
_SRGB_X = np.linspace(0.0, 1.0, _SRGB_LUT_SIZE, dtype=np.float32)
_SRGB_LUT = np.where(
    _SRGB_X <= np.float32(0.0031308),
    np.float32(12.92) * _SRGB_X,
    np.float32(1.055) * np.power(np.maximum(_SRGB_X, np.float32(0.0031308)), np.float32(1.0 / 2.4))
    - np.float32(0.055),
).astype(np.float32)

_MIN_REFINE_FRACTION = 0.05
_MAX_REFINE_FRACTION = 0.60
_MAX_COVERAGE_CAP = 0.55
_COVERAGE_MULTIPLIER = 1.35


@contextlib.contextmanager
def _scoped_env(updates: dict[str, str | None]):
    """Temporarily set or unset process environment variables and restore them atomically."""
    prev: dict[str, str | None] = {}
    for key, val in updates.items():
        prev[key] = os.environ.get(key)
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(val)
    try:
        yield
    finally:
        for key, old_val in prev.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


def _close_mmap_view(arr: np.ndarray | None) -> None:
    """Close mmap backing of a zero-copy array returned by read_shm_frame."""
    if arr is None:
        return
    base = getattr(arr, "base", None)
    seen: set[int] = set()
    while base is not None and id(base) not in seen:
        seen.add(id(base))
        if hasattr(base, "close") and callable(base.close):
            try:
                base.close()
            except Exception:
                pass
            return
        base = getattr(base, "base", None)


def _unlink_silent(path: str | None) -> None:
    if path:
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass


def _allocate_shm_path(prefix: str) -> str:
    return os.path.join(get_shm_dir(), f"{prefix}_{os.getpid()}_{secrets.token_hex(6)}.shm")


def _validate_box_shm(
    path: str,
    expected_w: int,
    expected_h: int,
    dim_tolerance: int = 2,
) -> dict[str, Any] | None:
    """Validate an ALBEDO01 float32 RGBA SHM file written by Cycles 0016."""
    if not path or not os.path.isfile(path):
        return None
    try:
        file_size = int(os.stat(path).st_size)
        if file_size < HEADER_SIZE:
            return None
        with open(path, "rb") as fh:
            hdr = fh.read(HEADER_SIZE)
        if len(hdr) != HEADER_SIZE:
            return None
        magic, width, height, channels, dtype_code, byte_len = struct.unpack(HEADER_FMT, hdr)
        if magic != SHM_MAGIC or dtype_code != DTYPE_F32 or int(channels) != 4:
            return None
        if width <= 0 or height <= 0:
            return None
        if abs(int(width) - int(expected_w)) > dim_tolerance:
            return None
        if abs(int(height) - int(expected_h)) > dim_tolerance:
            return None
        expected_len = int(width) * int(height) * 4 * 4
        if int(byte_len) != expected_len or file_size != HEADER_SIZE + expected_len:
            return None
        return {
            "shm_path": os.path.abspath(path),
            "shm_bytes": file_size,
            "width": int(width),
            "height": int(height),
            "channels": 4,
        }
    except OSError:
        return None


def _load_exr_rgba_f32(path: str) -> np.ndarray:
    """Load an EXR into bottom-up (H, W, 4) float32 using OpenImageIO when available."""
    if _OIIO is not None:
        inp = _OIIO.ImageInput.open(path)
        if inp is not None:
            try:
                raw = inp.read_image("float")
            finally:
                inp.close()
            if raw is not None:
                a = np.asarray(raw, dtype=np.float32)
                if a.ndim == 2:
                    a = a[:, :, np.newaxis]
                # OpenEXR is top-down; flip vertically to Blender / ALBEDO01 bottom-up convention.
                a = a[::-1]
                h, w, c = a.shape
                if c == 4:
                    return np.ascontiguousarray(a, dtype=np.float32)
                out = np.empty((h, w, 4), dtype=np.float32)
                if c >= 3:
                    out[..., :3] = a[..., :3]
                    out[..., 3] = 1.0
                else:
                    out[..., :3] = a[..., :1]
                    out[..., 3] = 1.0
                return out
    if load_image_rgba_f32 is None:
        raise RuntimeError(f"Cannot load EXR '{path}' without OpenImageIO or Blender runtime")
    return load_image_rgba_f32(path)


def _pixel_to_blender_border(px: int, dim: int) -> float:
    """Convert an integer pixel coordinate to a float32-exact Blender border value in [0, 1].

    Blender's `re_init_resolution` and Cycles' `BlenderSync::get_buffer_params` both
    compute integer bounds via C float32 truncation `(int)(border_f32 * (float)dim)`.
    Adjusting by at most 1 float32 ULP guarantees exact 0-pixel-shift crop alignment.
    """
    if px <= 0:
        return 0.0
    if px >= dim:
        return 1.0
    dim_f = np.float32(dim)
    f = np.float32(float(px) / float(dim))
    while int(f * dim_f) < px and f < np.float32(1.0):
        f = np.nextafter(f, np.float32(1.0))
    while int(f * dim_f) > px and f > np.float32(0.0):
        f = np.nextafter(f, np.float32(0.0))
    return float(f)


def compute_tile_saliency(linear_rgb: np.ndarray, tile_size: int = 16) -> np.ndarray:
    """Compute per-tile squared perceptual gradient energy on Reinhard + sRGB tonemapped RGB.

    Runs in <3 ms on 2K frames in vectorized NumPy by striding large frames while preserving
    exact per-pixel gradients on smaller images. Output shape is
    `(ceil(H / tile_size), ceil(W / tile_size))` in float32.
    """
    arr = np.asarray(linear_rgb)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    elif arr.ndim != 3:
        raise ValueError(f"compute_tile_saliency expects 2D or 3D image array, got shape {arr.shape}")

    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h <= 0 or w <= 0:
        return np.zeros((0, 0), dtype=np.float32)

    ts = max(1, int(tile_size))
    ty = math.ceil(h / ts)
    tx = math.ceil(w / ts)

    if h >= 512 and w >= 512 and ts >= 16 and ts % 4 == 0:
        stride = 4
    elif h >= 256 and w >= 256 and ts >= 8 and ts % 2 == 0:
        stride = 2
    else:
        stride = 1

    c = int(arr.shape[2])
    if c >= 3:
        sub = arr[::stride, ::stride, :3]
    else:
        sub = np.repeat(arr[::stride, ::stride, :1], 3, axis=2)

    # fmax(NaN, 0) -> 0, fmin(+Inf, 65504) -> 65504 in IEEE/NumPy without extra NaN masks.
    rgb = np.fmax(sub, np.float32(0.0)).astype(np.float32, copy=False)
    np.fmin(rgb, np.float32(65504.0), out=rgb)
    np.divide(rgb, rgb + np.float32(1.0), out=rgb)

    idx = (rgb * np.float32(_SRGB_LUT_SIZE - 1)).astype(np.int32)
    disp = _SRGB_LUT[idx]

    sh, sw = int(disp.shape[0]), int(disp.shape[1])
    energy = np.zeros((sh, sw), dtype=np.float32)
    if sw > 1:
        dx = disp[:, 1:, :] - disp[:, :-1, :]
        energy[:, :-1] += (
            dx[..., 0] * dx[..., 0] + dx[..., 1] * dx[..., 1] + dx[..., 2] * dx[..., 2]
        )
    if sh > 1:
        dy = disp[1:, :, :] - disp[:-1, :, :]
        energy[:-1, :] += (
            dy[..., 0] * dy[..., 0] + dy[..., 1] * dy[..., 1] + dy[..., 2] * dy[..., 2]
        )

    ts_s = max(1, ts // stride)
    target_h = ty * ts_s
    target_w = tx * ts_s
    pad_h = target_h - sh
    pad_w = target_w - sw
    if pad_h > 0 or pad_w > 0:
        ep = np.pad(energy, ((0, max(0, pad_h)), (0, max(0, pad_w))), mode="edge")
        ep = ep[:target_h, :target_w]
    else:
        ep = energy[:target_h, :target_w]

    saliency = ep.reshape(ty, ts_s, tx, ts_s).mean(axis=(1, 3)).astype(np.float32, copy=False)
    np.nan_to_num(saliency, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(saliency, np.float32(0.0), out=saliency)
    return saliency


def _union_pixel_area(boxes: list[tuple[int, int, int, int]]) -> int:
    """Compute exact union area in pixels for a small list of axis-aligned (x0, y0, x1, y1) boxes."""
    if not boxes:
        return 0
    if len(boxes) == 1:
        x0, y0, x1, y1 = boxes[0]
        return max(0, x1 - x0) * max(0, y1 - y0)

    xs = sorted({x for b in boxes for x in (b[0], b[2])})
    total = 0
    for i in range(len(xs) - 1):
        xa, xb = xs[i], xs[i + 1]
        if xb <= xa:
            continue
        ys = sorted((b[1], b[3]) for b in boxes if b[0] <= xa and b[2] >= xb and b[3] > b[1])
        if not ys:
            continue
        cur_s, cur_e = ys[0]
        h_sum = 0
        for s, e in ys[1:]:
            if s <= cur_e:
                if e > cur_e:
                    cur_e = e
            else:
                h_sum += cur_e - cur_s
                cur_s, cur_e = s, e
        h_sum += cur_e - cur_s
        total += (xb - xa) * h_sum
    return total


def _tile_box_to_px(
    tbox: list[Any],
    img_w: int,
    img_h: int,
    tile_size: int,
    halo_px: int,
) -> tuple[int, int, int, int]:
    """Convert half-open tile bbox [tx0, ty0, tx1, ty1, ...] to even-aligned padded pixel box."""
    x0 = max(0, int(tbox[0]) * tile_size - halo_px)
    y0 = max(0, int(tbox[1]) * tile_size - halo_px)
    x1 = min(img_w, int(tbox[2]) * tile_size + halo_px)
    y1 = min(img_h, int(tbox[3]) * tile_size + halo_px)

    if img_w >= 2:
        x0 = (x0 // 2) * 2
        x1 = min(img_w, ((x1 + 1) // 2) * 2)
        if x1 <= x0:
            x1 = min(img_w, x0 + 2)
            x0 = max(0, x1 - 2)
    if img_h >= 2:
        y0 = (y0 // 2) * 2
        y1 = min(img_h, ((y1 + 1) // 2) * 2)
        if y1 <= y0:
            y1 = min(img_h, y0 + 2)
            y0 = max(0, y1 - 2)
    return (x0, y0, x1, y1)


def _tight_tile_box(
    sel2d: np.ndarray,
    sal: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> list[Any] | None:
    """Return tight [tx0, ty0, tx1, ty1, count, energy] for selected tiles inside [x0:x1, y0:y1]."""
    sub = sel2d[y0:y1, x0:x1]
    ys, xs = np.nonzero(sub)
    if ys.size == 0:
        return None
    nx0 = x0 + int(xs.min())
    nx1 = x0 + int(xs.max()) + 1
    ny0 = y0 + int(ys.min())
    ny1 = y0 + int(ys.max()) + 1
    energy = float(sal[ny0:ny1, nx0:nx1][sel2d[ny0:ny1, nx0:nx1]].sum())
    return [nx0, ny0, nx1, ny1, int(ys.size), energy]


def _box_tile_area(b: list[Any]) -> int:
    return max(0, int(b[2]) - int(b[0])) * max(0, int(b[3]) - int(b[1]))


def _box_j_score(b: list[Any]) -> float:
    """Density-weighted concentration score n^2 / area (maximizes area savings & density split)."""
    a = _box_tile_area(b)
    n = float(b[4])
    return (n * n) / max(1.0, float(a))


def _box_empty_tiles(b: list[Any]) -> int:
    return max(0, _box_tile_area(b) - int(b[4]))


def _boxes_touch_or_overlap(a: list[Any], b: list[Any], margin: int = 0) -> bool:
    return not (
        a[2] + margin < b[0]
        or b[2] + margin < a[0]
        or a[3] + margin < b[1]
        or b[3] + margin < a[1]
    )


def _box_intersection_tiles(a: list[Any], b: list[Any]) -> int:
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih


def select_refinement_boxes(
    saliency_grid: np.ndarray,
    img_w: int,
    img_h: int,
    refine_fraction: float = 0.30,
    tile_size: int = 16,
    max_boxes: int = 3,
    halo_px: int = 8,
    expand_halo_tiles: int = 1,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Select 1..`max_boxes` tight axis-aligned pixel boxes and a binary tile mask.

    - Clamps `refine_fraction` to `[0.05, 0.60]`.
    - Caps total union pixel coverage at `<= min(0.55, refine_fraction * 1.35)`.
    - Uses connected components, greedy minimum-waste merging, density-variance guillotine
      splitting, and exterior-first saliency-aware trimming to keep boxes compact.
    - Returns `(boxes_xyxy, tile_mask_2d)` where `tile_mask_2d` is clipped strictly to
      the tile interior of `boxes_xyxy` so the `halo_px` border enables zero-seam feathering.
    """
    sal = np.asarray(saliency_grid, dtype=np.float32)
    if sal.ndim != 2:
        raise ValueError(f"saliency_grid must be 2D, got shape {sal.shape}")

    ty, tx = int(sal.shape[0]), int(sal.shape[1])
    img_w = int(img_w)
    img_h = int(img_h)
    ts = max(1, int(tile_size))
    max_boxes = max(1, int(max_boxes))
    halo_px = max(0, int(halo_px))

    if ty == 0 or tx == 0 or img_w <= 0 or img_h <= 0:
        return [], np.zeros((ty, tx), dtype=bool)

    sal_clean = np.nan_to_num(sal, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(sal_clean, np.float32(0.0), out=sal_clean)
    flat = sal_clean.ravel()
    if float(flat.max()) <= 1e-12:
        return [], np.zeros((ty, tx), dtype=bool)

    frac = max(_MIN_REFINE_FRACTION, min(_MAX_REFINE_FRACTION, float(refine_fraction)))
    max_cov = min(_MAX_COVERAGE_CAP, frac * _COVERAGE_MULTIPLIER)
    total_px = img_w * img_h
    max_area_px = max(1, int(math.floor(max_cov * total_px)))

    # Step 1: Deterministic top-k positive saliency tile selection.
    k = max(1, min(flat.size, int(round(frac * flat.size))))
    order = np.argsort(-flat, kind="stable")
    sel_flat = np.zeros(flat.size, dtype=bool)
    top_idx = order[:k]
    top_idx = top_idx[flat[top_idx] > 0.0]
    if top_idx.size == 0:
        return [], np.zeros((ty, tx), dtype=bool)
    sel_flat[top_idx] = True
    sel2d = sel_flat.reshape(ty, tx)

    # Fill isolated 1-tile interior holes (4-neighbor >= 3) for coherent regions.
    if ty >= 3 and tx >= 3:
        nbr = np.zeros((ty, tx), dtype=np.int8)
        nbr[1:, :] += sel2d[:-1, :]
        nbr[:-1, :] += sel2d[1:, :]
        nbr[:, 1:] += sel2d[:, :-1]
        nbr[:, :-1] += sel2d[:, 1:]
        sel2d = sel2d | (nbr >= 3)

    # Step 2: Extract 8-connected components of selected tiles.
    visited = np.zeros((ty, tx), dtype=bool)
    comps: list[list[Any]] = []
    for y in range(ty):
        row = sel2d[y]
        if not np.any(row):
            continue
        for x in range(tx):
            if row[x] and not visited[y, x]:
                q: deque[tuple[int, int]] = deque([(y, x)])
                visited[y, x] = True
                cx0 = cx1 = x
                cy0 = cy1 = y
                cnt = 0
                energy = 0.0
                while q:
                    py, px = q.popleft()
                    cnt += 1
                    energy += float(sal_clean[py, px])
                    if px < cx0:
                        cx0 = px
                    if px > cx1:
                        cx1 = px
                    if py < cy0:
                        cy0 = py
                    if py > cy1:
                        cy1 = py
                    for dy in (-1, 0, 1):
                        ny = py + dy
                        if ny < 0 or ny >= ty:
                            continue
                        for dx in (-1, 0, 1):
                            nx = px + dx
                            if nx < 0 or nx >= tx:
                                continue
                            if sel2d[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                q.append((ny, nx))
                comps.append([cx0, cy0, cx1 + 1, cy1 + 1, cnt, energy])

    if not comps:
        return [], np.zeros((ty, tx), dtype=bool)

    def _merge_boxes(a: list[Any], b: list[Any]) -> list[Any]:
        ux0 = min(a[0], b[0])
        uy0 = min(a[1], b[1])
        ux1 = max(a[2], b[2])
        uy1 = max(a[3], b[3])
        sub_m = sel2d[uy0:uy1, ux0:ux1]
        cnt = int(sub_m.sum())
        en = float(sal_clean[uy0:uy1, ux0:ux1][sub_m].sum())
        return [ux0, uy0, ux1, uy1, cnt, en]

    # Step 3a: Immediately merge overlapping or touching component bboxes (zero/minimal waste).
    merged_any = True
    while merged_any and len(comps) > 1:
        merged_any = False
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                if _boxes_touch_or_overlap(comps[i], comps[j], margin=0):
                    comps[i] = _merge_boxes(comps[i], comps[j])
                    comps.pop(j)
                    merged_any = True
                    break
            if merged_any:
                break

    # Step 3b: Greedy minimum-waste merging for nearby dense clusters.
    while len(comps) > 1:
        best_merge: tuple[int, int, int, list[Any]] | None = None
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                a, b = comps[i], comps[j]
                u = _merge_boxes(a, b)
                ua = _box_tile_area(u)
                waste = ua - _box_tile_area(a) - _box_tile_area(b) + _box_intersection_tiles(a, b)
                dens = float(u[4]) / max(1.0, float(ua))
                if waste <= 0 or (dens >= 0.45 and waste <= 0.30 * (_box_tile_area(a) + _box_tile_area(b))):
                    if best_merge is None or waste < best_merge[0]:
                        best_merge = (waste, i, j, u)
        if best_merge is None:
            break
        _, bi, bj, bu = best_merge
        comps[bi] = bu
        comps.pop(bj)

    # Step 3c: If still more than max_boxes, merge cheapest moderate-density pairs, then keep top energy.
    while len(comps) > max_boxes:
        best_merge = None
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                a, b = comps[i], comps[j]
                u = _merge_boxes(a, b)
                ua = _box_tile_area(u)
                waste = ua - _box_tile_area(a) - _box_tile_area(b) + _box_intersection_tiles(a, b)
                dens = float(u[4]) / max(1.0, float(ua))
                if dens >= 0.30 and waste <= 0.50 * (_box_tile_area(a) + _box_tile_area(b)):
                    if best_merge is None or waste < best_merge[0]:
                        best_merge = (waste, i, j, u)
        if best_merge is None:
            break
        _, bi, bj, bu = best_merge
        comps[bi] = bu
        comps.pop(bj)

    if len(comps) > max_boxes:
        comps.sort(key=lambda b: (b[5], b[4]), reverse=True)
        comps = comps[:max_boxes]

    # Step 4: Density-variance guillotine splitting of the most-empty box up to max_boxes.
    min_split_empty = max(16, int(0.002 * flat.size))
    while len(comps) < max_boxes:
        idx = max(range(len(comps)), key=lambda i: _box_empty_tiles(comps[i]))
        b = comps[idx]
        b_area = _box_tile_area(b)
        b_empty = _box_empty_tiles(b)
        if b_empty < min_split_empty or (b_area > 0 and (float(b[4]) / float(b_area)) >= 0.85):
            break
        x0, y0, x1, y1 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        base_j = _box_j_score(b)
        pb_orig = _tile_box_to_px(b, img_w, img_h, ts, halo_px)
        orig_px = (pb_orig[2] - pb_orig[0]) * (pb_orig[3] - pb_orig[1])
        is_last_split = (len(comps) + 1) >= max_boxes
        cur_over_budget = (
            _union_pixel_area([_tile_box_to_px(c, img_w, img_h, ts, halo_px) for c in comps])
            > max_area_px
        )
        best_split: tuple[float, list[Any], list[Any]] | None = None

        def _consider_split(a_box: list[Any] | None, b_box: list[Any] | None) -> None:
            nonlocal best_split
            if a_box is None or b_box is None or a_box[4] < 4 or b_box[4] < 4:
                return
            if is_last_split:
                pa = _tile_box_to_px(a_box, img_w, img_h, ts, halo_px)
                pb = _tile_box_to_px(b_box, img_w, img_h, ts, halo_px)
                new_px = (pa[2] - pa[0]) * (pa[3] - pa[1]) + (pb[2] - pb[0]) * (pb[3] - pb[1])
                if new_px >= orig_px:
                    return
            gain = _box_j_score(a_box) + _box_j_score(b_box) - base_j
            if best_split is None or gain > best_split[0]:
                best_split = (gain, a_box, b_box)

        for cx in range(x0 + 2, x1 - 1):
            _consider_split(
                _tight_tile_box(sel2d, sal_clean, x0, y0, cx, y1),
                _tight_tile_box(sel2d, sal_clean, cx, y0, x1, y1),
            )

        for cy in range(y0 + 2, y1 - 1):
            _consider_split(
                _tight_tile_box(sel2d, sal_clean, x0, y0, x1, cy),
                _tight_tile_box(sel2d, sal_clean, x0, cy, x1, y1),
            )

        min_gain = 0.0 if cur_over_budget else (0.05 * base_j)
        if best_split is None or best_split[0] <= min_gain:
            break
        _, b1, b2 = best_split
        comps.pop(idx)
        comps.extend([b1, b2])

    # Step 5: Strict pixel coverage cap enforcement via exterior-first smoothed-saliency trimming.
    sal_sm = sal_clean.copy()
    if ty > 1:
        sal_sm[1:, :] += np.float32(0.5) * sal_clean[:-1, :]
        sal_sm[:-1, :] += np.float32(0.5) * sal_clean[1:, :]
    if tx > 1:
        sal_sm[:, 1:] += np.float32(0.5) * sal_clean[:, :-1]
        sal_sm[:, :-1] += np.float32(0.5) * sal_clean[:, 1:]

    def _edge_touches_other(box_idx: int, side: str) -> bool:
        a = comps[box_idx]
        for j, o in enumerate(comps):
            if j == box_idx:
                continue
            if side == "left" and abs(o[2] - a[0]) <= 1 and not (o[3] <= a[1] or o[1] >= a[3]):
                return True
            if side == "right" and abs(a[2] - o[0]) <= 1 and not (o[3] <= a[1] or o[1] >= a[3]):
                return True
            if side == "bottom" and abs(o[3] - a[1]) <= 1 and not (o[2] <= a[0] or o[0] >= a[2]):
                return True
            if side == "top" and abs(a[3] - o[1]) <= 1 and not (o[2] <= a[0] or o[0] >= a[2]):
                return True
        return False

    while comps and _union_pixel_area(
        [_tile_box_to_px(c, img_w, img_h, ts, halo_px) for c in comps]
    ) > max_area_px:
        best_trim: tuple[float, int, int, int, int, int] | None = None
        for idx, b in enumerate(comps):
            x0, y0, x1, y1 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
            bw, bh = x1 - x0, y1 - y0
            cands: list[tuple[str, int, int, int, int, float, int]] = []
            if bw > 1:
                cands.append(("left", x0 + 1, y0, x1, y1, float(sal_sm[y0:y1, x0].sum()), bh))
                cands.append(("right", x0, y0, x1 - 1, y1, float(sal_sm[y0:y1, x1 - 1].sum()), bh))
            if bh > 1:
                cands.append(("bottom", x0, y0 + 1, x1, y1, float(sal_sm[y0, x0:x1].sum()), bw))
                cands.append(("top", x0, y0, x1, y1 - 1, float(sal_sm[y1 - 1, x0:x1].sum()), bw))
            for side, nx0, ny0, nx1, ny1, lost, tiles_saved in cands:
                # Penalize trimming shared interior boundaries between adjacent boxes so we trim
                # outer empty sky/floor before ever opening a gap inside the subject.
                penalty = 2.0 if _edge_touches_other(idx, side) else 1.0
                score = (lost * penalty) / max(1.0, float(tiles_saved))
                if best_trim is None or score < best_trim[0]:
                    best_trim = (score, idx, nx0, ny0, nx1, ny1)

        if best_trim is None:
            # All remaining boxes are 1x1 tiles; drop lowest-energy box if >1 remain.
            if len(comps) > 1:
                drop_idx = min(range(len(comps)), key=lambda i: comps[i][5])
                comps.pop(drop_idx)
                continue
            break

        _, tidx, nx0, ny0, nx1, ny1 = best_trim
        trimmed = _tight_tile_box(sel2d, sal_clean, nx0, ny0, nx1, ny1)
        if trimmed is None:
            comps.pop(tidx)
        else:
            comps[tidx] = trimmed

    if not comps:
        return [], np.zeros((ty, tx), dtype=bool)

    # Step 6: Post-merge overlapping or near-adjacent boxes whenever merging saves/preserves pixels.
    merged_post = True
    while merged_post and len(comps) > 1:
        merged_post = False
        pboxes_cur = [_tile_box_to_px(c, img_w, img_h, ts, halo_px) for c in comps]
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                pa, pb = pboxes_cur[i], pboxes_cur[j]
                iw = max(0, min(pa[2], pb[2]) - max(pa[0], pb[0]))
                ih = max(0, min(pa[3], pb[3]) - max(pa[1], pb[1]))
                inter = iw * ih
                if inter <= 0:
                    continue
                area_a = (pa[2] - pa[0]) * (pa[3] - pa[1])
                area_b = (pb[2] - pb[0]) * (pb[3] - pb[1])
                u = _merge_boxes(comps[i], comps[j])
                pu = _tile_box_to_px(u, img_w, img_h, ts, halo_px)
                area_u = (pu[2] - pu[0]) * (pu[3] - pu[1])
                if inter >= 0.40 * min(area_a, area_b) or area_u <= int(1.02 * (area_a + area_b)):
                    trial = [c for idx_k, c in enumerate(comps) if idx_k not in (i, j)] + [u]
                    if _union_pixel_area(
                        [_tile_box_to_px(c, img_w, img_h, ts, halo_px) for c in trial]
                    ) <= max_area_px:
                        comps = trial
                        merged_post = True
                        break
            if merged_post:
                break

    # Sort deterministically by descending saliency energy, then (y0, x0).
    comps.sort(key=lambda b: (-b[5], b[1], b[0]))

    # Final pixel boxes (strictly clamped if single-tile + halo ever exceeded budget on tiny images).
    eff_halo = halo_px
    pboxes = [_tile_box_to_px(c, img_w, img_h, ts, eff_halo) for c in comps]
    if _union_pixel_area(pboxes) > max_area_px and eff_halo > 0:
        eff_halo = 0
        pboxes = [_tile_box_to_px(c, img_w, img_h, ts, eff_halo) for c in comps]

    # Step 7: Build binary tile mask clipped strictly inside the rendered tile bounds.
    in_boxes = np.zeros((ty, tx), dtype=bool)
    for c in comps:
        in_boxes[int(c[1]) : int(c[3]), int(c[0]) : int(c[2])] = True

    tile_mask = sel2d & in_boxes
    n_halo = max(0, int(expand_halo_tiles))
    for _ in range(n_halo):
        dil = tile_mask.copy()
        if ty > 1:
            dil[1:, :] |= tile_mask[:-1, :]
            dil[:-1, :] |= tile_mask[1:, :]
        if tx > 1:
            dil[:, 1:] |= tile_mask[:, :-1]
            dil[:, :-1] |= tile_mask[:, 1:]
        tile_mask = dil & in_boxes

    return pboxes, tile_mask


def _box_blur_1d(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """Fast O(N) vectorized 1D box filter using prefix sums (edge-replicated padding)."""
    if radius <= 0 or arr.size == 0:
        return arr
    k = 2 * radius + 1
    inv_k = np.float32(1.0 / float(k))
    if axis == 1:
        padded = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
        cs = np.empty((padded.shape[0], padded.shape[1] + 1), dtype=np.float32)
        cs[:, 0] = 0.0
        np.cumsum(padded, axis=1, out=cs[:, 1:])
        return (cs[:, k:] - cs[:, :-k]) * inv_k
    padded = np.pad(arr, ((radius, radius), (0, 0)), mode="edge")
    cs = np.empty((padded.shape[0] + 1, padded.shape[1]), dtype=np.float32)
    cs[0, :] = 0.0
    np.cumsum(padded, axis=0, out=cs[1:, :])
    return (cs[k:, :] - cs[:-k, :]) * inv_k


def feather_composite_linear(
    base_rgba: np.ndarray,
    ref_box_rgba: np.ndarray,
    box_xyxy: tuple[int, int, int, int] | list[int],
    tile_mask_2d: np.ndarray,
    feather_px: int = 6,
    *,
    tile_size: int | None = None,
    in_place: bool = False,
) -> np.ndarray:
    """Blend a native-res linear HDR crop into `base_rgba` using a smooth feathered tile mask.

    Uses a 2-pass separable box filter (C1-continuous tent/quadratic ramp) strictly over
    the ROI and sanitizes any non-finite input values so the result has zero seams and zero NaNs.
    """
    base_arr = np.asarray(base_rgba, dtype=np.float32)
    if base_arr.ndim != 3 or base_arr.shape[2] < 3:
        raise ValueError(f"base_rgba must have shape (H, W, 4), got {base_arr.shape}")

    out = base_arr if (in_place and base_arr.flags.writeable) else np.array(base_arr, dtype=np.float32, copy=True)
    H, W, C = int(out.shape[0]), int(out.shape[1]), int(out.shape[2])

    x0, y0, x1, y1 = (int(box_xyxy[0]), int(box_xyxy[1]), int(box_xyxy[2]), int(box_xyxy[3]))
    x0 = max(0, min(W, x0))
    x1 = max(x0, min(W, x1))
    y0 = max(0, min(H, y0))
    y1 = max(y0, min(H, y1))
    bw = x1 - x0
    bh = y1 - y0
    if bw <= 0 or bh <= 0:
        return out

    ref_arr = np.asarray(ref_box_rgba, dtype=np.float32)
    if ref_arr.ndim != 3 or ref_arr.shape[0] <= 0 or ref_arr.shape[1] <= 0:
        return out

    eff_h = min(bh, int(ref_arr.shape[0]))
    eff_w = min(bw, int(ref_arr.shape[1]))
    eff_c = min(C, int(ref_arr.shape[2]))
    x1_e = x0 + eff_w
    y1_e = y0 + eff_h

    mask_2d = np.asarray(tile_mask_2d, dtype=bool)
    if mask_2d.ndim != 2 or mask_2d.size == 0:
        return out
    ty, tx = int(mask_2d.shape[0]), int(mask_2d.shape[1])

    if tile_size is not None and int(tile_size) > 0:
        ts_y = ts_x = int(tile_size)
    else:
        ts_y = max(1, math.ceil(H / ty))
        ts_x = max(1, math.ceil(W / tx))

    fpx = max(0, int(feather_px))
    px0 = max(0, x0 - fpx)
    py0 = max(0, y0 - fpx)
    px1 = min(W, x1_e + fpx)
    py1 = min(H, y1_e + fpx)

    ys = np.minimum(np.arange(py0, py1, dtype=np.int32) // ts_y, ty - 1)
    xs = np.minimum(np.arange(px0, px1, dtype=np.int32) // ts_x, tx - 1)
    w_pad = mask_2d[np.ix_(ys, xs)].astype(np.float32)

    if fpx > 0 and w_pad.size > 0:
        r1 = max(1, fpx // 2)
        r2 = max(1, fpx - r1)
        w_pad = _box_blur_1d(_box_blur_1d(w_pad, r1, axis=1), r1, axis=0)
        w_pad = _box_blur_1d(_box_blur_1d(w_pad, r2, axis=1), r2, axis=0)

    w = np.clip(
        w_pad[y0 - py0 : y1_e - py0, x0 - px0 : x1_e - px0],
        np.float32(0.0),
        np.float32(1.0),
    )

    # Guard against rectangular seams if a custom tile_mask touches an interior box edge.
    if fpx > 0:
        if x0 > 0 and float(w[:, 0].max()) > 1e-4:
            k = min(fpx, eff_w)
            ramp = np.linspace(0.0, 1.0, k + 1, dtype=np.float32)[:-1]
            w[:, :k] *= ramp[np.newaxis, :]
        if x1_e < W and float(w[:, -1].max()) > 1e-4:
            k = min(fpx, eff_w)
            ramp = np.linspace(1.0, 0.0, k + 1, dtype=np.float32)[1:]
            w[:, eff_w - k :] *= ramp[np.newaxis, :]
        if y0 > 0 and float(w[0, :].max()) > 1e-4:
            k = min(fpx, eff_h)
            ramp = np.linspace(0.0, 1.0, k + 1, dtype=np.float32)[:-1]
            w[:k, :] *= ramp[:, np.newaxis]
        if y1_e < H and float(w[-1, :].max()) > 1e-4:
            k = min(fpx, eff_h)
            ramp = np.linspace(1.0, 0.0, k + 1, dtype=np.float32)[1:]
            w[eff_h - k :, :] *= ramp[:, np.newaxis]

    base_roi = out[y0:y1_e, x0:x1_e, :eff_c]
    ref_roi = ref_arr[:eff_h, :eff_w, :eff_c]

    # Never propagate NaN/Inf from refinement pixels; sanitize base pixels as well.
    ref_finite = np.all(np.isfinite(ref_roi), axis=-1)
    if not np.all(ref_finite):
        w = np.where(ref_finite, w, np.float32(0.0))
        ref_clean = np.nan_to_num(ref_roi, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        ref_clean = ref_roi

    if not np.all(np.isfinite(base_roi)):
        base_roi = np.nan_to_num(base_roi, nan=0.0, posinf=65504.0, neginf=0.0)

    w3 = w[:, :, np.newaxis]
    blended = (np.float32(1.0) - w3) * base_roi + w3 * ref_clean
    np.nan_to_num(blended, copy=False, nan=0.0, posinf=65504.0, neginf=0.0)
    out[y0:y1_e, x0:x1_e, :eff_c] = blended
    return out


def _snapshot_image_settings(scene: Any) -> dict[str, Any]:
    ims = scene.render.image_settings
    return {
        "media_type": getattr(ims, "media_type", None),
        "file_format": ims.file_format,
        "color_depth": ims.color_depth,
        "color_mode": ims.color_mode,
        "exr_codec": getattr(ims, "exr_codec", None),
    }


def _restore_image_settings(scene: Any, snap: dict[str, Any]) -> None:
    ims = scene.render.image_settings
    if snap.get("media_type") is not None and hasattr(ims, "media_type"):
        try:
            ims.media_type = snap["media_type"]
        except Exception:
            pass
    for attr in ("file_format", "color_depth", "color_mode"):
        try:
            setattr(ims, attr, snap[attr])
        except Exception:
            pass
    if snap.get("exr_codec") is not None and hasattr(ims, "exr_codec"):
        try:
            ims.exr_codec = snap["exr_codec"]
        except Exception:
            pass


def _try_save_render_result(scene: Any, target_path: str) -> bool:
    if bpy is None:
        return False
    rr = bpy.data.images.get("Render Result")
    if rr is None:
        return False
    prev_mtime = os.stat(target_path).st_mtime_ns if os.path.exists(target_path) else None
    try:
        rr.save_render(target_path, scene=scene)
    except Exception:
        return False
    if not os.path.isfile(target_path):
        return False
    st = os.stat(target_path)
    return st.st_size > 0 and (prev_mtime is None or st.st_mtime_ns != prev_mtime)


def run_selective_native_refinement(
    scene: Any,
    base_rgba: np.ndarray,
    output_w: int,
    output_h: int,
    refine_fraction: float = 0.30,
    refine_samples: int = 32,
    denoiser: str = "metalfx_1x",
    *,
    tile_size: int = 16,
    max_boxes: int = 3,
    halo_px: int = 8,
    feather_px: int = 6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Selectively refine high-detail tiles at native 1:1 resolution and blend into `base_rgba`.

    Keeps `scene.render.use_persistent_data = True` (zero BVH rebuild), uses Cycles 0016
    direct SHM readback for each border crop with clean EXR fallback, and atomically restores
    all Blender render/Cycles/border settings and environment variables in `finally`.
    """
    if bpy is None or configure_cycles_metalrt is None:
        raise RuntimeError("run_selective_native_refinement requires Blender (bpy) runtime")

    out_w = int(output_w)
    out_h = int(output_h)
    refined = np.array(base_rgba, dtype=np.float32, copy=True)
    if refined.shape != (out_h, out_w, 4):
        raise ValueError(
            f"base_rgba shape {refined.shape} does not match expected ({out_h}, {out_w}, 4)"
        )
    np.nan_to_num(refined, copy=False, nan=0.0, posinf=65504.0, neginf=0.0)

    req_samples = max(1, int(refine_samples))
    dn_mode = str(denoiser or "metalfx_1x").strip().lower()

    t_sal0 = time.perf_counter()
    saliency_grid = compute_tile_saliency(refined, tile_size=tile_size)
    boxes, tile_mask_2d = select_refinement_boxes(
        saliency_grid=saliency_grid,
        img_w=out_w,
        img_h=out_h,
        refine_fraction=refine_fraction,
        tile_size=tile_size,
        max_boxes=max_boxes,
        halo_px=halo_px,
    )
    saliency_ms = (time.perf_counter() - t_sal0) * 1000.0

    pixel_coverage = float(_union_pixel_area(boxes)) / max(1.0, float(out_w * out_h))
    tiles_selected = int(tile_mask_2d.sum())
    total_tiles = int(tile_mask_2d.size)

    if not boxes or tiles_selected <= 0:
        return refined, {
            "boxes": [],
            "boxes_rendered": 0,
            "tiles_selected": 0,
            "total_tiles": total_tiles,
            "tile_size": int(tile_size),
            "refine_fraction_requested": round(float(refine_fraction), 4),
            "refine_samples": req_samples,
            "denoiser": dn_mode,
            "pixel_coverage_fraction": 0.0,
            "saliency_ms": round(saliency_ms, 3),
            "refine_render_ms": 0.0,
            "blend_ms": 0.0,
            "shm_direct_boxes": 0,
        }

    vl = scene.view_layers[0] if len(scene.view_layers) > 0 else None

    # Snapshot all mutable Blender render/Cycles/border settings for atomic restore.
    orig_engine = scene.render.engine
    orig_persistent = bool(scene.render.use_persistent_data)
    orig_border = bool(scene.render.use_border)
    orig_crop = bool(scene.render.use_crop_to_border)
    orig_bmin_x = float(scene.render.border_min_x)
    orig_bmax_x = float(scene.render.border_max_x)
    orig_bmin_y = float(scene.render.border_min_y)
    orig_bmax_y = float(scene.render.border_max_y)
    orig_rx = int(scene.render.resolution_x)
    orig_ry = int(scene.render.resolution_y)
    orig_pct = int(scene.render.resolution_percentage)
    orig_fp = scene.render.filepath
    orig_use_ext = bool(scene.render.use_file_extension)
    orig_use_comp = bool(scene.render.use_compositing)
    orig_comp_ng = scene.compositing_node_group
    orig_ims = _snapshot_image_settings(scene)

    orig_samples = int(scene.cycles.samples)
    orig_adaptive = bool(scene.cycles.use_adaptive_sampling)
    orig_denoise = bool(scene.cycles.use_denoising)
    orig_denoiser = getattr(scene.cycles, "denoiser", None)
    orig_denoise_gpu = getattr(scene.cycles, "denoising_use_gpu", None)
    orig_denoise_qual = getattr(scene.cycles, "denoising_quality", None)
    orig_denoise_passes = getattr(scene.cycles, "denoising_input_passes", None)
    orig_vl_use_denoise = (
        getattr(vl.cycles, "use_denoising", None)
        if (vl is not None and hasattr(vl, "cycles"))
        else None
    )

    tmpdir = tempfile.mkdtemp(prefix="albedo_sref_")
    temp_shm_paths: list[str] = []
    refine_render_ms = 0.0
    blend_ms = 0.0
    shm_direct_boxes = 0
    boxes_rendered = 0

    try:
        metalrt = configure_cycles_metalrt(scene)
        scene.render.use_persistent_data = True
        scene.render.resolution_x = out_w
        scene.render.resolution_y = out_h
        scene.render.resolution_percentage = 100
        scene.render.use_border = True
        scene.render.use_crop_to_border = True
        scene.render.use_compositing = False
        scene.compositing_node_group = None
        scene.render.use_file_extension = False

        scene.cycles.samples = req_samples
        scene.cycles.use_adaptive_sampling = False
        scene.update_tag()

        base_env: dict[str, str | None] = {
            "CYCLES_ALBEDO_METALFX_UPSCALE": "1.0",
            "CYCLES_ALBEDO_METALFX_TEMPORAL": "0",
            "CYCLES_ALBEDO_METALFX_RESET": "1",
            "CYCLES_ALBEDO_METALFX_SUBFRAMES": "1",
        }
        if "ALBEDO_METALFX_SUBFRAMES" in os.environ:
            base_env["ALBEDO_METALFX_SUBFRAMES"] = "1"
        if "ALBEDO_METALFX_UPSCALE" in os.environ:
            base_env["ALBEDO_METALFX_UPSCALE"] = "1.0"
        if "ALBEDO_METALFX_RESET" in os.environ:
            base_env["ALBEDO_METALFX_RESET"] = "1"
        if dn_mode in ("none", "off", "raw"):
            scene.cycles.use_denoising = False
            if vl is not None and hasattr(vl, "cycles") and hasattr(vl.cycles, "use_denoising"):
                try:
                    vl.cycles.use_denoising = False
                except Exception:
                    pass
            base_env["CYCLES_ALBEDO_METALFX"] = "0"
        elif dn_mode == "oidn":
            scene.cycles.use_denoising = True
            if hasattr(scene.cycles, "denoiser"):
                try:
                    scene.cycles.denoiser = "OPENIMAGEDENOISE"
                except Exception:
                    pass
            if hasattr(scene.cycles, "denoising_use_gpu"):
                try:
                    scene.cycles.denoising_use_gpu = bool(metalrt)
                except Exception:
                    pass
            if hasattr(scene.cycles, "denoising_quality"):
                try:
                    scene.cycles.denoising_quality = "BALANCED"
                except Exception:
                    pass
            if hasattr(scene.cycles, "denoising_input_passes"):
                try:
                    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
                except Exception:
                    pass
            if vl is not None and hasattr(vl, "cycles") and hasattr(vl.cycles, "use_denoising"):
                try:
                    vl.cycles.use_denoising = True
                except Exception:
                    pass
            base_env["CYCLES_ALBEDO_METALFX"] = "0"
        else:
            # Default: native 1:1 in-process MetalFX denoiser (falls back cleanly to OIDN on stock).
            scene.cycles.use_denoising = True
            if hasattr(scene.cycles, "denoiser"):
                try:
                    scene.cycles.denoiser = "OPENIMAGEDENOISE"
                except Exception:
                    pass
            if hasattr(scene.cycles, "denoising_use_gpu"):
                try:
                    scene.cycles.denoising_use_gpu = bool(metalrt)
                except Exception:
                    pass
            if hasattr(scene.cycles, "denoising_quality"):
                try:
                    scene.cycles.denoising_quality = "BALANCED"
                except Exception:
                    pass
            if hasattr(scene.cycles, "denoising_input_passes"):
                try:
                    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
                except Exception:
                    pass
            if vl is not None and hasattr(vl, "cycles") and hasattr(vl.cycles, "use_denoising"):
                try:
                    vl.cycles.use_denoising = True
                except Exception:
                    pass
            base_env["CYCLES_ALBEDO_METALFX"] = "1" if metalrt else "0"

        for box_idx, (x0, y0, x1, y1) in enumerate(boxes):
            bw = x1 - x0
            bh = y1 - y0
            if bw <= 0 or bh <= 0:
                continue

            scene.render.border_min_x = _pixel_to_blender_border(x0, out_w)
            scene.render.border_max_x = _pixel_to_blender_border(x1, out_w)
            scene.render.border_min_y = _pixel_to_blender_border(y0, out_h)
            scene.render.border_max_y = _pixel_to_blender_border(y1, out_h)

            box_shm_path = _allocate_shm_path(f"sref_b{box_idx}")
            temp_shm_paths.append(box_shm_path)
            box_env = dict(base_env)
            box_env["CYCLES_ALBEDO_METALFX_SUBFRAMES"] = "1"
            box_env["CYCLES_ALBEDO_METALFX_UPSCALE"] = "1.0"
            box_env["CYCLES_ALBEDO_METALFX_TEMPORAL"] = "0"
            box_env["CYCLES_ALBEDO_METALFX_RESET"] = "1"
            box_env["CYCLES_ALBEDO_SHM_OUT"] = box_shm_path
            if "ALBEDO_SHM_OUT" in os.environ:
                box_env["ALBEDO_SHM_OUT"] = box_shm_path
            scene.update_tag()
            if vl is not None:
                vl.update()

            t_r0 = time.perf_counter()
            with _scoped_env(box_env):
                bpy.ops.render.render(write_still=False, scene=scene.name)

            meta = _validate_box_shm(box_shm_path, expected_w=bw, expected_h=bh, dim_tolerance=2)
            if meta is not None:
                _m, mmap_arr = read_shm_frame(box_shm_path)
                try:
                    ref_box_rgba = np.array(mmap_arr, dtype=np.float32, copy=True)
                finally:
                    _close_mmap_view(mmap_arr)
                    del mmap_arr
                _unlink_silent(box_shm_path)
                shm_direct_boxes += 1
            else:
                _unlink_silent(box_shm_path)
                exr_path = os.path.join(tmpdir, f"sref_box_{box_idx}.exr")
                ims = scene.render.image_settings
                if hasattr(ims, "media_type"):
                    try:
                        ims.media_type = "IMAGE"
                    except Exception:
                        pass
                ims.file_format = "OPEN_EXR"
                ims.color_depth = "32"
                ims.color_mode = "RGBA"
                if hasattr(ims, "exr_codec"):
                    try:
                        ims.exr_codec = "NONE"
                    except Exception:
                        pass
                scene.render.filepath = exr_path
                if not _try_save_render_result(scene, exr_path):
                    fallback_env = {k: v for k, v in box_env.items() if k != "CYCLES_ALBEDO_SHM_OUT"}
                    with _scoped_env(fallback_env):
                        bpy.ops.render.render(write_still=True, scene=scene.name)
                try:
                    ref_box_rgba = _load_exr_rgba_f32(exr_path)
                finally:
                    _unlink_silent(exr_path)

            refine_render_ms += (time.perf_counter() - t_r0) * 1000.0
            boxes_rendered += 1

            t_b0 = time.perf_counter()
            feather_composite_linear(
                base_rgba=refined,
                ref_box_rgba=ref_box_rgba,
                box_xyxy=(x0, y0, x1, y1),
                tile_mask_2d=tile_mask_2d,
                feather_px=feather_px,
                tile_size=tile_size,
                in_place=True,
            )
            blend_ms += (time.perf_counter() - t_b0) * 1000.0

    finally:
        # Atomically restore every modified Blender property (keeping persistent_data warm as before).
        scene.render.border_min_x = orig_bmin_x
        scene.render.border_max_x = orig_bmax_x
        scene.render.border_min_y = orig_bmin_y
        scene.render.border_max_y = orig_bmax_y
        scene.render.use_border = orig_border
        scene.render.use_crop_to_border = orig_crop
        scene.render.resolution_x = orig_rx
        scene.render.resolution_y = orig_ry
        scene.render.resolution_percentage = orig_pct
        scene.render.use_persistent_data = orig_persistent
        scene.render.filepath = orig_fp
        scene.render.use_file_extension = orig_use_ext
        scene.compositing_node_group = orig_comp_ng
        scene.render.use_compositing = orig_use_comp
        _restore_image_settings(scene, orig_ims)
        scene.render.engine = orig_engine

        scene.cycles.samples = orig_samples
        scene.cycles.use_adaptive_sampling = orig_adaptive
        scene.cycles.use_denoising = orig_denoise
        if orig_denoiser is not None and hasattr(scene.cycles, "denoiser"):
            try:
                scene.cycles.denoiser = orig_denoiser
            except Exception:
                pass
        if orig_denoise_gpu is not None and hasattr(scene.cycles, "denoising_use_gpu"):
            try:
                scene.cycles.denoising_use_gpu = orig_denoise_gpu
            except Exception:
                pass
        if orig_denoise_qual is not None and hasattr(scene.cycles, "denoising_quality"):
            try:
                scene.cycles.denoising_quality = orig_denoise_qual
            except Exception:
                pass
        if orig_denoise_passes is not None and hasattr(scene.cycles, "denoising_input_passes"):
            try:
                scene.cycles.denoising_input_passes = orig_denoise_passes
            except Exception:
                pass
        if orig_vl_use_denoise is not None and vl is not None and hasattr(vl, "cycles") and hasattr(vl.cycles, "use_denoising"):
            try:
                vl.cycles.use_denoising = orig_vl_use_denoise
            except Exception:
                pass

        for p in temp_shm_paths:
            _unlink_silent(p)
        shutil.rmtree(tmpdir, ignore_errors=True)

    telemetry: dict[str, Any] = {
        "boxes": [[int(x0), int(y0), int(x1), int(y1)] for (x0, y0, x1, y1) in boxes],
        "boxes_rendered": int(boxes_rendered),
        "tiles_selected": tiles_selected,
        "total_tiles": total_tiles,
        "tile_size": int(tile_size),
        "refine_fraction_requested": round(float(refine_fraction), 4),
        "refine_samples": req_samples,
        "denoiser": dn_mode,
        "pixel_coverage_fraction": round(pixel_coverage, 4),
        "saliency_ms": round(saliency_ms, 3),
        "refine_render_ms": round(refine_render_ms, 3),
        "blend_ms": round(blend_ms, 3),
        "shm_direct_boxes": int(shm_direct_boxes),
    }
    return refined, telemetry
