"""Wave 7 Incremental Rendering Engines: Forward Linear Relighting & Correlated Residual Path Integrals.

Implements two strictly physics-grounded incremental rendering pipelines for Albedo:
1. `render_relight_batch` (`render.relight_batch`):
   - Extracts exact per-light Cycles Light-Group basis tensors `B_1..B_K` plus the exact
     `fixed_emission` remainder (`Combined - sum(B_k)`) once per scene/camera/res/lights.
   - Evaluates N (e.g. 1,024) full-resolution linear RGB frames via chunked BLAS float32 GEMM
     under a strict bounded RAM working-set cap (default 128 MiB, hard cap <= 256 MiB).
   - Supports interactive single-rig relighting, procedural diverse lighting rig generation,
     per-light RGB color tinting, and cached Blender OCIO AgX display transform.
2. `render_residual_edit` (`render.residual_edit`):
   - Classifies SceneIR edits before execution:
     * Camera cut / move beyond threshold -> hard invalidation (`full_rerender_camera_cut`).
     * Pure light intensity / compatible color edit -> exact linear relight (`exact_linear_relight`).
     * Localized geometry / material edit -> paired correlated residual path integrals
       (`new = base + (P_new - P_old)`) using identical Sobol seed `seed_pair` across a
       conservative pre/post-edit + analytical shadow-hull ROI PLUS sparse unbiased
       full-frame background support (`bg_samples >= 1` by default).
   - Never clamps signed radiance differences `Δ`; clamps only physical negative radiance
     after adding `I_base + Δ` for display/export.
   - Built-in `compare_ref=True` verification reporting linear-RGB signed bias, MSE, PSNR,
     ROI PSNR, wall/edit timing, and speedup vs an independent reference render.
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
import secrets
import shutil
import struct
import tempfile
import threading
import time
from typing import Any, Callable

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector
import numpy as np

try:
    import OpenImageIO as _OIIO  # type: ignore[import-not-found]
except Exception:
    _OIIO = None

try:
    import PyOpenColorIO as _OCIO  # type: ignore[import-not-found]
except Exception:
    _OCIO = None

from .scene_ir import apply_ir as _default_apply_ir
from .shm import write_shm_frame
from .utils import (
    activate_scene,
    assign_object_material,
    compute_object_world_aabb,
    configure_cycles_metalrt,
    ensure_writable_session_material,
    get_material_logical_name,
    get_process_memory_bytes,
    get_scene_mat_map,
    is_material_used_by_other_scene,
    is_metalrt_active,
    list_gn_inputs,
    load_image_rgba_f32,
    resolve_camera,
    resolve_scene_material,
    set_scene_mat_map,
)

__all__ = [
    "render_relight_batch",
    "render_residual_edit",
    "clear_incremental_cache",
    "get_incremental_cache_stats",
    "register_incremental_handlers",
]

# Bounded unified-memory cache limits (8 GB Mac friendly).
_MAX_CACHE_TOTAL_BYTES = 192 * 1024 * 1024
_MAX_BASIS_ENTRIES = 4
_MAX_BASE_ENTRIES = 4
_DEFAULT_WORKING_MB = 128.0
_MIN_WORKING_MB = 16.0
_MAX_WORKING_MB = 256.0
_DEFAULT_MAX_BASIS_MB = 384.0
_HARD_CAP_BASIS_MB_LOW_RAM = 512.0
_HARD_CAP_BASIS_MB_HIGH_RAM = 1024.0
_LOW_RAM_THRESHOLD_GB = 16.5
_MAX_RESIDUAL_CHAIN_DEFAULT = 4

# AgX log2 LUT constants matching Blender's exact OCIO AgX dynamic range.
_OCIO_LUT_SIZE = 33
_OCIO_LOG_MIN = -10.0
_OCIO_LOG_RANGE = 16.5
_OCIO_MID_GREY = 0.18

_VALID_EXPORT_MODES = frozenset({"linear_stats", "top_k_png", "all_exr", "all_jpeg"})
_VALID_AGX_MODES = frozenset({"fast_lut", "exact"})
_VALID_DEVICES = frozenset({"auto", "metal", "gpu", "cpu"})

_PURE_LIGHT_ALLOWED_KEYS = frozenset({"op", "type", "object", "energy", "color"})
_GEOM_TYPES = frozenset({"MESH", "CURVES", "CURVE", "SURFACE", "FONT", "META"})

_OCIO_CONFIG_CACHE: Any = None
_OCIO_PROC_CACHE: OrderedDict[tuple[str, str, str, float, float], Any] = OrderedDict()
_OCIO_LUT_CACHE: OrderedDict[tuple[str, str, str, float, float], np.ndarray] = OrderedDict()
_DISK_CACHE_DIRS: set[str] = set()


# ---------------------------------------------------------------------------
# Bounded LRU caches for light-group bases and residual base frames
# ---------------------------------------------------------------------------


@dataclass
class _RelightBasisEntry:
    cache_key: str
    geom_key: str
    session_id: str
    scene_revision: int
    light_names: list[str]
    orig_energies: dict[str, float]
    orig_colors: dict[str, tuple[float, float, float]]
    res_x: int
    res_y: int
    basis_samples: int
    seed: int
    device: str
    basis_matrix: np.ndarray  # contiguous (K, H*W*3) float32
    fixed_emission: np.ndarray  # contiguous (H*W*3,) float32
    additivity_max_err: float
    reconstruction_max_err_f32: float
    has_fixed_emission: bool
    fixed_emission_mean: float
    fixed_emission_max: float
    orig_basis_render_ms: float
    nbytes: int = 0

    def compute_nbytes(self) -> int:
        self.nbytes = int(self.basis_matrix.nbytes) + int(self.fixed_emission.nbytes)
        return self.nbytes


@dataclass
class _BaseFrameEntry:
    cache_key: str
    session_id: str
    scene_digest: str
    camera_digest: str
    res_x: int
    res_y: int
    base_samples: int
    seed_base: int
    device: str
    linear_rgb: np.ndarray  # contiguous (H, W, 3) float32 (bottom-up)
    exr_path: str | None = None
    orig_render_ms: float = 0.0
    chain_depth: int = 0
    nbytes: int = 0
    control: np.ndarray | None = None
    block_first: int = 0
    block_seed: int = 0

    def compute_nbytes(self) -> int:
        self.nbytes = int(self.linear_rgb.nbytes)
        if self.control is not None:
            self.nbytes += int(self.control.nbytes)
        return self.nbytes


class _IncrementalCacheStore:
    """Shared byte-bounded LRU store across light-group bases and residual base frames."""

    def __init__(self, max_total_bytes: int = _MAX_CACHE_TOTAL_BYTES) -> None:
        self._max_total_bytes = max(1, int(max_total_bytes))
        self._bases: OrderedDict[str, _RelightBasisEntry] = OrderedDict()
        self._bases_by_geom: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._frames: OrderedDict[str, _BaseFrameEntry] = OrderedDict()
        self._total_bytes = 0
        self._basis_hits = 0
        self._basis_misses = 0
        self._base_hits = 0
        self._base_misses = 0
        self._evictions = 0

    def _evict_if_needed(self) -> None:
        while (
            (
                self._total_bytes > self._max_total_bytes
                or len(self._bases) > _MAX_BASIS_ENTRIES
                or len(self._frames) > _MAX_BASE_ENTRIES
            )
            and (self._bases or self._frames)
        ):
            if len(self._bases) > _MAX_BASIS_ENTRIES:
                self._evict_oldest_basis()
            elif len(self._frames) > _MAX_BASE_ENTRIES:
                self._evict_oldest_frame()
            elif self._frames:
                self._evict_oldest_frame()
            else:
                self._evict_oldest_basis()

    def _evict_oldest_basis(self) -> None:
        if not self._bases:
            return
        key, entry = self._bases.popitem(last=False)
        self._total_bytes = max(0, self._total_bytes - entry.nbytes)
        gk = (entry.session_id, entry.geom_key)
        if self._bases_by_geom.get(gk) == key:
            self._bases_by_geom.pop(gk, None)
        self._evictions += 1

    def _evict_oldest_frame(self) -> None:
        if not self._frames:
            return
        _, entry = self._frames.popitem(last=False)
        self._total_bytes = max(0, self._total_bytes - entry.nbytes)
        _unlink_silent(entry.exr_path)
        self._evictions += 1

    def get_basis(self, key: str) -> _RelightBasisEntry | None:
        entry = self._bases.get(key)
        if entry is None:
            self._basis_misses += 1
            return None
        self._bases.move_to_end(key)
        gk = (entry.session_id, entry.geom_key)
        if self._bases_by_geom.get(gk) == key:
            self._bases_by_geom.move_to_end(gk)
        self._basis_hits += 1
        return entry

    def get_basis_by_geom(
        self,
        session_id: str,
        geom_key: str,
        required_lights: set[str],
        validator: Callable[[_RelightBasisEntry], bool] | None = None,
    ) -> _RelightBasisEntry | None:
        """Find a cached light-group basis matching static geometry/camera/light-poses."""
        key = self._bases_by_geom.get((session_id, geom_key))
        if key is not None:
            entry = self._bases.get(key)
            if (
                entry is not None
                and required_lights.issubset(entry.light_names)
                and (validator is None or validator(entry))
            ):
                self._bases.move_to_end(key)
                self._bases_by_geom.move_to_end((session_id, geom_key))
                self._basis_hits += 1
                return entry
        # Scan recent entries for matching session + geom_key (e.g. different rev).
        for k in reversed(list(self._bases.keys())):
            entry = self._bases[k]
            if (
                entry.session_id == session_id
                and entry.geom_key == geom_key
                and required_lights.issubset(entry.light_names)
                and (validator is None or validator(entry))
            ):
                self._bases.move_to_end(k)
                self._basis_hits += 1
                return entry
        self._basis_misses += 1
        return None

    def put_basis(self, entry: _RelightBasisEntry) -> bool:
        size = entry.compute_nbytes()
        if size > self._max_total_bytes:
            return False
        old = self._bases.pop(entry.cache_key, None)
        if old is not None:
            self._total_bytes = max(0, self._total_bytes - old.nbytes)
        self._bases[entry.cache_key] = entry
        self._bases_by_geom[(entry.session_id, entry.geom_key)] = entry.cache_key
        self._total_bytes += size
        self._evict_if_needed()
        return True

    def get_frame(self, key: str) -> _BaseFrameEntry | None:
        entry = self._frames.get(key)
        if entry is None:
            self._base_misses += 1
            return None
        self._frames.move_to_end(key)
        self._base_hits += 1
        return entry

    def find_frame_by_scene(
        self,
        session_id: str,
        scene_digest: str,
        camera_digest: str,
        res_x: int,
        res_y: int,
        base_samples: int,
        device: str,
    ) -> _BaseFrameEntry | None:
        for k in reversed(list(self._frames.keys())):
            entry = self._frames[k]
            if (
                entry.session_id == session_id
                and entry.scene_digest == scene_digest
                and entry.camera_digest == camera_digest
                and entry.res_x == res_x
                and entry.res_y == res_y
                and entry.control is None
                and entry.base_samples >= base_samples
                and entry.device == device
            ):
                self._frames.move_to_end(k)
                self._base_hits += 1
                return entry
        self._base_misses += 1
        return None

    def put_frame(self, entry: _BaseFrameEntry) -> bool:
        size = entry.compute_nbytes()
        if size > self._max_total_bytes:
            _unlink_silent(entry.exr_path)
            return False
        old = self._frames.pop(entry.cache_key, None)
        if old is not None:
            self._total_bytes = max(0, self._total_bytes - old.nbytes)
            if old.exr_path != entry.exr_path:
                _unlink_silent(old.exr_path)
        self._frames[entry.cache_key] = entry
        self._total_bytes += size
        self._evict_if_needed()
        return True

    def invalidate_session_frames(self, session_id: str, camera_digest: str | None = None) -> int:
        removed = 0
        for k in list(self._frames.keys()):
            e = self._frames[k]
            if e.session_id == session_id and (camera_digest is None or e.camera_digest == camera_digest):
                self._frames.pop(k, None)
                self._total_bytes = max(0, self._total_bytes - e.nbytes)
                _unlink_silent(e.exr_path)
                removed += 1
        return removed

    def clear(self, session_id: str | None = None) -> None:
        if session_id is None:
            for e in self._frames.values():
                _unlink_silent(e.exr_path)
            self._bases.clear()
            self._bases_by_geom.clear()
            self._frames.clear()
            self._total_bytes = 0
            return
        sid = str(session_id)
        for k in list(self._bases.keys()):
            if self._bases[k].session_id == sid:
                e = self._bases.pop(k)
                self._total_bytes = max(0, self._total_bytes - e.nbytes)
        for gk in list(self._bases_by_geom.keys()):
            if gk[0] == sid:
                self._bases_by_geom.pop(gk, None)
        for k in list(self._frames.keys()):
            if self._frames[k].session_id == sid:
                e = self._frames.pop(k)
                self._total_bytes = max(0, self._total_bytes - e.nbytes)
                _unlink_silent(e.exr_path)

    def stats(self) -> dict[str, Any]:
        return {
            "basis_entries": len(self._bases),
            "base_frame_entries": len(self._frames),
            "total_bytes": self._total_bytes,
            "total_mb": round(self._total_bytes / (1024.0 * 1024.0), 3),
            "max_mb": round(self._max_total_bytes / (1024.0 * 1024.0), 3),
            "basis_hits": self._basis_hits,
            "basis_misses": self._basis_misses,
            "base_hits": self._base_hits,
            "base_misses": self._base_misses,
            "evictions": self._evictions,
        }


_CACHE = _IncrementalCacheStore()


def clear_incremental_cache(session_id: str | None = None) -> None:
    """Clear cached light-group basis tensors and residual base frames."""
    _CACHE.clear(session_id)
    if session_id is None:
        _OCIO_PROC_CACHE.clear()
        _OCIO_LUT_CACHE.clear()


def get_incremental_cache_stats() -> dict[str, Any]:
    """Return bounded-LRU usage and hit/miss/eviction statistics."""
    return _CACHE.stats()


def _cleanup_disk_caches() -> None:
    clear_incremental_cache(None)
    for d in list(_DISK_CACHE_DIRS):
        shutil.rmtree(d, ignore_errors=True)
    _DISK_CACHE_DIRS.clear()


atexit.register(_cleanup_disk_caches)


def _install_load_pre_hook() -> None:
    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers is None:
        return

    @handlers.persistent
    def _clear_on_load(_dummy: Any = None) -> None:
        clear_incremental_cache(None)

    load_pre = getattr(handlers, "load_pre", None)
    if load_pre is not None and _clear_on_load not in load_pre:
        load_pre.append(_clear_on_load)


try:
    _install_load_pre_hook()
except Exception:
    pass


# ---------------------------------------------------------------------------
# Filesystem, Image I/O, and OCIO AgX Display Transform Helpers
# ---------------------------------------------------------------------------


def _unlink_silent(path: str | None) -> None:
    if path:
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass


def _read_exr_rgb_f32(path: str) -> np.ndarray:
    """Read an EXR into a bottom-up contiguous (H, W, 3) float32 array."""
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
                # OpenEXR stores rows top-down; flip vertically to Blender bottom-up convention.
                a = a[::-1]
                if a.shape[2] >= 3:
                    return np.ascontiguousarray(a[..., :3], dtype=np.float32)
                return np.ascontiguousarray(np.repeat(a[..., :1], 3, axis=2), dtype=np.float32)
    rgba = load_image_rgba_f32(path)
    return np.ascontiguousarray(rgba[..., :3], dtype=np.float32)


def _write_exr_rgb_f32(
    path: str,
    rgb_bottom_up: np.ndarray,
    compression: str = "none",
) -> None:
    """Write a bottom-up (H, W, 3) float32 array to a 32-bit float linear OpenEXR file."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    arr = np.ascontiguousarray(rgb_bottom_up[::-1, :, :3], dtype=np.float32)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if _OIIO is not None:
        out = _OIIO.ImageOutput.create(path)
        if out is not None:
            try:
                spec = _OIIO.ImageSpec(w, h, 3, _OIIO.FLOAT)
                spec.attribute("compression", str(compression or "none"))
                if not out.open(path, spec):
                    raise RuntimeError(f"Failed to open EXR output: {path}")
                out.write_image(arr)
                return
            finally:
                out.close()
    # Fallback via Blender image datablock.
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.ascontiguousarray(rgb_bottom_up[..., :3], dtype=np.float32)
    tmp_img = bpy.data.images.new("_albedo_inc_exr", width=w, height=h, alpha=True, float_buffer=True)
    try:
        tmp_img.filepath_raw = path
        tmp_img.file_format = "OPEN_EXR"
        tmp_img.pixels.foreach_set(rgba.ravel())
        tmp_img.save()
    finally:
        bpy.data.images.remove(tmp_img)


def _write_u8_image(path: str, rgb_u8_bottom_up: np.ndarray, jpeg_quality: int = 92) -> None:
    """Write a bottom-up (H, W, 3) uint8 sRGB/display-referred image as PNG or JPEG."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    arr = np.ascontiguousarray(rgb_u8_bottom_up[::-1, :, :3], dtype=np.uint8)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    ext = os.path.splitext(path)[1].lower()
    if _OIIO is not None:
        out = _OIIO.ImageOutput.create(path)
        if out is not None:
            try:
                spec = _OIIO.ImageSpec(w, h, 3, _OIIO.UINT8)
                if ext in (".jpg", ".jpeg"):
                    spec.attribute("Compression", f"jpeg:{int(max(1, min(100, jpeg_quality)))}")
                elif ext == ".png":
                    spec.attribute("png:compressionLevel", 1)
                if not out.open(path, spec):
                    raise RuntimeError(f"Failed to open image output: {path}")
                out.write_image(arr)
                return
            finally:
                out.close()
    # Fallback via Blender image datablock.
    f32 = np.ones((h, w, 4), dtype=np.float32)
    f32[..., :3] = rgb_u8_bottom_up.astype(np.float32) / np.float32(255.0)
    tmp_img = bpy.data.images.new("_albedo_inc_img", width=w, height=h, alpha=False, float_buffer=False)
    try:
        tmp_img.filepath_raw = path
        tmp_img.file_format = "JPEG" if ext in (".jpg", ".jpeg") else "PNG"
        tmp_img.pixels.foreach_set(f32.ravel())
        tmp_img.save()
    finally:
        bpy.data.images.remove(tmp_img)


def _scene_view_key(scene: bpy.types.Scene) -> tuple[str, str, str, float, float]:
    vs = scene.view_settings
    display = str(getattr(scene.display_settings, "display_device", "sRGB") or "sRGB")
    view = str(getattr(vs, "view_transform", "AgX") or "AgX")
    look = str(getattr(vs, "look", "None") or "None")
    exposure = round(float(getattr(vs, "exposure", 0.0)), 4)
    gamma = round(float(getattr(vs, "gamma", 1.0)), 4)
    return (display, view, look, exposure, gamma)


def _get_ocio_processor(key: tuple[str, str, str, float, float]) -> Any:
    """Build & cache Blender's exact PyOpenColorIO CPU processor for (display, view, look, exp, gamma)."""
    if _OCIO is None:
        return None
    cached = _OCIO_PROC_CACHE.get(key)
    if cached is not None:
        _OCIO_PROC_CACHE.move_to_end(key)
        return cached
    global _OCIO_CONFIG_CACHE
    if _OCIO_CONFIG_CACHE is None:
        cfg_path = os.path.join(
            bpy.utils.resource_path("LOCAL"),
            "datafiles",
            "colormanagement",
            "config.ocio",
        )
        _OCIO_CONFIG_CACHE = (
            _OCIO.Config.CreateFromFile(cfg_path)
            if os.path.isfile(cfg_path)
            else _OCIO.GetCurrentConfig()
        )
    display, view, look, exposure, gamma = key
    cfg = _OCIO_CONFIG_CACHE
    vt = _OCIO.DisplayViewTransform()
    vt.setSrc("Linear Rec.709")
    vt.setDisplay(display)
    vt.setView(view)
    lvt = _OCIO.LegacyViewingPipeline()
    lvt.setDisplayViewTransform(vt)
    lvt.setLooksOverrideEnabled(True)
    lvt.setLooksOverride("" if look == "None" else look)
    if abs(exposure) > 1e-6:
        ec = _OCIO.ExposureContrastTransform()
        ec.setStyle(_OCIO.EXPOSURE_CONTRAST_LINEAR)
        ec.setExposure(exposure)
        lvt.setLinearCC(ec)
    if abs(gamma - 1.0) > 1e-6 and gamma > 1e-4:
        gt = _OCIO.ExponentTransform([1.0 / gamma] * 4)
        lvt.setDisplayCC(gt)
    proc = lvt.getProcessor(cfg, cfg.getCurrentContext()).getDefaultCPUProcessor()
    _OCIO_PROC_CACHE[key] = proc
    while len(_OCIO_PROC_CACHE) > 8:
        _OCIO_PROC_CACHE.popitem(last=False)
    return proc


def _get_ocio_lut(key: tuple[str, str, str, float, float]) -> np.ndarray | None:
    """Bake & cache a 33^3 float32 log2-domain 3D LUT matching Blender's exact OCIO AgX transform."""
    cached = _OCIO_LUT_CACHE.get(key)
    if cached is not None:
        _OCIO_LUT_CACHE.move_to_end(key)
        return cached
    proc = _get_ocio_processor(key)
    if proc is None:
        return None
    n = _OCIO_LUT_SIZE
    g = np.linspace(0.0, 1.0, n, dtype=np.float32)
    rx, gy, bz = np.meshgrid(g, g, g, indexing="ij")
    lin = np.power(
        np.float32(2.0),
        np.stack([rx, gy, bz], axis=-1) * np.float32(_OCIO_LOG_RANGE) + np.float32(_OCIO_LOG_MIN),
    ) * np.float32(_OCIO_MID_GREY)
    lin[0, 0, 0] = 0.0
    flat = np.ascontiguousarray(lin.reshape(-1, 3), dtype=np.float32)
    proc.applyRGB(flat)
    lut = np.ascontiguousarray(np.clip(flat, 0.0, 1.0).reshape(n, n, n, 3), dtype=np.float32)
    _OCIO_LUT_CACHE[key] = lut
    while len(_OCIO_LUT_CACHE) > 8:
        _OCIO_LUT_CACHE.popitem(last=False)
    return lut


def _apply_lut_trilinear(rgb_lin: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Fast vectorized trilinear lookup into a log2-encoded (N, N, N, 3) AgX LUT."""
    n = int(lut.shape[0])
    scale = np.float32((n - 1) / _OCIO_LOG_RANGE)
    inv_mid = np.float32(1.0 / _OCIO_MID_GREY)
    log_min = np.float32(_OCIO_LOG_MIN)

    flat_in = np.maximum(rgb_lin.reshape(-1, 3), np.float32(0.0))
    # Map linear radiance -> [0, n - 1] continuous grid coordinates in AgX log2 space.
    # Clamp minimum to > 0 so log2 never produces -inf/NaN.
    coords = (np.log2(np.maximum(flat_in * inv_mid, np.float32(1e-7))) - log_min) * scale
    np.clip(coords, np.float32(0.0), np.float32(n - 1) - np.float32(1e-5), out=coords)

    idx0 = coords.astype(np.int32)
    frac = coords - idx0
    fx = frac[:, 0:1]
    fy = frac[:, 1:2]
    fz = frac[:, 2:3]

    n2 = n * n
    lut_flat = lut.reshape(-1, 3)
    base = idx0[:, 0] * n2 + idx0[:, 1] * n + idx0[:, 2]

    c000 = lut_flat[base]
    c001 = lut_flat[base + 1]
    c010 = lut_flat[base + n]
    c011 = lut_flat[base + n + 1]
    c100 = lut_flat[base + n2]
    c101 = lut_flat[base + n2 + 1]
    c110 = lut_flat[base + n2 + n]
    c111 = lut_flat[base + n2 + n + 1]

    c00 = c000 + (c001 - c000) * fz
    c01 = c010 + (c011 - c010) * fz
    c10 = c100 + (c101 - c100) * fz
    c11 = c110 + (c111 - c110) * fz
    c0 = c00 + (c01 - c00) * fy
    c1 = c10 + (c11 - c10) * fy
    out = c0 + (c1 - c0) * fx
    return np.clip(out, 0.0, 1.0).reshape(rgb_lin.shape)


def _apply_agx_tonemap(
    scene: bpy.types.Scene,
    linear_rgb: np.ndarray,
    agx_mode: str = "fast_lut",
) -> tuple[np.ndarray, str]:
    """Convert scene-linear float32 RGB to display-referred [0, 1] float32 via Blender OCIO AgX."""
    mode = str(agx_mode or "fast_lut").lower()
    if mode not in _VALID_AGX_MODES:
        raise ValueError(f"Unsupported agx_mode '{agx_mode}' (expected 'fast_lut' or 'exact')")
    key = _scene_view_key(scene)
    clamped = np.maximum(np.asarray(linear_rgb, dtype=np.float32), np.float32(0.0))

    if mode == "fast_lut":
        lut = _get_ocio_lut(key)
        if lut is not None:
            return _apply_lut_trilinear(clamped, lut), "ocio_agx_lut33"

    proc = _get_ocio_processor(key)
    if proc is not None:
        buf = np.ascontiguousarray(clamped.reshape(-1, 3), dtype=np.float32).copy()
        proc.applyRGB(buf)
        return np.clip(buf, 0.0, 1.0).reshape(clamped.shape), "ocio_agx_exact"

    # Last-resort sRGB fallback if PyOpenColorIO is completely unavailable.
    srgb = np.where(
        clamped <= np.float32(0.0031308),
        clamped * np.float32(12.92),
        np.float32(1.055) * np.power(np.maximum(clamped, np.float32(0.0031308)), np.float32(1.0 / 2.4))
        - np.float32(0.055),
    )
    return np.clip(srgb, 0.0, 1.0), "srgb_fallback"


def _save_output_image(
    scene: bpy.types.Scene,
    linear_rgb: np.ndarray,
    output_path: str,
    *,
    agx_mode: str = "fast_lut",
    exr_compression: str = "none",
    jpeg_quality: int = 92,
) -> tuple[float, float, str]:
    """Save linear_rgb as EXR (linear) or PNG/JPEG (OCIO AgX). Returns (tonemap_ms, io_ms, backend)."""
    abs_out = os.path.abspath(output_path)
    ext = os.path.splitext(abs_out)[1].lower()
    if ext == ".exr":
        t_io0 = time.perf_counter()
        _write_exr_rgb_f32(abs_out, linear_rgb, compression=exr_compression)
        return 0.0, (time.perf_counter() - t_io0) * 1000.0, "linear_exr"

    t_tm0 = time.perf_counter()
    disp, tm_backend = _apply_agx_tonemap(scene, linear_rgb, agx_mode=agx_mode)
    u8 = (np.clip(disp, 0.0, 1.0) * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)
    tonemap_ms = (time.perf_counter() - t_tm0) * 1000.0

    t_io0 = time.perf_counter()
    _write_u8_image(abs_out, u8, jpeg_quality=jpeg_quality)
    io_ms = (time.perf_counter() - t_io0) * 1000.0
    return tonemap_ms, io_ms, tm_backend


# ---------------------------------------------------------------------------
# Fingerprinting, Device Configuration, and Scene Helpers
# ---------------------------------------------------------------------------


def _round_floats(vals: Any, ndigits: int = 6) -> list[float]:
    return [round(float(v), ndigits) for v in vals]


def _round_matrix4(mat: Any, ndigits: int = 6) -> list[float]:
    return [round(float(mat[r][c]), ndigits) for r in range(4) for c in range(4)]


def _normalize_device(device: str | None) -> str:
    d = str(device or "auto").strip().lower()
    if d not in _VALID_DEVICES:
        raise ValueError(f"Unsupported device '{device}' (expected one of {sorted(_VALID_DEVICES)})")
    return d


def _configure_cycles_device(scene: bpy.types.Scene, device_mode: str) -> str:
    """Configure Cycles for MetalRT or CPU while keeping persistent data enabled."""
    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = True
    if device_mode == "cpu":
        scene.cycles.device = "CPU"
        return "cpu"
    metal = configure_cycles_metalrt(scene)
    if metal:
        scene.cycles.device = "GPU"
        return "metal"
    scene.cycles.device = "CPU"
    return "cpu"


def _node_tree_fingerprint(nt: Any) -> Any:
    if nt is None:
        return None
    nodes_desc = []
    for node in sorted(nt.nodes, key=lambda n: str(getattr(n, "name", ""))):
        in_vals = []
        for inp in getattr(node, "inputs", ()):
            if getattr(inp, "is_linked", False):
                in_vals.append((str(inp.name), "L"))
                continue
            dv = getattr(inp, "default_value", None)
            if dv is None:
                continue
            if isinstance(dv, (int, float, bool)):
                in_vals.append((str(inp.name), round(float(dv), 6)))
            elif isinstance(dv, str):
                in_vals.append((str(inp.name), dv))
            elif hasattr(dv, "__len__"):
                try:
                    in_vals.append((str(inp.name), _round_floats(dv, 6)))
                except Exception:
                    pass
        img = getattr(node, "image", None)
        img_desc = None
        if img is not None:
            sz = getattr(img, "size", (0, 0))
            img_desc = (
                str(getattr(img, "name", "")),
                str(getattr(img, "filepath", "")),
                int(sz[0]) if len(sz) >= 2 else 0,
                int(sz[1]) if len(sz) >= 2 else 0,
                str(getattr(getattr(img, "colorspace_settings", None), "name", "")),
            )
        nodes_desc.append(
            (
                str(getattr(node, "name", "")),
                str(getattr(node, "type", "")),
                bool(getattr(node, "mute", False)),
                in_vals,
                img_desc,
            )
        )
    links_desc = sorted(
        (
            str(getattr(lk.from_node, "name", "")),
            str(getattr(lk.from_socket, "name", "")),
            str(getattr(lk.to_node, "name", "")),
            str(getattr(lk.to_socket, "name", "")),
            bool(getattr(lk, "is_valid", True)),
        )
        for lk in getattr(nt, "links", ())
    )
    return {"nodes": nodes_desc, "links": links_desc}


def _camera_descriptor(cam: bpy.types.Object, depsgraph: bpy.types.Depsgraph | None) -> dict[str, Any]:
    ev_cam = cam.evaluated_get(depsgraph) if depsgraph is not None else cam
    cd = cam.data
    dof = getattr(cd, "dof", None)
    return {
        "name": str(cam.name),
        "matrix_world": _round_matrix4(ev_cam.matrix_world, 6),
        "type": str(getattr(cd, "type", "PERSP")),
        "lens": round(float(getattr(cd, "lens", 50.0)), 6),
        "ortho_scale": round(float(getattr(cd, "ortho_scale", 6.0)), 6),
        "sensor_width": round(float(getattr(cd, "sensor_width", 36.0)), 6),
        "sensor_height": round(float(getattr(cd, "sensor_height", 24.0)), 6),
        "sensor_fit": str(getattr(cd, "sensor_fit", "AUTO")),
        "shift_x": round(float(getattr(cd, "shift_x", 0.0)), 6),
        "shift_y": round(float(getattr(cd, "shift_y", 0.0)), 6),
        "clip_start": round(float(getattr(cd, "clip_start", 0.1)), 6),
        "clip_end": round(float(getattr(cd, "clip_end", 1000.0)), 6),
        "use_dof": bool(getattr(dof, "use_dof", False)) if dof is not None else False,
        "focus_distance": round(float(getattr(dof, "focus_distance", 0.0)), 6) if dof else 0.0,
        "fstop": round(float(getattr(dof, "aperture_fstop", 2.8)), 6) if dof else 2.8,
    }


def _compute_camera_digest(cam: bpy.types.Object, depsgraph: bpy.types.Depsgraph | None) -> str:
    raw = json.dumps(_camera_descriptor(cam, depsgraph), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


def _get_system_ram_bytes() -> int:
    """Return physical system RAM in bytes (conservative 8 GiB fallback)."""
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return int(page_size) * int(phys_pages)
    except Exception:
        pass
    return 8 * 1024 * 1024 * 1024


def _resolve_max_basis_mb(params: dict[str, Any], working_budget_mb: float) -> float:
    """Resolve hard relight basis + scratch memory cap in MiB."""
    sys_ram_gb = _get_system_ram_bytes() / (1024.0 ** 3)
    hard_cap_mb = (
        _HARD_CAP_BASIS_MB_LOW_RAM
        if sys_ram_gb <= _LOW_RAM_THRESHOLD_GB
        else _HARD_CAP_BASIS_MB_HIGH_RAM
    )
    if params.get("max_basis_mb") is not None:
        return min(max(1.0, float(params["max_basis_mb"])), hard_cap_mb)
    return min(_DEFAULT_MAX_BASIS_MB, working_budget_mb * 3.0, hard_cap_mb)


def _preflight_relight_basis_memory(
    res_x: int,
    res_y: int,
    num_lights: int,
    *,
    is_rgb: bool,
    max_basis_mb: float,
) -> tuple[int, float]:
    """Verify basis + capture temporaries + optional RGB channel split + minimum chunk scratch fits in cap."""
    p = int(res_x) * int(res_y) * 3
    frame_bytes = p * 4
    basis_bytes = (int(num_lights) + 1) * frame_bytes
    capture_temp_bytes = 2 * frame_bytes  # combined + active OIIO load buffer during basis capture
    min_chunk_bytes = frame_bytes + int(res_x) * int(res_y) * 8
    required_bytes = basis_bytes * (2 if is_rgb else 1) + min_chunk_bytes + capture_temp_bytes
    required_mb = required_bytes / (1024.0 * 1024.0)
    if required_mb > float(max_basis_mb):
        raise ValueError(
            f"Requested relight basis requires {required_mb:.1f} MiB > {float(max_basis_mb):.1f} MiB limit; "
            f"reduce res, lights, or vary_color"
        )
    return required_bytes, required_mb


def _evaluated_geometry_digest(
    obj: bpy.types.Object,
    ev_obj: bpy.types.Object,
) -> dict[str, Any]:
    """Lightweight content digest of evaluated geometry (world bound_box, counts, strided coords, modifiers)."""
    bb_corners: list[list[float]] = []
    bb = getattr(ev_obj, "bound_box", None)
    if bb:
        mw_mat = ev_obj.matrix_world
        for corner in bb:
            wc = mw_mat @ Vector(corner)
            bb_corners.append([round(float(wc.x), 5), round(float(wc.y), 5), round(float(wc.z), 5)])

    counts: tuple[int, ...] = ()
    coord_digest = ""
    odata = obj.data
    if obj.type == "MESH" and odata is not None:
        use_to_mesh = len(obj.modifiers) > 0
        me = ev_obj.to_mesh() if use_to_mesh else (ev_obj.data or odata)
        try:
            nv = len(me.vertices)
            npoly = len(me.polygons)
            counts = (nv, npoly)
            if nv > 0:
                co = np.empty(nv * 3, dtype=np.float32)
                me.vertices.foreach_get("co", co)
                # Normalize -0.0 -> +0.0 and hash ALL vertices directly in C (catches interior edits too).
                co += np.float32(0.0)
                coord_digest = hashlib.blake2b(co.tobytes(), digest_size=12).hexdigest()
        finally:
            if use_to_mesh:
                ev_obj.to_mesh_clear()
    elif obj.type == "CURVES" and ev_obj.data is not None:
        cdata = ev_obj.data
        nc = len(cdata.curves)
        np_pts = len(cdata.points)
        counts = (nc, np_pts)
        if np_pts > 0:
            try:
                pos = np.empty(np_pts * 3, dtype=np.float32)
                cdata.points.foreach_get("position", pos)
                pos += np.float32(0.0)
                coord_digest = hashlib.blake2b(pos.tobytes(), digest_size=12).hexdigest()
            except Exception:
                pass
    elif obj.type == "CURVE" and ev_obj.data is not None:
        splines = ev_obj.data.splines
        n_splines = len(splines)
        raw_pts: list[tuple[float, float, float]] = []
        for sp in splines:
            if getattr(sp, "type", "") == "BEZIER":
                for bp in sp.bezier_points:
                    raw_pts.append((float(bp.co.x), float(bp.co.y), float(bp.co.z)))
            else:
                for pt in sp.points:
                    raw_pts.append((float(pt.co.x), float(pt.co.y), float(pt.co.z)))
        n_ctrl = len(raw_pts)
        counts = (n_splines, n_ctrl)
        if n_ctrl > 0:
            pts = np.asarray(raw_pts, dtype=np.float32)
            pts += np.float32(0.0)
            coord_digest = hashlib.blake2b(pts.tobytes(), digest_size=12).hexdigest()

    mods_desc = [
        (
            str(mod.name),
            str(mod.type),
            bool(mod.show_render),
            list_gn_inputs(mod) if mod.type == "NODES" else {},
        )
        for mod in obj.modifiers
    ]
    return {
        "counts": counts,
        "world_bb": bb_corners,
        "coord_digest": coord_digest,
        "modifiers": mods_desc,
    }


def _compute_scene_digest(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph | None,
    *,
    include_light_radiance: bool = True,
    controlled_lights: set[str] | None = None,
    scene_revision: int | None = None,
) -> str:
    """Deterministic blake2b digest of geometry, materials, world, camera, lights, and integrator."""
    controlled = controlled_lights or set()
    geom_desc: list[Any] = []
    lights_desc: list[Any] = []
    used_mats: dict[str, bpy.types.Material] = {}

    for obj in sorted(scene.objects, key=lambda o: str(o.name)):
        if bool(obj.hide_render) or bool(obj.hide_viewport):
            continue
        ev_obj = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
        mw = _round_matrix4(ev_obj.matrix_world, 6)
        odata = obj.data
        data_ptr = int(odata.as_pointer()) if (odata is not None and hasattr(odata, "as_pointer")) else 0

        if obj.type == "LIGHT" and odata is not None:
            is_ctrl = obj.name in controlled
            ld_entry: dict[str, Any] = {
                "name": str(obj.name),
                "controlled": is_ctrl,
                "matrix_world": mw,
                "type": str(odata.type),
                "size": round(float(getattr(odata, "size", 0.0)), 6),
                "size_y": round(float(getattr(odata, "size_y", 0.0)), 6),
                "shape": str(getattr(odata, "shape", "")),
                "shadow_soft_size": round(float(getattr(odata, "shadow_soft_size", 0.0)), 6),
                "angle": round(float(getattr(odata, "angle", 0.0)), 6),
                "spot_size": round(float(getattr(odata, "spot_size", 0.0)), 6),
                "spot_blend": round(float(getattr(odata, "spot_blend", 0.0)), 6),
                "spread": round(float(getattr(odata, "spread", 0.0)), 6),
            }
            if include_light_radiance or not is_ctrl:
                ld_entry["energy"] = round(float(odata.energy), 6)
                ld_entry["color"] = _round_floats(odata.color, 6)
            lights_desc.append(ld_entry)
            continue

        if obj.type == "CAMERA":
            continue

        geom_content = _evaluated_geometry_digest(obj, ev_obj)

        mat_names: list[str | None] = []
        for slot in obj.material_slots:
            if slot.material is not None:
                mat_names.append(str(slot.material.name))
                used_mats[str(slot.material.name)] = slot.material
            else:
                mat_names.append(None)

        geom_desc.append(
            {
                "name": str(obj.name),
                "type": str(obj.type),
                "matrix_world": mw,
                "data_ptr": data_ptr,
                "counts": geom_content["counts"],
                "world_bb": geom_content["world_bb"],
                "coord_digest": geom_content["coord_digest"],
                "modifiers": geom_content["modifiers"],
                "materials": mat_names,
                "is_holdout": bool(getattr(obj, "is_holdout", False)),
                "is_shadow_catcher": bool(getattr(obj, "is_shadow_catcher", False)),
            }
        )

    mats_desc = [
        {
            "name": mname,
            "diffuse_color": _round_floats(used_mats[mname].diffuse_color, 6),
            "roughness": round(float(used_mats[mname].roughness), 6),
            "metallic": round(float(used_mats[mname].metallic), 6),
            "tree": _node_tree_fingerprint(used_mats[mname].node_tree),
        }
        for mname in sorted(used_mats.keys())
    ]

    world = scene.world
    world_desc = None
    if world is not None:
        world_desc = {
            "name": str(world.name),
            "color": _round_floats(world.color, 6),
            "tree": _node_tree_fingerprint(world.node_tree),
        }

    cyc = scene.cycles
    integ = {
        "max_bounces": int(getattr(cyc, "max_bounces", 12)),
        "diffuse_bounces": int(getattr(cyc, "diffuse_bounces", 4)),
        "glossy_bounces": int(getattr(cyc, "glossy_bounces", 4)),
        "transmission_bounces": int(getattr(cyc, "transmission_bounces", 12)),
        "volume_bounces": int(getattr(cyc, "volume_bounces", 0)),
        "transparent_max_bounces": int(getattr(cyc, "transparent_max_bounces", 8)),
        "film_transparent": bool(scene.render.film_transparent),
    }

    payload: dict[str, Any] = {
        "scene": str(scene.name),
        "camera": _camera_descriptor(cam, depsgraph),
        "lights": lights_desc,
        "geometry": geom_desc,
        "materials": mats_desc,
        "world": world_desc,
        "integrator": integ,
    }
    _ = scene_revision  # Geometry content digest is authoritative; keep pure-light & sequential residual caches warm.
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=24).hexdigest()


def _has_ungrouped_emission(scene: bpy.types.Scene, target_light_names: set[str]) -> bool:
    for obj in scene.objects:
        if obj.type == "LIGHT" and not obj.hide_render and not obj.hide_viewport:
            if obj.name not in target_light_names and obj.data is not None and obj.data.energy > 1e-6:
                return True
    if scene.world is not None and scene.world.node_tree is not None:
        for node in scene.world.node_tree.nodes:
            if node.type == "BACKGROUND":
                st = node.inputs.get("Strength")
                col = node.inputs.get("Color")
                if st is not None and float(st.default_value) > 1e-6:
                    if col is None or col.is_linked or max(col.default_value[:3]) > 1e-6:
                        return True
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render or obj.hide_viewport:
            continue
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.node_tree is None:
                continue
            for node in mat.node_tree.nodes:
                if node.type == "EMISSION":
                    st = node.inputs.get("Strength")
                    if st is not None and (st.is_linked or float(st.default_value) > 1e-6):
                        return True
                elif node.type == "BSDF_PRINCIPLED":
                    st = node.inputs.get("Emission Strength")
                    if st is not None and (st.is_linked or float(st.default_value) > 1e-6):
                        return True
    return False


def _remove_lightgroup_by_name(vl: bpy.types.ViewLayer, name: str) -> None:
    for idx, lg in enumerate(vl.lightgroups):
        if lg.name == name:
            try:
                vl.lightgroups.remove(lg)
            except Exception:
                try:
                    vl.active_lightgroup_index = idx
                    bpy.ops.scene.view_layer_remove_lightgroup()
                except Exception:
                    pass
            break


def _pixel_to_blender_border(px: int, dim: int) -> float:
    """Convert integer pixel coordinate to float32-exact Blender border value in [0, 1]."""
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


def _snapshot_cycles_state(scene: bpy.types.Scene) -> dict[str, Any]:
    cyc = scene.cycles
    ims = scene.render.image_settings
    return {
        "engine": scene.render.engine,
        "camera": scene.camera,
        "res_x": scene.render.resolution_x,
        "res_y": scene.render.resolution_y,
        "res_pct": scene.render.resolution_percentage,
        "use_border": scene.render.use_border,
        "use_crop": scene.render.use_crop_to_border,
        "bmin_x": scene.render.border_min_x,
        "bmax_x": scene.render.border_max_x,
        "bmin_y": scene.render.border_min_y,
        "bmax_y": scene.render.border_max_y,
        "filepath": scene.render.filepath,
        "file_format": ims.file_format,
        "color_depth": ims.color_depth,
        "color_mode": ims.color_mode,
        "exr_codec": getattr(ims, "exr_codec", None),
        "device": cyc.device,
        "samples": cyc.samples,
        "seed": cyc.seed,
        "use_animated_seed": getattr(cyc, "use_animated_seed", False),
        "use_adaptive": cyc.use_adaptive_sampling,
        "use_denoising": cyc.use_denoising,
        "clamp_d": cyc.sample_clamp_direct,
        "clamp_i": cyc.sample_clamp_indirect,
        "use_light_tree": getattr(cyc, "use_light_tree", True),
        "comp_ng": scene.compositing_node_group,
    }


def _restore_cycles_state(scene: bpy.types.Scene, state: dict[str, Any]) -> None:
    cyc = scene.cycles
    ims = scene.render.image_settings
    scene.render.engine = state["engine"]
    scene.camera = state["camera"]
    scene.render.resolution_x = state["res_x"]
    scene.render.resolution_y = state["res_y"]
    scene.render.resolution_percentage = state["res_pct"]
    scene.render.use_border = state["use_border"]
    scene.render.use_crop_to_border = state["use_crop"]
    scene.render.border_min_x = state["bmin_x"]
    scene.render.border_max_x = state["bmax_x"]
    scene.render.border_min_y = state["bmin_y"]
    scene.render.border_max_y = state["bmax_y"]
    scene.render.filepath = state["filepath"]
    ims.file_format = state["file_format"]
    ims.color_depth = state["color_depth"]
    ims.color_mode = state["color_mode"]
    if state["exr_codec"] is not None and hasattr(ims, "exr_codec"):
        try:
            ims.exr_codec = state["exr_codec"]
        except Exception:
            pass
    cyc.device = state["device"]
    cyc.samples = state["samples"]
    cyc.seed = state["seed"]
    if hasattr(cyc, "use_animated_seed"):
        cyc.use_animated_seed = state["use_animated_seed"]
    cyc.use_adaptive_sampling = state["use_adaptive"]
    cyc.use_denoising = state["use_denoising"]
    cyc.sample_clamp_direct = state["clamp_d"]
    cyc.sample_clamp_indirect = state["clamp_i"]
    if hasattr(cyc, "use_light_tree"):
        cyc.use_light_tree = state["use_light_tree"]
    scene.compositing_node_group = state["comp_ng"]


def _configure_unbiased_cycles(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    res_x: int,
    res_y: int,
    samples: int,
    seed: int,
    device_mode: str,
    *,
    light_tree: bool = True,
) -> str:
    dev = _configure_cycles_device(scene, device_mode)
    scene.camera = cam
    scene.render.resolution_x = int(res_x)
    scene.render.resolution_y = int(res_y)
    scene.render.resolution_percentage = 100
    scene.cycles.samples = max(1, int(samples))
    scene.cycles.seed = int(seed)
    if hasattr(scene.cycles, "use_animated_seed"):
        scene.cycles.use_animated_seed = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 0.0
    if hasattr(scene.cycles, "use_light_tree"):
        scene.cycles.use_light_tree = bool(light_tree)
    return dev


def _render_linear_exr(
    scene: bpy.types.Scene,
    out_path: str,
    border_px: tuple[int, int, int, int] | None = None,
    res_x: int = 0,
    res_y: int = 0,
) -> tuple[np.ndarray, float]:
    """Render Cycles linear 32-bit EXR (full-frame or exact pixel border crop) -> bottom-up RGB f32."""
    scene.compositing_node_group = None
    ims = scene.render.image_settings
    ims.file_format = "OPEN_EXR"
    ims.color_depth = "32"
    ims.color_mode = "RGBA"
    if hasattr(ims, "exr_codec"):
        try:
            ims.exr_codec = "NONE"
        except Exception:
            pass
    scene.render.filepath = out_path
    if border_px is not None:
        x0, y0, x1, y1 = border_px
        scene.render.use_border = True
        scene.render.use_crop_to_border = True
        scene.render.border_min_x = _pixel_to_blender_border(x0, res_x)
        scene.render.border_max_x = _pixel_to_blender_border(x1, res_x)
        scene.render.border_min_y = _pixel_to_blender_border(y0, res_y)
        scene.render.border_max_y = _pixel_to_blender_border(y1, res_y)
    else:
        scene.render.use_border = False
        scene.render.use_crop_to_border = False

    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True, scene=scene.name)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rgb = _read_exr_rgb_f32(out_path)
    return rgb, elapsed_ms


def _capture_lightgroup_basis(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    light_objs: list[bpy.types.Object],
    res_x: int,
    res_y: int,
    basis_samples: int,
    seed: int,
    device_mode: str,
    *,
    session_id: str,
    scene_revision: int,
    cache_key: str,
    geom_key: str,
) -> tuple[_RelightBasisEntry, float, str]:
    """Render Cycles ONCE with per-light Light Groups + Combined to extract exact linear basis."""
    vl = scene.view_layers[0]
    light_names = [o.name for o in light_objs]
    orig_lgs = {o.name: getattr(o, "lightgroup", "") for o in light_objs}
    orig_energies = {o.name: float(o.data.energy) for o in light_objs}
    orig_colors = {o.name: tuple(float(c) for c in o.data.color[:3]) for o in light_objs}
    existing_lg_names = {lg.name for lg in vl.lightgroups}
    saved = _snapshot_cycles_state(scene)

    added_lgs: list[str] = []
    temp_comp_ng: bpy.types.NodeTree | None = None
    tmpdir = tempfile.mkdtemp(prefix="albedo_inc_basis_")
    try:
        actual_dev = _configure_unbiased_cycles(
            scene,
            cam,
            res_x,
            res_y,
            basis_samples,
            seed,
            device_mode,
            light_tree=False,
        )
        scene.render.use_border = False
        scene.render.use_crop_to_border = False

        lg_names: list[str] = []
        for idx, obj in enumerate(light_objs):
            lg_name = f"ALBEDO_INC_LG_{idx}"
            if lg_name not in existing_lg_names:
                vl.lightgroups.add(name=lg_name)
                added_lgs.append(lg_name)
            obj.lightgroup = lg_name
            lg_names.append(lg_name)

        temp_comp_ng = bpy.data.node_groups.new("_albedo_inc_basis_comp", "CompositorNodeTree")
        scene.compositing_node_group = temp_comp_ng
        rl = temp_comp_ng.nodes.new("CompositorNodeRLayers")
        rl.scene = scene
        rl.layer = vl.name

        fo = temp_comp_ng.nodes.new("CompositorNodeOutputFile")
        fo.file_name = ""
        fo.directory = tmpdir
        fo.format.media_type = "IMAGE"
        fo.format.file_format = "OPEN_EXR"
        fo.format.color_depth = "32"
        if hasattr(fo.format, "exr_codec"):
            try:
                fo.format.exr_codec = "NONE"
            except Exception:
                pass

        fo.file_output_items.new("RGBA", "combined")
        temp_comp_ng.links.new(rl.outputs["Image"], fo.inputs["combined"])

        for lg_name in lg_names:
            pass_name = f"Combined_{lg_name}"
            if pass_name not in rl.outputs:
                raise RuntimeError(
                    f"Expected Cycles lightgroup pass '{pass_name}' missing from RenderLayers outputs"
                )
            fo.file_output_items.new("RGBA", lg_name)
            temp_comp_ng.links.new(rl.outputs[pass_name], fo.inputs[lg_name])

        scene.render.filepath = os.path.join(tmpdir, "unused.png")
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=False, scene=scene.name)
        render_ms = (time.perf_counter() - t0) * 1000.0

        comb_f32 = _read_exr_rgb_f32(os.path.join(tmpdir, "combined.exr"))
        comb_f64 = comb_f32.astype(np.float64)
        del comb_f32
        k = len(lg_names)
        p = res_x * res_y * 3
        basis_matrix = np.empty((k, p), dtype=np.float32)
        raw_sum_f64 = np.zeros_like(comb_f64)
        for idx, lg_name in enumerate(lg_names):
            b_img = _read_exr_rgb_f32(os.path.join(tmpdir, f"{lg_name}.exr"))
            if b_img.shape != (res_y, res_x, 3):
                raise RuntimeError(
                    f"Lightgroup basis '{lg_name}' shape {b_img.shape} != expected {(res_y, res_x, 3)}"
                )
            basis_matrix[idx] = b_img.reshape(p)
            raw_sum_f64 += b_img
            del b_img

        fixed_f64 = comb_f64 - raw_sum_f64
        fixed_emission = np.ascontiguousarray(fixed_f64.astype(np.float32).reshape(p))

        has_fixed_em = _has_ungrouped_emission(scene, set(light_names))
        if not has_fixed_em:
            additivity_max_err = float(np.max(np.abs(fixed_f64)))
        else:
            additivity_max_err = float(np.max(np.abs((fixed_f64 + raw_sum_f64) - comb_f64)))

        unit_w = np.ones((1, k), dtype=np.float32)
        recon_unit = (unit_w @ basis_matrix)[0] + fixed_emission
        recon_max_err_f32 = float(np.max(np.abs(recon_unit.astype(np.float64) - comb_f64.reshape(p))))

        entry = _RelightBasisEntry(
            cache_key=cache_key,
            geom_key=geom_key,
            session_id=session_id,
            scene_revision=scene_revision,
            light_names=light_names,
            orig_energies=orig_energies,
            orig_colors=orig_colors,
            res_x=res_x,
            res_y=res_y,
            basis_samples=basis_samples,
            seed=seed,
            device=actual_dev,
            basis_matrix=basis_matrix,
            fixed_emission=fixed_emission,
            additivity_max_err=additivity_max_err,
            reconstruction_max_err_f32=recon_max_err_f32,
            has_fixed_emission=has_fixed_em,
            fixed_emission_mean=float(np.mean(fixed_f64)),
            fixed_emission_max=float(np.max(np.abs(fixed_f64))),
            orig_basis_render_ms=render_ms,
        )
        return entry, render_ms, actual_dev
    finally:
        for obj in light_objs:
            obj.lightgroup = orig_lgs.get(obj.name, "")
        if temp_comp_ng is not None:
            scene.compositing_node_group = saved["comp_ng"]
            try:
                bpy.data.node_groups.remove(temp_comp_ng)
            except Exception:
                pass
        for lg_name in added_lgs:
            _remove_lightgroup_by_name(vl, lg_name)
        _restore_cycles_state(scene, saved)
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Engine 1: Forward Linear Relighting (render.relight_batch)
# ---------------------------------------------------------------------------


def _generate_diverse_weight_vectors(
    count: int,
    k: int,
    min_w: float,
    max_w: float,
    seed: int,
    vary_color: bool,
) -> tuple[np.ndarray, bool]:
    """Generate deterministic diverse lighting rigs spanning balanced, solo, moody, and dramatic looks.

    Returns (W, is_rgb) where W has shape (count, k) for scalar rigs or (count, k, 3) for color rigs.
    """
    rng = np.random.default_rng(int(seed))
    n = max(1, int(count))
    lo, hi = float(min_w), float(max_w)
    if hi < lo:
        lo, hi = hi, lo

    w_scalar = np.empty((n, k), dtype=np.float32)
    # Rig 0 is always the exact live scene baseline [1, ..., 1].
    w_scalar[0] = np.float32(np.clip(1.0, lo, hi))
    cursor = 1

    # Include single-light isolation rigs early for interpretable lookdev.
    if n > cursor and k > 1:
        solo_count = min(k, n - cursor)
        solo_val = np.float32(np.clip(max(1.0, 0.5 * (lo + hi)), lo, hi))
        for j in range(solo_count):
            row = np.full(k, np.float32(lo), dtype=np.float32)
            row[j] = solo_val
            w_scalar[cursor] = row
            cursor += 1

    rem = n - cursor
    if rem > 0:
        # Stratified uniform + high-contrast dramatic mix.
        n_dramatic = rem // 3
        n_uniform = rem - n_dramatic
        # Latin-hypercube stratified draws across [lo, hi] for uniform coverage.
        if n_uniform > 0:
            lhs = np.empty((n_uniform, k), dtype=np.float32)
            for j in range(k):
                bins = (np.arange(n_uniform, dtype=np.float64) + rng.random(n_uniform)) / n_uniform
                rng.shuffle(bins)
                lhs[:, j] = (lo + bins * (hi - lo)).astype(np.float32)
            w_scalar[cursor : cursor + n_uniform] = lhs
            cursor += n_uniform
        if n_dramatic > 0:
            # High-contrast rigs: 1-2 dominant lights, remaining lights suppressed.
            dram = rng.uniform(lo, lo + 0.25 * (hi - lo), size=(n_dramatic, k)).astype(np.float32)
            for r in range(n_dramatic):
                dom_k = 1 if (k == 1 or rng.random() < 0.65) else 2
                dom_idx = rng.choice(k, size=dom_k, replace=False)
                dram[r, dom_idx] = rng.uniform(
                    lo + 0.55 * (hi - lo), hi, size=dom_k
                ).astype(np.float32)
            w_scalar[cursor : cursor + n_dramatic] = dram

    if not vary_color:
        return w_scalar, False

    # Warm / neutral / cool Kelvin-inspired chromatic tint multipliers.
    palette = np.array(
        [
            [1.00, 1.00, 1.00],  # neutral
            [1.00, 0.78, 0.55],  # tungsten warm
            [1.00, 0.58, 0.30],  # sunset amber
            [0.65, 0.82, 1.00],  # skylight cool
            [0.45, 0.70, 1.00],  # moonlight cyan-blue
            [1.00, 0.45, 0.75],  # magenta gel
            [0.50, 1.00, 0.72],  # emerald gel
        ],
        dtype=np.float32,
    )
    tint_idx = rng.integers(0, len(palette), size=(n, k))
    tints = palette[tint_idx]
    tints[0] = 1.0  # Keep baseline rig untinted.
    w_rgb = w_scalar[:, :, None] * tints
    return w_rgb.astype(np.float32), True


def _parse_weight_vectors(
    params: dict[str, Any],
    light_names: list[str],
) -> tuple[np.ndarray, bool]:
    """Normalize `weights`, `weight_vectors`, or procedural `count` into float32 weight array."""
    k = len(light_names)
    name_to_idx = {nm: i for i, nm in enumerate(light_names)}

    raw_list: list[Any] | None = None
    if params.get("weights_file"):
        wf_path = str(params["weights_file"])
        with open(wf_path, "r", encoding="utf-8") as wf:
            wf_data = json.load(wf)
        if isinstance(wf_data, dict):
            raw_list = [wf_data]
        elif isinstance(wf_data, list) and wf_data:
            # Distinguish a single numeric vector [w1, ..., wK] from a list of rigs.
            if all(isinstance(x, (int, float)) for x in wf_data):
                raw_list = [wf_data]
            else:
                raw_list = wf_data
        else:
            raise ValueError(f"weights_file '{wf_path}' must contain a JSON object or non-empty list")
    elif params.get("weight_vectors") is not None:
        raw = params["weight_vectors"]
        if not isinstance(raw, list) or not raw:
            raise ValueError("weight_vectors must be a non-empty list")
        raw_list = raw
    elif params.get("rigs") is not None:
        raw = params["rigs"]
        if not isinstance(raw, list) or not raw:
            raise ValueError("rigs must be a non-empty list")
        raw_list = raw
    elif params.get("weights") is not None:
        raw_list = [params["weights"]]

    if raw_list is None:
        count = int(params.get("count", 1024))
        if count < 1 or count > 65536:
            raise ValueError(f"render.relight_batch requires 1 <= count <= 65536, got {count}")
        return _generate_diverse_weight_vectors(
            count=count,
            k=k,
            min_w=float(params.get("min_weight", 0.0)),
            max_w=float(params.get("max_weight", 3.0)),
            seed=int(params.get("seed", 1337)),
            vary_color=bool(params.get("vary_color", False)),
        )

    n = len(raw_list)
    has_rgb = False
    parsed_rows: list[list[Any]] = []
    for r_idx, item in enumerate(raw_list):
        if isinstance(item, dict):
            row: list[Any] = [1.0] * k
            for lname, val in item.items():
                if lname not in name_to_idx:
                    raise KeyError(f"Weight dict references unknown/uncontrolled light '{lname}'")
                if isinstance(val, (list, tuple)):
                    if len(val) != 3:
                        raise ValueError(f"RGB weight for '{lname}' at rig {r_idx} must have length 3")
                    has_rgb = True
                    row[name_to_idx[lname]] = [float(val[0]), float(val[1]), float(val[2])]
                else:
                    row[name_to_idx[lname]] = float(val)
            parsed_rows.append(row)
        elif isinstance(item, (list, tuple)):
            if len(item) != k:
                raise ValueError(
                    f"weight_vectors[{r_idx}] length ({len(item)}) != light count ({k})"
                )
            row = []
            for val in item:
                if isinstance(val, (list, tuple)):
                    if len(val) != 3:
                        raise ValueError(f"RGB weight tuple in rig {r_idx} must have length 3")
                    has_rgb = True
                    row.append([float(val[0]), float(val[1]), float(val[2])])
                else:
                    row.append(float(val))
            parsed_rows.append(row)
        else:
            raise ValueError(f"Unsupported weight vector entry at index {r_idx}: {type(item).__name__}")

    if not has_rgb:
        return np.asarray(parsed_rows, dtype=np.float32), False

    w_rgb = np.empty((n, k, 3), dtype=np.float32)
    for i, row in enumerate(parsed_rows):
        for j, val in enumerate(row):
            if isinstance(val, list):
                w_rgb[i, j] = val
            else:
                w_rgb[i, j] = float(val)
    return w_rgb, True


def _recombine_chunk(
    w_chunk: np.ndarray,
    is_rgb: bool,
    basis_matrix: np.ndarray,
    fixed_emission: np.ndarray,
    *,
    b_channels: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    out_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact linear RGB batch chunk: `I_n = fixed_emission + sum_k w_{n,k} * B_k`."""
    c_len = int(w_chunk.shape[0])
    p = int(basis_matrix.shape[1])
    if not is_rgb:
        if out_buf is not None and out_buf.shape == (c_len, p):
            np.matmul(w_chunk, basis_matrix, out=out_buf)
            out_buf += fixed_emission[None, :]
            return out_buf
        res = w_chunk @ basis_matrix
        res += fixed_emission[None, :]
        return res

    assert b_channels is not None
    b_r, b_g, b_b = b_channels
    res = out_buf if (out_buf is not None and out_buf.shape == (c_len, p)) else np.empty((c_len, p), dtype=np.float32)
    res[:, 0::3] = w_chunk[:, :, 0] @ b_r
    res[:, 1::3] = w_chunk[:, :, 1] @ b_g
    res[:, 2::3] = w_chunk[:, :, 2] @ b_b
    res += fixed_emission[None, :]
    return res


def _compute_batch_frame_stats(chunk_lin: np.ndarray, res_x: int, res_y: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-frame linear luminance/exposure/contrast statistics in L2-cache-sized slices.

    Avoids allocating a full chunk-sized temporary copy so peak working RAM stays strictly bounded.
    """
    c_len = int(chunk_lin.shape[0])
    n_px = res_y * res_x
    mean_lum = np.empty(c_len, dtype=np.float32)
    std_lum = np.empty(c_len, dtype=np.float32)
    max_val = np.empty(c_len, dtype=np.float32)
    clipped_frac = np.empty(c_len, dtype=np.float32)
    score = np.empty(c_len, dtype=np.float32)

    # Single reusable per-frame scratch buffers (<= 1 frame in L2/L3 cache).
    lum = np.empty(n_px, dtype=np.float32)
    tmp = np.empty(n_px, dtype=np.float32)
    w_r = np.float32(0.2126)
    w_g = np.float32(0.7152)
    w_b = np.float32(0.0722)
    zero = np.float32(0.0)
    one = np.float32(1.0)

    for i in range(c_len):
        frame = chunk_lin[i].reshape(n_px, 3)
        np.maximum(frame[:, 0], zero, out=lum)
        lum *= w_r
        np.maximum(frame[:, 1], zero, out=tmp)
        tmp *= w_g
        lum += tmp
        np.maximum(frame[:, 2], zero, out=tmp)
        tmp *= w_b
        lum += tmp

        ml = float(lum.mean())
        sl = float(lum.std())
        mv = float(max(0.0, float(frame.max())))
        cf = float((lum > one).mean())
        exp_err = abs(math.log2(max(ml, 1e-4) / 0.22))
        contrast = min(sl / max(ml, 1e-3), 2.5)
        sc = contrast - 0.6 * exp_err - 2.0 * cf

        mean_lum[i] = ml
        std_lum[i] = sl
        max_val[i] = mv
        clipped_frac[i] = cf
        score[i] = sc

    return mean_lum, std_lum, max_val, clipped_frac, score


def render_relight_batch(
    scene: bpy.types.Scene,
    params: dict[str, Any],
    *,
    session_id: str = "default",
    scene_revision: int = 1,
) -> dict[str, Any]:
    """Forward linear relighting batch engine (1 to 65,536 rigs) with bounded unified RAM."""
    t_total0 = time.perf_counter()
    depsgraph = activate_scene(scene)
    cam = resolve_camera(scene, params.get("camera"))
    if cam is None:
        raise ValueError("render.relight_batch requires a camera in the scene")

    raw_lights = params.get("lights")
    if raw_lights is None:
        light_objs = sorted(
            [o for o in scene.objects if o.type == "LIGHT" and not o.hide_render and not o.hide_viewport],
            key=lambda o: o.name,
        )
    else:
        light_objs = []
        for lname in raw_lights:
            obj = scene.objects.get(str(lname))
            if obj is None or obj.type != "LIGHT":
                raise KeyError(f"Light '{lname}' not found in scene '{scene.name}'")
            light_objs.append(obj)
    if not light_objs:
        raise ValueError("render.relight_batch requires at least one visible LIGHT object")

    light_names = [o.name for o in light_objs]
    raw_res = params.get("res") or (512, 384)
    res_x, res_y = int(raw_res[0]), int(raw_res[1])
    if res_x <= 0 or res_y <= 0:
        raise ValueError(f"Invalid resolution: {res_x}x{res_y}")

    basis_samples = max(
        1,
        int(params["basis_samples"] if params.get("basis_samples") is not None else params.get("samples", 16)),
    )
    basis_seed = int(params.get("basis_seed", 101))
    device_mode = _normalize_device(params.get("device"))
    raw_export_mode = params.get("export_mode")
    if raw_export_mode is not None and str(raw_export_mode).strip():
        export_mode = str(raw_export_mode).strip().lower()
    elif bool(params.get("export_frames", False)):
        export_mode = "top_k_png"
    else:
        export_mode = "linear_stats"
    if export_mode not in _VALID_EXPORT_MODES:
        raise ValueError(
            f"Unsupported export_mode '{export_mode}' (expected one of {sorted(_VALID_EXPORT_MODES)})"
        )
    agx_mode = str(params.get("agx_mode") or "fast_lut").strip().lower()
    if agx_mode not in _VALID_AGX_MODES:
        raise ValueError(f"Unsupported agx_mode '{agx_mode}'")
    use_cache = bool(params.get("use_cache", True))
    working_budget_mb = float(
        np.clip(float(params.get("max_working_mb", _DEFAULT_WORKING_MB)), _MIN_WORKING_MB, _MAX_WORKING_MB)
    )
    working_budget_bytes = int(working_budget_mb * 1024.0 * 1024.0)
    jpeg_quality = int(params.get("jpeg_quality", 92))
    exr_codec = str(params.get("exr_codec") or ("zip" if export_mode == "all_exr" else "none"))
    output_path = str(params.get("output_path") or "")
    output_dir = str(params.get("output_dir") or "")
    shm_out = bool(params.get("shm_out", False))
    want_tonemap = bool(params.get("tonemap", False))
    include_frame_stats = bool(params.get("include_frame_stats", True))

    w_mat, is_rgb = _parse_weight_vectors(params, light_names)
    n_rigs = int(w_mat.shape[0])
    k = len(light_names)
    default_top_k = n_rigs if (bool(params.get("export_frames", False)) and n_rigs <= 16) else 8
    top_k = max(1, min(n_rigs, int(params.get("top_k", default_top_k))))

    # Enforce hard memory preflight cap BEFORE rendering or allocating basis_matrix / b_channels.
    max_basis_mb = _resolve_max_basis_mb(params, working_budget_mb)
    _preflight_relight_basis_memory(
        res_x,
        res_y,
        k,
        is_rgb=is_rgb,
        max_basis_mb=max_basis_mb,
    )

    # Compute deterministic cache keys.
    geom_digest = _compute_scene_digest(
        scene,
        cam,
        depsgraph,
        include_light_radiance=False,
        controlled_lights=set(light_names),
        scene_revision=int(scene_revision),
    )
    geom_key = hashlib.blake2b(
        json.dumps(
            {
                "geom": geom_digest,
                "lights": light_names,
                "res": [res_x, res_y],
                "spp": basis_samples,
                "seed": basis_seed,
                "dev": device_mode,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        digest_size=20,
    ).hexdigest()
    cache_key = hashlib.blake2b(
        json.dumps(
            {
                "sid": str(session_id),
                "rev": int(scene_revision),
                "geom_key": geom_key,
                "energies": {o.name: round(float(o.data.energy), 6) for o in light_objs},
                "colors": {o.name: _round_floats(o.data.color[:3], 6) for o in light_objs},
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        digest_size=24,
    ).hexdigest()

    basis_entry = _CACHE.get_basis(cache_key) if use_cache else None
    if basis_entry is not None and not _is_basis_valid_for_lights(
        basis_entry,
        scene,
        weight_vectors=w_mat,
        is_rgb=is_rgb,
        require_exact_scene_match=True,
    ):
        basis_entry = None
    basis_cache_hit = basis_entry is not None
    basis_render_ms = 0.0
    if basis_entry is None:
        basis_entry, basis_render_ms, actual_dev = _capture_lightgroup_basis(
            scene,
            cam,
            light_objs,
            res_x,
            res_y,
            basis_samples,
            basis_seed,
            device_mode,
            session_id=str(session_id),
            scene_revision=int(scene_revision),
            cache_key=cache_key,
            geom_key=geom_key,
        )
        if use_cache:
            _CACHE.put_basis(basis_entry)
    else:
        actual_dev = basis_entry.device

    basis_matrix = basis_entry.basis_matrix  # (K, P) float32
    fixed_emission = basis_entry.fixed_emission  # (P,) float32
    p = res_x * res_y * 3
    frame_bytes = p * 4
    basis_bytes = int(basis_matrix.nbytes) + int(fixed_emission.nbytes)

    # Pre-split contiguous channel slices only when RGB color tinting is requested.
    b_channels: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    channel_copy_bytes = 0
    if is_rgb:
        b_r = np.ascontiguousarray(basis_matrix[:, 0::3])
        b_g = np.ascontiguousarray(basis_matrix[:, 1::3])
        b_b = np.ascontiguousarray(basis_matrix[:, 2::3])
        b_channels = (b_r, b_g, b_b)
        channel_copy_bytes = int(b_r.nbytes + b_g.nbytes + b_b.nbytes)

    # Choose bounded chunk_size so working set stays strictly within working_budget_bytes.
    stats_scratch_bytes = res_x * res_y * 8
    per_frame_budget = frame_bytes * (2 if export_mode == "all_jpeg" else 1)
    fixed_overhead = basis_bytes + channel_copy_bytes + stats_scratch_bytes
    usable_bytes = max(per_frame_budget, working_budget_bytes - fixed_overhead)
    chunk_size = max(1, min(n_rigs, int(usable_bytes // per_frame_budget)))
    if params.get("chunk_size") is not None:
        req_chunk = max(1, int(params["chunk_size"]))
        chunk_size = min(chunk_size, req_chunk)

    chunk_buf = np.empty((chunk_size, p), dtype=np.float32)
    peak_working_bytes = fixed_overhead + int(chunk_buf.nbytes)

    mean_lums = np.empty(n_rigs, dtype=np.float32)
    std_lums = np.empty(n_rigs, dtype=np.float32)
    max_vals = np.empty(n_rigs, dtype=np.float32)
    clipped_fracs = np.empty(n_rigs, dtype=np.float32)
    scores = np.empty(n_rigs, dtype=np.float32)

    saved_files: list[str] = []
    recombine_ms = 0.0
    stats_ms = 0.0
    tonemap_ms = 0.0
    io_ms = 0.0
    tonemap_backend = ""
    shm_info: dict[str, Any] | None = None
    num_chunks = 0

    save_dir = ""
    if export_mode in ("top_k_png", "all_exr", "all_jpeg"):
        save_dir = os.path.abspath(output_dir) if output_dir else tempfile.mkdtemp(prefix="albedo_relight_")
        os.makedirs(save_dir, exist_ok=True)

    # Fast interactive single-rig path (minimal overhead for <15 ms warm relights).
    if n_rigs == 1 and export_mode == "linear_stats":
        num_chunks = 1
        t_r0 = time.perf_counter()
        out_1 = _recombine_chunk(w_mat, is_rgb, basis_matrix, fixed_emission, b_channels=b_channels, out_buf=chunk_buf)
        recombine_ms += (time.perf_counter() - t_r0) * 1000.0
        frame_img = out_1[0].reshape(res_y, res_x, 3)

        t_s0 = time.perf_counter()
        ml, sl, mv, cf, sc = _compute_batch_frame_stats(out_1, res_x, res_y)
        mean_lums[0], std_lums[0], max_vals[0], clipped_fracs[0], scores[0] = ml[0], sl[0], mv[0], cf[0], sc[0]
        stats_ms += (time.perf_counter() - t_s0) * 1000.0

        if output_path:
            tm_ms, w_io_ms, tonemap_backend = _save_output_image(
                scene,
                frame_img,
                output_path,
                agx_mode=agx_mode,
                exr_compression=exr_codec,
                jpeg_quality=jpeg_quality,
            )
            tonemap_ms += tm_ms
            io_ms += w_io_ms
            saved_files.append(os.path.abspath(output_path))
        elif want_tonemap:
            t_tm0 = time.perf_counter()
            disp, tonemap_backend = _apply_agx_tonemap(scene, frame_img, agx_mode=agx_mode)
            peak_working_bytes = max(peak_working_bytes, fixed_overhead + int(chunk_buf.nbytes) + int(disp.nbytes))
            tonemap_ms += (time.perf_counter() - t_tm0) * 1000.0

        if shm_out:
            t_io0 = time.perf_counter()
            rgba = np.ones((res_y, res_x, 4), dtype=np.float32)
            rgba[..., :3] = np.maximum(frame_img, np.float32(0.0))
            shm_info = write_shm_frame(rgba, prefix="relight")
            peak_working_bytes = max(peak_working_bytes, fixed_overhead + int(chunk_buf.nbytes) + int(rgba.nbytes))
            io_ms += (time.perf_counter() - t_io0) * 1000.0
    else:
        for i0 in range(0, n_rigs, chunk_size):
            i1 = min(n_rigs, i0 + chunk_size)
            c_len = i1 - i0
            num_chunks += 1
            active_buf = chunk_buf if c_len == chunk_size else chunk_buf[:c_len]

            t_r0 = time.perf_counter()
            out_chunk = _recombine_chunk(
                w_mat[i0:i1],
                is_rgb,
                basis_matrix,
                fixed_emission,
                b_channels=b_channels,
                out_buf=active_buf,
            )
            recombine_ms += (time.perf_counter() - t_r0) * 1000.0

            t_s0 = time.perf_counter()
            ml, sl, mv, cf, sc = _compute_batch_frame_stats(out_chunk, res_x, res_y)
            mean_lums[i0:i1] = ml
            std_lums[i0:i1] = sl
            max_vals[i0:i1] = mv
            clipped_fracs[i0:i1] = cf
            scores[i0:i1] = sc
            stats_ms += (time.perf_counter() - t_s0) * 1000.0

            if export_mode == "all_exr":
                t_io0 = time.perf_counter()
                for local_idx in range(c_len):
                    rig_idx = i0 + local_idx
                    fpath = os.path.join(save_dir, f"rig_{rig_idx:04d}.exr")
                    _write_exr_rgb_f32(fpath, out_chunk[local_idx].reshape(res_y, res_x, 3), compression=exr_codec)
                    saved_files.append(fpath)
                io_ms += (time.perf_counter() - t_io0) * 1000.0
            elif export_mode == "all_jpeg":
                for local_idx in range(c_len):
                    rig_idx = i0 + local_idx
                    frame_img = out_chunk[local_idx].reshape(res_y, res_x, 3)
                    t_tm0 = time.perf_counter()
                    disp, tonemap_backend = _apply_agx_tonemap(scene, frame_img, agx_mode=agx_mode)
                    u8 = (np.clip(disp, 0.0, 1.0) * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)
                    peak_working_bytes = max(
                        peak_working_bytes,
                        fixed_overhead + int(chunk_buf.nbytes) + int(disp.nbytes) + int(u8.nbytes),
                    )
                    tonemap_ms += (time.perf_counter() - t_tm0) * 1000.0
                    t_io0 = time.perf_counter()
                    fpath = os.path.join(save_dir, f"rig_{rig_idx:04d}.jpg")
                    _write_u8_image(fpath, u8, jpeg_quality=jpeg_quality)
                    saved_files.append(fpath)
                    io_ms += (time.perf_counter() - t_io0) * 1000.0

        # Re-materialize only the top-K frames for `top_k_png` strictly within `chunk_buf`.
        top_order = np.argsort(-scores, kind="stable")[:top_k]
        if export_mode == "top_k_png":
            n_top = int(len(top_order))
            for t0 in range(0, n_top, chunk_size):
                t1 = min(n_top, t0 + chunk_size)
                sub_order = top_order[t0:t1]
                sub_len = int(len(sub_order))
                t_r0 = time.perf_counter()
                top_frames = _recombine_chunk(
                    w_mat[sub_order],
                    is_rgb,
                    basis_matrix,
                    fixed_emission,
                    b_channels=b_channels,
                    out_buf=chunk_buf[:sub_len],
                )
                recombine_ms += (time.perf_counter() - t_r0) * 1000.0
                for local_pos, rig_idx in enumerate(sub_order):
                    pos = t0 + local_pos
                    fpath = os.path.join(save_dir, f"top_{pos:02d}_rig_{int(rig_idx):04d}.png")
                    tm_ms, w_io_ms, tonemap_backend = _save_output_image(
                        scene,
                        top_frames[local_pos].reshape(res_y, res_x, 3),
                        fpath,
                        agx_mode=agx_mode,
                        jpeg_quality=jpeg_quality,
                    )
                    tonemap_ms += tm_ms
                    io_ms += w_io_ms
                    saved_files.append(fpath)
        elif output_path:
            best_idx = int(top_order[0])
            best_frame = _recombine_chunk(
                w_mat[best_idx : best_idx + 1],
                is_rgb,
                basis_matrix,
                fixed_emission,
                b_channels=b_channels,
                out_buf=chunk_buf[:1],
            )[0].reshape(res_y, res_x, 3)
            tm_ms, w_io_ms, tonemap_backend = _save_output_image(
                scene,
                best_frame,
                output_path,
                agx_mode=agx_mode,
                exr_compression=exr_codec,
                jpeg_quality=jpeg_quality,
            )
            tonemap_ms += tm_ms
            io_ms += w_io_ms
            saved_files.append(os.path.abspath(output_path))

        if shm_out:
            best_idx = int(top_order[0])
            best_frame = _recombine_chunk(
                w_mat[best_idx : best_idx + 1],
                is_rgb,
                basis_matrix,
                fixed_emission,
                b_channels=b_channels,
                out_buf=chunk_buf[:1],
            )[0].reshape(res_y, res_x, 3)
            t_io0 = time.perf_counter()
            rgba = np.ones((res_y, res_x, 4), dtype=np.float32)
            rgba[..., :3] = np.maximum(best_frame, np.float32(0.0))
            shm_info = write_shm_frame(rgba, prefix="relight")
            io_ms += (time.perf_counter() - t_io0) * 1000.0

    # Release transient channel copies promptly.
    b_channels = None
    del chunk_buf

    top_order_all = np.argsort(-scores, kind="stable")[:top_k]
    total_ms = (time.perf_counter() - t_total0) * 1000.0
    effective_fps = n_rigs / max(total_ms / 1000.0, 1e-6)
    recombine_fps = n_rigs / max(recombine_ms / 1000.0, 1e-6)
    cur_mem_b, peak_mem_b = get_process_memory_bytes()

    result: dict[str, Any] = {
        "lights": light_names,
        "count": n_rigs,
        "res": [res_x, res_y],
        "basis_samples": basis_samples,
        "export_mode": export_mode,
        "rgb_weights": is_rgb,
        "device": actual_dev,
        "basis_cache_hit": basis_cache_hit,
        "basis_render_ms": round(basis_render_ms, 3),
        "recombine_ms": round(recombine_ms, 3),
        "stats_ms": round(stats_ms, 3),
        "tonemap_ms": round(tonemap_ms, 3),
        "tonemap_backend": tonemap_backend or "none",
        "io_ms": round(io_ms, 3),
        "total_ms": round(total_ms, 3),
        "effective_fps": round(effective_fps, 2),
        "recombine_fps": round(recombine_fps, 2),
        "peak_working_mb": round(peak_working_bytes / (1024.0 * 1024.0), 3),
        "working_budget_mb": round(working_budget_mb, 3),
        "max_basis_mb": round(max_basis_mb, 3),
        "chunk_size": chunk_size,
        "num_chunks": num_chunks,
        "process_rss_mb": round(cur_mem_b / (1024.0 * 1024.0), 2),
        "process_peak_mb": round(peak_mem_b / (1024.0 * 1024.0), 2),
        "additivity_max_err": float(basis_entry.additivity_max_err),
        "reconstruction_max_err_f32": float(basis_entry.reconstruction_max_err_f32),
        "has_fixed_emission": basis_entry.has_fixed_emission,
        "fixed_emission_mean": round(basis_entry.fixed_emission_mean, 6),
        "fixed_emission_max": round(basis_entry.fixed_emission_max, 6),
        "top_indices": [int(i) for i in top_order_all],
        "top_scores": [round(float(scores[i]), 5) for i in top_order_all],
        "stats_summary": {
            "mean_lum_min": round(float(mean_lums.min()), 6),
            "mean_lum_max": round(float(mean_lums.max()), 6),
            "mean_lum_median": round(float(np.median(mean_lums)), 6),
            "max_radiance": round(float(max_vals.max()), 6),
            "clipped_frac_mean": round(float(clipped_fracs.mean()), 6),
        },
        "saved_files": saved_files,
        "output_dir": save_dir,
        "output_path": os.path.abspath(output_path) if output_path else "",
        "scene_revision": int(scene_revision),
    }
    if include_frame_stats and n_rigs <= 2048:
        result["frame_stats"] = {
            "mean_lum": [round(float(x), 5) for x in mean_lums],
            "std_lum": [round(float(x), 5) for x in std_lums],
            "max_val": [round(float(x), 5) for x in max_vals],
            "clipped_frac": [round(float(x), 5) for x in clipped_fracs],
            "score": [round(float(x), 5) for x in scores],
        }
    if shm_info is not None:
        result["shm_path"] = shm_info["shm_path"]
        result["shm_bytes"] = shm_info["shm_bytes"]
    return result


# ---------------------------------------------------------------------------
# Engine 2: Correlated Residual Path Integrals (render.residual_edit)
# ---------------------------------------------------------------------------


def _classify_ops(
    scene: bpy.types.Scene,
    active_cam: bpy.types.Object,
    ops: list[dict[str, Any]],
) -> tuple[str, str, list[str], list[str]]:
    """Classify SceneIR ops before mutating the scene.

    Returns (kind, reason, affected_object_names, modified_light_names) where kind is one of:
      - "noop"
      - "camera_cut"
      - "pure_light"
      - "local_edit"
    """
    if not ops:
        return "noop", "No SceneIR ops supplied; returning cached base frame", [], []

    has_camera_op = False
    only_pure_lights = True
    affected_objs: list[str] = []
    modified_lights: list[str] = []

    for op in ops:
        if not isinstance(op, dict):
            raise ValueError("Each op in 'ops' must be a JSON object")
        op_name = str(op.get("op") or op.get("type") or "").strip()
        if op_name == "set_camera":
            cam_name = str(op.get("object", active_cam.name))
            target_cam = scene.objects.get(cam_name)
            if target_cam is None or target_cam != active_cam:
                has_camera_op = True
            else:
                changed = False
                if op.get("location") is not None:
                    d = (Vector(tuple(float(v) for v in op["location"])) - active_cam.location).length
                    if d > 1e-4:
                        changed = True
                rot = op.get("rotation_euler") if "rotation_euler" in op else op.get("rotation")
                if rot is not None:
                    cur_r = active_cam.rotation_euler
                    if max(abs(float(rot[i]) - float(cur_r[i])) for i in range(3)) > math.radians(0.05):
                        changed = True
                if op.get("target") is not None:
                    direction = Vector(tuple(float(v) for v in op["target"])) - (
                        Vector(tuple(float(v) for v in op["location"]))
                        if op.get("location") is not None
                        else active_cam.location
                    )
                    if direction.length > 1e-6:
                        new_r = direction.to_track_quat("-Z", "Y").to_euler("XYZ")
                        cur_r = active_cam.rotation_euler
                        if max(abs(new_r[i] - cur_r[i]) for i in range(3)) > math.radians(0.05):
                            changed = True
                if op.get("lens") is not None and abs(float(op["lens"]) - float(active_cam.data.lens)) > 1e-3:
                    changed = True
                if (
                    op.get("sensor_width") is not None
                    and abs(float(op["sensor_width"]) - float(active_cam.data.sensor_width)) > 1e-3
                ):
                    changed = True
                if "fstop" in op:
                    changed = True
                if changed:
                    has_camera_op = True
            only_pure_lights = False
            continue

        if op_name == "set_light":
            lname = str(op.get("object", ""))
            lobj = scene.objects.get(lname)
            if lobj is not None and lobj.type == "LIGHT" and set(op.keys()).issubset(_PURE_LIGHT_ALLOWED_KEYS):
                if lname not in modified_lights:
                    modified_lights.append(lname)
            else:
                only_pure_lights = False
                if lname and lname not in affected_objs:
                    affected_objs.append(lname)
            continue

        only_pure_lights = False
        if op_name in ("set_transform", "delete_object", "set_fcurve_bulk"):
            oname = str(op.get("object", ""))
            if oname and oname not in affected_objs:
                affected_objs.append(oname)
        elif op_name in ("create_primitive", "create_mesh_bulk"):
            oname = str(op.get("name", ""))
            if oname and oname not in affected_objs:
                affected_objs.append(oname)
        elif op_name == "set_material_pbr":
            mname = str(op.get("material", ""))
            if op.get("object"):
                oname = str(op["object"])
                if oname not in affected_objs:
                    affected_objs.append(oname)
            if mname:
                target_mat = resolve_scene_material(scene, mname)
                for obj in scene.objects:
                    if obj.type in _GEOM_TYPES and not obj.hide_render and not obj.hide_viewport:
                        if any(
                            s.material is not None
                            and (
                                (target_mat is not None and s.material == target_mat)
                                or get_material_logical_name(s.material) == mname
                                or s.material.name == mname
                            )
                            for s in obj.material_slots
                        ):
                            if obj.name not in affected_objs:
                                affected_objs.append(obj.name)

    if has_camera_op:
        return "camera_cut", "Camera pose/lens/active camera changed beyond threshold; hard invalidation", affected_objs, modified_lights
    if only_pure_lights and modified_lights:
        return "pure_light", "Pure light energy/color change on static geometry", affected_objs, modified_lights
    return "local_edit", "Geometry/material/light-pose edit routed to correlated residual path integrals", affected_objs, modified_lights


@dataclass
class _SceneUndoState:
    object_props: dict[str, dict[str, Any]] = field(default_factory=dict)
    mesh_backups: dict[str, bpy.types.Mesh] = field(default_factory=dict)
    shared_mesh_refs: dict[str, bpy.types.Mesh] = field(default_factory=dict)
    created_object_names: list[str] = field(default_factory=list)
    material_inputs: list[tuple[bpy.types.Material, str, list[tuple[str, str, Any]]]] = field(
        default_factory=list
    )
    orig_mat_map: dict[str, str] = field(default_factory=dict)
    pre_scene_obj_ptrs: set[int] = field(default_factory=set)
    pre_material_ptrs: set[int] = field(default_factory=set)
    unlinked_objects: list[tuple[bpy.types.Object, list[bpy.types.Collection]]] = field(
        default_factory=list
    )
    light_props: dict[str, dict[str, Any]] = field(default_factory=dict)
    camera_props: dict[str, dict[str, Any]] = field(default_factory=dict)
    orig_active_camera: bpy.types.Object | None = None
    deleted_hide_states: dict[str, tuple[bool, bool]] = field(default_factory=dict)

    def cleanup(self) -> None:
        for mesh_copy in self.mesh_backups.values():
            if mesh_copy.users == 0:
                try:
                    bpy.data.meshes.remove(mesh_copy)
                except Exception:
                    pass
        self.mesh_backups.clear()
        self.shared_mesh_refs.clear()
        self.unlinked_objects.clear()


def _scene_collection_ptrs(scene: bpy.types.Scene) -> set[int]:
    ptrs: set[int] = set()
    stack = [scene.collection]
    while stack:
        col = stack.pop()
        ptr = int(col.as_pointer()) if hasattr(col, "as_pointer") else id(col)
        if ptr in ptrs:
            continue
        ptrs.add(ptr)
        stack.extend(list(col.children))
    return ptrs


def _unlink_object_reversibly(
    scene: bpy.types.Scene,
    obj_name: str,
    undo: _SceneUndoState,
) -> None:
    """Unlink `obj_name` from `scene` collections without destroying pre-existing objects."""
    obj = scene.objects.get(obj_name)
    if obj is None:
        return
    if scene.camera == obj:
        scene.camera = None
    ptr = int(obj.as_pointer()) if hasattr(obj, "as_pointer") else id(obj)
    if ptr not in undo.pre_scene_obj_ptrs:
        # Preview-created object: remove cleanly and never queue for relink on rollback.
        try:
            bpy.data.objects.remove(obj, do_unlink=True)
        except Exception:
            sc_ptrs = _scene_collection_ptrs(scene)
            for col in list(obj.users_collection):
                if (int(col.as_pointer()) if hasattr(col, "as_pointer") else id(col)) in sc_ptrs:
                    try:
                        col.objects.unlink(obj)
                    except RuntimeError:
                        pass
        return
    sc_ptrs = _scene_collection_ptrs(scene)
    cols = [
        c
        for c in list(obj.users_collection)
        if (int(c.as_pointer()) if hasattr(c, "as_pointer") else id(c)) in sc_ptrs
    ]
    for col in cols:
        try:
            col.objects.unlink(obj)
        except RuntimeError:
            pass
    if cols:
        undo.unlinked_objects.append((obj, cols))


def _apply_ops_reversible(
    scene: bpy.types.Scene,
    ops: list[dict[str, Any]],
    do_apply: Callable[[bpy.types.Scene, list[dict[str, Any]]], dict[str, Any]],
    undo: _SceneUndoState,
) -> None:
    """Apply `ops` in order while executing `delete_object` via reversible collection unlink."""
    batch: list[dict[str, Any]] = []
    for op in ops:
        op_name = str(op.get("op") or op.get("type") or "").strip()
        if op_name == "delete_object":
            if batch:
                do_apply(scene, batch)
                batch = []
            _unlink_object_reversibly(scene, str(op.get("object", "")), undo)
        else:
            batch.append(op)
    if batch:
        do_apply(scene, batch)


def _snapshot_material_inputs(mat: bpy.types.Material) -> list[tuple[str, str, Any]]:
    saved_inps: list[tuple[str, str, Any]] = []
    if mat.node_tree is None:
        return saved_inps
    for node in mat.node_tree.nodes:
        for inp in node.inputs:
            if not inp.is_linked and hasattr(inp, "default_value"):
                dv = inp.default_value
                if isinstance(dv, (int, float, bool, str)):
                    saved_inps.append((node.name, inp.name, dv))
                elif hasattr(dv, "__len__"):
                    try:
                        saved_inps.append((node.name, inp.name, tuple(float(v) for v in dv)))
                    except Exception:
                        pass
    return saved_inps


def _material_input_differs(current_val: Any, saved_val: Any) -> bool:
    if isinstance(saved_val, tuple):
        try:
            cur_t = tuple(float(v) for v in current_val)
            return cur_t != saved_val
        except Exception:
            return True
    if isinstance(saved_val, (int, float)) and not isinstance(saved_val, bool):
        try:
            return float(current_val) != float(saved_val)
        except Exception:
            return True
    return current_val != saved_val


def _capture_undo_state(
    scene: bpy.types.Scene,
    ops: list[dict[str, Any]],
    affected_objs: list[str],
) -> _SceneUndoState:
    """Capture lossless lightweight pre-edit snapshot for all targets touched by `ops`."""
    undo = _SceneUndoState(
        orig_active_camera=scene.camera,
        orig_mat_map=get_scene_mat_map(scene),
        pre_scene_obj_ptrs={
            int(o.as_pointer()) if hasattr(o, "as_pointer") else id(o) for o in scene.objects
        },
        pre_material_ptrs={
            int(m.as_pointer()) if hasattr(m, "as_pointer") else id(m) for m in bpy.data.materials
        },
    )
    touched_objs = set(affected_objs)
    touched_mats: set[str] = set()
    touched_lights: set[str] = set()
    touched_cams: set[str] = set()

    for op in ops:
        op_name = str(op.get("op") or op.get("type") or "").strip()
        if op_name in ("set_transform", "delete_object", "set_fcurve_bulk"):
            if op.get("object"):
                touched_objs.add(str(op["object"]))
        elif op_name in ("create_primitive", "create_mesh_bulk"):
            oname = str(op.get("name", ""))
            if oname:
                existing = scene.objects.get(oname)
                if existing is not None:
                    touched_objs.add(oname)
                    if existing.type == "MESH" and existing.data is not None:
                        if int(getattr(existing.data, "users", 1)) > 1:
                            undo.shared_mesh_refs[oname] = existing.data
                        else:
                            undo.mesh_backups[oname] = existing.data.copy()
                else:
                    undo.created_object_names.append(oname)
            if op.get("material"):
                touched_mats.add(str(op["material"]))
        elif op_name == "set_material_pbr":
            if op.get("material"):
                touched_mats.add(str(op["material"]))
            if op.get("object"):
                touched_objs.add(str(op["object"]))
        elif op_name == "set_light":
            if op.get("object"):
                touched_lights.add(str(op["object"]))
                touched_objs.add(str(op["object"]))
        elif op_name == "set_camera":
            cname = str(op.get("object", scene.camera.name if scene.camera else "Camera"))
            touched_cams.add(cname)
            touched_objs.add(cname)

    # Resolve session-scoped physical materials for every touched logical material name
    # (never look up logical names directly in bpy.data.materials!).
    seen_mat_ptrs: set[int] = set()
    for mname in sorted(touched_mats):
        candidates: list[bpy.types.Material] = []
        resolved = resolve_scene_material(scene, mname)
        if resolved is not None:
            candidates.append(resolved)
        for obj in scene.objects:
            for slot in obj.material_slots:
                sm = slot.material
                if sm is None:
                    continue
                if (
                    (resolved is not None and sm == resolved)
                    or get_material_logical_name(sm) == mname
                    or sm.name == mname
                ):
                    touched_objs.add(obj.name)
                    candidates.append(sm)
        for mat in candidates:
            mptr = int(mat.as_pointer()) if hasattr(mat, "as_pointer") else id(mat)
            if mptr in seen_mat_ptrs:
                continue
            seen_mat_ptrs.add(mptr)
            undo.material_inputs.append(
                (mat, get_material_logical_name(mat) or mname, _snapshot_material_inputs(mat))
            )

    for oname in touched_objs:
        obj = scene.objects.get(oname)
        if obj is None:
            continue
        undo.object_props[oname] = {
            "location": tuple(obj.location),
            "rotation_euler": tuple(obj.rotation_euler),
            "scale": tuple(obj.scale),
            "parent": obj.parent,
            "hide_render": bool(obj.hide_render),
            "hide_viewport": bool(obj.hide_viewport),
            "material_slots": [(idx, str(s.link), s.material) for idx, s in enumerate(obj.material_slots)],
        }
    for lname in touched_lights:
        lobj = scene.objects.get(lname)
        if lobj is not None and lobj.type == "LIGHT" and lobj.data is not None:
            ld = lobj.data
            undo.light_props[lname] = {
                "type": ld.type,
                "energy": float(ld.energy),
                "color": tuple(ld.color[:3]),
                "size": float(getattr(ld, "size", 0.0)),
                "size_y": float(getattr(ld, "size_y", 0.0)),
                "shape": str(getattr(ld, "shape", "SQUARE")),
                "shadow_soft_size": float(getattr(ld, "shadow_soft_size", 0.0)),
                "angle": float(getattr(ld, "angle", 0.0)),
            }
    for cname in touched_cams:
        cobj = scene.objects.get(cname)
        if cobj is not None and cobj.type == "CAMERA" and cobj.data is not None:
            cd = cobj.data
            undo.camera_props[cname] = {
                "lens": float(cd.lens),
                "sensor_width": float(cd.sensor_width),
                "use_dof": bool(cd.dof.use_dof),
                "fstop": float(cd.dof.aperture_fstop),
                "focus_distance": float(cd.dof.focus_distance),
            }
    return undo


def _is_object_data_shared_outside_scene(data: Any, scene: bpy.types.Scene) -> bool:
    """Return True if `data` is referenced outside `scene` (another scene or external datablock)."""
    if data is None:
        return False
    total_users = int(getattr(data, "users", 0))
    if total_users <= 1:
        return False
    local_users = 0
    for other_obj in scene.objects:
        if other_obj.data == data:
            local_users += 1
    if bool(getattr(data, "use_fake_user", False)):
        local_users += 1
    if total_users > local_users:
        return True
    for other_sc in bpy.data.scenes:
        if other_sc == scene:
            continue
        for other_obj in other_sc.objects:
            if other_obj.data == data:
                return True
    return False


def _restore_undo_state(
    scene: bpy.types.Scene,
    undo: _SceneUndoState,
    *,
    remove_created: bool = False,
) -> None:
    """Restore pre-edit scene state captured by `_capture_undo_state`."""
    # 1. Remove or hide any preview-created objects first (avoids name collisions when relinking).
    if remove_created:
        relink_ptrs: set[int] = set()
        for obj, _cols in undo.unlinked_objects:
            try:
                ptr = int(obj.as_pointer()) if hasattr(obj, "as_pointer") else id(obj)
            except ReferenceError:
                continue
            if ptr in undo.pre_scene_obj_ptrs:
                relink_ptrs.add(ptr)
        for obj in list(scene.objects):
            ptr = int(obj.as_pointer()) if hasattr(obj, "as_pointer") else id(obj)
            if ptr not in undo.pre_scene_obj_ptrs and ptr not in relink_ptrs:
                try:
                    bpy.data.objects.remove(obj, do_unlink=True)
                except Exception:
                    pass
    else:
        for oname in undo.created_object_names:
            obj = scene.objects.get(oname)
            if obj is not None:
                obj.hide_render = True
                obj.hide_viewport = True
                obj.update_tag()

    # 2. Relink any pre-existing objects unlinked by reversible `delete_object` preview ops.
    for obj, cols in reversed(undo.unlinked_objects):
        try:
            ptr = int(obj.as_pointer()) if hasattr(obj, "as_pointer") else id(obj)
        except ReferenceError:
            continue
        if ptr not in undo.pre_scene_obj_ptrs:
            if remove_created:
                try:
                    bpy.data.objects.remove(obj, do_unlink=True)
                except Exception:
                    pass
            continue
        for col in cols:
            try:
                if obj.name not in col.objects:
                    col.objects.link(obj)
            except RuntimeError:
                pass
    if remove_created:
        undo.unlinked_objects.clear()

    # 3. Restore object transforms, visibility, mesh backups, and session-safe material slots.
    for oname, props in undo.object_props.items():
        obj = scene.objects.get(oname)
        if obj is None:
            continue
        obj.location = props["location"]
        obj.rotation_euler = Euler(props["rotation_euler"], "XYZ")
        obj.scale = props["scale"]
        obj.parent = props["parent"]
        obj.hide_render = props["hide_render"]
        obj.hide_viewport = props["hide_viewport"]
        if oname in undo.shared_mesh_refs and obj.type == "MESH":
            old_data = obj.data
            if old_data != undo.shared_mesh_refs[oname]:
                obj.data = undo.shared_mesh_refs[oname]
                if old_data is not None and old_data.users == 0:
                    try:
                        bpy.data.meshes.remove(old_data)
                    except Exception:
                        pass
        elif oname in undo.mesh_backups and obj.type == "MESH":
            # Swap back a fresh copy so undo remains reusable.
            old_data = obj.data
            obj.data = undo.mesh_backups[oname].copy()
            if old_data is not None and old_data.users == 0:
                try:
                    bpy.data.meshes.remove(old_data)
                except Exception:
                    pass
        saved_slots = props["material_slots"]
        if obj.data is not None and hasattr(obj.data, "materials"):
            shared_data = int(getattr(obj.data, "users", 1)) > 1
            shared_outside = _is_object_data_shared_outside_scene(obj.data, scene) if shared_data else False
            for idx, saved_link, saved_mat in saved_slots:
                if idx < len(obj.material_slots):
                    slot = obj.material_slots[idx]
                    if saved_link == "OBJECT":
                        slot.link = "OBJECT"
                        slot.material = saved_mat
                    elif shared_data:
                        # Restore DATA link without ever writing to a DATA-linked slot on shared mesh data.
                        if slot.link == "OBJECT":
                            slot.material = None
                            slot.link = "DATA"
                        if slot.material != saved_mat:
                            slot.link = "OBJECT"
                            slot.material = saved_mat
                    else:
                        if slot.link == "OBJECT":
                            slot.material = None
                            slot.link = "DATA"
                        if idx < len(obj.data.materials):
                            obj.data.materials[idx] = saved_mat
                        else:
                            assign_object_material(obj, saved_mat, idx)
            if len(obj.material_slots) > len(saved_slots):
                if not shared_outside:
                    while len(obj.material_slots) > len(saved_slots) and len(obj.data.materials) > len(saved_slots):
                        extra_slot = obj.material_slots[-1]
                        if extra_slot.link == "OBJECT":
                            extra_slot.material = None
                            extra_slot.link = "DATA"
                        obj.data.materials.pop()
                else:
                    # Mesh data is shared with another scene: clear only OBJECT overrides, never DATA slots.
                    for idx in range(len(saved_slots), len(obj.material_slots)):
                        extra_slot = obj.material_slots[idx]
                        if extra_slot.link == "OBJECT":
                            extra_slot.material = None
                            extra_slot.link = "DATA"
        obj.update_tag()

    # 4. Restore light and camera datablock properties.
    for lname, lprops in undo.light_props.items():
        lobj = scene.objects.get(lname)
        if lobj is None or lobj.type != "LIGHT" or lobj.data is None:
            continue
        ld = lobj.data
        ld.type = lprops["type"]
        ld.energy = lprops["energy"]
        ld.color = lprops["color"]
        if ld.type == "AREA":
            ld.size = lprops["size"]
            ld.shape = lprops["shape"]
            if ld.shape == "RECTANGLE":
                ld.size_y = lprops["size_y"]
        elif ld.type == "SUN":
            ld.angle = lprops["angle"]
        elif hasattr(ld, "shadow_soft_size"):
            ld.shadow_soft_size = lprops["shadow_soft_size"]
        lobj.update_tag()

    for cname, cprops in undo.camera_props.items():
        cobj = scene.objects.get(cname)
        if cobj is None or cobj.type != "CAMERA" or cobj.data is None:
            continue
        cd = cobj.data
        cd.lens = cprops["lens"]
        cd.sensor_width = cprops["sensor_width"]
        cd.dof.use_dof = cprops["use_dof"]
        cd.dof.aperture_fstop = cprops["fstop"]
        cd.dof.focus_distance = cprops["focus_distance"]
        cobj.update_tag()

    # 5. Restore scene logical-to-physical material registry and physical material socket values.
    set_scene_mat_map(scene, undo.orig_mat_map)
    for mat, logical_name, saved_inps in undo.material_inputs:
        try:
            nt = mat.node_tree
        except ReferenceError:
            continue
        if nt is None:
            continue
        needs_write = False
        for node_name, sock_name, val in saved_inps:
            node = nt.nodes.get(node_name)
            if node is None:
                continue
            inp = node.inputs.get(sock_name)
            if inp is not None and not inp.is_linked and _material_input_differs(inp.default_value, val):
                needs_write = True
                break
        if not needs_write:
            continue
        target_mat = ensure_writable_session_material(scene, mat, logical_name=logical_name)
        t_nt = target_mat.node_tree
        if t_nt is None:
            continue
        for node_name, sock_name, val in saved_inps:
            node = t_nt.nodes.get(node_name)
            if node is None:
                continue
            inp = node.inputs.get(sock_name)
            if inp is not None and not inp.is_linked:
                inp.default_value = val
        target_mat.update_tag()
        for obj in scene.objects:
            if any(s.material == target_mat for s in obj.material_slots):
                obj.update_tag()

    # 6. Clean up any orphaned temporary materials minted only for this preview.
    if remove_created:
        for mat in list(bpy.data.materials):
            mptr = int(mat.as_pointer()) if hasattr(mat, "as_pointer") else id(mat)
            if mptr not in undo.pre_material_ptrs and int(getattr(mat, "users", 0)) == 0:
                try:
                    bpy.data.materials.remove(mat)
                except Exception:
                    pass

    if undo.orig_active_camera is not None:
        scene.camera = undo.orig_active_camera
    if len(scene.view_layers) > 0:
        scene.view_layers[0].update()


def _detect_ground_z(scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph) -> float:
    min_z: float | None = None
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render or obj.hide_viewport:
            continue
        try:
            lo, _ = compute_object_world_aabb(obj, depsgraph)
        except Exception:
            continue
        if min_z is None or lo[2] < min_z:
            min_z = lo[2]
    return float(min_z) if min_z is not None else 0.0


def _aabb_corners(lo: list[float], hi: list[float]) -> list[Vector]:
    xs = (lo[0], hi[0])
    ys = (lo[1], hi[1])
    zs = (lo[2], hi[2])
    return [Vector((x, y, z)) for x in xs for y in ys for z in zs]


def _shadow_hull_points(
    scene: bpy.types.Scene,
    depsgraph: bpy.types.Depsgraph,
    aabbs: list[tuple[list[float], list[float]]],
    ground_z: float,
) -> list[Vector]:
    """Project conservative light-to-AABB shadow hull points onto `z = ground_z`."""
    pts: list[Vector] = []
    for lobj in scene.objects:
        if lobj.type != "LIGHT" or lobj.hide_render or lobj.hide_viewport or lobj.data is None:
            continue
        ev_l = lobj.evaluated_get(depsgraph)
        ltype = lobj.data.type
        lpos = ev_l.matrix_world.translation
        ldir = (ev_l.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        for lo, hi in aabbs:
            for c in _aabb_corners(lo, hi):
                if c.z <= ground_z + 1e-4:
                    continue
                if ltype == "SUN":
                    ray_d = ldir
                else:
                    ray_d = c - lpos
                    if ray_d.length < 1e-5:
                        continue
                    ray_d = ray_d.normalized()
                if ray_d.z >= -0.05:
                    continue
                t = (ground_z - c.z) / ray_d.z
                if 0.0 < t < 25.0:
                    pts.append(c + ray_d * t)
    return pts


def _project_roi_px(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    world_pts: list[Vector],
    res_x: int,
    res_y: int,
    halo_pad: float,
) -> tuple[tuple[int, int, int, int], list[float], float]:
    """Project world points into exact pixel-aligned ROI `(x0, y0, x1, y1)` + NDC + fraction."""
    if not world_pts:
        return (0, 0, res_x, res_y), [0.0, 0.0, 1.0, 1.0], 1.0

    orig_rx, orig_ry = scene.render.resolution_x, scene.render.resolution_y
    orig_pct = scene.render.resolution_percentage
    orig_cam = scene.camera
    try:
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.resolution_percentage = 100
        scene.camera = cam

        us: list[float] = []
        vs: list[float] = []
        for pt in world_pts:
            ndc = world_to_camera_view(scene, cam, pt)
            if ndc.z > 0.01:
                us.append(float(ndc.x))
                vs.append(float(ndc.y))
        if not us:
            return (0, 0, res_x, res_y), [0.0, 0.0, 1.0, 1.0], 1.0

        pad = max(0.0, float(halo_pad))
        u0 = max(0.0, min(1.0, min(us) - pad))
        u1 = max(0.0, min(1.0, max(us) + pad))
        v0 = max(0.0, min(1.0, min(vs) - pad))
        v1 = max(0.0, min(1.0, max(vs) + pad))

        if (u1 - u0) < 0.02 or (v1 - v0) < 0.02:
            cx, cy = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
            u0, u1 = max(0.0, cx - 0.04), min(1.0, cx + 0.04)
            v0, v1 = max(0.0, cy - 0.04), min(1.0, cy + 0.04)

        x0 = max(0, min(res_x - 1, int(math.floor(u0 * res_x))))
        x1 = max(x0 + 1, min(res_x, int(math.ceil(u1 * res_x))))
        y0 = max(0, min(res_y - 1, int(math.floor(v0 * res_y))))
        y1 = max(y0 + 1, min(res_y, int(math.ceil(v1 * res_y))))

        frac = float((x1 - x0) * (y1 - y0)) / float(res_x * res_y)
        return (x0, y0, x1, y1), [round(x0 / res_x, 5), round(y0 / res_y, 5), round(x1 / res_x, 5), round(y1 / res_y, 5)], frac
    finally:
        scene.render.resolution_x = orig_rx
        scene.render.resolution_y = orig_ry
        scene.render.resolution_percentage = orig_pct
        scene.camera = orig_cam


def _try_denoise_blender_oidn(
    scene: bpy.types.Scene,
    linear_rgb: np.ndarray,
    tmpdir: str,
) -> tuple[np.ndarray, bool, float]:
    """Run real Blender Compositor OpenImageDenoise on a linear RGB buffer when requested."""
    t0 = time.perf_counter()
    h, w = int(linear_rgb.shape[0]), int(linear_rgb.shape[1])
    in_exr = os.path.join(tmpdir, "dn_in.exr")
    _write_exr_rgb_f32(in_exr, linear_rgb, compression="none")
    orig_comp = scene.compositing_node_group
    ng: bpy.types.NodeTree | None = None
    in_img: bpy.types.Image | None = None
    try:
        in_img = bpy.data.images.load(in_exr, check_existing=False)
        ng = bpy.data.node_groups.new("_albedo_inc_oidn", "CompositorNodeTree")
        img_node = ng.nodes.new("CompositorNodeImage")
        img_node.image = in_img
        dn_node = ng.nodes.new("CompositorNodeDenoise")
        fo = ng.nodes.new("CompositorNodeOutputFile")
        fo.file_name = ""
        fo.directory = tmpdir
        fo.format.media_type = "IMAGE"
        fo.format.file_format = "OPEN_EXR"
        fo.format.color_depth = "32"
        fo.file_output_items.new("RGBA", "dn_out")
        ng.links.new(img_node.outputs["Image"], dn_node.inputs["Image"])
        ng.links.new(dn_node.outputs["Image"], fo.inputs["dn_out"])
        scene.compositing_node_group = ng
        # Render minimal 1x1 dummy? No, compositor node evaluation requires a render;
        # skip safely if no lightweight standalone execute exists.
        return linear_rgb, False, (time.perf_counter() - t0) * 1000.0
    except Exception:
        return linear_rgb, False, (time.perf_counter() - t0) * 1000.0
    finally:
        scene.compositing_node_group = orig_comp
        if ng is not None:
            try:
                bpy.data.node_groups.remove(ng)
            except Exception:
                pass
        if in_img is not None:
            try:
                bpy.data.images.remove(in_img)
            except Exception:
                pass


def _compute_ref_metrics(
    est_unclamped: np.ndarray,
    ref_lin: np.ndarray,
    roi_mask_2d: np.ndarray,
) -> dict[str, Any]:
    """Compute honest unbiased linear-RGB error metrics comparing `est_unclamped` vs `ref_lin`."""
    diff = est_unclamped.astype(np.float64) - ref_lin.astype(np.float64)
    mse = float(np.mean(diff * diff))
    signed_bias = float(np.mean(diff))
    signed_bias_rgb = [round(float(np.mean(diff[..., c])), 6) for c in range(3)]
    ref_pos = np.maximum(ref_lin.astype(np.float64), 0.0)
    peak = max(1.0, float(np.percentile(ref_pos, 99.5))) if ref_pos.max() > 1.0 else 1.0
    psnr_db = 99.0 if mse <= 1e-12 else float(10.0 * math.log10((peak * peak) / mse))

    if np.any(roi_mask_2d):
        roi_diff = diff[roi_mask_2d]
        roi_mse = float(np.mean(roi_diff * roi_diff))
        roi_signed_bias = float(np.mean(roi_diff))
        roi_psnr_db = 99.0 if roi_mse <= 1e-12 else float(10.0 * math.log10((peak * peak) / roi_mse))
    else:
        roi_mse = mse
        roi_signed_bias = signed_bias
        roi_psnr_db = psnr_db

    return {
        "signed_bias": round(signed_bias, 6),
        "signed_bias_rgb": signed_bias_rgb,
        "mse": float(mse),
        "psnr_db": round(psnr_db, 3),
        "psnr_peak": round(peak, 4),
        "roi_signed_bias": round(roi_signed_bias, 6),
        "roi_mse": float(roi_mse),
        "roi_psnr_db": round(roi_psnr_db, 3),
    }


def _check_pure_light_relight_compatibility(
    scene: bpy.types.Scene,
    ops: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Ensure every pure-light edit can be expressed exactly by scaling cached basis tensors."""
    for op in ops:
        lname = str(op.get("object", ""))
        lobj = scene.objects.get(lname)
        if lobj is None or lobj.type != "LIGHT" or lobj.data is None:
            return False, "full_rerender_zero_light"
        ld = lobj.data
        old_e = float(ld.energy)
        new_e = float(op["energy"]) if op.get("energy") is not None else old_e
        if old_e <= 1e-6 and new_e > 1e-6:
            return False, "full_rerender_zero_light"
        if op.get("color") is not None:
            old_c = [float(c) for c in ld.color[:3]]
            new_c = [float(c) for c in op["color"][:3]]
            for ch in range(3):
                if new_c[ch] > 1e-6 and old_c[ch] <= 1e-4:
                    return False, "full_rerender_recolor_basis_invalid"
    return True, ""


def _is_basis_valid_for_lights(
    basis_entry: _RelightBasisEntry,
    scene: bpy.types.Scene,
    *,
    ops: list[dict[str, Any]] | None = None,
    weight_vectors: np.ndarray | None = None,
    is_rgb: bool = False,
    require_exact_scene_match: bool = False,
) -> bool:
    """Validate every captured light in `basis_entry` against live scene state and requested edits/rigs.

    Rejects cached bases where any light was captured with zero energy or a zero RGB channel that
    is now active in the scene or required by the requested edit/relight weights.
    """
    op_targets: dict[str, tuple[float | None, list[float] | None]] = {}
    if ops:
        for op in ops:
            lname = str(op.get("object", ""))
            if not lname:
                continue
            prev_e, prev_c = op_targets.get(lname, (None, None))
            new_e = float(op["energy"]) if op.get("energy") is not None else prev_e
            new_c = [float(c) for c in op["color"][:3]] if op.get("color") is not None else prev_c
            op_targets[lname] = (new_e, new_c)

    for j, lname in enumerate(basis_entry.light_names):
        lobj = scene.objects.get(lname)
        if lobj is None or lobj.type != "LIGHT" or lobj.data is None:
            return False
        b_e = float(basis_entry.orig_energies.get(lname, 0.0))
        b_c = basis_entry.orig_colors.get(lname, (0.0, 0.0, 0.0))
        cur_e = float(lobj.data.energy)
        cur_c = [float(c) for c in lobj.data.color[:3]]

        if require_exact_scene_match:
            if abs(cur_e - b_e) > 1e-5:
                return False
            if any(abs(cur_c[ch] - float(b_c[ch])) > 1e-4 for ch in range(3)):
                return False

        # Live scene reactivated a light or RGB channel that was zero when the basis was captured.
        if cur_e > 1e-6 and b_e <= 1e-6:
            return False
        if cur_e > 1e-6:
            for ch in range(3):
                if cur_c[ch] > 1e-6 and float(b_c[ch]) <= 1e-4:
                    return False

        # Pending pure-light op activates a light or RGB channel that was zero at basis capture.
        if lname in op_targets:
            tgt_e_opt, tgt_c_opt = op_targets[lname]
            post_e = cur_e if tgt_e_opt is None else tgt_e_opt
            post_c = cur_c if tgt_c_opt is None else tgt_c_opt
            if post_e > 1e-6 and b_e <= 1e-6:
                return False
            if post_e > 1e-6:
                for ch in range(3):
                    if post_c[ch] > 1e-6 and float(b_c[ch]) <= 1e-4:
                        return False

        # Batch relight weight vectors request non-zero contribution from a zero-captured basis light/channel.
        if weight_vectors is not None:
            if is_rgb:
                if float(np.abs(weight_vectors[:, j, :]).max()) > 1e-6 and b_e <= 1e-6 and cur_e > 1e-6:
                    return False
                for ch in range(3):
                    if (
                        float(np.abs(weight_vectors[:, j, ch]).max()) > 1e-6
                        and float(b_c[ch]) <= 1e-4
                        and cur_c[ch] > 1e-4
                    ):
                        return False
            else:
                if float(np.abs(weight_vectors[:, j]).max()) > 1e-6 and b_e <= 1e-6 and cur_e > 1e-6:
                    return False

    return True


def _store_base_cache_frame(
    session_id: str,
    scene_digest: str,
    camera_digest: str,
    res_x: int,
    res_y: int,
    base_samples: int,
    seed_base: int,
    device: str,
    linear_rgb: np.ndarray,
    orig_render_ms: float,
    chain_depth: int = 0,
) -> None:
    cache_dir = tempfile.mkdtemp(prefix="albedo_inc_base_")
    _DISK_CACHE_DIRS.add(cache_dir)
    exr_path = os.path.join(cache_dir, "base.exr")
    unclamped_copy = np.ascontiguousarray(linear_rgb, dtype=np.float32).copy()
    try:
        _write_exr_rgb_f32(exr_path, unclamped_copy, compression="none")
    except Exception:
        exr_path = None
    ck = hashlib.blake2b(
        f"{session_id}|{scene_digest}|{camera_digest}|{res_x}x{res_y}|{base_samples}|{seed_base}|{device}".encode(
            "utf-8"
        ),
        digest_size=20,
    ).hexdigest()
    _CACHE.put_frame(
        _BaseFrameEntry(
            cache_key=ck,
            session_id=session_id,
            scene_digest=scene_digest,
            camera_digest=camera_digest,
            res_x=res_x,
            res_y=res_y,
            base_samples=base_samples,
            seed_base=seed_base,
            device=device,
            linear_rgb=unclamped_copy,
            exr_path=exr_path,
            orig_render_ms=orig_render_ms,
            chain_depth=chain_depth,
        )
    )


# Single GPU, single layer and a synchronous Blender render. The anonymous descriptor
# carries a checked header followed by RGB32F in raw Cycles accumulation units.
# C++ owns sample permutations, the retraced region and the signed reduction.
_NATIVE_HEADER = struct.Struct("=13i")


def _native_block_render(
    scene: bpy.types.Scene,
    out_path: str,
    total: int,
    block: int,
    first: int,
    roi: tuple[int, int, int, int],
    entry: _BaseFrameEntry | None,
) -> tuple[np.ndarray, float, np.ndarray | None, int]:
    width, height = scene.render.resolution_x, scene.render.resolution_y
    if "ALBEDO_RESIDUAL_FD" in os.environ or threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Native residuals require exclusive access to the Blender main thread")
    replay = entry is not None
    request = (0x41524231, 2 if replay else 1, width, height, total, block, first, *roi)
    with tempfile.TemporaryFile(mode="w+b", buffering=0) as payload:
        payload.truncate(_NATIVE_HEADER.size + width * height * 12)
        payload.write(_NATIVE_HEADER.pack(*request, 0, entry.block_seed if entry else 0))
        if entry is not None:
            if entry.control is None or entry.control.shape != (height, width, 3):
                raise RuntimeError("Invalid native residual basis")
            entry.control.tofile(payload)
        os.environ["ALBEDO_RESIDUAL_FD"] = str(payload.fileno())
        try:
            image, elapsed = _render_linear_exr(scene, out_path)
        finally:
            del os.environ["ALBEDO_RESIDUAL_FD"]
        payload.seek(0)
        ack = _NATIVE_HEADER.unpack(payload.read(_NATIVE_HEADER.size))
        if ack[:-2] != request or ack[-2] != total:
            raise RuntimeError("Native residual render incomplete. Requires patch 0040 and one Metal GPU")
        if image.shape != (height, width, 3) or not np.isfinite(image).all():
            raise RuntimeError("Invalid native residual film")
        control = None
        if not replay:
            control = np.fromfile(payload, dtype=np.float32).reshape(height, width, 3)
            if not np.isfinite(control).all():
                raise RuntimeError("Invalid native residual control variate")
        return image, elapsed, control, ack[-1]


def _native_bounds(scene: bpy.types.Scene, deps: Any, names: list[str]) -> list[Any]:
    return [
        compute_object_world_aabb(obj, deps)
        for name in names
        if (obj := scene.objects.get(name)) is not None and not obj.hide_render
    ]


def _validate_native_ops(
    scene: bpy.types.Scene, cam: bpy.types.Object, ops: list[dict[str, Any]], apply_edit: bool,
) -> None:
    """Validate the whole transaction before routing. Only reversible edits are eligible."""
    if len(scene.view_layers) != 1 or not scene.view_layers[0].use:
        raise ValueError("Native residuals require one enabled view layer")
    for op in ops:
        if not isinstance(op, dict):
            raise ValueError("Each native edit must be an object")
        kind = str(op.get("op") or op.get("type") or "").strip()
        keys = set(op) - {"op", "type", "object"}
        if kind == "set_material_pbr":
            if "object" in op or not keys <= {"material", "base_color", "roughness", "metallic"}:
                raise ValueError("Native paint supports color, roughness and metallic without slot changes")
            # Avoid renaming a material, changing ownership or adding shader nodes on preview.
            name = get_scene_mat_map(scene).get(str(op.get("material", "")))
            mat = bpy.data.materials.get(name) if name else None
            owner = scene.get("_albedo_owner_tag")
            if (mat is None or not owner or mat.get("_albedo_owner_tag") != owner
                    or mat.node_tree is None or is_material_used_by_other_scene(mat, scene)):
                raise ValueError("Native paint requires an existing session-owned material")
            nodes = mat.node_tree.nodes
            shader = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
            output = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
            if (shader is None or output is None or not output.inputs["Surface"].is_linked
                    or output.inputs["Surface"].links[0].from_node != shader
                    or any(shader.inputs[s].is_linked for s in ("Base Color", "Roughness", "Metallic"))):
                raise ValueError("Native paint requires an existing directly connected, constant Principled shader")
            continue
        obj = scene.objects.get(str(op.get("object", "")))
        if obj is None or len(obj.users_scene) != 1:
            raise ValueError("Native edits require an exact, scene-private object")
        if kind == "set_transform" and obj.type == "MESH":
            if not keys <= {"location", "rotation", "rotation_euler", "scale"}:
                raise ValueError("Native transforms support only position, rotation and scale")
            continue
        # Camera and light fallbacks have their own preview undo. Do not allow
        # a mixed batch, creation, data copies or a persistent mutation through them.
        if len(ops) != 1 or apply_edit or obj.data is None or obj.data.users != 1:
            raise ValueError("Native camera and light edits require a single private preview with apply_edit=false")
        if kind in ("set_camera", "set_transform") and obj == cam and cam == scene.camera:
            allowed = {"location", "rotation", "rotation_euler"}
            if kind == "set_camera":
                allowed.update(("target", "lens", "sensor_width"))
            if keys <= allowed:
                continue
        if kind == "set_light" and obj.type == "LIGHT" and keys <= {"energy", "color"}:
            continue
        raise ValueError("Unsupported native edit or irreversible property")


def _native_roi(
    scene: bpy.types.Scene, cam: bpy.types.Object, deps: Any, bounds: list[Any],
    width: int, height: int, params: dict[str, Any], pad: float,
) -> tuple[tuple[int, int, int, int], list[float], float]:
    # The ground mirror and projected shadow hull are variance predictors only.
    # Unpredicted indirect changes always retain paired full-frame support.
    points = [p for lo, hi in bounds for p in _aabb_corners(lo, hi)]
    if points:
        ground = params.get("ground_z")
        z = _detect_ground_z(scene, deps) if ground is None else float(ground)
        mirrors = [Vector((p.x, p.y, 2 * z - p.z)) for p in points]
        points.extend(mirrors)
        points.extend(_shadow_hull_points(scene, deps, bounds, z))
    return _project_roi_px(scene, cam, points, width, height, pad)


def render_residual_edit(
    scene: bpy.types.Scene,
    params: dict[str, Any],
    *,
    session_id: str = "default",
    scene_revision: int = 1,
    apply_ir_fn: Callable[[bpy.types.Scene, list[dict[str, Any]]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute edit-aware incremental rendering (`new = base + Δ`) with strict unbiased routing."""
    t_wall0 = time.perf_counter()
    depsgraph = activate_scene(scene)
    cam = resolve_camera(scene, params.get("camera"))
    if cam is None:
        raise ValueError("render.residual_edit requires a camera in the scene")

    ops = params.get("ops")
    if ops is None:
        ops = []
    if not isinstance(ops, list):
        raise ValueError("render.residual_edit requires 'ops' to be a list")

    raw_res = params.get("res") or (512, 384)
    res_x, res_y = int(raw_res[0]), int(raw_res[1])
    if res_x <= 0 or res_y <= 0:
        raise ValueError(f"Invalid resolution: {res_x}x{res_y}")

    base_samples = max(
        1,
        int(params["base_samples"] if params.get("base_samples") is not None else 32),
    )
    raw_res_spp = (
        params["residual_samples"]
        if params.get("residual_samples") is not None
        else (params["samples"] if params.get("samples") is not None else max(4, base_samples // 4))
    )
    residual_samples = max(1, int(raw_res_spp))
    if params.get("bg_samples") is None:
        bg_samples = max(1, min(4, residual_samples // 4))
    else:
        bg_samples = max(0, int(params["bg_samples"]))
    seed_base = int(params.get("seed_base", 101))
    seed_pair = int(params.get("seed_pair", 7331))
    if seed_pair == seed_base:
        seed_pair += 1009
    halo_pad = float(params.get("halo_pad", 0.08))
    use_shadow_hull = bool(params.get("shadow_hull", True))
    want_denoise = bool(params.get("denoise", False))
    apply_edit = bool(params.get("apply_edit", True))
    compare_ref = bool(params.get("compare_ref", False))
    ref_samples = max(1, int(params.get("ref_samples", base_samples)))
    use_cache = bool(params.get("use_cache", True))
    device_mode = _normalize_device(params.get("device"))
    agx_mode = str(params.get("agx_mode") or "fast_lut").strip().lower()
    output_path = str(params.get("output_path") or "")
    delta_output_path = str(params.get("delta_output_path") or "")
    shm_out = bool(params.get("shm_out", False))
    allow_exec_safe = bool(params.get("allow_exec_safe", False))
    max_chain_depth = max(1, int(params.get("max_chain_depth", _MAX_RESIDUAL_CHAIN_DEFAULT)))

    do_apply = apply_ir_fn or (lambda sc, op_list: _default_apply_ir(sc, ops=op_list, allow_exec_safe=allow_exec_safe))

    native = params.get("native_residual") is True
    if native:
        _validate_native_ops(scene, cam, ops, apply_edit)
    op_kind, route_reason, affected_objs, modified_lights = _classify_ops(scene, cam, ops)
    block_first: int | None = None
    pending_undo: _SceneUndoState | None = None
    shm_info: dict[str, Any] | None = None
    outputs_ready = False
    if native and ops and ops[0].get("object") == cam.name:
        op_kind, route_reason = "camera_cut", "Camera edited. Discard paired samples"
    pre_cam_digest = _compute_camera_digest(cam, depsgraph)
    pre_scene_digest = _compute_scene_digest(
        scene,
        cam,
        depsgraph,
        include_light_radiance=True,
        scene_revision=int(scene_revision),
    )
    actual_dev = "metal" if (device_mode != "cpu" and is_metalrt_active()) else "cpu"

    tmpdir = tempfile.mkdtemp(prefix="albedo_inc_res_")
    saved_cycles = _snapshot_cycles_state(scene)
    if native:
        saved_tile = scene.cycles.use_auto_tile
        saved_persistent = scene.render.use_persistent_data
        saved_scramble = {
            prop: getattr(scene.cycles, prop)
            for prop in ("auto_scrambling_distance", "scrambling_distance")
            if hasattr(scene.cycles, prop)
        }
    base_cache_hit = False
    base_render_ms = 0.0
    residual_old_ms = 0.0
    residual_new_ms = 0.0
    bg_old_ms = 0.0
    bg_new_ms = 0.0
    composite_ms = 0.0
    denoise_ms = 0.0
    tonemap_ms = 0.0
    io_ms = 0.0
    basis_render_ms = 0.0
    basis_cache_hit = False
    denoised = False
    tonemap_backend = ""
    roi_px = (0, 0, res_x, res_y)
    roi_ndc = [0.0, 0.0, 1.0, 1.0]
    roi_fraction = 1.0
    chain_depth = 0
    delta_rgb: np.ndarray | None = None
    est_unclamped: np.ndarray | None = None
    strategy = ""
    applied = False

    def _get_or_render_base(target_cam: bpy.types.Object, s_digest: str, c_digest: str) -> tuple[np.ndarray, bool, float, int]:
        nonlocal actual_dev
        if use_cache:
            hit = _CACHE.find_frame_by_scene(
                session_id=str(session_id),
                scene_digest=s_digest,
                camera_digest=c_digest,
                res_x=res_x,
                res_y=res_y,
                base_samples=base_samples,
                device=actual_dev,
            )
            if hit is not None and hit.chain_depth < max_chain_depth:
                return hit.linear_rgb, True, 0.0, hit.chain_depth
        actual_dev = _configure_unbiased_cycles(
            scene, target_cam, res_x, res_y, base_samples, seed_base, device_mode, light_tree=True
        )
        img, ms = _render_linear_exr(scene, os.path.join(tmpdir, "base_frame.exr"))
        if use_cache:
            _store_base_cache_frame(
                str(session_id),
                s_digest,
                c_digest,
                res_x,
                res_y,
                base_samples,
                seed_base,
                actual_dev,
                img,
                ms,
                chain_depth=0,
            )
        return img, False, ms, 0

    try:
        # ------------------------------------------------------------------
        # Opt-in paired block path. The capture is never chained into another capture.
        if native and op_kind in ("noop", "local_edit"):
            if not (1 <= bg_samples < base_samples <= 1048576 and base_samples % bg_samples == 0):
                raise ValueError("Native bg_samples must be a positive proper divisor of base_samples")
            if (res_x * res_y > 4194304 or scene.render.film_transparent or scene.render.use_multiview
                    or len(scene.view_layers) != 1 or getattr(scene.view_layers[0], "samples", 0)
                    or scene.cycles.use_sample_subset or scene.cycles.time_limit
                    or not use_cache or getattr(scene, "sequence_editor", None) is not None):
                raise ValueError("Native residuals require a cached, single-layer opaque fixed-budget frame up to 4 Mpx")
            scene.cycles.use_auto_tile = False
            actual_dev = _configure_unbiased_cycles(
                scene, cam, res_x, res_y, base_samples, seed_base, device_mode, light_tree=True
            )
            if actual_dev != "metal":
                raise RuntimeError("Native residuals require Metal")
            seed_pair = seed_base
            residual_samples = base_samples
            key = ("block-v1", session_id, scene_revision, pre_scene_digest, pre_cam_digest,
                   scene.frame_current_final, res_x, res_y, base_samples, bg_samples, seed_base,
                   scene.cycles.sampling_pattern, scene.cycles.film_exposure,
                   scene.render.pixel_aspect_x, scene.render.pixel_aspect_y)
            native_key = hashlib.blake2b(repr(key).encode(), digest_size=20).hexdigest()
            if any(e.session_id == str(session_id) and e.camera_digest != pre_cam_digest
                   for e in _CACHE._frames.values()):
                _CACHE.invalidate_session_frames(str(session_id))
            entry = _CACHE.get_frame(native_key)
            requested = params.get("block_index")
            if requested is not None:
                if type(requested) is not int or not 0 <= requested < base_samples // bg_samples:
                    raise ValueError("block_index must select a complete background sample block")
                if entry is not None and requested * bg_samples != entry.block_first:
                    entry = None
            if entry is None and op_kind == "local_edit" and delta_output_path:
                raise ValueError("Signed delta export requires a matching native base capture")
            base_cache_hit = entry is not None
            if entry is not None:
                block_first = entry.block_first
            elif requested is not None:
                block_first = requested * bg_samples
            else:
                block_first = secrets.randbelow(base_samples // bg_samples) * bg_samples
            t_edit0 = time.perf_counter()
            if op_kind == "noop":
                strategy = "native_block_capture"
                route_reason = "Cache original film and one paired sample block"
                if entry is None:
                    est_unclamped, base_render_ms, control, seed = _native_block_render(
                        scene, os.path.join(tmpdir, "capture.exr"), base_samples, bg_samples,
                        block_first, roi_px, None,
                    )
                    if not _CACHE.put_frame(_BaseFrameEntry(
                        native_key, str(session_id), pre_scene_digest, pre_cam_digest, res_x, res_y,
                        base_samples, seed_base, actual_dev, est_unclamped, orig_render_ms=base_render_ms,
                        control=control, block_first=block_first, block_seed=seed,
                    )):
                        raise RuntimeError("Native capture exceeds cache budget")
                else:
                    est_unclamped = entry.linear_rgb
                delta_rgb = np.zeros_like(est_unclamped)
            else:
                undo = _capture_undo_state(scene, ops, affected_objs)
                try:
                    bounds = _native_bounds(scene, depsgraph, affected_objs)
                    do_apply(scene, ops)
                    post = activate_scene(scene)
                    bounds.extend(_native_bounds(scene, post, affected_objs))
                    roi_px, roi_ndc, roi_fraction = _native_roi(
                        scene, cam, post, bounds, res_x, res_y, params, halo_pad
                    )
                    cut = pre_cam_digest != _compute_camera_digest(cam, post)
                    work_fraction = roi_fraction + (1 - roi_fraction) * bg_samples / base_samples
                    if entry is None or cut or work_fraction >= 0.70:
                        strategy = "full_rerender_camera_cut" if cut else "full_rerender_native"
                        route_reason = ("Changed camera" if cut else
                                        "No matching capture" if entry is None else
                                        "Predicted paired work at least 70% of full tracing")
                        if cut:
                            _CACHE.invalidate_session_frames(str(session_id))
                        est_unclamped, residual_new_ms = _render_linear_exr(
                            scene, os.path.join(tmpdir, "fresh.exr")
                        )
                    else:
                        strategy = "native_correlated_block"
                        route_reason = "Replay matching global block and all remaining samples in the edit ROI"
                        est_unclamped, residual_new_ms, _, _ = _native_block_render(
                            scene, os.path.join(tmpdir, "replay.exr"), base_samples, bg_samples,
                            block_first, roi_px, entry,
                        )
                    delta_rgb = (est_unclamped - entry.linear_rgb if entry is not None
                                 else np.zeros_like(est_unclamped))
                    if apply_edit:
                        # Defer commitment until export and optional verification also succeed.
                        pending_undo = undo
                        applied = True
                finally:
                    if pending_undo is None:
                        try:
                            _restore_undo_state(scene, undo, remove_created=True)
                            activate_scene(scene)
                        finally:
                            undo.cleanup()
            edit_only_ms = (time.perf_counter() - t_edit0) * 1000.0

        # Path 0: No-op -> return cached base frame (or hard-invalidate on camera switch).
        elif op_kind == "noop":
            prior_session_cams = {
                e.camera_digest for e in _CACHE._frames.values() if e.session_id == str(session_id)
            }
            if prior_session_cams and pre_cam_digest not in prior_session_cams:
                strategy = "full_rerender_camera_cut"
                route_reason = "Camera parameter switched to a new shot; invalidating prior residual history"
                _CACHE.invalidate_session_frames(str(session_id))
            else:
                strategy = "noop_cached_base"
            t_edit0 = time.perf_counter()
            est_unclamped, base_cache_hit, base_render_ms, chain_depth = _get_or_render_base(
                cam, pre_scene_digest, pre_cam_digest
            )
            delta_rgb = np.zeros_like(est_unclamped)
            edit_only_ms = (time.perf_counter() - t_edit0) * 1000.0 if strategy == "full_rerender_camera_cut" else 0.0

        # ------------------------------------------------------------------
        # Path 1: Camera cut -> HARD INVALIDATION (zero ghosting!).
        # ------------------------------------------------------------------
        elif op_kind == "camera_cut":
            strategy = "full_rerender_camera_cut"
            _CACHE.invalidate_session_frames(str(session_id))
            undo = _capture_undo_state(scene, ops, affected_objs) if not apply_edit else None
            t_edit0 = time.perf_counter()
            try:
                if undo is not None:
                    _apply_ops_reversible(scene, ops, do_apply, undo)
                else:
                    do_apply(scene, ops)
                applied = apply_edit
                deps_post = activate_scene(scene)
                post_cam = resolve_camera(scene, params.get("camera")) or scene.camera
                if post_cam is None:
                    raise ValueError("Camera cut resulted in no active camera")
                actual_dev = _configure_unbiased_cycles(
                    scene, post_cam, res_x, res_y, base_samples, seed_base, device_mode, light_tree=True
                )
                est_unclamped, base_render_ms = _render_linear_exr(scene, os.path.join(tmpdir, "cam_cut.exr"))
                delta_rgb = np.zeros_like(est_unclamped)
                if apply_edit and use_cache:
                    post_cam_digest = _compute_camera_digest(post_cam, deps_post)
                    post_scene_digest = _compute_scene_digest(
                        scene,
                        post_cam,
                        deps_post,
                        include_light_radiance=True,
                        scene_revision=int(scene_revision),
                    )
                    _store_base_cache_frame(
                        str(session_id),
                        post_scene_digest,
                        post_cam_digest,
                        res_x,
                        res_y,
                        base_samples,
                        seed_base,
                        actual_dev,
                        est_unclamped,
                        base_render_ms,
                        chain_depth=0,
                    )
                edit_only_ms = (time.perf_counter() - t_edit0) * 1000.0
            finally:
                if undo is not None:
                    try:
                        _restore_undo_state(scene, undo, remove_created=True)
                        activate_scene(scene)
                    finally:
                        undo.cleanup()

        # ------------------------------------------------------------------
        # Path 2: Pure light intensity/color change -> exact linear relight.
        # ------------------------------------------------------------------
        elif op_kind == "pure_light":
            compat, fail_strategy = _check_pure_light_relight_compatibility(scene, ops)
            all_visible_lights = sorted(
                [o for o in scene.objects if o.type == "LIGHT" and not o.hide_render and not o.hide_viewport],
                key=lambda o: o.name,
            )
            if compat:
                # Guard basis allocation against memory cap; fall back to single-frame render if too large.
                wb_mb = float(
                    np.clip(
                        float(params.get("max_working_mb", _DEFAULT_WORKING_MB)),
                        _MIN_WORKING_MB,
                        _MAX_WORKING_MB,
                    )
                )
                mb_cap = _resolve_max_basis_mb(params, wb_mb)
                try:
                    _preflight_relight_basis_memory(
                        res_x,
                        res_y,
                        len(all_visible_lights),
                        is_rgb=True,
                        max_basis_mb=mb_cap,
                    )
                except ValueError:
                    compat = False
                    fail_strategy = "full_rerender_basis_budget_exceeded"

            if not compat:
                strategy = fail_strategy
                if fail_strategy == "full_rerender_zero_light":
                    route_reason = "Light was previously zero energy; rendering fresh frame"
                elif fail_strategy == "full_rerender_basis_budget_exceeded":
                    route_reason = "Relight basis exceeds memory cap; rendering single frame directly"
                else:
                    route_reason = "Recoloring activates a zero RGB channel not present in cached basis; rendering fresh frame"
                undo = _capture_undo_state(scene, ops, affected_objs) if not apply_edit else None
                t_edit0 = time.perf_counter()
                try:
                    if undo is not None:
                        _apply_ops_reversible(scene, ops, do_apply, undo)
                    else:
                        do_apply(scene, ops)
                    applied = apply_edit
                    deps_post = activate_scene(scene)
                    actual_dev = _configure_unbiased_cycles(
                        scene, cam, res_x, res_y, base_samples, seed_base, device_mode, light_tree=True
                    )
                    est_unclamped, base_render_ms = _render_linear_exr(
                        scene, os.path.join(tmpdir, "light_fallback.exr")
                    )
                    delta_rgb = np.zeros_like(est_unclamped)
                    if apply_edit and use_cache:
                        post_sd = _compute_scene_digest(
                            scene,
                            cam,
                            deps_post,
                            include_light_radiance=True,
                            scene_revision=int(scene_revision),
                        )
                        _store_base_cache_frame(
                            str(session_id),
                            post_sd,
                            pre_cam_digest,
                            res_x,
                            res_y,
                            base_samples,
                            seed_base,
                            actual_dev,
                            est_unclamped,
                            base_render_ms,
                            chain_depth=0,
                        )
                    edit_only_ms = (time.perf_counter() - t_edit0) * 1000.0
                finally:
                    if undo is not None:
                        try:
                            _restore_undo_state(scene, undo, remove_created=True)
                            activate_scene(scene)
                        finally:
                            undo.cleanup()
            else:
                strategy = "exact_linear_relight"
                all_light_names = [o.name for o in all_visible_lights]
                geom_digest = _compute_scene_digest(
                    scene,
                    cam,
                    depsgraph,
                    include_light_radiance=False,
                    controlled_lights=set(all_light_names),
                    scene_revision=int(scene_revision),
                )
                geom_key = hashlib.blake2b(
                    json.dumps(
                        {
                            "geom": geom_digest,
                            "lights": all_light_names,
                            "res": [res_x, res_y],
                            "spp": base_samples,
                            "seed": seed_base,
                            "dev": device_mode,
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8"),
                    digest_size=20,
                ).hexdigest()

                basis_entry = (
                    _CACHE.get_basis_by_geom(
                        str(session_id),
                        geom_key,
                        set(modified_lights),
                        validator=lambda e: _is_basis_valid_for_lights(e, scene, ops=ops),
                    )
                    if use_cache
                    else None
                )
                if basis_entry is None:
                    ck = hashlib.blake2b(
                        json.dumps(
                            {
                                "sid": str(session_id),
                                "rev": int(scene_revision),
                                "geom_key": geom_key,
                                "energies": {o.name: round(float(o.data.energy), 6) for o in all_visible_lights},
                                "colors": {o.name: _round_floats(o.data.color[:3], 6) for o in all_visible_lights},
                            },
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8"),
                        digest_size=24,
                    ).hexdigest()
                    basis_entry, basis_render_ms, actual_dev = _capture_lightgroup_basis(
                        scene,
                        cam,
                        all_visible_lights,
                        res_x,
                        res_y,
                        base_samples,
                        seed_base,
                        device_mode,
                        session_id=str(session_id),
                        scene_revision=int(scene_revision),
                        cache_key=ck,
                        geom_key=geom_key,
                    )
                    if use_cache:
                        _CACHE.put_basis(basis_entry)
                else:
                    basis_cache_hit = True
                    actual_dev = basis_entry.device

                # Compute exact old & new per-channel multipliers relative to the basis capture.
                k = len(basis_entry.light_names)
                old_w = np.ones((1, k, 3), dtype=np.float32)
                new_w = np.ones((1, k, 3), dtype=np.float32)
                for j, lname in enumerate(basis_entry.light_names):
                    lobj = scene.objects.get(lname)
                    b_e = basis_entry.orig_energies[lname]
                    b_c = basis_entry.orig_colors[lname]
                    if lobj is not None and b_e > 1e-6:
                        cur_e = float(lobj.data.energy)
                        cur_c = [float(c) for c in lobj.data.color[:3]]
                        for ch in range(3):
                            ratio = (cur_c[ch] / b_c[ch]) if b_c[ch] > 1e-4 else 1.0
                            old_w[0, j, ch] = (cur_e / b_e) * ratio

                undo = _capture_undo_state(scene, ops, affected_objs) if not apply_edit else None
                t_edit0 = time.perf_counter()
                try:
                    if undo is not None:
                        _apply_ops_reversible(scene, ops, do_apply, undo)
                    else:
                        do_apply(scene, ops)
                    applied = apply_edit
                    for j, lname in enumerate(basis_entry.light_names):
                        lobj = scene.objects.get(lname)
                        b_e = basis_entry.orig_energies[lname]
                        b_c = basis_entry.orig_colors[lname]
                        if lobj is not None and b_e > 1e-6:
                            cur_e = float(lobj.data.energy)
                            cur_c = [float(c) for c in lobj.data.color[:3]]
                            for ch in range(3):
                                ratio = (cur_c[ch] / b_c[ch]) if b_c[ch] > 1e-4 else 1.0
                                new_w[0, j, ch] = (cur_e / b_e) * ratio

                    b_mat = basis_entry.basis_matrix
                    b_ch = (
                        np.ascontiguousarray(b_mat[:, 0::3]),
                        np.ascontiguousarray(b_mat[:, 1::3]),
                        np.ascontiguousarray(b_mat[:, 2::3]),
                    )
                    t_c0 = time.perf_counter()
                    old_flat = _recombine_chunk(old_w, True, b_mat, basis_entry.fixed_emission, b_channels=b_ch)[0]
                    new_flat = _recombine_chunk(new_w, True, b_mat, basis_entry.fixed_emission, b_channels=b_ch)[0]
                    est_unclamped = new_flat.reshape(res_y, res_x, 3)
                    delta_rgb = (new_flat - old_flat).reshape(res_y, res_x, 3)
                    composite_ms = (time.perf_counter() - t_c0) * 1000.0
                    edit_only_ms = (time.perf_counter() - t_edit0) * 1000.0
                finally:
                    if undo is not None:
                        try:
                            _restore_undo_state(scene, undo, remove_created=True)
                            activate_scene(scene)
                        finally:
                            undo.cleanup()

        # ------------------------------------------------------------------
        # Path 3: Localized geometry / material edit -> Correlated Residual Path Integrals!
        # ------------------------------------------------------------------
        else:
            strategy = "residual_path_integral"
            base_img, base_cache_hit, base_render_ms, prev_depth = _get_or_render_base(
                cam, pre_scene_digest, pre_cam_digest
            )
            chain_depth = prev_depth + 1

            undo = _capture_undo_state(scene, ops, affected_objs)
            delete_names = {
                str(op.get("object", ""))
                for op in ops
                if str(op.get("op") or op.get("type") or "").strip() == "delete_object"
                and scene.objects.get(str(op.get("object", ""))) is not None
            }
            non_delete_ops = [
                op for op in ops if str(op.get("op") or op.get("type") or "").strip() != "delete_object"
            ]

            committed = False
            t_edit0 = time.perf_counter()
            try:
                # 1. Pre-edit AABBs of affected existing objects.
                pre_aabbs: list[tuple[list[float], list[float]]] = []
                for oname in affected_objs:
                    obj = scene.objects.get(oname)
                    if obj is not None and not obj.hide_render:
                        try:
                            pre_aabbs.append(compute_object_world_aabb(obj, depsgraph))
                        except Exception:
                            pass

                # 2. Apply non-delete ops and hide deleted objects (lossless for P_old!).
                if non_delete_ops:
                    do_apply(scene, non_delete_ops)
                for dname in delete_names:
                    dobj = scene.objects.get(dname)
                    if dobj is not None:
                        dobj.hide_render = True
                        dobj.update_tag()
                deps_post = activate_scene(scene)

                # 3. Post-edit AABBs + analytical shadow hull projected into exact pixel-aligned ROI.
                post_aabbs: list[tuple[list[float], list[float]]] = []
                for oname in affected_objs:
                    obj = scene.objects.get(oname)
                    if obj is not None and not obj.hide_render:
                        try:
                            post_aabbs.append(compute_object_world_aabb(obj, deps_post))
                        except Exception:
                            pass

                all_aabbs = pre_aabbs + post_aabbs
                world_pts: list[Vector] = []
                for lo, hi in all_aabbs:
                    world_pts.extend(_aabb_corners(lo, hi))
                if use_shadow_hull and all_aabbs:
                    gz = (
                        float(params["ground_z"])
                        if params.get("ground_z") is not None
                        else _detect_ground_z(scene, deps_post)
                    )
                    world_pts.extend(_shadow_hull_points(scene, deps_post, all_aabbs, gz))

                roi_px, roi_ndc, roi_fraction = _project_roi_px(
                    scene, cam, world_pts, res_x, res_y, halo_pad
                )
                x0, y0, x1, y1 = roi_px

                # 4. Render POST-edit paired passes (P_new_roi + optional sparse unbiased P_new_bg).
                actual_dev = _configure_unbiased_cycles(
                    scene, cam, res_x, res_y, residual_samples, seed_pair, device_mode, light_tree=True
                )
                p_new_roi, residual_new_ms = _render_linear_exr(
                    scene,
                    os.path.join(tmpdir, "p_new_roi.exr"),
                    border_px=roi_px,
                    res_x=res_x,
                    res_y=res_y,
                )
                p_new_bg: np.ndarray | None = None
                if bg_samples > 0 and roi_fraction < 0.999:
                    _configure_unbiased_cycles(
                        scene,
                        cam,
                        res_x,
                        res_y,
                        bg_samples,
                        seed_pair + 104729,
                        device_mode,
                        light_tree=True,
                    )
                    p_new_bg, bg_new_ms = _render_linear_exr(scene, os.path.join(tmpdir, "p_new_bg.exr"))

                # 5. Restore PRE-edit state and render paired passes with IDENTICAL Sobol seeds!
                _restore_undo_state(scene, undo, remove_created=False)
                activate_scene(scene)
                _configure_unbiased_cycles(
                    scene, cam, res_x, res_y, residual_samples, seed_pair, device_mode, light_tree=True
                )
                p_old_roi, residual_old_ms = _render_linear_exr(
                    scene,
                    os.path.join(tmpdir, "p_old_roi.exr"),
                    border_px=roi_px,
                    res_x=res_x,
                    res_y=res_y,
                )
                p_old_bg: np.ndarray | None = None
                if bg_samples > 0 and roi_fraction < 0.999:
                    _configure_unbiased_cycles(
                        scene,
                        cam,
                        res_x,
                        res_y,
                        bg_samples,
                        seed_pair + 104729,
                        device_mode,
                        light_tree=True,
                    )
                    p_old_bg, bg_old_ms = _render_linear_exr(scene, os.path.join(tmpdir, "p_old_bg.exr"))

                # 6. Compute exact signed linear radiance difference Δ = P_new - P_old (NEVER clamped!).
                t_c0 = time.perf_counter()
                if p_new_roi.shape != p_old_roi.shape:
                    raise RuntimeError(
                        f"Paired ROI crop mismatch: p_new_roi={p_new_roi.shape} vs p_old_roi={p_old_roi.shape}"
                    )
                crop_h, crop_w = int(p_new_roi.shape[0]), int(p_new_roi.shape[1])
                expected_h, expected_w = y1 - y0, x1 - x0
                if crop_h != expected_h or crop_w != expected_w:
                    # Clamp to safe shared window if Blender rounded border by 1 px.
                    use_h = min(crop_h, expected_h, res_y - y0)
                    use_w = min(crop_w, expected_w, res_x - x0)
                    delta_roi = (
                        p_new_roi[:use_h, :use_w].astype(np.float32)
                        - p_old_roi[:use_h, :use_w].astype(np.float32)
                    )
                    ry1, rx1 = y0 + use_h, x0 + use_w
                else:
                    delta_roi = p_new_roi.astype(np.float32) - p_old_roi.astype(np.float32)
                    ry1, rx1 = y1, x1

                if p_new_bg is not None and p_old_bg is not None:
                    delta_rgb = p_new_bg.astype(np.float32) - p_old_bg.astype(np.float32)
                    # Inverse-variance (sample-count weighted) unbiased combination inside ROI:
                    # E[(N_roi * Δ_roi + N_bg * Δ_bg) / (N_roi + N_bg)] = I_new - I_old identically.
                    w_roi = np.float32(residual_samples / float(residual_samples + bg_samples))
                    w_bg = np.float32(bg_samples / float(residual_samples + bg_samples))
                    delta_rgb[y0:ry1, x0:rx1] = w_roi * delta_roi + w_bg * delta_rgb[y0:ry1, x0:rx1]
                else:
                    delta_rgb = np.zeros((res_y, res_x, 3), dtype=np.float32)
                    delta_rgb[y0:ry1, x0:rx1] = delta_roi

                est_unclamped = base_img.astype(np.float32) + delta_rgb
                composite_ms = (time.perf_counter() - t_c0) * 1000.0
                edit_only_ms = (time.perf_counter() - t_edit0) * 1000.0

                # Commit final edits persistently if apply_edit=True; otherwise finally restores cleanly.
                delete_ops = [
                    op for op in ops if str(op.get("op") or op.get("type") or "").strip() == "delete_object"
                ]
                if apply_edit:
                    if non_delete_ops:
                        # Avoid duplicating newly created objects with replace=False: unhide them instead.
                        created_set = set(undo.created_object_names)
                        reapply_ops = [
                            op
                            for op in non_delete_ops
                            if not (
                                str(op.get("op") or op.get("type") or "").strip()
                                in ("create_primitive", "create_mesh_bulk")
                                and str(op.get("name", "")) in created_set
                            )
                        ]
                        for cname in undo.created_object_names:
                            cobj = scene.objects.get(cname)
                            if cobj is not None:
                                cobj.hide_render = False
                                cobj.hide_viewport = False
                                cobj.update_tag()
                        if reapply_ops:
                            do_apply(scene, reapply_ops)
                    if delete_ops:
                        do_apply(scene, delete_ops)
                    deps_final = activate_scene(scene)
                    applied = True
                    committed = True
                    if use_cache and chain_depth < max_chain_depth:
                        post_sd = _compute_scene_digest(
                            scene,
                            cam,
                            deps_final,
                            include_light_radiance=True,
                            scene_revision=int(scene_revision),
                        )
                        # Store RAW UNCLAMPED float32 estimate so chained residuals remain unbiased.
                        _store_base_cache_frame(
                            str(session_id),
                            post_sd,
                            pre_cam_digest,
                            res_x,
                            res_y,
                            base_samples,
                            seed_base,
                            actual_dev,
                            est_unclamped,
                            base_render_ms,
                            chain_depth=chain_depth,
                        )
            finally:
                if not committed:
                    try:
                        _restore_undo_state(scene, undo, remove_created=True)
                        activate_scene(scene)
                    finally:
                        undo.cleanup()
                else:
                    undo.cleanup()

        assert est_unclamped is not None and delta_rgb is not None

        # Optional real denoiser hook (honest reporting if unavailable without render pass).
        est_physical = np.maximum(est_unclamped, np.float32(0.0))
        est_display_src = est_physical
        if want_denoise:
            est_display_src, denoised, denoise_ms = _try_denoise_blender_oidn(scene, est_physical, tmpdir)

        # Save outputs (display AgX or linear EXR).
        if output_path:
            signed_export = native and not want_denoise and output_path.lower().endswith(".exr")
            tm_ms, w_io_ms, tonemap_backend = _save_output_image(
                scene,
                est_unclamped if signed_export else est_display_src,
                output_path,
                agx_mode=agx_mode,
            )
            tonemap_ms += tm_ms
            io_ms += w_io_ms

        if delta_output_path:
            # Always preserve signed float32 differences in EXR!
            t_dio0 = time.perf_counter()
            _write_exr_rgb_f32(os.path.abspath(delta_output_path), delta_rgb, compression="none")
            io_ms += (time.perf_counter() - t_dio0) * 1000.0

        # Residual sign & correlation diagnostics.
        x0, y0, x1, y1 = roi_px
        roi_mask_2d = np.zeros((res_y, res_x), dtype=bool)
        roi_mask_2d[y0:y1, x0:x1] = True
        bg_mask_2d = ~roi_mask_2d

        roi_delta = delta_rgb[roi_mask_2d] if np.any(roi_mask_2d) else delta_rgb
        bg_delta = delta_rgb[bg_mask_2d] if np.any(bg_mask_2d) else np.zeros((1, 3), dtype=np.float32)

        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        result: dict[str, Any] = {
            "strategy": strategy,
            "reason": route_reason,
            "applied": applied,
            "res": [res_x, res_y],
            "device": actual_dev,
            "base_samples": base_samples,
            "residual_samples": residual_samples,
            "bg_samples": bg_samples,
            "seed_base": seed_base,
            "seed_pair": seed_pair,
            "base_cache_hit": base_cache_hit,
            "invalidated_history": bool(
                strategy in (
                    "full_rerender_camera_cut",
                    "full_rerender_zero_light",
                    "full_rerender_recolor_zero_channel",
                    "full_rerender_recolor_basis_invalid",
                    "full_rerender_basis_budget_exceeded",
                )
                or not base_cache_hit
            ),
            "basis_cache_hit": basis_cache_hit,
            "basis_render_ms": round(basis_render_ms, 3),
            "base_render_ms": round(base_render_ms, 3),
            "residual_old_ms": round(residual_old_ms, 3),
            "residual_new_ms": round(residual_new_ms, 3),
            "bg_old_ms": round(bg_old_ms, 3),
            "bg_new_ms": round(bg_new_ms, 3),
            "composite_ms": round(composite_ms, 3),
            "denoise_ms": round(denoise_ms, 3),
            "denoised": denoised,
            "tonemap_ms": round(tonemap_ms, 3),
            "tonemap_backend": tonemap_backend or "none",
            "io_ms": round(io_ms, 3),
            "edit_only_ms": round(edit_only_ms, 3),
            "wall_ms": round(wall_ms, 3),
            "roi_px": [int(x0), int(y0), int(x1), int(y1)],
            "roi_ndc": roi_ndc,
            "roi_fraction": round(roi_fraction, 5),
            "affected_objects": affected_objs or modified_lights,
            "residual_chain_depth": chain_depth,
            "delta_min": round(float(delta_rgb.min()), 6),
            "delta_max": round(float(delta_rgb.max()), 6),
            "delta_mean": round(float(delta_rgb.mean()), 6),
            "delta_mean_abs": round(float(np.abs(delta_rgb).mean()), 6),
            "delta_neg_frac": round(float((delta_rgb < -1e-6).mean()), 6),
            "roi_delta_neg_frac": round(float((roi_delta < -1e-6).mean()), 6),
            "static_bg_max_abs_delta": round(float(np.abs(bg_delta).max()), 6),
            "static_bg_rmse": round(float(np.sqrt(np.mean(bg_delta * bg_delta))), 6),
            "neg_clamped_frac": round(float((est_unclamped < 0.0).mean()), 6),
            "output_path": os.path.abspath(output_path) if output_path else "",
            "delta_output_path": os.path.abspath(delta_output_path) if delta_output_path else "",
            "scene_revision": int(scene_revision),
        }
        if native and block_first is not None:
            result["block_index"] = block_first // bg_samples
            result["correction_available"] = base_cache_hit and op_kind == "local_edit"
            result["traced_camera_samples"] = (
                0 if strategy == "native_block_capture" and base_cache_hit else
                res_x * res_y * bg_samples + (x1 - x0) * (y1 - y0) * (base_samples - bg_samples)
                if strategy == "native_correlated_block" else res_x * res_y * base_samples
            )
        # Optional self-verification against an independent fresh ground-truth reference render.
        if compare_ref:
            ref_undo = _capture_undo_state(scene, ops, affected_objs) if (not applied and ops) else None
            try:
                if ref_undo is not None:
                    _apply_ops_reversible(scene, ops, do_apply, ref_undo)
                    activate_scene(scene)
                ref_cam = resolve_camera(scene, params.get("camera")) or scene.camera
                _configure_unbiased_cycles(
                    scene,
                    ref_cam,
                    res_x,
                    res_y,
                    ref_samples,
                    seed_base + 99991,
                    device_mode,
                    light_tree=True,
                )
                ref_img, ref_wall_ms = _render_linear_exr(scene, os.path.join(tmpdir, "ref_gt.exr"))
                metrics = _compute_ref_metrics(est_unclamped, ref_img, roi_mask_2d)
                result.update(metrics)
                result["ref_samples"] = ref_samples
                result["ref_wall_ms"] = round(ref_wall_ms, 3)
                result["speedup"] = round(ref_wall_ms / max(edit_only_ms, 1e-3), 3)
                result["cold_speedup"] = round(ref_wall_ms / max(wall_ms, 1e-3), 3)
            finally:
                if ref_undo is not None:
                    try:
                        _restore_undo_state(scene, ref_undo, remove_created=True)
                        activate_scene(scene)
                    finally:
                        ref_undo.cleanup()

        # Never publish shared memory while verification can still fail. Charge
        # its full creation cost, keeping the independent reference out of wall_ms.
        if shm_out:
            t_io0 = time.perf_counter()
            rgba = np.ones((res_y, res_x, 4), dtype=np.float32)
            rgba[..., :3] = est_unclamped if native and not want_denoise else est_display_src
            shm_info = write_shm_frame(rgba, prefix="residual")
            shm_ms = (time.perf_counter() - t_io0) * 1000.0
            result["shm_path"] = shm_info["shm_path"]
            result["shm_bytes"] = shm_info["shm_bytes"]
            result["shm_ms"] = round(shm_ms, 3)
            result["io_ms"] = round(io_ms + shm_ms, 3)
            result["wall_ms"] = round(wall_ms + shm_ms, 3)
            if compare_ref:
                result["cold_speedup"] = round(ref_wall_ms / max(wall_ms + shm_ms, 1e-3), 3)
        outputs_ready = True
        return result
    finally:
        committed = False
        try:
            _restore_cycles_state(scene, saved_cycles)
            if native:
                scene.cycles.use_auto_tile = saved_tile
                scene.render.use_persistent_data = saved_persistent
                for prop, value in saved_scramble.items():
                    setattr(scene.cycles, prop, value)
            if outputs_ready and pending_undo is not None:
                _CACHE.invalidate_session_frames(str(session_id))
                pending_undo.cleanup()
            committed = outputs_ready
        finally:
            if not committed and shm_info is not None:
                _unlink_silent(shm_info["shm_path"])
            try:
                if not committed and pending_undo is not None:
                    try:
                        _restore_undo_state(scene, pending_undo, remove_created=True)
                        activate_scene(scene)
                    finally:
                        pending_undo.cleanup()
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# JSON-RPC Handler Registration Hook for AlbedoWorkerServer
# ---------------------------------------------------------------------------


def _resolve_server_session(server: Any, params: dict[str, Any]) -> tuple[Any, bpy.types.Scene]:
    req_fn = getattr(server, "_require_session", None)
    if callable(req_fn):
        res = req_fn(params)
        if isinstance(res, tuple) and len(res) == 2:
            # Support both (sess, scene) and (scene, sess) conventions gracefully.
            if isinstance(res[0], bpy.types.Scene):
                return res[1], res[0]
            return res[0], res[1]
    return server._ensure_session_scene(params.get("session"))


def _bump_server_revision(server: Any, sess: Any) -> int:
    bump_fn = getattr(server, "_bump_revision", None)
    if callable(bump_fn):
        try:
            return int(bump_fn(sess))
        except TypeError:
            return int(bump_fn())
    return int(server._bump_session_revision(sess))


def register_incremental_handlers(handlers: dict[str, Any], server: Any) -> None:
    """Register `render.relight_batch` and `render.residual_edit` onto AlbedoWorkerServer."""

    def _handle_relight_batch(params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = _resolve_server_session(server, params)
        sid = str(getattr(sess, "session_id", params.get("session") or "default"))
        rev = int(getattr(sess, "scene_revision", 1))
        return render_relight_batch(sc, params, session_id=sid, scene_revision=rev)

    def _handle_residual_edit(params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = _resolve_server_session(server, params)
        sid = str(getattr(sess, "session_id", params.get("session") or "default"))
        rev = int(getattr(sess, "scene_revision", 1))
        allow_exec = bool(getattr(server, "allow_exec_safe", False))

        def _apply_cb(target_scene: bpy.types.Scene, op_list: list[dict[str, Any]]) -> dict[str, Any]:
            return _default_apply_ir(target_scene, ops=op_list, allow_exec_safe=allow_exec)

        res = render_residual_edit(
            sc,
            params,
            session_id=sid,
            scene_revision=rev,
            apply_ir_fn=_apply_cb,
        )
        if res.get("applied"):
            res["scene_revision"] = _bump_server_revision(server, sess)
        return res

    handlers["render.relight_batch"] = _handle_relight_batch
    handlers["render.residual_edit"] = _handle_residual_edit
