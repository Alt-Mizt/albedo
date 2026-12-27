"""Sub-50ms interactive EEVEE-Next lookdev renderer with persistent Metal offscreen context."""

from __future__ import annotations

import atexit
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import math
import os
import secrets
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import zlib
from typing import Any

import bpy
import gpu
import numpy as np
from mathutils import Matrix, Vector

from .shm import get_shm_dir, read_shm_frame, write_shm_frame
from .utils import (
    activate_scene,
    compute_object_world_aabb,
    load_image_rgba_f32,
    resolve_camera,
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_GEOM_OBJECT_TYPES = frozenset({"MESH", "CURVES", "SURFACE", "FONT", "META", "VOLUME"})
_TRACK_CONSTRAINT_TYPES = frozenset({"TRACK_TO", "DAMPED_TRACK", "LOCKED_TRACK"})
_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff"})

_HAIR_LOD_THRESHOLD = 50_000
_HAIR_LOD_MIN_OBJ_CURVES = 1_024
_HAIR_LOD_MAX_CACHE_ENTRIES = 16
_HAIR_LOD_PROXY_PREFIX = "_albedo_hair_lod_"
_HAIR_LOD_TARGETS: dict[str, int] = {
    "auto": 32_000,
    "fast": 14_000,
}
_HAIR_LOD_VALID_MODES = frozenset({"auto", "fast", "off"})
_HAIR_LOD_REQUIRED_INTERNAL_ATTRS = frozenset(
    {"position", "radius", "surface_uv_coordinate", "curve_type", "normal_mode", "cyclic"}
)
_CURVES_ATTR_SPECS: dict[str, tuple[str, int, Any]] = {
    "FLOAT": ("value", 1, np.float32),
    "INT": ("value", 1, np.int32),
    "INT8": ("value", 1, np.int8),
    "BOOLEAN": ("value", 1, np.bool_),
    "FLOAT2": ("vector", 2, np.float32),
    "FLOAT_VECTOR": ("vector", 3, np.float32),
    "FLOAT_COLOR": ("color", 4, np.float32),
    "BYTE_COLOR": ("color", 4, np.float32),
    "QUATERNION": ("value", 4, np.float32),
    "INT32_2D": ("value", 2, np.int32),
    "FLOAT4X4": ("value", 16, np.float32),
}

_GPU_INITIALIZED = False
_GPU_INIT_FAILED = False
_METALFX_INFO_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


class _MetalFXSpatialClient:
    """Persistent `albedo-metalfx serve` client for low-latency spatial HDR upscaling."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._bin_key: tuple[str, int, int] | None = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._bin_key = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write('{"cmd":"quit"}\n')
                proc.stdin.flush()
                proc.stdin.close()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _ensure_started_locked(self, bin_path: str) -> subprocess.Popen[str]:
        st = os.stat(bin_path)
        key = (bin_path, int(st.st_mtime_ns), int(st.st_size))
        if self._proc is not None and self._proc.poll() is None and self._bin_key == key:
            return self._proc
        self._close_locked()
        self._proc = subprocess.Popen(
            [bin_path, "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._bin_key = key
        return self._proc

    def upscale_spatial(
        self,
        bin_path: str,
        in_shm_path: str,
        out_shm_path: str,
        out_width: int,
        out_height: int,
        color_mode: str = "hdr",
        flip_y: bool = True,
    ) -> dict[str, Any]:
        payload = {
            "cmd": "spatial",
            "in": in_shm_path,
            "out": out_shm_path,
            "out_width": int(out_width),
            "out_height": int(out_height),
            "color_mode": str(color_mode),
            "flip_y": bool(flip_y),
        }
        line_in = json.dumps(payload, separators=(",", ":")) + "\n"
        with self._lock:
            for attempt in range(2):
                proc = self._ensure_started_locked(bin_path)
                assert proc.stdin is not None and proc.stdout is not None
                try:
                    proc.stdin.write(line_in)
                    proc.stdin.flush()
                    resp_line = proc.stdout.readline()
                except Exception:
                    self._close_locked()
                    if attempt == 0:
                        continue
                    raise
                if not resp_line:
                    stderr_out = ""
                    if proc.stderr is not None:
                        try:
                            stderr_out = proc.stderr.read().strip()
                        except Exception:
                            pass
                    self._close_locked()
                    if attempt == 0:
                        continue
                    raise RuntimeError(
                        f"albedo-metalfx serve exited unexpectedly: {stderr_out or 'EOF'}"
                    )
                parsed = json.loads(resp_line)
                if not isinstance(parsed, dict) or not parsed.get("ok"):
                    err_detail = (
                        str(parsed.get("error"))
                        if isinstance(parsed, dict) and parsed.get("error")
                        else resp_line.strip()
                    )
                    raise RuntimeError(f"albedo-metalfx spatial failed: {err_detail}")
                return parsed
            raise RuntimeError("albedo-metalfx serve retry exhausted")


class _OffscreenCache:
    """Reusable Metal GPUOffScreen keeping the EEVEE viewport context resident across calls."""

    def __init__(self) -> None:
        self._offscreen: Any | None = None
        self._key: tuple[int, int, int, str] | None = None

    def acquire(self, scene_ptr: int, width: int, height: int, fmt: str) -> Any:
        key = (int(scene_ptr), int(width), int(height), str(fmt))
        if self._offscreen is not None and self._key == key:
            return self._offscreen
        self.release()
        self._offscreen = gpu.types.GPUOffScreen(int(width), int(height), format=str(fmt))
        self._key = key
        return self._offscreen

    def release(self) -> None:
        off = self._offscreen
        self._offscreen = None
        self._key = None
        if off is not None:
            try:
                off.free()
            except Exception:
                pass


class _HairLodCacheEntry:
    """Cached decimated Curves datablock reference keyed by source Curves identity and target."""

    __slots__ = (
        "curves_name",
        "curves_ptr",
        "n_proxy_curves",
        "stride",
        "scene_revision",
        "material_hash",
    )

    def __init__(
        self,
        curves_name: str,
        curves_ptr: int,
        n_proxy_curves: int,
        stride: int,
        scene_revision: int | None = None,
        material_hash: bytes = b"",
    ) -> None:
        self.curves_name = curves_name
        self.curves_ptr = curves_ptr
        self.n_proxy_curves = n_proxy_curves
        self.stride = stride
        self.scene_revision = scene_revision
        self.material_hash = material_hash


def _build_decimated_hair_curves(
    orig_curves: bpy.types.Curves,
    stride: int,
    target_strands: int,
) -> tuple[bpy.types.Curves, int]:
    """Build a vectorized decimated Curves datablock preserving all shader attributes."""
    n_curves = len(orig_curves.curves)
    n_points = len(orig_curves.points)
    if n_curves == 0 or n_points == 0:
        raise ValueError("Cannot build hair LOD proxy for empty Curves datablock")

    if hasattr(orig_curves, "curve_offset_data") and len(orig_curves.curve_offset_data) == n_curves + 1:
        offsets = np.empty(n_curves + 1, dtype=np.int32)
        orig_curves.curve_offset_data.foreach_get("value", offsets)
        offsets64 = offsets.astype(np.int64, copy=False)
        lens = np.diff(offsets64)
    else:
        lens = np.fromiter(
            (int(c.points_length) for c in orig_curves.curves),
            dtype=np.int64,
            count=n_curves,
        )
        offsets64 = np.empty(n_curves + 1, dtype=np.int64)
        offsets64[0] = 0
        np.cumsum(lens, out=offsets64[1:])

    sel = np.arange(0, n_curves, int(stride), dtype=np.int64)
    sel_lens = lens[sel]
    n_sel_curves = int(sel.size)
    is_uniform = bool(n_sel_curves > 0 and np.all(lens == lens[0]))
    ppc = int(lens[0]) if is_uniform else 0

    pt_indices: np.ndarray | None = None
    if not is_uniform:
        total_sel_pts = int(sel_lens.sum())
        sel_starts = offsets64[sel]
        new_offsets = np.empty(n_sel_curves, dtype=np.int64)
        new_offsets[0] = 0
        if n_sel_curves > 1:
            np.cumsum(sel_lens[:-1], out=new_offsets[1:])
        local_idx = np.arange(total_sel_pts, dtype=np.int64) - np.repeat(new_offsets, sel_lens)
        pt_indices = np.repeat(sel_starts, sel_lens) + local_idx

    proxy_name = f"{_HAIR_LOD_PROXY_PREFIX}{orig_curves.name}_{target_strands}_{secrets.token_hex(3)}"
    proxy_curves = bpy.data.hair_curves.new(proxy_name)
    try:
        proxy_curves.add_curves(sel_lens.tolist())
        radius_scale = np.float32(min(3.5, math.sqrt(float(stride)) * 0.85))

        for attr in orig_curves.attributes:
            attr_name = str(attr.name)
            if (
                getattr(attr, "is_internal", False)
                and attr_name not in _HAIR_LOD_REQUIRED_INTERNAL_ATTRS
            ):
                continue
            spec = _CURVES_ATTR_SPECS.get(str(attr.data_type))
            if spec is None:
                continue
            domain = str(attr.domain)
            if domain not in ("POINT", "CURVE"):
                continue

            field, width, np_dtype = spec
            n_elems = len(attr.data)
            expected = n_points if domain == "POINT" else n_curves
            if n_elems != expected:
                continue

            buf = np.empty(n_elems * width, dtype=np_dtype)
            attr.data.foreach_get(field, buf)

            if domain == "CURVE":
                if width > 1:
                    sub = buf.reshape(n_curves, width)[sel].reshape(-1)
                else:
                    sub = buf[sel]
            else:
                if is_uniform:
                    if width > 1:
                        sub = buf.reshape(n_curves, ppc, width)[sel].reshape(-1)
                    else:
                        sub = buf.reshape(n_curves, ppc)[sel].reshape(-1)
                else:
                    assert pt_indices is not None
                    if width > 1:
                        sub = buf.reshape(n_points, width)[pt_indices].reshape(-1)
                    else:
                        sub = buf[pt_indices]

            if attr_name == "radius" and np.issubdtype(sub.dtype, np.floating):
                sub = np.ascontiguousarray(sub * radius_scale, dtype=np.float32)
            else:
                sub = np.ascontiguousarray(sub, dtype=np_dtype)

            dst = proxy_curves.attributes.get(attr_name)
            if dst is None:
                dst = proxy_curves.attributes.new(attr_name, attr.data_type, domain)
            dst.data.foreach_set(field, sub)

        proxy_curves.use_fake_user = True
        return proxy_curves, n_sel_curves
    except Exception:
        try:
            proxy_curves.use_fake_user = False
            bpy.data.hair_curves.remove(proxy_curves)
        except Exception:
            pass
        raise


def _update_hash_zero_copy(h: Any, arr: np.ndarray) -> None:
    """Hash a contiguous NumPy buffer directly via zero-copy memoryview (no .tobytes() copy)."""
    contiguous = np.ascontiguousarray(arr)
    mv = memoryview(contiguous).cast("B")
    try:
        h.update(mv)
    finally:
        mv.release()


def _hair_curves_material_hash(orig_curves: bpy.types.Curves) -> bytes:
    """Compute a fast O(num_materials + num_attrs) metadata digest without touching curve arrays."""
    h = hashlib.blake2b(digest_size=16)
    mats = getattr(orig_curves, "materials", ())
    h.update(struct.pack("<I", len(mats)))
    for mat in mats:
        if mat is None:
            h.update(b"\x00")
        else:
            mptr = int(mat.as_pointer()) if hasattr(mat, "as_pointer") else 0
            h.update(struct.pack("<Q", mptr))
            h.update(str(getattr(mat, "name", "")).encode("utf-8"))
            h.update(b"|")
    surf = getattr(orig_curves, "surface", None)
    sptr = int(surf.as_pointer()) if (surf is not None and hasattr(surf, "as_pointer")) else 0
    h.update(struct.pack("<Q", sptr))
    h.update(str(getattr(orig_curves, "surface_uv_map", "") or "").encode("utf-8"))
    for attr in getattr(orig_curves, "attributes", ()):
        attr_name = str(attr.name)
        if (
            getattr(attr, "is_internal", False)
            and attr_name not in _HAIR_LOD_REQUIRED_INTERNAL_ATTRS
        ):
            continue
        h.update(
            f"|{attr_name}:{attr.domain}:{attr.data_type}:{len(attr.data)}".encode("utf-8")
        )
    return h.digest()


def _hair_curves_content_digest(orig_curves: bpy.types.Curves) -> bytes:
    """Compute an exact zero-copy memoryview blake2b digest over topology and copied attributes."""
    n_curves = len(orig_curves.curves)
    n_points = len(orig_curves.points)
    h = hashlib.blake2b(digest_size=16)
    h.update(struct.pack("<QQ", n_curves, n_points))

    if hasattr(orig_curves, "curve_offset_data") and len(orig_curves.curve_offset_data) == n_curves + 1:
        offsets = np.empty(n_curves + 1, dtype=np.int32)
        orig_curves.curve_offset_data.foreach_get("value", offsets)
        h.update(b"offsets:")
        _update_hash_zero_copy(h, offsets)
    else:
        lens = np.fromiter(
            (int(c.points_length) for c in orig_curves.curves),
            dtype=np.int32,
            count=n_curves,
        )
        h.update(b"lens:")
        _update_hash_zero_copy(h, lens)

    for attr in orig_curves.attributes:
        attr_name = str(attr.name)
        if (
            getattr(attr, "is_internal", False)
            and attr_name not in _HAIR_LOD_REQUIRED_INTERNAL_ATTRS
        ):
            continue
        spec = _CURVES_ATTR_SPECS.get(str(attr.data_type))
        if spec is None:
            continue
        domain = str(attr.domain)
        if domain not in ("POINT", "CURVE"):
            continue
        field, width, np_dtype = spec
        n_elems = len(attr.data)
        expected = n_points if domain == "POINT" else n_curves
        if n_elems != expected:
            continue

        buf = np.empty(n_elems * width, dtype=np_dtype)
        attr.data.foreach_get(field, buf)
        h.update(f"{attr_name}|{domain}|{attr.data_type}|".encode("utf-8"))
        _update_hash_zero_copy(h, buf)

    return h.digest()


class _HairLodCache:
    """LRU cache of decimated Curves datablocks with revision fast-path and deferred teardown."""

    def __init__(self, max_entries: int = _HAIR_LOD_MAX_CACHE_ENTRIES) -> None:
        self._entries: OrderedDict[tuple[int, int, int, int, int, bytes], _HairLodCacheEntry] = (
            OrderedDict()
        )
        # Fast-path index: (orig_ptr, n_curves, n_points, target_strands, stride, rev, mat_hash)
        # -> full content-digest key in self._entries.
        self._fast_index: dict[
            tuple[int, int, int, int, int, int, bytes],
            tuple[int, int, int, int, int, bytes],
        ] = {}
        self._stale_entries: list[_HairLodCacheEntry] = []
        self._max_entries = max(1, int(max_entries))

    def _drop_fast_refs_to(self, full_key: tuple[int, int, int, int, int, bytes]) -> None:
        for fk in [k for k, v in self._fast_index.items() if v == full_key]:
            self._fast_index.pop(fk, None)

    def _remove_entry(self, entry: _HairLodCacheEntry) -> bool:
        hc = bpy.data.hair_curves.get(entry.curves_name)
        if hc is None:
            return True
        try:
            if int(hc.as_pointer()) != entry.curves_ptr:
                return True
            if hc.users > (1 if hc.use_fake_user else 0):
                # Still referenced by an active proxy object; defer removal until unused.
                return False
            hc.use_fake_user = False
            hc.materials.clear()
            if hasattr(hc, "surface"):
                hc.surface = None
            if hc.users == 0:
                bpy.data.hair_curves.remove(hc)
                return True
            return False
        except Exception:
            return True

    def contains_ptr(self, curves_ptr: int) -> bool:
        return any(e.curves_ptr == curves_ptr for e in self._entries.values())

    def _resolve_live_proxy(self, entry: _HairLodCacheEntry) -> bpy.types.Curves | None:
        hc = bpy.data.hair_curves.get(entry.curves_name)
        if hc is None:
            return None
        try:
            if int(hc.as_pointer()) == entry.curves_ptr and len(hc.curves) == entry.n_proxy_curves:
                return hc
        except Exception:
            return None
        return None

    def get_or_build(
        self,
        orig_curves: bpy.types.Curves,
        stride: int,
        target_strands: int,
        scene_revision: int | None = None,
        request_digest_cache: dict[int, bytes] | None = None,
    ) -> tuple[bpy.types.Curves, int, float, float, bool]:
        """Look up or build a decimated Curves proxy with honest lookup & build timings.

        Returns (proxy_curves, n_proxy_curves, lookup_ms, build_ms, fast_path_hit).
        """
        t_lookup0 = time.perf_counter()
        orig_ptr = int(orig_curves.as_pointer())
        n_curves = len(orig_curves.curves)
        n_points = len(orig_curves.points)
        mat_hash = _hair_curves_material_hash(orig_curves)
        is_updated = bool(
            getattr(orig_curves, "is_updated", False)
            or getattr(orig_curves, "is_updated_data", False)
        )

        # Fast-path: when scene_revision matches the cached proxy's revision, datablock is not
        # tagged updated, and pointer + curve/point counts + material/attribute metadata match,
        # skip the full blake2b scan over hair point arrays completely.
        fast_key: tuple[int, int, int, int, int, int, bytes] | None = None
        if scene_revision is not None:
            fast_key = (
                orig_ptr,
                int(n_curves),
                int(n_points),
                int(target_strands),
                int(stride),
                int(scene_revision),
                mat_hash,
            )
            if not is_updated:
                mapped_key = self._fast_index.get(fast_key)
                if mapped_key is not None:
                    cached = self._entries.get(mapped_key)
                    if cached is not None:
                        hc = self._resolve_live_proxy(cached)
                        if hc is not None:
                            self._entries.move_to_end(mapped_key)
                            lookup_ms = (time.perf_counter() - t_lookup0) * 1000.0
                            return hc, cached.n_proxy_curves, lookup_ms, 0.0, True
                    self._fast_index.pop(fast_key, None)

        # Fallback: exact zero-copy memoryview blake2b digest, deduplicated by Curves pointer
        # within the current request.
        if request_digest_cache is not None and orig_ptr in request_digest_cache:
            digest = request_digest_cache[orig_ptr]
        else:
            digest = _hair_curves_content_digest(orig_curves)
            if request_digest_cache is not None:
                request_digest_cache[orig_ptr] = digest

        key = (orig_ptr, int(n_curves), int(n_points), int(target_strands), int(stride), digest)
        cached = self._entries.get(key)
        if cached is not None:
            hc = self._resolve_live_proxy(cached)
            if hc is not None:
                self._entries.move_to_end(key)
                if fast_key is not None:
                    self._drop_fast_refs_to(key)
                    cached.scene_revision = int(scene_revision)  # type: ignore[arg-type]
                    cached.material_hash = mat_hash
                    self._fast_index[fast_key] = key
                lookup_ms = (time.perf_counter() - t_lookup0) * 1000.0
                return hc, cached.n_proxy_curves, lookup_ms, 0.0, False
            self._entries.pop(key, None)
            self._drop_fast_refs_to(key)

        # Defer removal of any superseded entries for this source datablock until trim_unused().
        superseded_keys = [
            k
            for k in self._entries
            if k[0] == orig_ptr and k[3] == int(target_strands) and k[4] == int(stride) and k != key
        ]
        for old_key in superseded_keys:
            self._stale_entries.append(self._entries.pop(old_key))
            self._drop_fast_refs_to(old_key)

        lookup_ms = (time.perf_counter() - t_lookup0) * 1000.0
        t_build0 = time.perf_counter()
        proxy_curves, n_proxy_curves = _build_decimated_hair_curves(
            orig_curves=orig_curves,
            stride=stride,
            target_strands=target_strands,
        )
        build_ms = (time.perf_counter() - t_build0) * 1000.0

        # Do NOT evict active entries mid-render; trim_unused() runs in finally after unlink.
        self._entries[key] = _HairLodCacheEntry(
            curves_name=str(proxy_curves.name),
            curves_ptr=int(proxy_curves.as_pointer()),
            n_proxy_curves=int(n_proxy_curves),
            stride=int(stride),
            scene_revision=int(scene_revision) if scene_revision is not None else None,
            material_hash=mat_hash,
        )
        if fast_key is not None:
            self._fast_index[fast_key] = key
        return proxy_curves, int(n_proxy_curves), lookup_ms, build_ms, False

    def trim_unused(self) -> None:
        """Remove stale entries and enforce LRU max_entries once all temporary objects are unlinked."""
        remaining_stale: list[_HairLodCacheEntry] = []
        for entry in self._stale_entries:
            if not self._remove_entry(entry):
                remaining_stale.append(entry)
        self._stale_entries = remaining_stale

        if len(self._entries) > self._max_entries:
            keys_to_check = list(self._entries.keys())
            for old_key in keys_to_check:
                if len(self._entries) <= self._max_entries:
                    break
                entry = self._entries[old_key]
                if self._remove_entry(entry):
                    self._entries.pop(old_key, None)
                    self._drop_fast_refs_to(old_key)

    def clear(self) -> None:
        entries = list(self._entries.values()) + list(self._stale_entries)
        self._entries.clear()
        self._fast_index.clear()
        self._stale_entries.clear()
        for entry in entries:
            self._remove_entry(entry)


_METALFX_CLIENT = _MetalFXSpatialClient()
_OFFSCREEN_CACHE = _OffscreenCache()
_HAIR_LOD_CACHE = _HairLodCache()


@bpy.app.handlers.persistent
def _release_offscreen_hook(_dummy: Any = None) -> None:
    _OFFSCREEN_CACHE.release()
    _HAIR_LOD_CACHE.clear()


@bpy.app.handlers.persistent
def _clear_hair_lod_on_save_hook(_dummy: Any = None) -> None:
    _HAIR_LOD_CACHE.clear()


if _release_offscreen_hook not in bpy.app.handlers.load_pre:
    bpy.app.handlers.load_pre.append(_release_offscreen_hook)

if hasattr(bpy.app.handlers, "exit_pre"):
    if _release_offscreen_hook not in bpy.app.handlers.exit_pre:
        bpy.app.handlers.exit_pre.append(_release_offscreen_hook)

if hasattr(bpy.app.handlers, "save_pre"):
    if _clear_hair_lod_on_save_hook not in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.append(_clear_hair_lod_on_save_hook)

atexit.register(_METALFX_CLIENT.close)


def _discover_eevee_engine() -> str:
    """Dynamically resolve the EEVEE engine enum identifier for the active Blender build."""
    try:
        prop = bpy.types.RenderSettings.bl_rna.properties.get("engine")
        if prop is not None:
            ids = [item.identifier for item in prop.enum_items]
            for candidate in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
                if candidate in ids:
                    return candidate
            for ident in ids:
                if "EEVEE" in ident.upper():
                    return ident
    except Exception:
        pass
    return "BLENDER_EEVEE"


def _ensure_gpu_initialized() -> bool:
    """Initialize headless Metal GPU context once per Blender worker process."""
    global _GPU_INITIALIZED, _GPU_INIT_FAILED
    if _GPU_INITIALIZED:
        return True
    if _GPU_INIT_FAILED:
        return False
    try:
        if hasattr(gpu, "init"):
            gpu.init()
        _GPU_INITIALIZED = True
        return True
    except Exception:
        _GPU_INIT_FAILED = True
        return False


def _find_view3d_space_and_region() -> tuple[Any, Any] | None:
    """Locate a non-local SpaceView3D and its WINDOW region from loaded Blender screens."""
    candidates: list[Any] = []
    win = getattr(bpy.context, "window", None)
    if win is not None and getattr(win, "screen", None) is not None:
        candidates.append(win.screen)
    for scr in bpy.data.screens:
        if scr not in candidates:
            candidates.append(scr)

    fallback: tuple[Any, Any] | None = None
    for scr in candidates:
        for area in scr.areas:
            if area.type != "VIEW_3D":
                continue
            v3d = area.spaces.active
            if v3d is None or getattr(v3d, "type", "") != "VIEW_3D":
                continue
            win_region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if win_region is None:
                continue
            if getattr(v3d, "local_view", None) is None:
                return v3d, win_region
            if fallback is None:
                fallback = (v3d, win_region)
    return fallback


def _find_metalfx_binary() -> str | None:
    """Discover native albedo-metalfx binary via ALBEDO_METALFX_BIN or repo ancestor lookup."""
    env_bin = os.environ.get("ALBEDO_METALFX_BIN")
    if env_bin is not None:
        cleaned = env_bin.strip()
        if cleaned:
            abs_env = os.path.abspath(cleaned)
            if os.path.isfile(abs_env) and os.access(abs_env, os.X_OK):
                return abs_env
            return None

    rel_target = os.path.join("native", "albedo-metalfx", "bin", "albedo-metalfx")
    search_roots: list[str] = []

    cur = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        search_roots.append(cur)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

    cwd = os.path.abspath(os.getcwd())
    for _ in range(4):
        if cwd not in search_roots:
            search_roots.append(cwd)
        parent = os.path.dirname(cwd)
        if parent == cwd:
            break
        cwd = parent

    for root in search_roots:
        cand = os.path.join(root, rel_target)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand

    path_bin = shutil.which("albedo-metalfx")
    if path_bin and os.access(path_bin, os.X_OK):
        return os.path.abspath(path_bin)
    return None


def _query_metalfx_spatial_supported(bin_path: str | None) -> bool:
    """Query and cache whether `albedo-metalfx` supports native spatial HDR upscaling."""
    if not bin_path:
        return False
    try:
        st = os.stat(bin_path)
    except OSError:
        return False

    cache_key = (bin_path, int(st.st_mtime_ns), int(st.st_size))
    cached = _METALFX_INFO_CACHE.get(cache_key)
    if cached is None:
        try:
            proc = subprocess.run(
                [bin_path, "info"],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            if proc.returncode == 0:
                parsed = json.loads(proc.stdout.strip())
                cached = parsed if isinstance(parsed, dict) else {"ok": False}
            else:
                cached = {"ok": False}
        except Exception:
            cached = {"ok": False}
        _METALFX_INFO_CACHE[cache_key] = cached
    return bool(cached.get("ok") and cached.get("spatial_supported"))


def _allocate_shm_output_path(prefix: str) -> str:
    shm_dir = get_shm_dir()
    token = secrets.token_hex(6)
    return os.path.join(shm_dir, f"{prefix}_{os.getpid()}_{token}.shm")


def _close_mmap_view(arr: np.ndarray | None) -> None:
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


def _infer_image_format(output_path: str) -> tuple[str, str, str]:
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".exr":
        return "OPEN_EXR", "32", "RGBA"
    if ext in (".jpg", ".jpeg"):
        return "JPEG", "8", "RGB"
    if ext in (".tif", ".tiff"):
        return "TIFF", "16", "RGBA"
    return "PNG", "8", "RGBA"


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def _write_png_rgba_u8_bottom_up(path: str, rgba_u8: np.ndarray, compress_level: int = 1) -> None:
    """Write a bottom-up (H, W, 4) uint8 RGBA image to a valid PNG file via stdlib zlib."""
    h, w, c = rgba_u8.shape
    if c != 4:
        raise ValueError(f"Expected 4-channel RGBA array, got shape {rgba_u8.shape}")
    raw = np.empty((h, w * 4 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = rgba_u8[::-1].reshape(h, w * 4)
    compressed = zlib.compress(raw.ravel(), int(compress_level))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    payload = (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(payload)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _save_rgba_via_blender(
    scene: bpy.types.Scene,
    rgba_f32: np.ndarray,
    abs_out: str,
    is_linear: bool,
) -> None:
    """Encode a bottom-up (H, W, 4) float32 RGBA buffer to EXR/JPEG/TIFF via Blender."""
    h, w = int(rgba_f32.shape[0]), int(rgba_f32.shape[1])
    file_fmt, depth, color_mode = _infer_image_format(abs_out)
    scene.render.image_settings.file_format = file_fmt
    scene.render.image_settings.color_depth = depth
    scene.render.image_settings.color_mode = color_mode

    parent = os.path.dirname(abs_out)
    if parent:
        os.makedirs(parent, exist_ok=True)

    flat = np.ascontiguousarray(rgba_f32, dtype=np.float32).ravel()
    tmp_img = bpy.data.images.new(
        name="_albedo_lookdev_encode",
        width=w,
        height=h,
        alpha=True,
        float_buffer=True,
    )
    try:
        if is_linear:
            for cs_name in ("Linear Rec.709", "Linear", "Raw"):
                try:
                    tmp_img.colorspace_settings.name = cs_name
                    break
                except Exception:
                    continue
        else:
            for cs_name in ("sRGB", "Raw"):
                try:
                    tmp_img.colorspace_settings.name = cs_name
                    break
                except Exception:
                    continue
        tmp_img.pixels.foreach_set(flat)
        if is_linear and file_fmt != "OPEN_EXR":
            tmp_img.save_render(abs_out, scene=scene)
        else:
            tmp_img.filepath_raw = abs_out
            tmp_img.file_format = file_fmt
            tmp_img.save()
    finally:
        bpy.data.images.remove(tmp_img)


def _compute_orbit_target(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
) -> Vector:
    """Compute world-space orbit pivot from camera tracking constraints or visible scene bounds."""
    for constraint in cam.constraints:
        if getattr(constraint, "mute", False):
            continue
        if constraint.type in _TRACK_CONSTRAINT_TYPES:
            tgt = getattr(constraint, "target", None)
            if tgt is not None:
                ev_tgt = tgt.evaluated_get(depsgraph)
                return ev_tgt.matrix_world.translation.copy()

    all_lo = [math.inf, math.inf, math.inf]
    all_hi = [-math.inf, -math.inf, -math.inf]
    subj_lo = [math.inf, math.inf, math.inf]
    subj_hi = [-math.inf, -math.inf, -math.inf]
    has_all = False
    has_subj = False

    for obj in scene.objects:
        if obj.type not in _GEOM_OBJECT_TYPES:
            continue
        if obj.hide_render:
            continue
        try:
            lo, hi = compute_object_world_aabb(obj, depsgraph)
        except Exception:
            continue
        has_all = True
        for i in range(3):
            if lo[i] < all_lo[i]:
                all_lo[i] = lo[i]
            if hi[i] > all_hi[i]:
                all_hi[i] = hi[i]
        sx = hi[0] - lo[0]
        sy = hi[1] - lo[1]
        sz = hi[2] - lo[2]
        # Exclude wide flat floor/backdrop planes when hero subject geometry is present.
        if not (sz < 0.05 and max(sx, sy) > 5.0):
            has_subj = True
            for i in range(3):
                if lo[i] < subj_lo[i]:
                    subj_lo[i] = lo[i]
                if hi[i] > subj_hi[i]:
                    subj_hi[i] = hi[i]

    if has_subj:
        return Vector(
            (
                0.5 * (subj_lo[0] + subj_hi[0]),
                0.5 * (subj_lo[1] + subj_hi[1]),
                0.5 * (subj_lo[2] + subj_hi[2]),
            )
        )
    if has_all:
        return Vector(
            (
                0.5 * (all_lo[0] + all_hi[0]),
                0.5 * (all_lo[1] + all_hi[1]),
                0.5 * (all_lo[2] + all_hi[2]),
            )
        )
    return Vector((0.0, 0.0, 0.0))


def _orbit_camera_matrix(base_cam_world: Matrix, target: Vector, angle_deg: float) -> Matrix:
    """Rotate `base_cam_world` rigidly around the world Z axis passing through `target`."""
    if abs(angle_deg) < 1e-9:
        return base_cam_world.copy()
    rot_z = Matrix.Rotation(math.radians(float(angle_deg)), 4, "Z")
    return Matrix.Translation(target) @ rot_z @ Matrix.Translation(-target) @ base_cam_world


def _snapshot_and_configure_eevee(
    scene: bpy.types.Scene,
    engine_id: str,
    samples: int,
    raytracing: bool,
) -> dict[str, Any]:
    """Snapshot EEVEE settings and configure fast, crisp Metal lookdev parameters."""
    saved: dict[str, Any] = {
        "engine": scene.render.engine,
        "eevee": {},
        "rt_options": {},
    }
    scene.render.engine = engine_id
    eevee = getattr(scene, "eevee", None)
    if eevee is None:
        return saved

    def _set_eevee(attr: str, value: Any) -> None:
        if not hasattr(eevee, attr):
            return
        if attr not in saved["eevee"]:
            saved["eevee"][attr] = getattr(eevee, attr)
        try:
            setattr(eevee, attr, value)
        except Exception:
            pass

    _set_eevee("taa_render_samples", int(samples))
    _set_eevee("taa_samples", int(samples))
    _set_eevee("use_raytracing", bool(raytracing))
    _set_eevee("use_shadow_jitter_viewport", False)
    _set_eevee("use_taa_reprojection", False)

    # Avoid thrashing Blender's persistent VSM shadow atlas between calls; only clamp huge pools.
    if hasattr(eevee, "shadow_pool_size"):
        cur_pool = str(eevee.shadow_pool_size)
        try:
            if int(cur_pool) > 512:
                _set_eevee("shadow_pool_size", "512")
        except ValueError:
            pass

    if hasattr(eevee, "shadow_step_count"):
        if int(eevee.shadow_step_count) > 3:
            _set_eevee("shadow_step_count", 3)

    if hasattr(eevee, "fast_gi_resolution") and samples <= 8:
        cur_gi_res = str(eevee.fast_gi_resolution)
        try:
            if int(cur_gi_res) < 4:
                _set_eevee("fast_gi_resolution", "4")
        except ValueError:
            pass

    if hasattr(eevee, "fast_gi_step_count") and int(eevee.fast_gi_step_count) > 4:
        _set_eevee("fast_gi_step_count", 4)

    rt_opts = getattr(eevee, "ray_tracing_options", None)
    if rt_opts is not None and raytracing:
        if hasattr(rt_opts, "resolution_scale"):
            saved["rt_options"]["resolution_scale"] = rt_opts.resolution_scale
            target_rt_scale = "4" if samples <= 8 else "2"
            try:
                if int(str(rt_opts.resolution_scale)) < int(target_rt_scale):
                    rt_opts.resolution_scale = target_rt_scale
            except Exception:
                pass

    return saved


def _restore_eevee(scene: bpy.types.Scene, saved: dict[str, Any]) -> None:
    """Restore all snapshotted scene.render.engine and scene.eevee properties."""
    eevee = getattr(scene, "eevee", None)
    if eevee is not None:
        rt_opts = getattr(eevee, "ray_tracing_options", None)
        if rt_opts is not None:
            for attr, val in saved.get("rt_options", {}).items():
                try:
                    setattr(rt_opts, attr, val)
                except Exception:
                    pass
        for attr, val in saved.get("eevee", {}).items():
            try:
                setattr(eevee, attr, val)
            except Exception:
                pass
    try:
        scene.render.engine = saved["engine"]
    except Exception:
        pass


def _resolve_output_targets(
    angles: list[float] | None,
    output_path: str,
    output_dir: str,
    shm_out: bool,
) -> tuple[list[float], list[str], bool]:
    """Return (angle_list_deg, per_frame_abs_output_paths, is_multi)."""
    is_multi = angles is not None and len(angles) > 0
    if not is_multi:
        if output_path:
            abs_out = os.path.abspath(output_path)
            parent = os.path.dirname(abs_out)
            if parent:
                os.makedirs(parent, exist_ok=True)
            return [0.0], [abs_out], False
        if output_dir:
            abs_dir = os.path.abspath(output_dir)
            os.makedirs(abs_dir, exist_ok=True)
            return [0.0], [os.path.join(abs_dir, "lookdev_0000.png")], False
        if shm_out:
            return [0.0], [""], False
        raise ValueError(
            "render_lookdev requires a non-empty 'output_path', 'output_dir', or shm_out=True"
        )

    angle_list = [float(a) for a in angles]
    base_dir = ""
    if output_dir:
        base_dir = os.path.abspath(output_dir)
    elif output_path:
        ext = os.path.splitext(output_path)[1].lower()
        abs_p = os.path.abspath(output_path)
        base_dir = os.path.dirname(abs_p) if ext in _IMAGE_EXTENSIONS else abs_p

    if not base_dir and not shm_out:
        raise ValueError(
            "render_lookdev with 'angles' requires 'output_dir', 'output_path', or shm_out=True"
        )

    if base_dir:
        os.makedirs(base_dir, exist_ok=True)
        paths = [
            os.path.join(base_dir, f"lookdev_{idx:04d}_{int(round(ang))}deg.png")
            for idx, ang in enumerate(angle_list)
        ]
    else:
        paths = ["" for _ in angle_list]
    return angle_list, paths, True


def _postprocess_frame_worker(
    pixels: np.ndarray,
    frame_out_path: str,
    use_metalfx: bool,
    metalfx_bin: str | None,
    out_w: int,
    out_h: int,
    shm_out: bool,
    frame_idx: int,
) -> tuple[str | None, int]:
    """Run MetalFX spatial HDR upscaling, SHM frame emission, and fast PNG encoding off-thread."""
    temp_shm: list[str] = []
    out_shm_path: str | None = None
    out_shm_bytes = 0

    try:
        if use_metalfx and metalfx_bin is not None:
            in_shm = write_shm_frame(pixels, prefix=f"lookdev_in_{frame_idx:04d}")["shm_path"]
            temp_shm.append(in_shm)
            up_shm = _allocate_shm_output_path(f"lookdev_up_{frame_idx:04d}")
            _METALFX_CLIENT.upscale_spatial(
                bin_path=metalfx_bin,
                in_shm_path=in_shm,
                out_shm_path=up_shm,
                out_width=out_w,
                out_height=out_h,
                color_mode="hdr",
                flip_y=True,
            )
            meta, up_arr = read_shm_frame(up_shm)
            try:
                if frame_out_path:
                    rgba_u8 = np.clip(up_arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                    _write_png_rgba_u8_bottom_up(frame_out_path, rgba_u8, compress_level=1)
                if shm_out:
                    out_shm_path = up_shm
                    out_shm_bytes = int(meta["shm_bytes"])
                else:
                    temp_shm.append(up_shm)
            finally:
                _close_mmap_view(up_arr)
                del up_arr
        else:
            if frame_out_path:
                if pixels.dtype == np.uint8:
                    rgba_u8 = pixels
                else:
                    rgba_u8 = np.clip(pixels * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                _write_png_rgba_u8_bottom_up(frame_out_path, rgba_u8, compress_level=1)
            if shm_out:
                if pixels.dtype == np.uint8:
                    shm_arr = pixels
                elif use_metalfx:
                    shm_arr = pixels
                else:
                    # Display color-managed pixels are published as u8 so downstream consumers
                    # do not misinterpret display-referred sRGB data as scene-linear HDR.
                    shm_arr = np.clip(pixels * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                shm_info = write_shm_frame(shm_arr, prefix=f"lookdev_{frame_idx:04d}")
                out_shm_path = shm_info["shm_path"]
                out_shm_bytes = int(shm_info["shm_bytes"])
        return out_shm_path, out_shm_bytes
    finally:
        for p in temp_shm:
            if p != out_shm_path and os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


def _sync_proxy_curves_datablock(
    orig_curves: bpy.types.Curves,
    proxy_curves: bpy.types.Curves,
) -> None:
    """Initialize datablock-level materials and surface UV references once per distinct proxy."""
    proxy_curves.materials.clear()
    for mat in orig_curves.materials:
        proxy_curves.materials.append(mat)
    if hasattr(proxy_curves, "surface") and hasattr(orig_curves, "surface"):
        try:
            proxy_curves.surface = orig_curves.surface
        except Exception:
            pass
    if hasattr(proxy_curves, "surface_uv_map") and hasattr(orig_curves, "surface_uv_map"):
        try:
            proxy_curves.surface_uv_map = orig_curves.surface_uv_map
        except Exception:
            pass


def _sync_proxy_object_material_overrides(
    orig_obj: bpy.types.Object,
    proxy_obj: bpy.types.Object,
) -> None:
    """Mirror per-object OBJECT-linked material slot overrides without mutating shared Curves."""
    for idx, src_slot in enumerate(orig_obj.material_slots):
        if idx >= len(proxy_obj.material_slots):
            break
        if src_slot.link == "OBJECT":
            dst_slot = proxy_obj.material_slots[idx]
            dst_slot.link = "OBJECT"
            dst_slot.material = src_slot.material


def _sync_proxy_transform(orig_obj: bpy.types.Object, proxy_obj: bpy.types.Object) -> None:
    """Copy world transform or parent hierarchy so proxy tracks orig_obj identically."""
    if orig_obj.parent is not None and len(orig_obj.constraints) == 0:
        proxy_obj.parent = orig_obj.parent
        proxy_obj.parent_type = orig_obj.parent_type
        if orig_obj.parent_type == "BONE":
            proxy_obj.parent_bone = orig_obj.parent_bone
        proxy_obj.matrix_parent_inverse = orig_obj.matrix_parent_inverse.copy()
        proxy_obj.matrix_basis = orig_obj.matrix_basis.copy()
    else:
        proxy_obj.matrix_world = orig_obj.matrix_world.copy()
    if hasattr(proxy_obj, "visible_shadow") and hasattr(orig_obj, "visible_shadow"):
        try:
            proxy_obj.visible_shadow = orig_obj.visible_shadow
        except Exception:
            pass


def render_lookdev(
    scene: bpy.types.Scene,
    camera: str | None = None,
    res: list[int] | tuple[int, int] = (1280, 960),
    samples: int = 8,
    angles: list[float] | None = None,
    scale: float = 1.0,
    output_path: str = "",
    output_dir: str = "",
    shm_out: bool = False,
    raytracing: bool = True,
    hair_lod: str = "auto",
    scene_revision: int | None = None,
) -> dict[str, Any]:
    """Render single-view or multi-angle orbit bursts with Blender 5.2 Metal EEVEE."""
    if not isinstance(res, (list, tuple)) or len(res) != 2:
        raise ValueError("render_lookdev 'res' must be a 2-element [W, H] list")
    out_w, out_h = int(res[0]), int(res[1])
    if out_w < 16 or out_h < 16:
        raise ValueError(f"render_lookdev requires res >= [16, 16], got [{out_w}, {out_h}]")

    lod_mode = str("auto" if hair_lod is None else hair_lod).strip().lower()
    if lod_mode not in _HAIR_LOD_VALID_MODES:
        raise ValueError(
            f"render_lookdev 'hair_lod' must be one of 'auto', 'fast', 'off', got {hair_lod!r}"
        )

    req_samples = max(1, int(samples))
    eff_scale = max(0.25, min(1.0, float(scale)))
    angle_list, target_paths, _is_multi = _resolve_output_targets(
        angles=angles,
        output_path=output_path,
        output_dir=output_dir,
        shm_out=shm_out,
    )

    t_total0 = time.perf_counter()
    cam = resolve_camera(scene, camera)
    if cam is None:
        raise ValueError("render_lookdev requires a camera in the scene")

    engine_id = _discover_eevee_engine()

    # Determine internal render resolution and whether native MetalFX spatial HDR applies.
    metalfx_bin = _find_metalfx_binary() if eff_scale < 0.999 else None
    metalfx_spatial_ok = _query_metalfx_spatial_supported(metalfx_bin) if metalfx_bin else False
    if eff_scale < 0.999 and metalfx_spatial_ok:
        in_w = min(out_w, max(16, (int(round(out_w * eff_scale)) // 2) * 2))
        in_h = min(out_h, max(16, (int(round(out_h * eff_scale)) // 2) * 2))
        use_metalfx = (in_w != out_w) or (in_h != out_h)
    else:
        in_w, in_h = out_w, out_h
        use_metalfx = False

    # Check if all target files are PNG (or empty for SHM-only) so we can use zero-stall PNG path.
    all_png_or_none = all(
        (not p) or os.path.splitext(p)[1].lower() == ".png" for p in target_paths
    )
    want_linear_hdr = any(os.path.splitext(p)[1].lower() == ".exr" for p in target_paths)

    # Configure EEVEE before activating/updating the view layer so consecutive lookdev calls
    # never flush restored non-EEVEE settings into the evaluated depsgraph.
    eevee_saved = _snapshot_and_configure_eevee(
        scene=scene,
        engine_id=engine_id,
        samples=req_samples,
        raytracing=bool(raytracing),
    )

    orig_cam = scene.camera
    orig_rx = scene.render.resolution_x
    orig_ry = scene.render.resolution_y
    orig_pct = scene.render.resolution_percentage
    orig_border = scene.render.use_border
    orig_crop = scene.render.use_crop_to_border
    orig_fp = scene.render.filepath
    orig_fmt = scene.render.image_settings.file_format
    orig_depth = scene.render.image_settings.color_depth
    orig_color_mode = scene.render.image_settings.color_mode
    orig_compression = getattr(scene.render.image_settings, "compression", None)
    orig_use_comp = scene.render.use_compositing
    orig_use_seq = scene.render.use_sequencer

    orig_cam_matrix_world = cam.matrix_world.copy()
    orig_constraint_mutes = [(c, bool(c.mute)) for c in cam.constraints]
    cam_mutated = False

    v3d_saved: dict[str, Any] | None = None
    v3d_obj: Any = None
    touched_hide_viewport: dict[int, tuple[bpy.types.Object, bool]] = {}
    touched_hide_render: dict[int, tuple[bpy.types.Object, bool]] = {}
    active_hair_proxies: list[tuple[bpy.types.Object, bpy.types.Curves]] = []
    hair_lod_applied = False
    hair_curves_orig = 0
    hair_curves_proxy = 0
    proxy_lookup_ms = 0.0
    proxy_build_ms = 0.0
    proxy_fast_hits = 0
    tmpdir: str | None = None

    def _record_hide_viewport(obj: bpy.types.Object) -> None:
        ptr = int(obj.as_pointer())
        if ptr not in touched_hide_viewport:
            touched_hide_viewport[ptr] = (obj, bool(obj.hide_viewport))

    def _record_hide_render(obj: bpy.types.Object) -> None:
        ptr = int(obj.as_pointer())
        if ptr not in touched_hide_render:
            touched_hide_render[ptr] = (obj, bool(obj.hide_render))

    try:
        scene.camera = cam
        scene.render.resolution_x = in_w
        scene.render.resolution_y = in_h
        scene.render.resolution_percentage = 100
        scene.render.use_border = False
        scene.render.use_crop_to_border = False
        scene.render.use_compositing = False
        scene.render.use_sequencer = False

        # Prefer persistent Metal GPUOffScreen.draw_view3d to keep EEVEE resident on GPU.
        v3d_pair = _find_view3d_space_and_region() if _ensure_gpu_initialized() else None
        use_offscreen = v3d_pair is not None

        if use_offscreen:
            assert v3d_pair is not None
            v3d, _reg = v3d_pair
            v3d_obj = v3d
            # Sync viewport visibility with render visibility only where objects differ.
            for obj in scene.objects:
                if obj.hide_viewport != obj.hide_render:
                    _record_hide_viewport(obj)
                    obj.hide_viewport = bool(obj.hide_render)

            # Snapshot and configure SpaceView3D before flushing view layer once.
            shading = v3d.shading
            overlay = v3d.overlay
            v3d_saved = {
                "shading_type": shading.type,
                "use_scene_lights": getattr(shading, "use_scene_lights", None),
                "use_scene_world": getattr(shading, "use_scene_world", None),
                "use_scene_lights_render": getattr(shading, "use_scene_lights_render", None),
                "use_scene_world_render": getattr(shading, "use_scene_world_render", None),
                "show_object_outline": getattr(shading, "show_object_outline", None),
                "use_dof": getattr(shading, "use_dof", None),
                "show_overlays": getattr(overlay, "show_overlays", None),
                "show_gizmo": getattr(v3d, "show_gizmo", None),
                "clip_start": getattr(v3d, "clip_start", None),
                "clip_end": getattr(v3d, "clip_end", None),
            }

            shading.type = "RENDERED"
            if hasattr(shading, "use_scene_lights_render"):
                shading.use_scene_lights_render = True
            if hasattr(shading, "use_scene_world_render"):
                shading.use_scene_world_render = True
            if hasattr(shading, "use_scene_lights"):
                shading.use_scene_lights = True
            if hasattr(shading, "use_scene_world"):
                shading.use_scene_world = True
            if hasattr(shading, "show_object_outline"):
                shading.show_object_outline = False
            if hasattr(shading, "use_dof"):
                shading.use_dof = bool(getattr(cam.data.dof, "use_dof", False))
            if hasattr(overlay, "show_overlays"):
                overlay.show_overlays = False
            if hasattr(v3d, "show_gizmo"):
                v3d.show_gizmo = False
            if hasattr(v3d, "clip_start"):
                v3d.clip_start = float(cam.data.clip_start)
            if hasattr(v3d, "clip_end"):
                v3d.clip_end = float(cam.data.clip_end)

        # Inspect visible CURVES objects and swap dense hair coats for cached decimated proxies.
        visible_curve_objs: list[bpy.types.Object] = []
        for obj in list(scene.objects):
            if obj.type != "CURVES" or obj.hide_render:
                continue
            if obj.name.startswith(_HAIR_LOD_PROXY_PREFIX):
                continue
            data = obj.data
            if data is None or not hasattr(data, "curves"):
                continue
            visible_curve_objs.append(obj)
            hair_curves_orig += len(data.curves)

        hair_curves_proxy = hair_curves_orig
        if lod_mode != "off" and hair_curves_orig > _HAIR_LOD_THRESHOLD:
            target_strands = _HAIR_LOD_TARGETS[lod_mode]
            stride = max(2, hair_curves_orig // target_strands)
            proxy_curve_total = 0
            initialized_proxy_ptrs: set[int] = set()
            request_digest_cache: dict[int, bytes] = {}
            for orig_obj in visible_curve_objs:
                orig_data = orig_obj.data
                n_obj_curves = len(orig_data.curves)
                has_active_mods = any(bool(m.show_render) for m in orig_obj.modifiers)
                if (
                    has_active_mods
                    or n_obj_curves < max(stride * 2, _HAIR_LOD_MIN_OBJ_CURVES)
                ):
                    proxy_curve_total += n_obj_curves
                    continue

                proxy_curves, n_sel_curves, lookup_ms, build_ms, fast_hit = (
                    _HAIR_LOD_CACHE.get_or_build(
                        orig_curves=orig_data,
                        stride=stride,
                        target_strands=target_strands,
                        scene_revision=scene_revision,
                        request_digest_cache=request_digest_cache,
                    )
                )
                proxy_lookup_ms += lookup_ms
                proxy_build_ms += build_ms
                if fast_hit:
                    proxy_fast_hits += 1

                proxy_ptr = int(proxy_curves.as_pointer())
                if proxy_ptr not in initialized_proxy_ptrs:
                    _sync_proxy_curves_datablock(orig_data, proxy_curves)
                    initialized_proxy_ptrs.add(proxy_ptr)

                proxy_obj = bpy.data.objects.new(
                    f"{_HAIR_LOD_PROXY_PREFIX}{orig_obj.name}",
                    proxy_curves,
                )
                _sync_proxy_object_material_overrides(orig_obj, proxy_obj)
                _sync_proxy_transform(orig_obj, proxy_obj)
                proxy_obj.hide_viewport = False
                proxy_obj.hide_render = False
                scene.collection.objects.link(proxy_obj)
                active_hair_proxies.append((proxy_obj, proxy_curves))

                _record_hide_viewport(orig_obj)
                _record_hide_render(orig_obj)
                orig_obj.hide_viewport = True
                orig_obj.hide_render = True
                proxy_curve_total += n_sel_curves
                hair_lod_applied = True

            if hair_lod_applied:
                hair_curves_proxy = proxy_curve_total

        # Single depsgraph flush with EEVEE + SpaceView3D already configured.
        depsgraph = activate_scene(scene)

        base_cam_world = cam.evaluated_get(depsgraph).matrix_world.copy()
        orbit_target = (
            _compute_orbit_target(scene, cam, depsgraph)
            if (len(angle_list) > 1 or abs(angle_list[0]) >= 1e-9)
            else Vector((0.0, 0.0, 0.0))
        )

        outputs: list[dict[str, Any]] = []
        shm_paths: list[str] = []
        first_shm_bytes = 0

        if use_offscreen:
            assert v3d_pair is not None
            v3d, reg = v3d_pair
            vl = scene.view_layers[0]

            proj_mat = cam.calc_matrix_camera(
                depsgraph,
                x=in_w,
                y=in_h,
                scale_x=float(scene.render.pixel_aspect_x),
                scale_y=float(scene.render.pixel_aspect_y),
            )

            need_float = use_metalfx or want_linear_hdr or (not all_png_or_none)
            off_fmt = "RGBA16F" if need_float else "RGBA8"
            do_cm = not want_linear_hdr
            scene_ptr = int(scene.as_pointer())
            off = _OFFSCREEN_CACHE.acquire(scene_ptr, in_w, in_h, off_fmt)

            use_async_io = all_png_or_none and len(angle_list) > 1
            io_workers = min(4, len(angle_list))
            max_in_flight = io_workers
            executor: ThreadPoolExecutor | None = (
                ThreadPoolExecutor(max_workers=io_workers) if use_async_io else None
            )
            pending: list[tuple[int, float, str, float, Future[tuple[str | None, int]]]] = []

            def _drain_one_pending() -> None:
                p_idx, p_ang, p_out, p_draw_ms, p_fut = pending.pop(0)
                f_shm_path, f_shm_bytes = p_fut.result()
                p_entry: dict[str, Any] = {
                    "angle_deg": float(p_ang),
                    "output_path": p_out,
                    "render_ms": round(p_draw_ms, 3),
                }
                if shm_out and f_shm_path is not None:
                    p_entry["shm_path"] = f_shm_path
                    shm_paths.append(f_shm_path)
                    if p_idx == 0:
                        nonlocal first_shm_bytes
                        first_shm_bytes = f_shm_bytes
                outputs.append(p_entry)

            try:
                for idx, (ang, frame_out) in enumerate(zip(angle_list, target_paths)):
                    if executor is not None and len(pending) >= max_in_flight:
                        _drain_one_pending()
                    t_f0 = time.perf_counter()
                    cam_world = _orbit_camera_matrix(base_cam_world, orbit_target, ang)
                    view_mat = cam_world.inverted()

                    try:
                        off.draw_view3d(
                            scene,
                            vl,
                            v3d,
                            reg,
                            view_mat,
                            proj_mat,
                            do_color_management=do_cm,
                            draw_background=True,
                        )
                    except Exception:
                        _OFFSCREEN_CACHE.release()
                        off = _OFFSCREEN_CACHE.acquire(scene_ptr, in_w, in_h, off_fmt)
                        off.draw_view3d(
                            scene,
                            vl,
                            v3d,
                            reg,
                            view_mat,
                            proj_mat,
                            do_color_management=do_cm,
                            draw_background=True,
                        )

                    tex_buf = off.texture_color.read()
                    mv = memoryview(tex_buf)
                    if need_float:
                        pixels = np.frombuffer(mv, dtype=np.float32).reshape(in_h, in_w, 4).copy()
                    else:
                        pixels = np.frombuffer(mv, dtype=np.uint8).reshape(in_h, in_w, 4).copy()
                    del mv, tex_buf

                    if executor is not None:
                        draw_ms = (time.perf_counter() - t_f0) * 1000.0
                        fut = executor.submit(
                            _postprocess_frame_worker,
                            pixels,
                            frame_out,
                            use_metalfx,
                            metalfx_bin,
                            out_w,
                            out_h,
                            shm_out,
                            idx,
                        )
                        pending.append((idx, ang, frame_out, draw_ms, fut))
                    elif all_png_or_none:
                        f_shm_path, f_shm_bytes = _postprocess_frame_worker(
                            pixels=pixels,
                            frame_out_path=frame_out,
                            use_metalfx=use_metalfx,
                            metalfx_bin=metalfx_bin,
                            out_w=out_w,
                            out_h=out_h,
                            shm_out=shm_out,
                            frame_idx=idx,
                        )
                        frame_ms = (time.perf_counter() - t_f0) * 1000.0
                        entry: dict[str, Any] = {
                            "angle_deg": float(ang),
                            "output_path": frame_out,
                            "render_ms": round(frame_ms, 3),
                        }
                        if shm_out and f_shm_path is not None:
                            entry["shm_path"] = f_shm_path
                            shm_paths.append(f_shm_path)
                            if idx == 0:
                                first_shm_bytes = f_shm_bytes
                        outputs.append(entry)
                    else:
                        # Non-PNG image output (EXR/JPEG/TIFF): encode synchronously on main thread.
                        final_rgba = pixels
                        f_shm_path = None
                        f_shm_bytes = 0
                        temp_in_shm: str | None = None
                        temp_up_shm: str | None = None
                        try:
                            if use_metalfx and metalfx_bin is not None:
                                temp_in_shm = write_shm_frame(
                                    pixels, prefix=f"lookdev_in_{idx:04d}"
                                )["shm_path"]
                                temp_up_shm = _allocate_shm_output_path(f"lookdev_up_{idx:04d}")
                                _METALFX_CLIENT.upscale_spatial(
                                    bin_path=metalfx_bin,
                                    in_shm_path=temp_in_shm,
                                    out_shm_path=temp_up_shm,
                                    out_width=out_w,
                                    out_height=out_h,
                                    color_mode="hdr",
                                    flip_y=True,
                                )
                                meta, up_arr = read_shm_frame(temp_up_shm)
                                try:
                                    final_rgba = np.array(up_arr, dtype=np.float32, copy=True)
                                    if shm_out:
                                        f_shm_path = temp_up_shm
                                        f_shm_bytes = int(meta["shm_bytes"])
                                        temp_up_shm = None
                                finally:
                                    _close_mmap_view(up_arr)
                                    del up_arr
                            elif shm_out:
                                shm_info = write_shm_frame(
                                    final_rgba, prefix=f"lookdev_{idx:04d}"
                                )
                                f_shm_path = shm_info["shm_path"]
                                f_shm_bytes = int(shm_info["shm_bytes"])

                            if frame_out:
                                _save_rgba_via_blender(
                                    scene=scene,
                                    rgba_f32=final_rgba,
                                    abs_out=frame_out,
                                    is_linear=want_linear_hdr,
                                )
                        finally:
                            for tp in (temp_in_shm, temp_up_shm):
                                if tp and os.path.exists(tp):
                                    try:
                                        os.unlink(tp)
                                    except OSError:
                                        pass

                        frame_ms = (time.perf_counter() - t_f0) * 1000.0
                        entry = {
                            "angle_deg": float(ang),
                            "output_path": frame_out,
                            "render_ms": round(frame_ms, 3),
                        }
                        if shm_out and f_shm_path is not None:
                            entry["shm_path"] = f_shm_path
                            shm_paths.append(f_shm_path)
                            if idx == 0:
                                first_shm_bytes = f_shm_bytes
                        outputs.append(entry)

                while pending:
                    _drain_one_pending()
            finally:
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=False)
        else:
            # Fallback path when no SpaceView3D / GPU offscreen context is available.
            tmpdir = tempfile.mkdtemp(prefix="albedo_lookdev_")
            if len(angle_list) > 1 or abs(angle_list[0]) >= 1e-9:
                for c, _ in orig_constraint_mutes:
                    if c.type in _TRACK_CONSTRAINT_TYPES:
                        c.mute = True

            for idx, (ang, frame_out) in enumerate(zip(angle_list, target_paths)):
                t_f0 = time.perf_counter()
                cam_mutated = True
                cam.matrix_world = _orbit_camera_matrix(base_cam_world, orbit_target, ang)
                if len(scene.view_layers) > 0:
                    scene.view_layers[0].update()

                if use_metalfx and metalfx_bin is not None:
                    low_exr = os.path.join(tmpdir, f"low_{idx:04d}.exr")
                    scene.render.filepath = low_exr
                    scene.render.image_settings.file_format = "OPEN_EXR"
                    scene.render.image_settings.color_depth = "32"
                    scene.render.image_settings.color_mode = "RGBA"
                    bpy.ops.render.render(write_still=True, scene=scene.name)

                    low_rgba = load_image_rgba_f32(low_exr)
                    in_shm = write_shm_frame(low_rgba, prefix=f"lookdev_fb_in_{idx:04d}")[
                        "shm_path"
                    ]
                    up_shm = _allocate_shm_output_path(f"lookdev_fb_up_{idx:04d}")
                    try:
                        _METALFX_CLIENT.upscale_spatial(
                            bin_path=metalfx_bin,
                            in_shm_path=in_shm,
                            out_shm_path=up_shm,
                            out_width=out_w,
                            out_height=out_h,
                            color_mode="hdr",
                            flip_y=True,
                        )
                        meta, up_arr = read_shm_frame(up_shm)
                        try:
                            if frame_out:
                                _save_rgba_via_blender(
                                    scene=scene,
                                    rgba_f32=up_arr,
                                    abs_out=frame_out,
                                    is_linear=True,
                                )
                            f_shm_bytes = int(meta["shm_bytes"])
                        finally:
                            _close_mmap_view(up_arr)
                            del up_arr
                    finally:
                        if os.path.exists(in_shm):
                            try:
                                os.unlink(in_shm)
                            except OSError:
                                pass
                        if not shm_out and os.path.exists(up_shm):
                            try:
                                os.unlink(up_shm)
                            except OSError:
                                pass

                    frame_ms = (time.perf_counter() - t_f0) * 1000.0
                    entry = {
                        "angle_deg": float(ang),
                        "output_path": frame_out,
                        "render_ms": round(frame_ms, 3),
                    }
                    if shm_out:
                        entry["shm_path"] = up_shm
                        shm_paths.append(up_shm)
                        if idx == 0:
                            first_shm_bytes = f_shm_bytes
                    outputs.append(entry)
                else:
                    render_target = (
                        frame_out if frame_out else os.path.join(tmpdir, f"frame_{idx:04d}.png")
                    )
                    file_fmt, depth, color_mode = _infer_image_format(render_target)
                    scene.render.filepath = render_target
                    scene.render.image_settings.file_format = file_fmt
                    scene.render.image_settings.color_depth = depth
                    scene.render.image_settings.color_mode = color_mode
                    if file_fmt == "PNG" and hasattr(scene.render.image_settings, "compression"):
                        scene.render.image_settings.compression = 1
                    bpy.ops.render.render(write_still=True, scene=scene.name)

                    f_shm_path = None
                    f_shm_bytes = 0
                    if shm_out:
                        rgba = load_image_rgba_f32(render_target)
                        shm_info = write_shm_frame(rgba, prefix=f"lookdev_{idx:04d}")
                        f_shm_path = shm_info["shm_path"]
                        f_shm_bytes = int(shm_info["shm_bytes"])

                    frame_ms = (time.perf_counter() - t_f0) * 1000.0
                    entry = {
                        "angle_deg": float(ang),
                        "output_path": frame_out,
                        "render_ms": round(frame_ms, 3),
                    }
                    if shm_out and f_shm_path is not None:
                        entry["shm_path"] = f_shm_path
                        shm_paths.append(f_shm_path)
                        if idx == 0:
                            first_shm_bytes = f_shm_bytes
                    outputs.append(entry)

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        frame_count = len(outputs)
        avg_frame_ms = total_ms / float(frame_count) if frame_count > 0 else 0.0
        fps = (1000.0 / avg_frame_ms) if avg_frame_ms > 0.0 else 0.0

        result: dict[str, Any] = {
            "outputs": outputs,
            "output_path": outputs[0]["output_path"] if outputs else "",
            "res": [out_w, out_h],
            "samples": req_samples,
            "engine": engine_id,
            "frame_count": frame_count,
            "total_ms": round(total_ms, 3),
            "avg_frame_ms": round(avg_frame_ms, 3),
            "fps": round(fps, 2),
            "hair_lod_applied": bool(hair_lod_applied),
            "hair_curves_orig": int(hair_curves_orig),
            "hair_curves_proxy": int(hair_curves_proxy),
            "proxy_lookup_ms": round(proxy_lookup_ms, 3),
            "proxy_build_ms": round(proxy_build_ms, 3),
            "proxy_fast_hits": int(proxy_fast_hits),
        }
        if shm_out:
            result["shm_paths"] = shm_paths
            if frame_count == 1 and shm_paths:
                result["shm_path"] = shm_paths[0]
                result["shm_bytes"] = int(first_shm_bytes)
        return result

    finally:
        # Atomically restore every modified viewport, visibility, camera, EEVEE, and render property.
        # Pass 1: unlink and remove ALL temporary proxy objects before clearing shared Curves data.
        seen_proxy_curves: dict[int, bpy.types.Curves] = {}
        for proxy_obj, proxy_curves in active_hair_proxies:
            try:
                seen_proxy_curves[int(proxy_curves.as_pointer())] = proxy_curves
            except Exception:
                pass
            try:
                if proxy_obj.name in scene.collection.objects:
                    scene.collection.objects.unlink(proxy_obj)
            except Exception:
                pass
            try:
                bpy.data.objects.remove(proxy_obj, do_unlink=True)
            except Exception:
                pass

        # Pass 2: clear materials/surface once per distinct proxy Curves datablock.
        for proxy_curves in seen_proxy_curves.values():
            try:
                proxy_curves.materials.clear()
                if hasattr(proxy_curves, "surface"):
                    proxy_curves.surface = None
            except Exception:
                pass

        # Pass 3: enforce deferred LRU eviction & sweep any uncached zero-user Curves datablocks.
        _HAIR_LOD_CACHE.trim_unused()
        for ptr, proxy_curves in seen_proxy_curves.items():
            if not _HAIR_LOD_CACHE.contains_ptr(ptr):
                try:
                    proxy_curves.use_fake_user = False
                    if proxy_curves.users == 0:
                        bpy.data.hair_curves.remove(proxy_curves)
                except Exception:
                    pass

        if v3d_obj is not None and v3d_saved is not None:
            shading = v3d_obj.shading
            overlay = v3d_obj.overlay
            try:
                shading.type = v3d_saved["shading_type"]
            except Exception:
                pass
            for attr in (
                "use_scene_lights",
                "use_scene_world",
                "use_scene_lights_render",
                "use_scene_world_render",
                "show_object_outline",
                "use_dof",
            ):
                val = v3d_saved.get(attr)
                if val is not None and hasattr(shading, attr):
                    try:
                        setattr(shading, attr, val)
                    except Exception:
                        pass
            if v3d_saved.get("show_overlays") is not None and hasattr(overlay, "show_overlays"):
                try:
                    overlay.show_overlays = v3d_saved["show_overlays"]
                except Exception:
                    pass
            for attr in ("show_gizmo", "clip_start", "clip_end"):
                val = v3d_saved.get(attr)
                if val is not None and hasattr(v3d_obj, attr):
                    try:
                        setattr(v3d_obj, attr, val)
                    except Exception:
                        pass

        for obj, orig_hide in touched_hide_render.values():
            try:
                obj.hide_render = orig_hide
            except Exception:
                pass

        for obj, orig_hide in touched_hide_viewport.values():
            try:
                obj.hide_viewport = orig_hide
            except Exception:
                pass

        for constraint, orig_mute in orig_constraint_mutes:
            try:
                constraint.mute = orig_mute
            except Exception:
                pass
        if cam_mutated:
            cam.matrix_world = orig_cam_matrix_world

        scene.camera = orig_cam
        scene.render.resolution_x = orig_rx
        scene.render.resolution_y = orig_ry
        scene.render.resolution_percentage = orig_pct
        scene.render.use_border = orig_border
        scene.render.use_crop_to_border = orig_crop
        scene.render.filepath = orig_fp
        scene.render.image_settings.file_format = orig_fmt
        scene.render.image_settings.color_depth = orig_depth
        scene.render.image_settings.color_mode = orig_color_mode
        if orig_compression is not None and hasattr(scene.render.image_settings, "compression"):
            try:
                scene.render.image_settings.compression = orig_compression
            except Exception:
                pass
        scene.render.use_compositing = orig_use_comp
        scene.render.use_sequencer = orig_use_seq

        _restore_eevee(scene, eevee_saved)

        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)
