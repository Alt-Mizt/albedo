"""Perceptual P0 Turbo Render Engine: low-res Cycles MetalRT + 6 G-buffers + native Apple MetalFX."""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import bpy
import numpy as np

try:
    import OpenImageIO as _OIIO  # type: ignore[import-not-found]
except Exception:
    _OIIO = None

from . import selective_refine
from .shm import DTYPE_F32, HEADER_FMT, HEADER_SIZE, SHM_MAGIC, get_shm_dir, read_shm_frame, write_shm_frame
from .utils import (
    activate_scene,
    configure_cycles_metalrt,
    is_metalrt_active,
    load_image_rgba_f32,
    resolve_camera,
)

_METALFX_INFO_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_METALFX_RUNTIME_CAPS: dict[tuple[str, int, int], dict[str, bool]] = {}
_SESSION_TEMPORAL_STATE: dict[tuple[str, int, int, int, int], dict[str, Any]] = {}

_VALID_MODES = frozenset({"auto", "denoised", "spatial"})
_VALID_BACKENDS = frozenset({"auto", "external_metalfx", "inprocess_metalfx", "external", "inprocess"})
_VALID_COLOR_PIPELINES = frozenset({"blender_exact", "fast_agx"})
_FAST_AGX_EXTS = frozenset({".png", ".jpg", ".jpeg"})
_SKY_DEPTH_THRESHOLD = 1e9
_MIN_EXTERNAL_SCALE = 0.35
_NATIVE_METALFX_MAX_UPSCALE = 2.0
_TRUTHY_ENV = frozenset({"1", "true", "on", "yes", "auto", "denoised", "spatial"})
_FALSY_ENV = frozenset({"0", "false", "off", "no", "none"})


@contextlib.contextmanager
def _scoped_env(updates: dict[str, str | None]):
    """Temporarily set or unset environment variables and restore them atomically."""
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


def _validate_albedo01_shm(
    path: str,
    expected_w: int,
    expected_h: int,
    expected_channels: int = 4,
) -> dict[str, Any] | None:
    """Validate an ALBEDO01 float32 SHM file header, size, and dimensions."""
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
        if magic != SHM_MAGIC or dtype_code != DTYPE_F32:
            return None
        if (
            int(width) != int(expected_w)
            or int(height) != int(expected_h)
            or int(channels) != int(expected_channels)
        ):
            return None
        expected_len = int(width) * int(height) * int(channels) * 4
        if int(byte_len) != expected_len or file_size != HEADER_SIZE + expected_len:
            return None
        return {
            "shm_path": os.path.abspath(path),
            "shm_bytes": file_size,
            "width": int(width),
            "height": int(height),
            "channels": int(channels),
            "dtype": "f32",
            "byte_len": int(byte_len),
        }
    except OSError:
        return None


def _try_save_render_result(scene: bpy.types.Scene, target_path: str) -> bool:
    """Save Blender's in-memory 'Render Result' image to disk without re-rendering."""
    rr = bpy.data.images.get("Render Result")
    if rr is None:
        return False
    prev_sig = _file_stat_sig(target_path)
    try:
        rr.save_render(target_path, scene=scene)
    except Exception:
        return False
    return _was_file_written(target_path, prev_sig)


def _render_combined_direct_shm(
    scene: bpy.types.Scene,
    expected_w: int,
    expected_h: int,
    shm_prefix: str,
    fallback_exr_path: str,
    extra_env: dict[str, str | None] | None = None,
) -> tuple[str, int, float, float, bool]:
    """Render Cycles Combined pass directly via 0016 SHM, falling back to EXR only if unwritten.

    Returns (shm_path, shm_bytes, cycles_ms, extract_ms, shm_direct_used).
    """
    direct_shm_path = _allocate_shm_output_path(shm_prefix)
    owned_shm_paths: list[str] = [direct_shm_path]
    transferred_shm: str | None = None
    env_updates: dict[str, str | None] = {"CYCLES_ALBEDO_SHM_OUT": direct_shm_path}
    if extra_env:
        env_updates.update(extra_env)

    try:
        t_c0 = time.perf_counter()
        with _scoped_env(env_updates):
            bpy.ops.render.render(write_still=False, scene=scene.name)
        cycles_ms = (time.perf_counter() - t_c0) * 1000.0

        t_g0 = time.perf_counter()
        meta = _validate_albedo01_shm(direct_shm_path, expected_w=expected_w, expected_h=expected_h)
        if meta is not None:
            extract_ms = (time.perf_counter() - t_g0) * 1000.0
            transferred_shm = os.path.abspath(meta["shm_path"])
            return meta["shm_path"], int(meta["shm_bytes"]), cycles_ms, extract_ms, True

        # Fallback for stock Blender or tiled renders where patch 0016 did not publish SHM.
        try:
            if os.path.exists(direct_shm_path):
                os.unlink(direct_shm_path)
        except OSError:
            pass

        scene.render.filepath = fallback_exr_path
        _set_image_settings(
            scene,
            file_format="OPEN_EXR",
            color_depth="32",
            color_mode="RGBA",
            media_type="IMAGE",
            exr_codec="NONE",
        )
        if not _try_save_render_result(scene, fallback_exr_path):
            t_c1 = time.perf_counter()
            bpy.ops.render.render(write_still=True, scene=scene.name)
            cycles_ms += (time.perf_counter() - t_c1) * 1000.0

        try:
            low_rgba = _load_exr_rgba_f32_fast(fallback_exr_path)
        finally:
            try:
                if os.path.exists(fallback_exr_path):
                    os.unlink(fallback_exr_path)
            except OSError:
                pass
        shm_info = write_shm_frame(low_rgba, prefix=shm_prefix)
        out_path = str(shm_info["shm_path"])
        owned_shm_paths.append(out_path)
        extract_ms = (time.perf_counter() - t_g0) * 1000.0
        transferred_shm = os.path.abspath(out_path)
        return out_path, int(shm_info["shm_bytes"]), cycles_ms, extract_ms, False
    finally:
        for p in owned_shm_paths:
            if transferred_shm is not None and os.path.abspath(p) == transferred_shm:
                continue
            try:
                if p and os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass


def _detect_inprocess_metalfx_auto() -> bool:
    """Return True when environment signals patched Blender 0019 in-process MetalFX should run."""
    if sys.platform != "darwin":
        return False
    inproc_env = os.environ.get("ALBEDO_INPROCESS_METALFX", "").strip().lower()
    if inproc_env in _FALSY_ENV:
        return False
    if inproc_env in _TRUTHY_ENV:
        return True
    mfx_env = os.environ.get("CYCLES_ALBEDO_METALFX", "").strip().lower()
    if mfx_env in _TRUTHY_ENV:
        return True
    upscale_env = os.environ.get("CYCLES_ALBEDO_METALFX_UPSCALE", "").strip()
    if upscale_env:
        try:
            if float(upscale_env) > 1.0:
                return True
        except ValueError:
            pass
    return False


def _resolve_turbo_backend(
    backend: str,
    inprocess_metalfx: bool | None,
    mode_req: str,
    jitter_frames: int | None,
    session_history: bool,
) -> str:
    """Resolve requested backend ('auto', 'external_metalfx', 'inprocess_metalfx')."""
    norm = str(backend or "auto").strip().lower()
    if norm not in _VALID_BACKENDS:
        raise ValueError(
            f"Unsupported render.turbo backend '{backend}' "
            "(expected 'auto', 'external_metalfx', or 'inprocess_metalfx')"
        )
    if norm == "external":
        norm = "external_metalfx"
    elif norm == "inprocess":
        norm = "inprocess_metalfx"

    if inprocess_metalfx is False or norm == "external_metalfx":
        return "external_metalfx"
    if inprocess_metalfx is True or norm == "inprocess_metalfx":
        return "inprocess_metalfx" if sys.platform == "darwin" else "external_metalfx"

    # backend == "auto" and inprocess_metalfx is None:
    # Enable native 0019 fast-path automatically when patched Blender advertises 0019 support
    # and the request is single-frame (multi-frame jitter batches remain on external helper).
    if (
        _detect_inprocess_metalfx_auto()
        and mode_req in ("auto", "denoised", "spatial")
        and (jitter_frames is None or int(jitter_frames) <= 1)
    ):
        if not session_history:
            return "inprocess_metalfx"
        temp_env = os.environ.get("CYCLES_ALBEDO_METALFX_TEMPORAL", "").strip().lower()
        if temp_env in _TRUTHY_ENV:
            return "inprocess_metalfx"
    return "external_metalfx"


class _MetalFXServerClient:
    """Persistent `albedo-metalfx serve` client keeping MetalFX pipelines warm across frames."""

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

    def call(self, bin_path: str, payload: dict[str, Any]) -> dict[str, Any]:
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
                    raise RuntimeError(f"albedo-metalfx failed ({payload.get('cmd')}): {err_detail}")
                return parsed
            raise RuntimeError("albedo-metalfx serve retry exhausted")


_METALFX_SERVER = _MetalFXServerClient()
atexit.register(_METALFX_SERVER.close)

_OCIO_LUT_CACHE: dict[tuple[str, str, str, float, float], str] = {}
_OCIO_CONFIG_CACHE: Any = None


def _cleanup_ocio_luts() -> None:
    for path in list(_OCIO_LUT_CACHE.values()):
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass
    _OCIO_LUT_CACHE.clear()


atexit.register(_cleanup_ocio_luts)


def _get_ocio_lut_shm(scene: bpy.types.Scene) -> str | None:
    """Bake & cache a 33x33x33 GPU 3D LUT matching the scene's exact OCIO view/look/exposure."""
    global _OCIO_CONFIG_CACHE
    vs = scene.view_settings
    display = str(getattr(scene.display_settings, "display_device", "sRGB") or "sRGB")
    view = str(getattr(vs, "view_transform", "AgX") or "AgX")
    look = str(getattr(vs, "look", "None") or "None")
    exposure = round(float(getattr(vs, "exposure", 0.0)), 4)
    gamma = round(float(getattr(vs, "gamma", 1.0)), 4)
    key = (display, view, look, exposure, gamma)

    cached = _OCIO_LUT_CACHE.get(key)
    if cached and os.path.isfile(cached):
        return cached

    try:
        import PyOpenColorIO as ocio

        if _OCIO_CONFIG_CACHE is None:
            cfg_path = os.path.join(
                bpy.utils.resource_path("LOCAL"),
                "datafiles",
                "colormanagement",
                "config.ocio",
            )
            _OCIO_CONFIG_CACHE = (
                ocio.Config.CreateFromFile(cfg_path)
                if os.path.isfile(cfg_path)
                else ocio.GetCurrentConfig()
            )
        cfg = _OCIO_CONFIG_CACHE
        vt = ocio.DisplayViewTransform()
        vt.setSrc("Linear Rec.709")
        vt.setDisplay(display)
        vt.setView(view)
        lvt = ocio.LegacyViewingPipeline()
        lvt.setDisplayViewTransform(vt)
        lvt.setLooksOverrideEnabled(True)
        lvt.setLooksOverride("" if look == "None" else look)
        if abs(exposure) > 1e-6:
            ec = ocio.ExposureContrastTransform()
            ec.setStyle(ocio.EXPOSURE_CONTRAST_LINEAR)
            ec.setExposure(exposure)
            lvt.setLinearCC(ec)
        if abs(gamma - 1.0) > 1e-6 and gamma > 1e-4:
            gt = ocio.ExponentTransform([1.0 / gamma] * 4)
            lvt.setDisplayCC(gt)
        cpu = lvt.getProcessor(cfg, cfg.getCurrentContext()).getDefaultCPUProcessor()

        n = 33
        g = np.linspace(0.0, 1.0, n, dtype=np.float32)
        zz, yy, xx = np.meshgrid(g, g, g, indexing="ij")
        lin = np.power(2.0, np.stack([xx, yy, zz], axis=-1) * 16.5 - 10.0) * 0.18
        lin[0, 0, 0] = 0.0
        flat = np.ascontiguousarray(lin.reshape(-1, 3), dtype=np.float32)
        cpu.applyRGB(flat)
        lut_rgba = np.ones((n * n, n, 4), dtype=np.float32)
        lut_rgba[..., :3] = np.clip(flat, 0.0, 1.0).reshape(n * n, n, 3)

        lut_path = write_shm_frame(lut_rgba, prefix="turbo_ocio_lut")["shm_path"]
        _OCIO_LUT_CACHE[key] = lut_path
        return lut_path
    except Exception:
        return None


def clear_session_temporal_state(session_id: str | None = None) -> None:
    """Clear cached per-session temporal matrices (for one session_id or all)."""
    if session_id is None:
        _SESSION_TEMPORAL_STATE.clear()
        return
    sid = str(session_id)
    for key in [k for k in _SESSION_TEMPORAL_STATE if k[0] == sid]:
        _SESSION_TEMPORAL_STATE.pop(key, None)


def _bin_cache_key(bin_path: str) -> tuple[str, int, int] | None:
    try:
        st = os.stat(bin_path)
    except OSError:
        return None
    return (bin_path, int(st.st_mtime_ns), int(st.st_size))


def _get_runtime_caps(bin_path: str, mfx_info: dict[str, Any]) -> dict[str, bool]:
    """Return mutable runtime capability flags cached per (bin_path, mtime_ns, size)."""
    key = _bin_cache_key(bin_path)
    if key is None:
        return {"png_out": False, "analytical": False}
    caps = _METALFX_RUNTIME_CAPS.get(key)
    if caps is not None:
        return caps

    png_default = True
    for flag in ("png_out_supported", "fast_agx_supported", "agx_png_supported", "agx_supported"):
        if flag in mfx_info and isinstance(mfx_info[flag], bool):
            png_default = mfx_info[flag]
            break

    analytical_default = True
    for flag in ("analytical_motion_supported", "analytical_supported"):
        if flag in mfx_info and isinstance(mfx_info[flag], bool):
            analytical_default = mfx_info[flag]
            break

    caps = {"png_out": png_default, "analytical": analytical_default}
    _METALFX_RUNTIME_CAPS[key] = caps
    return caps


def _infer_image_format(output_path: str) -> tuple[str, str, str]:
    """Return (file_format, color_depth, color_mode) for an output image path."""
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".exr":
        return "OPEN_EXR", "32", "RGBA"
    if ext in (".jpg", ".jpeg"):
        return "JPEG", "8", "RGB"
    if ext in (".tif", ".tiff"):
        return "TIFF", "16", "RGBA"
    return "PNG", "8", "RGBA"


def _snapshot_image_settings(scene: bpy.types.Scene) -> dict[str, Any]:
    ims = scene.render.image_settings
    return {
        "media_type": getattr(ims, "media_type", None),
        "file_format": ims.file_format,
        "color_depth": ims.color_depth,
        "color_mode": ims.color_mode,
        "exr_codec": getattr(ims, "exr_codec", None),
        "use_exr_interleave": getattr(ims, "use_exr_interleave", None),
    }


def _set_image_settings(
    scene: bpy.types.Scene,
    file_format: str,
    color_depth: str,
    color_mode: str,
    media_type: str = "IMAGE",
    exr_codec: str | None = None,
    use_exr_interleave: bool | None = None,
) -> None:
    ims = scene.render.image_settings
    if hasattr(ims, "media_type"):
        try:
            ims.media_type = media_type
        except Exception:
            pass
    ims.file_format = file_format
    try:
        ims.color_depth = color_depth
    except Exception:
        pass
    try:
        ims.color_mode = color_mode
    except Exception:
        pass
    if exr_codec is not None and hasattr(ims, "exr_codec"):
        try:
            ims.exr_codec = exr_codec
        except Exception:
            pass
    if use_exr_interleave is not None and hasattr(ims, "use_exr_interleave"):
        try:
            ims.use_exr_interleave = bool(use_exr_interleave)
        except Exception:
            pass


def _restore_image_settings(scene: bpy.types.Scene, snap: dict[str, Any]) -> None:
    ims = scene.render.image_settings
    media_type = snap.get("media_type")
    if media_type is not None and hasattr(ims, "media_type"):
        try:
            ims.media_type = media_type
        except Exception:
            pass
    try:
        ims.file_format = snap["file_format"]
    except Exception:
        pass
    try:
        ims.color_depth = snap["color_depth"]
    except Exception:
        pass
    try:
        ims.color_mode = snap["color_mode"]
    except Exception:
        pass
    exr_codec = snap.get("exr_codec")
    if exr_codec is not None and hasattr(ims, "exr_codec"):
        try:
            ims.exr_codec = exr_codec
        except Exception:
            pass
    use_exr_interleave = snap.get("use_exr_interleave")
    if use_exr_interleave is not None and hasattr(ims, "use_exr_interleave"):
        try:
            ims.use_exr_interleave = bool(use_exr_interleave)
        except Exception:
            pass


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


def _query_metalfx_info(bin_path: str) -> dict[str, Any]:
    """Query and cache `albedo-metalfx info` JSON capabilities keyed by (path, mtime_ns, size)."""
    cache_key = _bin_cache_key(bin_path)
    if cache_key is None:
        return {
            "ok": False,
            "spatial_supported": False,
            "temporal_denoised_supported": False,
        }

    cached = _METALFX_INFO_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        proc = subprocess.run(
            [bin_path, "info"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode != 0:
            info: dict[str, Any] = {
                "ok": False,
                "spatial_supported": False,
                "temporal_denoised_supported": False,
                "error": (proc.stderr or proc.stdout).strip(),
            }
        else:
            parsed = json.loads(proc.stdout.strip())
            if isinstance(parsed, dict) and parsed.get("ok"):
                info = parsed
            else:
                info = {
                    "ok": False,
                    "spatial_supported": False,
                    "temporal_denoised_supported": False,
                }
    except Exception as exc:
        info = {
            "ok": False,
            "spatial_supported": False,
            "temporal_denoised_supported": False,
            "error": str(exc),
        }

    _METALFX_INFO_CACHE[cache_key] = info
    return info


def _resolve_turbo_mode(
    mode_req: str,
    metalfx_bin: str | None,
    mfx_info: dict[str, Any],
) -> str:
    """Resolve requested turbo mode to concrete backend based on MetalFX capabilities."""
    can_denoised = bool(
        metalfx_bin and mfx_info.get("ok") and mfx_info.get("temporal_denoised_supported")
    )
    can_spatial = bool(metalfx_bin and mfx_info.get("ok") and mfx_info.get("spatial_supported"))

    if mode_req in ("auto", "denoised"):
        if can_denoised:
            return "metalfx_denoised"
        if can_spatial:
            return "metalfx_spatial_oidn"
        return "cycles_fallback"
    return "metalfx_spatial_oidn" if can_spatial else "cycles_fallback"


def _resolve_color_pipeline(color_pipeline: str) -> str:
    val = str(color_pipeline or "blender_exact").strip().lower()
    if val not in _VALID_COLOR_PIPELINES:
        raise ValueError(
            f"Unsupported color_pipeline '{color_pipeline}' "
            "(expected 'blender_exact' or 'fast_agx')"
        )
    return val


def _compute_internal_res(out_w: int, out_h: int, scale: float) -> tuple[int, int]:
    clamped_scale = max(_MIN_EXTERNAL_SCALE, min(1.0, float(scale)))
    in_w = min(out_w, max(64, (int(round(out_w * clamped_scale)) // 2) * 2))
    in_h = min(out_h, max(64, (int(round(out_h * clamped_scale)) // 2) * 2))
    return in_w, in_h


def _halton(index: int, base: int) -> float:
    """Compute the 1-indexed Halton radical inverse sequence value in (0, 1)."""
    f = 1.0
    r = 0.0
    i = int(index)
    while i > 0:
        f /= float(base)
        r += f * float(i % base)
        i //= base
    return r


def _halton_jitter_pixels(frame_idx: int, total_frames: int) -> tuple[float, float]:
    """Return sub-pixel MetalFX (jitter_x, jitter_y) offsets in [-0.5, +0.5)."""
    if total_frames <= 1:
        return 0.0, 0.0
    jx = _halton(frame_idx + 1, 2) - 0.5
    jy = _halton(frame_idx + 1, 3) - 0.5
    return float(jx), float(jy)


def _camera_shift_reference_dim(cam_data: bpy.types.Camera, width: int, height: int) -> float:
    """Return Blender's pixel normalization denominator for Camera.shift_x / shift_y."""
    fit = getattr(cam_data, "sensor_fit", "AUTO")
    if fit == "HORIZONTAL":
        return float(width)
    if fit == "VERTICAL":
        return float(height)
    return float(max(width, height))


def _matrix_to_col_major_list(mat: Any) -> list[float]:
    """Flatten a 4x4 Blender mathutils.Matrix or NumPy ndarray to 16 column-major floats."""
    return [float(mat[r][c]) for c in range(4) for r in range(4)]


def _view_to_clip_metal_matrix(
    cam: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    width: int,
    height: int,
) -> np.ndarray:
    """Compute 4x4 projection matrix remapped from OpenGL [-1, 1] Z to Metal [0, 1] Z."""
    v2c_gl = cam.calc_matrix_camera(depsgraph, x=width, y=height)
    v2c = np.array(v2c_gl, dtype=np.float64)
    v2c[2, :] = 0.5 * (v2c[2, :] + v2c[3, :])
    return v2c


def _view_to_clip_metal_col_major(
    cam: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    width: int,
    height: int,
) -> list[float]:
    """Compute camera projection matrix remapped from OpenGL [-1, 1] Z to Metal [0, 1] Z."""
    return _matrix_to_col_major_list(_view_to_clip_metal_matrix(cam, depsgraph, width, height))


def _compute_camera_matrices_metal(
    cam: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (world_to_view_f64, view_to_clip_metal_f64, view_proj_f64, cam_world_rot_f32)."""
    ev_cam = cam.evaluated_get(depsgraph)
    mw = ev_cam.matrix_world
    w2v = np.array(mw.inverted(), dtype=np.float64)
    v2c = _view_to_clip_metal_matrix(cam, depsgraph, width, height)
    vp = v2c @ w2v
    cam_world_rot = np.array(mw.to_quaternion().to_matrix(), dtype=np.float32)
    return w2v, v2c, vp, cam_world_rot


def _safe_invert_mat4(mat: np.ndarray) -> np.ndarray | None:
    try:
        inv = np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(inv)):
        return None
    return inv


def _cycles_depth_to_ndc(
    z_depth: np.ndarray,
    clip_start: float,
    clip_end: float,
    is_ortho: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Cycles linear view-space depth (H, W) to Metal [0, 1] NDC depth (H, W, 1) f32.

    Returns (ndc_z_hw1, valid_mask_hw). Background / sky maps to 1.0 (depth_reversed=False).
    """
    n = max(float(clip_start), 1e-6)
    f = max(float(clip_end), n + 1e-4)
    valid = np.isfinite(z_depth) & (z_depth > 0.0) & (z_depth < _SKY_DEPTH_THRESHOLD)

    ndc = np.ones(z_depth.shape, dtype=np.float32)
    if np.any(valid):
        zv = np.clip(z_depth[valid].astype(np.float64, copy=False), n, f)
        if is_ortho:
            z_ndc = (zv - n) / (f - n)
        else:
            z_ndc = (f * (zv - n)) / (zv * (f - n))
        max_geom_ndc = float(np.nextafter(np.float32(1.0), np.float32(0.0)))
        ndc[valid] = np.clip(z_ndc, 0.0, max_geom_ndc).astype(np.float32)

    return ndc[:, :, np.newaxis], valid


def _denoising_normal_to_world_rgba(
    denoising_normal: np.ndarray,
    cam_world_rot: np.ndarray,
    valid_mask: np.ndarray,
    out_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Convert Blender 5.2 Cycles Denoising Normal (view-space, -Z) to unit world-space RGBA f32."""
    h, w = denoising_normal.shape[:2]
    dn = np.nan_to_num(denoising_normal[..., :3], nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=True
    )
    dn[..., 2] *= -1.0
    world_n = dn @ cam_world_rot.T
    norms = np.linalg.norm(world_n, axis=-1, keepdims=True)
    has_normal = (norms > 1e-6) & valid_mask[:, :, np.newaxis]
    unit_n = np.where(has_normal, world_n / np.maximum(norms, 1e-6), 0.0).astype(np.float32)
    out = out_buf if (out_buf is not None and out_buf.shape == (h, w, 4)) else np.zeros((h, w, 4), dtype=np.float32)
    out[..., :3] = unit_n
    out[..., 3] = 0.0
    return out


def _world_normal_to_rgba(
    world_normal: np.ndarray,
    valid_mask: np.ndarray,
    out_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize a world-space normal pass into unit world-space RGBA f32."""
    h, w = world_normal.shape[:2]
    wn = np.nan_to_num(world_normal[..., :3], nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    norms = np.linalg.norm(wn, axis=-1, keepdims=True)
    has_normal = (norms > 1e-6) & valid_mask[:, :, np.newaxis]
    unit_n = np.where(has_normal, wn / np.maximum(norms, 1e-6), 0.0).astype(np.float32)
    out = out_buf if (out_buf is not None and out_buf.shape == (h, w, 4)) else np.zeros((h, w, 4), dtype=np.float32)
    out[..., :3] = unit_n
    out[..., 3] = 0.0
    return out


def _allocate_shm_output_path(prefix: str) -> str:
    """Reserve a unique ALBEDO01 SHM output path inside the per-user SHM directory."""
    shm_dir = get_shm_dir()
    token = secrets.token_hex(6)
    return os.path.join(shm_dir, f"{prefix}_{os.getpid()}_{token}.shm")


def _close_mmap_view(arr: np.ndarray | None) -> None:
    """Release an mmap backing object from read_shm_frame if present."""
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


def _file_stat_sig(path: str) -> tuple[int, int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (int(st.st_ino), int(st.st_mtime_ns), int(st.st_size))


def _was_file_written(path: str, prev_sig: tuple[int, int, int] | None) -> bool:
    post_sig = _file_stat_sig(path)
    if post_sig is None or post_sig[2] <= 0:
        return False
    return post_sig != prev_sig


def _load_exr_rgba_f32_fast(path: str) -> np.ndarray:
    """Load an EXR into bottom-up (H, W, 4) f32 using OpenImageIO when available."""
    if _OIIO is not None:
        inp = _OIIO.ImageInput.open(path)
        if inp is not None:
            try:
                arr = inp.read_image("float")
            finally:
                inp.close()
            if arr is not None:
                a = np.asarray(arr, dtype=np.float32)
                if a.ndim == 2:
                    a = a[:, :, np.newaxis]
                a = a[::-1]
                h, w, c = a.shape
                if c == 4:
                    return np.ascontiguousarray(a, dtype=np.float32)
                out = np.empty((h, w, 4), dtype=np.float32)
                if c == 3:
                    out[..., :3] = a
                    out[..., 3] = 1.0
                else:
                    out[..., :3] = a[..., :1]
                    out[..., 3] = 1.0
                return out
    return load_image_rgba_f32(path)


def _reorder_oiio_channels(arr: np.ndarray, channel_names: tuple[str, ...]) -> np.ndarray:
    """Ensure multi-channel OpenImageIO subimage arrays follow R,G,B[,A] or X,Y,Z order."""
    if arr.ndim != 3 or arr.shape[-1] <= 1:
        return arr
    suffixes = [ch.rsplit(".", 1)[-1].upper() for ch in channel_names]
    if suffixes[:4] == ["R", "G", "B", "A"] or suffixes[:3] == ["R", "G", "B"]:
        return arr
    if len(suffixes) == 4 and set(suffixes) == set("XYZW"):
        return arr[..., [suffixes.index(channel) for channel in "XYZW"]]
    if suffixes[:3] == ["X", "Y", "Z"]:
        return arr
    for target in (("R", "G", "B", "A"), ("R", "G", "B"), ("X", "Y", "Z")):
        if all(t in suffixes for t in target):
            idxs = [suffixes.index(t) for t in target]
            return arr[..., idxs]
    return arr


def _read_multilayer_exr_passes(
    exr_path: str,
    view_layer_name: str,
    wanted_passes: frozenset[str],
) -> dict[str, np.ndarray]:
    """Read selected passes from a Blender OPEN_EXR_MULTILAYER file via OpenImageIO."""
    assert _OIIO is not None
    inp = _OIIO.ImageInput.open(exr_path)
    if inp is None:
        raise RuntimeError(f"OpenImageIO failed to open multilayer EXR: {exr_path}")

    prefix = f"{view_layer_name}."
    passes: dict[str, np.ndarray] = {}
    try:
        sub = 0
        while inp.seek_subimage(sub, 0):
            spec = inp.spec()
            ch_names = tuple(spec.channelnames)
            if ch_names:
                ch0 = ch_names[0]
                rest = ch0[len(prefix):] if ch0.startswith(prefix) else ch0
                pass_name = rest.rsplit(".", 1)[0] if "." in rest else rest
                if pass_name in wanted_passes and pass_name not in passes:
                    raw = inp.read_image("float")
                    if raw is not None:
                        arr = np.asarray(raw, dtype=np.float32)
                        if arr.ndim == 2:
                            arr = arr[:, :, np.newaxis]
                        arr = _reorder_oiio_channels(arr, ch_names)
                        # OpenEXR is top-down; flip vertically to bottom-up ALBEDO01 convention.
                        passes[pass_name] = arr[::-1]
            sub += 1
    finally:
        inp.close()
    return passes


def _save_linear_rgba_via_blender(
    scene: bpy.types.Scene,
    rgba_f32: np.ndarray,
    abs_out: str,
) -> None:
    """Encode linear RGBA f32 (H, W, 4) through Blender's exact active View Transform (AgX)."""
    h, w = int(rgba_f32.shape[0]), int(rgba_f32.shape[1])
    file_fmt, depth, color_mode = _infer_image_format(abs_out)

    saved_ims = _snapshot_image_settings(scene)
    _set_image_settings(scene, file_fmt, depth, color_mode, media_type="IMAGE")

    flat = np.ascontiguousarray(rgba_f32, dtype=np.float32).ravel()
    tmp_img = bpy.data.images.new(
        name="_albedo_turbo_encode",
        width=w,
        height=h,
        alpha=True,
        float_buffer=True,
    )
    try:
        for cs_name in ("Linear Rec.709", "Linear", "Raw"):
            try:
                tmp_img.colorspace_settings.name = cs_name
                break
            except Exception:
                continue
        tmp_img.pixels.foreach_set(flat)
        tmp_img.save_render(abs_out, scene=scene)
    finally:
        bpy.data.images.remove(tmp_img)
        _restore_image_settings(scene, saved_ims)


def _configure_cycles_curves(scene: bpy.types.Scene, curve_shape: str) -> None:
    if hasattr(scene, "cycles_curves"):
        shape_val = str(curve_shape or "RIBBONS").upper()
        if shape_val in ("RIBBONS", "THICK"):
            scene.cycles_curves.shape = shape_val


def _enable_cycles_oidn(scene: bpy.types.Scene, metalrt: bool) -> None:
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


class _DenoisedGBufferPipeline:
    """Reusable single-setup Cycles 6-G-buffer capture pipeline for denoised MetalFX.

    Uses direct Cycles OPEN_EXR_MULTILAYER (exr_codec=NONE) + OpenImageIO when available
    to eliminate compositor and bpy.data.images overhead; falls back to a single
    persistent CompositorNodeOutputFile setup if OpenImageIO is unavailable.
    """

    _WANTED_PASSES = frozenset(
        {
            "Combined",
            "Image",
            "Depth",
            "Denoising Depth",
            "Denoising Albedo",
            "Diffuse Color",
            "Denoising Specular Albedo",
            "Glossy Color",
            "Denoising Normal",
            "Normal",
            "Denoising Roughness",
        }
    )

    def __init__(
        self,
        scene: bpy.types.Scene,
        view_layer: bpy.types.ViewLayer,
        width: int,
        height: int,
        tmpdir: str,
    ) -> None:
        self.scene = scene
        self.vl = view_layer
        self.width = int(width)
        self.height = int(height)
        self.tmpdir = tmpdir
        self.use_direct_ml = _OIIO is not None
        self.temp_comp_ng: bpy.types.NodeTree | None = None
        self._fo: Any = None
        self._wired: dict[str, str | None] = {}
        self.capture_motion = False
        self.motion: np.ndarray | None = None
        self.valid_mask: np.ndarray | None = None
        self._original_vector: bool | None = None
        self._orig_vl_use: list[tuple[bpy.types.ViewLayer, bool]] = []

        # Reusable output buffers to avoid per-frame allocations across sequences.
        self._diff_rgba = np.empty((self.height, self.width, 4), dtype=np.float32)
        self._spec_rgba = np.empty((self.height, self.width, 4), dtype=np.float32)
        self._norm_rgba = np.zeros((self.height, self.width, 4), dtype=np.float32)

    def setup(self) -> None:
        """Configure Cycles passes and capture sink ONCE outside the frame loop."""
        sc = self.scene
        vl = self.vl

        # Keep extra view layers inactive while capturing this view layer.
        if len(sc.view_layers) > 1:
            for other_vl in sc.view_layers:
                self._orig_vl_use.append((other_vl, bool(other_vl.use)))
                other_vl.use = other_vl == vl

        has_denoise_passes = hasattr(vl, "cycles") and hasattr(vl.cycles, "denoising_store_passes")
        if has_denoise_passes:
            vl.cycles.denoising_store_passes = True
        vl.use_pass_diffuse_color = not (self.use_direct_ml and has_denoise_passes)
        vl.use_pass_glossy_color = True
        vl.use_pass_z = True
        if self.capture_motion:
            self._original_vector = bool(vl.use_pass_vector)
            vl.use_pass_vector = True
        if not has_denoise_passes:
            vl.use_pass_normal = True
        vl.update()

        if self.use_direct_ml:
            sc.compositing_node_group = None
            sc.render.use_compositing = False
            sc.render.use_file_extension = False
            _set_image_settings(
                sc,
                file_format="OPEN_EXR_MULTILAYER",
                color_depth="32",
                color_mode="RGBA",
                media_type="MULTI_LAYER_IMAGE",
                exr_codec="NONE",
                use_exr_interleave=False,
            )
            return

        # Fallback: single persistent Blender 5.2 CompositorNodeTree extracting all passes.
        temp_comp_ng = bpy.data.node_groups.new("_albedo_turbo_gbuf", "CompositorNodeTree")
        self.temp_comp_ng = temp_comp_ng
        sc.compositing_node_group = temp_comp_ng
        sc.render.use_compositing = True

        rl = temp_comp_ng.nodes.new("CompositorNodeRLayers")
        rl.scene = sc
        rl.layer = vl.name

        if "Denoising Normal" not in rl.outputs:
            vl.use_pass_normal = True
            vl.update()

        fo = temp_comp_ng.nodes.new("CompositorNodeOutputFile")
        fo.file_name = ""
        fo.format.media_type = "IMAGE"
        fo.format.file_format = "OPEN_EXR"
        fo.format.color_depth = "32"
        if hasattr(fo.format, "exr_codec"):
            try:
                fo.format.exr_codec = "NONE"
            except Exception:
                pass
        self._fo = fo

        def _wire_pass(slot_name: str, candidate_outputs: tuple[str, ...]) -> str | None:
            for out_name in candidate_outputs:
                if out_name in rl.outputs:
                    fo.file_output_items.new("RGBA", slot_name)
                    temp_comp_ng.links.new(rl.outputs[out_name], fo.inputs[slot_name])
                    return out_name
            return None

        wired_color = _wire_pass("color", ("Image", "Noisy Image"))
        if wired_color is None:
            raise RuntimeError("RenderLayers missing 'Image' output for render.turbo")

        self._wired = {
            "color": wired_color,
            "diff_albedo": _wire_pass("diff_albedo", ("Denoising Albedo", "Diffuse Color")),
            "dspec_albedo": _wire_pass("dspec_albedo", ("Denoising Specular Albedo",)),
            "gloss_col": _wire_pass("gloss_col", ("Glossy Color",)),
            "normal": _wire_pass("normal", ("Denoising Normal", "Normal")),
            "roughness": _wire_pass("roughness", ("Denoising Roughness",)),
            "depth": _wire_pass("depth", ("Depth", "Denoising Depth")),
        }

        if self.capture_motion:
            self._wired["motion"] = _wire_pass("motion", ("Vector",))

    def cleanup(self) -> None:
        self.motion = None
        self.valid_mask = None
        if self._original_vector is not None:
            self.vl.use_pass_vector = self._original_vector
            self._original_vector = None
        for other_vl, was_used in self._orig_vl_use:
            try:
                other_vl.use = was_used
            except Exception:
                pass
        self._orig_vl_use.clear()
        if self.temp_comp_ng is not None:
            try:
                bpy.data.node_groups.remove(self.temp_comp_ng)
            except Exception:
                pass
            self.temp_comp_ng = None

    def render_and_write_shm(
        self,
        frame_tag: str,
        seed: int,
        cam_world_rot: np.ndarray,
        clip_start: float,
        clip_end: float,
        is_ortho: bool,
    ) -> tuple[dict[str, str], float, float]:
        """Render one Cycles frame and export its 6 G-buffers to ALBEDO01 SHM files."""
        sc = self.scene
        sc.cycles.seed = int(seed)
        h, w = self.height, self.width
        self.motion = None

        if self.use_direct_ml:
            exr_path = os.path.join(self.tmpdir, f"ml_{frame_tag}.exr")
            sc.render.filepath = exr_path
            t_c0 = time.perf_counter()
            bpy.ops.render.render(write_still=True, scene=sc.name)
            cycles_ms = (time.perf_counter() - t_c0) * 1000.0

            t_g0 = time.perf_counter()
            try:
                wanted = self._WANTED_PASSES
                if self.capture_motion:
                    wanted = wanted.union({"Vector"})
                passes = _read_multilayer_exr_passes(exr_path, self.vl.name, wanted)
                if self.capture_motion:
                    self.motion = passes.get("Vector")
            finally:
                try:
                    if os.path.exists(exr_path):
                        os.unlink(exr_path)
                except OSError:
                    pass

            raw_color = passes.get("Combined")
            if raw_color is None:
                raw_color = passes.get("Image")
            if raw_color is None:
                raise RuntimeError("Multilayer EXR missing Combined/Image pass for render.turbo")

            if raw_color.shape[-1] == 4:
                color_rgba = np.nan_to_num(raw_color, nan=0.0, posinf=65504.0, neginf=0.0)
            else:
                color_rgba = np.empty((h, w, 4), dtype=np.float32)
                color_rgba[..., :3] = np.nan_to_num(
                    raw_color[..., :3], nan=0.0, posinf=65504.0, neginf=0.0
                )
                color_rgba[..., 3] = 1.0

            raw_depth = passes.get("Depth")
            if raw_depth is None:
                raw_depth = passes.get("Denoising Depth")
            z_raw = (
                raw_depth[..., 0]
                if raw_depth is not None
                else np.full((h, w), _SKY_DEPTH_THRESHOLD, dtype=np.float32)
            )

            diff_src = passes.get("Denoising Albedo")
            if diff_src is None:
                diff_src = passes.get("Diffuse Color")
            dspec_src = passes.get("Denoising Specular Albedo")
            gloss_src = passes.get("Glossy Color")
            dn_src = passes.get("Denoising Normal")
            wn_src = passes.get("Normal") if dn_src is None else None
            rough_src = passes.get("Denoising Roughness")
        else:
            frame_dir = os.path.join(self.tmpdir, f"frame_{frame_tag}")
            os.makedirs(frame_dir, exist_ok=True)
            self._fo.directory = frame_dir
            sc.render.filepath = os.path.join(frame_dir, "unused.exr")

            t_c0 = time.perf_counter()
            bpy.ops.render.render(write_still=False, scene=sc.name)
            cycles_ms = (time.perf_counter() - t_c0) * 1000.0

            t_g0 = time.perf_counter()
            color_rgba = np.nan_to_num(
                load_image_rgba_f32(os.path.join(frame_dir, "color.exr")),
                nan=0.0,
                posinf=65504.0,
                neginf=0.0,
            )
            z_raw = (
                load_image_rgba_f32(os.path.join(frame_dir, "depth.exr"))[..., 0]
                if self._wired.get("depth") is not None
                else np.full((h, w), _SKY_DEPTH_THRESHOLD, dtype=np.float32)
            )
            diff_src = (
                load_image_rgba_f32(os.path.join(frame_dir, "diff_albedo.exr"))
                if self._wired.get("diff_albedo") is not None
                else None
            )
            dspec_src = (
                load_image_rgba_f32(os.path.join(frame_dir, "dspec_albedo.exr"))
                if self._wired.get("dspec_albedo") is not None
                else None
            )
            gloss_src = (
                load_image_rgba_f32(os.path.join(frame_dir, "gloss_col.exr"))
                if self._wired.get("gloss_col") is not None
                else None
            )
            dn_src = (
                load_image_rgba_f32(os.path.join(frame_dir, "normal.exr"))
                if self._wired.get("normal") == "Denoising Normal"
                else None
            )
            wn_src = (
                load_image_rgba_f32(os.path.join(frame_dir, "normal.exr"))
                if self._wired.get("normal") == "Normal"
                else None
            )
            rough_src = (
                load_image_rgba_f32(os.path.join(frame_dir, "roughness.exr"))
                if self._wired.get("roughness") is not None
                else None
            )
            if self.capture_motion and self._wired.get("motion") is not None:
                self.motion = load_image_rgba_f32(os.path.join(frame_dir, "motion.exr"))
            shutil.rmtree(frame_dir, ignore_errors=True)

        ndc_z, valid_mask = _cycles_depth_to_ndc(z_raw, clip_start, clip_end, is_ortho)
        self.valid_mask = valid_mask

        diff_rgba = self._diff_rgba
        if diff_src is not None:
            diff_rgba[..., :3] = np.clip(
                np.nan_to_num(diff_src[..., :3], nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            diff_rgba[..., 3] = 1.0
        else:
            diff_rgba[..., :3] = 0.5
            diff_rgba[..., 3] = 1.0

        spec_rgb = np.zeros((h, w, 3), dtype=np.float32)
        if dspec_src is not None:
            np.maximum(
                spec_rgb,
                np.clip(
                    np.nan_to_num(dspec_src[..., :3], nan=0.0, posinf=1.0, neginf=0.0),
                    0.0,
                    1.0,
                ),
                out=spec_rgb,
            )
        if gloss_src is not None:
            np.maximum(
                spec_rgb,
                np.clip(
                    np.nan_to_num(gloss_src[..., :3], nan=0.0, posinf=1.0, neginf=0.0),
                    0.0,
                    1.0,
                ),
                out=spec_rgb,
            )
        spec_rgba = self._spec_rgba
        spec_rgba[..., :3] = spec_rgb
        spec_rgba[..., 3] = 1.0

        if dn_src is not None:
            norm_rgba = _denoising_normal_to_world_rgba(
                dn_src, cam_world_rot, valid_mask, out_buf=self._norm_rgba
            )
        elif wn_src is not None:
            norm_rgba = _world_normal_to_rgba(wn_src, valid_mask, out_buf=self._norm_rgba)
        else:
            norm_rgba = self._norm_rgba
            norm_rgba.fill(0.0)

        if rough_src is not None:
            r_raw = rough_src[..., :1] if rough_src.ndim == 3 else rough_src[:, :, np.newaxis]
            r_clean = np.nan_to_num(r_raw, nan=0.5, posinf=1.0, neginf=0.04)
            rough_hw1 = np.where(
                valid_mask[:, :, np.newaxis],
                np.clip(r_clean, 0.04, 1.0),
                1.0,
            ).astype(np.float32)
        else:
            diff_lum = np.mean(diff_rgba[..., :3], axis=-1, keepdims=True)
            spec_lum = np.mean(spec_rgb, axis=-1, keepdims=True)
            ratio = spec_lum / np.maximum(diff_lum + spec_lum, 1e-4)
            rough_est = np.clip(1.0 - 0.85 * ratio, 0.05, 1.0)
            rough_hw1 = np.where(valid_mask[:, :, np.newaxis], rough_est, 1.0).astype(np.float32)

        shm_paths: dict[str, str] = {}
        try:
            shm_paths["color"] = write_shm_frame(color_rgba, prefix=f"turbo_col_{frame_tag}")["shm_path"]
            shm_paths["depth"] = write_shm_frame(ndc_z, prefix=f"turbo_dep_{frame_tag}")["shm_path"]
            shm_paths["diffuse_albedo"] = write_shm_frame(diff_rgba, prefix=f"turbo_dif_{frame_tag}")["shm_path"]
            shm_paths["specular_albedo"] = write_shm_frame(spec_rgba, prefix=f"turbo_spc_{frame_tag}")["shm_path"]
            shm_paths["normal"] = write_shm_frame(norm_rgba, prefix=f"turbo_nrm_{frame_tag}")["shm_path"]
            shm_paths["roughness"] = write_shm_frame(rough_hw1, prefix=f"turbo_rgh_{frame_tag}")["shm_path"]
        except Exception:
            for partial_path in shm_paths.values():
                try:
                    if os.path.exists(partial_path):
                        os.unlink(partial_path)
                except OSError:
                    pass
            raise
        gbuffer_ms = (time.perf_counter() - t_g0) * 1000.0
        return shm_paths, cycles_ms, gbuffer_ms


def _should_try_fast_agx(
    color_pipeline_req: str,
    abs_out: str,
    metalfx_bin: str,
    mfx_info: dict[str, Any],
) -> bool:
    if color_pipeline_req != "fast_agx" or not abs_out:
        return False
    ext = os.path.splitext(abs_out)[1].lower()
    if ext not in _FAST_AGX_EXTS:
        return False
    caps = _get_runtime_caps(metalfx_bin, mfx_info)
    return bool(caps.get("png_out", True))


def _split_metalfx_and_encode_ms(
    resp: dict[str, Any],
    wall_call_ms: float,
) -> tuple[float, float]:
    """Extract GPU AgX/ImageIO encode_ms if reported by albedo-metalfx serve."""
    for key in ("png_ms", "encode_ms", "tonemap_ms"):
        val = resp.get(key)
        if isinstance(val, (int, float)) and np.isfinite(val) and float(val) >= 0.0:
            enc = float(val)
            return max(0.001, wall_call_ms - enc), enc
    return max(0.001, wall_call_ms), 0.0


def _invoke_metalfx_spatial(
    scene: bpy.types.Scene,
    metalfx_bin: str,
    mfx_info: dict[str, Any],
    in_shm_path: str,
    out_w: int,
    out_h: int,
    abs_out: str,
    shm_out: bool,
    color_pipeline_req: str,
) -> tuple[str, str | None, int, float, float]:
    """Run MetalFX spatial upscaling with optional fast_agx GPU PNG write + exact fallback.

    Returns (effective_color_pipeline, out_shm_path, shm_bytes, metalfx_ms, encode_ms).
    """
    caps = _get_runtime_caps(metalfx_bin, mfx_info)
    try_fast_agx = _should_try_fast_agx(color_pipeline_req, abs_out, metalfx_bin, mfx_info)

    base_req: dict[str, Any] = {
        "cmd": "spatial",
        "in": in_shm_path,
        "out_width": out_w,
        "out_height": out_h,
        "color_mode": "hdr",
        "flip_y": True,
    }

    out_shm_path: str | None = None
    shm_bytes = 0
    owned_shm_paths: list[str] = []
    transferred_shm: str | None = None

    try:
        if try_fast_agx:
            prev_sig = _file_stat_sig(abs_out)
            req = dict(base_req)
            req["png_out"] = abs_out
            req["agx"] = True
            lut_path = _get_ocio_lut_shm(scene)
            if lut_path:
                req["lut_path"] = lut_path
            if shm_out:
                out_shm_path = _allocate_shm_output_path("turbo_sp_out")
                owned_shm_paths.append(out_shm_path)
                req["out"] = out_shm_path

            try:
                t_m0 = time.perf_counter()
                resp = _METALFX_SERVER.call(metalfx_bin, req)
                wall_ms = (time.perf_counter() - t_m0) * 1000.0
                if _was_file_written(abs_out, prev_sig):
                    caps["png_out"] = True
                    mfx_ms, enc_ms = _split_metalfx_and_encode_ms(resp, wall_ms)
                    if shm_out and out_shm_path is not None and os.path.exists(out_shm_path):
                        shm_bytes = int(os.path.getsize(out_shm_path))
                        transferred_shm = os.path.abspath(out_shm_path)
                    return "fast_agx", out_shm_path, shm_bytes, mfx_ms, enc_ms

                # Binary succeeded but ignored png_out (older build with shm_out=True).
                caps["png_out"] = False
                if out_shm_path is not None and os.path.exists(out_shm_path):
                    t_e0 = time.perf_counter()
                    meta, out_arr = read_shm_frame(out_shm_path)
                    try:
                        shm_bytes = int(meta["shm_bytes"])
                        _save_linear_rgba_via_blender(scene, out_arr, abs_out)
                    finally:
                        _close_mmap_view(out_arr)
                        del out_arr
                    enc_ms = (time.perf_counter() - t_e0) * 1000.0
                    transferred_shm = os.path.abspath(out_shm_path)
                    return "blender_exact", out_shm_path, shm_bytes, wall_ms, enc_ms
            except RuntimeError:
                caps["png_out"] = False
                if out_shm_path is not None and os.path.exists(out_shm_path):
                    try:
                        os.unlink(out_shm_path)
                    except OSError:
                        pass
                out_shm_path = None

        # Fallback / blender_exact path: write SHM output and encode via Blender's exact AgX view transform.
        out_shm_path = _allocate_shm_output_path("turbo_sp_out")
        owned_shm_paths.append(out_shm_path)
        req = dict(base_req)
        req["out"] = out_shm_path
        t_m0 = time.perf_counter()
        _METALFX_SERVER.call(metalfx_bin, req)
        mfx_ms = (time.perf_counter() - t_m0) * 1000.0

        t_e0 = time.perf_counter()
        meta, out_arr = read_shm_frame(out_shm_path)
        try:
            shm_bytes = int(meta["shm_bytes"])
            if abs_out:
                _save_linear_rgba_via_blender(scene, out_arr, abs_out)
        finally:
            _close_mmap_view(out_arr)
            del out_arr
        enc_ms = (time.perf_counter() - t_e0) * 1000.0
        effective_cp = "blender_exact" if abs_out else color_pipeline_req
        transferred_shm = os.path.abspath(out_shm_path)
        return effective_cp, out_shm_path, shm_bytes, mfx_ms, enc_ms
    finally:
        for p in owned_shm_paths:
            if transferred_shm is not None and os.path.abspath(p) == transferred_shm:
                continue
            try:
                if p and os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass


def _strip_analytical_motion_fields(manifest_payload: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(manifest_payload)
    for k in ("motion_mode", "prev_view_proj", "curr_inv_view_proj"):
        cleaned.pop(k, None)
    new_frames = []
    for f in cleaned.get("frames", []):
        fc = dict(f)
        for k in ("motion_mode", "prev_view_proj", "curr_inv_view_proj"):
            fc.pop(k, None)
        new_frames.append(fc)
    cleaned["frames"] = new_frames
    return cleaned


def _write_manifest_file(manifest_path: str, payload: dict[str, Any]) -> None:
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))


def _invoke_metalfx_denoised(
    scene: bpy.types.Scene,
    metalfx_bin: str,
    mfx_info: dict[str, Any],
    manifest_path: str,
    manifest_payload: dict[str, Any],
    abs_out: str,
    shm_out: bool,
    color_pipeline_req: str,
    session_id: str | None = None,
    history_out: dict[str, Any] | None = None,
) -> tuple[str, str | None, int, float, float]:
    """Run MetalFX temporal denoised scaler with fast_agx + analytical motion graceful fallbacks.

    Returns (effective_color_pipeline, out_shm_path, shm_bytes, metalfx_ms, encode_ms).
    """
    caps = _get_runtime_caps(metalfx_bin, mfx_info)

    active_manifest = manifest_payload
    has_analytical = (
        active_manifest.get("motion_mode") == "analytical"
        or any(f.get("motion_mode") == "analytical" for f in active_manifest.get("frames", []))
    )
    if has_analytical and not caps.get("analytical", True):
        active_manifest = _strip_analytical_motion_fields(active_manifest)
        has_analytical = False

    _write_manifest_file(manifest_path, active_manifest)

    try_fast_agx = _should_try_fast_agx(color_pipeline_req, abs_out, metalfx_bin, mfx_info)

    def _call_with_analytical_fallback(req: dict[str, Any]) -> tuple[dict[str, Any], float]:
        nonlocal active_manifest, has_analytical
        t0 = time.perf_counter()
        try:
            resp = _METALFX_SERVER.call(metalfx_bin, req)
            if history_out is not None:
                history_out["history_preserved"] = resp.get("history_preserved")
                if "disocclusion_ratio" in resp:
                    history_out["disocclusion_ratio"] = resp.get("disocclusion_ratio")
            return resp, (time.perf_counter() - t0) * 1000.0
        except RuntimeError as exc:
            err_l = str(exc).lower()
            if has_analytical and any(
                tok in err_l
                for tok in ("analytical", "motion_mode", "prev_view_proj", "curr_inv_view_proj")
            ):
                caps["analytical"] = False
                active_manifest = _strip_analytical_motion_fields(active_manifest)
                has_analytical = False
                _write_manifest_file(manifest_path, active_manifest)
                t1 = time.perf_counter()
                resp = _METALFX_SERVER.call(metalfx_bin, req)
                if history_out is not None:
                    history_out["history_preserved"] = resp.get("history_preserved")
                    if "disocclusion_ratio" in resp:
                        history_out["disocclusion_ratio"] = resp.get("disocclusion_ratio")
                return resp, (time.perf_counter() - t1) * 1000.0
            raise

    base_req: dict[str, Any] = {
        "cmd": "denoised",
        "manifest": manifest_path,
    }
    if session_id:
        base_req["session_id"] = session_id

    out_shm_path: str | None = None
    shm_bytes = 0
    owned_shm_paths: list[str] = []
    transferred_shm: str | None = None

    try:
        if try_fast_agx:
            prev_sig = _file_stat_sig(abs_out)
            req = dict(base_req)
            req["png_out"] = abs_out
            req["agx"] = True
            lut_path = _get_ocio_lut_shm(scene)
            if lut_path:
                req["lut_path"] = lut_path
            if shm_out:
                out_shm_path = _allocate_shm_output_path("turbo_dn_out")
                owned_shm_paths.append(out_shm_path)
                req["out"] = out_shm_path

            try:
                resp, wall_ms = _call_with_analytical_fallback(req)
                if _was_file_written(abs_out, prev_sig):
                    caps["png_out"] = True
                    mfx_ms, enc_ms = _split_metalfx_and_encode_ms(resp, wall_ms)
                    if shm_out and out_shm_path is not None and os.path.exists(out_shm_path):
                        shm_bytes = int(os.path.getsize(out_shm_path))
                        transferred_shm = os.path.abspath(out_shm_path)
                    return "fast_agx", out_shm_path, shm_bytes, mfx_ms, enc_ms

                # Older binary ignored png_out but wrote SHM output.
                caps["png_out"] = False
                if out_shm_path is not None and os.path.exists(out_shm_path):
                    t_e0 = time.perf_counter()
                    meta, out_arr = read_shm_frame(out_shm_path)
                    try:
                        shm_bytes = int(meta["shm_bytes"])
                        _save_linear_rgba_via_blender(scene, out_arr, abs_out)
                    finally:
                        _close_mmap_view(out_arr)
                        del out_arr
                    enc_ms = (time.perf_counter() - t_e0) * 1000.0
                    transferred_shm = os.path.abspath(out_shm_path)
                    return "blender_exact", out_shm_path, shm_bytes, wall_ms, enc_ms
            except RuntimeError:
                caps["png_out"] = False
                if out_shm_path is not None and os.path.exists(out_shm_path):
                    try:
                        os.unlink(out_shm_path)
                    except OSError:
                        pass
                out_shm_path = None

        # Fallback / blender_exact path.
        out_shm_path = _allocate_shm_output_path("turbo_dn_out")
        owned_shm_paths.append(out_shm_path)
        req = dict(base_req)
        req["out"] = out_shm_path
        _, mfx_ms = _call_with_analytical_fallback(req)

        t_e0 = time.perf_counter()
        meta, out_arr = read_shm_frame(out_shm_path)
        try:
            shm_bytes = int(meta["shm_bytes"])
            if abs_out:
                _save_linear_rgba_via_blender(scene, out_arr, abs_out)
        finally:
            _close_mmap_view(out_arr)
            del out_arr
        enc_ms = (time.perf_counter() - t_e0) * 1000.0
        effective_cp = "blender_exact" if abs_out else color_pipeline_req
        transferred_shm = os.path.abspath(out_shm_path)
        return effective_cp, out_shm_path, shm_bytes, mfx_ms, enc_ms
    finally:
        for p in owned_shm_paths:
            if transferred_shm is not None and os.path.abspath(p) == transferred_shm:
                continue
            try:
                if p and os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass


def render_turbo(
    scene: bpy.types.Scene,
    camera: str | None = None,
    res: list[int] | tuple[int, int] = (1280, 960),
    samples: int = 16,
    scale: float = 0.5,
    mode: str = "auto",
    jitter_frames: int | None = None,
    output_path: str = "",
    shm_out: bool = False,
    curve_shape: str = "RIBBONS",
    color_pipeline: str = "blender_exact",
    session_history: bool = False,
    reset_history: bool | None = None,
    session_id: str | None = None,
    backend: str = "auto",
    inprocess_metalfx: bool | None = None,
    upscale_factor: float | None = None,
    shm_direct: bool = False,
    subframes: int | None = None,
    refine_fraction: float | None = None,
    refine_samples: int | None = None,
    native_edge: bool | None = None,
) -> dict[str, Any]:
    """Render `scene` with low-res Cycles MetalRT + 6 G-buffers + native Apple MetalFX."""
    shm_out = bool(shm_out or shm_direct)
    if not output_path and not shm_out:
        raise ValueError("render.turbo requires a non-empty 'output_path' (or shm_out=True)")

    if not isinstance(res, (list, tuple)) or len(res) != 2:
        raise ValueError("render.turbo 'res' must be a 2-element [W, H] list")
    out_w, out_h = int(res[0]), int(res[1])
    if out_w < 64 or out_h < 64:
        raise ValueError(f"render.turbo requires res >= [64, 64], got [{out_w}, {out_h}]")

    mode_req = str(mode or "auto").strip().lower()
    if mode_req not in _VALID_MODES:
        raise ValueError(
            f"Unsupported render.turbo mode '{mode}' (expected 'auto', 'denoised', or 'spatial')"
        )

    color_pipeline_req = _resolve_color_pipeline(color_pipeline)
    req_samples = max(1, int(samples))
    eff_subframes: int | None = None
    if subframes is not None:
        eff_subframes = max(1, min(8, int(subframes)))
    eff_refine_fraction: float | None = None
    if refine_fraction is not None:
        rf_val = float(refine_fraction)
        if rf_val > 0.0:
            eff_refine_fraction = max(0.05, min(0.60, rf_val))
    eff_refine_samples: int = (
        max(1, int(refine_samples))
        if refine_samples is not None
        else max(32, req_samples)
    )
    if upscale_factor is not None:
        ext_upscale = max(1.0, min(_NATIVE_METALFX_MAX_UPSCALE, float(upscale_factor)))
        ext_scale = max(_MIN_EXTERNAL_SCALE, min(1.0, 1.0 / ext_upscale))
    else:
        ext_scale = max(_MIN_EXTERNAL_SCALE, min(1.0, float(scale)))
        ext_upscale = max(1.0, min(round(1.0 / _MIN_EXTERNAL_SCALE, 4), round(1.0 / ext_scale, 4)))
    in_w, in_h = _compute_internal_res(out_w, out_h, ext_scale)
    eff_upscale = ext_upscale

    t_total0 = time.perf_counter()
    depsgraph = activate_scene(scene)
    cam = resolve_camera(scene, camera)
    if cam is None:
        raise ValueError("render.turbo requires a camera in the scene")

    abs_out = ""
    if output_path:
        abs_out = os.path.abspath(output_path)
        parent = os.path.dirname(abs_out)
        if parent:
            os.makedirs(parent, exist_ok=True)

    # Probe native MetalFX capabilities and select execution path.
    metalfx_bin = _find_metalfx_binary()
    mfx_info = _query_metalfx_info(metalfx_bin) if metalfx_bin else {}
    selected_mode = _resolve_turbo_mode(mode_req, metalfx_bin, mfx_info)
    selected_backend = _resolve_turbo_backend(
        backend=backend,
        inprocess_metalfx=inprocess_metalfx,
        mode_req=mode_req,
        jitter_frames=jitter_frames,
        session_history=bool(session_history),
    )

    use_session_hist = bool(session_history) and (
        selected_mode == "metalfx_denoised" or selected_backend == "inprocess_metalfx"
    )
    sid = str(session_id) if session_id else f"scene:{scene.name}"

    if selected_backend == "inprocess_metalfx":
        n_jitter = 1
        per_frame_spp = req_samples
        executed_samples = req_samples
        eff_upscale = max(1.0, min(_NATIVE_METALFX_MAX_UPSCALE, float(ext_upscale)))
        eff_in_w, eff_in_h = _compute_internal_res(out_w, out_h, 1.0 / eff_upscale)
    elif selected_mode == "metalfx_denoised":
        if jitter_frames is None:
            n_jitter = 1 if use_session_hist else (2 if req_samples >= 4 else 1)
        else:
            n_jitter = max(1, min(8, int(jitter_frames)))
        per_frame_spp = max(2, req_samples // n_jitter) if n_jitter > 1 else req_samples
        executed_samples = per_frame_spp * n_jitter
        eff_in_w, eff_in_h = in_w, in_h
    elif selected_mode == "metalfx_spatial_oidn":
        n_jitter = 1
        per_frame_spp = req_samples
        executed_samples = req_samples
        eff_in_w, eff_in_h = in_w, in_h
    else:
        n_jitter = 1
        per_frame_spp = req_samples
        executed_samples = req_samples
        eff_in_w, eff_in_h = out_w, out_h

    vl = scene.view_layers[0]

    # Snapshot ALL mutable Blender scene / view-layer / camera / compositor state for atomic restore.
    # Deliberately keep scene.render.use_persistent_data = True warm across calls.
    orig_engine = scene.render.engine
    orig_cam = scene.camera
    orig_rx = scene.render.resolution_x
    orig_ry = scene.render.resolution_y
    orig_pct = scene.render.resolution_percentage
    orig_border = scene.render.use_border
    orig_crop = scene.render.use_crop_to_border
    orig_fp = scene.render.filepath
    orig_use_ext = bool(scene.render.use_file_extension)
    orig_ims = _snapshot_image_settings(scene)
    orig_use_comp = scene.render.use_compositing
    orig_comp_ng = scene.compositing_node_group

    orig_samples = scene.cycles.samples
    orig_seed = scene.cycles.seed
    orig_adaptive = scene.cycles.use_adaptive_sampling
    orig_denoise = scene.cycles.use_denoising
    orig_denoiser = getattr(scene.cycles, "denoiser", None)
    orig_denoise_gpu = getattr(scene.cycles, "denoising_use_gpu", None)
    orig_denoise_qual = getattr(scene.cycles, "denoising_quality", None)
    orig_denoise_passes = getattr(scene.cycles, "denoising_input_passes", None)
    orig_vl_use_denoise = (
        getattr(vl.cycles, "use_denoising", None) if hasattr(vl, "cycles") else None
    )
    orig_curve_shape = getattr(scene.cycles_curves, "shape", None) if hasattr(scene, "cycles_curves") else None

    orig_shift_x = float(cam.data.shift_x)
    orig_shift_y = float(cam.data.shift_y)

    orig_store_denoise_passes = bool(vl.cycles.denoising_store_passes)
    orig_pass_diff_col = bool(vl.use_pass_diffuse_color)
    orig_pass_gloss_col = bool(vl.use_pass_glossy_color)
    orig_pass_z = bool(vl.use_pass_z)
    orig_pass_normal = bool(vl.use_pass_normal)
    orig_pass_vector = bool(vl.use_pass_vector)

    tmpdir = tempfile.mkdtemp(prefix="albedo_turbo_")
    gbuf_pipe: _DenoisedGBufferPipeline | None = None
    owned_shm_paths: list[str] = []
    out_shm_path: str | None = None
    transferred_shm: str | None = None

    cycles_ms = 0.0
    gbuffer_ms = 0.0
    metalfx_ms: float | None = 0.0
    encode_ms = 0.0
    effective_color_pipeline = "blender_exact"
    backend_used = "cycles_fallback"
    shm_direct_used = False
    inprocess_completed = False
    inprocess_requested = bool(selected_backend == "inprocess_metalfx")
    selective_refine_telemetry: dict[str, Any] | None = None

    try:
        metalrt = configure_cycles_metalrt(scene)
        _configure_cycles_curves(scene, curve_shape)
        scene.camera = cam
        scene.render.resolution_percentage = 100
        scene.render.use_border = False
        scene.render.use_crop_to_border = False
        scene.cycles.use_adaptive_sampling = False

        shm_bytes = 0

        # Native in-process 0019/0024 half-res MetalFX fast-path:
        # Cycles traces at (1/upscale_factor), reconstructs 1.0x natively inside Metal on GPU
        # with zero CPU G-buffer round-trips, and publishes final 1.0x frame via 0016 SHM.
        if selected_backend == "inprocess_metalfx" and metalrt:
            direct_inproc_shm = _allocate_shm_output_path("turbo_inproc_out")
            owned_shm_paths.append(direct_inproc_shm)
            scene.render.resolution_x = out_w
            scene.render.resolution_y = out_h
            scene.cycles.samples = req_samples
            scene.update_tag()
            _enable_cycles_oidn(scene, metalrt)
            if hasattr(scene.cycles, "denoising_input_passes"):
                try:
                    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
                except Exception:
                    pass
            if hasattr(vl, "cycles") and hasattr(vl.cycles, "use_denoising"):
                try:
                    vl.cycles.use_denoising = True
                except Exception:
                    pass
            scene.compositing_node_group = None
            scene.render.use_compositing = False
            scene.render.use_file_extension = False

            mfx_env_mode = (
                "spatial"
                if mode_req == "spatial"
                else ("denoised" if mode_req == "denoised" else "1")
            )
            use_inproc_subframes = eff_subframes is not None and eff_subframes >= 2
            inproc_env: dict[str, str | None] = {
                "CYCLES_ALBEDO_METALFX": mfx_env_mode,
                "CYCLES_ALBEDO_METALFX_UPSCALE": f"{eff_upscale:.4g}",
                "CYCLES_ALBEDO_METALFX_TEMPORAL": (
                    "1" if (use_session_hist or use_inproc_subframes) else "0"
                ),
                "CYCLES_ALBEDO_METALFX_RESET": "1" if bool(reset_history) else None,
                "CYCLES_ALBEDO_SHM_OUT": direct_inproc_shm,
            }
            if eff_subframes is not None:
                inproc_env["CYCLES_ALBEDO_METALFX_SUBFRAMES"] = str(eff_subframes)
            if native_edge is not None:
                inproc_env["ALBEDO_NATIVE_PRIMARY_EDGE"] = "1" if bool(native_edge) else "0"

            t_c0 = time.perf_counter()
            with _scoped_env(inproc_env):
                bpy.ops.render.render(write_still=False, scene=scene.name)
            inproc_cycles_ms = (time.perf_counter() - t_c0) * 1000.0

            meta = _validate_albedo01_shm(direct_inproc_shm, expected_w=out_w, expected_h=out_h)
            if meta is not None:
                cycles_ms = inproc_cycles_ms
                gbuffer_ms = 0.0
                # In-process MetalFX GPU time is folded directly into cycles_ms;
                # never fabricate a fake non-zero metalfx_ms.
                metalfx_ms = None
                shm_direct_used = True
                backend_used = "inprocess_metalfx"
                selected_mode = (
                    "metalfx_spatial_oidn" if mode_req == "spatial" else "metalfx_denoised"
                )
                inprocess_completed = True

                if eff_refine_fraction is not None:
                    _m, base_mmap = read_shm_frame(direct_inproc_shm)
                    try:
                        base_rgba = np.array(base_mmap, dtype=np.float32, copy=True)
                    finally:
                        _close_mmap_view(base_mmap)
                        del base_mmap

                    refine_env: dict[str, str | None] = {
                        "CYCLES_ALBEDO_METALFX_SUBFRAMES": "1",
                        "CYCLES_ALBEDO_METALFX_UPSCALE": "1.0",
                        "CYCLES_ALBEDO_METALFX_TEMPORAL": "0",
                        "CYCLES_ALBEDO_METALFX_RESET": "1",
                        "CYCLES_ALBEDO_SHM_OUT": None,
                    }
                    if "ALBEDO_METALFX_SUBFRAMES" in os.environ:
                        refine_env["ALBEDO_METALFX_SUBFRAMES"] = "1"
                    with _scoped_env(refine_env):
                        refined_rgba, selective_refine_telemetry = (
                            selective_refine.run_selective_native_refinement(
                                scene=scene,
                                base_rgba=base_rgba,
                                output_w=out_w,
                                output_h=out_h,
                                refine_fraction=eff_refine_fraction,
                                refine_samples=eff_refine_samples,
                                denoiser="metalfx_1x",
                            )
                        )
                    if abs_out:
                        t_e0 = time.perf_counter()
                        _save_linear_rgba_via_blender(scene, refined_rgba, abs_out)
                        encode_ms = (time.perf_counter() - t_e0) * 1000.0
                        effective_color_pipeline = "blender_exact"
                    else:
                        effective_color_pipeline = color_pipeline_req

                    if shm_out:
                        ref_shm_info = write_shm_frame(refined_rgba, prefix="turbo_inproc_refined")
                        out_shm_path = str(ref_shm_info["shm_path"])
                        owned_shm_paths.append(out_shm_path)
                        shm_bytes = int(ref_shm_info["shm_bytes"])
                else:
                    if abs_out:
                        t_e0 = time.perf_counter()
                        file_fmt, depth, color_mode = _infer_image_format(abs_out)
                        saved_ims = _snapshot_image_settings(scene)
                        try:
                            _set_image_settings(scene, file_fmt, depth, color_mode, media_type="IMAGE")
                            saved_direct = _try_save_render_result(scene, abs_out)
                        finally:
                            _restore_image_settings(scene, saved_ims)
                        if not saved_direct:
                            _m, out_arr = read_shm_frame(direct_inproc_shm)
                            try:
                                _save_linear_rgba_via_blender(scene, out_arr, abs_out)
                            finally:
                                _close_mmap_view(out_arr)
                                del out_arr
                        encode_ms = (time.perf_counter() - t_e0) * 1000.0
                        effective_color_pipeline = "blender_exact"
                    else:
                        effective_color_pipeline = color_pipeline_req

                    if shm_out:
                        out_shm_path = meta["shm_path"]
                        shm_bytes = int(meta["shm_bytes"])
            else:
                # Patched 0016/0019 did not publish SHM (e.g. stock Blender); unlink partial file,
                # restore denoising overrides, and fall back cleanly to external albedo-metalfx.
                try:
                    if os.path.exists(direct_inproc_shm):
                        os.unlink(direct_inproc_shm)
                except OSError:
                    pass
                if orig_vl_use_denoise is not None and hasattr(vl, "cycles") and hasattr(vl.cycles, "use_denoising"):
                    try:
                        vl.cycles.use_denoising = orig_vl_use_denoise
                    except Exception:
                        pass
                if orig_denoise_passes is not None and hasattr(scene.cycles, "denoising_input_passes"):
                    try:
                        scene.cycles.denoising_input_passes = orig_denoise_passes
                    except Exception:
                        pass
                eff_upscale = ext_upscale
                # Re-resolve jitter/sample split for external fallback path.
                if selected_mode == "metalfx_denoised":
                    if jitter_frames is None:
                        n_jitter = 1 if use_session_hist else (2 if req_samples >= 4 else 1)
                    else:
                        n_jitter = max(1, min(8, int(jitter_frames)))
                    per_frame_spp = max(2, req_samples // n_jitter) if n_jitter > 1 else req_samples
                    executed_samples = per_frame_spp * n_jitter
                    eff_in_w, eff_in_h = in_w, in_h
                elif selected_mode == "metalfx_spatial_oidn":
                    n_jitter = 1
                    per_frame_spp = req_samples
                    executed_samples = req_samples
                    eff_in_w, eff_in_h = in_w, in_h
                else:
                    n_jitter = 1
                    per_frame_spp = req_samples
                    executed_samples = req_samples
                    eff_in_w, eff_in_h = out_w, out_h

        if inprocess_completed:
            pass
        elif selected_mode == "cycles_fallback":
            backend_used = "cycles_fallback"
            scene.render.resolution_x = out_w
            scene.render.resolution_y = out_h
            scene.cycles.samples = per_frame_spp
            _enable_cycles_oidn(scene, metalrt)

            render_target = abs_out if abs_out else os.path.join(tmpdir, "fallback.exr")
            file_fmt, depth, color_mode = _infer_image_format(render_target)
            scene.render.filepath = render_target
            _set_image_settings(scene, file_fmt, depth, color_mode, media_type="IMAGE")
            effective_color_pipeline = "blender_exact"

            if shm_out:
                direct_fb_shm = _allocate_shm_output_path("turbo_fallback")
                owned_shm_paths.append(direct_fb_shm)
                write_still_flag = bool(abs_out)
                t_c0 = time.perf_counter()
                with _scoped_env({"CYCLES_ALBEDO_SHM_OUT": direct_fb_shm}):
                    bpy.ops.render.render(write_still=write_still_flag, scene=scene.name)
                cycles_ms = (time.perf_counter() - t_c0) * 1000.0

                t_e0 = time.perf_counter()
                meta = _validate_albedo01_shm(direct_fb_shm, expected_w=out_w, expected_h=out_h)
                if meta is not None:
                    out_shm_path = meta["shm_path"]
                    shm_bytes = int(meta["shm_bytes"])
                    shm_direct_used = True
                else:
                    try:
                        if os.path.exists(direct_fb_shm):
                            os.unlink(direct_fb_shm)
                    except OSError:
                        pass
                    if not write_still_flag:
                        if not _try_save_render_result(scene, render_target):
                            t_c1 = time.perf_counter()
                            bpy.ops.render.render(write_still=True, scene=scene.name)
                            cycles_ms += (time.perf_counter() - t_c1) * 1000.0
                    rgba = load_image_rgba_f32(render_target)
                    shm_info = write_shm_frame(rgba, prefix="turbo_fallback")
                    out_shm_path = shm_info["shm_path"]
                    owned_shm_paths.append(out_shm_path)
                    shm_bytes = int(shm_info["shm_bytes"])
                encode_ms = (time.perf_counter() - t_e0) * 1000.0
            else:
                t_c0 = time.perf_counter()
                bpy.ops.render.render(write_still=True, scene=scene.name)
                cycles_ms = (time.perf_counter() - t_c0) * 1000.0

        elif selected_mode == "metalfx_spatial_oidn":
            assert metalfx_bin is not None
            backend_used = "external_metalfx"
            scene.render.resolution_x = eff_in_w
            scene.render.resolution_y = eff_in_h
            scene.cycles.samples = per_frame_spp
            _enable_cycles_oidn(scene, metalrt)
            scene.compositing_node_group = None
            scene.render.use_compositing = False
            scene.render.use_file_extension = False

            low_exr = os.path.join(tmpdir, "spatial_in.exr")
            in_shm_path, _in_shm_bytes, cycles_ms, gbuffer_ms, shm_direct_used = (
                _render_combined_direct_shm(
                    scene=scene,
                    expected_w=eff_in_w,
                    expected_h=eff_in_h,
                    shm_prefix="turbo_sp_in",
                    fallback_exr_path=low_exr,
                )
            )
            owned_shm_paths.append(in_shm_path)

            effective_color_pipeline, out_shm_path, shm_bytes, metalfx_ms, encode_ms = (
                _invoke_metalfx_spatial(
                    scene=scene,
                    metalfx_bin=metalfx_bin,
                    mfx_info=mfx_info,
                    in_shm_path=in_shm_path,
                    out_w=out_w,
                    out_h=out_h,
                    abs_out="" if eff_refine_fraction is not None else abs_out,
                    shm_out=True if eff_refine_fraction is not None else shm_out,
                    color_pipeline_req=(
                        "blender_exact" if eff_refine_fraction is not None else color_pipeline_req
                    ),
                )
            )
            if out_shm_path is not None:
                owned_shm_paths.append(out_shm_path)

            if eff_refine_fraction is not None and out_shm_path is not None:
                _m, base_mmap = read_shm_frame(out_shm_path)
                try:
                    base_rgba = np.array(base_mmap, dtype=np.float32, copy=True)
                finally:
                    _close_mmap_view(base_mmap)
                    del base_mmap

                refine_env_sp: dict[str, str | None] = {
                    "CYCLES_ALBEDO_METALFX_SUBFRAMES": "1",
                    "CYCLES_ALBEDO_METALFX_UPSCALE": "1.0",
                    "CYCLES_ALBEDO_METALFX_TEMPORAL": "0",
                    "CYCLES_ALBEDO_METALFX_RESET": "1",
                    "CYCLES_ALBEDO_SHM_OUT": None,
                }
                if "ALBEDO_METALFX_SUBFRAMES" in os.environ:
                    refine_env_sp["ALBEDO_METALFX_SUBFRAMES"] = "1"
                with _scoped_env(refine_env_sp):
                    refined_rgba, selective_refine_telemetry = (
                        selective_refine.run_selective_native_refinement(
                            scene=scene,
                            base_rgba=base_rgba,
                            output_w=out_w,
                            output_h=out_h,
                            refine_fraction=eff_refine_fraction,
                            refine_samples=eff_refine_samples,
                            denoiser="metalfx_1x" if metalrt else "oidn",
                        )
                    )
                if abs_out:
                    t_e0 = time.perf_counter()
                    _save_linear_rgba_via_blender(scene, refined_rgba, abs_out)
                    encode_ms += (time.perf_counter() - t_e0) * 1000.0
                    effective_color_pipeline = "blender_exact"
                if shm_out:
                    ref_shm_info = write_shm_frame(refined_rgba, prefix="turbo_sp_refined")
                    out_shm_path = str(ref_shm_info["shm_path"])
                    owned_shm_paths.append(out_shm_path)
                    shm_bytes = int(ref_shm_info["shm_bytes"])
                else:
                    out_shm_path = None
                    shm_bytes = 0

        else:
            # Mode: metalfx_denoised (Apple MTLFXTemporalDenoisedScaler + 6 Cycles G-buffers)
            assert metalfx_bin is not None
            backend_used = "external_metalfx"
            scene.render.resolution_x = eff_in_w
            scene.render.resolution_y = eff_in_h
            scene.cycles.samples = per_frame_spp
            scene.cycles.use_denoising = False

            gbuf_pipe = _DenoisedGBufferPipeline(scene, vl, eff_in_w, eff_in_h, tmpdir)
            gbuf_pipe.setup()

            # Compute unjittered camera transforms for analytical motion & world-space normals.
            cam.data.shift_x = orig_shift_x
            cam.data.shift_y = orig_shift_y
            depsgraph.update()
            w2v_mat, _v2c_unjit, curr_vp_unjit, cam_world_rot = _compute_camera_matrices_metal(
                cam, depsgraph, eff_in_w, eff_in_h
            )
            world_to_view_cm = _matrix_to_col_major_list(w2v_mat)
            clip_start = float(cam.data.clip_start)
            clip_end = float(cam.data.clip_end)
            is_ortho = str(getattr(cam.data, "type", "PERSP")).upper() == "ORTHO"
            shift_ref = _camera_shift_reference_dim(cam.data, eff_in_w, eff_in_h)

            # Resolve persistent session temporal state.
            state_key = (sid, eff_in_w, eff_in_h, out_w, out_h)
            prev_entry = _SESSION_TEMPORAL_STATE.get(state_key) if use_session_hist else None
            prev_vp: np.ndarray | None = (
                prev_entry["view_proj"] if (prev_entry is not None) else None
            )
            if not use_session_hist:
                first_reset_history = True
            elif reset_history is True:
                first_reset_history = True
            elif reset_history is False:
                first_reset_history = prev_vp is None
            else:
                first_reset_history = prev_vp is None

            curr_inv_vp = _safe_invert_mat4(curr_vp_unjit)
            use_analytical_f0 = (
                use_session_hist
                and (not first_reset_history)
                and (prev_vp is not None)
                and (curr_inv_vp is not None)
            )
            prev_vp_cm = _matrix_to_col_major_list(prev_vp) if (use_analytical_f0 and prev_vp is not None) else None
            curr_vp_cm = _matrix_to_col_major_list(curr_vp_unjit)
            curr_inv_vp_cm = (
                _matrix_to_col_major_list(curr_inv_vp) if curr_inv_vp is not None else None
            )

            t_g0 = time.perf_counter()
            motion_zeros = np.zeros((eff_in_h, eff_in_w, 2), dtype=np.float32)
            motion_shm_path = write_shm_frame(motion_zeros, prefix="turbo_mot")["shm_path"]
            owned_shm_paths.append(motion_shm_path)
            gbuffer_ms += (time.perf_counter() - t_g0) * 1000.0

            manifest_frames: list[dict[str, Any]] = []
            base_seed = int(orig_seed)
            hist_frame_idx = (
                0
                if first_reset_history
                else int(prev_entry.get("frame_index", 0) + 1) if prev_entry is not None else 0
            )

            for frame_idx in range(n_jitter):
                if n_jitter > 1:
                    jitter_x, jitter_y = _halton_jitter_pixels(frame_idx, n_jitter)
                elif use_session_hist and hist_frame_idx > 0:
                    jitter_x, jitter_y = _halton_jitter_pixels(hist_frame_idx % 8, 8)
                else:
                    jitter_x, jitter_y = 0.0, 0.0

                # Sub-pixel Halton camera shift (sign-verified for Blender bottom-up -> Metal top-down).
                cam.data.shift_x = orig_shift_x - (jitter_x / shift_ref)
                cam.data.shift_y = orig_shift_y + (jitter_y / shift_ref)
                depsgraph.update()
                view_to_clip_cm = _view_to_clip_metal_col_major(cam, depsgraph, eff_in_w, eff_in_h)

                shm_paths, f_cycles_ms, f_gbuf_ms = gbuf_pipe.render_and_write_shm(
                    frame_tag=str(frame_idx),
                    seed=base_seed + (hist_frame_idx + frame_idx) * 1009,
                    cam_world_rot=cam_world_rot,
                    clip_start=clip_start,
                    clip_end=clip_end,
                    is_ortho=is_ortho,
                )
                cycles_ms += f_cycles_ms
                gbuffer_ms += f_gbuf_ms
                owned_shm_paths.extend(shm_paths.values())

                frame_reset = first_reset_history if frame_idx == 0 else False
                frame_entry: dict[str, Any] = {
                    "color": shm_paths["color"],
                    "depth": shm_paths["depth"],
                    "motion": motion_shm_path,
                    "diffuse_albedo": shm_paths["diffuse_albedo"],
                    "specular_albedo": shm_paths["specular_albedo"],
                    "normal": shm_paths["normal"],
                    "roughness": shm_paths["roughness"],
                    "jitter_x": jitter_x,
                    "jitter_y": jitter_y,
                    "motion_vector_scale_x": 1.0,
                    "motion_vector_scale_y": 1.0,
                    "reset_history": frame_reset,
                    "world_to_view": world_to_view_cm,
                    "view_to_clip": view_to_clip_cm,
                }
                if frame_idx == 0 and use_analytical_f0 and prev_vp_cm is not None and curr_inv_vp_cm is not None:
                    frame_entry["motion_mode"] = "analytical"
                    frame_entry["prev_view_proj"] = prev_vp_cm
                    frame_entry["curr_inv_view_proj"] = curr_inv_vp_cm
                elif frame_idx > 0 and use_analytical_f0 and curr_inv_vp_cm is not None:
                    frame_entry["motion_mode"] = "analytical"
                    frame_entry["prev_view_proj"] = curr_vp_cm
                    frame_entry["curr_inv_view_proj"] = curr_inv_vp_cm

                manifest_frames.append(frame_entry)

            manifest_path = os.path.join(tmpdir, "metalfx_manifest.json")
            native_session_id = f"pers:{sid}" if use_session_hist else "__oneshot__"
            manifest_payload: dict[str, Any] = {
                "out_width": out_w,
                "out_height": out_h,
                "flip_y": True,
                "depth_reversed": False,
                "motion_vector_scale_x": 1.0,
                "motion_vector_scale_y": 1.0,
                "session_id": native_session_id,
                "frames": manifest_frames,
            }
            if use_analytical_f0 and prev_vp_cm is not None and curr_inv_vp_cm is not None:
                manifest_payload["motion_mode"] = "analytical"
                manifest_payload["prev_view_proj"] = prev_vp_cm
                manifest_payload["curr_inv_view_proj"] = curr_inv_vp_cm

            effective_color_pipeline, out_shm_path, shm_bytes, metalfx_ms, encode_ms = (
                _invoke_metalfx_denoised(
                    scene=scene,
                    metalfx_bin=metalfx_bin,
                    mfx_info=mfx_info,
                    manifest_path=manifest_path,
                    manifest_payload=manifest_payload,
                    abs_out="" if eff_refine_fraction is not None else abs_out,
                    shm_out=True if eff_refine_fraction is not None else shm_out,
                    color_pipeline_req=(
                        "blender_exact" if eff_refine_fraction is not None else color_pipeline_req
                    ),
                    session_id=native_session_id,
                )
            )
            if out_shm_path is not None:
                owned_shm_paths.append(out_shm_path)

            if eff_refine_fraction is not None and out_shm_path is not None:
                _m, base_mmap = read_shm_frame(out_shm_path)
                try:
                    base_rgba = np.array(base_mmap, dtype=np.float32, copy=True)
                finally:
                    _close_mmap_view(base_mmap)
                    del base_mmap

                refine_env_sp: dict[str, str | None] = {
                    "CYCLES_ALBEDO_METALFX_SUBFRAMES": "1",
                    "CYCLES_ALBEDO_METALFX_UPSCALE": "1.0",
                    "CYCLES_ALBEDO_METALFX_TEMPORAL": "0",
                    "CYCLES_ALBEDO_METALFX_RESET": "1",
                    "CYCLES_ALBEDO_SHM_OUT": None,
                }
                if "ALBEDO_METALFX_SUBFRAMES" in os.environ:
                    refine_env_sp["ALBEDO_METALFX_SUBFRAMES"] = "1"
                with _scoped_env(refine_env_sp):
                    refined_rgba, selective_refine_telemetry = (
                        selective_refine.run_selective_native_refinement(
                            scene=scene,
                            base_rgba=base_rgba,
                            output_w=out_w,
                            output_h=out_h,
                            refine_fraction=eff_refine_fraction,
                            refine_samples=eff_refine_samples,
                            denoiser="metalfx_1x" if metalrt else "oidn",
                        )
                    )
                if abs_out:
                    t_e0 = time.perf_counter()
                    _save_linear_rgba_via_blender(scene, refined_rgba, abs_out)
                    encode_ms += (time.perf_counter() - t_e0) * 1000.0
                    effective_color_pipeline = "blender_exact"
                if shm_out:
                    ref_shm_info = write_shm_frame(refined_rgba, prefix="turbo_dn_refined")
                    out_shm_path = str(ref_shm_info["shm_path"])
                    owned_shm_paths.append(out_shm_path)
                    shm_bytes = int(ref_shm_info["shm_bytes"])
                else:
                    out_shm_path = None
                    shm_bytes = 0

            if use_session_hist:
                # Prune stale resolution entries for this session_id and save latest view_proj.
                for k in [k for k in _SESSION_TEMPORAL_STATE if k[0] == sid and k != state_key]:
                    _SESSION_TEMPORAL_STATE.pop(k, None)
                _SESSION_TEMPORAL_STATE[state_key] = {
                    "view_proj": curr_vp_unjit.copy(),
                    "frame_index": hist_frame_idx + n_jitter - 1,
                }

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        pixel_reduction = float(out_w * out_h) / float(eff_in_w * eff_in_h)

        result: dict[str, Any] = {
            "output_path": abs_out,
            "res": [out_w, out_h],
            "internal_res": [eff_in_w, eff_in_h],
            "samples": int(executed_samples),
            "jitter_frames": int(n_jitter),
            "mode_used": selected_mode,
            "backend_used": backend_used,
            "inprocess_metalfx": bool(inprocess_completed),
            "inprocess_metalfx_requested": bool(inprocess_requested),
            "upscale_factor": round(float(eff_upscale), 4),
            "shm_direct": bool(shm_direct_used),
            "color_pipeline": effective_color_pipeline,
            "cycles_ms": round(cycles_ms, 3),
            "gbuffer_ms": round(gbuffer_ms, 3),
            "metalfx_ms": round(metalfx_ms, 3) if metalfx_ms is not None else None,
            "encode_ms": round(encode_ms, 3),
            "total_ms": round(total_ms, 3),
            "effective_ray_reduction": round(pixel_reduction, 4),
            "metalrt": is_metalrt_active(),
        }
        if eff_subframes is not None:
            result["subframes"] = int(eff_subframes)
        if selective_refine_telemetry is not None:
            result["selective_refine"] = selective_refine_telemetry
        if shm_out and out_shm_path is not None:
            result["shm_path"] = out_shm_path
            result["shm_bytes"] = shm_bytes
            transferred_shm = os.path.abspath(out_shm_path)
        return result

    finally:
        # Atomically restore every modified Blender scene, camera, view-layer, and compositor property.
        cam.data.shift_x = orig_shift_x
        cam.data.shift_y = orig_shift_y

        vl.cycles.denoising_store_passes = orig_store_denoise_passes
        if orig_vl_use_denoise is not None and hasattr(vl, "cycles") and hasattr(vl.cycles, "use_denoising"):
            try:
                vl.cycles.use_denoising = orig_vl_use_denoise
            except Exception:
                pass
        vl.use_pass_diffuse_color = orig_pass_diff_col
        vl.use_pass_glossy_color = orig_pass_gloss_col
        vl.use_pass_z = orig_pass_z
        vl.use_pass_normal = orig_pass_normal
        if hasattr(vl, "use_pass_vector"):
            vl.use_pass_vector = orig_pass_vector

        scene.compositing_node_group = orig_comp_ng
        scene.render.use_compositing = orig_use_comp
        if gbuf_pipe is not None:
            gbuf_pipe.cleanup()

        if scene.render.engine != orig_engine:
            scene.render.engine = orig_engine
        scene.camera = orig_cam
        scene.render.resolution_x = orig_rx
        scene.render.resolution_y = orig_ry
        scene.render.resolution_percentage = orig_pct
        scene.render.use_border = orig_border
        scene.render.use_crop_to_border = orig_crop
        scene.render.filepath = orig_fp
        scene.render.use_file_extension = orig_use_ext
        _restore_image_settings(scene, orig_ims)

        scene.cycles.samples = orig_samples
        scene.cycles.seed = orig_seed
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
        if orig_curve_shape is not None and hasattr(scene, "cycles_curves"):
            try:
                scene.cycles_curves.shape = orig_curve_shape
            except Exception:
                pass

        for p in owned_shm_paths:
            if transferred_shm is not None and os.path.abspath(p) == transferred_shm:
                continue
            try:
                if p and os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass

        shutil.rmtree(tmpdir, ignore_errors=True)
