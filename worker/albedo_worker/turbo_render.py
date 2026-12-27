"""Perceptual P0 Turbo Render Engine: low-res Cycles MetalRT + 6 G-buffers + native Apple MetalFX."""

from __future__ import annotations

import atexit
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any

import bpy
import numpy as np

from .shm import get_shm_dir, read_shm_frame, write_shm_frame
from .utils import (
    activate_scene,
    configure_cycles_metalrt,
    is_metalrt_active,
    load_image_rgba_f32,
    resolve_camera,
)

_METALFX_INFO_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_VALID_MODES = frozenset({"auto", "denoised", "spatial"})
_SKY_DEPTH_THRESHOLD = 1e9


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
    try:
        st = os.stat(bin_path)
    except OSError:
        return {
            "ok": False,
            "spatial_supported": False,
            "temporal_denoised_supported": False,
        }

    cache_key = (bin_path, int(st.st_mtime_ns), int(st.st_size))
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
    """Flatten a 4x4 Blender mathutils.Matrix to 16 column-major floats for simd_float4x4."""
    return [float(mat[r][c]) for c in range(4) for r in range(4)]


def _view_to_clip_metal_col_major(
    cam: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    width: int,
    height: int,
) -> list[float]:
    """Compute camera projection matrix remapped from OpenGL [-1, 1] Z to Metal [0, 1] Z."""
    v2c_gl = cam.calc_matrix_camera(depsgraph, x=width, y=height)
    v2c = v2c_gl.copy()
    for c in range(4):
        v2c[2][c] = 0.5 * (v2c_gl[2][c] + v2c_gl[3][c])
    return _matrix_to_col_major_list(v2c)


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
        ndc[valid] = np.clip(z_ndc, 0.0, 1.0).astype(np.float32)

    return ndc[:, :, np.newaxis], valid


def _denoising_normal_to_world_rgba(
    denoising_normal: np.ndarray,
    cam_world_rot: np.ndarray,
    valid_mask: np.ndarray,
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
    out = np.zeros((h, w, 4), dtype=np.float32)
    out[..., :3] = unit_n
    return out


def _world_normal_to_rgba(world_normal: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Normalize a world-space normal pass into unit world-space RGBA f32."""
    h, w = world_normal.shape[:2]
    wn = np.nan_to_num(world_normal[..., :3], nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    norms = np.linalg.norm(wn, axis=-1, keepdims=True)
    has_normal = (norms > 1e-6) & valid_mask[:, :, np.newaxis]
    unit_n = np.where(has_normal, wn / np.maximum(norms, 1e-6), 0.0).astype(np.float32)
    out = np.zeros((h, w, 4), dtype=np.float32)
    out[..., :3] = unit_n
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


def _save_linear_rgba_via_blender(
    scene: bpy.types.Scene,
    rgba_f32: np.ndarray,
    abs_out: str,
) -> None:
    """Encode linear RGBA f32 (H, W, 4) through Blender's exact active View Transform (AgX)."""
    h, w = int(rgba_f32.shape[0]), int(rgba_f32.shape[1])
    file_fmt, depth, color_mode = _infer_image_format(abs_out)

    scene.render.image_settings.file_format = file_fmt
    scene.render.image_settings.color_depth = depth
    scene.render.image_settings.color_mode = color_mode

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


def _run_metalfx_subprocess(cmd: list[str], timeout_s: float = 120.0) -> dict[str, Any]:
    """Invoke native albedo-metalfx CLI and parse its JSON stdout."""
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()
    parsed: dict[str, Any] | None = None
    if stdout:
        for line in reversed(stdout.splitlines()):
            line_s = line.strip()
            if line_s.startswith("{"):
                try:
                    obj = json.loads(line_s)
                    if isinstance(obj, dict):
                        parsed = obj
                        break
                except Exception:
                    pass

    if proc.returncode != 0 or parsed is None or not parsed.get("ok"):
        err_detail = (
            str(parsed.get("error"))
            if (parsed and parsed.get("error"))
            else (stderr or stdout or f"exit status {proc.returncode}")
        )
        raise RuntimeError(f"albedo-metalfx failed ({cmd[1]}): {err_detail}")
    return parsed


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
) -> dict[str, Any]:
    """Render `scene` with low-res Cycles MetalRT + 6 G-buffers + native Apple MetalFX."""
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

    req_samples = max(1, int(samples))
    clamped_scale = max(0.35, min(1.0, float(scale)))
    in_w = min(out_w, max(64, (int(round(out_w * clamped_scale)) // 2) * 2))
    in_h = min(out_h, max(64, (int(round(out_h * clamped_scale)) // 2) * 2))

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
    can_denoised = bool(metalfx_bin and mfx_info.get("ok") and mfx_info.get("temporal_denoised_supported"))
    can_spatial = bool(metalfx_bin and mfx_info.get("ok") and mfx_info.get("spatial_supported"))

    if mode_req == "auto":
        if can_denoised:
            selected_mode = "metalfx_denoised"
        elif can_spatial:
            selected_mode = "metalfx_spatial_oidn"
        else:
            selected_mode = "cycles_fallback"
    elif mode_req == "denoised":
        if can_denoised:
            selected_mode = "metalfx_denoised"
        elif can_spatial:
            selected_mode = "metalfx_spatial_oidn"
        else:
            selected_mode = "cycles_fallback"
    else:
        selected_mode = "metalfx_spatial_oidn" if can_spatial else "cycles_fallback"

    if selected_mode == "metalfx_denoised":
        if jitter_frames is None:
            n_jitter = 2 if req_samples >= 4 else 1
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
    orig_engine = scene.render.engine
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
    orig_use_comp = scene.render.use_compositing
    orig_comp_ng = scene.compositing_node_group

    orig_samples = scene.cycles.samples
    orig_seed = scene.cycles.seed
    orig_adaptive = scene.cycles.use_adaptive_sampling
    orig_denoise = scene.cycles.use_denoising
    orig_denoiser = getattr(scene.cycles, "denoiser", None)
    orig_denoise_gpu = getattr(scene.cycles, "denoising_use_gpu", None)
    orig_denoise_qual = getattr(scene.cycles, "denoising_quality", None)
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
    temp_comp_ng: bpy.types.NodeTree | None = None
    temp_shm_files: list[str] = []
    out_shm_path: str | None = None
    keep_out_shm = False

    cycles_ms = 0.0
    gbuffer_ms = 0.0
    metalfx_ms = 0.0
    encode_ms = 0.0

    try:
        metalrt = configure_cycles_metalrt(scene)
        _configure_cycles_curves(scene, curve_shape)
        scene.camera = cam
        scene.render.resolution_percentage = 100
        scene.render.use_border = False
        scene.render.use_crop_to_border = False
        scene.cycles.use_adaptive_sampling = False

        shm_bytes = 0

        if selected_mode == "cycles_fallback":
            scene.render.resolution_x = out_w
            scene.render.resolution_y = out_h
            scene.cycles.samples = per_frame_spp
            _enable_cycles_oidn(scene, metalrt)

            render_target = abs_out if abs_out else os.path.join(tmpdir, "fallback.exr")
            file_fmt, depth, color_mode = _infer_image_format(render_target)
            scene.render.filepath = render_target
            scene.render.image_settings.file_format = file_fmt
            scene.render.image_settings.color_depth = depth
            scene.render.image_settings.color_mode = color_mode

            t_c0 = time.perf_counter()
            bpy.ops.render.render(write_still=True, scene=scene.name)
            cycles_ms = (time.perf_counter() - t_c0) * 1000.0

            if shm_out:
                t_e0 = time.perf_counter()
                rgba = load_image_rgba_f32(render_target)
                shm_info = write_shm_frame(rgba, prefix="turbo_fallback")
                out_shm_path = shm_info["shm_path"]
                shm_bytes = int(shm_info["shm_bytes"])
                keep_out_shm = True
                encode_ms = (time.perf_counter() - t_e0) * 1000.0

        elif selected_mode == "metalfx_spatial_oidn":
            assert metalfx_bin is not None
            scene.render.resolution_x = eff_in_w
            scene.render.resolution_y = eff_in_h
            scene.cycles.samples = per_frame_spp
            _enable_cycles_oidn(scene, metalrt)
            scene.compositing_node_group = None
            scene.render.use_compositing = False

            low_exr = os.path.join(tmpdir, "spatial_in.exr")
            scene.render.filepath = low_exr
            scene.render.image_settings.file_format = "OPEN_EXR"
            scene.render.image_settings.color_depth = "32"
            scene.render.image_settings.color_mode = "RGBA"

            t_c0 = time.perf_counter()
            bpy.ops.render.render(write_still=True, scene=scene.name)
            cycles_ms = (time.perf_counter() - t_c0) * 1000.0

            t_g0 = time.perf_counter()
            low_rgba = load_image_rgba_f32(low_exr)
            in_shm_info = write_shm_frame(low_rgba, prefix="turbo_sp_in")
            in_shm_path = in_shm_info["shm_path"]
            temp_shm_files.append(in_shm_path)
            gbuffer_ms = (time.perf_counter() - t_g0) * 1000.0

            out_shm_path = _allocate_shm_output_path("turbo_sp_out")
            t_m0 = time.perf_counter()
            _METALFX_SERVER.call(
                metalfx_bin,
                {
                    "cmd": "spatial",
                    "in": in_shm_path,
                    "out": out_shm_path,
                    "out_width": out_w,
                    "out_height": out_h,
                    "color_mode": "hdr",
                    "flip_y": True,
                },
            )
            metalfx_ms = (time.perf_counter() - t_m0) * 1000.0

            t_e0 = time.perf_counter()
            meta, out_arr = read_shm_frame(out_shm_path)
            try:
                shm_bytes = int(meta["shm_bytes"])
                if abs_out:
                    _save_linear_rgba_via_blender(scene, out_arr, abs_out)
            finally:
                _close_mmap_view(out_arr)
                del out_arr
            encode_ms = (time.perf_counter() - t_e0) * 1000.0
            keep_out_shm = bool(shm_out)

        else:
            # Mode: metalfx_denoised (Apple MTLFXTemporalDenoisedScaler + 6 Cycles G-buffers)
            assert metalfx_bin is not None
            scene.render.resolution_x = eff_in_w
            scene.render.resolution_y = eff_in_h
            scene.cycles.samples = per_frame_spp
            scene.cycles.use_denoising = False

            vl.cycles.denoising_store_passes = True
            vl.use_pass_diffuse_color = True
            vl.use_pass_glossy_color = True
            vl.use_pass_z = True
            vl.update()

            # Build temporary Blender 5.2 CompositorNodeTree extracting Image + 6 G-buffers in one pass.
            temp_comp_ng = bpy.data.node_groups.new("_albedo_turbo_gbuf", "CompositorNodeTree")
            scene.compositing_node_group = temp_comp_ng
            scene.render.use_compositing = True

            rl = temp_comp_ng.nodes.new("CompositorNodeRLayers")
            rl.scene = scene
            rl.layer = vl.name

            # Only enable fallback world-space Normal pass if Cycles Denoising Normal is unavailable.
            if "Denoising Normal" not in rl.outputs:
                vl.use_pass_normal = True
                vl.update()

            fo = temp_comp_ng.nodes.new("CompositorNodeOutputFile")
            fo.file_name = ""
            fo.format.media_type = "IMAGE"
            fo.format.file_format = "OPEN_EXR"
            fo.format.color_depth = "32"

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

            wired_diff = _wire_pass("diff_albedo", ("Denoising Albedo", "Diffuse Color"))
            wired_dspec = _wire_pass("dspec_albedo", ("Denoising Specular Albedo",))
            wired_gloss = _wire_pass("gloss_col", ("Glossy Color",))
            wired_normal = _wire_pass("normal", ("Denoising Normal", "Normal"))
            wired_rough = _wire_pass("roughness", ("Denoising Roughness",))
            wired_depth = _wire_pass("depth", ("Depth", "Denoising Depth"))

            # Precompute static camera transforms, clip range, and shared zero motion buffer.
            depsgraph.update()
            world_to_view_cm = _matrix_to_col_major_list(cam.matrix_world.inverted())
            cam_world_rot = np.array(
                cam.matrix_world.to_quaternion().to_matrix(), dtype=np.float32
            )
            clip_start = float(cam.data.clip_start)
            clip_end = float(cam.data.clip_end)
            is_ortho = str(getattr(cam.data, "type", "PERSP")).upper() == "ORTHO"
            shift_ref = _camera_shift_reference_dim(cam.data, eff_in_w, eff_in_h)

            t_g0 = time.perf_counter()
            motion_zeros = np.zeros((eff_in_h, eff_in_w, 2), dtype=np.float32)
            motion_shm_path = write_shm_frame(motion_zeros, prefix="turbo_mot")["shm_path"]
            temp_shm_files.append(motion_shm_path)
            gbuffer_ms += (time.perf_counter() - t_g0) * 1000.0

            manifest_frames: list[dict[str, Any]] = []
            base_seed = int(orig_seed)

            for frame_idx in range(n_jitter):
                jitter_x, jitter_y = _halton_jitter_pixels(frame_idx, n_jitter)

                # Sub-pixel Halton camera shift (sign-verified for Blender bottom-up -> Metal top-down).
                cam.data.shift_x = orig_shift_x - (jitter_x / shift_ref)
                cam.data.shift_y = orig_shift_y + (jitter_y / shift_ref)
                depsgraph.update()
                view_to_clip_cm = _view_to_clip_metal_col_major(cam, depsgraph, eff_in_w, eff_in_h)

                frame_dir = os.path.join(tmpdir, f"frame_{frame_idx}")
                os.makedirs(frame_dir, exist_ok=True)
                fo.directory = frame_dir
                scene.cycles.seed = base_seed + frame_idx * 1009
                scene.render.filepath = os.path.join(frame_dir, "unused.exr")

                t_c0 = time.perf_counter()
                bpy.ops.render.render(write_still=False, scene=scene.name)
                cycles_ms += (time.perf_counter() - t_c0) * 1000.0

                t_g0 = time.perf_counter()
                color_rgba = np.nan_to_num(
                    load_image_rgba_f32(os.path.join(frame_dir, "color.exr")),
                    nan=0.0,
                    posinf=65504.0,
                    neginf=0.0,
                )

                if wired_depth is not None:
                    z_raw = load_image_rgba_f32(os.path.join(frame_dir, "depth.exr"))[..., 0]
                else:
                    z_raw = np.full((eff_in_h, eff_in_w), _SKY_DEPTH_THRESHOLD, dtype=np.float32)
                ndc_z, valid_mask = _cycles_depth_to_ndc(z_raw, clip_start, clip_end, is_ortho)

                if wired_diff is not None:
                    diff_raw = load_image_rgba_f32(os.path.join(frame_dir, "diff_albedo.exr"))
                    diff_rgba = np.empty((eff_in_h, eff_in_w, 4), dtype=np.float32)
                    diff_rgba[..., :3] = np.clip(
                        np.nan_to_num(diff_raw[..., :3], nan=0.0, posinf=1.0, neginf=0.0),
                        0.0,
                        1.0,
                    )
                    diff_rgba[..., 3] = 1.0
                else:
                    diff_rgba = np.full((eff_in_h, eff_in_w, 4), 0.5, dtype=np.float32)
                    diff_rgba[..., 3] = 1.0

                spec_rgb = np.zeros((eff_in_h, eff_in_w, 3), dtype=np.float32)
                if wired_dspec is not None:
                    dspec_raw = load_image_rgba_f32(os.path.join(frame_dir, "dspec_albedo.exr"))
                    spec_rgb = np.maximum(
                        spec_rgb,
                        np.clip(
                            np.nan_to_num(dspec_raw[..., :3], nan=0.0, posinf=1.0, neginf=0.0),
                            0.0,
                            1.0,
                        ),
                    )
                if wired_gloss is not None:
                    gloss_raw = load_image_rgba_f32(os.path.join(frame_dir, "gloss_col.exr"))
                    spec_rgb = np.maximum(
                        spec_rgb,
                        np.clip(
                            np.nan_to_num(gloss_raw[..., :3], nan=0.0, posinf=1.0, neginf=0.0),
                            0.0,
                            1.0,
                        ),
                    )
                spec_rgba = np.empty((eff_in_h, eff_in_w, 4), dtype=np.float32)
                spec_rgba[..., :3] = spec_rgb
                spec_rgba[..., 3] = 1.0

                if wired_normal == "Denoising Normal":
                    dn_raw = load_image_rgba_f32(os.path.join(frame_dir, "normal.exr"))
                    norm_rgba = _denoising_normal_to_world_rgba(dn_raw, cam_world_rot, valid_mask)
                elif wired_normal == "Normal":
                    wn_raw = load_image_rgba_f32(os.path.join(frame_dir, "normal.exr"))
                    norm_rgba = _world_normal_to_rgba(wn_raw, valid_mask)
                else:
                    norm_rgba = np.zeros((eff_in_h, eff_in_w, 4), dtype=np.float32)

                if wired_rough is not None:
                    r_raw = load_image_rgba_f32(os.path.join(frame_dir, "roughness.exr"))[..., :1]
                    r_clean = np.nan_to_num(r_raw, nan=0.5, posinf=1.0, neginf=0.04)
                    rough_hw1 = np.where(
                        valid_mask[:, :, np.newaxis],
                        np.clip(r_clean, 0.04, 1.0),
                        1.0,
                    ).astype(np.float32)
                else:
                    # Fallback roughness heuristic bounded [0.05, 1.0] if Denoising Roughness unavailable.
                    diff_lum = np.mean(diff_rgba[..., :3], axis=-1, keepdims=True)
                    spec_lum = np.mean(spec_rgb, axis=-1, keepdims=True)
                    ratio = spec_lum / np.maximum(diff_lum + spec_lum, 1e-4)
                    rough_est = np.clip(1.0 - 0.85 * ratio, 0.05, 1.0)
                    rough_hw1 = np.where(valid_mask[:, :, np.newaxis], rough_est, 1.0).astype(
                        np.float32
                    )

                p_color = write_shm_frame(color_rgba, prefix=f"turbo_col_{frame_idx}")["shm_path"]
                p_depth = write_shm_frame(ndc_z, prefix=f"turbo_dep_{frame_idx}")["shm_path"]
                p_diff = write_shm_frame(diff_rgba, prefix=f"turbo_dif_{frame_idx}")["shm_path"]
                p_spec = write_shm_frame(spec_rgba, prefix=f"turbo_spc_{frame_idx}")["shm_path"]
                p_norm = write_shm_frame(norm_rgba, prefix=f"turbo_nrm_{frame_idx}")["shm_path"]
                p_rough = write_shm_frame(rough_hw1, prefix=f"turbo_rgh_{frame_idx}")["shm_path"]
                temp_shm_files.extend([p_color, p_depth, p_diff, p_spec, p_norm, p_rough])

                manifest_frames.append(
                    {
                        "color": p_color,
                        "depth": p_depth,
                        "motion": motion_shm_path,
                        "diffuse_albedo": p_diff,
                        "specular_albedo": p_spec,
                        "normal": p_norm,
                        "roughness": p_rough,
                        "jitter_x": jitter_x,
                        "jitter_y": jitter_y,
                        "motion_vector_scale_x": 1.0,
                        "motion_vector_scale_y": 1.0,
                        "reset_history": frame_idx == 0,
                        "world_to_view": world_to_view_cm,
                        "view_to_clip": view_to_clip_cm,
                    }
                )
                gbuffer_ms += (time.perf_counter() - t_g0) * 1000.0

            manifest_path = os.path.join(tmpdir, "metalfx_manifest.json")
            manifest_payload = {
                "out_width": out_w,
                "out_height": out_h,
                "flip_y": True,
                "depth_reversed": False,
                "motion_vector_scale_x": 1.0,
                "motion_vector_scale_y": 1.0,
                "frames": manifest_frames,
            }
            with open(manifest_path, "w", encoding="utf-8") as fh:
                json.dump(manifest_payload, fh, separators=(",", ":"))

            out_shm_path = _allocate_shm_output_path("turbo_dn_out")
            t_m0 = time.perf_counter()
            _METALFX_SERVER.call(
                metalfx_bin,
                {
                    "cmd": "denoised",
                    "manifest": manifest_path,
                    "out": out_shm_path,
                },
            )
            metalfx_ms = (time.perf_counter() - t_m0) * 1000.0

            t_e0 = time.perf_counter()
            meta, out_arr = read_shm_frame(out_shm_path)
            try:
                shm_bytes = int(meta["shm_bytes"])
                if abs_out:
                    _save_linear_rgba_via_blender(scene, out_arr, abs_out)
            finally:
                _close_mmap_view(out_arr)
                del out_arr
            encode_ms = (time.perf_counter() - t_e0) * 1000.0
            keep_out_shm = bool(shm_out)

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        pixel_reduction = float(out_w * out_h) / float(eff_in_w * eff_in_h)

        result: dict[str, Any] = {
            "output_path": abs_out,
            "res": [out_w, out_h],
            "internal_res": [eff_in_w, eff_in_h],
            "samples": int(executed_samples),
            "jitter_frames": int(n_jitter),
            "mode_used": selected_mode,
            "cycles_ms": round(cycles_ms, 3),
            "gbuffer_ms": round(gbuffer_ms, 3),
            "metalfx_ms": round(metalfx_ms, 3),
            "encode_ms": round(encode_ms, 3),
            "total_ms": round(total_ms, 3),
            "effective_ray_reduction": round(pixel_reduction, 4),
            "metalrt": is_metalrt_active(),
        }
        if shm_out and out_shm_path is not None:
            result["shm_path"] = out_shm_path
            result["shm_bytes"] = shm_bytes
        return result

    finally:
        # Atomically restore every modified Blender scene, camera, view-layer, and compositor property.
        cam.data.shift_x = orig_shift_x
        cam.data.shift_y = orig_shift_y

        vl.cycles.denoising_store_passes = orig_store_denoise_passes
        vl.use_pass_diffuse_color = orig_pass_diff_col
        vl.use_pass_glossy_color = orig_pass_gloss_col
        vl.use_pass_z = orig_pass_z
        vl.use_pass_normal = orig_pass_normal
        if hasattr(vl, "use_pass_vector"):
            vl.use_pass_vector = orig_pass_vector

        scene.compositing_node_group = orig_comp_ng
        scene.render.use_compositing = orig_use_comp
        if temp_comp_ng is not None:
            try:
                bpy.data.node_groups.remove(temp_comp_ng)
            except Exception:
                pass

        scene.render.engine = orig_engine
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
        if orig_curve_shape is not None and hasattr(scene, "cycles_curves"):
            try:
                scene.cycles_curves.shape = orig_curve_shape
            except Exception:
                pass

        for p in temp_shm_files:
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass

        if out_shm_path is not None and not keep_out_shm:
            try:
                if os.path.exists(out_shm_path):
                    os.unlink(out_shm_path)
            except OSError:
                pass

        shutil.rmtree(tmpdir, ignore_errors=True)
