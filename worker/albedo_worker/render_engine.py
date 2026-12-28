"""Persistent MetalRT Cycles/EEVEE renderer, auto-projected ROI crop renderer, and safe exporter."""

from __future__ import annotations

import contextlib
import os
import secrets
import shutil
import struct
import tempfile
import time
from typing import Any

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from .shm import DTYPE_F32, HEADER_FMT, HEADER_SIZE, SHM_MAGIC, get_shm_dir, write_shm_frame
from .utils import (
    _LOGICAL_NAME_PROP,
    _MAT_MAP_PROP,
    _OWNER_TAG_PROP,
    activate_scene,
    configure_cycles_metalrt,
    get_material_logical_name,
    is_metalrt_active,
    load_image_rgba_f32,
    resolve_camera,
    scoped_material_name_park,
)

_LAST_RENDER_SIG: dict[str, tuple[Any, ...]] = {}


def _build_render_signature(
    scene: bpy.types.Scene,
    cam: bpy.types.Object | None,
    res_x: int,
    res_y: int,
    samples: int,
    engine: str,
) -> tuple[Any, ...]:
    seed_val = int(scene.cycles.seed) if hasattr(scene, "cycles") else 0
    cam_sig: tuple[Any, ...] = ()
    if cam is not None:
        mw = tuple(round(float(v), 5) for row in cam.matrix_world for v in row)
        cd = cam.data
        lens = round(float(getattr(cd, "lens", 0.0)), 4) if cd is not None else 0.0
        fstop = (
            round(float(cd.dof.aperture_fstop), 4)
            if (cd is not None and getattr(cd, "dof", None) is not None and cd.dof.use_dof)
            else None
        )
        cam_sig = (cam.name, mw, lens, fstop)
    lights_sig = tuple(
        sorted(
            (
                o.name,
                str(o.data.type),
                round(float(o.data.energy), 4),
                tuple(round(float(c), 4) for c in o.data.color),
                tuple(round(float(v), 4) for v in o.location),
                tuple(round(float(v), 4) for v in o.rotation_euler),
                bool(o.hide_render),
            )
            for o in scene.objects
            if o.type == "LIGHT" and o.data is not None
        )
    )
    return (engine, seed_val, int(samples), int(res_x), int(res_y), cam_sig, lights_sig)


def _tag_cycles_render_dirty(
    scene: bpy.types.Scene,
    cam: bpy.types.Object | None,
    res_x: int,
    res_y: int,
    samples: int,
    engine: str,
    *,
    force: bool = False,
) -> bool:
    """Explicitly tag scene, camera, and view layer dirty whenever seed/cam/lights/samples change."""
    sig = _build_render_signature(scene, cam, res_x, res_y, samples, engine)
    prev = _LAST_RENDER_SIG.get(scene.name)
    changed = force or (prev is None) or (prev != sig)
    if changed:
        scene.update_tag()
        if cam is not None:
            cam.update_tag()
            if cam.data is not None:
                cam.data.update_tag()
        for obj in scene.objects:
            if obj.type == "LIGHT":
                obj.update_tag()
                if obj.data is not None:
                    obj.data.update_tag()
        if len(scene.view_layers) > 0:
            scene.view_layers[0].update()
        ctx_vl = getattr(bpy.context, "view_layer", None)
        if ctx_vl is not None:
            try:
                ctx_vl.update()
            except Exception:
                pass
        _LAST_RENDER_SIG[scene.name] = sig
    return changed


@contextlib.contextmanager
def _scoped_env(updates: dict[str, str | None]):
    """Temporarily update process env vars and restore them atomically in finally."""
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


def _allocate_direct_shm_path(prefix: str) -> str:
    safe = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(prefix or "render"))
    safe = safe.strip("_")[:40] or "render"
    return os.path.join(get_shm_dir(), f"{safe}_{os.getpid()}_{secrets.token_hex(6)}.shm")


def _validate_direct_shm(
    path: str,
    expected_w: int | None = None,
    expected_h: int | None = None,
    dim_tolerance: int = 0,
) -> dict[str, Any] | None:
    """Validate an ALBEDO01 float32 RGBA SHM file written directly by Cycles (patch 0016)."""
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
        if expected_w is not None and abs(int(width) - int(expected_w)) > dim_tolerance:
            return None
        if expected_h is not None and abs(int(height) - int(expected_h)) > dim_tolerance:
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
            "dtype": "f32",
        }
    except OSError:
        return None


def _try_save_render_result(scene: bpy.types.Scene, target_path: str) -> bool:
    """Save Blender's in-memory 'Render Result' to target_path without re-rendering."""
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


def _unlink_silent(path: str | None) -> None:
    if path:
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass


def _infer_image_format(output_path: str) -> tuple[str, str]:
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".exr":
        return "OPEN_EXR", "32"
    if ext in (".jpg", ".jpeg"):
        return "JPEG", "8"
    if ext in (".tif", ".tiff"):
        return "TIFF", "16"
    return "PNG", "8"


def render_scene(
    scene: bpy.types.Scene,
    camera: str | None = None,
    res: list[int] | tuple[int, int] = (960, 720),
    samples: int = 64,
    output_path: str = "",
    engine: str = "CYCLES",
    curve_shape: str = "RIBBONS",
    shm_out: bool = False,
    shm_direct: bool = False,
    upscale_factor: float | None = None,
    inprocess_metalfx: bool | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Render `scene` using persistent MetalRT Cycles or EEVEE."""
    want_shm = bool(shm_out or shm_direct)
    if not output_path and not want_shm:
        raise ValueError("render requires a non-empty 'output_path' (or shm_out=True)")

    t0 = time.perf_counter()
    activate_scene(scene)
    cam = resolve_camera(scene, camera)
    if cam is None:
        raise ValueError("render requires a camera in the scene")

    tmpdir: str | None = None
    if output_path:
        abs_out = os.path.abspath(output_path)
        parent = os.path.dirname(abs_out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        render_target = abs_out
    else:
        tmpdir = tempfile.mkdtemp(prefix="albedo_shm_render_")
        render_target = os.path.join(tmpdir, "frame.exr")
        abs_out = ""

    eng_norm = str(engine or "CYCLES").upper()
    if eng_norm in ("EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        eng_norm = "BLENDER_EEVEE"

    orig_cam = scene.camera
    orig_border = scene.render.use_border
    orig_crop = scene.render.use_crop_to_border
    orig_fp = scene.render.filepath
    orig_fmt = scene.render.image_settings.file_format
    orig_depth = scene.render.image_settings.color_depth
    has_cycles = hasattr(scene, "cycles")
    orig_seed = scene.cycles.seed if has_cycles else None
    orig_denoise = scene.cycles.use_denoising if has_cycles else None
    orig_denoiser = getattr(scene.cycles, "denoiser", None) if has_cycles else None
    orig_denoise_gpu = getattr(scene.cycles, "denoising_use_gpu", None) if has_cycles else None
    orig_denoise_passes = getattr(scene.cycles, "denoising_input_passes", None) if has_cycles else None

    use_inproc_mfx = (
        eng_norm == "CYCLES"
        and (
            inprocess_metalfx is True
            or (upscale_factor is not None and float(upscale_factor) > 1.0 and inprocess_metalfx is not False)
        )
    )
    eff_upscale = (
        max(1.0, min(2.0, float(upscale_factor)))
        if upscale_factor is not None
        else (2.0 if use_inproc_mfx else 1.0)
    )

    owned_shm_paths: list[str] = []
    transferred_shm: str | None = None

    try:
        res_x, res_y = int(res[0]), int(res[1])
        scene.camera = cam
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.resolution_percentage = 100
        scene.render.use_border = False
        scene.render.use_crop_to_border = False

        file_fmt, depth = _infer_image_format(render_target)
        scene.render.filepath = render_target
        scene.render.image_settings.file_format = file_fmt
        scene.render.image_settings.color_depth = depth

        metalrt = False
        if eng_norm == "CYCLES":
            metalrt = configure_cycles_metalrt(scene)
            scene.cycles.samples = int(samples)
            if seed is not None:
                scene.cycles.seed = int(seed)
            if hasattr(scene, "cycles_curves"):
                shape_val = str(curve_shape or "RIBBONS").upper()
                if shape_val in ("RIBBONS", "THICK"):
                    scene.cycles_curves.shape = shape_val
            _tag_cycles_render_dirty(
                scene,
                cam,
                res_x,
                res_y,
                int(samples),
                eng_norm,
                force=(seed is not None),
            )
            if use_inproc_mfx and metalrt:
                scene.cycles.use_denoising = True
                if hasattr(scene.cycles, "denoiser"):
                    try:
                        scene.cycles.denoiser = "OPENIMAGEDENOISE"
                    except Exception:
                        pass
                if hasattr(scene.cycles, "denoising_use_gpu"):
                    try:
                        scene.cycles.denoising_use_gpu = True
                    except Exception:
                        pass
                if hasattr(scene.cycles, "denoising_input_passes"):
                    try:
                        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
                    except Exception:
                        pass
        else:
            scene.render.engine = "BLENDER_EEVEE"
            if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = int(samples)

        shm_info: dict[str, Any] | None = None
        shm_direct_used = False
        env_updates: dict[str, str | None] = {}
        if use_inproc_mfx and metalrt:
            env_updates["CYCLES_ALBEDO_METALFX"] = "1"
            if eff_upscale > 1.0:
                env_updates["CYCLES_ALBEDO_METALFX_UPSCALE"] = f"{eff_upscale:.4g}"

        if want_shm and eng_norm == "CYCLES":
            direct_shm_path = _allocate_direct_shm_path("render")
            owned_shm_paths.append(direct_shm_path)
            env_updates["CYCLES_ALBEDO_SHM_OUT"] = direct_shm_path
            write_still_flag = bool(abs_out)
            with _scoped_env(env_updates):
                bpy.ops.render.render(write_still=write_still_flag, scene=scene.name)

            validated = _validate_direct_shm(direct_shm_path, expected_w=res_x, expected_h=res_y)
            if validated is not None:
                shm_info = validated
                shm_direct_used = True
            else:
                # Fallback for stock Blender or multi-tile renders where 0016 did not publish.
                _unlink_silent(direct_shm_path)
                if not write_still_flag:
                    if not _try_save_render_result(scene, render_target):
                        with _scoped_env(
                            {k: v for k, v in env_updates.items() if k != "CYCLES_ALBEDO_SHM_OUT"}
                        ):
                            bpy.ops.render.render(write_still=True, scene=scene.name)
                rgba = load_image_rgba_f32(render_target)
                shm_info = write_shm_frame(rgba, prefix="render")
                owned_shm_paths.append(shm_info["shm_path"])
        else:
            with _scoped_env(env_updates):
                bpy.ops.render.render(write_still=True, scene=scene.name)
            if want_shm:
                rgba = load_image_rgba_f32(render_target)
                shm_info = write_shm_frame(rgba, prefix="render")
                owned_shm_paths.append(shm_info["shm_path"])

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        result: dict[str, Any] = {
            "output_path": abs_out,
            "elapsed_ms": elapsed_ms,
            "res": [res_x, res_y],
            "samples": int(samples),
            "engine": eng_norm,
            "metalrt": metalrt if eng_norm == "CYCLES" else False,
        }
        if use_inproc_mfx and metalrt:
            result["inprocess_metalfx_requested"] = True
            result["upscale_factor"] = round(float(eff_upscale), 4)
        if shm_info is not None:
            result["shm_path"] = shm_info["shm_path"]
            result["shm_bytes"] = shm_info["shm_bytes"]
            result["shm_direct"] = shm_direct_used
            transferred_shm = os.path.abspath(shm_info["shm_path"])
        return result
    finally:
        scene.camera = orig_cam
        scene.render.use_border = orig_border
        scene.render.use_crop_to_border = orig_crop
        scene.render.filepath = orig_fp
        scene.render.image_settings.file_format = orig_fmt
        scene.render.image_settings.color_depth = orig_depth
        if seed is not None and has_cycles and orig_seed is not None:
            scene.cycles.seed = orig_seed
        if use_inproc_mfx and has_cycles:
            if orig_denoise is not None:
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
            if orig_denoise_passes is not None and hasattr(scene.cycles, "denoising_input_passes"):
                try:
                    scene.cycles.denoising_input_passes = orig_denoise_passes
                except Exception:
                    pass
        for p in owned_shm_paths:
            if transferred_shm is not None and os.path.abspath(p) == transferred_shm:
                continue
            _unlink_silent(p)
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)


def render_roi(
    scene: bpy.types.Scene,
    object_name: str,
    camera: str | None = None,
    pad: float = 1.8,
    res: list[int] | tuple[int, int] = (1024, 768),
    samples: int = 48,
    output_path: str = "",
    shm_out: bool = False,
    shm_direct: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """Project `object_name` into camera NDC, pad by `pad`, and render ONLY the cropped ROI."""
    want_shm = bool(shm_out or shm_direct)
    if not output_path and not want_shm:
        raise ValueError("render_roi requires a non-empty 'output_path' (or shm_out=True)")

    t0 = time.perf_counter()
    depsgraph = activate_scene(scene)

    obj = scene.objects.get(object_name)
    if obj is None:
        raise KeyError(f"Object '{object_name}' not found in scene '{scene.name}'")
    cam = resolve_camera(scene, camera)
    if cam is None:
        raise ValueError("render_roi requires a camera in the scene")

    tmpdir: str | None = None
    if output_path:
        abs_out = os.path.abspath(output_path)
        parent = os.path.dirname(abs_out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        render_target = abs_out
    else:
        tmpdir = tempfile.mkdtemp(prefix="albedo_shm_roi_")
        render_target = os.path.join(tmpdir, "roi.exr")
        abs_out = ""

    # Temporarily set render resolution so camera aspect matches target resolution during projection.
    orig_rx = scene.render.resolution_x
    orig_ry = scene.render.resolution_y
    orig_pct = scene.render.resolution_percentage
    orig_cam = scene.camera
    orig_border = scene.render.use_border
    orig_crop = scene.render.use_crop_to_border
    orig_bmin_x = scene.render.border_min_x
    orig_bmax_x = scene.render.border_max_x
    orig_bmin_y = scene.render.border_min_y
    orig_bmax_y = scene.render.border_max_y
    orig_fp = scene.render.filepath
    orig_fmt = scene.render.image_settings.file_format
    orig_depth = scene.render.image_settings.color_depth
    orig_samples = scene.cycles.samples
    orig_seed = scene.cycles.seed

    owned_shm_paths: list[str] = []
    transferred_shm: str | None = None

    try:
        res_x, res_y = int(res[0]), int(res[1])
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.resolution_percentage = 100
        scene.camera = cam

        # Collect world points from evaluated mesh (or bound_box fallback).
        ev_obj = obj.evaluated_get(depsgraph)
        world_pts: np.ndarray
        if ev_obj.type == "MESH":
            me = ev_obj.to_mesh()
            try:
                nv = len(me.vertices)
                if nv > 0:
                    co = np.empty(nv * 3, dtype=np.float32)
                    me.vertices.foreach_get("co", co)
                    pts = co.reshape(nv, 3).astype(np.float64, copy=False)
                    step = max(1, nv // 4096)
                    pts = pts[::step]
                    mat = np.array(ev_obj.matrix_world, dtype=np.float64)
                    world_pts = pts @ mat[:3, :3].T + mat[:3, 3]
                else:
                    world_pts = np.empty((0, 3), dtype=np.float64)
            finally:
                ev_obj.to_mesh_clear()
        else:
            corners = [ev_obj.matrix_world @ Vector(c) for c in ev_obj.bound_box]
            world_pts = np.array([[p.x, p.y, p.z] for p in corners], dtype=np.float64)

        if world_pts.shape[0] == 0:
            raise ValueError(f"Object '{object_name}' has no geometry to project")

        us: list[float] = []
        vs: list[float] = []
        for pt in world_pts:
            ndc = world_to_camera_view(scene, cam, Vector((float(pt[0]), float(pt[1]), float(pt[2]))))
            if ndc.z > 0.0:
                us.append(float(ndc.x))
                vs.append(float(ndc.y))

        if not us:
            raise ValueError(f"Object '{object_name}' is completely behind camera '{cam.name}'")

        u_min, u_max = min(us), max(us)
        v_min, v_max = min(vs), max(vs)
        cx = 0.5 * (u_min + u_max)
        cy = 0.5 * (v_min + v_max)
        pad_f = max(1.0, float(pad))
        hx = max(0.5 * (u_max - u_min) * pad_f, 0.02)
        hy = max(0.5 * (v_max - v_min) * pad_f, 0.02)

        b_min_x = max(0.0, min(1.0, cx - hx))
        b_max_x = max(0.0, min(1.0, cx + hx))
        b_min_y = max(0.0, min(1.0, cy - hy))
        b_max_y = max(0.0, min(1.0, cy + hy))

        if (b_max_x - b_min_x) <= 1e-4 or (b_max_y - b_min_y) <= 1e-4:
            raise ValueError(f"Object '{object_name}' projects completely outside camera frustum")

        configure_cycles_metalrt(scene)
        scene.cycles.samples = int(samples)
        if seed is not None:
            scene.cycles.seed = int(seed)
        _tag_cycles_render_dirty(
            scene,
            cam,
            res_x,
            res_y,
            int(samples),
            "CYCLES",
            force=(seed is not None),
        )
        scene.render.use_border = True
        scene.render.use_crop_to_border = True
        scene.render.border_min_x = b_min_x
        scene.render.border_max_x = b_max_x
        scene.render.border_min_y = b_min_y
        scene.render.border_max_y = b_max_y

        file_fmt, depth = _infer_image_format(render_target)
        scene.render.filepath = render_target
        scene.render.image_settings.file_format = file_fmt
        scene.render.image_settings.color_depth = depth

        crop_w = max(1, int(round((b_max_x - b_min_x) * res_x)))
        crop_h = max(1, int(round((b_max_y - b_min_y) * res_y)))
        pixel_fraction = float((b_max_x - b_min_x) * (b_max_y - b_min_y))

        shm_info: dict[str, Any] | None = None
        shm_direct_used = False
        if want_shm:
            direct_shm_path = _allocate_direct_shm_path(f"roi_{object_name}")
            owned_shm_paths.append(direct_shm_path)
            write_still_flag = bool(abs_out)
            with _scoped_env({"CYCLES_ALBEDO_SHM_OUT": direct_shm_path}):
                bpy.ops.render.render(write_still=write_still_flag, scene=scene.name)

            validated = _validate_direct_shm(
                direct_shm_path,
                expected_w=crop_w,
                expected_h=crop_h,
                dim_tolerance=2,
            )
            if validated is not None:
                shm_info = validated
                shm_direct_used = True
                crop_w = int(validated["width"])
                crop_h = int(validated["height"])
            else:
                _unlink_silent(direct_shm_path)
                if not write_still_flag:
                    if not _try_save_render_result(scene, render_target):
                        bpy.ops.render.render(write_still=True, scene=scene.name)
                rgba = load_image_rgba_f32(render_target)
                shm_info = write_shm_frame(rgba, prefix=f"roi_{object_name}")
                owned_shm_paths.append(shm_info["shm_path"])
        else:
            bpy.ops.render.render(write_still=True, scene=scene.name)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        result: dict[str, Any] = {
            "output_path": abs_out,
            "border_ndc": [
                round(b_min_x, 5),
                round(b_min_y, 5),
                round(b_max_x, 5),
                round(b_max_y, 5),
            ],
            "crop_px": [crop_w, crop_h],
            "pixel_fraction": round(pixel_fraction, 5),
            "metalrt": is_metalrt_active(),
            "elapsed_ms": elapsed_ms,
        }
        if shm_info is not None:
            result["shm_path"] = shm_info["shm_path"]
            result["shm_bytes"] = shm_info["shm_bytes"]
            result["shm_direct"] = shm_direct_used
            transferred_shm = os.path.abspath(shm_info["shm_path"])
        return result
    finally:
        scene.render.resolution_x = orig_rx
        scene.render.resolution_y = orig_ry
        scene.render.resolution_percentage = orig_pct
        scene.camera = orig_cam
        scene.render.use_border = orig_border
        scene.render.use_crop_to_border = orig_crop
        scene.render.border_min_x = orig_bmin_x
        scene.render.border_max_x = orig_bmax_x
        scene.render.border_min_y = orig_bmin_y
        scene.render.border_max_y = orig_bmax_y
        scene.render.filepath = orig_fp
        scene.render.image_settings.file_format = orig_fmt
        scene.render.image_settings.color_depth = orig_depth
        scene.cycles.samples = orig_samples
        if seed is not None:
            scene.cycles.seed = orig_seed
        for p in owned_shm_paths:
            if transferred_shm is not None and os.path.abspath(p) == transferred_shm:
                continue
            _unlink_silent(p)
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)


def _temporarily_rewire_vertex_colors_for_glb(
    scene: bpy.types.Scene,
) -> list[tuple[bpy.types.NodeTree, bpy.types.NodeSocket, bpy.types.NodeSocket, bpy.types.NodeLink]]:
    """Wire CoatColor / vertex-color Attribute nodes directly into Principled BSDF Base Color for glTF2."""
    rewired: list[tuple[bpy.types.NodeTree, bpy.types.NodeSocket, bpy.types.NodeSocket, bpy.types.NodeLink]] = []
    seen_mats: set[str] = set()

    for obj in scene.objects:
        if obj.type != "MESH" or obj.data is None or obj.hide_render or obj.hide_viewport:
            continue
        mesh_attrs = {ca.name for ca in obj.data.color_attributes}
        if not mesh_attrs:
            continue
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.name in seen_mats or mat.node_tree is None:
                continue
            seen_mats.add(mat.name)
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            bc = bsdf.inputs.get("Base Color")
            if bc is None or not bc.is_linked:
                continue
            orig_link = bc.links[0]
            if orig_link.from_node.type not in ("MIX", "MIX_RGB"):
                continue

            # Prefer explicit 'CoatColor' attribute node if present, else any matching ColorAttribute node.
            chosen_attr = None
            for n in nt.nodes:
                if n.type in ("ATTRIBUTE", "VERTEX_COLOR"):
                    aname = getattr(n, "attribute_name", "") or getattr(n, "layer_name", "")
                    if aname == "CoatColor" and "CoatColor" in mesh_attrs:
                        chosen_attr = n
                        break
                    if aname in mesh_attrs and chosen_attr is None:
                        chosen_attr = n
            if chosen_attr is None:
                continue

            color_out = chosen_attr.outputs.get("Color") or chosen_attr.outputs[0]
            orig_from = orig_link.from_socket
            nt.links.remove(orig_link)
            temp_link = nt.links.new(color_out, bc)
            rewired.append((nt, orig_from, bc, temp_link))

    return rewired


def _remove_datablock_silently(datablock: Any) -> None:
    if datablock is None:
        return
    for coll_name in ("meshes", "curves", "hair_curves", "metaballs", "grease_pencils", "lattices"):
        coll = getattr(bpy.data, coll_name, None)
        if coll is None:
            continue
        try:
            if datablock.name in coll and coll[datablock.name] == datablock:
                coll.remove(datablock)
                return
        except Exception:
            continue


def _export_scoped_blend(scene: bpy.types.Scene, abs_out: str) -> None:
    """Export ONLY `scene` and its reachable datablocks with clean logical material names."""
    temp_data_swaps: list[tuple[bpy.types.Object, Any, str, Any, list[tuple[str, bpy.types.Material | None]]]] = []
    saved_scene_props: dict[str, Any] = {}
    renamed_mats: list[tuple[bpy.types.Material, str, Any, Any]] = []

    try:
        # 1. Temporarily unshare object data whenever a shared mesh has OBJECT-linked slot overrides
        #    so bpy.data.libraries.write does not pull another session's material via mesh.materials.
        for obj in scene.objects:
            data = obj.data
            if data is None or not hasattr(data, "materials"):
                continue
            slot_mats = [slot.material for slot in obj.material_slots]
            data_mats = list(data.materials)
            mismatch = (len(slot_mats) != len(data_mats)) or any(a != b for a, b in zip(slot_mats, data_mats))
            if int(getattr(data, "users", 1)) > 1 and mismatch:
                saved_slots = [(slot.link, slot.material) for slot in obj.material_slots]
                orig_data_name = data.name
                tmp_data = data.copy()
                for idx, sm in enumerate(slot_mats):
                    if idx < len(tmp_data.materials):
                        tmp_data.materials[idx] = sm
                    else:
                        tmp_data.materials.append(sm)
                data.name = f"__alb_park_data_{secrets.token_hex(6)}"
                tmp_data.name = orig_data_name
                obj.data = tmp_data
                for idx, (sl, sm) in enumerate(saved_slots):
                    if idx < len(obj.material_slots):
                        obj.material_slots[idx].link = sl
                        obj.material_slots[idx].material = sm
                temp_data_swaps.append((obj, data, orig_data_name, tmp_data, saved_slots))

        # 2. Collect materials reachable from this scene only.
        exported_mats: list[bpy.types.Material] = []
        seen_mat_ids: set[int] = set()
        for obj in scene.objects:
            for slot in obj.material_slots:
                m = slot.material
                if m is not None and m.as_pointer() not in seen_mat_ids:
                    seen_mat_ids.add(m.as_pointer())
                    exported_mats.append(m)
            if obj.data is not None and hasattr(obj.data, "materials"):
                for m in obj.data.materials:
                    if m is not None and m.as_pointer() not in seen_mat_ids:
                        seen_mat_ids.add(m.as_pointer())
                        exported_mats.append(m)

        # Build clean logical names (avoiding duplicates within the same export).
        target_names: dict[bpy.types.Material, str] = {}
        claimed: set[str] = set()
        for mat in exported_mats:
            logical = get_material_logical_name(mat)
            if logical and logical not in claimed:
                target_names[mat] = logical
                claimed.add(logical)

        # 3. Strip internal Albedo metadata from scene temporarily.
        for key in (_OWNER_TAG_PROP, _MAT_MAP_PROP):
            if key in scene:
                saved_scene_props[key] = scene[key]
                del scene[key]

        # 4. Park colliding unrelated materials, rename exported materials to clean logical names,
        #    strip internal material props, and write ONLY `{scene}` and its reachable datablocks.
        with scoped_material_name_park(set(target_names.values()), exclude=set(exported_mats)):
            for mat in exported_mats:
                orig_name = mat.name
                orig_logical = mat.get(_LOGICAL_NAME_PROP)
                orig_owner = mat.get(_OWNER_TAG_PROP)
                renamed_mats.append((mat, orig_name, orig_logical, orig_owner))
                if _LOGICAL_NAME_PROP in mat:
                    del mat[_LOGICAL_NAME_PROP]
                if _OWNER_TAG_PROP in mat:
                    del mat[_OWNER_TAG_PROP]
                clean_name = target_names.get(mat)
                if clean_name and mat.name != clean_name:
                    mat.name = clean_name

            bpy.data.libraries.write(
                abs_out,
                {scene},
                path_remap="ABSOLUTE",
                fake_user=False,
                compress=False,
            )
    finally:
        for mat, orig_name, orig_logical, orig_owner in reversed(renamed_mats):
            try:
                mat.name = orig_name
            except Exception:
                pass
            if orig_logical is not None:
                mat[_LOGICAL_NAME_PROP] = orig_logical
            if orig_owner is not None:
                mat[_OWNER_TAG_PROP] = orig_owner
        for key, val in saved_scene_props.items():
            scene[key] = val
        for obj, orig_data, orig_data_name, tmp_data, saved_slots in reversed(temp_data_swaps):
            try:
                obj.data = orig_data
                orig_data.name = orig_data_name
                for idx, (sl, sm) in enumerate(saved_slots):
                    if idx < len(obj.material_slots):
                        obj.material_slots[idx].link = sl
                        obj.material_slots[idx].material = sm
            except Exception:
                pass
            _remove_datablock_silently(tmp_data)


def export_scene(
    scene: bpy.types.Scene,
    fmt: str,
    output_path: str,
) -> dict[str, Any]:
    """Export `scene` safely as glb, usdz, or blend (preserving CoatColor vertex colors in glTF2)."""
    if not output_path:
        raise ValueError("export requires a non-empty 'output_path'")

    t0 = time.perf_counter()
    activate_scene(scene)

    fmt_low = str(fmt or "glb").lower()
    abs_out = os.path.abspath(output_path)
    parent = os.path.dirname(abs_out)
    if parent:
        os.makedirs(parent, exist_ok=True)

    if fmt_low in ("glb", "gltf"):
        rewired = _temporarily_rewire_vertex_colors_for_glb(scene)
        try:
            export_fmt = "GLB" if fmt_low == "glb" else "GLTF_SEPARATE"
            with bpy.context.temp_override(scene=scene):
                bpy.ops.export_scene.gltf(filepath=abs_out, export_format=export_fmt)
        finally:
            for nt, orig_from, bc_sock, temp_link in rewired:
                try:
                    nt.links.remove(temp_link)
                except Exception:
                    pass
                nt.links.new(orig_from, bc_sock)
    elif fmt_low in ("usdz", "usd", "usda", "usdc"):
        # Blender 5.2 wm.usd_export does not accept export_textures=True.
        with bpy.context.temp_override(scene=scene):
            bpy.ops.wm.usd_export(filepath=abs_out)
    elif fmt_low == "blend":
        _export_scoped_blend(scene, abs_out)
    else:
        raise ValueError(f"Unsupported export format '{fmt}' (expected 'glb', 'usdz', or 'blend')")

    size_bytes = int(os.path.getsize(abs_out)) if os.path.exists(abs_out) else 0
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "output_path": abs_out,
        "format": fmt_low,
        "bytes": size_bytes,
        "elapsed_ms": elapsed_ms,
    }
