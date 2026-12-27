"""Persistent MetalRT Cycles/EEVEE renderer, auto-projected ROI crop renderer, and safe exporter."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from typing import Any

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from .shm import write_shm_frame
from .utils import (
    activate_scene,
    configure_cycles_metalrt,
    is_metalrt_active,
    load_image_rgba_f32,
    resolve_camera,
)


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
) -> dict[str, Any]:
    """Render `scene` using persistent MetalRT Cycles or EEVEE."""
    if not output_path and not shm_out:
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

    try:
        scene.camera = cam
        scene.render.resolution_x = int(res[0])
        scene.render.resolution_y = int(res[1])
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
            if hasattr(scene, "cycles_curves"):
                shape_val = str(curve_shape or "RIBBONS").upper()
                if shape_val in ("RIBBONS", "THICK"):
                    scene.cycles_curves.shape = shape_val
        else:
            scene.render.engine = "BLENDER_EEVEE"
            if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = int(samples)

        bpy.ops.render.render(write_still=True, scene=scene.name)

        shm_info: dict[str, Any] | None = None
        if shm_out:
            rgba = load_image_rgba_f32(render_target)
            shm_info = write_shm_frame(rgba, prefix="render")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        result: dict[str, Any] = {
            "output_path": abs_out,
            "elapsed_ms": elapsed_ms,
            "res": [int(res[0]), int(res[1])],
            "samples": int(samples),
            "engine": eng_norm,
            "metalrt": metalrt if eng_norm == "CYCLES" else False,
        }
        if shm_info is not None:
            result["shm_path"] = shm_info["shm_path"]
            result["shm_bytes"] = shm_info["shm_bytes"]
        return result
    finally:
        scene.camera = orig_cam
        scene.render.use_border = orig_border
        scene.render.use_crop_to_border = orig_crop
        scene.render.filepath = orig_fp
        scene.render.image_settings.file_format = orig_fmt
        scene.render.image_settings.color_depth = orig_depth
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
) -> dict[str, Any]:
    """Project `object_name` into camera NDC, pad by `pad`, and render ONLY the cropped ROI."""
    if not output_path and not shm_out:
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

        bpy.ops.render.render(write_still=True, scene=scene.name)

        shm_info: dict[str, Any] | None = None
        if shm_out:
            rgba = load_image_rgba_f32(render_target)
            shm_info = write_shm_frame(rgba, prefix=f"roi_{object_name}")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        crop_w = max(1, int(round((b_max_x - b_min_x) * res_x)))
        crop_h = max(1, int(round((b_max_y - b_min_y) * res_y)))
        pixel_fraction = float((b_max_x - b_min_x) * (b_max_y - b_min_y))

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
        bpy.ops.wm.save_as_mainfile(filepath=abs_out, copy=True)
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
