"""Context-free declarative SceneIR reconciler and compact scene inspector."""

from __future__ import annotations

import math
import time
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector

from .utils import (
    activate_scene,
    assign_object_material,
    compute_object_world_aabb,
    ensure_session_material,
    ensure_unique_object_data,
    get_material_logical_name,
    resolve_scene_object,
)


def _round_list(vals: list[float], ndigits: int = 4) -> list[float]:
    return [round(float(v), ndigits) for v in vals]


def _inspect_evaluated_mesh(obj: bpy.types.Object, evaluated: bpy.types.Object):
    """Read the current dependency graph once. Never retain mesh data across edits."""
    if obj.type != "MESH" or evaluated.type != "MESH" or obj.mode != "OBJECT":
        return None
    mesh = evaluated.data
    if mesh is None or mesh.is_editmode or not mesh.vertices:
        return None
    # Subdivision wrappers can require explicit conversion to a final mesh.
    if any(mod.type in {"SUBSURF", "MULTIRES"} for mod in obj.modifiers):
        return None
    count = len(mesh.vertices)
    coords = np.empty((count, 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", coords.ravel())
    m = np.array(evaluated.matrix_world, dtype=np.float64)
    linear = m[:3, :3]
    offset = m[:3, 3]
    if np.count_nonzero(linear) == np.count_nonzero(linear.diagonal()):
        # Axis-aligned transforms preserve extrema, with endpoint reversal for
        # negative scales. Reduce contiguous coordinates before transforming.
        axes = np.ascontiguousarray(coords.T)
        a = axes.min(axis=1) * linear.diagonal()
        b = axes.max(axis=1) * linear.diagonal()
        lo, hi = np.minimum(a, b), np.maximum(a, b)
    else:
        # Rotation and shear need every vertex, not transformed box corners.
        world = linear @ coords.T.astype(np.float64, copy=False)
        lo, hi = world.min(axis=1), world.max(axis=1)
    polygons = len(mesh.polygons)
    # An n-gon contributes n - 2 triangles even for a concave boundary.
    triangles = len(mesh.loops) - 2 * polygons
    return (lo + offset).tolist(), (hi + offset).tolist(), count, polygons, triangles


def inspect_scene(
    scene: bpy.types.Scene, include_materials: bool = True, *, fast_meshes: bool = False
) -> dict[str, Any]:
    """Return a compact, structured world skeleton for the active session scene."""
    t0 = time.perf_counter()
    depsgraph = activate_scene(scene)

    objects_out: list[dict[str, Any]] = []
    lights_out: list[dict[str, Any]] = []
    cameras_out: list[dict[str, Any]] = []
    used_materials: dict[str, bpy.types.Material] = {}

    total_tris = 0
    total_curves = 0

    for obj in sorted(scene.objects, key=lambda o: o.name):
        ev_obj = obj.evaluated_get(depsgraph)
        measured = _inspect_evaluated_mesh(obj, ev_obj) if fast_meshes else None
        if measured is None:
            aabb_min, aabb_max = compute_object_world_aabb(obj, depsgraph)
        else:
            aabb_min, aabb_max = measured[:2]
        dims = [aabb_max[i] - aabb_min[i] for i in range(3)]

        verts = 0
        polys = 0
        tris = 0
        curves = 0
        mat_names: list[str] = []

        if measured is not None:
            verts, polys, tris = measured[2:]
            total_tris += tris
        elif obj.type == "MESH":
            me = ev_obj.to_mesh()
            try:
                verts = len(me.vertices)
                polys = len(me.polygons)
                me.calc_loop_triangles()
                tris = len(me.loop_triangles)
                total_tris += tris
            finally:
                ev_obj.to_mesh_clear()
        elif obj.type == "CURVES" and ev_obj.data is not None:
            curves = len(ev_obj.data.curves)
            verts = len(ev_obj.data.points)
            total_curves += curves
        elif obj.type == "CURVE" and ev_obj.data is not None:
            curves = len(ev_obj.data.splines)
            total_curves += curves

        for slot in obj.material_slots:
            if slot.material is not None:
                logical = get_material_logical_name(slot.material)
                mat_names.append(logical)
                used_materials[slot.material.name] = slot.material

        entry: dict[str, Any] = {
            "name": obj.name,
            "type": obj.type,
            "location": _round_list(list(obj.location)),
            "rotation_euler": _round_list(list(obj.rotation_euler)),
            "scale": _round_list(list(obj.scale)),
            "world_aabb": [_round_list(aabb_min), _round_list(aabb_max)],
            "dims": _round_list(dims),
            "verts": verts,
            "polys": polys,
            "tris": tris,
            "curves": curves,
            "materials": mat_names,
            "parent": obj.parent.name if obj.parent is not None else None,
            "visible": (not obj.hide_render) and (not obj.hide_viewport),
            "modifiers": [m.name for m in obj.modifiers],
        }
        objects_out.append(entry)

        if obj.type == "LIGHT" and obj.data is not None:
            ld = obj.data
            light_info: dict[str, Any] = {
                "name": obj.name,
                "light_type": ld.type,
                "energy": round(float(ld.energy), 4),
                "color": _round_list(list(ld.color)),
                "location": _round_list(list(obj.location)),
                "lightgroup": getattr(obj, "lightgroup", ""),
            }
            if ld.type == "AREA":
                light_info["size"] = round(float(ld.size), 4)
            elif ld.type == "SUN":
                light_info["size"] = round(float(ld.angle), 4)
            else:
                light_info["size"] = round(float(getattr(ld, "shadow_soft_size", 0.0)), 4)
            lights_out.append(light_info)

        elif obj.type == "CAMERA" and obj.data is not None:
            cd = obj.data
            cameras_out.append(
                {
                    "name": obj.name,
                    "location": _round_list(list(obj.location)),
                    "rotation_euler": _round_list(list(obj.rotation_euler)),
                    "lens": round(float(cd.lens), 3),
                    "fstop": round(float(cd.dof.aperture_fstop), 3) if cd.dof.use_dof else None,
                    "is_active": scene.camera == obj,
                }
            )

    materials_out: list[dict[str, Any]] = []
    if include_materials:
        for _phys_name, mat in sorted(
            used_materials.items(),
            key=lambda kv: (get_material_logical_name(kv[1]), kv[0]),
        ):
            mat_info: dict[str, Any] = {
                "name": get_material_logical_name(mat),
                "users": int(mat.users),
                "textures": [],
            }
            if mat.node_tree is not None:
                bsdf = next(
                    (n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"),
                    None,
                )
                if bsdf is not None:
                    bc = bsdf.inputs.get("Base Color")
                    if bc is not None:
                        mat_info["base_color"] = _round_list(list(bc.default_value[:4]))
                    for key, sock_name in (
                        ("roughness", "Roughness"),
                        ("metallic", "Metallic"),
                        ("coat_weight", "Coat Weight"),
                        ("coat_roughness", "Coat Roughness"),
                        ("emission_strength", "Emission Strength"),
                    ):
                        sock = bsdf.inputs.get(sock_name)
                        if sock is not None:
                            mat_info[key] = round(float(sock.default_value), 4)
                for node in mat.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image is not None:
                        mat_info["textures"].append(
                            {
                                "image": node.image.name,
                                "colorspace": node.image.colorspace_settings.name,
                                "packed": node.image.packed_file is not None,
                            }
                        )
            materials_out.append(mat_info)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "scene_name": scene.name,
        "active_camera": scene.camera.name if scene.camera is not None else None,
        "objects": objects_out,
        "lights": lights_out,
        "cameras": cameras_out,
        "materials": materials_out,
        "total_tris": total_tris,
        "total_curves": total_curves,
        "elapsed_ms": elapsed_ms,
    }


def _link_object_to_scene(scene: bpy.types.Scene, obj: bpy.types.Object) -> None:
    if obj.name not in scene.collection.objects:
        scene.collection.objects.link(obj)


def _assign_material(scene: bpy.types.Scene, obj: bpy.types.Object, mat_name: str | None) -> None:
    if not mat_name:
        return
    mat, _, _ = ensure_session_material(scene, mat_name, for_write=True)
    assign_object_material(obj, mat, 0)


def _apply_object_role(obj: bpy.types.Object, spec: dict[str, Any]) -> None:
    for key in ("role", "albedo_role"):
        if key in spec:
            role = spec[key]
            if role is None or str(role).strip() == "":
                if "albedo_role" in obj:
                    del obj["albedo_role"]
            else:
                obj["albedo_role"] = str(role).strip().lower()
    if "is_backdrop" in spec:
        if spec["is_backdrop"] is None:
            if "albedo_backdrop" in obj:
                del obj["albedo_backdrop"]
        else:
            obj["albedo_backdrop"] = bool(spec["is_backdrop"])


def _op_create_primitive(scene: bpy.types.Scene, spec: dict[str, Any]) -> dict[str, Any]:
    kind = str(spec.get("mesh") or spec.get("primitive") or spec.get("kind") or "cube").lower()
    name = spec.get("name") or f"{kind.capitalize()}"
    size = float(spec.get("size", 2.0))
    radius = float(spec.get("radius", size * 0.5))
    depth = float(spec.get("depth", size))

    bm = bmesh.new()
    default_smooth = False
    try:
        if kind == "cube":
            bmesh.ops.create_cube(bm, size=size)
        elif kind in ("sphere", "uv_sphere", "uvsphere"):
            u_seg = int(spec.get("segments", 32))
            v_seg = int(spec.get("rings", 16))
            bmesh.ops.create_uvsphere(bm, u_segments=u_seg, v_segments=v_seg, radius=radius)
            default_smooth = True
        elif kind in ("icosphere", "ico_sphere"):
            subdiv = int(spec.get("subdivisions", 3))
            bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=radius)
            default_smooth = True
        elif kind == "plane":
            x_seg = int(spec.get("x_segments", 1))
            y_seg = int(spec.get("y_segments", 1))
            # create_grid takes half-extent as size.
            bmesh.ops.create_grid(bm, x_segments=x_seg, y_segments=y_seg, size=size * 0.5)
        elif kind == "cylinder":
            seg = int(spec.get("segments", 32))
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=False,
                segments=seg,
                radius1=radius,
                radius2=radius,
                depth=depth,
            )
            default_smooth = True
        elif kind == "cone":
            seg = int(spec.get("segments", 32))
            r2 = float(spec.get("radius2", 0.0))
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=False,
                segments=seg,
                radius1=radius,
                radius2=r2,
                depth=depth,
            )
            default_smooth = True
        elif kind == "torus":
            major_r = float(spec.get("major_radius", radius))
            minor_r = float(spec.get("minor_radius", radius * 0.25))
            maj_seg = int(spec.get("major_segments", 32))
            min_seg = int(spec.get("minor_segments", 16))
            grid = []
            for i in range(maj_seg):
                theta = (2.0 * math.pi * i) / maj_seg
                ct, st = math.cos(theta), math.sin(theta)
                ring = []
                for j in range(min_seg):
                    phi = (2.0 * math.pi * j) / min_seg
                    r = major_r + minor_r * math.cos(phi)
                    v = bm.verts.new((r * ct, r * st, minor_r * math.sin(phi)))
                    ring.append(v)
                grid.append(ring)
            for i in range(maj_seg):
                ni = (i + 1) % maj_seg
                for j in range(min_seg):
                    nj = (j + 1) % min_seg
                    bm.faces.new((grid[i][j], grid[ni][j], grid[ni][nj], grid[i][nj]))
            default_smooth = True
        else:
            raise ValueError(f"Unsupported primitive mesh type: '{kind}'")

        smooth = bool(spec["smooth"]) if "smooth" in spec else default_smooth
        bm.normal_update()
        for f in bm.faces:
            if smooth and kind in ("cylinder", "cone"):
                # Keep flat end-caps crisp to avoid shading artifacts on cap rims.
                f.smooth = abs(f.normal.z) < 0.85
            else:
                f.smooth = smooth

        existing = scene.objects.get(name)
        if existing is not None and existing.type == "MESH" and spec.get("replace", True):
            if existing.data is None or int(getattr(existing.data, "users", 1)) > 1:
                slot_mats = [slot.material for slot in existing.material_slots]
                slot_links = [slot.link for slot in existing.material_slots]
                mesh = bpy.data.meshes.new(name=f"{name}_Mesh")
                bm.to_mesh(mesh)
                mesh.update()
                existing.data = mesh
                for idx, (sm, sl) in enumerate(zip(slot_mats, slot_links)):
                    assign_object_material(existing, sm, idx)
                    if idx < len(existing.material_slots):
                        existing.material_slots[idx].link = sl
            else:
                mesh = existing.data
                bm.to_mesh(mesh)
                mesh.update()
            obj = existing
            action = "modified"
        else:
            mesh = bpy.data.meshes.new(name=f"{name}_Mesh")
            bm.to_mesh(mesh)
            mesh.update()
            obj = bpy.data.objects.new(name=name, object_data=mesh)
            _link_object_to_scene(scene, obj)
            action = "created"
    finally:
        bm.free()

    if "location" in spec and spec["location"] is not None:
        obj.location = tuple(float(v) for v in spec["location"])
    rot = spec.get("rotation_euler") if "rotation_euler" in spec else spec.get("rotation")
    if rot is not None:
        obj.rotation_euler = Euler(tuple(float(v) for v in rot), "XYZ")
    if "scale" in spec and spec["scale"] is not None:
        sc = spec["scale"]
        if isinstance(sc, (int, float)):
            obj.scale = (float(sc), float(sc), float(sc))
        else:
            obj.scale = tuple(float(v) for v in sc)
    if "parent" in spec and spec["parent"]:
        parent_obj = scene.objects.get(spec["parent"])
        if parent_obj is not None:
            obj.parent = parent_obj
    if "material" in spec and spec["material"]:
        _assign_material(scene, obj, str(spec["material"]))
    _apply_object_role(obj, spec)

    obj.update_tag()
    return {"op": "create_primitive", "object": obj.name, "action": action}


def _op_set_transform(scene: bpy.types.Scene, spec: dict[str, Any]) -> dict[str, Any]:
    obj_name = str(spec["object"])
    obj = resolve_scene_object(scene, obj_name)
    if obj is None:
        raise KeyError(f"Object '{obj_name}' not found in scene '{scene.name}'")
    if "location" in spec and spec["location"] is not None:
        obj.location = tuple(float(v) for v in spec["location"])
    rot = spec.get("rotation_euler") if "rotation_euler" in spec else spec.get("rotation")
    if rot is not None:
        obj.rotation_euler = Euler(tuple(float(v) for v in rot), "XYZ")
    if "scale" in spec and spec["scale"] is not None:
        sc = spec["scale"]
        if isinstance(sc, (int, float)):
            obj.scale = (float(sc), float(sc), float(sc))
        else:
            obj.scale = tuple(float(v) for v in sc)
    if "parent" in spec:
        parent_name = spec["parent"]
        obj.parent = scene.objects.get(parent_name) if parent_name else None
    if "hide_render" in spec and spec["hide_render"] is not None:
        obj.hide_render = bool(spec["hide_render"])
    if "hide_viewport" in spec and spec["hide_viewport"] is not None:
        obj.hide_viewport = bool(spec["hide_viewport"])
    _apply_object_role(obj, spec)
    obj.update_tag()
    return {"op": "set_transform", "object": obj.name, "action": "modified"}


def _op_set_light(scene: bpy.types.Scene, spec: dict[str, Any]) -> dict[str, Any]:
    obj_name = str(spec["object"])
    light_type = str(spec.get("light_type", "AREA")).upper()
    obj = resolve_scene_object(scene, obj_name)
    if obj is None:
        ld = bpy.data.lights.new(name=f"{obj_name}_Data", type=light_type)
        obj = bpy.data.objects.new(name=obj_name, object_data=ld)
        _link_object_to_scene(scene, obj)
        action = "created"
    else:
        if obj.type != "LIGHT":
            raise TypeError(f"Object '{obj_name}' is of type '{obj.type}', not 'LIGHT'")
        ld = ensure_unique_object_data(obj)
        if "light_type" in spec and spec["light_type"] is not None:
            ld.type = light_type
        action = "modified"

    if "energy" in spec and spec["energy"] is not None:
        ld.energy = float(spec["energy"])
    if "color" in spec and spec["color"] is not None:
        col = spec["color"]
        ld.color = (float(col[0]), float(col[1]), float(col[2]))
    if "size" in spec and spec["size"] is not None:
        sz = float(spec["size"])
        if ld.type == "AREA":
            ld.size = sz
        elif ld.type == "SUN":
            ld.angle = sz
        elif hasattr(ld, "shadow_soft_size"):
            ld.shadow_soft_size = sz
    if "size_y" in spec and spec["size_y"] is not None and ld.type == "AREA":
        ld.shape = "RECTANGLE"
        ld.size_y = float(spec["size_y"])
    if "location" in spec and spec["location"] is not None:
        obj.location = tuple(float(v) for v in spec["location"])
    if "target" in spec and spec["target"] is not None:
        direction = Vector(tuple(float(v) for v in spec["target"])) - Vector(obj.location)
        if direction.length > 1e-6:
            obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler("XYZ")
    else:
        rot = spec.get("rotation_euler") if "rotation_euler" in spec else spec.get("rotation")
        if rot is not None:
            obj.rotation_euler = Euler(tuple(float(v) for v in rot), "XYZ")
    if "lightgroup" in spec and spec["lightgroup"] is not None:
        obj.lightgroup = str(spec["lightgroup"])

    obj.update_tag()
    return {"op": "set_light", "object": obj.name, "action": action}


def _op_set_camera(scene: bpy.types.Scene, spec: dict[str, Any]) -> dict[str, Any]:
    obj_name = str(spec.get("object", "Camera"))
    obj = resolve_scene_object(scene, obj_name)
    if obj is None:
        cd = bpy.data.cameras.new(name=f"{obj_name}_Data")
        obj = bpy.data.objects.new(name=obj_name, object_data=cd)
        _link_object_to_scene(scene, obj)
        action = "created"
    else:
        if obj.type != "CAMERA":
            raise TypeError(f"Object '{obj_name}' is of type '{obj.type}', not 'CAMERA'")
        cd = ensure_unique_object_data(obj)
        action = "modified"

    if "location" in spec and spec["location"] is not None:
        obj.location = tuple(float(v) for v in spec["location"])

    target_vec = None
    if "target" in spec and spec["target"] is not None:
        target_vec = Vector(tuple(float(v) for v in spec["target"]))
        direction = target_vec - Vector(obj.location)
        if direction.length > 1e-6:
            obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler("XYZ")
    else:
        rot = spec.get("rotation_euler") if "rotation_euler" in spec else spec.get("rotation")
        if rot is not None:
            obj.rotation_euler = Euler(tuple(float(v) for v in rot), "XYZ")

    if "lens" in spec and spec["lens"] is not None:
        cd.lens = float(spec["lens"])
    if "sensor_width" in spec and spec["sensor_width"] is not None:
        cd.sensor_width = float(spec["sensor_width"])
    if "clip_start" in spec and spec["clip_start"] is not None:
        cd.clip_start = float(spec["clip_start"])
    if "clip_end" in spec and spec["clip_end"] is not None:
        cd.clip_end = float(spec["clip_end"])
    if "fstop" in spec:
        fstop = spec["fstop"]
        if fstop is None:
            cd.dof.use_dof = False
        else:
            cd.dof.use_dof = True
            cd.dof.aperture_fstop = float(fstop)
            if "focus_distance" in spec and spec["focus_distance"] is not None:
                cd.dof.focus_distance = float(spec["focus_distance"])
            elif target_vec is not None:
                cd.dof.focus_distance = max(0.01, float((target_vec - Vector(obj.location)).length))

    if spec.get("active", scene.camera is None):
        scene.camera = obj

    obj.update_tag()
    return {"op": "set_camera", "object": obj.name, "action": action}


def _op_set_material_pbr(scene: bpy.types.Scene, spec: dict[str, Any]) -> dict[str, Any]:
    mat_name = str(spec["material"])
    mat, bsdf, existed = ensure_session_material(scene, mat_name, for_write=True)

    if "base_color" in spec and spec["base_color"] is not None:
        bc = list(spec["base_color"])
        if len(bc) == 3:
            bc.append(1.0)
        bsdf.inputs["Base Color"].default_value = tuple(float(v) for v in bc[:4])

    scalar_map = (
        ("roughness", "Roughness"),
        ("metallic", "Metallic"),
        ("coat_weight", "Coat Weight"),
        ("coat_roughness", "Coat Roughness"),
        ("emission_strength", "Emission Strength"),
        ("ior", "IOR"),
        ("alpha", "Alpha"),
        ("subsurface_weight", "Subsurface Weight"),
        ("specular_ior_level", "Specular IOR Level"),
        ("transmission_weight", "Transmission Weight"),
    )
    for key, sock_name in scalar_map:
        if key in spec and spec[key] is not None and sock_name in bsdf.inputs:
            bsdf.inputs[sock_name].default_value = float(spec[key])

    if "emission_color" in spec and spec["emission_color"] is not None:
        ec = list(spec["emission_color"])
        if len(ec) == 3:
            ec.append(1.0)
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = tuple(float(v) for v in ec[:4])

    if "object" in spec and spec["object"]:
        obj = resolve_scene_object(scene, str(spec["object"]))
        if obj is not None:
            assign_object_material(obj, mat, 0)

    return {
        "op": "set_material_pbr",
        "material": get_material_logical_name(mat),
        "action": "modified" if existed else "created",
    }


def _op_create_mesh_bulk(scene: bpy.types.Scene, spec: dict[str, Any]) -> dict[str, Any]:
    name = str(spec["name"])
    if "verts_flat" in spec and spec["verts_flat"] is not None:
        verts_flat = np.asarray(spec["verts_flat"], dtype=np.float32).ravel()
    elif "verts" in spec and spec["verts"] is not None:
        verts_flat = np.asarray(spec["verts"], dtype=np.float32).ravel()
    else:
        raise ValueError("create_mesh_bulk requires 'verts_flat' or 'verts'")

    if verts_flat.size % 3 != 0:
        raise ValueError(f"verts_flat length ({verts_flat.size}) must be a multiple of 3")
    n_verts = verts_flat.size // 3

    faces = spec.get("faces") or []
    mesh = bpy.data.meshes.new(name=f"{name}_Mesh")
    mesh.vertices.add(n_verts)
    if n_verts > 0:
        mesh.vertices.foreach_set("co", verts_flat)

    n_faces = len(faces)
    if n_faces > 0:
        loop_totals = np.array([len(f) for f in faces], dtype=np.int32)
        loop_starts = np.empty(n_faces, dtype=np.int32)
        loop_starts[0] = 0
        if n_faces > 1:
            np.cumsum(loop_totals[:-1], out=loop_starts[1:])
        flat_loops = np.fromiter(
            (int(idx) for f in faces for idx in f),
            dtype=np.int32,
            count=int(loop_totals.sum()),
        )
        mesh.loops.add(int(flat_loops.size))
        mesh.loops.foreach_set("vertex_index", flat_loops)
        mesh.polygons.add(n_faces)
        mesh.polygons.foreach_set("loop_start", loop_starts)
        mesh.polygons.foreach_set("loop_total", loop_totals)
        # Explicitly write use_smooth (Blender 5.2 omits sharp_face by default, which reads as smooth).
        mesh.polygons.foreach_set(
            "use_smooth",
            np.full(n_faces, bool(spec.get("smooth", False)), dtype=bool),
        )

    mesh.update(calc_edges=True)
    mesh.validate(verbose=False)

    # Optional bulk vertex color attributes: {attr_name: flat_rgba_list}
    vcols = spec.get("vertex_colors")
    if isinstance(vcols, dict):
        for attr_name, rgba_flat in vcols.items():
            arr = np.asarray(rgba_flat, dtype=np.float32).ravel()
            domain = "POINT" if arr.size == n_verts * 4 else "CORNER"
            attr = mesh.color_attributes.new(name=str(attr_name), type="FLOAT_COLOR", domain=domain)
            attr.data.foreach_set("color", arr)

    existing = scene.objects.get(name)
    if existing is not None and existing.type == "MESH" and spec.get("replace", True):
        old_mesh = existing.data
        existing.data = mesh
        if old_mesh is not None and old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
        obj = existing
        action = "modified"
    else:
        obj = bpy.data.objects.new(name=name, object_data=mesh)
        _link_object_to_scene(scene, obj)
        action = "created"

    if "location" in spec and spec["location"] is not None:
        obj.location = tuple(float(v) for v in spec["location"])
    rot = spec.get("rotation_euler") if "rotation_euler" in spec else spec.get("rotation")
    if rot is not None:
        obj.rotation_euler = Euler(tuple(float(v) for v in rot), "XYZ")
    if "scale" in spec and spec["scale"] is not None:
        sc = spec["scale"]
        obj.scale = (float(sc), float(sc), float(sc)) if isinstance(sc, (int, float)) else tuple(float(v) for v in sc)
    if "material" in spec and spec["material"]:
        _assign_material(scene, obj, str(spec["material"]))
    _apply_object_role(obj, spec)

    obj.update_tag()
    return {
        "op": "create_mesh_bulk",
        "object": obj.name,
        "verts": n_verts,
        "faces": n_faces,
        "action": action,
    }


def _get_or_create_fcurve(
    obj: bpy.types.Object,
    data_path: str,
    index: int,
) -> bpy.types.FCurve:
    """Acquire an FCurve using Blender 5.2 slotted Actions (with legacy fallback)."""
    if obj.animation_data is None:
        obj.animation_data_create()
    ad = obj.animation_data
    act = ad.action
    if act is None:
        act = bpy.data.actions.new(name=f"{obj.name}_Action")
        ad.action = act

    if hasattr(act, "slots"):
        slot = ad.action_slot
        if slot is None:
            slot = act.slots.new(id_type="OBJECT", name=obj.name)
            ad.action_slot = slot
        layer = act.layers[0] if len(act.layers) > 0 else act.layers.new("Layer")
        strip = layer.strips[0] if len(layer.strips) > 0 else layer.strips.new(type="KEYFRAME")
        cb = strip.channelbag(slot, ensure=True)
        fc = cb.fcurves.find(data_path, index=index)
        if fc is None:
            fc = cb.fcurves.new(data_path, index=index)
        return fc

    fc = act.fcurves.find(data_path, index=index)
    if fc is None:
        fc = act.fcurves.new(data_path, index=index)
    return fc


def _op_set_fcurve_bulk(scene: bpy.types.Scene, spec: dict[str, Any]) -> dict[str, Any]:
    obj_name = str(spec["object"])
    obj = resolve_scene_object(scene, obj_name)
    if obj is None:
        raise KeyError(f"Object '{obj_name}' not found in scene '{scene.name}'")
    data_path = str(spec["data_path"])
    index = int(spec.get("index", 0))
    frames = np.asarray(spec["frames"], dtype=np.float32).ravel()
    values = np.asarray(spec["values"], dtype=np.float32).ravel()
    if frames.size != values.size:
        raise ValueError(f"frames ({frames.size}) and values ({values.size}) length mismatch")

    fc = _get_or_create_fcurve(obj, data_path, index)
    if len(fc.keyframe_points) > 0:
        fc.keyframe_points.clear()

    n = int(frames.size)
    if n > 0:
        # Sort by frame so single bulk foreach_set stays monotonic without O(N^2) re-sorting.
        order = np.argsort(frames, kind="stable")
        co = np.empty(n * 2, dtype=np.float32)
        co[0::2] = frames[order]
        co[1::2] = values[order]
        fc.keyframe_points.add(n)
        fc.keyframe_points.foreach_set("co", co)
        interp = spec.get("interpolation")
        if interp:
            interp_upper = str(interp).upper()
            for kp in fc.keyframe_points:
                kp.interpolation = interp_upper
        fc.update()

    obj.update_tag()
    return {
        "op": "set_fcurve_bulk",
        "object": obj.name,
        "data_path": data_path,
        "index": index,
        "keyframes": n,
        "action": "modified",
    }


def _op_delete_object(scene: bpy.types.Scene, spec: dict[str, Any]) -> dict[str, Any]:
    obj_name = str(spec["object"])
    obj = resolve_scene_object(scene, obj_name)
    if obj is None:
        return {"op": "delete_object", "object": obj_name, "action": "missing"}
    if scene.camera == obj:
        scene.camera = None
    bpy.data.objects.remove(obj, do_unlink=True)
    return {"op": "delete_object", "object": obj_name, "action": "deleted"}


def _op_exec_safe(
    scene: bpy.types.Scene,
    spec: dict[str, Any],
    allow_exec_safe: bool,
) -> dict[str, Any]:
    if not allow_exec_safe:
        raise PermissionError("exec_safe is disabled in strict sandbox mode")
    code = str(spec.get("code", ""))
    ns: dict[str, Any] = {"bpy": bpy, "bmesh": bmesh, "np": np, "scene": scene}
    exec(code, {"__builtins__": __builtins__}, ns)
    return {"op": "exec_safe", "action": "executed"}


def apply_ir(
    scene: bpy.types.Scene,
    ops: list[dict[str, Any]],
    allow_exec_safe: bool = False,
) -> dict[str, Any]:
    """Apply a list of declarative context-free SceneIR operations to `scene`."""
    t0 = time.perf_counter()
    activate_scene(scene)

    created: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []
    results: list[dict[str, Any]] = []

    for idx, raw_op in enumerate(ops):
        if not isinstance(raw_op, dict):
            raise ValueError(f"SceneIR op at index {idx} must be an object")
        op_name = str(raw_op.get("op") or raw_op.get("type") or "").strip()
        if not op_name:
            raise ValueError(f"SceneIR op at index {idx} missing 'op' field")

        if op_name == "create_primitive":
            res = _op_create_primitive(scene, raw_op)
        elif op_name == "set_transform":
            res = _op_set_transform(scene, raw_op)
        elif op_name == "set_light":
            res = _op_set_light(scene, raw_op)
        elif op_name == "set_camera":
            res = _op_set_camera(scene, raw_op)
        elif op_name == "set_material_pbr":
            res = _op_set_material_pbr(scene, raw_op)
        elif op_name == "create_mesh_bulk":
            res = _op_create_mesh_bulk(scene, raw_op)
        elif op_name == "set_fcurve_bulk":
            res = _op_set_fcurve_bulk(scene, raw_op)
        elif op_name == "delete_object":
            res = _op_delete_object(scene, raw_op)
        elif op_name == "exec_safe":
            res = _op_exec_safe(scene, raw_op, allow_exec_safe)
        else:
            raise ValueError(f"Unknown SceneIR op '{op_name}' at index {idx}")

        results.append(res)
        act = res.get("action")
        target = res.get("object") or res.get("material")
        if target:
            if act == "created":
                created.append(target)
            elif act == "modified":
                modified.append(target)
            elif act == "deleted":
                deleted.append(target)

    if len(scene.view_layers) > 0:
        scene.view_layers[0].update()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "applied": len(results),
        "created": created,
        "modified": modified,
        "deleted": deleted,
        "results": results,
        "elapsed_ms": elapsed_ms,
    }
