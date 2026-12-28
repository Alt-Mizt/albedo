"""Sub-10ms X-Ray Verification Engine (geometry, visibility, grounding, framing, materials, radiance)."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .utils import (
    activate_scene,
    configure_cycles_metalrt,
    get_material_logical_name,
    load_image_rgba_f32,
    resolve_camera,
)

ALL_CHECKS = ("geometry", "visibility", "grounding", "framing", "materials", "radiance")

_FLOOR_KEYWORDS = ("floor", "ground", "backdrop", "studio", "stage", "cyclorama", "cyc", "terrain")

_NON_COLOR_SOCKETS = {
    "Normal",
    "Bump",
    "Height",
    "Roughness",
    "Metallic",
    "Coat Roughness",
    "Coat Normal",
    "Displacement",
    "Alpha",
    "Specular IOR Level",
    "Anisotropic",
    "Anisotropic Rotation",
    "IOR",
    "Transmission Weight",
    "Coat Weight",
}

_SRGB_COLORSPACES = {
    "srgb",
    "filmic srgb",
    "rec.709",
    "display p3",
    "srgb - display",
}


def _fibonacci_sphere_dirs(n: int = 26) -> list[Vector]:
    """Generate `n` evenly distributed unit direction vectors on S^2."""
    dirs: list[Vector] = []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        y = 1.0 - (2.0 * (i + 0.5)) / n
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden_angle * i
        dirs.append(Vector((math.cos(theta) * r, math.sin(theta) * r, y)).normalized())
    return dirs


_FIB_26 = _fibonacci_sphere_dirs(26)


@dataclass
class _MeshProxy:
    name: str
    obj: bpy.types.Object
    is_floor: bool
    is_transparent: bool
    aabb_min: np.ndarray
    aabb_max: np.ndarray
    dims: np.ndarray
    center: Vector
    radius: float
    world_verts: np.ndarray  # (V, 3) float64
    world_normals: np.ndarray  # (V, 3) float64
    tri_verts: np.ndarray  # (T, 3, 3) float64
    tri_normals: np.ndarray  # (T, 3) float64
    bvh: BVHTree
    non_manifold_edges: int
    boundary_edges: int
    degenerate_faces: int
    sharp_smooth_edges: int
    gentle_smooth_edges: int
    smooth_face_count: int
    max_smooth_dihedral_deg: float
    smooth_face_ratio: float


_FLOOR_ROLES = frozenset({"floor", "ground", "backdrop", "stage", "environment", "cyclorama", "cyc"})
_TRANSPARENT_BSDF_TYPES = frozenset({"BSDF_GLASS", "BSDF_REFRACTION", "BSDF_TRANSPARENT"})


def _is_floor_mesh(
    name: str,
    dims: np.ndarray,
    obj: bpy.types.Object | None = None,
    backdrop_objects: set[str] | None = None,
) -> bool:
    if backdrop_objects and name in backdrop_objects:
        return True
    if obj is not None:
        role = obj.get("albedo_role")
        if isinstance(role, str) and role.strip().lower() in _FLOOR_ROLES:
            return True
        for flag in ("albedo_backdrop", "albedo_ground", "albedo_is_floor", "is_backdrop", "is_ground"):
            if bool(obj.get(flag)):
                return True
    low = name.lower()
    if any(kw in low for kw in _FLOOR_KEYWORDS):
        return True
    if "plane" in low and dims[0] >= 2.0 and dims[1] >= 2.0 and dims[2] < 0.05:
        return True
    return False


def _is_shader_node_transparent(node: bpy.types.Node, depth: int = 0) -> bool:
    if node is None or depth > 6:
        return False
    if node.type in _TRANSPARENT_BSDF_TYPES:
        return True
    if node.type == "BSDF_PRINCIPLED":
        tw = node.inputs.get("Transmission Weight")
        if tw is not None:
            tw_val = _extract_constant_scalar(tw)
            if tw_val is not None and tw_val > 0.5:
                return True
        alpha = node.inputs.get("Alpha")
        if alpha is not None:
            a_val = _extract_constant_scalar(alpha)
            if a_val is not None and a_val < 0.5:
                return True
        return False
    if node.type == "MIX_SHADER":
        fac = node.inputs.get("Fac")
        fac_val = _extract_constant_scalar(fac) if fac is not None else 0.5
        s1 = node.inputs[1].links[0].from_node if len(node.inputs) > 1 and node.inputs[1].is_linked else None
        s2 = node.inputs[2].links[0].from_node if len(node.inputs) > 2 and node.inputs[2].is_linked else None
        t1 = _is_shader_node_transparent(s1, depth + 1) if s1 is not None else False
        t2 = _is_shader_node_transparent(s2, depth + 1) if s2 is not None else False
        if t1 and t2:
            return True
        if fac_val is not None:
            if fac_val > 0.5 and t2:
                return True
            if fac_val < 0.5 and t1:
                return True
    return False


def _is_material_transparent_refractive(mat: bpy.types.Material) -> bool:
    if mat.node_tree is None:
        return False
    nt = mat.node_tree
    for node in nt.nodes:
        if node.type == "OUTPUT_MATERIAL":
            surf = node.inputs.get("Surface")
            if surf is not None and surf.is_linked:
                return _is_shader_node_transparent(surf.links[0].from_node)
    return False


def _is_object_transparent_refractive(obj: bpy.types.Object) -> bool:
    mats = [slot.material for slot in obj.material_slots if slot.material is not None]
    if not mats:
        return False
    return all(_is_material_transparent_refractive(m) for m in mats)


def _aabb_overlap(a_min: np.ndarray, a_max: np.ndarray, b_min: np.ndarray, b_max: np.ndarray, tol: float = 0.0) -> bool:
    return bool(
        (a_min[0] <= b_max[0] + tol and a_max[0] >= b_min[0] - tol)
        and (a_min[1] <= b_max[1] + tol and a_max[1] >= b_min[1] - tol)
        and (a_min[2] <= b_max[2] + tol and a_max[2] >= b_min[2] - tol)
    )


def _build_mesh_proxies(
    scene: bpy.types.Scene,
    depsgraph: bpy.types.Depsgraph,
    need_topology: bool,
    backdrop_objects: set[str] | None = None,
) -> list[_MeshProxy]:
    proxies: list[_MeshProxy] = []
    for obj in sorted(scene.objects, key=lambda o: o.name):
        if obj.type != "MESH" or obj.hide_render or obj.hide_viewport:
            continue
        ev_obj = obj.evaluated_get(depsgraph)
        me = ev_obj.to_mesh()
        try:
            n_verts = len(me.vertices)
            n_polys = len(me.polygons)
            if n_verts == 0 or n_polys == 0:
                continue

            mat = np.array(ev_obj.matrix_world, dtype=np.float64)
            rot = mat[:3, :3]
            trans = mat[:3, 3]

            co_flat = np.empty(n_verts * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co_flat)
            local_verts = co_flat.reshape(n_verts, 3).astype(np.float64, copy=False)
            world_verts = local_verts @ rot.T + trans

            norm_flat = np.empty(n_verts * 3, dtype=np.float32)
            me.vertices.foreach_get("normal", norm_flat)
            local_norms = norm_flat.reshape(n_verts, 3).astype(np.float64, copy=False)
            try:
                inv_t = np.linalg.inv(rot).T
            except np.linalg.LinAlgError:
                inv_t = rot
            wn = local_norms @ inv_t.T
            wn_len = np.linalg.norm(wn, axis=1, keepdims=True)
            wn = np.where(wn_len > 1e-8, wn / np.maximum(wn_len, 1e-8), np.array([0.0, 0.0, 1.0]))

            aabb_min = world_verts.min(axis=0)
            aabb_max = world_verts.max(axis=0)
            dims = aabb_max - aabb_min
            center_np = 0.5 * (aabb_min + aabb_max)
            center = Vector((float(center_np[0]), float(center_np[1]), float(center_np[2])))
            radius = float(0.5 * np.linalg.norm(dims))

            # Triangulated world-space arrays for fast BVHTree + exact piercing tests.
            me.calc_loop_triangles()
            n_tris = len(me.loop_triangles)
            tri_idx = np.empty(n_tris * 3, dtype=np.int32)
            me.loop_triangles.foreach_get("vertices", tri_idx)
            tri_idx = tri_idx.reshape(n_tris, 3)

            tri_verts = world_verts[tri_idx]  # (T, 3, 3)
            e1 = tri_verts[:, 1] - tri_verts[:, 0]
            e2 = tri_verts[:, 2] - tri_verts[:, 0]
            cross = np.cross(e1, e2)
            cross_len = np.linalg.norm(cross, axis=1, keepdims=True)
            tri_normals = np.where(cross_len > 1e-12, cross / np.maximum(cross_len, 1e-12), 0.0)

            bvh = BVHTree.FromPolygons(world_verts.tolist(), tri_idx.tolist(), all_triangles=True)

            non_manifold = 0
            boundary = 0
            degenerate = 0
            sharp_smooth = 0
            gentle_smooth = 0
            smooth_faces = 0
            max_smooth_deg = 0.0
            smooth_ratio = 0.0

            if need_topology:
                bm = bmesh.new()
                try:
                    bm.from_mesh(me)
                    bm.transform(ev_obj.matrix_world)
                    bm.normal_update()
                    total_faces = len(bm.faces)
                    for f in bm.faces:
                        if f.calc_area() < 1e-10:
                            degenerate += 1
                        if f.smooth:
                            smooth_faces += 1
                    smooth_ratio = (smooth_faces / total_faces) if total_faces > 0 else 0.0

                    for e in bm.edges:
                        nf = len(e.link_faces)
                        if nf == 0 or nf > 2:
                            non_manifold += 1
                        elif nf == 1:
                            boundary += 1
                        elif nf == 2:
                            f0, f1 = e.link_faces[0], e.link_faces[1]
                            if f0.smooth and f1.smooth:
                                ang_deg = math.degrees(e.calc_face_angle(0.0))
                                if ang_deg > max_smooth_deg:
                                    max_smooth_deg = ang_deg
                                if ang_deg > 68.0:
                                    sharp_smooth += 1
                                elif ang_deg < 45.0:
                                    gentle_smooth += 1
                finally:
                    bm.free()

            proxies.append(
                _MeshProxy(
                    name=obj.name,
                    obj=obj,
                    is_floor=_is_floor_mesh(obj.name, dims, obj=obj, backdrop_objects=backdrop_objects),
                    is_transparent=_is_object_transparent_refractive(obj),
                    aabb_min=aabb_min,
                    aabb_max=aabb_max,
                    dims=dims,
                    center=center,
                    radius=radius,
                    world_verts=world_verts,
                    world_normals=wn,
                    tri_verts=tri_verts,
                    tri_normals=tri_normals,
                    bvh=bvh,
                    non_manifold_edges=non_manifold,
                    boundary_edges=boundary,
                    degenerate_faces=degenerate,
                    sharp_smooth_edges=sharp_smooth,
                    gentle_smooth_edges=gentle_smooth,
                    smooth_face_count=smooth_faces,
                    max_smooth_dihedral_deg=max_smooth_deg,
                    smooth_face_ratio=smooth_ratio,
                )
            )
        finally:
            ev_obj.to_mesh_clear()
    return proxies


def _check_geometry(
    proxies: list[_MeshProxy],
    issues: list[dict[str, Any]],
) -> dict[str, Any]:
    interpenetrations: list[dict[str, Any]] = []
    mesh_reports: dict[str, dict[str, Any]] = {}
    shelves: list[dict[str, Any]] = []

    # Per-mesh topology & shelf-spike checks.
    for p in proxies:
        mesh_reports[p.name] = {
            "non_manifold_edges": p.non_manifold_edges,
            "boundary_edges": p.boundary_edges,
            "degenerate_faces": p.degenerate_faces,
            "sharp_smooth_edges": p.sharp_smooth_edges,
            "max_smooth_dihedral_deg": round(p.max_smooth_dihedral_deg, 2),
        }
        if p.non_manifold_edges > 0:
            issues.append(
                {
                    "severity": "error",
                    "code": "NON_MANIFOLD_GEOMETRY",
                    "object": p.name,
                    "message": f"Mesh '{p.name}' has {p.non_manifold_edges} non-manifold edges.",
                    "fix_hint": {"action": "cleanup_non_manifold", "object": p.name},
                }
            )
        if p.degenerate_faces > 0:
            issues.append(
                {
                    "severity": "error",
                    "code": "DEGENERATE_FACES",
                    "object": p.name,
                    "message": f"Mesh '{p.name}' has {p.degenerate_faces} zero-area degenerate faces.",
                    "fix_hint": {"action": "dissolve_degenerate", "object": p.name},
                }
            )
        if (
            p.sharp_smooth_edges > 0
            and p.max_smooth_dihedral_deg > 68.0
            and p.smooth_face_count >= 16
            and p.gentle_smooth_edges > 0
        ):
            shelf_info = {
                "object": p.name,
                "sharp_smooth_edges": p.sharp_smooth_edges,
                "max_dihedral_deg": round(p.max_smooth_dihedral_deg, 2),
            }
            shelves.append(shelf_info)
            issues.append(
                {
                    "severity": "error",
                    "code": "SHARP_SHELF_SPIKE",
                    "object": p.name,
                    "message": (
                        f"Smooth-shaded mesh '{p.name}' has {p.sharp_smooth_edges} sharp dihedral "
                        f"'shelf' edge(s) up to {p.max_smooth_dihedral_deg:.1f} deg (> 68 deg)."
                    ),
                    "fix_hint": {
                        "action": "smooth_or_retopologize_shelf",
                        "object": p.name,
                        "max_dihedral_deg": round(p.max_smooth_dihedral_deg, 2),
                    },
                }
            )

    # Pairwise BVHTree overlap -> exact plane-piercing interpenetration check.
    n = len(proxies)
    for i in range(n):
        pa = proxies[i]
        for j in range(i + 1, n):
            pb = proxies[j]
            if not _aabb_overlap(pa.aabb_min, pa.aabb_max, pb.aabb_min, pb.aabb_max, tol=0.0):
                continue
            raw_pairs = pa.bvh.overlap(pb.bvh)
            if not raw_pairs:
                continue

            # Filter pure coplanar/tangent surface touches from genuine piercing interpenetration.
            sample_step = max(1, len(raw_pairs) // 256)
            piercing_pts: list[np.ndarray] = []
            max_depth = 0.0
            piercing_count = 0

            for idx_a, idx_b in raw_pairs[::sample_step]:
                ta = pa.tri_verts[idx_a]
                na = pa.tri_normals[idx_a]
                tb = pb.tri_verts[idx_b]
                nb = pb.tri_normals[idx_b]

                da = (ta - tb[0]) @ nb
                db = (tb - ta[0]) @ na

                # Both triangles must strictly straddle each other's planes to be a true
                # piercing interpenetration (excludes flush resting contact on floors/tables).
                pierce_a = (da.min() < -1e-4) and (da.max() > 1e-4)
                pierce_b = (db.min() < -1e-4) and (db.max() > 1e-4)
                if pierce_a and pierce_b:
                    piercing_count += 1
                    depth_ab = min(abs(float(da.min())), abs(float(da.max())))
                    depth_ba = min(abs(float(db.min())), abs(float(db.max())))
                    d_here = min(depth_ab, depth_ba)
                    if d_here > max_depth:
                        max_depth = d_here
                    piercing_pts.append(0.5 * (ta.mean(axis=0) + tb.mean(axis=0)))

            if piercing_count > 0 and max_depth > 1e-3:
                centroid = np.mean(piercing_pts, axis=0)
                est_piercing = piercing_count * sample_step
                entry = {
                    "object_a": pa.name,
                    "object_b": pb.name,
                    "overlap_tris": len(raw_pairs),
                    "piercing_tris": est_piercing,
                    "centroid": [round(float(c), 4) for c in centroid],
                    "est_depth_m": round(float(max_depth), 4),
                }
                interpenetrations.append(entry)
                # Floor/object deep sinking is also flagged in grounding, but mesh-mesh
                # interpenetration is always reported cleanly here.
                issues.append(
                    {
                        "severity": "error",
                        "code": "INTERPENETRATION",
                        "object": pa.name,
                        "message": (
                            f"Meshes '{pa.name}' and '{pb.name}' interpenetrate "
                            f"({len(raw_pairs)} overlapping tri pairs, ~{max_depth:.3f} m depth)."
                        ),
                        "fix_hint": {
                            "action": "separate_meshes",
                            "object_a": pa.name,
                            "object_b": pb.name,
                            "centroid": entry["centroid"],
                        },
                    }
                )

    return {
        "interpenetrations": interpenetrations,
        "shelves": shelves,
        "meshes": mesh_reports,
    }


def _check_visibility(
    proxies: list[_MeshProxy],
    cam: bpy.types.Object | None,
    issues: list[dict[str, Any]],
) -> dict[str, Any]:
    vis_objects: dict[str, dict[str, Any]] = {}
    buried: list[dict[str, Any]] = []

    if len(proxies) < 2:
        return {"objects": vis_objects, "buried": buried}

    cam_pos = cam.matrix_world.to_translation() if cam is not None else None

    for idx, p in enumerate(proxies):
        if p.is_floor:
            continue

        # Sample up to 16 well-spread surface vertices (nudged slightly outward) + bounding center.
        nv = p.world_verts.shape[0]
        n_surf = min(16, nv)
        step = max(1, nv // n_surf)
        sample_idx = list(range(0, nv, step))[:n_surf]
        sample_pts: list[Vector] = []
        for vi in sample_idx:
            pt = p.world_verts[vi] + p.world_normals[vi] * 1e-4
            sample_pts.append(Vector((float(pt[0]), float(pt[1]), float(pt[2]))))
        sample_pts.append(p.center.copy())

        others = [o for k, o in enumerate(proxies) if k != idx and not o.is_transparent]

        env_hits = 0
        env_total = len(sample_pts) * len(_FIB_26)
        cam_hits = 0
        occluder_counts: Counter[str] = Counter()

        for pt in sample_pts:
            for d in _FIB_26:
                hit_name = None
                best_dist = float("inf")
                for o in others:
                    loc, _norm, _fidx, dist = o.bvh.ray_cast(pt, d)
                    if loc is not None and dist < best_dist:
                        best_dist = dist
                        hit_name = o.name
                if hit_name is not None:
                    env_hits += 1
                    occluder_counts[hit_name] += 1

            if cam_pos is not None:
                to_cam = cam_pos - pt
                cam_dist = to_cam.length
                if cam_dist > 1e-4:
                    cam_dir = to_cam / cam_dist
                    for o in others:
                        loc, _norm, _fidx, dist = o.bvh.ray_cast(pt, cam_dir, cam_dist - 1e-3)
                        if loc is not None:
                            cam_hits += 1
                            occluder_counts[o.name] += 1
                            break

        occ_frac = env_hits / max(env_total, 1)
        cam_occ_frac = (cam_hits / len(sample_pts)) if cam_pos is not None else 0.0
        primary_occluder = occluder_counts.most_common(1)[0][0] if occluder_counts else None

        obj_stat: dict[str, Any] = {
            "occluded_fraction": round(occ_frac, 4),
            "camera_occluded_fraction": round(cam_occ_frac, 4),
            "occluder": primary_occluder,
        }

        if occ_frac >= 0.75 and primary_occluder is not None:
            occ_proxy = next((o for o in others if o.name == primary_occluder), None)
            escape_vec = Vector((0.0, 0.0, 1.0))
            if occ_proxy is not None:
                # Find shortest path out of occluder surface (bias toward camera if nearly concentric).
                near_loc, near_norm, _fidx, near_dist = occ_proxy.bvh.find_nearest(p.center)
                out_dir = p.center - occ_proxy.center
                if out_dir.length < 1e-4 and cam_pos is not None:
                    out_dir = cam_pos - p.center
                if out_dir.length < 1e-4 and near_loc is not None:
                    out_dir = near_loc - p.center
                if out_dir.length < 1e-4:
                    out_dir = Vector((0.0, -1.0, 0.0))
                out_dir.normalize()

                if near_loc is not None and near_dist is not None:
                    # Ensure outward push clears both occluder shell and subject radius.
                    delta = (near_loc - p.center)
                    if delta.length > 1e-5:
                        push_dir = delta.normalized()
                    elif near_norm is not None and near_norm.length > 1e-5:
                        push_dir = near_norm.normalized()
                    else:
                        push_dir = out_dir
                    escape_vec = push_dir * (float(near_dist) + p.radius + 0.02)
                else:
                    escape_vec = out_dir * (occ_proxy.radius + p.radius + 0.02)

            esc_list = [round(float(escape_vec.x), 4), round(float(escape_vec.y), 4), round(float(escape_vec.z), 4)]
            obj_stat["escape_vector"] = esc_list
            buried_entry = {
                "object": p.name,
                "occluded_fraction": round(occ_frac, 4),
                "camera_occluded_fraction": round(cam_occ_frac, 4),
                "occluder": primary_occluder,
                "escape_vector": esc_list,
            }
            buried.append(buried_entry)
            issues.append(
                {
                    "severity": "error",
                    "code": "BURIED_OBJECT",
                    "object": p.name,
                    "message": (
                        f"Object '{p.name}' is buried/occluded ({occ_frac * 100:.1f}% surrounding rays "
                        f"blocked by '{primary_occluder}')."
                    ),
                    "fix_hint": {
                        "action": "translate",
                        "object": p.name,
                        "delta": esc_list,
                        "occluder": primary_occluder,
                    },
                }
            )
        elif cam_pos is not None and cam_occ_frac >= 0.95 and primary_occluder is not None:
            issues.append(
                {
                    "severity": "warning",
                    "code": "CAMERA_OCCLUDED",
                    "object": p.name,
                    "message": (
                        f"Object '{p.name}' is completely hidden from camera by '{primary_occluder}'."
                    ),
                    "fix_hint": {
                        "action": "reposition_or_reframe",
                        "object": p.name,
                        "occluder": primary_occluder,
                    },
                }
            )

        vis_objects[p.name] = obj_stat

    return {"objects": vis_objects, "buried": buried}


def _is_supported_by_other_mesh(p: _MeshProxy, proxies: list[_MeshProxy], tol: float = 0.015) -> bool:
    """Check if `p` is attached to, enclosed by, or resting directly on another non-floor mesh."""
    down = Vector((0.0, 0.0, -1.0))
    # Select up to 12 lowest vertices for downward support raycast.
    order = np.argsort(p.world_verts[:, 2])[:12]
    low_pts = p.world_verts[order]

    for other in proxies:
        if other.name == p.name or other.is_floor:
            continue
        # XY overlap test first.
        if (
            p.aabb_min[0] > other.aabb_max[0] + tol
            or p.aabb_max[0] < other.aabb_min[0] - tol
            or p.aabb_min[1] > other.aabb_max[1] + tol
            or p.aabb_max[1] < other.aabb_min[1] - tol
        ):
            continue
        # Attached / enclosed / overlapping in Z.
        if p.aabb_min[2] <= other.aabb_max[2] + tol and p.aabb_max[2] >= other.aabb_min[2] - tol:
            # Verify proximity via nearest point or downward ray so diagonally separated AABBs don't false-match.
            loc, _n, _fi, dist = other.bvh.find_nearest(p.center)
            if loc is not None and dist <= p.radius + tol:
                return True
            for pt in low_pts:
                origin = Vector((float(pt[0]), float(pt[1]), float(pt[2]) + 1e-3))
                hit_loc, _hn, _hfi, hit_dist = other.bvh.ray_cast(origin, down, tol + 2e-3)
                if hit_loc is not None:
                    return True
    return False


def _check_grounding(
    proxies: list[_MeshProxy],
    ground_z: float,
    issues: list[dict[str, Any]],
) -> dict[str, Any]:
    grounding_objects: dict[str, dict[str, Any]] = {}
    floating: list[dict[str, Any]] = []
    sunk: list[dict[str, Any]] = []

    for p in proxies:
        if p.is_floor:
            continue
        if p.obj.parent is not None and p.obj.parent.type in ("MESH", "ARMATURE"):
            continue

        min_z = float(p.aabb_min[2])
        gap_m = min_z - ground_z
        delta_z = -gap_m
        supported = _is_supported_by_other_mesh(p, proxies)

        status = "grounded"
        if gap_m > 0.015 and not supported:
            status = "floating"
            entry = {
                "object": p.name,
                "min_z": round(min_z, 4),
                "ground_z": round(ground_z, 4),
                "gap_m": round(gap_m, 4),
                "delta_z": round(delta_z, 4),
            }
            floating.append(entry)
            issues.append(
                {
                    "severity": "error",
                    "code": "FLOATING_OBJECT",
                    "object": p.name,
                    "message": (
                        f"Object '{p.name}' floats {gap_m:.4f} m above ground_z={ground_z:.3f} m "
                        f"with no supporting mesh beneath it."
                    ),
                    "fix_hint": {
                        "action": "translate",
                        "object": p.name,
                        "delta": [0.0, 0.0, round(delta_z, 4)],
                        "delta_z": round(delta_z, 4),
                    },
                }
            )
        elif ground_z - min_z > 0.03:
            status = "sunk"
            entry = {
                "object": p.name,
                "min_z": round(min_z, 4),
                "ground_z": round(ground_z, 4),
                "gap_m": round(gap_m, 4),
                "delta_z": round(delta_z, 4),
            }
            sunk.append(entry)
            issues.append(
                {
                    "severity": "error",
                    "code": "SUNK_OBJECT",
                    "object": p.name,
                    "message": (
                        f"Object '{p.name}' is sunk {-gap_m:.4f} m below ground_z={ground_z:.3f} m."
                    ),
                    "fix_hint": {
                        "action": "translate",
                        "object": p.name,
                        "delta": [0.0, 0.0, round(delta_z, 4)],
                        "delta_z": round(delta_z, 4),
                    },
                }
            )
        elif supported and gap_m > 0.015:
            status = "supported"

        grounding_objects[p.name] = {
            "status": status,
            "min_z": round(min_z, 4),
            "gap_m": round(gap_m, 4),
            "delta_z": round(delta_z, 4),
            "supported": supported,
        }

    return {
        "ground_z": round(ground_z, 4),
        "floating": floating,
        "sunk": sunk,
        "objects": grounding_objects,
    }


def _check_framing(
    scene: bpy.types.Scene,
    proxies: list[_MeshProxy],
    cam: bpy.types.Object | None,
    issues: list[dict[str, Any]],
) -> dict[str, Any]:
    if cam is None:
        issues.append(
            {
                "severity": "warning",
                "code": "NO_CAMERA",
                "object": None,
                "message": "Scene has no active camera for framing analysis.",
                "fix_hint": {"action": "set_camera"},
            }
        )
        return {"camera": None, "clipped_edges": [], "subject_coverage_pct": 0.0}

    subjects = [p for p in proxies if not p.is_floor]
    if not subjects:
        subjects = list(proxies)
    if not subjects:
        return {
            "camera": cam.name,
            "x_min": None,
            "x_max": None,
            "y_min": None,
            "y_max": None,
            "clipped_edges": [],
            "subject_coverage_pct": 0.0,
        }

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []

    for p in subjects:
        nv = p.world_verts.shape[0]
        step = max(1, nv // 2048)
        for v in p.world_verts[::step]:
            ndc = world_to_camera_view(scene, cam, Vector((float(v[0]), float(v[1]), float(v[2]))))
            xs.append(float(ndc.x))
            ys.append(float(ndc.y))
            zs.append(float(ndc.z))

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    z_min, z_max = min(zs), max(zs)

    clipped_edges: list[str] = []
    if z_min <= 0.0:
        clipped_edges.append("behind_camera")
    if x_min < 0.0:
        clipped_edges.append("left")
    if x_max > 1.0:
        clipped_edges.append("right")
    if y_min < 0.0:
        clipped_edges.append("bottom")
    if y_max > 1.0:
        clipped_edges.append("top")

    if z_max <= 0.0:
        coverage_pct = 0.0
    else:
        cx0, cx1 = max(0.0, min(1.0, x_min)), max(0.0, min(1.0, x_max))
        cy0, cy1 = max(0.0, min(1.0, y_min)), max(0.0, min(1.0, y_max))
        coverage_pct = max(0.0, cx1 - cx0) * max(0.0, cy1 - cy0) * 100.0

    if z_max <= 0.0 or coverage_pct <= 1e-6:
        issues.append(
            {
                "severity": "error",
                "code": "OUT_OF_FRUSTUM",
                "object": cam.name,
                "message": f"Scene subject is completely outside camera '{cam.name}' frustum.",
                "fix_hint": {"action": "reframe_camera", "camera": cam.name},
            }
        )
    elif clipped_edges:
        issues.append(
            {
                "severity": "warning",
                "code": "FRAMING_CLIPPED",
                "object": cam.name,
                "message": (
                    f"Subject framing clipped on edge(s) {clipped_edges} in camera '{cam.name}' "
                    f"(coverage {coverage_pct:.1f}%)."
                ),
                "fix_hint": {
                    "action": "dolly_out_or_pan",
                    "camera": cam.name,
                    "clipped_edges": clipped_edges,
                },
            }
        )

    return {
        "camera": cam.name,
        "x_min": round(x_min, 4),
        "x_max": round(x_max, 4),
        "y_min": round(y_min, 4),
        "y_max": round(y_max, 4),
        "depth_min": round(z_min, 4),
        "depth_max": round(z_max, 4),
        "clipped_edges": clipped_edges,
        "subject_coverage_pct": round(coverage_pct, 2),
    }


def _rgb_luma(rgb: Any) -> float:
    return 0.2126 * float(rgb[0]) + 0.7152 * float(rgb[1]) + 0.0722 * float(rgb[2])


def _extract_constant_luma(sock: bpy.types.NodeSocket) -> float | None:
    """Return constant luminance if a color socket is unlinked or driven by constant RGB/Mix nodes."""
    if not sock.is_linked:
        return _rgb_luma(sock.default_value[:3])
    from_node = sock.links[0].from_node
    if from_node.type == "RGB":
        return _rgb_luma(from_node.outputs[0].default_value[:3])
    if from_node.type in ("MIX", "MIX_RGB"):
        # Check constant color inputs on Mix node (A/B or Color1/Color2).
        lumas: list[float] = []
        for inp in from_node.inputs:
            if inp.type == "RGBA" and not inp.is_linked:
                lumas.append(_rgb_luma(inp.default_value[:3]))
        if lumas:
            return min(lumas)
    return None


def _extract_constant_scalar(sock: bpy.types.NodeSocket) -> float | None:
    if not sock.is_linked:
        return float(sock.default_value)
    from_node = sock.links[0].from_node
    if from_node.type == "VALUE":
        return float(from_node.outputs[0].default_value)
    return None


def _trace_downstream_non_color_sockets(start_node: bpy.types.Node) -> set[str]:
    """BFS downstream from a TEX_IMAGE node to find any non-color shader/BSDF sockets it feeds."""
    hit_sockets: set[str] = set()
    visited: set[int] = {id(start_node)}
    q: deque[bpy.types.Node] = deque([start_node])

    while q:
        node = q.popleft()
        for out in node.outputs:
            for link in out.links:
                to_node = link.to_node
                to_sock = link.to_socket
                if to_node is None or to_sock is None:
                    continue
                if to_node.type in ("NORMAL_MAP", "BUMP", "DISPLACEMENT", "VECTOR_DISPLACEMENT"):
                    hit_sockets.add(to_node.type)
                if to_sock.name in _NON_COLOR_SOCKETS:
                    hit_sockets.add(to_sock.name)
                if id(to_node) not in visited and to_node.type not in ("BSDF_PRINCIPLED", "OUTPUT_MATERIAL"):
                    visited.add(id(to_node))
                    q.append(to_node)
    return hit_sockets


def _check_materials(
    scene: bpy.types.Scene,
    issues: list[dict[str, Any]],
) -> dict[str, Any]:
    mat_entries: dict[int, tuple[bpy.types.Material, list[bpy.types.Object]]] = {}
    for obj in scene.objects:
        if obj.hide_render or obj.hide_viewport:
            continue
        for slot in obj.material_slots:
            if slot.material is not None:
                ptr = slot.material.as_pointer()
                if ptr not in mat_entries:
                    mat_entries[ptr] = (slot.material, [])
                mat_entries[ptr][1].append(obj)

    reports: dict[str, dict[str, Any]] = {}
    emitted_keys: set[tuple[str, str, str]] = set()

    def _emit(severity: str, code: str, obj_name: str, msg: str, fix_hint: dict[str, Any]) -> None:
        key = (code, obj_name, msg)
        if key in emitted_keys:
            return
        emitted_keys.add(key)
        issues.append(
            {
                "severity": severity,
                "code": code,
                "object": obj_name,
                "message": msg,
                "fix_hint": fix_hint,
            }
        )

    for mat, objs in sorted(
        mat_entries.values(),
        key=lambda item: (get_material_logical_name(item[0]), item[0].name),
    ):
        logical_name = get_material_logical_name(mat)
        mat_issues_local: list[str] = []

        # Collect both authored node_tree and Blender 5.2 flattened InlineShaderNodes tree.
        trees: list[bpy.types.NodeTree] = []
        if mat.node_tree is not None:
            trees.append(mat.node_tree)
        inline_used = False
        if hasattr(bpy.types, "InlineShaderNodes"):
            try:
                isn = bpy.types.InlineShaderNodes.from_material(mat)
                if isn is not None and getattr(isn, "node_tree", None) is not None:
                    trees.append(isn.node_tree)
                    inline_used = True
            except Exception:
                pass

        for nt in trees:
            # 1. Disconnected output check.
            for node in nt.nodes:
                if node.type == "OUTPUT_MATERIAL":
                    surf = node.inputs.get("Surface")
                    vol = node.inputs.get("Volume")
                    if (surf is None or not surf.is_linked) and (vol is None or not vol.is_linked):
                        mat_issues_local.append("DISCONNECTED_SHADER")
                        _emit(
                            "warning",
                            "DISCONNECTED_SHADER",
                            logical_name,
                            f"Material '{logical_name}' has a Material Output node with no Surface/Volume link.",
                            {"action": "link_material_output", "material": logical_name},
                        )

            # 2. Missing / unpacked textures & colorspace checks.
            for node in nt.nodes:
                if node.type != "TEX_IMAGE":
                    continue
                img = node.image
                if img is None:
                    mat_issues_local.append("MISSING_TEXTURE")
                    _emit(
                        "error",
                        "MISSING_TEXTURE",
                        logical_name,
                        f"Material '{logical_name}' has an Image Texture node '{node.name}' with no image assigned.",
                        {"action": "assign_or_remove_texture", "material": logical_name, "node": node.name},
                    )
                    continue

                if img.packed_file is None and img.source in ("FILE", "SEQUENCE", "MOVIE"):
                    abs_path = bpy.path.abspath(img.filepath, library=img.library) if img.filepath else ""
                    if not abs_path or not os.path.exists(abs_path):
                        mat_issues_local.append("MISSING_TEXTURE")
                        _emit(
                            "error",
                            "MISSING_TEXTURE",
                            logical_name,
                            f"Material '{logical_name}' references missing/unpacked image '{img.name}' ({img.filepath}).",
                            {"action": "pack_or_relink_image", "material": logical_name, "image": img.name},
                        )

                cs_name = img.colorspace_settings.name
                non_color_targets = _trace_downstream_non_color_sockets(node)
                if non_color_targets and cs_name.lower() in _SRGB_COLORSPACES:
                    mat_issues_local.append("WRONG_COLORSPACE")
                    _emit(
                        "error",
                        "WRONG_COLORSPACE",
                        logical_name,
                        (
                            f"Material '{logical_name}' feeds '{cs_name}' image '{img.name}' into "
                            f"non-color socket(s) {sorted(non_color_targets)}."
                        ),
                        {
                            "action": "set_colorspace",
                            "material": logical_name,
                            "image": img.name,
                            "colorspace": "Non-Color",
                        },
                    )

            # 3. PBR Coat glare trap on dark albedo.
            for node in nt.nodes:
                if node.type != "BSDF_PRINCIPLED":
                    continue
                coat_sock = node.inputs.get("Coat Weight")
                bc_sock = node.inputs.get("Base Color")
                if coat_sock is None or bc_sock is None:
                    continue
                coat_val = _extract_constant_scalar(coat_sock)
                luma = _extract_constant_luma(bc_sock)
                if coat_val is not None and luma is not None and coat_val > 0.15 and luma < 0.05:
                    mat_issues_local.append("COAT_GLARE_ON_DARK")
                    _emit(
                        "error",
                        "COAT_GLARE_ON_DARK",
                        logical_name,
                        (
                            f"Material '{logical_name}' has dark Base Color (luma={luma:.4f} < 0.05) "
                            f"with Coat Weight={coat_val:.2f} (> 0.15), causing gray specular washout."
                        ),
                        {
                            "action": "set_material_pbr",
                            "material": logical_name,
                            "coat_weight": 0.0,
                        },
                    )

        # 4. glTF2 dropped vertex color lint (check authored node tree against mesh ColorAttributes).
        if mat.node_tree is not None:
            nt = mat.node_tree
            attr_nodes = [
                n for n in nt.nodes if n.type in ("ATTRIBUTE", "VERTEX_COLOR")
            ]
            bsdfs = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]
            if attr_nodes and bsdfs:
                for obj in objs:
                    if obj.type != "MESH" or obj.data is None:
                        continue
                    mesh_color_attrs = {ca.name for ca in obj.data.color_attributes}
                    if not mesh_color_attrs:
                        continue
                    matched_attrs: list[str] = []
                    for an in attr_nodes:
                        aname = getattr(an, "attribute_name", "") or getattr(an, "layer_name", "")
                        if aname in mesh_color_attrs:
                            matched_attrs.append(aname)
                    if not matched_attrs:
                        continue
                    for bsdf in bsdfs:
                        bc = bsdf.inputs.get("Base Color")
                        if bc is not None and bc.is_linked:
                            src_node = bc.links[0].from_node
                            if src_node.type in ("MIX", "MIX_RGB"):
                                mat_issues_local.append("GLTF_DROPPED_VERTEX_COLOR")
                                _emit(
                                    "error",
                                    "GLTF_DROPPED_VERTEX_COLOR",
                                    obj.name,
                                    (
                                        f"Mesh '{obj.name}' uses color attribute(s) {matched_attrs} "
                                        f"in material '{logical_name}', but Principled BSDF.Base Color is fed "
                                        f"by '{src_node.type}' instead of directly by the attribute node "
                                        f"(glTF2 exporter will drop vertex colors)."
                                    ),
                                    {
                                        "action": "wire_attribute_direct_for_gltf",
                                        "object": obj.name,
                                        "material": logical_name,
                                        "attribute": matched_attrs[0],
                                    },
                                )

        reports[logical_name] = {
            "inline_inspected": inline_used,
            "objects": [o.name for o in objs],
            "flags": sorted(set(mat_issues_local)),
        }

    return {"materials": reports, "checked_count": len(reports)}


def _check_radiance_probe(
    scene: bpy.types.Scene,
    cam: bpy.types.Object | None,
    issues: list[dict[str, Any]],
) -> dict[str, Any]:
    if cam is None:
        return {"skipped": True, "reason": "no_camera"}

    # Snapshot render state for clean restoration.
    orig_engine = scene.render.engine
    orig_cam = scene.camera
    orig_rx = scene.render.resolution_x
    orig_ry = scene.render.resolution_y
    orig_pct = scene.render.resolution_percentage
    orig_fp = scene.render.filepath
    orig_fmt = scene.render.image_settings.file_format
    orig_depth = scene.render.image_settings.color_depth
    orig_border = scene.render.use_border
    orig_crop = scene.render.use_crop_to_border
    orig_samples = scene.cycles.samples
    orig_denoise = scene.cycles.use_denoising
    orig_comp = scene.compositing_node_group

    tmpdir = tempfile.mkdtemp(prefix="albedo_rad_probe_")
    exr_path = os.path.join(tmpdir, "probe.exr")
    try:
        configure_cycles_metalrt(scene)
        scene.camera = cam
        scene.render.resolution_x = 64
        scene.render.resolution_y = 64
        scene.render.resolution_percentage = 100
        scene.render.use_border = False
        scene.render.use_crop_to_border = False
        scene.render.filepath = exr_path
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
        scene.cycles.samples = 8
        scene.cycles.use_denoising = False
        scene.compositing_node_group = None

        bpy.ops.render.render(write_still=True, scene=scene.name)
        rgba = load_image_rgba_f32(exr_path)
        rgb = rgba[..., :3]
        luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        max_ch = rgb.max(axis=-1)

        p01 = float(np.percentile(luma, 1))
        p50 = float(np.percentile(luma, 50))
        p99 = float(np.percentile(luma, 99))
        clipped_pct = float(np.mean(max_ch > 4.0) * 100.0)
        crushed_pct = float(np.mean(luma < 0.002) * 100.0)

        if clipped_pct > 15.0:
            issues.append(
                {
                    "severity": "warning",
                    "code": "RADIANCE_CLIPPED",
                    "object": cam.name,
                    "message": f"Radiance probe shows {clipped_pct:.1f}% clipped pixels (> 4.0 linear).",
                    "fix_hint": {"action": "reduce_light_energy_or_exposure"},
                }
            )
        if p99 < 0.01:
            issues.append(
                {
                    "severity": "warning",
                    "code": "RADIANCE_DARK_FRAME",
                    "object": cam.name,
                    "message": f"Radiance probe frame is nearly black (p99={p99:.5f}).",
                    "fix_hint": {"action": "increase_light_energy_or_check_camera"},
                }
            )

        return {
            "res": [64, 64],
            "samples": 8,
            "p01": round(p01, 5),
            "p50": round(p50, 5),
            "p99": round(p99, 5),
            "clipped_pct": round(clipped_pct, 2),
            "crushed_pct": round(crushed_pct, 2),
        }
    finally:
        scene.render.engine = orig_engine
        scene.camera = orig_cam
        scene.render.resolution_x = orig_rx
        scene.render.resolution_y = orig_ry
        scene.render.resolution_percentage = orig_pct
        scene.render.filepath = orig_fp
        scene.render.image_settings.file_format = orig_fmt
        scene.render.image_settings.color_depth = orig_depth
        scene.render.use_border = orig_border
        scene.render.use_crop_to_border = orig_crop
        scene.cycles.samples = orig_samples
        scene.cycles.use_denoising = orig_denoise
        scene.compositing_node_group = orig_comp
        shutil.rmtree(tmpdir, ignore_errors=True)


def verify_scene(
    scene: bpy.types.Scene,
    camera: str | None = None,
    checks: list[str] | None = None,
    ground_z: float = 0.0,
    radiance_probe: bool = False,
    backdrop_objects: list[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Run Albedo's sub-10ms X-Ray verification suite on `scene`."""
    t0 = time.perf_counter()
    depsgraph = activate_scene(scene)
    cam = resolve_camera(scene, camera)

    requested = set(checks) if checks is not None else set(ALL_CHECKS)
    issues: list[dict[str, Any]] = []
    backdrop_set = {str(n) for n in backdrop_objects} if backdrop_objects else None

    need_proxies = bool(requested & {"geometry", "visibility", "grounding", "framing"})
    need_topology = "geometry" in requested
    proxies = (
        _build_mesh_proxies(scene, depsgraph, need_topology=need_topology, backdrop_objects=backdrop_set)
        if need_proxies
        else []
    )

    geom_res = _check_geometry(proxies, issues) if "geometry" in requested else None
    vis_res = _check_visibility(proxies, cam, issues) if "visibility" in requested else None
    ground_res = _check_grounding(proxies, float(ground_z), issues) if "grounding" in requested else None
    frame_res = _check_framing(scene, proxies, cam, issues) if "framing" in requested else None
    mat_res = _check_materials(scene, issues) if "materials" in requested else None
    rad_res = (
        _check_radiance_probe(scene, cam, issues)
        if ("radiance" in requested and radiance_probe)
        else None
    )

    # Rank errors before warnings, deterministic ordering.
    issues.sort(key=lambda item: (0 if item["severity"] == "error" else 1, item["code"], str(item.get("object") or "")))
    errors = sum(1 for item in issues if item["severity"] == "error")
    warnings = sum(1 for item in issues if item["severity"] == "warning")
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "passed": errors == 0,
        "summary": {
            "errors": errors,
            "warnings": warnings,
            "elapsed_ms": elapsed_ms,
        },
        "geometry": geom_res,
        "visibility": vis_res,
        "grounding": ground_res,
        "framing": frame_res,
        "materials": mat_res,
        "radiance": rad_res,
        "issues": issues,
    }
