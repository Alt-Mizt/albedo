"""Compact VLM scene skeleton compressor and read-only datablock impact analyzer."""

from __future__ import annotations

import json
import math
import time
from typing import Any

import bpy
from mathutils import Vector

from .utils import (
    activate_scene,
    get_material_logical_name,
    resolve_scene_material,
    resolve_scene_object,
)

_GEOM_TYPES = frozenset({"MESH", "CURVES", "CURVE", "SURFACE", "FONT", "META", "VOLUME", "GREASEPENCIL"})
_DEFORMER_TYPES = frozenset({"ARMATURE", "LATTICE"})


def _fast_object_counts(obj: bpy.types.Object) -> tuple[int, int]:
    """Return (tris, curves) in O(1) without calling to_mesh() or calc_loop_triangles()."""
    data = obj.data
    if data is None:
        return 0, 0
    if obj.type == "MESH":
        n_polys = len(data.polygons)
        if n_polys == 0:
            return 0, 0
        # Exact triangle count for arbitrary polygonal meshes: sum(k_i - 2) = len(loops) - 2 * len(polygons).
        tris = max(0, len(data.loops) - 2 * n_polys)
        return tris, 0
    if obj.type == "CURVES":
        return 0, len(data.curves)
    if obj.type == "CURVE":
        return 0, len(data.splines)
    return 0, 0


def _fast_world_aabb(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Compute world-space ([min_xyz], [max_xyz], [dims_xyz]) from cached 8-corner bound_box."""
    ev_obj = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
    mat = ev_obj.matrix_world
    bb = getattr(ev_obj, "bound_box", None)
    if bb and obj.type in _GEOM_TYPES:
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for corner in bb:
            p = mat @ Vector(corner)
            xs.append(float(p.x))
            ys.append(float(p.y))
            zs.append(float(p.z))
        lo = [min(xs), min(ys), min(zs)]
        hi = [max(xs), max(ys), max(zs)]
        dims = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]
        return lo, hi, dims
    loc = mat.to_translation()
    pt = [float(loc.x), float(loc.y), float(loc.z)]
    return pt, list(pt), [0.0, 0.0, 0.0]


def _round3(vals: list[float]) -> list[float]:
    return [round(float(v), 3) for v in vals]


def _collect_collections(scene: bpy.types.Scene) -> list[dict[str, Any]]:
    root = scene.collection
    if root is None:
        return []
    cols: list[dict[str, Any]] = []
    all_cols = [root, *list(root.children_recursive)]
    for col in all_cols:
        cnt = len(col.objects)
        if cnt > 0:
            cols.append({"name": col.name, "object_count": cnt})
    if not cols:
        cols.append({"name": root.name, "object_count": 0})
    return cols


def build_scene_skeleton(
    scene: bpy.types.Scene,
    max_objects: int = 128,
    max_tokens: int | None = 380,
) -> dict[str, Any]:
    """Compress `scene` into a compact (<400-token) structured summary for VLM/agent context."""
    t0 = time.perf_counter()
    depsgraph = activate_scene(scene)

    all_objs = list(scene.objects)
    object_count = len(all_objs)
    active_cam = scene.camera

    total_tris = 0
    total_curves = 0
    light_count = 0
    camera_count = 0

    env_min = [math.inf, math.inf, math.inf]
    env_max = [-math.inf, -math.inf, -math.inf]
    fallback_min = [math.inf, math.inf, math.inf]
    fallback_max = [-math.inf, -math.inf, -math.inf]

    children_map: dict[str, list[str]] = {}
    for obj in all_objs:
        if obj.parent is not None and obj.parent.name in scene.objects:
            children_map.setdefault(obj.parent.name, []).append(obj.name)
    for ch_list in children_map.values():
        ch_list.sort()

    records: list[tuple[tuple[int, float, str], dict[str, Any]]] = []
    for obj in all_objs:
        tris, curves = _fast_object_counts(obj)
        total_tris += tris
        total_curves += curves
        if obj.type == "LIGHT":
            light_count += 1
        elif obj.type == "CAMERA":
            camera_count += 1

        visible = (not obj.hide_viewport) and (not obj.hide_render)
        lo, hi, dims = _fast_world_aabb(obj, depsgraph)
        if visible:
            if obj.type in _GEOM_TYPES:
                for ax in range(3):
                    if lo[ax] < env_min[ax]:
                        env_min[ax] = lo[ax]
                    if hi[ax] > env_max[ax]:
                        env_max[ax] = hi[ax]
            else:
                for ax in range(3):
                    if lo[ax] < fallback_min[ax]:
                        fallback_min[ax] = lo[ax]
                    if hi[ax] > fallback_max[ax]:
                        fallback_max[ax] = hi[ax]

        mat_names = [slot.material.name for slot in obj.material_slots if slot.material is not None]
        mod_types = [mod.type for mod in obj.modifiers]
        ch_names = children_map.get(obj.name, [])
        parent_name = obj.parent.name if (obj.parent is not None and obj.parent.name in scene.objects) else None

        # Compact entry: omit empty/null optional fields so more objects fit inside <400 tokens.
        entry: dict[str, Any] = {
            "name": obj.name,
            "type": obj.type,
        }
        if parent_name is not None:
            entry["parent"] = parent_name
        if obj.type in _GEOM_TYPES or any(abs(d) > 1e-6 for d in dims):
            entry["dims"] = _round3(dims)
        if mat_names:
            entry["materials"] = mat_names
        if mod_types:
            entry["modifiers"] = mod_types
        if ch_names:
            entry["children"] = ch_names[:16]

        complexity = float(tris + curves)
        diag = math.sqrt(dims[0] * dims[0] + dims[1] * dims[1] + dims[2] * dims[2])
        is_root = parent_name is None

        # Priority tiers: active camera & root assemblies, hero meshes/curves, lights/cameras, other roots, minor children.
        if active_cam is not None and obj == active_cam:
            tier = 0
            score = -1e12
        elif is_root and ch_names:
            tier = 0
            score = -float(len(ch_names))
        elif obj.type in ("MESH", "CURVES", "CURVE") and complexity >= 10_000:
            tier = 1
            score = -complexity
        elif obj.type in ("CAMERA", "LIGHT"):
            tier = 2
            energy = float(getattr(obj.data, "energy", 0.0)) if obj.type == "LIGHT" and obj.data else 0.0
            score = -energy
        elif is_root:
            tier = 3
            score = -(complexity + diag * 100.0)
        else:
            tier = 4
            score = -(complexity + diag * 100.0)

        records.append(((tier, score, obj.name), entry))

    records.sort(key=lambda item: item[0])

    if math.isfinite(env_min[0]):
        world_envelope = [_round3(env_min), _round3(env_max)]
    elif math.isfinite(fallback_min[0]):
        world_envelope = [_round3(fallback_min), _round3(fallback_max)]
    else:
        world_envelope = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    collections = _collect_collections(scene)
    limit = max(0, int(max_objects))
    char_budget = (int(max_tokens) * 4) if (max_tokens is not None and int(max_tokens) > 0) else None

    result: dict[str, Any] = {
        "scene": scene.name,
        "object_count": object_count,
        "total_tris": total_tris,
        "total_curves": total_curves,
        "light_count": light_count,
        "camera_count": camera_count,
        "world_envelope": world_envelope,
        "collections": collections,
        "hierarchy": [],
        "truncated": False,
        "approx_tokens": 0,
        "elapsed_ms": 0.0,
    }

    hierarchy: list[dict[str, Any]] = []
    if char_budget is None:
        hierarchy = [entry for _, entry in records[:limit]]
    else:
        # Reserve tiny overhead for final approx_tokens/elapsed_ms digits and closing brackets.
        base_len = len(json.dumps(result, separators=(",", ":"))) + 16
        used_len = base_len
        for _, entry in records[:limit]:
            entry_len = len(json.dumps(entry, separators=(",", ":"))) + (1 if hierarchy else 0)
            if hierarchy and (used_len + entry_len) > char_budget:
                break
            hierarchy.append(entry)
            used_len += entry_len

    result["hierarchy"] = hierarchy
    result["truncated"] = len(hierarchy) < object_count
    result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

    # Compute exact compact token estimate (1 token ~ 4 UTF-8 chars).
    for _ in range(2):
        encoded_len = len(json.dumps(result, separators=(",", ":")))
        result["approx_tokens"] = max(1, encoded_len // 4)

    return result


def _modifier_references_id(mod: bpy.types.Modifier, target_id: bpy.types.ID) -> bool:
    """Return True if `mod` references `target_id` via any pointer property or GN input."""
    bl_rna = getattr(mod, "bl_rna", None)
    if bl_rna is not None:
        for prop in bl_rna.properties:
            if prop.type != "POINTER" or prop.identifier in ("rna_type", "node_group"):
                continue
            try:
                if getattr(mod, prop.identifier, None) == target_id:
                    return True
            except Exception:
                continue

    if mod.type == "NODES":
        props = getattr(mod, "properties", None)
        inps = getattr(props, "inputs", None) if props is not None else None
        ng = getattr(mod, "node_group", None)
        if inps is not None and ng is not None and hasattr(ng, "interface"):
            for item in ng.interface.items_tree:
                if getattr(item, "item_type", None) != "SOCKET" or getattr(item, "in_out", None) != "INPUT":
                    continue
                sprop = getattr(inps, item.identifier, None)
                if sprop is not None and hasattr(sprop, "value"):
                    try:
                        if sprop.value == target_id:
                            return True
                    except Exception:
                        pass
        if ng is not None:
            for node in ng.nodes:
                for inp in node.inputs:
                    dv = getattr(inp, "default_value", None)
                    if dv == target_id:
                        return True
    return False


def _constraints_reference_object(obj: bpy.types.Object, target_obj: bpy.types.Object) -> bool:
    for con in obj.constraints:
        if getattr(con, "target", None) == target_obj:
            return True
        if getattr(con, "pole_target", None) == target_obj:
            return True
        sub_targets = getattr(con, "targets", None)
        if sub_targets is not None:
            for st in sub_targets:
                if getattr(st, "target", None) == target_obj:
                    return True
    return False


def _drivers_reference_id(id_block: Any, target_id: bpy.types.ID) -> bool:
    ad = getattr(id_block, "animation_data", None)
    if ad is None or not getattr(ad, "drivers", None):
        return False
    for fc in ad.drivers:
        drv = getattr(fc, "driver", None)
        if drv is None:
            continue
        for var in drv.variables:
            for tgt in var.targets:
                if tgt.id == target_id:
                    return True
    return False


def _material_has_true_displacement(mat: bpy.types.Material) -> bool:
    if mat.node_tree is None:
        return False
    disp_method = getattr(mat, "displacement_method", None)
    if disp_method is None and hasattr(mat, "cycles"):
        disp_method = getattr(mat.cycles, "displacement_method", "BUMP")
    if str(disp_method or "BUMP").upper() == "BUMP":
        return False
    for node in mat.node_tree.nodes:
        if node.type == "OUTPUT_MATERIAL":
            disp = node.inputs.get("Displacement")
            if disp is not None and disp.is_linked:
                return True
    return False


def analyze_scene_impact(
    scene: bpy.types.Scene,
    object: str | None = None,
    material: str | None = None,
    change_kind: str | None = None,
) -> dict[str, Any]:
    """Walk Blender datablock links & depsgraph relationships without mutating `scene`."""
    t0 = time.perf_counter()

    if not object and not material:
        raise ValueError("scene.impact requires either 'object' or 'material'")

    all_objs = list(scene.objects)
    scene_obj_names = {o.name for o in all_objs}

    direct_dependents: set[str] = set()
    shared_data_users: set[str] = set()
    modifier_dependents: set[str] = set()
    shared_material_users: set[str] = set()

    if object:
        target_obj = resolve_scene_object(scene, str(object))
        if target_obj is None:
            raise KeyError(f"Object '{object}' not found in scene '{scene.name}'")
        target = target_obj.name
        target_kind = "object"

        # 1. Parent-child hierarchy descendants (BFS to avoid any cycles).
        children_by_parent: dict[str, list[bpy.types.Object]] = {}
        for o in all_objs:
            if o.parent is not None and o.parent.name in scene_obj_names:
                children_by_parent.setdefault(o.parent.name, []).append(o)
        stack = list(children_by_parent.get(target_obj.name, []))
        visited_desc: set[str] = set()
        while stack:
            ch = stack.pop()
            if ch.name in visited_desc or ch.name == target_obj.name:
                continue
            visited_desc.add(ch.name)
            direct_dependents.add(ch.name)
            stack.extend(children_by_parent.get(ch.name, []))

        target_mats = {
            slot.material for slot in target_obj.material_slots if slot.material is not None
        }

        # 2. Scan all scene objects for shared datablock, modifiers, constraints, camera focus, curves surface, drivers.
        for o in all_objs:
            if o == target_obj:
                continue

            if target_obj.data is not None and o.data == target_obj.data:
                shared_data_users.add(o.name)

            if target_mats:
                for slot in o.material_slots:
                    if slot.material in target_mats:
                        shared_material_users.add(o.name)
                        break

            for mod in o.modifiers:
                if _modifier_references_id(mod, target_obj):
                    modifier_dependents.add(o.name)
                    direct_dependents.add(o.name)
                    break

            if _constraints_reference_object(o, target_obj):
                direct_dependents.add(o.name)

            if o.type == "CAMERA" and o.data is not None and getattr(o.data.dof, "focus_object", None) == target_obj:
                direct_dependents.add(o.name)

            if o.type == "CURVES" and o.data is not None and getattr(o.data, "surface", None) == target_obj:
                direct_dependents.add(o.name)

            if _drivers_reference_id(o, target_obj) or (o.data is not None and _drivers_reference_id(o.data, target_obj)):
                direct_dependents.add(o.name)

        has_geom_mod_dep = any(
            (scene.objects[n].type in _GEOM_TYPES) for n in modifier_dependents if n in scene.objects
        )
        ck = str(change_kind or "").lower()
        if ck in ("transform", "light", "light_energy"):
            bvh_rebuild_likely = has_geom_mod_dep
        elif ck in ("geometry", "mesh", "topology", "deform"):
            bvh_rebuild_likely = (target_obj.type in _GEOM_TYPES) or (target_obj.type in _DEFORMER_TYPES) or has_geom_mod_dep
        else:
            if target_obj.type in _GEOM_TYPES:
                bvh_rebuild_likely = True
            elif target_obj.type in _DEFORMER_TYPES:
                bvh_rebuild_likely = bool(direct_dependents or modifier_dependents)
            else:
                bvh_rebuild_likely = has_geom_mod_dep

        shader_recompile_likely = False
        affected_names = {target_obj.name} | direct_dependents | shared_data_users | modifier_dependents
    else:
        target_mat = resolve_scene_material(scene, str(material)) or bpy.data.materials.get(str(material))
        if target_mat is None:
            raise KeyError(f"Material '{material}' not found")
        target = get_material_logical_name(target_mat)
        target_kind = "material"

        for o in all_objs:
            uses_mat = any(slot.material == target_mat for slot in o.material_slots)
            if uses_mat:
                shared_data_users.add(o.name)
                direct_dependents.add(o.name)
            for mod in o.modifiers:
                if _modifier_references_id(mod, target_mat):
                    modifier_dependents.add(o.name)
                    direct_dependents.add(o.name)
                    break

        bvh_rebuild_likely = _material_has_true_displacement(target_mat) and bool(shared_data_users)
        shader_recompile_likely = True
        affected_names = direct_dependents | shared_data_users | modifier_dependents

    affected_tris = 0
    affected_curves = 0
    for name in affected_names:
        obj = scene.objects.get(name)
        if obj is not None:
            t_cnt, c_cnt = _fast_object_counts(obj)
            affected_tris += t_cnt
            affected_curves += c_cnt

    affected_count = len(affected_names)
    if bvh_rebuild_likely:
        est_sync_ms = 0.5 + affected_tris * 0.00008 + affected_curves * 0.00018 + 0.08 * affected_count
    elif shader_recompile_likely:
        est_sync_ms = 2.5 + 0.12 * affected_count
    else:
        est_sync_ms = 0.15 + 0.05 * affected_count

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    out: dict[str, Any] = {
        "target": target,
        "target_kind": target_kind,
        "direct_dependents": sorted(direct_dependents),
        "shared_data_users": sorted(shared_data_users),
        "modifier_dependents": sorted(modifier_dependents),
        "bvh_rebuild_likely": bool(bvh_rebuild_likely),
        "shader_recompile_likely": bool(shader_recompile_likely),
        "affected_count": affected_count,
        "affected_tris": affected_tris,
        "affected_curves": affected_curves,
        "estimated_sync_ms": round(est_sync_ms, 3),
        "elapsed_ms": elapsed_ms,
    }
    if target_kind == "object" and shared_material_users:
        out["shared_material_users"] = sorted(shared_material_users)
    return out
