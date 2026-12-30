"""Shared Blender 5.2 runtime utilities for the Albedo worker."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import hashlib
import json
import os
import resource
import secrets
import sys
from typing import Any

import bpy
import numpy as np
from mathutils import Vector

_METALRT_CONFIGURED = False
_METALRT_ACTIVE = False

_OWNER_TAG_PROP = "_albedo_owner_tag"
_LOGICAL_NAME_PROP = "_albedo_logical_name"
_MAT_MAP_PROP = "_albedo_mat_l2p"
_SCOPED_MAT_PREFIX = "__alb_"
_MAX_BLENDER_ID_BYTES = 63


class _TaskVmInfo(ctypes.Structure):
    """Mach task_vm_info_data_t structure for exact macOS phys_footprint queries."""

    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("region_count", ctypes.c_int32),
        ("page_size", ctypes.c_int32),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_peak", ctypes.c_uint64),
        ("device", ctypes.c_uint64),
        ("device_peak", ctypes.c_uint64),
        ("internal", ctypes.c_uint64),
        ("internal_peak", ctypes.c_uint64),
        ("external", ctypes.c_uint64),
        ("external_peak", ctypes.c_uint64),
        ("reusable", ctypes.c_uint64),
        ("reusable_peak", ctypes.c_uint64),
        ("purgeable_volatile_pmap", ctypes.c_uint64),
        ("purgeable_volatile_resident", ctypes.c_uint64),
        ("purgeable_volatile_virtual", ctypes.c_uint64),
        ("compressed", ctypes.c_uint64),
        ("compressed_peak", ctypes.c_uint64),
        ("compressed_lifetime", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
        ("min_address", ctypes.c_uint64),
        ("max_address", ctypes.c_uint64),
        ("ledger_phys_footprint_peak", ctypes.c_uint64),
        ("ledger_purgeable_nonvolatile", ctypes.c_uint64),
        ("ledger_purgeable_novolatile_compressed", ctypes.c_uint64),
        ("ledger_purgeable_volatile", ctypes.c_uint64),
        ("ledger_purgeable_volatile_compressed", ctypes.c_uint64),
        ("ledger_tag_network_nonvolatile", ctypes.c_uint64),
        ("ledger_tag_network_nonvolatile_compressed", ctypes.c_uint64),
        ("ledger_tag_network_volatile", ctypes.c_uint64),
        ("ledger_tag_network_volatile_compressed", ctypes.c_uint64),
        ("ledger_tag_media_footprint", ctypes.c_uint64),
        ("ledger_tag_media_footprint_compressed", ctypes.c_uint64),
        ("ledger_tag_media_nofootprint", ctypes.c_uint64),
        ("ledger_tag_media_nofootprint_compressed", ctypes.c_uint64),
        ("ledger_tag_graphics_footprint", ctypes.c_uint64),
        ("ledger_tag_graphics_footprint_compressed", ctypes.c_uint64),
        ("ledger_tag_graphics_nofootprint", ctypes.c_uint64),
        ("ledger_tag_graphics_nofootprint_compressed", ctypes.c_uint64),
        ("ledger_tag_neural_footprint", ctypes.c_uint64),
        ("ledger_tag_neural_footprint_compressed", ctypes.c_uint64),
        ("ledger_tag_neural_nofootprint", ctypes.c_uint64),
        ("ledger_tag_neural_nofootprint_compressed", ctypes.c_uint64),
        ("limit_bytes_remaining", ctypes.c_uint64),
        ("decompressions", ctypes.c_int32),
        ("ledger_swapins", ctypes.c_int64),
        ("ledger_phys_footprint_peak_reset", ctypes.c_uint64),
    ]


_LIBC = None


def get_process_memory_bytes() -> tuple[int, int]:
    """Return (current_mem_bytes, peak_mem_bytes) for the Blender worker process."""
    global _LIBC
    ru = resource.getrusage(resource.RUSAGE_SELF)
    # On macOS ru_maxrss is in bytes; on Linux it is in KiB.
    peak_rusage = int(ru.ru_maxrss) if sys.platform == "darwin" else int(ru.ru_maxrss) * 1024

    if sys.platform == "darwin":
        try:
            if _LIBC is None:
                _LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
                _LIBC.mach_task_self.restype = ctypes.c_uint32
            info = _TaskVmInfo()
            count = ctypes.c_uint32(ctypes.sizeof(_TaskVmInfo) // ctypes.sizeof(ctypes.c_uint32))
            kr = _LIBC.task_info(_LIBC.mach_task_self(), 22, ctypes.byref(info), ctypes.byref(count))
            if kr == 0:
                current = int(info.phys_footprint or info.resident_size)
                peak = int(info.ledger_phys_footprint_peak or info.resident_size_peak or peak_rusage)
                return current, max(current, peak)
        except Exception:
            pass

    return peak_rusage, peak_rusage


def is_metalrt_active() -> bool:
    """Return True if Cycles MetalRT GPU backend is configured and available."""
    return _METALRT_ACTIVE


def configure_cycles_metalrt(scene: bpy.types.Scene, force_refresh: bool = False) -> bool:
    """Enable Cycles MetalRT GPU backend, persistent data, and scrambling distance."""
    global _METALRT_CONFIGURED, _METALRT_ACTIVE

    if scene.render.engine != "CYCLES":
        scene.render.engine = "CYCLES"
    if not scene.render.use_persistent_data:
        scene.render.use_persistent_data = True
    if hasattr(scene.cycles, "auto_scrambling_distance"):
        scene.cycles.auto_scrambling_distance = True
    if hasattr(scene.cycles, "scrambling_distance"):
        scene.cycles.scrambling_distance = 0.35

    if not _METALRT_CONFIGURED or force_refresh:
        metal_found = False
        try:
            addon = bpy.context.preferences.addons.get("cycles")
            if addon is not None:
                prefs = addon.preferences
                prefs.compute_device_type = "METAL"
                if hasattr(prefs, "metalrt"):
                    prefs.metalrt = "ON"
                prefs.refresh_devices()
                for dev in prefs.devices:
                    if dev.type == "METAL":
                        dev.use = True
                        metal_found = True
                    else:
                        dev.use = False
        except Exception:
            metal_found = False
        _METALRT_CONFIGURED = True
        _METALRT_ACTIVE = metal_found

    scene.cycles.device = "GPU" if _METALRT_ACTIVE else "CPU"
    return _METALRT_ACTIVE


def activate_scene(scene: bpy.types.Scene) -> bpy.types.Depsgraph:
    """Switch active window scene (when available), update view layer, and return depsgraph."""
    win = getattr(bpy.context, "window", None)
    if win is not None and win.scene != scene:
        win.scene = scene
    if len(scene.view_layers) > 0:
        scene.view_layers[0].update()
    return bpy.context.evaluated_depsgraph_get()


def resolve_scene_object(scene: bpy.types.Scene, name: str) -> bpy.types.Object | None:
    """Resolve an object inside `scene`, matching Blender's `.NNN` library-load suffix if unique."""
    if not name:
        return None
    direct = scene.objects.get(name)
    if direct is not None:
        return direct
    prefix = f"{name}."
    matches = [o for o in scene.objects if o.name.startswith(prefix) and o.name[len(prefix) :].isdigit()]
    if len(matches) == 1:
        return matches[0]
    return None


def resolve_camera(scene: bpy.types.Scene, camera_name: str | None = None) -> bpy.types.Object | None:
    """Resolve explicit camera by name, active scene camera, or first camera in scene."""
    if camera_name:
        cam = resolve_scene_object(scene, camera_name)
        if cam is None:
            cand = bpy.data.objects.get(camera_name)
            if cand is not None and cand.name in scene.objects:
                cam = cand
        if cam is None or cam.type != "CAMERA":
            raise ValueError(f"Camera '{camera_name}' not found in scene '{scene.name}'")
        return cam
    if scene.camera is not None and scene.camera.name in scene.objects:
        return scene.camera
    for obj in scene.objects:
        if obj.type == "CAMERA":
            return obj
    return None


def compute_object_world_aabb(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> tuple[list[float], list[float]]:
    """Compute exact world-space AABB ([min_xyz], [max_xyz]) for an object."""
    ev_obj = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
    mat = ev_obj.matrix_world

    if ev_obj.type == "MESH":
        me = ev_obj.to_mesh()
        try:
            n = len(me.vertices)
            if n > 0:
                co = np.empty(n * 3, dtype=np.float32)
                me.vertices.foreach_get("co", co)
                pts = co.reshape(n, 3).astype(np.float64, copy=False)
                m = np.array(mat, dtype=np.float64)
                world_pts = pts @ m[:3, :3].T + m[:3, 3]
                lo = world_pts.min(axis=0)
                hi = world_pts.max(axis=0)
                return [float(lo[0]), float(lo[1]), float(lo[2])], [
                    float(hi[0]),
                    float(hi[1]),
                    float(hi[2]),
                ]
        finally:
            ev_obj.to_mesh_clear()

    bb = getattr(ev_obj, "bound_box", None)
    if bb:
        corners = [mat @ Vector(c) for c in bb]
        lo = [min(p[i] for p in corners) for i in range(3)]
        hi = [max(p[i] for p in corners) for i in range(3)]
        return [float(x) for x in lo], [float(x) for x in hi]

    loc = mat.to_translation()
    pt = [float(loc.x), float(loc.y), float(loc.z)]
    return pt, list(pt)


def load_image_rgba_f32(path: str) -> np.ndarray:
    """Load an EXR/PNG/image from disk into an (H, W, 4) float32 NumPy array without leaking datablocks."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            raise RuntimeError(f"Loaded image has invalid dimensions ({w}x{h}): {path}")
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf.reshape(h, w, 4)
    finally:
        bpy.data.images.remove(img)


def purge_orphans() -> dict[str, int]:
    """Purge orphaned Blender datablocks and trigger Python GC."""
    mem_before, _ = get_process_memory_bytes()
    purged = 0
    try:
        purged = int(
            bpy.data.orphans_purge(
                do_local_ids=True,
                do_linked_ids=True,
                do_recursive=True,
            )
        )
    except TypeError:
        purged = int(bpy.data.orphans_purge())
    gc.collect()
    mem_after, _ = get_process_memory_bytes()
    return {
        "purged_datablocks": purged,
        "mem_before_bytes": mem_before,
        "mem_after_bytes": mem_after,
        "freed_bytes": max(0, mem_before - mem_after),
    }


def _find_gn_socket_identifier(mod: bpy.types.Modifier, key: str) -> str | None:
    """Resolve a Geometry Nodes input socket identifier from either socket name or identifier."""
    ng = getattr(mod, "node_group", None)
    if ng is None or not hasattr(ng, "interface"):
        return None
    for item in ng.interface.items_tree:
        if getattr(item, "item_type", None) != "SOCKET":
            continue
        if getattr(item, "in_out", None) != "INPUT":
            continue
        if item.identifier == key or item.name == key:
            return item.identifier
    return None


def list_gn_inputs(mod: bpy.types.Modifier) -> dict[str, Any]:
    """Return {socket_name: value} for scalar/vector inputs on a Blender 5.2 NodesModifier."""
    result: dict[str, Any] = {}
    if mod.type != "NODES" or mod.node_group is None:
        return result
    props = getattr(mod, "properties", None)
    inps = getattr(props, "inputs", None) if props is not None else None
    if inps is None:
        return result
    for item in mod.node_group.interface.items_tree:
        if getattr(item, "item_type", None) != "SOCKET" or getattr(item, "in_out", None) != "INPUT":
            continue
        if getattr(item, "socket_type", "") == "NodeSocketGeometry":
            continue
        sock_id = item.identifier
        sprop = getattr(inps, sock_id, None)
        if sprop is None or not hasattr(sprop, "value"):
            continue
        val = sprop.value
        if isinstance(val, (int, float, bool, str)):
            result[item.name] = val
        elif hasattr(val, "__len__"):
            try:
                result[item.name] = [float(x) for x in val]
            except Exception:
                pass
    return result


def get_gn_input(mod: bpy.types.Modifier, key: str) -> Any:
    """Read a Geometry Nodes modifier input value in Blender 5.2 (by name or identifier)."""
    if mod.type == "NODES":
        sock_id = _find_gn_socket_identifier(mod, key)
        if sock_id is None:
            raise KeyError(f"Socket '{key}' not found on modifier '{mod.name}'")
        sprop = getattr(mod.properties.inputs, sock_id, None)
        if sprop is None or not hasattr(sprop, "value"):
            raise KeyError(f"Input property '{sock_id}' unavailable on modifier '{mod.name}'")
        return sprop.value
    if hasattr(mod, key):
        return getattr(mod, key)
    raise KeyError(f"Attribute '{key}' not found on modifier '{mod.name}'")


def set_gn_input(obj: bpy.types.Object, mod: bpy.types.Modifier, key: str, value: Any) -> None:
    """Write a Geometry Nodes (or standard) modifier input and tag object for re-evaluation."""
    if mod.type == "NODES":
        sock_id = _find_gn_socket_identifier(mod, key)
        if sock_id is None:
            raise KeyError(f"Socket '{key}' not found on modifier '{mod.name}'")
        sprop = getattr(mod.properties.inputs, sock_id, None)
        if sprop is None or not hasattr(sprop, "value"):
            raise KeyError(f"Input property '{sock_id}' unavailable on modifier '{mod.name}'")
        cur = sprop.value
        if isinstance(cur, bool):
            sprop.value = bool(value)
        elif isinstance(cur, int):
            sprop.value = int(round(float(value)))
        elif isinstance(cur, float):
            sprop.value = float(value)
        else:
            sprop.value = value
    elif hasattr(mod, key):
        cur = getattr(mod, key)
        if isinstance(cur, bool):
            setattr(mod, key, bool(value))
        elif isinstance(cur, int):
            setattr(mod, key, int(round(float(value))))
        elif isinstance(cur, float):
            setattr(mod, key, float(value))
        else:
            setattr(mod, key, value)
    else:
        raise KeyError(f"Attribute '{key}' not found on modifier '{mod.name}'")
    obj.update_tag()


def _ensure_principled_nodes(mat: bpy.types.Material) -> bpy.types.ShaderNode:
    """Ensure `mat` has a Principled BSDF connected to Material Output and return the BSDF."""
    if mat.node_tree is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = None
    out = None
    for node in nt.nodes:
        if node.type == "BSDF_PRINCIPLED" and bsdf is None:
            bsdf = node
        elif node.type == "OUTPUT_MATERIAL" and out is None:
            out = node
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
    if not out.inputs["Surface"].is_linked:
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return bsdf


def _mint_unique_owner_tag(exclude_scene: bpy.types.Scene | None = None) -> str:
    used = {
        str(sc.get(_OWNER_TAG_PROP))
        for sc in bpy.data.scenes
        if sc != exclude_scene and sc.get(_OWNER_TAG_PROP)
    }
    while True:
        tag = secrets.token_hex(4)
        if tag not in used:
            return tag


def ensure_scene_owner_tag(scene: bpy.types.Scene) -> str:
    """Return a unique per-scene owner tag, minting one if missing or duplicated by copy()."""
    cur = scene.get(_OWNER_TAG_PROP)
    if isinstance(cur, str) and cur:
        collision = any(sc != scene and sc.get(_OWNER_TAG_PROP) == cur for sc in bpy.data.scenes)
        if not collision:
            return cur
    tag = _mint_unique_owner_tag(exclude_scene=scene)
    scene[_OWNER_TAG_PROP] = tag
    return tag


def reset_scene_owner_tag(scene: bpy.types.Scene, *, clear_mat_map: bool = False) -> str:
    """Force-assign a brand-new unique owner tag to `scene`."""
    tag = _mint_unique_owner_tag(exclude_scene=scene)
    scene[_OWNER_TAG_PROP] = tag
    if clear_mat_map and _MAT_MAP_PROP in scene:
        del scene[_MAT_MAP_PROP]
    return tag


def _load_scene_mat_map(scene: bpy.types.Scene) -> dict[str, str]:
    raw = scene.get(_MAT_MAP_PROP)
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items() if isinstance(k, str) and isinstance(v, str)}
    except Exception:
        pass
    return {}


def _save_scene_mat_map(scene: bpy.types.Scene, mapping: dict[str, str]) -> None:
    if mapping:
        scene[_MAT_MAP_PROP] = json.dumps(mapping, sort_keys=True, separators=(",", ":"))
    elif _MAT_MAP_PROP in scene:
        del scene[_MAT_MAP_PROP]


def get_scene_mat_map(scene: bpy.types.Scene) -> dict[str, str]:
    """Return a copy of the logical-to-physical material registry stored on `scene`."""
    return _load_scene_mat_map(scene)


def set_scene_mat_map(scene: bpy.types.Scene, mapping: dict[str, str]) -> None:
    """Replace the logical-to-physical material registry stored on `scene`."""
    _save_scene_mat_map(scene, mapping)


def get_material_logical_name(mat: bpy.types.Material | None) -> str:
    """Return the clean logical material name exposed outside Blender's global namespace."""
    if mat is None:
        return ""
    prop = mat.get(_LOGICAL_NAME_PROP)
    if isinstance(prop, str) and prop:
        return prop
    return str(mat.name)


def _truncate_utf8(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def make_scoped_material_name(owner_tag: str, logical_name: str) -> str:
    """Build a collision-free physical Blender material name strictly within 63 UTF-8 bytes."""
    prefix = f"{_SCOPED_MAT_PREFIX}{owner_tag}_"
    full = f"{prefix}{logical_name}"
    if len(full.encode("utf-8")) <= _MAX_BLENDER_ID_BYTES and full not in bpy.data.materials:
        return full

    h = hashlib.blake2b(logical_name.encode("utf-8"), digest_size=3).hexdigest()
    prefix_len = len(prefix.encode("utf-8"))
    for attempt in range(1000):
        suffix = f"_{h}" if attempt == 0 else f"_{h}{attempt}"
        budget = _MAX_BLENDER_ID_BYTES - prefix_len - len(suffix.encode("utf-8"))
        cand = f"{prefix}{_truncate_utf8(logical_name, budget)}{suffix}"
        if cand not in bpy.data.materials:
            return cand
    return f"{prefix}{secrets.token_hex(6)}"


def _count_local_material_users(mat: bpy.types.Material, scene: bpy.types.Scene) -> int:
    """Count Blender ID users of `mat` accounted for strictly by objects/data in `scene`."""
    local_users = 0
    seen_data_ptrs: set[int] = set()
    for obj in scene.objects:
        for slot in obj.material_slots:
            if slot.link == "OBJECT" and slot.material == mat:
                local_users += 1
        data = obj.data
        if data is not None and hasattr(data, "materials"):
            ptr = int(data.as_pointer()) if hasattr(data, "as_pointer") else id(data)
            if ptr not in seen_data_ptrs:
                seen_data_ptrs.add(ptr)
                for m in data.materials:
                    if m == mat:
                        local_users += 1
    if bool(getattr(mat, "use_fake_user", False)):
        local_users += 1
    return local_users


def is_material_used_by_other_scene(mat: bpy.types.Material, scene: bpy.types.Scene) -> bool:
    """Return True if any other scene or external datablock references `mat`."""
    mat_name = mat.name
    for other_sc in bpy.data.scenes:
        if other_sc == scene:
            continue
        for obj in other_sc.objects:
            for slot in obj.material_slots:
                if slot.material == mat:
                    return True
            data = obj.data
            if data is not None and hasattr(data, "materials"):
                for m in data.materials:
                    if m == mat:
                        return True
        if mat_name in _load_scene_mat_map(other_sc).values():
            return True
    mat_users = int(getattr(mat, "users", 0))
    if mat_users > _count_local_material_users(mat, scene):
        return True
    return False


def ensure_unique_object_data(obj: bpy.types.Object) -> Any:
    """Copy-on-write `obj.data` if it is shared with another object."""
    data = obj.data
    if data is not None and int(getattr(data, "users", 1)) > 1:
        obj.data = data.copy()
    return obj.data


def assign_object_material(
    obj: bpy.types.Object,
    mat: bpy.types.Material | None,
    slot_index: int = 0,
) -> None:
    """Assign `mat` to `obj` slot `slot_index` without leaking across shared static meshes."""
    if obj.data is None or not hasattr(obj.data, "materials"):
        return
    idx = int(slot_index)
    if int(getattr(obj.data, "users", 1)) > 1:
        if idx < len(obj.material_slots):
            slot = obj.material_slots[idx]
            slot.link = "OBJECT"
            slot.material = mat
            return
        # Extending slot count on a shared mesh requires COW so other sessions' meshes stay clean.
        obj.data = obj.data.copy()

    mats = obj.data.materials
    if idx < len(mats):
        if idx < len(obj.material_slots) and obj.material_slots[idx].link == "OBJECT":
            obj.material_slots[idx].material = None
            obj.material_slots[idx].link = "DATA"
        mats[idx] = mat
    else:
        while len(mats) < idx:
            mats.append(None)
        mats.append(mat)


def resolve_scene_material(
    scene: bpy.types.Scene,
    logical_name: str,
) -> bpy.types.Material | None:
    """Resolve `logical_name` strictly within `scene` (never leaks another session's material)."""
    owner_tag = ensure_scene_owner_tag(scene)
    mat_map = _load_scene_mat_map(scene)

    def _belongs_or_used_in_scene(candidate: bpy.types.Material) -> bool:
        c_tag = candidate.get(_OWNER_TAG_PROP)
        if c_tag == owner_tag:
            return True
        for obj in scene.objects:
            for slot in obj.material_slots:
                if slot.material == candidate:
                    return True
        return False

    phys = mat_map.get(logical_name)
    if phys:
        cand = bpy.data.materials.get(phys)
        if cand is not None and _belongs_or_used_in_scene(cand):
            return cand

    # Scan materials actually attached to objects in `scene` (prefer owned over inherited).
    inherited: bpy.types.Material | None = None
    for obj in scene.objects:
        for slot in obj.material_slots:
            m = slot.material
            if m is None:
                continue
            if get_material_logical_name(m) == logical_name or m.name == logical_name:
                if m.get(_OWNER_TAG_PROP) == owner_tag:
                    mat_map[logical_name] = m.name
                    _save_scene_mat_map(scene, mat_map)
                    return m
                if inherited is None:
                    inherited = m
    if inherited is not None:
        return inherited

    return None


def ensure_writable_session_material(
    scene: bpy.types.Scene,
    mat: bpy.types.Material,
    logical_name: str | None = None,
) -> bpy.types.Material:
    """Copy-on-write `mat` whenever referenced outside `scene`, even if its owner tag matches."""
    owner_tag = ensure_scene_owner_tag(scene)
    mat_map = _load_scene_mat_map(scene)
    resolved_logical = logical_name or get_material_logical_name(mat)
    mat_tag = mat.get(_OWNER_TAG_PROP)

    shared_other = is_material_used_by_other_scene(mat, scene) or (
        isinstance(mat_tag, str) and bool(mat_tag) and mat_tag != owner_tag
    )
    if shared_other:
        old_mat = mat
        new_mat = old_mat.copy()
        new_mat[_LOGICAL_NAME_PROP] = resolved_logical
        new_mat[_OWNER_TAG_PROP] = owner_tag
        new_mat.name = make_scoped_material_name(owner_tag, resolved_logical)
        for obj in scene.objects:
            for idx, slot in enumerate(obj.material_slots):
                if slot.material == old_mat:
                    if obj.data is not None and int(getattr(obj.data, "users", 1)) > 1:
                        slot.link = "OBJECT"
                        slot.material = new_mat
                    else:
                        assign_object_material(obj, new_mat, idx)
        mat_map[resolved_logical] = new_mat.name
        _save_scene_mat_map(scene, mat_map)
        return new_mat

    if mat_tag != owner_tag:
        mat[_LOGICAL_NAME_PROP] = resolved_logical
        mat[_OWNER_TAG_PROP] = owner_tag
        if not mat.name.startswith(f"{_SCOPED_MAT_PREFIX}{owner_tag}_"):
            mat.name = make_scoped_material_name(owner_tag, resolved_logical)
        mat_map[resolved_logical] = mat.name
        _save_scene_mat_map(scene, mat_map)
    elif mat_map.get(resolved_logical) != mat.name:
        mat_map[resolved_logical] = mat.name
        _save_scene_mat_map(scene, mat_map)
    return mat


ensure_session_material_writable = ensure_writable_session_material


def ensure_session_material(
    scene: bpy.types.Scene,
    logical_name: str,
    *,
    for_write: bool = True,
) -> tuple[bpy.types.Material, bpy.types.ShaderNode, bool]:
    """Get, copy-on-write, or create a session-isolated material for `logical_name`.

    Returns `(material, principled_bsdf, existed_in_scene)`.
    """
    owner_tag = ensure_scene_owner_tag(scene)
    mat_map = _load_scene_mat_map(scene)
    mat = resolve_scene_material(scene, logical_name)

    if mat is not None:
        existed = True
        if for_write:
            mat = ensure_writable_session_material(scene, mat, logical_name=logical_name)
        elif mat.get(_OWNER_TAG_PROP) == owner_tag and mat_map.get(logical_name) != mat.name:
            mat_map[logical_name] = mat.name
            _save_scene_mat_map(scene, mat_map)
    else:
        existed = False
        phys_name = make_scoped_material_name(owner_tag, logical_name)
        mat = bpy.data.materials.new(name=phys_name)
        mat[_LOGICAL_NAME_PROP] = logical_name
        mat[_OWNER_TAG_PROP] = owner_tag
        mat_map[logical_name] = mat.name
        _save_scene_mat_map(scene, mat_map)

    bsdf = _ensure_principled_nodes(mat)
    return mat, bsdf, existed


@contextlib.contextmanager
def scoped_material_name_park(
    names: set[str],
    exclude: set[bpy.types.Material] | None = None,
):
    """Temporarily rename materials holding any name in `names` so load/export never collides."""
    excluded = exclude or set()
    parked: list[tuple[bpy.types.Material, str]] = []
    for name in sorted(names):
        existing = bpy.data.materials.get(name)
        if existing is None or existing in excluded:
            continue
        orig_name = existing.name
        existing.name = f"__alb_park_{secrets.token_hex(6)}"
        parked.append((existing, orig_name))
    try:
        yield
    finally:
        for mat, orig_name in reversed(parked):
            try:
                mat.name = orig_name
            except Exception:
                pass


def ensure_principled_material(
    name: str,
    scene: bpy.types.Scene | None = None,
) -> tuple[bpy.types.Material, bpy.types.ShaderNode]:
    """Get or create a material with a Principled BSDF connected to Material Output."""
    if scene is not None:
        mat, bsdf, _ = ensure_session_material(scene, name, for_write=True)
        return mat, bsdf
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    return mat, _ensure_principled_nodes(mat)


def ensure_scene_world(scene: bpy.types.Scene) -> bpy.types.World:
    """Ensure scene has an isolated World with a Background node."""
    if scene.world is None:
        world = bpy.data.worlds.new(name=f"World_{scene.name}")
        scene.world = world
    world = scene.world
    if world.node_tree is None and hasattr(world, "use_nodes"):
        world.use_nodes = True
    nt = world.node_tree
    if nt is not None:
        bg = nt.nodes.get("Background")
        out = nt.nodes.get("World Output")
        if bg is None:
            bg = nt.nodes.new("ShaderNodeBackground")
            bg.inputs["Color"].default_value = (0.05, 0.05, 0.05, 1.0)
            bg.inputs["Strength"].default_value = 1.0
        if out is None:
            out = nt.nodes.new("ShaderNodeOutputWorld")
        if not out.inputs["Surface"].is_linked:
            nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return world
