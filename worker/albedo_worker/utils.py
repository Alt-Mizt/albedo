"""Shared Blender 5.2 runtime utilities for the Albedo worker."""

from __future__ import annotations

import ctypes
import gc
import os
import resource
import sys
from typing import Any

import bpy
import numpy as np
from mathutils import Vector

_METALRT_CONFIGURED = False
_METALRT_ACTIVE = False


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

    scene.render.engine = "CYCLES"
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


def resolve_camera(scene: bpy.types.Scene, camera_name: str | None = None) -> bpy.types.Object | None:
    """Resolve explicit camera by name, active scene camera, or first camera in scene."""
    if camera_name:
        cam = scene.objects.get(camera_name) or bpy.data.objects.get(camera_name)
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


def ensure_principled_material(name: str) -> tuple[bpy.types.Material, bpy.types.ShaderNode]:
    """Get or create a material with a Principled BSDF connected to Material Output."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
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
    return mat, bsdf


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
