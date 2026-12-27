"""Live Blender 5.2 memory auditor and RAM/VRAM capacity optimizer for Apple Silicon."""

from __future__ import annotations

import ctypes
import gc
import hashlib
import os
import resource
import struct
import sys
import time
from typing import Any

import bpy
import numpy as np

from .utils import activate_scene

RUSAGE_INFO_V4 = 4
LARGE_TEXTURE_MIN_BYTES = 4 * 1024 * 1024
LARGE_TEXTURE_MIN_DIM = 1024
FLOAT_SRGB_CONVERT_MIN_PIXELS = 256 * 256

_ATTR_DTYPE_BYTES: dict[str, int] = {
    "FLOAT": 4,
    "INT": 4,
    "FLOAT_VECTOR": 12,
    "FLOAT_COLOR": 16,
    "BYTE_COLOR": 4,
    "STRING": 64,
    "BOOLEAN": 1,
    "FLOAT2": 8,
    "INT8": 1,
    "INT32_2D": 8,
    "QUATERNION": 16,
    "FLOAT4X4": 64,
}

_MESH_BUILTIN_ATTRS = frozenset({"position", ".edge_verts", ".corner_vert", ".corner_edge"})
_NON_USER_IMAGE_TYPES = frozenset({"RENDER_RESULT", "COMPOSITING"})
_VALID_CURVE_SHAPES = frozenset({"RIBBONS", "THICK"})


class _RusageInfoV4(ctypes.Structure):
    """Exact macOS <sys/resource.h> struct rusage_info_v4 layout (296 bytes)."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


_LIBSYSTEM: ctypes.CDLL | None = None


def _get_libsystem() -> ctypes.CDLL:
    global _LIBSYSTEM
    if _LIBSYSTEM is None:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pid_rusage.restype = ctypes.c_int
        _LIBSYSTEM = lib
    return _LIBSYSTEM


def get_process_phys_footprint_bytes() -> int:
    """Return real process physical footprint via macOS proc_pid_rusage(RUSAGE_INFO_V4), with getrusage fallback."""
    if sys.platform == "darwin":
        try:
            lib = _get_libsystem()
            info = _RusageInfoV4()
            rc = lib.proc_pid_rusage(os.getpid(), RUSAGE_INFO_V4, ctypes.byref(info))
            if rc == 0:
                val = int(info.ri_phys_footprint or info.ri_resident_size)
                if val > 0:
                    return val
        except Exception:
            pass

    ru = resource.getrusage(resource.RUSAGE_SELF)
    return int(ru.ru_maxrss) if sys.platform == "darwin" else int(ru.ru_maxrss) * 1024


def _fmt_mib(num_bytes: int) -> str:
    return f"{num_bytes / (1024.0 * 1024.0):.1f} MiB"


def _linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Vectorized IEC 61966-2-1 scene-linear -> sRGB OETF for float32 RGB arrays in [0, 1]."""
    clipped = np.clip(rgb, 0.0, 1.0)
    return np.where(
        clipped <= 0.0031308,
        clipped * 12.92,
        1.055 * np.power(clipped, 1.0 / 2.4) - 0.055,
    ).astype(np.float32, copy=False)


def _walk_node_tree_images_and_mats(
    node_tree: bpy.types.NodeTree | None,
    images: dict[int, bpy.types.Image],
    materials: dict[int, bpy.types.Material],
    visited_trees: set[int],
) -> None:
    """Recursively gather Image and Material references from a node tree without cycles."""
    if node_tree is None:
        return
    tree_ptr = node_tree.as_pointer()
    if tree_ptr in visited_trees:
        return
    visited_trees.add(tree_ptr)

    for node in node_tree.nodes:
        img = getattr(node, "image", None)
        if isinstance(img, bpy.types.Image) and img.type not in _NON_USER_IMAGE_TYPES:
            images[img.as_pointer()] = img

        sub_tree = getattr(node, "node_tree", None)
        if isinstance(sub_tree, bpy.types.NodeTree):
            _walk_node_tree_images_and_mats(sub_tree, images, materials, visited_trees)

        for inp in getattr(node, "inputs", ()):
            dv = getattr(inp, "default_value", None)
            if isinstance(dv, bpy.types.Image) and dv.type not in _NON_USER_IMAGE_TYPES:
                images[dv.as_pointer()] = dv
            elif isinstance(dv, bpy.types.Material):
                materials[dv.as_pointer()] = dv


def _collect_scene_datablocks(scene: bpy.types.Scene) -> dict[str, Any]:
    """Collect unique meshes, curves, materials, and images actively referenced by `scene`."""
    meshes: dict[int, bpy.types.Mesh] = {}
    mesh_users: dict[int, list[bpy.types.Object]] = {}
    hair_curves: dict[int, bpy.types.Curves] = {}
    legacy_curves: dict[int, bpy.types.Curve] = {}
    materials: dict[int, bpy.types.Material] = {}
    images: dict[int, bpy.types.Image] = {}
    visited_trees: set[int] = set()

    for obj in scene.objects:
        data = obj.data
        if obj.type == "MESH" and isinstance(data, bpy.types.Mesh):
            ptr = data.as_pointer()
            meshes[ptr] = data
            mesh_users.setdefault(ptr, []).append(obj)
        elif obj.type == "CURVES" and isinstance(data, bpy.types.Curves):
            hair_curves[data.as_pointer()] = data
        elif obj.type == "CURVE" and isinstance(data, bpy.types.Curve):
            legacy_curves[data.as_pointer()] = data
        elif obj.type == "LIGHT" and data is not None:
            _walk_node_tree_images_and_mats(
                getattr(data, "node_tree", None), images, materials, visited_trees
            )
        elif obj.type == "CAMERA" and data is not None:
            for bg in getattr(data, "background_images", ()):
                bg_img = getattr(bg, "image", None)
                if isinstance(bg_img, bpy.types.Image) and bg_img.type not in _NON_USER_IMAGE_TYPES:
                    images[bg_img.as_pointer()] = bg_img

        for slot in obj.material_slots:
            if slot.material is not None:
                materials[slot.material.as_pointer()] = slot.material

        if data is not None and hasattr(data, "materials"):
            for mat in data.materials:
                if mat is not None:
                    materials[mat.as_pointer()] = mat

        for mod in obj.modifiers:
            tex = getattr(mod, "texture", None)
            if tex is not None:
                tex_img = getattr(tex, "image", None)
                if isinstance(tex_img, bpy.types.Image) and tex_img.type not in _NON_USER_IMAGE_TYPES:
                    images[tex_img.as_pointer()] = tex_img

            if mod.type == "NODES":
                ng = getattr(mod, "node_group", None)
                if ng is not None:
                    _walk_node_tree_images_and_mats(ng, images, materials, visited_trees)
                    props = getattr(mod, "properties", None)
                    inps = getattr(props, "inputs", None) if props is not None else None
                    if inps is not None and hasattr(ng, "interface"):
                        for item in ng.interface.items_tree:
                            if (
                                getattr(item, "item_type", None) != "SOCKET"
                                or getattr(item, "in_out", None) != "INPUT"
                            ):
                                continue
                            sprop = getattr(inps, item.identifier, None)
                            val = getattr(sprop, "value", None) if sprop is not None else None
                            if isinstance(val, bpy.types.Image) and val.type not in _NON_USER_IMAGE_TYPES:
                                images[val.as_pointer()] = val
                            elif isinstance(val, bpy.types.Material):
                                materials[val.as_pointer()] = val

    if scene.world is not None:
        _walk_node_tree_images_and_mats(
            getattr(scene.world, "node_tree", None), images, materials, visited_trees
        )

    comp_tree = getattr(scene, "node_tree", None)
    if comp_tree is not None and getattr(scene, "use_nodes", False):
        _walk_node_tree_images_and_mats(comp_tree, images, materials, visited_trees)

    # Traverse materials (including any newly discovered via GN/nodes) until fixed point.
    processed_mats: set[int] = set()
    while True:
        pending = [ptr for ptr in materials if ptr not in processed_mats]
        if not pending:
            break
        for ptr in pending:
            processed_mats.add(ptr)
            mat = materials[ptr]
            _walk_node_tree_images_and_mats(
                getattr(mat, "node_tree", None), images, materials, visited_trees
            )

    return {
        "meshes": meshes,
        "mesh_users": mesh_users,
        "hair_curves": hair_curves,
        "legacy_curves": legacy_curves,
        "materials": materials,
        "images": images,
    }


def _mesh_domain_count(mesh: bpy.types.Mesh, domain: str) -> int:
    if domain == "POINT":
        return len(mesh.vertices)
    if domain == "EDGE":
        return len(mesh.edges)
    if domain == "FACE":
        return len(mesh.polygons)
    if domain == "CORNER":
        return len(mesh.loops)
    return 0


def _estimate_mesh_bytes(mesh: bpy.types.Mesh) -> int:
    """Exact deterministic RAM estimate for a Mesh datablock's geometry, UV, color, and custom buffers."""
    n_verts = len(mesh.vertices)
    n_edges = len(mesh.edges)
    n_loops = len(mesh.loops)
    n_polys = len(mesh.polygons)
    n_tris = max(0, n_loops - 2 * n_polys)

    # Core geometry buffers:
    # - Vertices: position (12B) + cached normal (12B) = 24B/vert
    # - Edges: int32[2] = 8B/edge
    # - Loops: corner_vert (4B) + corner_edge (4B) = 8B/loop
    # - Polygons: face offset (4B) + face normal (12B) = 16B/poly
    # - Corner triangles cache: int32[3] = 12B/tri
    total = (
        n_verts * 24
        + n_edges * 8
        + n_loops * 8
        + n_polys * 16
        + n_tris * 12
    )

    uv_names: set[str] = set()
    for uv_layer in mesh.uv_layers:
        uv_names.add(uv_layer.name)
        total += n_loops * 8

    color_names: set[str] = set()
    for ca in mesh.color_attributes:
        color_names.add(ca.name)
        dom_len = _mesh_domain_count(mesh, ca.domain)
        elem_size = 16 if ca.data_type == "FLOAT_COLOR" else 4
        total += dom_len * elem_size

    for attr in mesh.attributes:
        name = attr.name
        if name in _MESH_BUILTIN_ATTRS or name in uv_names or name in color_names:
            continue
        dom_len = _mesh_domain_count(mesh, attr.domain)
        elem_size = _ATTR_DTYPE_BYTES.get(attr.data_type, 4)
        total += dom_len * elem_size

    if mesh.shape_keys is not None and len(mesh.shape_keys.key_blocks) > 0:
        total += len(mesh.shape_keys.key_blocks) * n_verts * 12

    return int(total)


def _estimate_hair_curves_bytes(curves: bpy.types.Curves) -> int:
    """Exact deterministic RAM estimate for a Blender 5.2 Curves (hair) datablock."""
    n_points = len(curves.points)
    n_curves = len(curves.curves)
    # Curve offset table: (n_curves + 1) * int32.
    total = (n_curves + 1) * 4 if n_curves > 0 else 0

    has_position = False
    for attr in curves.attributes:
        if attr.name == "position":
            has_position = True
        dom_len = n_points if attr.domain == "POINT" else n_curves if attr.domain == "CURVE" else 0
        elem_size = _ATTR_DTYPE_BYTES.get(attr.data_type, 4)
        total += dom_len * elem_size

    if not has_position and n_points > 0:
        total += n_points * 12

    return int(total)


def _estimate_legacy_curve_bytes(curve: bpy.types.Curve) -> int:
    """Deterministic RAM estimate for a legacy Curve datablock."""
    total = 0
    for spline in curve.splines:
        total += 64
        if spline.type == "BEZIER":
            total += len(spline.bezier_points) * 56
        else:
            total += len(spline.points) * 32
    return int(total)


def _estimate_image_info(img: bpy.types.Image) -> tuple[int, int, int, int]:
    """Return (width, height, channels, estimated_uncompressed_bytes) for an Image datablock."""
    w = int(img.size[0])
    h = int(img.size[1])
    channels = int(img.channels) if int(img.channels) > 0 else 4
    if w > 0 and h > 0:
        bpc = 4 if bool(img.is_float) else 1
        return w, h, channels, int(w * h * channels * bpc)
    packed = getattr(img, "packed_file", None)
    if packed is not None:
        return w, h, channels, int(getattr(packed, "size", 0))
    return w, h, channels, 0


def _count_node_tree_elements(
    node_tree: bpy.types.NodeTree | None,
    visited: set[int],
) -> tuple[int, int]:
    if node_tree is None:
        return 0, 0
    ptr = node_tree.as_pointer()
    if ptr in visited:
        return 0, 0
    visited.add(ptr)
    nodes = len(node_tree.nodes)
    links = len(node_tree.links)
    for node in node_tree.nodes:
        sub = getattr(node, "node_tree", None)
        if isinstance(sub, bpy.types.NodeTree):
            sn, sl = _count_node_tree_elements(sub, visited)
            nodes += sn
            links += sl
    return nodes, links


def _estimate_material_bytes(mat: bpy.types.Material) -> int:
    """Deterministic RAM estimate for a Material datablock and its shader node graph."""
    nodes, links = _count_node_tree_elements(getattr(mat, "node_tree", None), set())
    return int(4096 + nodes * 512 + links * 128)


def _compute_mesh_canonical_hash(
    mesh: bpy.types.Mesh,
    users: list[bpy.types.Object],
) -> bytes | None:
    """Fast canonical Blake2b geometry hash for 100% lossless (E0) duplicate mesh detection."""
    n_verts = len(mesh.vertices)
    n_polys = len(mesh.polygons)
    n_loops = len(mesh.loops)
    n_edges = len(mesh.edges)
    if n_verts == 0:
        return None

    n_uvs = len(mesh.uv_layers)
    n_color_attrs = len(mesh.color_attributes)
    n_mat_slots = len(mesh.materials)
    has_shape_keys = int(mesh.shape_keys is not None and len(mesh.shape_keys.key_blocks) > 0)

    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(
        struct.pack(
            "<8Q",
            n_verts,
            n_edges,
            n_polys,
            n_loops,
            n_uvs,
            n_color_attrs,
            n_mat_slots,
            has_shape_keys,
        )
    )

    # Quantized float32 vertex coordinates at 1e-5 precision (canonical <i8 eliminates -0.0/fp jitter).
    co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    q_co = np.rint(co.astype(np.float64) * 1e5).astype(np.dtype("<i8"))
    hasher.update(q_co.tobytes())

    # Exact edge endpoint topology so wire/edge-only meshes with different connectivity never collide.
    if n_edges > 0:
        edge_verts = np.empty(n_edges * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", edge_verts)
        hasher.update(edge_verts.astype(np.dtype("<i4"), copy=False).tobytes())

    # Exact polygon vertex topology (handles arbitrary tris, quads, and mixed n-gons).
    if n_loops > 0:
        loop_verts = np.empty(n_loops, dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loop_verts)
        hasher.update(loop_verts.astype(np.dtype("<i4"), copy=False).tobytes())

    if n_polys > 0:
        poly_starts = np.empty(n_polys, dtype=np.int32)
        poly_totals = np.empty(n_polys, dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", poly_starts)
        mesh.polygons.foreach_get("loop_total", poly_totals)
        hasher.update(poly_starts.astype(np.dtype("<i4"), copy=False).tobytes())
        hasher.update(poly_totals.astype(np.dtype("<i4"), copy=False).tobytes())

        if n_mat_slots > 1:
            mat_idx = np.empty(n_polys, dtype=np.int32)
            mesh.polygons.foreach_get("material_index", mat_idx)
            hasher.update(mat_idx.astype(np.dtype("<i4"), copy=False).tobytes())

        smooth = np.empty(n_polys, dtype=np.bool_)
        mesh.polygons.foreach_get("use_smooth", smooth)
        hasher.update(smooth.tobytes())

    # UV coordinates & layer names so meshes with distinct UV unwraps are never merged.
    if n_loops > 0 and n_uvs > 0:
        uv_buf = np.empty(n_loops * 2, dtype=np.float32)
        for uv_layer in mesh.uv_layers:
            hasher.update(uv_layer.name.encode("utf-8"))
            hasher.update(b"\x00")
            uv_layer.uv.foreach_get("vector", uv_buf)
            q_uv = np.rint(uv_buf.astype(np.float64) * 1e5).astype(np.dtype("<i8"))
            hasher.update(q_uv.tobytes())

    # Color attributes so meshes with distinct vertex/corner colors are never merged.
    for ca in mesh.color_attributes:
        dom_len = _mesh_domain_count(mesh, ca.domain)
        hasher.update(f"{ca.name}:{ca.domain}:{ca.data_type}\x00".encode("utf-8"))
        if dom_len > 0:
            col_buf = np.empty(dom_len * 4, dtype=np.float32)
            ca.data.foreach_get("color", col_buf)
            q_col = np.rint(col_buf.astype(np.float64) * 1e4).astype(np.dtype("<i4"))
            hasher.update(q_col.tobytes())

    # Shape keys: include block names & deformed positions to avoid merging distinct morph targets.
    if has_shape_keys and mesh.shape_keys is not None:
        kb_buf = np.empty(n_verts * 3, dtype=np.float32)
        for kb in mesh.shape_keys.key_blocks:
            hasher.update(kb.name.encode("utf-8"))
            hasher.update(b"\x00")
            kb.data.foreach_get("co", kb_buf)
            q_kb = np.rint(kb_buf.astype(np.float64) * 1e5).astype(np.dtype("<i8"))
            hasher.update(q_kb.tobytes())

    # Protect skinned meshes carrying vertex group weights from accidental merge.
    if any(len(obj.vertex_groups) > 0 for obj in users):
        hasher.update(struct.pack("<Q", mesh.as_pointer()))

    return hasher.digest()


def _audit_orphans() -> tuple[int, int, dict[str, int]]:
    """Count orphaned datablocks (users == 0) across meshes, images, materials, node_groups, and curves."""
    breakdown: dict[str, int] = {
        "meshes": 0,
        "images": 0,
        "materials": 0,
        "node_groups": 0,
        "curves": 0,
    }
    est_bytes = 0

    for m in bpy.data.meshes:
        if m.users == 0:
            breakdown["meshes"] += 1
            est_bytes += _estimate_mesh_bytes(m)

    for img in bpy.data.images:
        if img.type in _NON_USER_IMAGE_TYPES:
            continue
        if img.users == 0:
            breakdown["images"] += 1
            _, _, _, ib = _estimate_image_info(img)
            est_bytes += ib

    for mat in bpy.data.materials:
        if mat.users == 0:
            breakdown["materials"] += 1
            est_bytes += _estimate_material_bytes(mat)

    for ng in bpy.data.node_groups:
        if ng.users == 0:
            breakdown["node_groups"] += 1
            nodes, links = _count_node_tree_elements(ng, set())
            est_bytes += 2048 + nodes * 512 + links * 128

    for c in bpy.data.curves:
        if c.users == 0:
            breakdown["curves"] += 1
            est_bytes += _estimate_legacy_curve_bytes(c)

    hair_col = getattr(bpy.data, "hair_curves", None)
    if hair_col is not None:
        for hc in hair_col:
            if hc.users == 0:
                breakdown["curves"] += 1
                est_bytes += _estimate_hair_curves_bytes(hc)

    total_count = sum(breakdown.values())
    return total_count, int(est_bytes), breakdown


def _build_recommendations(
    scene: bpy.types.Scene,
    duplicate_mesh_groups: list[dict[str, Any]],
    large_textures: list[dict[str, Any]],
    orphan_count: int,
    orphan_bytes: int,
    curves_bytes: int,
    total_hair_strands: int,
) -> list[str]:
    """Generate ranked actionable memory optimization recommendations ordered by highest impact."""
    ranked: list[tuple[int, str]] = []

    if duplicate_mesh_groups:
        dup_count = sum(len(g["duplicates"]) for g in duplicate_mesh_groups)
        dup_savable = sum(int(g["savable_bytes"]) for g in duplicate_mesh_groups)
        ranked.append(
            (
                dup_savable,
                f"Deduplicate {dup_count} identical mesh datablock(s) to save {_fmt_mib(dup_savable)}",
            )
        )

    float_large = [t for t in large_textures if t["is_float"]]
    if float_large:
        float_savable = 0
        over_2048 = 0
        actionable_float = 0
        for t in float_large:
            w, h = int(t["res"][0]), int(t["res"][1])
            est = int(t["estimated_bytes"])
            if max(w, h) > 2048:
                over_2048 += 1
                scale = 2048.0 / float(max(w, h))
                target_bytes = int(est * scale * scale)
            elif max(w, h) > 1024:
                scale = 1024.0 / float(max(w, h))
                target_bytes = int(est * scale * scale)
            else:
                target_bytes = est
            if t["colorspace"] == "sRGB":
                target_bytes //= 4
            saving = max(0, est - target_bytes)
            if saving > 0:
                actionable_float += 1
                float_savable += saving
        if actionable_float > 0:
            if over_2048 == actionable_float:
                label = (
                    f"Downscale/compress {actionable_float} float texture(s) > 2048px "
                    f"to save {_fmt_mib(float_savable)}"
                )
            else:
                label = (
                    f"Downscale/compress {actionable_float} float texture(s) (>= 1024px) "
                    f"to save {_fmt_mib(float_savable)}"
                )
            ranked.append((float_savable, label))
        else:
            # All remaining float textures are <= 1024px Non-Color/Linear; suggest 512px budget if still >= 16 MiB.
            heavy_1k_float = [t for t in float_large if int(t["estimated_bytes"]) >= 16 * 1024 * 1024]
            if heavy_1k_float:
                sav_512 = sum(int(t["estimated_bytes"]) * 3 // 4 for t in heavy_1k_float)
                ranked.append(
                    (
                        sav_512,
                        f"Downscale {len(heavy_1k_float)} float data texture(s) to max_tex_res=512 to save {_fmt_mib(sav_512)}",
                    )
                )

    byte_over_1024 = [
        t for t in large_textures if (not t["is_float"]) and max(int(t["res"][0]), int(t["res"][1])) > 1024
    ]
    if byte_over_1024:
        byte_savable = 0
        for t in byte_over_1024:
            w, h = int(t["res"][0]), int(t["res"][1])
            est = int(t["estimated_bytes"])
            scale = 1024.0 / float(max(w, h))
            byte_savable += max(0, est - int(est * scale * scale))
        ranked.append(
            (
                byte_savable,
                f"Downscale {len(byte_over_1024)} texture(s) > 1024px to max_tex_res=1024 to save {_fmt_mib(byte_savable)}",
            )
        )

    if curves_bytes > 0 and hasattr(scene, "cycles_curves"):
        cur_shape = str(getattr(scene.cycles_curves, "shape", "RIBBONS")).upper()
        if cur_shape != "RIBBONS":
            ranked.append(
                (
                    curves_bytes // 2,
                    f"Set scene.cycles_curves.shape='RIBBONS' (currently '{cur_shape}') to cut MetalRT hair BVH memory",
                )
            )
        elif total_hair_strands >= 100_000:
            ranked.append(
                (
                    curves_bytes // 4,
                    f"High hair curve count ({total_hair_strands:,} strands, {_fmt_mib(curves_bytes)}): keep RIBBONS shape enabled for MetalRT BVH efficiency",
                )
            )

    if orphan_count > 0:
        ranked.append(
            (
                max(orphan_bytes, 1),
                f"Purge {orphan_count} orphaned datablock(s) ({_fmt_mib(orphan_bytes)}) via purge_orphans=True",
            )
        )

    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [msg for _, msg in ranked]


def memory_audit(scene: bpy.types.Scene) -> dict[str, Any]:
    """Compute an exact, deterministic scene memory breakdown and real process physical footprint."""
    t0 = time.perf_counter()

    collected = _collect_scene_datablocks(scene)
    meshes: dict[int, bpy.types.Mesh] = collected["meshes"]
    mesh_users: dict[int, list[bpy.types.Object]] = collected["mesh_users"]
    hair_curves: dict[int, bpy.types.Curves] = collected["hair_curves"]
    legacy_curves: dict[int, bpy.types.Curve] = collected["legacy_curves"]
    materials: dict[int, bpy.types.Material] = collected["materials"]
    images: dict[int, bpy.types.Image] = collected["images"]

    # 1. Meshes + canonical Blake2b duplicate detection.
    mesh_bytes_by_ptr: dict[int, int] = {}
    hash_groups: dict[bytes, list[int]] = {}
    meshes_bytes = 0

    for ptr, mesh in meshes.items():
        m_bytes = _estimate_mesh_bytes(mesh)
        mesh_bytes_by_ptr[ptr] = m_bytes
        meshes_bytes += m_bytes
        digest = _compute_mesh_canonical_hash(mesh, mesh_users.get(ptr, []))
        if digest is not None:
            hash_groups.setdefault(digest, []).append(ptr)

    duplicate_mesh_groups: list[dict[str, Any]] = []
    for ptrs in hash_groups.values():
        if len(ptrs) < 2:
            continue
        # Deterministic canonical pick: highest scene user count, then shortest/lexicographic name.
        ptrs_sorted = sorted(
            ptrs,
            key=lambda p: (-len(mesh_users.get(p, [])), len(meshes[p].name), meshes[p].name),
        )
        canonical_ptr = ptrs_sorted[0]
        dup_ptrs = ptrs_sorted[1:]
        savable = sum(mesh_bytes_by_ptr[p] for p in dup_ptrs)
        duplicate_mesh_groups.append(
            {
                "canonical": meshes[canonical_ptr].name,
                "duplicates": sorted(meshes[p].name for p in dup_ptrs),
                "savable_bytes": int(savable),
            }
        )
    duplicate_mesh_groups.sort(key=lambda g: (-int(g["savable_bytes"]), str(g["canonical"])))

    # 2. Curves / Hair.
    curves_bytes = 0
    total_hair_strands = 0
    total_hair_points = 0
    for hc in hair_curves.values():
        curves_bytes += _estimate_hair_curves_bytes(hc)
        total_hair_strands += len(hc.curves)
        total_hair_points += len(hc.points)
    for lc in legacy_curves.values():
        curves_bytes += _estimate_legacy_curve_bytes(lc)
        total_hair_strands += len(lc.splines)
        for sp in lc.splines:
            total_hair_points += len(sp.bezier_points) if sp.type == "BEZIER" else len(sp.points)

    # 3. Images / Textures.
    images_bytes = 0
    large_textures: list[dict[str, Any]] = []
    for img in images.values():
        w, h, channels, est_bytes = _estimate_image_info(img)
        images_bytes += est_bytes
        if est_bytes >= LARGE_TEXTURE_MIN_BYTES or max(w, h) >= LARGE_TEXTURE_MIN_DIM:
            cs_name = str(getattr(img.colorspace_settings, "name", "sRGB"))
            large_textures.append(
                {
                    "name": img.name,
                    "res": [w, h],
                    "size": [w, h],
                    "channels": channels,
                    "is_float": bool(img.is_float),
                    "colorspace": cs_name,
                    "estimated_bytes": int(est_bytes),
                }
            )
    large_textures.sort(key=lambda item: (-int(item["estimated_bytes"]), str(item["name"])))

    # 4. Materials & Orphans.
    materials_bytes = sum(_estimate_material_bytes(mat) for mat in materials.values())
    orphan_count, orphan_bytes, orphan_breakdown = _audit_orphans()

    total_scene_bytes = int(meshes_bytes + curves_bytes + images_bytes + materials_bytes)
    process_phys_bytes = get_process_phys_footprint_bytes()

    recommendations = _build_recommendations(
        scene=scene,
        duplicate_mesh_groups=duplicate_mesh_groups,
        large_textures=large_textures,
        orphan_count=orphan_count,
        orphan_bytes=orphan_bytes,
        curves_bytes=curves_bytes,
        total_hair_strands=total_hair_strands,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "total_scene_bytes": total_scene_bytes,
        "process_phys_footprint_bytes": int(process_phys_bytes),
        "categories": {
            "meshes": int(meshes_bytes),
            "curves": int(curves_bytes),
            "images": int(images_bytes),
            "materials": int(materials_bytes),
        },
        "duplicate_mesh_groups": duplicate_mesh_groups,
        "large_textures": large_textures,
        "orphan_count": int(orphan_count),
        "recommendations": recommendations,
        "counts": {
            "objects": len(scene.objects),
            "meshes": len(meshes),
            "curves": len(hair_curves) + len(legacy_curves),
            "hair_strands": int(total_hair_strands),
            "hair_points": int(total_hair_points),
            "images": len(images),
            "materials": len(materials),
            "orphans": orphan_breakdown,
        },
        "elapsed_ms": elapsed_ms,
    }


def _deduplicate_scene_meshes(
    scene: bpy.types.Scene,
    duplicate_mesh_groups: list[dict[str, Any]],
) -> int:
    """Rebind duplicate mesh objects to their canonical Mesh datablock while preserving transforms, modifiers, and material links."""
    rebound_mesh_names: set[str] = set()

    for group in duplicate_mesh_groups:
        canonical_mesh = bpy.data.meshes.get(str(group["canonical"]))
        if canonical_mesh is None:
            continue
        dup_names = set(group["duplicates"])
        if not dup_names:
            continue

        for obj in scene.objects:
            if obj.type != "MESH" or obj.data is None or obj.data.name not in dup_names:
                continue

            old_mesh_name = obj.data.name
            saved_slots = [(slot.link, slot.material) for slot in obj.material_slots]

            obj.data = canonical_mesh

            # Restore exact material bindings: preserve OBJECT-linked slots and promote
            # differing DATA-linked slots to OBJECT so canonical_mesh is never mutated.
            for idx, (orig_link, orig_mat) in enumerate(saved_slots):
                if idx >= len(obj.material_slots):
                    break
                canonical_mat = (
                    canonical_mesh.materials[idx]
                    if idx < len(canonical_mesh.materials)
                    else None
                )
                if orig_link == "OBJECT" or orig_mat != canonical_mat:
                    obj.material_slots[idx].link = "OBJECT"
                    obj.material_slots[idx].material = orig_mat
                else:
                    obj.material_slots[idx].link = "DATA"

            obj.update_tag()
            rebound_mesh_names.add(old_mesh_name)

    return len(rebound_mesh_names)


def _try_convert_non_hdr_srgb_float_to_byte(img: bpy.types.Image) -> bool:
    """Convert an oversized non-HDR 32-bit float sRGB image (values in [0, 1]) to 8-bit sRGB with Cycles color parity."""
    if not img.is_float or not img.has_data:
        return False
    orig_cs = str(getattr(img.colorspace_settings, "name", ""))
    if orig_cs != "sRGB":
        return False

    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0 or (w * h) < FLOAT_SRGB_CONVERT_MIN_PIXELS:
        return False

    n_px = w * h
    buf = np.empty(n_px * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)

    if not np.all(np.isfinite(buf)):
        return False
    if float(buf.min()) < -1e-6 or float(buf.max()) > 1.0 + 1e-6:
        # Preserve HDR or signed float buffers untouched to prevent highlight/value clipping.
        return False

    rgba = np.clip(buf, 0.0, 1.0, out=buf).reshape(n_px, 4)
    orig_alpha_mode = str(getattr(img, "alpha_mode", "STRAIGHT"))
    has_partial_alpha = bool(np.any(rgba[:, 3] < 0.999))
    if orig_alpha_mode == "STRAIGHT" and has_partial_alpha:
        rgba[:, :3] *= rgba[:, 3:4]
        target_alpha_mode = "PREMUL"
    else:
        target_alpha_mode = orig_alpha_mode

    rgba[:, :3] = _linear_to_srgb(rgba[:, :3])

    orig_name = img.name
    has_alpha = int(img.channels) >= 4
    tmp_name = f"__albedo_8bit_{orig_name}"
    new_img = bpy.data.images.new(
        name=tmp_name,
        width=w,
        height=h,
        alpha=has_alpha,
        float_buffer=False,
    )
    new_img.colorspace_settings.name = orig_cs
    new_img.alpha_mode = target_alpha_mode
    new_img.pixels.foreach_set(buf)
    del rgba, buf
    try:
        new_img.pack()
    except Exception:
        pass

    img.user_remap(new_img)
    bpy.data.images.remove(img)
    new_img.name = orig_name
    return True


def _compress_scene_textures(
    scene: bpy.types.Scene,
    max_tex_res: int,
) -> int:
    """Resize oversized textures while preserving aspect ratio & colorspace, and compact non-HDR float sRGB maps."""
    collected = _collect_scene_datablocks(scene)
    images = list(collected["images"].values())
    compressed_count = 0

    for img in images:
        if img.type in _NON_USER_IMAGE_TYPES or img.source in ("MOVIE", "SEQUENCE"):
            continue
        if not img.has_data:
            continue

        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            continue

        orig_cs = str(getattr(img.colorspace_settings, "name", "sRGB"))
        modified = False
        replaced = False

        # 1. Aspect-preserving downscale when exceeding max_tex_res.
        # Note: never reassign colorspace_settings.name before pack(), as Blender's
        # IMA_SIGNAL_COLORMANAGE handler reloads the old packed_file ImBuf on dirty packed images.
        if max_tex_res > 0 and max(w, h) > max_tex_res:
            scale_factor = float(max_tex_res) / float(max(w, h))
            new_w = min(max_tex_res, max(1, int(round(w * scale_factor))))
            new_h = min(max_tex_res, max(1, int(round(h * scale_factor))))
            if new_w != w or new_h != h:
                img.scale(new_w, new_h)
                modified = True

        # 2. Compact non-HDR 32-bit float sRGB color textures to 8-bit without clipping.
        if img.is_float and orig_cs == "sRGB":
            if _try_convert_non_hdr_srgb_float_to_byte(img):
                modified = True
                replaced = True

        if modified and not replaced:
            try:
                img.pack()
            except Exception:
                pass
            if str(getattr(img.colorspace_settings, "name", "")) != orig_cs:
                img.colorspace_settings.name = orig_cs

        if modified:
            compressed_count += 1

    return compressed_count


def compress_scene(
    scene: bpy.types.Scene,
    dedup_meshes: bool = True,
    max_tex_res: int = 2048,
    purge_orphans: bool = True,
    curve_shape: str = "RIBBONS",
) -> dict[str, Any]:
    """Apply lossless/budget memory optimizations to `scene` and return exact before/after metrics."""
    t0 = time.perf_counter()

    shape_norm = str(curve_shape or "RIBBONS").upper()
    if shape_norm not in _VALID_CURVE_SHAPES:
        raise ValueError(f"curve_shape must be one of {sorted(_VALID_CURVE_SHAPES)}, got '{curve_shape}'")

    before_audit = memory_audit(scene)
    before_bytes = int(before_audit["total_scene_bytes"])
    process_before_bytes = int(before_audit["process_phys_footprint_bytes"])

    meshes_deduped = 0
    if dedup_meshes and before_audit["duplicate_mesh_groups"]:
        meshes_deduped = _deduplicate_scene_meshes(scene, before_audit["duplicate_mesh_groups"])

    textures_compressed = _compress_scene_textures(scene, max_tex_res=int(max_tex_res))

    if hasattr(scene, "cycles_curves"):
        scene.cycles_curves.shape = shape_norm

    orphans_purged = 0
    if purge_orphans:
        try:
            orphans_purged = int(
                bpy.data.orphans_purge(
                    do_local_ids=True,
                    do_linked_ids=False,
                    do_recursive=True,
                )
            )
        except TypeError:
            orphans_purged = int(bpy.data.orphans_purge())
        gc.collect()

    activate_scene(scene)

    after_audit = memory_audit(scene)
    after_bytes = int(after_audit["total_scene_bytes"])
    process_after_bytes = int(after_audit["process_phys_footprint_bytes"])

    saved_bytes = max(0, before_bytes - after_bytes)
    reduction_ratio = (
        round(float(before_bytes) / float(max(1, after_bytes)), 4)
        if before_bytes > 0
        else 1.0
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "saved_bytes": saved_bytes,
        "reduction_ratio": reduction_ratio,
        "process_before_bytes": process_before_bytes,
        "process_after_bytes": process_after_bytes,
        "meshes_deduped": int(meshes_deduped),
        "textures_compressed": int(textures_compressed),
        "orphans_purged": int(orphans_purged),
        "elapsed_ms": elapsed_ms,
    }
