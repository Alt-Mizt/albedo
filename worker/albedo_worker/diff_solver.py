"""Gradient-guided differentiable inverse scene optimization via PRB / SPSA + Adam."""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable

import bpy
import numpy as np

from .shm import HEADER_FMT as SHM_HEADER_FMT
from .shm import DTYPE_F32 as SHM_DTYPE_F32
from .shm import SHM_MAGIC, read_shm_frame
from .utils import (
    activate_scene,
    configure_cycles_metalrt,
    get_gn_input,
    resolve_camera,
    set_gn_input,
)

try:
    import gpu as _bpy_gpu
except Exception:
    _bpy_gpu = None

_AXIS_MAP: dict[str, int] = {"x": 0, "y": 1, "z": 2}
_CHANNEL_MAP: dict[str, int] = {"r": 0, "g": 1, "b": 2, "a": 3, "x": 0, "y": 1, "z": 2}
_TRANSFORM_ALIASES: dict[str, str] = {
    "location": "location",
    "loc": "location",
    "rotation": "rotation_euler",
    "rot": "rotation_euler",
    "rotation_euler": "rotation_euler",
    "scale": "scale",
    "scl": "scale",
}
_MATERIAL_SOCKET_ALIASES: dict[str, str] = {
    "specular": "specular_ior_level",
    "coat": "coat_weight",
    "sheen": "sheen_weight",
    "transmission": "transmission_weight",
    "subsurface": "subsurface_weight",
    "emission": "emission_color",
}
_VALID_MODES = frozenset({"eevee", "cycles", "hybrid", "prb"})
_VALID_BACKENDS = frozenset({"auto", "prb", "spsa", "spsa_gpuoffscreen", "spsa_render"})
_PRB_MAGIC = b"ALBEDOGR"
_PRB_HEADER_FMT = "<8s4I"
_PRB_HEADER_SIZE = struct.calcsize(_PRB_HEADER_FMT)  # 24 bytes
_PRB_MATERIAL_OFFSETS: dict[str, int] = {
    "roughness": 3,
    "metallic": 4,
    "coat_weight": 5,
    "melanin": 6,
}

_GPU_INIT_DONE = False
_GPU_INIT_OK = False


@dataclass
class _ResolvedParam:
    kind: str
    target: str
    prop: str
    index: int | None
    lo: float
    hi: float
    initial: float
    getter: Callable[[], float]
    setter: Callable[[float], None]
    restore: Callable[[], None] | None = None
    norm_prop: str = ""
    resolved_channel: int | None = None
    prb_supported: bool = False
    prb_shader_index: int | None = None
    prb_light_index: int | None = None
    prb_light_data_name: str | None = None
    prb_light_color_scale: float = 1.0


def _norm_key(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _split_suffix_index(
    prop: str,
    explicit_index: int | None,
    suffix_map: dict[str, int],
) -> tuple[str, int | None]:
    """Split trailing `_x/_y/_z/_r/_g/_b` or `.x/.r` suffix when no explicit index is given."""
    if explicit_index is not None:
        return _norm_key(prop), int(explicit_index)
    raw = prop.strip().lower()
    for sep in (".", "_"):
        if sep in raw:
            base, tail = raw.rsplit(sep, 1)
            if tail in suffix_map and base:
                return _norm_key(base), suffix_map[tail]
    return _norm_key(prop), None


def _default_bounds_for_prop(kind: str, prop_norm: str) -> tuple[float, float]:
    if kind == "material":
        if prop_norm == "ior":
            return 1.0, 3.0
        if "emission_strength" in prop_norm:
            return 0.0, 100.0
        return 0.0, 1.0
    if kind == "light":
        if prop_norm == "energy":
            return 0.0, 10000.0
        if prop_norm in ("size", "size_y", "shadow_soft_size"):
            return 0.01, 20.0
        if prop_norm == "color":
            return 0.0, 1.0
        if prop_norm.startswith("rotation"):
            return -math.pi, math.pi
        return -100.0, 100.0
    if kind == "camera":
        if prop_norm == "lens":
            return 10.0, 300.0
        if prop_norm.startswith("rotation"):
            return -math.pi, math.pi
        return -100.0, 100.0
    if kind == "object":
        if prop_norm.startswith("rotation"):
            return -math.pi, math.pi
        if prop_norm.startswith("scale"):
            return 0.01, 100.0
        return -100.0, 100.0
    return -1e4, 1e4


def _resolve_object(scene: bpy.types.Scene, name: str) -> bpy.types.Object:
    obj = scene.objects.get(name) or bpy.data.objects.get(name)
    if obj is None:
        raise KeyError(f"Object '{name}' not found in scene '{scene.name}'")
    return obj


def _make_transform_accessor(
    obj: bpy.types.Object,
    prop_norm: str,
    idx: int | None,
) -> tuple[Callable[[], float], Callable[[float], None], Callable[[], None] | None] | None:
    if prop_norm == "scale_uniform":
        orig_scale = (float(obj.scale[0]), float(obj.scale[1]), float(obj.scale[2]))

        def _get_u() -> float:
            return float((obj.scale[0] + obj.scale[1] + obj.scale[2]) / 3.0)

        def _set_u(val: float) -> None:
            v = float(val)
            obj.scale = (v, v, v)
            obj.update_tag()

        def _restore_u() -> None:
            obj.scale = orig_scale
            obj.update_tag()

        return _get_u, _set_u, _restore_u

    attr = _TRANSFORM_ALIASES.get(prop_norm)
    if attr is None:
        return None
    if idx is None or idx not in (0, 1, 2):
        raise ValueError(
            f"Transform property '{prop_norm}' on '{obj.name}' requires axis index 0/1/2 or _x/_y/_z suffix"
        )
    ax = int(idx)

    def _get() -> float:
        return float(getattr(obj, attr)[ax])

    def _set(val: float) -> None:
        vec = list(getattr(obj, attr))
        vec[ax] = float(val)
        setattr(obj, attr, tuple(vec))
        obj.update_tag()

    return _get, _set, None


def _find_material_bsdf(mat: bpy.types.Material) -> bpy.types.ShaderNode:
    if mat.node_tree is None:
        raise ValueError(f"Material '{mat.name}' does not have a shader node tree")
    nodes = mat.node_tree.nodes

    # Prefer a Principled BSDF / Principled Hair BSDF feeding Material Output.
    for node in nodes:
        if node.type == "OUTPUT_MATERIAL":
            surf = node.inputs.get("Surface")
            if surf is not None and surf.is_linked:
                src = surf.links[0].from_node
                if src.type in ("BSDF_PRINCIPLED", "BSDF_HAIR_PRINCIPLED"):
                    return src

    for ntype in ("BSDF_PRINCIPLED", "BSDF_HAIR_PRINCIPLED"):
        for node in nodes:
            if node.type == ntype:
                return node

    raise ValueError(
        f"Material '{mat.name}' has no Principled BSDF or Principled Hair BSDF node"
    )


def _find_node_input(node: bpy.types.ShaderNode, prop_norm: str) -> bpy.types.NodeSocket | None:
    lookup = {_norm_key(inp.name): inp for inp in node.inputs}
    if prop_norm in lookup:
        return lookup[prop_norm]
    alias = _MATERIAL_SOCKET_ALIASES.get(prop_norm)
    if alias and alias in lookup:
        return lookup[alias]
    return None


def _resolve_material_param(
    mat_name: str,
    prop: str,
    raw_index: int | None,
) -> tuple[Callable[[], float], Callable[[float], None], str, int | None, bool]:
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        raise KeyError(f"Material '{mat_name}' not found")
    node = _find_material_bsdf(mat)

    direct_norm = _norm_key(prop)
    sock = _find_node_input(node, direct_norm)
    chan_idx: int | None = int(raw_index) if raw_index is not None else None
    matched_norm = direct_norm

    if sock is None:
        base_norm, parsed_idx = _split_suffix_index(prop, raw_index, _CHANNEL_MAP)
        sock = _find_node_input(node, base_norm)
        if sock is not None:
            chan_idx = parsed_idx
            matched_norm = base_norm

    if sock is None:
        available = [inp.name for inp in node.inputs]
        raise KeyError(
            f"Input '{prop}' not found on {node.bl_idname} of material '{mat_name}' "
            f"(available: {available[:12]}...)"
        )

    canon_prop = _MATERIAL_SOCKET_ALIASES.get(matched_norm, matched_norm)
    sock_unlinked = not bool(getattr(sock, "is_linked", False))
    def_val = sock.default_value
    is_vector = hasattr(def_val, "__len__") and not isinstance(def_val, (str, bytes))

    if is_vector:
        n_comp = len(def_val)
        if chan_idx is None:
            raise ValueError(
                f"Material input '{sock.name}' on '{mat_name}' is a {n_comp}-component vector; "
                f"specify 'index' (0..{n_comp - 1}) or suffix like '_r/_g/_b'"
            )
        if chan_idx < 0 or chan_idx >= n_comp:
            raise IndexError(
                f"Channel index {chan_idx} out of range for '{sock.name}' (len={n_comp})"
            )
        c_idx = int(chan_idx)

        def _get_vec() -> float:
            return float(sock.default_value[c_idx])

        def _set_vec(val: float) -> None:
            vec = list(sock.default_value)
            vec[c_idx] = float(val)
            sock.default_value = tuple(vec)
            mat.update_tag()

        prb_ok = sock_unlinked and canon_prop == "base_color" and c_idx in (0, 1, 2)
        return _get_vec, _set_vec, canon_prop, c_idx, prb_ok

    def _get_scalar() -> float:
        return float(sock.default_value)

    def _set_scalar(val: float) -> None:
        sock.default_value = float(val)
        mat.update_tag()

    prb_ok = sock_unlinked and canon_prop in _PRB_MATERIAL_OFFSETS
    return _get_scalar, _set_scalar, canon_prop, None, prb_ok


def _resolve_light_param(
    scene: bpy.types.Scene,
    light_name: str,
    prop: str,
    raw_index: int | None,
) -> tuple[Callable[[], float], Callable[[float], None], str, int | None, bool, str, float]:
    obj = _resolve_object(scene, light_name)
    if obj.type != "LIGHT" or obj.data is None:
        raise ValueError(f"Object '{light_name}' is not a LIGHT (type={obj.type})")
    ldata = obj.data
    ldata_name = str(ldata.name)

    prop_norm, parsed_idx = _split_suffix_index(prop, raw_index, _CHANNEL_MAP)

    # Check object transforms first (location/rotation/scale).
    if prop_norm in _TRANSFORM_ALIASES or prop_norm == "scale_uniform":
        t_norm, t_idx = _split_suffix_index(prop, raw_index, _AXIS_MAP)
        acc = _make_transform_accessor(obj, t_norm, t_idx)
        assert acc is not None
        return acc[0], acc[1], t_norm, t_idx, False, ldata_name, 1.0

    # Light RGB color channel.
    if prop_norm == "color":
        if parsed_idx is None or parsed_idx not in (0, 1, 2):
            raise ValueError(
                f"Light 'color' on '{light_name}' requires index 0/1/2 or '_r/_g/_b' suffix"
            )
        c_idx = int(parsed_idx)

        def _get_col() -> float:
            return float(ldata.color[c_idx])

        def _set_col(val: float) -> None:
            col = list(ldata.color)
            col[c_idx] = float(val)
            ldata.color = tuple(col)
            ldata.update_tag()
            obj.update_tag()

        color_scale = math.pow(2.0, float(getattr(ldata, "exposure", 0.0)))
        if bool(getattr(ldata, "use_temperature", False)):
            temp_col = getattr(ldata, "temperature_color", None)
            if temp_col is not None and len(temp_col) > c_idx:
                color_scale *= float(temp_col[c_idx])
        return _get_col, _set_col, "color", c_idx, True, ldata_name, color_scale

    # Scalar light data attributes (with cross-type size fallback).
    attr_name = _norm_key(prop)
    if attr_name == "power":
        attr_name = "energy"
    elif attr_name == "size" and not hasattr(ldata, "size"):
        if hasattr(ldata, "shadow_soft_size"):
            attr_name = "shadow_soft_size"
        elif hasattr(ldata, "angle"):
            attr_name = "angle"

    if not hasattr(ldata, attr_name):
        raise KeyError(f"Light '{light_name}' has no property '{prop}'")

    def _get_data() -> float:
        return float(getattr(ldata, attr_name))

    def _set_data(val: float) -> None:
        setattr(ldata, attr_name, float(val))
        ldata.update_tag()
        obj.update_tag()

    return _get_data, _set_data, attr_name, None, (attr_name == "energy"), ldata_name, 1.0


def _resolve_object_param(
    scene: bpy.types.Scene,
    obj_name: str,
    prop: str,
    raw_index: int | None,
) -> tuple[Callable[[], float], Callable[[float], None], str]:
    obj = _resolve_object(scene, obj_name)
    prop_norm, parsed_idx = _split_suffix_index(prop, raw_index, _AXIS_MAP)
    acc = _make_transform_accessor(obj, prop_norm, parsed_idx)
    if acc is None:
        raise ValueError(
            f"Unsupported object property '{prop}' on '{obj_name}' "
            "(expected location, rotation_euler, scale, or scale_uniform)"
        )
    return acc[0], acc[1], prop_norm


def _resolve_camera_param(
    scene: bpy.types.Scene,
    cam_name: str,
    prop: str,
    raw_index: int | None,
) -> tuple[Callable[[], float], Callable[[float], None], str]:
    obj = _resolve_object(scene, cam_name)
    if obj.type != "CAMERA" or obj.data is None:
        raise ValueError(f"Object '{cam_name}' is not a CAMERA (type={obj.type})")
    cdata = obj.data

    prop_norm, parsed_idx = _split_suffix_index(prop, raw_index, _AXIS_MAP)
    if prop_norm in _TRANSFORM_ALIASES or prop_norm == "scale_uniform":
        acc = _make_transform_accessor(obj, prop_norm, parsed_idx)
        assert acc is not None
        return acc[0], acc[1], prop_norm

    raw_low = prop.strip().lower()
    if raw_low in ("focus_distance", "dof.focus_distance"):

        def _get_fd() -> float:
            return float(cdata.dof.focus_distance)

        def _set_fd(val: float) -> None:
            cdata.dof.focus_distance = float(val)
            cdata.update_tag()
            obj.update_tag()

        return _get_fd, _set_fd, "focus_distance"

    if raw_low in ("aperture_fstop", "dof.aperture_fstop"):

        def _get_fs() -> float:
            return float(cdata.dof.aperture_fstop)

        def _set_fs(val: float) -> None:
            cdata.dof.aperture_fstop = float(val)
            cdata.update_tag()
            obj.update_tag()

        return _get_fs, _set_fs, "aperture_fstop"

    attr_name = _norm_key(prop)
    if not hasattr(cdata, attr_name):
        raise KeyError(f"Camera '{cam_name}' has no property '{prop}'")

    def _get_cam() -> float:
        return float(getattr(cdata, attr_name))

    def _set_cam(val: float) -> None:
        setattr(cdata, attr_name, float(val))
        cdata.update_tag()
        obj.update_tag()

    return _get_cam, _set_cam, attr_name


def _resolve_modifier_param(
    scene: bpy.types.Scene,
    obj_name: str,
    param: dict[str, Any],
) -> tuple[Callable[[], float], Callable[[float], None], str]:
    obj = _resolve_object(scene, obj_name)
    mod_name = param.get("modifier")
    sock_name = param.get("socket")
    prop_str = str(param.get("prop") or "")
    raw_index = param.get("index")

    mod: bpy.types.Modifier | None = None
    sock_key = ""

    if mod_name and sock_name:
        mod = obj.modifiers.get(str(mod_name))
        if mod is None:
            raise KeyError(f"Modifier '{mod_name}' not found on object '{obj.name}'")
        sock_key = str(sock_name)
    else:
        if not prop_str:
            raise ValueError(
                f"Modifier parameter on '{obj.name}' requires 'prop' ('Modifier:Socket') or 'modifier'+'socket'"
            )
        sock_key = prop_str
        for sep in (":", "."):
            if sep in prop_str:
                m_part, s_part = prop_str.split(sep, 1)
                cand = obj.modifiers.get(m_part)
                if cand is not None:
                    mod = cand
                    sock_key = s_part
                    break
        if mod is None:
            for m in obj.modifiers:
                try:
                    _ = get_gn_input(m, sock_key)
                    mod = m
                    break
                except KeyError:
                    continue

    if mod is None:
        raise KeyError(f"Modifier input '{prop_str or sock_name}' not found on object '{obj.name}'")

    cur_val = get_gn_input(mod, sock_key)
    is_vec = hasattr(cur_val, "__len__") and not isinstance(cur_val, (str, bytes))
    if is_vec:
        if raw_index is None:
            raise ValueError(
                f"Vector modifier input '{mod.name}:{sock_key}' on '{obj.name}' requires 'index'"
            )
        idx = int(raw_index)

        def _get_mv() -> float:
            return float(get_gn_input(mod, sock_key)[idx])

        def _set_mv(val: float) -> None:
            vec = list(get_gn_input(mod, sock_key))
            vec[idx] = float(val)
            set_gn_input(obj, mod, sock_key, tuple(vec))

        return _get_mv, _set_mv, f"{mod.name}:{sock_key}"

    def _get_ms() -> float:
        return float(get_gn_input(mod, sock_key))

    def _set_ms(val: float) -> None:
        set_gn_input(obj, mod, sock_key, float(val))

    return _get_ms, _set_ms, f"{mod.name}:{sock_key}"


def _resolve_parameters(
    scene: bpy.types.Scene,
    parameters: list[dict[str, Any]],
) -> list[_ResolvedParam]:
    if not parameters:
        raise ValueError("solve_differentiable requires at least one parameter descriptor")

    resolved: list[_ResolvedParam] = []
    for i, raw in enumerate(parameters):
        if not isinstance(raw, dict):
            raise ValueError(f"Parameter at index {i} must be a dict")
        kind = str(raw.get("kind", "")).strip().lower()
        target = str(raw.get("target", "")).strip()
        if not kind or not target:
            raise ValueError(f"Parameter at index {i} requires non-empty 'kind' and 'target'")

        raw_index = raw.get("index")
        index_val = int(raw_index) if raw_index is not None else None
        prop = str(raw.get("prop") or "").strip()

        resolved_channel: int | None = index_val
        prb_supported = False
        prb_light_data_name: str | None = None
        prb_light_color_scale = 1.0

        if kind == "material":
            if not prop:
                raise ValueError(f"Material parameter at index {i} requires 'prop'")
            getter, setter, norm_prop, resolved_channel, prb_supported = _resolve_material_param(
                target, prop, index_val
            )
            canon_kind = "material"
        elif kind == "light":
            if not prop:
                raise ValueError(f"Light parameter at index {i} requires 'prop'")
            (
                getter,
                setter,
                norm_prop,
                resolved_channel,
                prb_supported,
                prb_light_data_name,
                prb_light_color_scale,
            ) = _resolve_light_param(scene, target, prop, index_val)
            canon_kind = "light"
        elif kind == "object":
            if not prop:
                raise ValueError(f"Object parameter at index {i} requires 'prop'")
            getter, setter, norm_prop = _resolve_object_param(scene, target, prop, index_val)
            canon_kind = "object"
        elif kind == "camera":
            if not prop:
                raise ValueError(f"Camera parameter at index {i} requires 'prop'")
            getter, setter, norm_prop = _resolve_camera_param(scene, target, prop, index_val)
            canon_kind = "camera"
        elif kind in ("modifier", "modifier_input"):
            getter, setter, canonical_mod_prop = _resolve_modifier_param(scene, target, raw)
            if not prop:
                prop = canonical_mod_prop
            norm_prop = canonical_mod_prop
            canon_kind = "modifier"
        else:
            raise ValueError(
                f"Unsupported parameter kind '{kind}' at index {i} "
                "(expected 'material', 'light', 'object', 'camera', or 'modifier')"
            )

        def_lo, def_hi = _default_bounds_for_prop(canon_kind, norm_prop)
        lo = float(raw["min"]) if raw.get("min") is not None else def_lo
        hi = float(raw["max"]) if raw.get("max") is not None else def_hi
        if hi < lo:
            lo, hi = hi, lo
        if abs(hi - lo) < 1e-12:
            raise ValueError(
                f"Parameter '{target}.{prop}' has degenerate bounds min={lo}, max={hi}"
            )

        initial = float(getter())
        restore_fn: Callable[[], None] | None = None
        if norm_prop == "scale_uniform" and canon_kind in ("object", "light", "camera"):
            _obj_ref = _resolve_object(scene, target)
            _orig_scale = (
                float(_obj_ref.scale[0]),
                float(_obj_ref.scale[1]),
                float(_obj_ref.scale[2]),
            )

            def _make_scale_restorer(
                o: bpy.types.Object = _obj_ref,
                s: tuple[float, float, float] = _orig_scale,
            ) -> None:
                o.scale = s
                o.update_tag()

            restore_fn = _make_scale_restorer

        raw_sh_idx = raw.get("prb_shader_index")
        raw_lt_idx = raw.get("prb_light_index")

        resolved.append(
            _ResolvedParam(
                kind=canon_kind,
                target=target,
                prop=prop,
                index=index_val,
                lo=lo,
                hi=hi,
                initial=initial,
                getter=getter,
                setter=setter,
                restore=restore_fn,
                norm_prop=norm_prop,
                resolved_channel=resolved_channel,
                prb_supported=prb_supported,
                prb_shader_index=int(raw_sh_idx) if raw_sh_idx is not None else None,
                prb_light_index=int(raw_lt_idx) if raw_lt_idx is not None else None,
                prb_light_data_name=prb_light_data_name,
                prb_light_color_scale=prb_light_color_scale,
            )
        )
    return resolved


def _load_image_raw_rgb_f32(path: str) -> np.ndarray:
    """Load an image via Blender using Non-Color so encoded sRGB PNG/JPG and linear EXR match cleanly."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = bpy.data.images.load(path, check_existing=False)
    try:
        for cs_name in ("Non-Color", "Raw"):
            try:
                img.colorspace_settings.name = cs_name
                break
            except Exception:
                continue
        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            raise RuntimeError(f"Loaded image has invalid dimensions ({w}x{h}): {path}")
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        rgb = buf.reshape(h, w, 4)[..., :3].copy()
        return np.nan_to_num(rgb, nan=0.0, posinf=1e6, neginf=0.0)
    finally:
        bpy.data.images.remove(img)


def _axis_resample_matrix(in_n: int, out_n: int) -> np.ndarray:
    """Build exact (out_n, in_n) area-averaging (downscale) or linear (upscale) resample matrix."""
    if in_n == out_n:
        return np.eye(out_n, dtype=np.float32)

    mat = np.zeros((out_n, in_n), dtype=np.float32)
    if in_n > out_n:
        scale = in_n / float(out_n)
        inv_scale = 1.0 / scale
        for o in range(out_n):
            a = o * scale
            b = (o + 1) * scale
            i0 = max(0, int(math.floor(a)))
            i1 = min(in_n - 1, int(math.ceil(b)) - 1)
            for i in range(i0, i1 + 1):
                ov = min(float(i + 1), b) - max(float(i), a)
                if ov > 0.0:
                    mat[o, i] = ov * inv_scale
    else:
        for o in range(out_n):
            src = (o + 0.5) * (in_n / float(out_n)) - 0.5
            i0 = int(math.floor(src))
            frac = src - i0
            c0 = min(max(i0, 0), in_n - 1)
            c1 = min(max(i0 + 1, 0), in_n - 1)
            mat[o, c0] += float(1.0 - frac)
            mat[o, c1] += float(frac)
    return mat


def _resize_rgb_f32(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize an (H, W, 3) float32 image to (out_h, out_w, 3) with exact area/linear filtering."""
    in_h, in_w = int(rgb.shape[0]), int(rgb.shape[1])
    if in_h == out_h and in_w == out_w:
        return np.ascontiguousarray(rgb, dtype=np.float32)
    out = rgb.astype(np.float32, copy=False)
    if in_h != out_h:
        my = _axis_resample_matrix(in_h, out_h)
        out = np.tensordot(my, out, axes=([1], [0]))
    if in_w != out_w:
        mx = _axis_resample_matrix(in_w, out_w)
        out = np.einsum("xw,hwc->hxc", mx, out)
    return np.ascontiguousarray(out, dtype=np.float32)


def _reinhard_tonemap(rgb: np.ndarray) -> np.ndarray:
    x = np.maximum(rgb, 0.0)
    return x / (1.0 + x)


def _load_target_image(
    target_path: str,
    res_x: int,
    res_y: int,
) -> tuple[np.ndarray, bool]:
    """Load target image resized to (res_y, res_x, 3) and return (target_cmp, is_linear_hdr)."""
    abs_path = os.path.abspath(target_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Target image not found: {abs_path}")

    ext = os.path.splitext(abs_path)[1].lower()
    if ext == ".shm":
        meta, arr = read_shm_frame(abs_path)
        data = np.array(arr, copy=True)
        ch = int(data.shape[2])
        if ch >= 3:
            rgb_raw = data[..., :3]
        elif ch == 1:
            rgb_raw = np.repeat(data, 3, axis=-1)
        else:
            pad = np.zeros((data.shape[0], data.shape[1], 3 - ch), dtype=data.dtype)
            rgb_raw = np.concatenate([data, pad], axis=-1)

        if meta.get("dtype") == "u8" or rgb_raw.dtype == np.uint8:
            rgb = rgb_raw.astype(np.float32) / 255.0
            is_linear_hdr = False
        else:
            rgb = np.nan_to_num(rgb_raw.astype(np.float32), nan=0.0, posinf=1e6, neginf=0.0)
            is_linear_hdr = True
    else:
        rgb = _load_image_raw_rgb_f32(abs_path)
        is_linear_hdr = ext == ".exr"

    resized = _resize_rgb_f32(rgb, res_y, res_x)
    if is_linear_hdr:
        return _reinhard_tonemap(resized), True
    return np.clip(resized, 0.0, 1.0), False


def _sobel_xy(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized per-channel Sobel spatial gradients (gx, gy) on (H, W, 3) float32."""
    p = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    gx = (
        -p[:-2, :-2]
        + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2]
        + 2.0 * p[1:-1, 2:]
        - p[2:, :-2]
        + p[2:, 2:]
    ) * 0.25
    gy = (
        -p[:-2, :-2]
        - 2.0 * p[:-2, 1:-1]
        - p[:-2, 2:]
        + p[2:, :-2]
        + 2.0 * p[2:, 1:-1]
        + p[2:, 2:]
    ) * 0.25
    return gx, gy


def _compute_loss_and_psnr(
    pred: np.ndarray,
    target: np.ndarray,
    target_gx: np.ndarray,
    target_gy: np.ndarray,
) -> tuple[float, float]:
    """Compute composite 0.75*L1 + 0.25*Sobel-L1 loss and finite PSNR (dB)."""
    diff = pred - target
    l1_pix = float(np.mean(np.abs(diff)))
    pred_gx, pred_gy = _sobel_xy(pred)
    l1_sobel = 0.5 * (
        float(np.mean(np.abs(pred_gx - target_gx)))
        + float(np.mean(np.abs(pred_gy - target_gy)))
    )
    loss = 0.75 * l1_pix + 0.25 * l1_sobel

    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        psnr_db = 120.0
    else:
        psnr_db = float(10.0 * math.log10(1.0 / mse))
    return loss, psnr_db


def _hadamard_matrix(order: int) -> np.ndarray:
    """Build an (order x order) Sylvester-Hadamard matrix for power-of-two order >= 1."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < order:
        h = np.block([[h, h], [h, -h]])
    return h


def _generate_rademacher_directions(
    dim: int,
    num_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate deterministic orthogonal-block Rademacher directions in {-1, +1}^D.

    Every row is strictly in {-1, +1}^D with zero-mean uncorrelated entries, while
    each full block of B = 2^ceil(log2(D)) steps satisfies Q^T Q = B * I_D to cancel
    cross-parameter interference inside Adam's momentum accumulator at O(1) cost per step.
    """
    if num_steps <= 0:
        return np.empty((0, dim), dtype=np.float64)
    block = 1
    while block < dim:
        block <<= 1
    h_base = _hadamard_matrix(block)

    blocks: list[np.ndarray] = []
    remaining = num_steps
    while remaining > 0:
        row_signs = rng.choice((-1.0, 1.0), size=(block, 1))
        col_signs = rng.choice((-1.0, 1.0), size=(1, block))
        col_perm = rng.permutation(block)[:dim]
        row_perm = rng.permutation(block)
        q = (h_base * row_signs * col_signs)[row_perm][:, col_perm]
        take = min(remaining, block)
        blocks.append(q[:take])
        remaining -= take
    return np.vstack(blocks)


def _set_eevee_engine(scene: bpy.types.Scene) -> None:
    try:
        scene.render.engine = "BLENDER_EEVEE"
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 4


def _ensure_gpu_initialized() -> bool:
    """Initialize headless Metal GPU context once per Blender worker process."""
    global _GPU_INIT_DONE, _GPU_INIT_OK
    if _GPU_INIT_DONE:
        return _GPU_INIT_OK
    _GPU_INIT_DONE = True
    if _bpy_gpu is None:
        _GPU_INIT_OK = False
        return False
    try:
        if hasattr(_bpy_gpu, "init"):
            _bpy_gpu.init()
        _GPU_INIT_OK = True
    except Exception:
        _GPU_INIT_OK = False
    return _GPU_INIT_OK


def _find_view3d_space_and_region() -> tuple[Any, Any] | None:
    """Locate a non-local SpaceView3D and its WINDOW region from loaded Blender screens."""
    candidates: list[Any] = []
    win = getattr(bpy.context, "window", None)
    if win is not None and getattr(win, "screen", None) is not None:
        candidates.append(win.screen)
    for scr in bpy.data.screens:
        if scr not in candidates:
            candidates.append(scr)

    fallback: tuple[Any, Any] | None = None
    for scr in candidates:
        for area in scr.areas:
            if area.type != "VIEW_3D":
                continue
            v3d = area.spaces.active
            if v3d is None or getattr(v3d, "type", "") != "VIEW_3D":
                continue
            win_region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if win_region is None:
                continue
            if getattr(v3d, "local_view", None) is None:
                return v3d, win_region
            if fallback is None:
                fallback = (v3d, win_region)
    return fallback


class _EeveeOffscreenEvaluator:
    """Reusable in-memory GPUOffScreen EEVEE evaluator eliminating PNG disk round-trips."""

    def __init__(
        self,
        scene: bpy.types.Scene,
        cam: bpy.types.Object,
        res_x: int,
        res_y: int,
        is_linear_hdr: bool,
    ) -> None:
        self._scene = scene
        self._cam = cam
        self._res_x = int(res_x)
        self._res_y = int(res_y)
        self._is_linear_hdr = bool(is_linear_hdr)
        self._offscreen: Any | None = None
        self._is_float_fmt = True
        self._v3d: Any | None = None
        self._region: Any | None = None
        self._v3d_saved: dict[str, Any] = {}
        self._touched_hide_viewport: list[tuple[bpy.types.Object, bool]] = []
        self._orig_taa_samples: int | None = None
        self._active = False

    @property
    def active(self) -> bool:
        return self._active and self._offscreen is not None

    def open(self) -> bool:
        if _bpy_gpu is None or not _ensure_gpu_initialized():
            return False
        pair = _find_view3d_space_and_region()
        if pair is None:
            return False

        v3d, reg = pair
        self._v3d = v3d
        self._region = reg

        try:
            # Snapshot and synchronize viewport visibility with render visibility.
            for obj in self._scene.objects:
                if obj.hide_viewport != obj.hide_render:
                    self._touched_hide_viewport.append((obj, bool(obj.hide_viewport)))
                    obj.hide_viewport = bool(obj.hide_render)

            if hasattr(self._scene, "eevee") and hasattr(self._scene.eevee, "taa_samples"):
                self._orig_taa_samples = int(self._scene.eevee.taa_samples)
                self._scene.eevee.taa_samples = 4

            shading = v3d.shading
            overlay = v3d.overlay
            self._v3d_saved = {
                "shading_type": shading.type,
                "use_scene_lights": getattr(shading, "use_scene_lights", None),
                "use_scene_world": getattr(shading, "use_scene_world", None),
                "use_scene_lights_render": getattr(shading, "use_scene_lights_render", None),
                "use_scene_world_render": getattr(shading, "use_scene_world_render", None),
                "show_object_outline": getattr(shading, "show_object_outline", None),
                "use_dof": getattr(shading, "use_dof", None),
                "show_overlays": getattr(overlay, "show_overlays", None),
                "show_gizmo": getattr(v3d, "show_gizmo", None),
                "clip_start": getattr(v3d, "clip_start", None),
                "clip_end": getattr(v3d, "clip_end", None),
            }

            shading.type = "RENDERED"
            if hasattr(shading, "use_scene_lights_render"):
                shading.use_scene_lights_render = True
            if hasattr(shading, "use_scene_world_render"):
                shading.use_scene_world_render = True
            if hasattr(shading, "use_scene_lights"):
                shading.use_scene_lights = True
            if hasattr(shading, "use_scene_world"):
                shading.use_scene_world = True
            if hasattr(shading, "show_object_outline"):
                shading.show_object_outline = False
            if hasattr(shading, "use_dof"):
                shading.use_dof = bool(getattr(self._cam.data.dof, "use_dof", False))
            if hasattr(overlay, "show_overlays"):
                overlay.show_overlays = False
            if hasattr(v3d, "show_gizmo"):
                v3d.show_gizmo = False
            if hasattr(v3d, "clip_start"):
                v3d.clip_start = float(self._cam.data.clip_start)
            if hasattr(v3d, "clip_end"):
                v3d.clip_end = float(self._cam.data.clip_end)

            try:
                self._offscreen = _bpy_gpu.types.GPUOffScreen(
                    self._res_x, self._res_y, format="RGBA16F"
                )
                self._is_float_fmt = True
            except Exception:
                if self._is_linear_hdr:
                    raise
                self._offscreen = _bpy_gpu.types.GPUOffScreen(
                    self._res_x, self._res_y, format="RGBA8"
                )
                self._is_float_fmt = False

            self._active = True
            return True
        except Exception:
            self.close()
            return False

    def render_rgb_f32(self) -> np.ndarray:
        if not self.active or self._v3d is None or self._region is None:
            raise RuntimeError("GPUOffScreen evaluator is not active")

        depsgraph = activate_scene(self._scene)
        cam_eval = self._cam.evaluated_get(depsgraph)
        view_mat = cam_eval.matrix_world.inverted()
        proj_mat = cam_eval.calc_matrix_camera(
            depsgraph,
            x=self._res_x,
            y=self._res_y,
            scale_x=float(self._scene.render.pixel_aspect_x),
            scale_y=float(self._scene.render.pixel_aspect_y),
        )
        if hasattr(self._v3d, "clip_start"):
            self._v3d.clip_start = float(cam_eval.data.clip_start)
        if hasattr(self._v3d, "clip_end"):
            self._v3d.clip_end = float(cam_eval.data.clip_end)

        vl = self._scene.view_layers[0]
        self._offscreen.draw_view3d(
            self._scene,
            vl,
            self._v3d,
            self._region,
            view_mat,
            proj_mat,
            do_color_management=(not self._is_linear_hdr),
            draw_background=True,
        )
        tex_buf = self._offscreen.texture_color.read()
        mv = memoryview(tex_buf)
        try:
            if self._is_float_fmt:
                rgba = np.frombuffer(mv, dtype=np.float32).reshape(self._res_y, self._res_x, 4)
                rgb = rgba[..., :3].copy()
            else:
                rgba = np.frombuffer(mv, dtype=np.uint8).reshape(self._res_y, self._res_x, 4)
                rgb = rgba[..., :3].astype(np.float32) * (1.0 / 255.0)
        finally:
            mv.release()
            del tex_buf
        return np.nan_to_num(rgb, nan=0.0, posinf=1e6, neginf=0.0)

    def close(self) -> None:
        self._active = False
        off = self._offscreen
        self._offscreen = None
        if off is not None:
            try:
                off.free()
            except Exception:
                pass

        if self._v3d is not None and self._v3d_saved:
            try:
                shading = self._v3d.shading
                overlay = self._v3d.overlay
                shading.type = self._v3d_saved["shading_type"]
                for attr in (
                    "use_scene_lights",
                    "use_scene_world",
                    "use_scene_lights_render",
                    "use_scene_world_render",
                    "show_object_outline",
                    "use_dof",
                ):
                    val = self._v3d_saved.get(attr)
                    if val is not None and hasattr(shading, attr):
                        setattr(shading, attr, val)
                if self._v3d_saved.get("show_overlays") is not None and hasattr(
                    overlay, "show_overlays"
                ):
                    overlay.show_overlays = self._v3d_saved["show_overlays"]
                for attr in ("show_gizmo", "clip_start", "clip_end"):
                    val = self._v3d_saved.get(attr)
                    if val is not None and hasattr(self._v3d, attr):
                        setattr(self._v3d, attr, val)
            except Exception:
                pass
            self._v3d_saved = {}

        if self._orig_taa_samples is not None:
            try:
                if hasattr(self._scene, "eevee") and hasattr(self._scene.eevee, "taa_samples"):
                    self._scene.eevee.taa_samples = self._orig_taa_samples
            except Exception:
                pass
            self._orig_taa_samples = None

        if self._touched_hide_viewport:
            for obj, orig_hv in self._touched_hide_viewport:
                try:
                    obj.hide_viewport = orig_hv
                except Exception:
                    pass
            self._touched_hide_viewport.clear()


def _srgb_to_linear_f32(rgb: np.ndarray) -> np.ndarray:
    """Vectorized IEC 61966-2-1 sRGB -> scene-linear EOTF for float32 RGB in [0, 1]."""
    c = np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(
        c <= 0.04045,
        c / 12.92,
        np.power((c + 0.055) / 1.055, 2.4),
    ).astype(np.float32, copy=False)


def _load_target_linear_rgb_f32(target_path: str, res_x: int, res_y: int) -> np.ndarray:
    """Load target image as scene-linear float32 (res_y, res_x, 3) for Cycles PRB MSE."""
    abs_path = os.path.abspath(target_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Target image not found: {abs_path}")

    ext = os.path.splitext(abs_path)[1].lower()
    if ext == ".shm":
        meta, arr = read_shm_frame(abs_path)
        data = np.array(arr, copy=True)
        ch = int(data.shape[2])
        if ch >= 3:
            rgb_raw = data[..., :3]
        elif ch == 1:
            rgb_raw = np.repeat(data, 3, axis=-1)
        else:
            pad = np.zeros((data.shape[0], data.shape[1], 3 - ch), dtype=data.dtype)
            rgb_raw = np.concatenate([data, pad], axis=-1)
        if meta.get("dtype") == "u8" or rgb_raw.dtype == np.uint8:
            rgb = _srgb_to_linear_f32(rgb_raw.astype(np.float32) / 255.0)
        else:
            rgb = np.nan_to_num(rgb_raw.astype(np.float32), nan=0.0, posinf=1e6, neginf=0.0)
    else:
        raw = _load_image_raw_rgb_f32(abs_path)
        rgb = raw if ext == ".exr" else _srgb_to_linear_f32(raw)

    resized = _resize_rgb_f32(rgb, res_y, res_x)
    return np.ascontiguousarray(np.maximum(resized, 0.0), dtype=np.float32)


def _write_prb_target_albedo01(path: str, linear_rgb: np.ndarray) -> None:
    """Write a contiguous (H, W, 3) linear float32 array in ALBEDO01 binary format for PRB."""
    buf = np.ascontiguousarray(linear_rgb, dtype=np.dtype("<f4"))
    if buf.ndim != 3 or buf.shape[2] != 3:
        raise ValueError(f"PRB target must have shape (H, W, 3), got {buf.shape}")
    h, w, c = int(buf.shape[0]), int(buf.shape[1]), int(buf.shape[2])
    byte_len = h * w * c * 4
    header = struct.pack(SHM_HEADER_FMT, SHM_MAGIC, w, h, c, SHM_DTYPE_F32, byte_len)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(memoryview(buf).cast("B"))
        fh.flush()


def _parse_albedogr(path: str) -> dict[str, Any]:
    """Parse an ALBEDOGR binary gradient payload emitted by Cycles Wavefront PRB."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) < _PRB_HEADER_SIZE:
        raise ValueError(f"ALBEDOGR truncated ({len(raw)} bytes < {_PRB_HEADER_SIZE})")
    magic, n_mat, n_tex, n_light, n_norm = struct.unpack_from(_PRB_HEADER_FMT, raw, 0)
    if magic != _PRB_MAGIC:
        raise ValueError(f"Invalid ALBEDOGR magic: {magic!r}")

    mat_floats = 7 * int(n_mat)
    tex_floats = 3 * int(n_tex)
    light_floats = 4 * int(n_light)
    norm_floats = 3 * int(n_norm)
    total_floats = mat_floats + tex_floats + light_floats + norm_floats
    expected_bytes = _PRB_HEADER_SIZE + total_floats * 4
    if len(raw) != expected_bytes:
        raise ValueError(
            f"ALBEDOGR byte length mismatch: got {len(raw)}, expected {expected_bytes}"
        )

    vals = np.frombuffer(raw, dtype=np.dtype("<f4"), count=total_floats, offset=_PRB_HEADER_SIZE)
    if total_floats > 0 and not np.all(np.isfinite(vals)):
        raise ValueError("ALBEDOGR contains non-finite gradient entries")

    off = 0
    materials = vals[off : off + mat_floats].reshape((int(n_mat), 7)).copy()
    off += mat_floats
    texels = vals[off : off + tex_floats].reshape((int(n_tex), 3)).copy()
    off += tex_floats
    lights = vals[off : off + light_floats].reshape((int(n_light), 4)).copy()
    off += light_floats
    normals = vals[off : off + norm_floats].reshape((int(n_norm), 3)).copy()

    return {
        "counts": {
            "materials": int(n_mat),
            "texels": int(n_tex),
            "lights": int(n_light),
            "normals": int(n_norm),
        },
        "materials": materials,
        "texels": texels,
        "lights": lights,
        "normals": normals,
    }


_PRB_CAPABILITY_ERROR_TOKENS = ("prb", "not supported", "exceed", "invalid")


def _is_prb_capability_error(exc: BaseException) -> bool:
    """Return True if `exc` represents a recognized native PRB capability/limit failure."""
    if isinstance(exc, (KeyboardInterrupt, SystemExit, MemoryError)):
        return False
    msg_low = str(exc).lower()
    return any(tok in msg_low for tok in _PRB_CAPABILITY_ERROR_TOKENS)


def _register_unique_prb_name(mapping: dict[str, int | None], raw_name: str, idx: int) -> None:
    name = str(raw_name).strip()
    if not name:
        return
    candidates = [name]
    # Handle Blender ID-prefixed names (e.g., "MAMaterial", "OBLight", "LALight").
    if len(name) > 2 and name[:2] in ("MA", "OB", "LA"):
        candidates.append(name[2:])
    for cand in candidates:
        if cand not in mapping:
            mapping[cand] = idx
        elif mapping[cand] != idx:
            mapping[cand] = None


def _parse_shader_index_map(section: Any) -> dict[str, int | None]:
    """Normalize list/dict shader metadata entries into a unique name -> index map (None = ambiguous)."""
    out: dict[str, int | None] = {}
    if isinstance(section, list):
        for pos, item in enumerate(section):
            if isinstance(item, str):
                _register_unique_prb_name(out, item, pos)
            elif isinstance(item, dict):
                raw_idx = item.get("index", item.get("id", item.get("shader_index", pos)))
                try:
                    idx = int(raw_idx)
                except Exception:
                    continue
                for key in ("name", "material"):
                    val = item.get(key)
                    if isinstance(val, str) and val:
                        _register_unique_prb_name(out, val, idx)
    elif isinstance(section, dict):
        for k, v in section.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                _register_unique_prb_name(out, str(k), int(v))
            elif isinstance(v, str):
                try:
                    idx = int(k)
                except Exception:
                    continue
                _register_unique_prb_name(out, v, idx)
    return out


def _parse_light_index_maps(
    section: Any,
) -> tuple[dict[str, int | None], dict[str, int | None]]:
    """Normalize light metadata into two separate maps: (light_by_obj_name, light_by_data_name).

    Values of `None` explicitly flag ambiguous names shared by multiple distinct light indices.
    """
    light_by_obj_name: dict[str, int | None] = {}
    light_by_data_name: dict[str, int | None] = {}
    if isinstance(section, list):
        for pos, item in enumerate(section):
            if isinstance(item, str):
                _register_unique_prb_name(light_by_obj_name, item, pos)
            elif isinstance(item, dict):
                if item.get("is_portal"):
                    continue
                raw_idx = item.get("index", item.get("id", item.get("light_index", pos)))
                try:
                    idx = int(raw_idx)
                except Exception:
                    continue
                obj_name = item.get("object_name")
                data_name = item.get("data_name")
                generic_name = item.get("name") or item.get("light_name")

                if isinstance(obj_name, str) and obj_name.strip():
                    _register_unique_prb_name(light_by_obj_name, obj_name, idx)
                elif "object_name" not in item and isinstance(generic_name, str) and generic_name.strip():
                    _register_unique_prb_name(light_by_obj_name, generic_name, idx)

                if isinstance(data_name, str) and data_name.strip():
                    _register_unique_prb_name(light_by_data_name, data_name, idx)
                elif (
                    "object_name" in item
                    and not (isinstance(obj_name, str) and obj_name.strip())
                    and isinstance(generic_name, str)
                    and generic_name.strip()
                ):
                    _register_unique_prb_name(light_by_data_name, generic_name, idx)
    elif isinstance(section, dict):
        for k, v in section.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                _register_unique_prb_name(light_by_obj_name, str(k), int(v))
            elif isinstance(v, str):
                try:
                    idx = int(k)
                except Exception:
                    continue
                _register_unique_prb_name(light_by_obj_name, v, idx)
    return light_by_obj_name, light_by_data_name


def _resolve_prb_light_index(
    target: str,
    data_name: str | None,
    light_by_obj_name: dict[str, int | None],
    light_by_data_name: dict[str, int | None],
) -> tuple[int | None, str | None]:
    """Resolve light index preferring exact object_name first; fallback to unambiguous data_name."""
    if target in light_by_obj_name:
        obj_idx = light_by_obj_name[target]
        if obj_idx is None:
            return None, f"ambiguous_light_object_name:{target}"
        return obj_idx, None

    if data_name and data_name in light_by_data_name:
        data_idx = light_by_data_name[data_name]
        if data_idx is None:
            return None, f"ambiguous_light_data_name:{data_name}"
        return data_idx, None

    if target in light_by_data_name:
        data_idx = light_by_data_name[target]
        if data_idx is None:
            return None, f"ambiguous_light_data_name:{target}"
        return data_idx, None

    return None, f"unmapped_light:{target}"


def _load_prb_meta_maps(
    prb_out_path: str,
) -> tuple[dict[str, int | None], dict[str, int | None], dict[str, int | None]] | None:
    """Load (shader_map, light_by_obj_name, light_by_data_name) from `<prb_out>.meta.json`."""
    candidates = [
        prb_out_path + ".meta.json",
        os.path.splitext(prb_out_path)[0] + ".meta.json",
    ]
    meta_path = next((p for p in candidates if os.path.isfile(p)), None)
    if meta_path is None:
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    shader_section = None
    for key in ("shaders", "materials", "shader_names", "shader_map", "material_map"):
        if key in data and data[key] is not None:
            shader_section = data[key]
            break
    light_section = None
    for key in ("lights", "light_names", "light_map"):
        if key in data and data[key] is not None:
            light_section = data[key]
            break

    shader_map = _parse_shader_index_map(shader_section)
    light_by_obj_name, light_by_data_name = _parse_light_index_maps(light_section)
    return shader_map, light_by_obj_name, light_by_data_name


def _extract_prb_param_grads(
    resolved_params: list[_ResolvedParam],
    albedogr: dict[str, Any],
    shader_map: dict[str, int | None],
    light_by_obj_name: dict[str, int | None],
    light_by_data_name: dict[str, int | None],
) -> tuple[np.ndarray | None, str | None]:
    """Map ALBEDOGR analytic gradients into normalized parameter space: dL/du = (dL/dp) * (hi - lo)."""
    mat_grads: np.ndarray = albedogr["materials"]
    light_grads: np.ndarray = albedogr["lights"]
    n_mat = int(mat_grads.shape[0])
    n_light = int(light_grads.shape[0])

    g_u = np.zeros(len(resolved_params), dtype=np.float64)
    for i, p in enumerate(resolved_params):
        if not p.prb_supported:
            return None, f"unsupported_param:{p.kind}.{p.prop}"

        if p.kind == "material":
            if p.prb_shader_index is not None:
                s_idx: int | None = p.prb_shader_index
            elif p.target in shader_map:
                s_idx = shader_map[p.target]
                if s_idx is None:
                    return None, f"ambiguous_shader:{p.target}"
            else:
                s_idx = None
            if s_idx is None or s_idx < 0 or s_idx >= n_mat:
                return None, f"unmapped_shader:{p.target}"
            if p.norm_prop == "base_color":
                if p.resolved_channel not in (0, 1, 2):
                    return None, f"invalid_material_channel:{p.target}.{p.prop}"
                dL_dp = float(mat_grads[s_idx, int(p.resolved_channel)])
            else:
                off = _PRB_MATERIAL_OFFSETS.get(p.norm_prop)
                if off is None:
                    return None, f"unsupported_material_prop:{p.norm_prop}"
                dL_dp = float(mat_grads[s_idx, off])
        elif p.kind == "light":
            if p.prb_light_index is not None:
                l_idx: int | None = p.prb_light_index
            else:
                l_idx, light_err = _resolve_prb_light_index(
                    p.target,
                    p.prb_light_data_name,
                    light_by_obj_name,
                    light_by_data_name,
                )
                if light_err is not None:
                    return None, light_err
            if l_idx is None or l_idx < 0 or l_idx >= n_light:
                return None, f"unmapped_light:{p.target}"
            if p.norm_prop == "energy":
                dL_dp = float(light_grads[l_idx, 0])
            elif p.norm_prop == "color" and p.resolved_channel in (0, 1, 2):
                dL_dp = float(light_grads[l_idx, 1 + int(p.resolved_channel)]) * float(
                    p.prb_light_color_scale
                )
            else:
                return None, f"unsupported_light_prop:{p.norm_prop}"
        else:
            return None, f"unsupported_kind:{p.kind}"

        if not math.isfinite(dL_dp):
            return None, "non_finite_gradient"
        # Normalized-parameter chain rule: p(u) = lo + u * (hi - lo) => dL/du = (dL/dp) * (hi - lo).
        g_u[i] = dL_dp * (p.hi - p.lo)

    return g_u, None


def _compute_linear_mse_and_psnr(pred_linear: np.ndarray, target_linear: np.ndarray) -> tuple[float, float]:
    diff = pred_linear - target_linear
    mse = float(np.mean(diff * diff))
    peak = max(1.0, float(np.max(target_linear)))
    if mse <= 1e-12:
        psnr_db = 120.0
    else:
        psnr_db = float(10.0 * math.log10((peak * peak) / mse))
    return mse, psnr_db


def _configure_eval_engine(
    scene: bpy.types.Scene,
    engine_mode: str,
    is_linear_hdr: bool,
    frame_path: str,
    cycles_samples: int = 4,
) -> None:
    scene.render.filepath = frame_path
    if is_linear_hdr:
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
        if hasattr(scene.render.image_settings, "color_mode"):
            scene.render.image_settings.color_mode = "RGBA"
        if hasattr(scene.render.image_settings, "exr_codec"):
            try:
                scene.render.image_settings.exr_codec = "NONE"
            except Exception:
                pass
    else:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_depth = "16"
        if hasattr(scene.render.image_settings, "color_mode"):
            scene.render.image_settings.color_mode = "RGBA"
        if hasattr(scene.render.image_settings, "compression"):
            scene.render.image_settings.compression = 0

    if engine_mode == "eevee":
        _set_eevee_engine(scene)
    else:
        configure_cycles_metalrt(scene)
        scene.cycles.samples = max(1, int(cycles_samples))
        scene.cycles.use_denoising = False
        scene.cycles.use_adaptive_sampling = False
        if hasattr(scene.cycles, "use_animated_seed"):
            scene.cycles.use_animated_seed = False


def _try_run_prb_solve(
    scene: bpy.types.Scene,
    target_image: str,
    resolved_params: list[_ResolvedParam],
    u_init: np.ndarray,
    u_to_vals: Callable[[np.ndarray], np.ndarray],
    apply_vals: Callable[[np.ndarray], None],
    res_x: int,
    res_y: int,
    n_steps: int,
    base_crn_seed: int,
    tmpdir: str,
    prb_max_mem_mb: float,
    prb_samples: int | None,
    prb_chunk_samples: int | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Attempt bounded 0023 Cycles Metal Wavefront PRB optimization with analytic Adam updates.

    Returns `(solve_state, None)` on success, or `(None, fallback_reason)` when PRB is not
    emitted or unsupported so the caller falls back cleanly to SPSA.
    """
    if not hasattr(scene, "cycles"):
        return None, "cycles_unavailable"
    if not all(p.prb_supported for p in resolved_params):
        unsupported = next(
            (f"{p.kind}.{p.prop}" for p in resolved_params if not p.prb_supported),
            "unknown",
        )
        return None, f"unsupported_param:{unsupported}"

    # Native PRB light-channel gradients are multiplicative in the channel value and
    # identically zero at <= 1e-6, so route zero-valued light RGB channels to SPSA.
    for p in resolved_params:
        if p.kind == "light" and p.norm_prop == "color":
            if float(p.getter()) <= 1e-6 or float(p.prb_light_color_scale) <= 1e-6:
                return None, "zero_valued_light_channel"

    target_linear = _load_target_linear_rgb_f32(target_image, res_x, res_y)
    prb_target_path = os.path.join(tmpdir, "prb_target.shm")
    prb_out_path = os.path.join(tmpdir, "prb_grads.bin")
    prb_frame_path = os.path.join(tmpdir, "prb_eval.exr")
    _write_prb_target_albedo01(prb_target_path, target_linear)

    spp = max(1, int(prb_samples)) if prb_samples is not None else 8
    mem_cap_mb = max(16, int(round(float(prb_max_mem_mb))))
    _configure_eval_engine(scene, "cycles", True, prb_frame_path, cycles_samples=spp)

    env_keys = (
        "CYCLES_ALBEDO_PRB_TARGET",
        "CYCLES_ALBEDO_PRB_GRAD_OUT",
        "CYCLES_ALBEDO_PRB_OUT",
        "CYCLES_ALBEDO_PRB_MAX_MEM_MB",
        "CYCLES_ALBEDO_PRB_CHUNK_SAMPLES",
    )
    saved_env = {k: os.environ.get(k) for k in env_keys}
    initial_vals = u_to_vals(u_init)

    def _restore_and_fallback(reason: str) -> tuple[None, str]:
        try:
            apply_vals(initial_vals)
        except Exception:
            pass
        return None, reason

    try:
        os.environ["CYCLES_ALBEDO_PRB_TARGET"] = prb_target_path
        os.environ["CYCLES_ALBEDO_PRB_GRAD_OUT"] = prb_out_path
        os.environ["CYCLES_ALBEDO_PRB_OUT"] = prb_out_path
        os.environ["CYCLES_ALBEDO_PRB_MAX_MEM_MB"] = str(mem_cap_mb)
        if prb_chunk_samples is not None:
            os.environ["CYCLES_ALBEDO_PRB_CHUNK_SAMPLES"] = str(max(1, int(prb_chunk_samples)))
        elif "CYCLES_ALBEDO_PRB_CHUNK_SAMPLES" in os.environ:
            del os.environ["CYCLES_ALBEDO_PRB_CHUNK_SAMPLES"]

        dim = len(resolved_params)
        u_cur = u_init.copy()
        evaluations = 0
        steps_run = 0

        def _eval_prb_step(u_vec: np.ndarray, crn_seed: int) -> tuple[float, float, np.ndarray | None, str | None]:
            nonlocal evaluations
            for stale_path in (
                prb_out_path,
                prb_out_path + ".meta.json",
                os.path.splitext(prb_out_path)[0] + ".meta.json",
            ):
                if os.path.exists(stale_path):
                    try:
                        os.unlink(stale_path)
                    except OSError:
                        pass

            apply_vals(u_to_vals(u_vec))
            scene.cycles.seed = int(crn_seed)
            try:
                bpy.ops.render.render(write_still=True, scene=scene.name)
            except Exception as exc:
                if _is_prb_capability_error(exc):
                    return 0.0, 0.0, None, f"prb_capability_error:{exc}"
                raise
            evaluations += 1

            if not os.path.isfile(prb_out_path):
                return 0.0, 0.0, None, "albedogr_not_emitted"

            try:
                albedogr = _parse_albedogr(prb_out_path)
            except Exception as exc:
                return 0.0, 0.0, None, f"albedogr_parse_error:{exc}"

            meta_maps = _load_prb_meta_maps(prb_out_path)
            if meta_maps is None:
                has_explicit = all(
                    (p.kind == "material" and p.prb_shader_index is not None)
                    or (p.kind == "light" and p.prb_light_index is not None)
                    for p in resolved_params
                )
                if not has_explicit:
                    return 0.0, 0.0, None, "prb_meta_missing"
                shader_map: dict[str, int | None] = {}
                light_by_obj_name: dict[str, int | None] = {}
                light_by_data_name: dict[str, int | None] = {}
            else:
                shader_map, light_by_obj_name, light_by_data_name = meta_maps

            g_u, map_err = _extract_prb_param_grads(
                resolved_params,
                albedogr,
                shader_map,
                light_by_obj_name,
                light_by_data_name,
            )
            if g_u is None:
                return 0.0, 0.0, None, map_err or "prb_param_unmapped"

            pred_linear = _load_image_raw_rgb_f32(prb_frame_path)
            if pred_linear.shape[0] != res_y or pred_linear.shape[1] != res_x:
                pred_linear = _resize_rgb_f32(pred_linear, res_y, res_x)
            loss_val, psnr_val = _compute_linear_mse_and_psnr(pred_linear, target_linear)
            return loss_val, psnr_val, g_u, None

        # Initial forward + backward pass (also serves as live capability probe for 0023 PRB).
        initial_loss, initial_psnr, g_u, err_reason = _eval_prb_step(u_cur, base_crn_seed)
        if g_u is None:
            return _restore_and_fallback(err_reason or "albedogr_not_emitted")

        best_u = u_cur.copy()
        best_loss = initial_loss
        best_psnr = initial_psnr

        lr_init = 0.08
        lr_min = 0.01
        beta1 = 0.85
        beta2 = 0.99
        eps_adam = 1e-8
        max_grad_norm = 5.0 * math.sqrt(float(dim))
        early_stop_loss = 1e-5

        m_adam = np.zeros(dim, dtype=np.float64)
        v_adam = np.zeros(dim, dtype=np.float64)

        for step in range(n_steps):
            if best_loss <= early_stop_loss:
                break

            steps_run = step + 1
            if step > 0:
                step_seed = (base_crn_seed * 1000003 + step * 7919) & 0x7FFFFFFF
                cur_loss, cur_psnr, g_next, step_err = _eval_prb_step(u_cur, step_seed)
                if g_next is None:
                    return _restore_and_fallback(step_err or "albedogr_not_emitted")
                if cur_loss < best_loss:
                    best_loss = cur_loss
                    best_psnr = cur_psnr
                    best_u = u_cur.copy()
                g_u = g_next

            g_norm = float(np.linalg.norm(g_u))
            if g_norm > max_grad_norm and g_norm > 0.0:
                g_step = g_u * (max_grad_norm / g_norm)
            else:
                g_step = g_u

            t_idx = step + 1
            m_adam = beta1 * m_adam + (1.0 - beta1) * g_step
            v_adam = beta2 * v_adam + (1.0 - beta2) * (g_step * g_step)
            m_hat = m_adam / (1.0 - (beta1 ** t_idx))
            v_hat = v_adam / (1.0 - (beta2 ** t_idx))

            progress = step / float(n_steps - 1) if n_steps > 1 else 1.0
            lr_k = lr_min + 0.5 * (lr_init - lr_min) * (1.0 + math.cos(math.pi * progress))
            u_cur = np.clip(u_cur - lr_k * m_hat / (np.sqrt(v_hat) + eps_adam), 0.0, 1.0)

        # Evaluate the final iterate to capture the last Adam update cleanly.
        if steps_run > 0:
            fin_loss, fin_psnr, fin_g, fin_err = _eval_prb_step(u_cur, base_crn_seed)
            if fin_g is None:
                return _restore_and_fallback(fin_err or "albedogr_not_emitted")
            if fin_loss < best_loss:
                best_loss = fin_loss
                best_psnr = fin_psnr
                best_u = u_cur.copy()

        return {
            "best_u": best_u,
            "initial_loss": initial_loss,
            "final_loss": best_loss,
            "initial_psnr": initial_psnr,
            "final_psnr": best_psnr,
            "steps_run": steps_run,
            "evaluations": evaluations,
            "prb_max_mem_mb": mem_cap_mb,
            "prb_samples": spp,
        }, None
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def solve_differentiable(
    scene: bpy.types.Scene,
    target_image: str,
    parameters: list[dict[str, Any]],
    max_steps: int = 24,
    res: list[int] | tuple[int, int] = (160, 120),
    mode: str = "eevee",
    apply: bool = True,
    camera: str | None = None,
    seed: int = 42,
    backend: str = "auto",
    prb_max_mem_mb: float = 128.0,
    prb_samples: int | None = None,
    prb_chunk_samples: int | None = None,
    loss_mode: str | None = None,
) -> dict[str, Any]:
    """Optimize native Blender scene parameters toward a target image via bounded PRB or SPSA + Adam."""
    t0 = time.perf_counter()
    activate_scene(scene)

    mode_norm = str(mode or "eevee").strip().lower()
    if mode_norm not in _VALID_MODES:
        raise ValueError(
            f"Unsupported mode '{mode}' (expected 'eevee', 'cycles', 'hybrid', or 'prb')"
        )

    backend_norm = str(backend or "auto").strip().lower()
    if backend_norm not in _VALID_BACKENDS:
        raise ValueError(
            f"Unsupported backend '{backend}' (expected one of {sorted(_VALID_BACKENDS)})"
        )
    if mode_norm == "prb":
        mode_norm = "cycles"
        if backend_norm == "auto":
            backend_norm = "prb"

    res_x, res_y = int(res[0]), int(res[1])
    if res_x <= 0 or res_y <= 0:
        raise ValueError(f"Invalid resolution: ({res_x}, {res_y})")

    n_steps = max(0, int(max_steps))
    cam = resolve_camera(scene, camera)
    if cam is None:
        raise ValueError("solve_differentiable requires a camera in the scene")

    resolved_params = _resolve_parameters(scene, parameters)
    target_cmp, is_linear_hdr = _load_target_image(target_image, res_x, res_y)
    target_gx, target_gy = _sobel_xy(target_cmp)

    dim = len(resolved_params)
    lows = np.asarray([p.lo for p in resolved_params], dtype=np.float64)
    highs = np.asarray([p.hi for p in resolved_params], dtype=np.float64)
    spans = highs - lows
    initial_vals = np.asarray([p.initial for p in resolved_params], dtype=np.float64)
    u_init = np.clip((initial_vals - lows) / spans, 0.0, 1.0)

    def _u_to_vals(u_vec: np.ndarray) -> np.ndarray:
        return lows + np.clip(u_vec, 0.0, 1.0) * spans

    def _apply_vals(vals: np.ndarray) -> None:
        for p, v in zip(resolved_params, vals):
            p.setter(float(v))
        activate_scene(scene)

    # Save complete render & engine state for atomic restoration.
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
    orig_cmode = getattr(scene.render.image_settings, "color_mode", None)
    orig_comp = getattr(scene.render.image_settings, "compression", None)
    orig_exr_codec = getattr(scene.render.image_settings, "exr_codec", None)
    orig_persist = scene.render.use_persistent_data
    orig_taa = (
        scene.eevee.taa_render_samples
        if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples")
        else None
    )
    has_cycles = hasattr(scene, "cycles")
    orig_samples = scene.cycles.samples if has_cycles else None
    orig_seed = scene.cycles.seed if has_cycles else None
    orig_anim_seed = getattr(scene.cycles, "use_animated_seed", None) if has_cycles else None
    orig_denoise = scene.cycles.use_denoising if has_cycles else None
    orig_adaptive = scene.cycles.use_adaptive_sampling if has_cycles else None
    orig_device = scene.cycles.device if has_cycles else None
    orig_auto_scram = (
        getattr(scene.cycles, "auto_scrambling_distance", None) if has_cycles else None
    )
    orig_scram = getattr(scene.cycles, "scrambling_distance", None) if has_cycles else None

    tmpdir = tempfile.mkdtemp(prefix="albedo_diffsolve_")
    frame_ext = ".exr" if is_linear_hdr else ".png"
    frame_path = os.path.join(tmpdir, f"eval{frame_ext}")

    applied_final = False
    best_vals = initial_vals.copy()
    offscreen_eval: _EeveeOffscreenEvaluator | None = None

    try:
        scene.camera = cam
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.resolution_percentage = 100
        scene.render.use_border = False
        scene.render.use_crop_to_border = False

        base_crn_seed = int(seed) & 0x7FFFFFFF
        prb_fallback_reason: str | None = None

        # 1. Bounded 0023 Wavefront PRB path when requested or auto-selected for Cycles.
        want_prb = backend_norm == "prb" or (
            backend_norm == "auto"
            and mode_norm == "cycles"
            and all(p.prb_supported for p in resolved_params)
        )
        if want_prb:
            prb_result, prb_fallback_reason = _try_run_prb_solve(
                scene=scene,
                target_image=target_image,
                resolved_params=resolved_params,
                u_init=u_init,
                u_to_vals=_u_to_vals,
                apply_vals=_apply_vals,
                res_x=res_x,
                res_y=res_y,
                n_steps=n_steps,
                base_crn_seed=base_crn_seed,
                tmpdir=tmpdir,
                prb_max_mem_mb=prb_max_mem_mb,
                prb_samples=prb_samples,
                prb_chunk_samples=prb_chunk_samples,
            )
            if prb_result is not None:
                best_u = prb_result["best_u"]
                best_vals = _u_to_vals(best_u)
                initial_loss = float(prb_result["initial_loss"])
                final_loss = float(prb_result["final_loss"])
                initial_psnr = float(prb_result["initial_psnr"])
                final_psnr = float(prb_result["final_psnr"])
                steps_run = int(prb_result["steps_run"])
                evaluations = int(prb_result["evaluations"])
                converged = bool(
                    final_loss <= 1e-3
                    or final_loss < initial_loss * 0.85
                    or final_psnr >= 28.0
                )

                if apply:
                    _apply_vals(best_vals)
                    applied_final = True
                else:
                    _apply_vals(initial_vals)
                    applied_final = False

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                best_params_out = [
                    {
                        "kind": p.kind,
                        "target": p.target,
                        "prop": p.prop,
                        "index": p.index,
                        "initial": round(float(p.initial), 6),
                        "value": round(float(val), 6),
                    }
                    for p, val in zip(resolved_params, best_vals)
                ]
                return {
                    "converged": converged,
                    "steps": steps_run,
                    "evaluations": evaluations,
                    "mode": mode_norm,
                    "solver_backend_used": "prb",
                    "loss_mode": str(loss_mode or "linear_mse"),
                    "prb_max_mem_mb": int(prb_result["prb_max_mem_mb"]),
                    "res": [res_x, res_y],
                    "initial_loss": round(initial_loss, 6),
                    "final_loss": round(final_loss, 6),
                    "initial_psnr_db": round(initial_psnr, 3),
                    "final_psnr_db": round(final_psnr, 3),
                    "best_params": best_params_out,
                    "elapsed_ms": elapsed_ms,
                    "applied": bool(applied_final),
                }

            # Reset to initial parameters before falling back cleanly to SPSA.
            _apply_vals(initial_vals)

        # 2. SPSA + Adam path (with fast in-memory GPUOffScreen for EEVEE when available).
        if mode_norm == "hybrid":
            if n_steps >= 2:
                eevee_steps = max(1, min(n_steps - 1, int(round(n_steps * 0.75))))
            else:
                eevee_steps = 0
            active_engine = "eevee" if eevee_steps > 0 else "cycles"
        else:
            eevee_steps = n_steps if mode_norm == "eevee" else 0
            active_engine = mode_norm

        _configure_eval_engine(scene, active_engine, is_linear_hdr, frame_path)

        allow_offscreen = backend_norm != "spsa_render"
        if active_engine == "eevee" and allow_offscreen:
            cand_off = _EeveeOffscreenEvaluator(scene, cam, res_x, res_y, is_linear_hdr)
            if cand_off.open():
                offscreen_eval = cand_off

        evaluations = 0
        used_offscreen_count = 0
        used_render_count = 0

        def _evaluate(u_vec: np.ndarray, crn_seed: int) -> tuple[float, float]:
            nonlocal evaluations, offscreen_eval, used_offscreen_count, used_render_count
            vals = _u_to_vals(u_vec)
            _apply_vals(vals)
            raw_rgb: np.ndarray | None = None

            if active_engine == "eevee" and offscreen_eval is not None and offscreen_eval.active:
                try:
                    raw_rgb = offscreen_eval.render_rgb_f32()
                    used_offscreen_count += 1
                except Exception:
                    offscreen_eval.close()
                    offscreen_eval = None
                    raw_rgb = None

            if raw_rgb is None:
                if active_engine == "cycles" and has_cycles:
                    scene.cycles.seed = int(crn_seed)
                bpy.ops.render.render(write_still=True, scene=scene.name)
                used_render_count += 1
                raw_rgb = _load_image_raw_rgb_f32(frame_path)
                if raw_rgb.shape[0] != res_y or raw_rgb.shape[1] != res_x:
                    raw_rgb = _resize_rgb_f32(raw_rgb, res_y, res_x)

            evaluations += 1
            pred = _reinhard_tonemap(raw_rgb) if is_linear_hdr else np.clip(raw_rgb, 0.0, 1.0)
            return _compute_loss_and_psnr(pred, target_cmp, target_gx, target_gy)

        u_cur = u_init.copy()
        initial_loss, initial_psnr = _evaluate(u_cur, base_crn_seed)

        best_u = u_cur.copy()
        best_loss = initial_loss
        best_psnr = initial_psnr

        rng = np.random.default_rng(int(seed))
        directions = _generate_rademacher_directions(dim, n_steps, rng)

        c0 = 0.08
        lr_init = 0.16
        lr_min = 0.02
        beta1 = 0.58
        beta2 = 0.68
        eps_adam = 1e-8
        max_grad_norm = 2.5 * math.sqrt(float(dim))
        early_stop_loss = 1e-3

        m_adam = np.zeros(dim, dtype=np.float64)
        v_adam = np.zeros(dim, dtype=np.float64)
        adam_t = 0
        steps_run = 0
        in_polish_phase = False

        for step in range(n_steps):
            if best_loss <= early_stop_loss and (mode_norm != "hybrid" or active_engine == "cycles"):
                break

            # Transition from fast EEVEE coarse convergence to Cycles MetalRT polish.
            if mode_norm == "hybrid" and active_engine == "eevee" and step == eevee_steps:
                if offscreen_eval is not None:
                    offscreen_eval.close()
                    offscreen_eval = None
                active_engine = "cycles"
                in_polish_phase = True
                _configure_eval_engine(scene, active_engine, is_linear_hdr, frame_path)
                u_cur = best_u.copy()
                m_adam.fill(0.0)
                v_adam.fill(0.0)
                adam_t = 0
                best_loss, best_psnr = _evaluate(u_cur, base_crn_seed)
                best_u = u_cur.copy()

            steps_run = step + 1
            c_k = c0 / ((step + 1) ** 0.25)
            delta = directions[step]

            u_plus = np.clip(u_cur + c_k * delta, 0.0, 1.0)
            u_minus = np.clip(u_cur - c_k * delta, 0.0, 1.0)
            du = u_plus - u_minus

            step_seed = (base_crn_seed * 1000003 + (step + 1) * 7919) & 0x7FFFFFFF
            loss_plus, psnr_plus = _evaluate(u_plus, step_seed)
            loss_minus, psnr_minus = _evaluate(u_minus, step_seed)

            if loss_plus < best_loss:
                best_loss = loss_plus
                best_psnr = psnr_plus
                best_u = u_plus.copy()
            if loss_minus < best_loss:
                best_loss = loss_minus
                best_psnr = psnr_minus
                best_u = u_minus.copy()

            # Zero-cost monotone trust-region pullback if iterate drifted out of the good basin.
            if min(loss_plus, loss_minus) > best_loss * 1.35:
                u_cur = 0.5 * u_cur + 0.5 * best_u
                m_adam *= 0.5

            # Unbiased boundary-aware SPSA gradient estimator (exact central diff inside [0, 1]).
            safe_du = np.where(np.abs(du) > 1e-9, du, 2.0 * c_k * delta)
            g_hat = (loss_plus - loss_minus) / safe_du

            g_norm = float(np.linalg.norm(g_hat))
            if g_norm > max_grad_norm and g_norm > 0.0:
                g_hat = g_hat * (max_grad_norm / g_norm)

            adam_t += 1
            m_adam = beta1 * m_adam + (1.0 - beta1) * g_hat
            v_adam = beta2 * v_adam + (1.0 - beta2) * (g_hat * g_hat)
            v_corr = v_adam / (1.0 - (beta2 ** adam_t))

            if in_polish_phase:
                polish_total = max(1, n_steps - eevee_steps)
                polish_idx = step - eevee_steps
                p_prog = polish_idx / float(max(1, polish_total - 1)) if polish_total > 1 else 1.0
                lr_k = 0.015 + 0.5 * (0.06 - 0.015) * (1.0 + math.cos(math.pi * p_prog))
            else:
                progress = step / float(n_steps - 1) if n_steps > 1 else 1.0
                lr_k = lr_min + 0.5 * (lr_init - lr_min) * (1.0 + math.cos(math.pi * progress))

            u_cur = np.clip(u_cur - lr_k * m_adam / (np.sqrt(v_corr) + eps_adam), 0.0, 1.0)

        # Evaluate final iterate so best tracking includes the final Adam update.
        if steps_run > 0:
            final_u_loss, final_u_psnr = _evaluate(u_cur, base_crn_seed)
            if final_u_loss < best_loss:
                best_loss = final_u_loss
                best_psnr = final_u_psnr
                best_u = u_cur.copy()

        best_vals = _u_to_vals(best_u)
        final_loss = float(best_loss)
        final_psnr = float(best_psnr)

        converged = bool(
            final_loss <= 1e-2
            or final_loss < initial_loss * 0.85
            or final_psnr >= 28.0
        )

        if apply:
            _apply_vals(best_vals)
            applied_final = True
        else:
            _apply_vals(initial_vals)
            applied_final = False

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        best_params_out = [
            {
                "kind": p.kind,
                "target": p.target,
                "prop": p.prop,
                "index": p.index,
                "initial": round(float(p.initial), 6),
                "value": round(float(val), 6),
            }
            for p, val in zip(resolved_params, best_vals)
        ]

        solver_backend_used = (
            "spsa_gpuoffscreen"
            if (used_offscreen_count > 0 and used_render_count == 0)
            else ("spsa_gpuoffscreen" if (used_offscreen_count > 0 and mode_norm == "hybrid") else "spsa_render")
        )

        result_payload: dict[str, Any] = {
            "converged": converged,
            "steps": int(steps_run),
            "evaluations": int(evaluations),
            "mode": mode_norm,
            "solver_backend_used": solver_backend_used,
            "res": [res_x, res_y],
            "initial_loss": round(float(initial_loss), 6),
            "final_loss": round(float(final_loss), 6),
            "initial_psnr_db": round(float(initial_psnr), 3),
            "final_psnr_db": round(float(final_psnr), 3),
            "best_params": best_params_out,
            "elapsed_ms": elapsed_ms,
            "applied": bool(applied_final),
        }
        if prb_fallback_reason is not None:
            result_payload["prb_fallback_reason"] = prb_fallback_reason
        return result_payload
    finally:
        if offscreen_eval is not None:
            offscreen_eval.close()
            offscreen_eval = None

        # Restore original parameter values unless apply=True completed cleanly.
        if not applied_final:
            try:
                _apply_vals(initial_vals)
                for p in resolved_params:
                    if p.restore is not None:
                        p.restore()
                bpy.context.view_layer.update()
            except Exception:
                pass

        # Restore full Blender render & engine settings atomically.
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
        if orig_cmode is not None and hasattr(scene.render.image_settings, "color_mode"):
            scene.render.image_settings.color_mode = orig_cmode
        if orig_comp is not None and hasattr(scene.render.image_settings, "compression"):
            scene.render.image_settings.compression = orig_comp
        if orig_exr_codec is not None and hasattr(scene.render.image_settings, "exr_codec"):
            try:
                scene.render.image_settings.exr_codec = orig_exr_codec
            except Exception:
                pass
        scene.render.use_persistent_data = orig_persist
        if orig_taa is not None and hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = orig_taa
        if has_cycles:
            if orig_samples is not None:
                scene.cycles.samples = orig_samples
            if orig_seed is not None:
                scene.cycles.seed = orig_seed
            if orig_anim_seed is not None and hasattr(scene.cycles, "use_animated_seed"):
                scene.cycles.use_animated_seed = orig_anim_seed
            if orig_denoise is not None:
                scene.cycles.use_denoising = orig_denoise
            if orig_adaptive is not None:
                scene.cycles.use_adaptive_sampling = orig_adaptive
            if orig_device is not None:
                scene.cycles.device = orig_device
            if orig_auto_scram is not None and hasattr(scene.cycles, "auto_scrambling_distance"):
                scene.cycles.auto_scrambling_distance = orig_auto_scram
            if orig_scram is not None and hasattr(scene.cycles, "scrambling_distance"):
                scene.cycles.scrambling_distance = orig_scram
        shutil.rmtree(tmpdir, ignore_errors=True)
