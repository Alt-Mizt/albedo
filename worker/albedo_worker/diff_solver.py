"""Gradient-guided differentiable inverse scene optimization via SPSA + Adam."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable

import bpy
import numpy as np

from .shm import read_shm_frame
from .utils import (
    activate_scene,
    configure_cycles_metalrt,
    get_gn_input,
    resolve_camera,
    set_gn_input,
)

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
_VALID_MODES = frozenset({"eevee", "cycles", "hybrid"})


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
) -> tuple[Callable[[], float], Callable[[float], None], str]:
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

        return _get_vec, _set_vec, matched_norm

    def _get_scalar() -> float:
        return float(sock.default_value)

    def _set_scalar(val: float) -> None:
        sock.default_value = float(val)
        mat.update_tag()

    return _get_scalar, _set_scalar, matched_norm


def _resolve_light_param(
    scene: bpy.types.Scene,
    light_name: str,
    prop: str,
    raw_index: int | None,
) -> tuple[Callable[[], float], Callable[[float], None], str]:
    obj = _resolve_object(scene, light_name)
    if obj.type != "LIGHT" or obj.data is None:
        raise ValueError(f"Object '{light_name}' is not a LIGHT (type={obj.type})")
    ldata = obj.data

    prop_norm, parsed_idx = _split_suffix_index(prop, raw_index, _CHANNEL_MAP)

    # Check object transforms first (location/rotation/scale).
    if prop_norm in _TRANSFORM_ALIASES or prop_norm == "scale_uniform":
        t_norm, t_idx = _split_suffix_index(prop, raw_index, _AXIS_MAP)
        acc = _make_transform_accessor(obj, t_norm, t_idx)
        assert acc is not None
        return acc[0], acc[1], t_norm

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

        return _get_col, _set_col, "color"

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

    return _get_data, _set_data, attr_name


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

        if kind == "material":
            if not prop:
                raise ValueError(f"Material parameter at index {i} requires 'prop'")
            getter, setter, norm_prop = _resolve_material_param(target, prop, index_val)
            canon_kind = "material"
        elif kind == "light":
            if not prop:
                raise ValueError(f"Light parameter at index {i} requires 'prop'")
            getter, setter, norm_prop = _resolve_light_param(scene, target, prop, index_val)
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


def _configure_eval_engine(
    scene: bpy.types.Scene,
    engine_mode: str,
    is_linear_hdr: bool,
    frame_path: str,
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
        scene.cycles.samples = 4
        scene.cycles.use_denoising = False
        scene.cycles.use_adaptive_sampling = False
        if hasattr(scene.cycles, "use_animated_seed"):
            scene.cycles.use_animated_seed = False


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
) -> dict[str, Any]:
    """Optimize native Blender scene parameters toward a target image via SPSA + Adam."""
    t0 = time.perf_counter()
    activate_scene(scene)

    mode_norm = str(mode or "eevee").strip().lower()
    if mode_norm not in _VALID_MODES:
        raise ValueError(
            f"Unsupported mode '{mode}' (expected 'eevee', 'cycles', or 'hybrid')"
        )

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

    try:
        scene.camera = cam
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.resolution_percentage = 100
        scene.render.use_border = False
        scene.render.use_crop_to_border = False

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

        evaluations = 0

        def _evaluate(u_vec: np.ndarray, crn_seed: int) -> tuple[float, float]:
            nonlocal evaluations
            vals = _u_to_vals(u_vec)
            _apply_vals(vals)
            if active_engine == "cycles" and has_cycles:
                scene.cycles.seed = int(crn_seed)
            bpy.ops.render.render(write_still=True, scene=scene.name)
            evaluations += 1
            raw_rgb = _load_image_raw_rgb_f32(frame_path)
            if raw_rgb.shape[0] != res_y or raw_rgb.shape[1] != res_x:
                raw_rgb = _resize_rgb_f32(raw_rgb, res_y, res_x)
            pred = _reinhard_tonemap(raw_rgb) if is_linear_hdr else np.clip(raw_rgb, 0.0, 1.0)
            return _compute_loss_and_psnr(pred, target_cmp, target_gx, target_gy)

        base_crn_seed = int(seed) & 0x7FFFFFFF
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

        return {
            "converged": converged,
            "steps": int(steps_run),
            "evaluations": int(evaluations),
            "mode": mode_norm,
            "res": [res_x, res_y],
            "initial_loss": round(float(initial_loss), 6),
            "final_loss": round(float(final_loss), 6),
            "initial_psnr_db": round(float(initial_psnr), 3),
            "final_psnr_db": round(float(final_psnr), 3),
            "best_params": best_params_out,
            "elapsed_ms": elapsed_ms,
            "applied": bool(applied_final),
        }
    finally:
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
