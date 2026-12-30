"""Wave 10 GPU-side correlated residual unit tests (Patch 0046 ARB2 + incremental_engine).

Runs purely in standard Python (zero live GPU/Blender execution) by stubbing Blender modules
when `bpy` is unavailable, and also runs cleanly under Blender Python.
"""

from __future__ import annotations

import math
import os
import struct
import sys
import tempfile
import types
from dataclasses import dataclass, field
from typing import Any
from unittest import mock

import numpy as np

# ---------------------------------------------------------------------------
# Lightweight Blender/mathutils stub when running outside Blender
# ---------------------------------------------------------------------------

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_WORKER_DIR = os.path.join(_REPO_ROOT, "worker")
if _WORKER_DIR not in sys.path:
    sys.path.insert(0, _WORKER_DIR)


def _install_blender_stubs_if_needed() -> None:
    if "bpy" in sys.modules:
        return

    class _Vec3:
        __slots__ = ("x", "y", "z")

        def __init__(self, vals=(0.0, 0.0, 0.0)):
            if isinstance(vals, _Vec3):
                self.x, self.y, self.z = vals.x, vals.y, vals.z
            else:
                seq = tuple(vals)
                self.x = float(seq[0])
                self.y = float(seq[1])
                self.z = float(seq[2])

        def __iter__(self):
            yield self.x
            yield self.y
            yield self.z

        def __len__(self):
            return 3

        def __getitem__(self, idx: int) -> float:
            return (self.x, self.y, self.z)[idx]

        def __add__(self, other: "_Vec3") -> "_Vec3":
            return _Vec3((self.x + other.x, self.y + other.y, self.z + other.z))

        def __sub__(self, other: "_Vec3") -> "_Vec3":
            return _Vec3((self.x - other.x, self.y - other.y, self.z - other.z))

        def __mul__(self, s: float) -> "_Vec3":
            return _Vec3((self.x * s, self.y * s, self.z * s))

        def __rmul__(self, s: float) -> "_Vec3":
            return self * s

        def __truediv__(self, s: float) -> "_Vec3":
            return _Vec3((self.x / s, self.y / s, self.z / s))

        @property
        def length_squared(self) -> float:
            return self.x * self.x + self.y * self.y + self.z * self.z

        @property
        def length(self) -> float:
            return math.sqrt(self.length_squared)

        def normalized(self) -> "_Vec3":
            n = self.length
            return self / n if n > 1e-12 else _Vec3((0.0, 0.0, 0.0))

        def dot(self, other: "_Vec3") -> float:
            return self.x * other.x + self.y * other.y + self.z * other.z

        def cross(self, other: "_Vec3") -> "_Vec3":
            return _Vec3(
                (
                    self.y * other.z - self.z * other.y,
                    self.z * other.x - self.x * other.z,
                    self.x * other.y - self.y * other.x,
                )
            )

        def copy(self) -> "_Vec3":
            return _Vec3((self.x, self.y, self.z))

        def to_track_quat(self, _track="-Z", _up="Y"):
            class _Q:
                @staticmethod
                def to_euler(_order="XYZ"):
                    return _Euler((0.0, 0.0, 0.0))

            return _Q()

    class _Euler(_Vec3):
        def __init__(self, vals=(0.0, 0.0, 0.0), _order="XYZ"):
            super().__init__(vals)

    class _Mat3:
        def __init__(self, arr: np.ndarray | None = None):
            self._m = np.eye(3, dtype=np.float64) if arr is None else np.array(arr, dtype=np.float64)

        def __matmul__(self, v: _Vec3) -> _Vec3:
            r = self._m @ np.array([v.x, v.y, v.z], dtype=np.float64)
            return _Vec3((r[0], r[1], r[2]))

    class _Mat4:
        def __init__(self, arr: np.ndarray | None = None):
            self._m = np.eye(4, dtype=np.float64) if arr is None else np.array(arr, dtype=np.float64)

        @staticmethod
        def Translation(v: _Vec3) -> "_Mat4":
            m = np.eye(4, dtype=np.float64)
            m[:3, 3] = [v.x, v.y, v.z]
            return _Mat4(m)

        @property
        def translation(self) -> _Vec3:
            return _Vec3((self._m[0, 3], self._m[1, 3], self._m[2, 3]))

        def to_3x3(self) -> _Mat3:
            return _Mat3(self._m[:3, :3])

        def inverted(self) -> "_Mat4":
            return _Mat4(np.linalg.inv(self._m))

        def __getitem__(self, r: int):
            return self._m[r]

        def __matmul__(self, other: Any) -> Any:
            if isinstance(other, _Vec3):
                r = self._m @ np.array([other.x, other.y, other.z, 1.0], dtype=np.float64)
                return _Vec3((r[0], r[1], r[2]))
            if isinstance(other, _Mat4):
                return _Mat4(self._m @ other._m)
            raise TypeError(type(other))

    mathutils_mod = types.ModuleType("mathutils")
    mathutils_mod.Vector = _Vec3
    mathutils_mod.Euler = _Euler
    mathutils_mod.Matrix = _Mat4
    sys.modules["mathutils"] = mathutils_mod

    def _stub_world_to_camera_view(scene: Any, cam: Any, coord: _Vec3) -> _Vec3:
        # Standard pinhole projection matching Blender camera looking down -Z with +Y up.
        cam_inv = cam.matrix_world.inverted()
        p_cam = cam_inv @ coord
        depth = -p_cam.z
        if depth <= 1e-6:
            return _Vec3((0.5, 0.5, depth))
        lens = float(getattr(cam.data, "lens", 35.0))
        sensor_w = float(getattr(cam.data, "sensor_width", 36.0))
        res_x = max(1.0, float(scene.render.resolution_x))
        res_y = max(1.0, float(scene.render.resolution_y))
        aspect = res_x / res_y
        sensor_h = sensor_w / aspect
        u = 0.5 + (p_cam.x * lens) / (depth * sensor_w)
        v = 0.5 + (p_cam.y * lens) / (depth * sensor_h)
        return _Vec3((u, v, depth))

    bpy_extras_mod = types.ModuleType("bpy_extras")
    bpy_extras_obj_mod = types.ModuleType("bpy_extras.object_utils")
    bpy_extras_obj_mod.world_to_camera_view = _stub_world_to_camera_view
    bpy_extras_mod.object_utils = bpy_extras_obj_mod
    sys.modules["bpy_extras"] = bpy_extras_mod
    sys.modules["bpy_extras.object_utils"] = bpy_extras_obj_mod

    bpy_mod = types.ModuleType("bpy")
    bpy_types_mod = types.ModuleType("bpy.types")
    for name in (
        "Scene",
        "Object",
        "Depsgraph",
        "Material",
        "Mesh",
        "Collection",
        "NodeTree",
        "Image",
    ):
        setattr(bpy_types_mod, name, type(name, (), {}))
    bpy_mod.types = bpy_types_mod
    class _MockDataCollection(list):
        def get(self, name: str):
            for item in self:
                if getattr(item, "name", None) == name:
                    return item
            return None

        def remove(self, item: Any, **_kw: Any) -> None:
            if item in self:
                super().remove(item)

        def __contains__(self, item: Any) -> bool:
            if isinstance(item, str):
                return self.get(item) is not None
            return super().__contains__(item)

    bpy_mod.data = types.SimpleNamespace(
        materials=_MockDataCollection(),
        lights=_MockDataCollection(),
        cameras=_MockDataCollection(),
        objects=_MockDataCollection(),
        meshes=_MockDataCollection(),
        images=types.SimpleNamespace(get=lambda *_a, **_k: None),
        scenes=[],
        node_groups=types.SimpleNamespace(new=lambda *_a, **_k: None, remove=lambda *_a, **_k: None),
    )
    bpy_mod.ops = types.SimpleNamespace(
        render=types.SimpleNamespace(render=lambda **_k: None),
    )
    bpy_mod.context = types.SimpleNamespace()
    sys.modules["bpy"] = bpy_mod
    sys.modules["bpy.types"] = bpy_types_mod

    # Minimal stubs for sibling worker modules imported at module top-level.
    scene_ir_mod = types.ModuleType("albedo_worker.scene_ir")
    scene_ir_mod.apply_ir = lambda *_a, **_k: {"applied": 0}
    sys.modules["albedo_worker.scene_ir"] = scene_ir_mod

    utils_mod = types.ModuleType("albedo_worker.utils")
    utils_mod.activate_scene = lambda sc: getattr(sc, "_deps", None)

    def _stub_assign_object_material(obj: Any, mat: Any, idx: int = 0) -> None:
        if obj.data is None or not hasattr(obj.data, "materials"):
            return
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
        while len(obj.material_slots) <= idx:
            obj.material_slots.append(types.SimpleNamespace(link="DATA", material=mat))

    utils_mod.assign_object_material = _stub_assign_object_material

    def _compute_aabb(obj: Any, _deps: Any = None):
        lo = _Vec3((float("inf"), float("inf"), float("inf")))
        hi = _Vec3((float("-inf"), float("-inf"), float("-inf")))
        mw = obj.matrix_world
        for corner in obj.bound_box:
            wc = mw @ _Vec3(corner)
            lo = _Vec3((min(lo.x, wc.x), min(lo.y, wc.y), min(lo.z, wc.z)))
            hi = _Vec3((max(hi.x, wc.x), max(hi.y, wc.y), max(hi.z, wc.z)))
        return [lo.x, lo.y, lo.z], [hi.x, hi.y, hi.z]

    def _stub_resolve_scene_object(sc: Any, name: str):
        if not name:
            return None
        direct = sc.objects.get(name)
        if direct is not None:
            return direct
        prefix = f"{name}."
        matches = [o for o in sc.objects if o.name.startswith(prefix) and o.name[len(prefix) :].isdigit()]
        if len(matches) == 1:
            return matches[0]
        return None

    def _stub_ensure_scene_owner_tag(sc: Any) -> str:
        cur = sc.get("_albedo_owner_tag") if hasattr(sc, "get") else None
        if isinstance(cur, str) and cur:
            return cur
        tag = "stubtag1"
        try:
            sc["_albedo_owner_tag"] = tag
        except TypeError:
            setattr(sc, "_owner_tag", tag)
        return tag

    def _stub_make_scoped_material_name(owner_tag: str, logical_name: str) -> str:
        base = f"_alb_{owner_tag}_{logical_name}"
        if base not in bpy_mod.data.materials:
            return base
        idx = 1
        while f"{base}_{idx}" in bpy_mod.data.materials:
            idx += 1
        return f"{base}_{idx}"

    def _stub_resolve_scene_material(sc: Any, name: str):
        mat_map = dict(getattr(sc, "_mat_map", {}))
        phys = mat_map.get(name)
        if phys:
            found = bpy_mod.data.materials.get(phys)
            if found is not None:
                return found
        direct = getattr(sc, "_materials", {}).get(name)
        if direct is not None:
            return direct
        for obj in sc.objects:
            for slot in obj.material_slots:
                m = slot.material
                if m is not None and (
                    utils_mod.get_material_logical_name(m) == name or getattr(m, "name", "") == name
                ):
                    return m
        return None

    utils_mod.compute_object_world_aabb = _compute_aabb
    utils_mod.configure_cycles_metalrt = lambda _sc: True
    utils_mod.ensure_scene_owner_tag = _stub_ensure_scene_owner_tag
    utils_mod.ensure_writable_session_material = lambda _sc, mat, logical_name="": mat
    utils_mod.get_material_logical_name = lambda mat: (
        mat.get("_albedo_logical_name")
        if hasattr(mat, "get") and mat.get("_albedo_logical_name")
        else getattr(mat, "logical_name", getattr(mat, "name", ""))
    )
    utils_mod.get_process_memory_bytes = lambda: 64 * 1024 * 1024
    utils_mod.get_scene_mat_map = lambda sc: dict(getattr(sc, "_mat_map", {}))
    utils_mod.is_material_used_by_other_scene = lambda _mat, _sc: False
    utils_mod.is_metalrt_active = lambda: True
    utils_mod.list_gn_inputs = lambda _mod: {}
    utils_mod.load_image_rgba_f32 = lambda _path: np.zeros((1, 1, 4), dtype=np.float32)
    utils_mod.make_scoped_material_name = _stub_make_scoped_material_name
    utils_mod.resolve_camera = lambda sc, cam_name=None: (
        _stub_resolve_scene_object(sc, cam_name) if cam_name else sc.camera
    )
    utils_mod.resolve_scene_material = _stub_resolve_scene_material
    utils_mod.resolve_scene_object = _stub_resolve_scene_object
    utils_mod.set_scene_mat_map = lambda sc, m: setattr(sc, "_mat_map", dict(m))
    sys.modules["albedo_worker.utils"] = utils_mod


_install_blender_stubs_if_needed()

from mathutils import Euler, Matrix, Vector  # noqa: E402
from albedo_worker import incremental_engine as inc  # noqa: E402


# ---------------------------------------------------------------------------
# Test 1: Exact ARB2 Binary Struct & Flag Parity with C++ albedo_residual_gpu.h
# ---------------------------------------------------------------------------


def test_arb2_protocol_struct_parity() -> None:
    """Verify Python _NATIVE_V2_HEADER matches C++ AlbedoResidualRequestV2 byte-for-byte."""
    assert inc._NATIVE_V2_HEADER.size == 96, inc._NATIVE_V2_HEADER.size
    assert inc._NATIVE_MAGIC_V2 == 0x41524232
    assert inc._NATIVE_MAGIC_V1 == 0x41524231
    assert inc._RES_STATUS_CACHE_MISS == (1 << 7)

    packed = inc._NATIVE_V2_HEADER.pack(
        inc._NATIVE_MAGIC_V2,  # 0..4   uint32 magic
        2,                     # 4..8   int32 mode
        1280,                  # 8..12  int32 width
        720,                   # 12..16 int32 height
        64,                    # 16..20 int32 total
        4,                     # 20..24 int32 block
        12,                    # 24..28 int32 first
        160,                   # 28..32 int32 x0
        80,                    # 32..36 int32 y0
        480,                   # 36..40 int32 x1
        360,                   # 40..44 int32 y1
        64,                    # 44..48 int32 progress
        101,                   # 48..52 int32 seed
        inc._RES_FLAG_SAVE_GBUFFERS | inc._RES_FLAG_ALLOW_ADAPTIVE | inc._RES_FLAG_ALLOW_LIGHTGROUPS,  # 52..56
        inc._RES_STATUS_FINALIZED | inc._RES_STATUS_GPU_RESIDENT | inc._RES_STATUS_CACHE_HIT,          # 56..60
        185,                   # 60..64 uint32 gpu_kernel_us
        0x1122334455667788,    # 64..72 uint64 cache_key_lo
        0x99AABBCCDDEEFF01,    # 72..80 uint64 cache_key_hi
        14400,                 # 80..84 uint32 cache_vram_kb
        64,                    # 84..88 uint32 block_samples_traced
        0,                     # 88..96 uint64 reserved
    )
    assert len(packed) == 96
    assert struct.unpack_from("<I", packed, 0)[0] == 0x41524232
    assert struct.unpack_from("<i", packed, 4)[0] == 2
    assert struct.unpack_from("<ii", packed, 8) == (1280, 720)
    assert struct.unpack_from("<iii", packed, 16) == (64, 4, 12)
    assert struct.unpack_from("<iiii", packed, 28) == (160, 80, 480, 360)
    assert struct.unpack_from("<ii", packed, 44) == (64, 101)
    assert struct.unpack_from("<III", packed, 52) == (0x7, 0x23, 185)
    assert struct.unpack_from("<QQ", packed, 64) == (0x1122334455667788, 0x99AABBCCDDEEFF01)
    assert struct.unpack_from("<IIQ", packed, 80) == (14400, 64, 0)


# ---------------------------------------------------------------------------
# Test 2: Exact Unbiasedness + Sample-0 Filter Asymmetry + Signed Negative Deltas
# ---------------------------------------------------------------------------


def test_gpu_control_variate_exact_unbiasedness_and_signed_deltas() -> None:
    """Exact Metal kernel math is strictly unbiased across all B=N/m blocks, including sample 0."""
    rng = np.random.default_rng(20261230)
    h, w = 16, 20
    N, m = 64, 4
    B = N // m
    scale = np.float32(N / m)
    roi_x0, roi_y0, roi_x1, roi_y1 = 4, 3, 12, 11

    # Construct correlated pre-edit and post-edit per-sample RGBA radiance [N, H, W, 4].
    # Intentionally inject a large systematic bias on sample 0 to mimic Cycles' deterministic
    # (0.5, 0.5) pixel-center filter in init_from_camera.h:25!
    base_signal = rng.uniform(0.2, 2.0, size=(h, w, 4)).astype(np.float32)
    base_signal[..., 3] = rng.uniform(0.4, 1.0, size=(h, w)).astype(np.float32)
    shared_noise = rng.normal(0.0, 0.35, size=(N, h, w, 4)).astype(np.float32)

    R_old = np.maximum(0.0, base_signal[None] + shared_noise)
    # Sample 0 has a distinct non-zero systematic filter offset (+0.45 in R, -0.25 in G).
    R_old[0, ..., 0] += 0.45
    R_old[0, ..., 1] = np.maximum(0.0, R_old[0, ..., 1] - 0.25)

    # Post-edit scene:
    # - Inside ROI: object moved -> huge signed change (old car disappears, new car appears).
    # - Outside ROI top-half: old wet-puddle specular reflection VANISHES (negative delta!).
    # - Outside ROI bottom-half: repainted red storefront indirect bounce APPEARS (positive delta!).
    delta_true = np.zeros((N, h, w, 4), dtype=np.float32)
    delta_true[:, roi_y0:roi_y1, roi_x0:roi_x1, :] = rng.normal(0.15, 0.6, size=(N, roi_y1 - roi_y0, roi_x1 - roi_x0, 4))
    # Negative delta outside ROI (old reflection/shadow gone; can even go below old_full on some blocks!).
    delta_true[:, 0:3, :, 0:3] = -0.35 + rng.normal(0.0, 0.08, size=(N, 3, w, 3))
    # Positive indirect bounce outside ROI + alpha change.
    delta_true[:, 12:16, :, 0] = +0.28 + rng.normal(0.0, 0.06, size=(N, 4, w))
    delta_true[:, 12:16, :, 3] = -0.15
    # Sample 0 edit asymmetry too!
    delta_true[0, 0:3, :, 2] -= 0.40
    R_new = R_old + delta_true

    exact_old_mean = R_old.sum(axis=0, dtype=np.float64) / N
    exact_new_mean = R_new.sum(axis=0, dtype=np.float64) / N

    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[roi_y0:roi_y1, roi_x0:roi_x1] = True

    block_estimates = []
    saw_negative_outside_delta = False

    for b in range(B):
        j = b * m
        # --- Kernel 1: albedo_residual_capture_block (snapshot at progress == m) ---
        S_b_old = R_old[j : j + m].sum(axis=0, dtype=np.float32)
        K = (-scale) * S_b_old

        # --- Kernel 2: albedo_residual_capture_finalize (at progress == N) ---
        S_full_old = R_old.sum(axis=0, dtype=np.float32)
        K = K + S_full_old

        # --- Zero-edit exact identity check (R_new == R_old) ---
        zero_edit_out = np.where(roi_mask[..., None], S_full_old, K + scale * S_b_old) / N
        np.testing.assert_allclose(zero_edit_out, exact_old_mean, atol=1e-5, rtol=1e-5)

        # --- Kernel 3: albedo_residual_replay_apply ---
        S_b_new = R_new[j : j + m].sum(axis=0, dtype=np.float32)
        S_full_new = R_new.sum(axis=0, dtype=np.float32)
        # Inside ROI: Cycles traces remaining N-m samples so buffer holds S_full_new.
        # Outside ROI: Cycles traces only block [j, j+m) so buffer holds S_b_new; kernel applies K + scale * S_b_new.
        film_out = np.where(roi_mask[..., None], S_full_new, K + scale * S_b_new)
        est_mean = film_out / np.float32(N)
        block_estimates.append(est_mean)

        outside_delta = est_mean[0:3, :, 0:3] - exact_old_mean[0:3, :, 0:3]
        if float(outside_delta.mean()) < -0.15:
            saw_negative_outside_delta = True

    assert saw_negative_outside_delta, "Negative outside-ROI radiance deltas must remain signed & unclamped"

    # Expectation over uniform block choice b ~ Uniform{0, ..., B-1} MUST equal exact_new_mean!
    expected_est = np.mean(np.stack(block_estimates, axis=0), axis=0, dtype=np.float64)
    max_abs_err = float(np.max(np.abs(expected_est - exact_new_mean)))
    assert max_abs_err < 1e-5, f"Control-variate expectation biased! max_abs_err={max_abs_err}"


# ---------------------------------------------------------------------------
# Test 3: Fixed-Sample PASS_SAMPLE_COUNT, G-Buffers, Lightgroups, & Sample Bijection
# ---------------------------------------------------------------------------


def test_fixed_sample_count_gbuf_lightgroups_and_bijection() -> None:
    """Verify uniform [0, N) Sobol bijection, G-buffer restore, and lightgroup scaling."""
    N, m = 64, 4
    # 1. Verify exact Sobol sample-index bijection across Phase 1, Phase 2a, Phase 2b for every block b!
    for b in range(N // m):
        first = b * m
        traced: list[int] = []
        sc = 0
        # Phase 1: progress in [0, m), sub_sample_offset = +first
        for _ in range(m):
            traced.append(sc + first)
            sc += 1
        # Phase 2a: progress in [m, first + m), sub_sample_offset = -block
        for _ in range(first):
            traced.append(sc - m)
            sc += 1
        # Phase 2b: progress in [first + m, N), sub_sample_offset = 0
        for _ in range(N - first - m):
            traced.append(sc)
            sc += 1
        assert sc == N
        assert len(traced) == N
        assert sorted(traced) == list(range(N)), f"Duplicate or missing Sobol sample for first={first}: {traced}"
        # Verify exact block [first, first+m) traced in Phase 1 and NEVER revisited!
        assert traced[:m] == list(range(first, first + m))
        assert set(traced[m:]).isdisjoint(set(traced[:m]))

    # 2. Verify fixed-sample PASS_SAMPLE_COUNT (sc == N) + G-buffer restore + lightgroup scaling.
    rng = np.random.default_rng(42)
    h, w = 8, 8
    B = N // m
    n_p_old = np.full((h, w), N, dtype=np.int32)
    R_old = rng.uniform(0.1, 1.5, size=(N, h, w, 4)).astype(np.float32)
    R_new = R_old + rng.normal(-0.08, 0.05, size=(N, h, w, 4)).astype(np.float32)
    S_old_full = R_old.sum(axis=0, dtype=np.float32)
    exact_new_mean = R_new.mean(axis=0, dtype=np.float64)

    albedo_true = rng.uniform(0.1, 0.9, size=(h, w, 3)).astype(np.float32)
    depth_true = rng.uniform(2.0, 45.0, size=(h, w)).astype(np.float32)
    albedo_old_accum = albedo_true * np.float32(N)
    depth_old_accum = depth_true * np.float32(N)

    inv_n_old = (1.0 / n_p_old.astype(np.float32))[..., None]
    albedo_half = (albedo_old_accum * inv_n_old).astype(np.float16)
    depth_f32 = (depth_old_accum / n_p_old.astype(np.float32)).astype(np.float32)

    est_means = []
    for b in range(B):
        j = b * m
        S_b_old = R_old[j : j + m].sum(axis=0, dtype=np.float32)
        S_b_new = R_new[j : j + m].sum(axis=0, dtype=np.float32)
        K_norm = (-1.0 / np.float32(m)) * S_b_old + S_old_full * inv_n_old

        zero_out_norm = (n_p_old[..., None].astype(np.float32) * (K_norm + S_b_old / np.float32(m))) * inv_n_old
        np.testing.assert_allclose(zero_out_norm, S_old_full * inv_n_old, atol=1e-5, rtol=1e-5)

        S_out = n_p_old[..., None].astype(np.float32) * (K_norm + S_b_new / np.float32(m))
        sc_out = n_p_old.astype(np.float32)
        est_means.append(S_out / sc_out[..., None])

        restored_albedo_accum = albedo_half.astype(np.float32) * sc_out[..., None]
        restored_depth_accum = depth_f32 * sc_out
        np.testing.assert_allclose(restored_albedo_accum / sc_out[..., None], albedo_true, atol=2e-3)
        np.testing.assert_allclose(restored_depth_accum / sc_out, depth_true, atol=1e-5)

        lg_block = rng.uniform(0.0, 2.0, size=(h, w, 3)).astype(np.float32) * m
        lg_scaled = lg_block * (sc_out[..., None] / np.float32(m))
        np.testing.assert_allclose(lg_scaled / sc_out[..., None], lg_block / np.float32(m), atol=1e-5)

    mean_est = np.mean(np.stack(est_means, axis=0), axis=0, dtype=np.float64)
    np.testing.assert_allclose(mean_est, exact_new_mean, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Mock Jozi City Scene Fixture (No Live Blender Needed)
# ---------------------------------------------------------------------------


@dataclass
class _MockSocket:
    name: str
    default_value: Any
    is_linked: bool = False


@dataclass
class _MockNode:
    name: str
    type: str
    inputs: Any
    mute: bool = False
    image: Any = None


class _MockNodeList(list):
    def get(self, name: str):
        for n in self:
            if n.name == name:
                return n
        return None


class _MockInputList(list):
    def get(self, name: str):
        for inp in self:
            if inp.name == name:
                return inp
        return None

    def __getitem__(self, key):
        if isinstance(key, str):
            found = self.get(key)
            if found is None:
                raise KeyError(key)
            return found
        return super().__getitem__(key)


class _MockMaterial:
    def __init__(self, name: str, base_color=(0.5, 0.5, 0.5, 1.0), linked_tex: bool = False):
        self.name = name
        self.logical_name = name
        self.diffuse_color = list(base_color)
        self.roughness = 0.4
        self.metallic = 0.0
        self.users = 1
        bc_sock = _MockSocket("Base Color", list(base_color), is_linked=linked_tex)
        r_sock = _MockSocket("Roughness", 0.4, is_linked=False)
        m_sock = _MockSocket("Metallic", 0.0, is_linked=False)
        bsdf = _MockNode("Principled BSDF", "BSDF_PRINCIPLED", _MockInputList([bc_sock, r_sock, m_sock]))
        out = _MockNode("Material Output", "OUTPUT_MATERIAL", _MockInputList([_MockSocket("Surface", None, is_linked=True)]))
        self.node_tree = types.SimpleNamespace(nodes=_MockNodeList([bsdf, out]), links=[])

    def as_pointer(self) -> int:
        return id(self)

    def get(self, _k: str, default=None):
        return default  # No _albedo_owner_tag (like a loaded external .blend!)

    def update_tag(self) -> None:
        pass


class _MockObjCollection(dict):
    def __iter__(self):
        return iter(self.values())


class _MockObject:
    def __init__(
        self,
        name: str,
        obj_type: str,
        *,
        location=(0.0, 0.0, 0.0),
        half_extents=(0.5, 0.5, 0.5),
        data: Any = None,
        materials: list[Any] | None = None,
        parent: "_MockObject | None" = None,
        matrix_world: Any = None,
    ):
        self.name = name
        self.type = obj_type
        self.location = Vector(location)
        self.rotation_euler = Euler((0.0, 0.0, 0.0))
        self.scale = Vector((1.0, 1.0, 1.0))
        self.hide_render = False
        self.hide_viewport = False
        self.is_holdout = False
        self.is_shadow_catcher = False
        self.modifiers: list[Any] = []
        self.children: list[_MockObject] = []
        self.parent = parent
        if parent is not None:
            parent.children.append(self)
        self._half_extents = half_extents
        self._custom_mw = matrix_world
        self.bound_box = [
            (sx * half_extents[0], sy * half_extents[1], sz * half_extents[2])
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]
        class _EmptyVerts:
            def __len__(self) -> int:
                return 0

            def foreach_get(self, *_a: Any) -> None:
                pass

        class _RefCountedMatList(list):
            def __setitem__(self, idx, val):
                old = super().__getitem__(idx)
                if old is not val:
                    if old is not None and hasattr(old, "users"):
                        old.users = max(0, int(old.users) - 1)
                    if val is not None and hasattr(val, "users"):
                        val.users = int(val.users) + 1
                super().__setitem__(idx, val)

            def append(self, val):
                if val is not None and hasattr(val, "users"):
                    val.users = int(val.users) + 1
                super().append(val)

            def pop(self, idx=-1):
                val = super().pop(idx)
                if val is not None and hasattr(val, "users"):
                    val.users = max(0, int(val.users) - 1)
                return val

        class _MockMaterialSlot:
            def __init__(self, owner_data: Any, idx: int):
                self._owner_data = owner_data
                self._idx = idx
                self.link = "DATA"
                self._obj_mat = None

            @property
            def material(self):
                if self.link == "OBJECT":
                    return self._obj_mat
                mats = self._owner_data.materials
                return mats[self._idx] if self._idx < len(mats) else None

            @material.setter
            def material(self, val):
                if self.link == "OBJECT":
                    old = self._obj_mat
                    if old is not val:
                        if old is not None and hasattr(old, "users"):
                            old.users = max(0, int(old.users) - 1)
                        if val is not None and hasattr(val, "users"):
                            val.users = int(val.users) + 1
                    self._obj_mat = val
                else:
                    self._owner_data.materials[self._idx] = val

        rc_mats = _RefCountedMatList(list(materials or []))
        self.data = data if data is not None else types.SimpleNamespace(
            as_pointer=lambda: id(self) + 1,
            vertices=_EmptyVerts(),
            polygons=[],
            users=1,
            materials=rc_mats,
        )
        self.material_slots = [
            _MockMaterialSlot(self.data, idx) for idx in range(len(materials or []))
        ]
        self.users_collection: list[Any] = []
        self.users_scene: list[Any] = []

    @property
    def matrix_world(self) -> Matrix:
        if self._custom_mw is not None:
            return self._custom_mw
        loc = self.location
        if self.parent is not None:
            ploc = self.parent.matrix_world.translation
            loc = Vector((ploc.x + loc.x, ploc.y + loc.y, ploc.z + loc.z))
        return Matrix.Translation(loc)

    def evaluated_get(self, _deps: Any) -> "_MockObject":
        return self

    def as_pointer(self) -> int:
        return id(self)

    def update_tag(self) -> None:
        pass


def _look_at_matrix(cam_pos: Vector, target: Vector) -> Matrix:
    """Build Blender camera matrix_world (camera looks along -Z, +Y is up)."""
    fwd = (target - cam_pos).normalized()
    z_axis = fwd * -1.0
    world_up = Vector((0.0, 0.0, 1.0))
    x_axis = world_up.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    m = np.eye(4, dtype=np.float64)
    m[:3, 0] = [x_axis.x, x_axis.y, x_axis.z]
    m[:3, 1] = [y_axis.x, y_axis.y, y_axis.z]
    m[:3, 2] = [z_axis.x, z_axis.y, z_axis.z]
    m[:3, 3] = [cam_pos.x, cam_pos.y, cam_pos.z]
    return Matrix(m)


def _light_matrix(pos: Vector, direction: Vector) -> Matrix:
    """Build Blender light matrix_world (light emits along local -Z)."""
    d = direction.normalized()
    z_axis = d * -1.0
    ref = Vector((0.0, 1.0, 0.0)) if abs(z_axis.z) > 0.9 else Vector((0.0, 0.0, 1.0))
    x_axis = ref.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    m = np.eye(4, dtype=np.float64)
    m[:3, 0] = [x_axis.x, x_axis.y, x_axis.z]
    m[:3, 1] = [y_axis.x, y_axis.y, y_axis.z]
    m[:3, 2] = [z_axis.x, z_axis.y, z_axis.z]
    m[:3, 3] = [pos.x, pos.y, pos.z]
    return Matrix(m)


def _build_mock_jozi_scene() -> Any:
    """Build a Jozi-like street shot with car+wheels, storefront, wet road, underground tunnel, and 12 streetlamps."""
    cam_pos = Vector((0.0, -18.0, 2.2))
    cam_target = Vector((0.0, 4.0, 1.5))
    cam_data = types.SimpleNamespace(
        type="PERSP",
        lens=35.0,
        ortho_scale=6.0,
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit="AUTO",
        shift_x=0.0,
        shift_y=0.0,
        clip_start=0.1,
        clip_end=1000.0,
        dof=types.SimpleNamespace(use_dof=False, focus_distance=10.0, aperture_fstop=2.8),
        users=1,
    )
    cam = _MockObject("Cam_Street", "CAMERA", location=cam_pos, data=cam_data, matrix_world=_look_at_matrix(cam_pos, cam_target))

    road_mat = _MockMaterial("Wet_Asphalt", (0.08, 0.08, 0.09, 1.0), linked_tex=True)
    car_mat = _MockMaterial("Car_Paint", (0.75, 0.12, 0.10, 1.0), linked_tex=False)
    shop_mat = _MockMaterial("Storefront_Paint", (0.15, 0.35, 0.65, 1.0), linked_tex=True)

    road = _MockObject("Road_Surface", "MESH", location=(0.0, 0.0, -0.05), half_extents=(20.0, 50.0, 0.05), materials=[road_mat])
    # Underground storm drain / tunnel mesh at z = -6.0 (Wave 9 global min Z trap!).
    tunnel = _MockObject("Underground_Drain", "MESH", location=(0.0, 0.0, -6.0), half_extents=(10.0, 40.0, 0.5))

    # Hero car parked on road (bottom at z=0.0, top at z=1.5), with 4 child wheels.
    car = _MockObject("Hero_Car", "MESH", location=(-1.5, -3.0, 0.75), half_extents=(0.95, 2.1, 0.65), materials=[car_mat])
    wheel_offsets = [(-0.9, -1.4, -0.4), (0.9, -1.4, -0.4), (-0.9, 1.4, -0.4), (0.9, 1.4, -0.4)]
    wheels = [
        _MockObject(f"Hero_Car_Wheel_{i}", "MESH", location=off, half_extents=(0.18, 0.35, 0.35), parent=car)
        for i, off in enumerate(wheel_offsets)
    ]

    # Storefront facade on right side of street.
    shop = _MockObject("Storefront_Facade", "MESH", location=(7.5, 4.0, 2.0), half_extents=(0.5, 3.0, 2.0), materials=[shop_mat])

    # Dominant golden-hour Sun light + 12 weak distant streetlamps along the boulevard.
    sun_data = types.SimpleNamespace(type="SUN", energy=4.5, color=(1.0, 0.92, 0.8), angle=0.02, users=1)
    sun = _MockObject(
        "Sun_Jozi",
        "LIGHT",
        location=(0.0, 0.0, 50.0),
        data=sun_data,
        matrix_world=_light_matrix(Vector((0.0, 0.0, 50.0)), Vector((0.35, 0.2, -0.92))),
    )

    objs = _MockObjCollection()
    for o in [cam, road, tunnel, car, *wheels, shop, sun]:
        objs[o.name] = o

    # 12 weak distant streetlamps along x = +/-9, y = -20..+35 (would blow Wave 9 shadow hull!).
    for idx in range(12):
        lx = -9.5 if idx % 2 == 0 else 9.5
        ly = -18.0 + idx * 5.0
        ldata = types.SimpleNamespace(type="POINT", energy=25.0, color=(1.0, 0.78, 0.55), shadow_soft_size=0.3, users=1)
        lobj = _MockObject(f"Streetlamp_{idx:02d}", "LIGHT", location=(lx, ly, 4.2), data=ldata)
        objs[lobj.name] = lobj

    def _ray_cast(_deps, origin: Vector, direction: Vector, distance: float = 100.0):
        # Downward ray hits the road surface at z = 0.0 directly below anything above z = 0.
        if direction.z < -0.5 and origin.z >= -0.02 and origin.z <= distance:
            return True, Vector((origin.x, origin.y, 0.0)), Vector((0.0, 0.0, 1.0)), 0, road, Matrix()
        return False, Vector((0, 0, 0)), Vector((0, 0, 1)), -1, None, Matrix()

    scene = types.SimpleNamespace(
        name="Jozi_Street_Shot",
        camera=cam,
        objects=objs,
        view_layers=[types.SimpleNamespace(use=True, samples=0, update=lambda: None)],
        collection=types.SimpleNamespace(children=[], objects=types.SimpleNamespace()),
        world=None,
        frame_current=1,
        frame_current_final=1.0,
        sequence_editor=None,
        compositing_node_group=None,
        render=types.SimpleNamespace(
            engine="CYCLES",
            resolution_x=1280,
            resolution_y=720,
            resolution_percentage=100,
            pixel_aspect_x=1.0,
            pixel_aspect_y=1.0,
            use_border=False,
            use_crop_to_border=False,
            border_min_x=0.0,
            border_max_x=1.0,
            border_min_y=0.0,
            border_max_y=1.0,
            use_persistent_data=True,
            use_multiview=False,
            film_transparent=False,
            filepath="",
            image_settings=types.SimpleNamespace(
                file_format="PNG", color_depth="8", color_mode="RGB", exr_codec="NONE"
            ),
        ),
        cycles=types.SimpleNamespace(
            device="GPU",
            samples=64,
            seed=101,
            use_animated_seed=False,
            use_adaptive_sampling=False,
            adaptive_threshold=0.01,
            adaptive_min_samples=0,
            use_denoising=False,
            denoiser="OPENIMAGEDENOISE",
            denoising_use_gpu=True,
            denoising_input_passes="RGB_ALBEDO_NORMAL",
            sample_clamp_direct=0.0,
            sample_clamp_indirect=0.0,
            use_light_tree=True,
            use_auto_tile=True,
            tile_size=2048,
            use_sample_subset=False,
            time_limit=0.0,
            sampling_pattern="TABULATED_SOBOL",
            film_exposure=1.0,
            max_bounces=12,
            diffuse_bounces=4,
            glossy_bounces=4,
            transmission_bounces=12,
            volume_bounces=0,
            transparent_max_bounces=8,
        ),
        view_settings=types.SimpleNamespace(
            view_transform="AgX", look="None", exposure=0.0, gamma=1.0
        ),
        ray_cast=_ray_cast,
        _deps=object(),
        _mat_map={},
        _materials={"Wet_Asphalt": road_mat, "Car_Paint": car_mat, "Storefront_Paint": shop_mat},
    )
    scene.get = lambda _k, default=None: default
    for o in objs.values():
        o.users_scene = [scene]
    return scene


# ---------------------------------------------------------------------------
# Test 4: Tight City ROI Projection & Loaded-.blend Material Compatibility
# ---------------------------------------------------------------------------


def test_jozi_city_roi_tightness_and_material_validation() -> None:
    """Verify loaded .blend edits validate cleanly and ROI stays tight vs Wave 9 bloat."""
    sc = _build_mock_jozi_scene()
    cam = sc.camera

    # 1. Wave 9 rejected loaded .blend materials (no _albedo_owner_tag) & linked textures; Wave 10 allows them!
    inc._validate_native_ops(
        sc,
        cam,
        [{"op": "set_material_pbr", "material": "Storefront_Paint", "base_color": [0.85, 0.25, 0.1, 1.0]}],
        apply_edit=True,
    )
    inc._validate_native_ops(
        sc,
        cam,
        [{"op": "set_transform", "object": "Hero_Car", "location": [-0.5, -2.5, 0.75]}],
        apply_edit=True,
    )

    # 2. Hierarchy expansion includes all 4 car wheels automatically!
    hier = inc._collect_affected_hierarchy(sc, ["Hero_Car"])
    assert "Hero_Car" in hier and len(hier) == 5, hier

    # 3. Local ground Z finds road surface (0.0), NEVER the underground tunnel (-6.0)!
    car_bounds = inc._native_bounds(sc, sc._deps, ["Hero_Car"])
    old_global_z = inc._detect_ground_z(sc, sc._deps)
    local_z = inc._detect_local_ground_z(sc, sc._deps, car_bounds, set(hier))
    assert old_global_z < -5.0, old_global_z
    assert abs(local_z - 0.0) < 1e-4, f"Expected local road z=0.0, got {local_z}"

    # 4. Tight ROI for moving Hero_Car by 1m along street (covers car + wheels + wet reflection + sun shadow).
    pre_b = inc._native_bounds(sc, sc._deps, ["Hero_Car"])
    sc.objects["Hero_Car"].location = Vector((-0.5, -2.5, 0.75))
    post_b = inc._native_bounds(sc, sc._deps, ["Hero_Car"])
    union_b = pre_b + post_b

    roi_px, _roi_ndc, roi_frac = inc._native_roi(
        sc,
        cam,
        sc._deps,
        union_b,
        1280,
        720,
        {},
        inc._NATIVE_DEFAULT_HALO_PAD,
        excluded_names=set(hier),
        include_shadow_hull=True,
    )
    # 8-px aligned bounds and compact ROI (< 30% of 1280x720)!
    assert roi_px[0] % 8 == 0 and roi_px[1] % 8 == 0
    assert roi_px[2] % 8 == 0 and roi_px[3] % 8 == 0
    assert 0.02 < roi_frac < 0.30, f"Expected tight city ROI < 0.30 for moved car, got {roi_frac:.3f} ({roi_px})"

    # Compare against Wave 9's naive global ground_z + all-lights shadow hull + 0.08 halo:
    w9_pts = [p for lo, hi in union_b for p in inc._aabb_corners(lo, hi)]
    w9_pts.extend([Vector((p.x, p.y, 2 * old_global_z - p.z)) for p in w9_pts])
    w9_pts.extend(inc._shadow_hull_points(sc, sc._deps, union_b, old_global_z))
    _, _, w9_frac = inc._project_roi_px(sc, cam, w9_pts, 1280, 720, 0.08)
    assert roi_frac < w9_frac * 0.65, f"Wave 10 ROI ({roi_frac:.3f}) should crush Wave 9 ({w9_frac:.3f})"

    # 5. Pure opaque storefront repaint skips shadow hull -> super tight ROI!
    repaint_ops = [{"op": "set_material_pbr", "material": "Storefront_Paint", "base_color": [0.9, 0.2, 0.15, 1.0]}]
    assert inc._is_opaque_material_repaint_only(repaint_ops) is True
    shop_bounds = inc._native_bounds(sc, sc._deps, ["Storefront_Facade"])
    _, _, shop_frac = inc._native_roi(
        sc,
        cam,
        sc._deps,
        shop_bounds,
        1280,
        720,
        {},
        inc._NATIVE_DEFAULT_HALO_PAD,
        excluded_names={"Storefront_Facade"},
        include_shadow_hull=False,
    )
    assert 0.01 < shop_frac < 0.25, f"Expected tight storefront ROI < 0.25, got {shop_frac:.3f}"


# ---------------------------------------------------------------------------
# Test 5: End-to-End GPU Lifecycle, Zero Session Teardown, Multi-Edit Anchoring
# ---------------------------------------------------------------------------


def test_end_to_end_gpu_lifecycle_no_teardown_and_multi_edit_anchor() -> None:
    """Verify single-pass capture, zero auto-tile teardown, multi-edit anchoring, and routing."""
    inc.clear_incremental_cache()
    sc = _build_mock_jozi_scene()
    assert inc._needs_auto_tile_disable(sc, 1280, 720) is False
    assert inc._needs_auto_tile_disable(sc, 4096, 4096) is True

    # Track every auto-tile mutation and every simulated GPU ARB2 call.
    gpu_calls: list[dict[str, Any]] = []
    fake_gpu_vram: dict[tuple[int, int], np.ndarray] = {}

    def _fake_apply_ir(target_sc: Any, ops: list[dict[str, Any]]) -> dict[str, Any]:
        for op in ops:
            kind = op.get("op")
            if kind == "set_transform":
                obj = target_sc.objects[op["object"]]
                if "location" in op:
                    obj.location = Vector(op["location"])
            elif kind == "set_material_pbr":
                mat = target_sc._materials[op["material"]]
                if "base_color" in op:
                    mat.diffuse_color = list(op["base_color"])
                    mat.node_tree.nodes[0].inputs["Base Color"].default_value = list(op["base_color"])
            elif kind == "set_camera":
                cam = target_sc.objects[op["object"]]
                if "location" in op:
                    cam.location = Vector(op["location"])
                    cam._custom_mw = _look_at_matrix(cam.location, Vector((0.0, 4.0, 1.5)))
        return {"applied": len(ops)}

    def _fake_gpu_render(
        scene: Any,
        _tmpdir: str,
        _exr: str,
        total: int,
        block: int,
        first: int,
        roi: tuple[int, int, int, int],
        *,
        cache_key_lo: int,
        cache_key_hi: int,
        entry: Any,
        save_gbuf: bool,
        allow_adaptive: bool,
        allow_lightgroups: bool = True,
        clear_gpu_cache: bool = False,
        persist_shm_copy: bool = False,
    ):
        w, h = scene.render.resolution_x, scene.render.resolution_y
        # Assert use_auto_tile was NEVER disabled at 1280x720 (zero Cycles Session teardown!).
        assert scene.cycles.use_auto_tile is True, "use_auto_tile should stay untouched at 1280x720!"
        if clear_gpu_cache:
            fake_gpu_vram.clear()
        key = (cache_key_lo, cache_key_hi)
        gpu_calls.append(
            {
                "mode": "replay" if entry is not None else "capture",
                "total": total,
                "block": block,
                "first": first,
                "roi": roi,
                "key": key,
                "save_gbuf": save_gbuf,
                "allow_adaptive": allow_adaptive,
                "clear_gpu_cache": clear_gpu_cache,
                "mfx_env": os.environ.get("CYCLES_ALBEDO_METALFX", ""),
            }
        )
        car_x = float(scene.objects["Hero_Car"].location.x)
        shop_r = float(scene._materials["Storefront_Paint"].diffuse_color[0])
        img = np.full((h, w, 3), 0.35, dtype=np.float32)
        # Deterministic signed change inside ROI (negative shadow + positive moved car)
        x0, y0, x1, y1 = roi
        img[y0:y1, x0:x1, 0] = 0.35 + 0.25 * (car_x + 1.5) + 0.30 * (shop_r - 0.15)
        img[y0:y1, x0:x1, 1] = 0.35 - 0.18 * abs(car_x + 1.5)
        if entry is None:
            fake_gpu_vram[key] = img.copy()
            cache_hit = False
            elapsed = 1200.0
        else:
            assert key in fake_gpu_vram, f"Expected GPU VRAM anchor hit for key={key}"
            cache_hit = True
            roi_frac = ((x1 - x0) * (y1 - y0)) / float(w * h)
            elapsed = 1200.0 * (roi_frac + (1.0 - roi_frac) * (block / float(total)))
        receipt = {
            "seed": int(scene.cycles.seed),
            "progress": total,
            "samples_traced": total,
            "gpu_kernel_ms": 0.19,
            "cache_vram_kb": 14400,
            "gbuf_active": save_gbuf,
            "adaptive_active": allow_adaptive,
            "lightgroup_scaled": allow_lightgroups,
            "gpu_cache_hit": cache_hit,
            "early_converged": False,
            "persisted_control": None,
        }
        return img, elapsed, receipt

    with mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_gpu_render):
        # 1. Single-pass GPU base capture with MetalFX fixed-sample rendering (adaptive disabled)!
        r_cap = inc.render_residual_edit(
            sc,
            {
                "ops": [],
                "res": [1280, 720],
                "base_samples": 64,
                "bg_samples": 4,
                "native_residual": True,
                "denoise": True,
                "denoiser": "metalfx",
                "adaptive_sampling": False,
                "apply_edit": True,
            },
            session_id="jozi_s1",
            scene_revision=1,
            apply_ir_fn=_fake_apply_ir,
        )
        assert r_cap["strategy"] == "native_block_capture", r_cap
        assert r_cap["gpu_residual"] is True
        assert r_cap["denoised"] is True and r_cap["denoiser_backend"] == "metalfx"
        assert r_cap["gpu_gbuf_preserved"] is True
        assert r_cap["adaptive_sampling"] is False
        assert r_cap["gpu_kernel_ms"] < 1.0
        assert gpu_calls[-1]["mfx_env"] == "denoised"
        assert gpu_calls[-1]["allow_adaptive"] is False
        # MetalFX env must be cleanly restored after the call!
        assert "CYCLES_ALBEDO_METALFX" not in os.environ

        # 2. Edit #1 (Move Hero_Car, committed apply_edit=True): instant GPU replay!
        r_e1 = inc.render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_transform", "object": "Hero_Car", "location": [-0.5, -2.5, 0.75]}],
                "res": [1280, 720],
                "base_samples": 64,
                "bg_samples": 4,
                "native_residual": True,
                "denoise": True,
                "denoiser": "metalfx",
                "adaptive_sampling": False,
                "apply_edit": True,
            },
            session_id="jozi_s1",
            scene_revision=1,
            apply_ir_fn=_fake_apply_ir,
        )
        assert r_e1["strategy"] == "native_correlated_block", r_e1
        assert r_e1["gpu_cache_hit"] is True
        assert r_e1["anchor_edit_count"] == 1
        assert r_e1["work_fraction"] < 0.35, r_e1["work_fraction"]
        assert r_e1["delta_min"] < -0.05 and r_e1["delta_max"] > 0.05
        anchor_key = gpu_calls[-1]["key"]

        # 3. Edit #2 (Repaint Storefront_Paint, committed, scene_revision bumped to 2 like server.py!):
        # MUST reuse the EXACT SAME S0 GPU anchor with zero recapture and zero chained variance drift!
        r_e2 = inc.render_residual_edit(
            sc,
            {
                "ops": [
                    {
                        "op": "set_material_pbr",
                        "material": "Storefront_Paint",
                        "base_color": [0.88, 0.18, 0.12, 1.0],
                    }
                ],
                "res": [1280, 720],
                "base_samples": 64,
                "bg_samples": 4,
                "native_residual": True,
                "denoise": True,
                "denoiser": "metalfx",
                "adaptive_sampling": False,
                "apply_edit": True,
            },
            session_id="jozi_s1",
            scene_revision=2,
            apply_ir_fn=_fake_apply_ir,
        )
        assert r_e2["strategy"] == "native_correlated_block", r_e2
        assert r_e2["gpu_cache_hit"] is True
        assert r_e2["anchor_edit_count"] == 2
        assert gpu_calls[-1]["key"] == anchor_key, "Sequential edit must stay anchored to S0 GPU key!"

        # 4. Out-of-band scene mutation outside render_residual_edit MUST miss digest & safely recapture!
        sc.objects["Road_Surface"].location = Vector((0.0, 0.0, -0.08))
        r_oob = inc.render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_transform", "object": "Hero_Car", "location": [0.2, -2.0, 0.75]}],
                "res": [1280, 720],
                "base_samples": 64,
                "bg_samples": 4,
                "native_residual": True,
                "denoise": True,
                "denoiser": "metalfx",
                "adaptive_sampling": False,
                "apply_edit": True,
            },
            session_id="jozi_s1",
            scene_revision=3,
            apply_ir_fn=_fake_apply_ir,
        )
        assert r_oob["strategy"] == "full_rerender_native", r_oob
        assert r_oob["base_cache_hit"] is False
        assert gpu_calls[-1]["mode"] == "capture"  # Auto-primed new anchor in single pass!

        # 5. Camera cut -> hard invalidation + clear_gpu_cache + single-pass capture of new camera shot!
        r_cut = inc.render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_camera", "object": "Cam_Street", "location": [6.0, -14.0, 3.0]}],
                "res": [1280, 720],
                "base_samples": 64,
                "bg_samples": 4,
                "native_residual": True,
                "denoise": True,
                "denoiser": "metalfx",
                "adaptive_sampling": False,
                "apply_edit": True,
            },
            session_id="jozi_s1",
            scene_revision=4,
            apply_ir_fn=_fake_apply_ir,
        )
        assert r_cut["strategy"] == "full_rerender_camera_cut", r_cut
        assert r_cut["invalidated_history"] is True
        assert gpu_calls[-1]["mode"] == "capture"
        assert gpu_calls[-1]["clear_gpu_cache"] is True

    # 6. Verify automatic router sends pure light edits to `pure_light` (not GPU residual).
    op_kind, _, _, mod_lights = inc._classify_ops(
        sc, sc.camera, [{"op": "set_light", "object": "Sun_Jozi", "energy": 2.0}]
    )
    assert op_kind == "pure_light" and mod_lights == ["Sun_Jozi"]

    # 7. Verify host GPU cache mirrors Metal LRU limit (<= 4 gpu_resident entries).
    inc.clear_incremental_cache()
    dummy = np.zeros((4, 4, 3), dtype=np.float32)
    for i in range(6):
        inc._CACHE.put_frame(
            inc._BaseFrameEntry(
                cache_key=f"gpu_{i}",
                session_id="lru_test",
                scene_digest=f"s_{i}",
                camera_digest="c_0",
                res_x=4,
                res_y=4,
                base_samples=64,
                seed_base=101,
                device="metal",
                linear_rgb=dummy,
                gpu_resident=True,
                gpu_cache_key_lo=i + 1,
                gpu_cache_key_hi=1,
            )
        )
    gpu_entries = [e for e in inc._CACHE._frames.values() if e.gpu_resident]
    assert len(gpu_entries) == 4, f"Expected <=4 GPU entries matching Metal LRU, got {len(gpu_entries)}"
    assert [e.cache_key for e in gpu_entries] == ["gpu_2", "gpu_3", "gpu_4", "gpu_5"]


# ---------------------------------------------------------------------------
# Test 6: Real ARB2 Anonymous FD + ALBEDO01 SHM Round-Trip (Signed Float32)
# ---------------------------------------------------------------------------


def test_arb2_fd_and_shm_roundtrip_signed_float32() -> None:
    """Exercise _native_gpu_block_render end-to-end with real 96-byte ARB2 fd + real ALBEDO01 SHM."""
    sc = _build_mock_jozi_scene()
    sc.render.resolution_x = 16
    sc.render.resolution_y = 12
    sc.cycles.seed = 101

    signed_rgba = np.zeros((12, 16, 4), dtype=np.float32)
    signed_rgba[..., 0] = 0.42
    signed_rgba[..., 1] = -0.17  # Must survive ALBEDO01 SHM without clamping!
    signed_rgba[..., 2] = 1.25
    signed_rgba[..., 3] = 1.0

    seen_req: dict[str, Any] = {}

    def _mock_cycles_render(write_still: bool = False, scene: str = "") -> None:
        assert write_still is False
        assert scene == sc.name
        fd = int(os.environ["ALBEDO_RESIDUAL_FD"])
        shm_out = os.environ["CYCLES_ALBEDO_SHM_OUT"]

        # Read 96-byte ARB2 header written by Python.
        raw_hdr = os.pread(fd, 96, 0)
        hdr = list(inc._NATIVE_V2_HEADER.unpack(raw_hdr))
        seen_req["magic"] = hdr[0]
        seen_req["mode"] = hdr[1]
        seen_req["dims"] = (hdr[2], hdr[3])
        seen_req["total_block_first"] = (hdr[4], hdr[5], hdr[6])
        seen_req["roi"] = tuple(hdr[7:11])
        seen_req["req_flags"] = hdr[13]
        seen_req["key"] = (hdr[16], hdr[17])

        # Write Cycles C++ receipt back into the anonymous fd.
        hdr[11] = hdr[4]  # progress = total
        hdr[12] = 101     # seed
        hdr[14] = (
            inc._RES_STATUS_FINALIZED
            | inc._RES_STATUS_GPU_RESIDENT
            | inc._RES_STATUS_GBUF_ACTIVE
            | inc._RES_STATUS_LIGHTGROUP_SCALED
        )
        hdr[15] = 240     # gpu_kernel_us = 0.24 ms
        hdr[18] = 6144    # cache_vram_kb = 6 MiB
        hdr[19] = hdr[4]  # block_samples_traced
        os.pwrite(fd, inc._NATIVE_V2_HEADER.pack(*hdr), 0)

        # Write real ALBEDO01 SHM frame matching patch 0016 (output_driver.cpp).
        h, w, c = signed_rgba.shape
        payload = np.ascontiguousarray(signed_rgba, dtype="<f4").tobytes()
        shm_hdr = struct.pack("<8sIIIIQ", b"ALBEDO01", w, h, c, 1, len(payload))
        with open(shm_out, "wb") as fh:
            fh.write(shm_hdr)
            fh.write(payload)

    with tempfile.TemporaryDirectory(prefix="albedo_w10_fd_") as tmpdir:
        with mock.patch.object(inc.bpy.ops.render, "render", side_effect=_mock_cycles_render):
            img, elapsed_ms, receipt = inc._native_gpu_block_render(
                sc,
                tmpdir,
                os.path.join(tmpdir, "unused.exr"),
                64,
                4,
                8,
                (0, 0, 16, 12),
                cache_key_lo=0xABCDEF0123456789,
                cache_key_hi=0x1122334455667788,
                entry=None,
                save_gbuf=True,
                allow_adaptive=False,
                allow_lightgroups=True,
                persist_shm_copy=False,
            )

    assert "ALBEDO_RESIDUAL_FD" not in os.environ
    assert "CYCLES_ALBEDO_SHM_OUT" not in os.environ
    assert seen_req["magic"] == inc._NATIVE_MAGIC_V2
    assert seen_req["mode"] == 1
    assert seen_req["dims"] == (16, 12)
    assert seen_req["total_block_first"] == (64, 4, 8)
    assert (seen_req["req_flags"] & inc._RES_FLAG_ALLOW_ADAPTIVE) == 0
    assert seen_req["key"] == (0xABCDEF0123456789, 0x1122334455667788)
    assert img.shape == (12, 16, 3)
    np.testing.assert_allclose(img, signed_rgba[..., :3], atol=1e-6)
    assert float(img[..., 1].min()) < -0.15, "Signed negative float32 must survive SHM readback"
    assert abs(receipt["gpu_kernel_ms"] - 0.24) < 1e-6
    assert receipt["cache_vram_kb"] == 6144
    assert receipt["gbuf_active"] is True
    assert receipt["adaptive_active"] is False
    assert receipt["lightgroup_scaled"] is True
    assert elapsed_ms >= 0.0


# ---------------------------------------------------------------------------
# Regression #1 (P0): Adaptive Counterexample (N=64, m=4, adaptive_min=8) & Rejection
# ---------------------------------------------------------------------------


def test_regression_p0_1_adaptive_counterexample_and_rejection() -> None:
    """Reproduce N=64, m=4, adaptive_min=8 adaptive bias and verify adaptive is rejected in ARB2."""
    N, m, adaptive_min = 64, 4, 8
    R_old = np.ones(N, dtype=np.float64)
    delta = np.zeros(N, dtype=np.float64)
    delta[adaptive_min:] = 1.0  # Samples 8..63 change by +1; samples 0..7 unchanged.
    R_new = R_old + delta

    exact_correction = float((R_new - R_old).mean())
    assert abs(exact_correction - 0.875) < 1e-12, exact_correction

    # Prefix-restricted adaptive block selection only picks blocks 0 ([0,4)) and 1 ([4,8)).
    restricted_corrections = [
        float((R_new[b * m : (b + 1) * m] - R_old[b * m : (b + 1) * m]).mean())
        for b in range(adaptive_min // m)
    ]
    assert restricted_corrections == [0.0, 0.0]
    assert float(np.mean(restricted_corrections)) == 0.0  # Biased by -0.875!

    # Uniform full-sequence fixed-sample selection over all B = N // m = 16 blocks is strictly unbiased.
    full_corrections = [
        float((R_new[b * m : (b + 1) * m] - R_old[b * m : (b + 1) * m]).mean())
        for b in range(N // m)
    ]
    assert abs(float(np.mean(full_corrections)) - exact_correction) < 1e-12

    # Explicit native_residual=True + adaptive_sampling=True MUST raise ValueError before mutating scene.
    inc.clear_incremental_cache()
    sc = _build_mock_jozi_scene()
    apply_called = {"n": 0}

    def _boom_apply(_sc: Any, _ops: list[dict[str, Any]]) -> dict[str, Any]:
        apply_called["n"] += 1
        return {"applied": len(_ops)}

    raised = False
    try:
        inc.render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_transform", "object": "Hero_Car", "location": [0.0, -2.0, 0.75]}],
                "res": [320, 180],
                "base_samples": 64,
                "bg_samples": 4,
                "native_residual": True,
                "adaptive_sampling": True,
                "adaptive_min_samples": 8,
                "apply_edit": True,
            },
            session_id="p0_1",
            scene_revision=1,
            apply_ir_fn=_boom_apply,
        )
    except ValueError as exc:
        raised = "adaptive_sampling" in str(exc)
    assert raised, "Expected ValueError rejecting adaptive_sampling in native ARB2"
    assert apply_called["n"] == 0, "Scene must not be mutated when adaptive_sampling is rejected"

    # native_residual="auto" + adaptive_sampling=True MUST cleanly exclude GPU ARB2.
    gpu_called = {"n": 0}

    def _fail_if_gpu(*_a: Any, **_k: Any):
        gpu_called["n"] += 1
        raise AssertionError("GPU ARB2 must be excluded when adaptive_sampling=True in auto mode")

    def _fake_exr(scene: Any, _out: str, border_px=None, res_x=0, res_y=0):
        if border_px is not None:
            x0, y0, x1, y1 = border_px
            return np.full((y1 - y0, x1 - x0, 3), 0.2, dtype=np.float32), 1.0
        return np.full((scene.render.resolution_y, scene.render.resolution_x, 3), 0.2, dtype=np.float32), 1.0

    with (
        mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fail_if_gpu),
        mock.patch.object(inc, "_render_linear_exr", side_effect=_fake_exr),
    ):
        res_auto = inc.render_residual_edit(
            sc,
            {
                "ops": [],
                "res": [32, 24],
                "base_samples": 64,
                "bg_samples": 4,
                "native_residual": "auto",
                "adaptive_sampling": True,
            },
            session_id="p0_1_auto",
            scene_revision=1,
        )
    assert gpu_called["n"] == 0
    assert res_auto["gpu_residual"] is False

    # Direct _native_gpu_block_render(..., allow_adaptive=True) must also reject.
    with tempfile.TemporaryDirectory(prefix="albedo_p0_1_") as tmpdir:
        rejected_direct = False
        try:
            inc._native_gpu_block_render(
                sc,
                tmpdir,
                os.path.join(tmpdir, "unused.exr"),
                64,
                4,
                0,
                (0, 0, 16, 12),
                cache_key_lo=1,
                cache_key_hi=2,
                entry=None,
                save_gbuf=False,
                allow_adaptive=True,
            )
        except ValueError:
            rejected_direct = True
        assert rejected_direct


# ---------------------------------------------------------------------------
# Regression #5 (P0): Never Advertise Persisted Control SHM Unless Real & Finite
# ---------------------------------------------------------------------------


def test_regression_p0_5_persisted_control_never_advertised_when_missing() -> None:
    """When entry.control is None/invalid, replay must NOT set PERSIST_SHM_COPY or send zero bytes."""
    sc = _build_mock_jozi_scene()
    sc.render.resolution_x = 16
    sc.render.resolution_y = 12
    sc.cycles.seed = 101

    dummy_rgb = np.full((12, 16, 3), 0.25, dtype=np.float32)
    base_kwargs = dict(
        cache_key="sess_b_key",
        session_id="sess_b",
        scene_digest="sd_b",
        camera_digest="cd_b",
        res_x=16,
        res_y=12,
        base_samples=64,
        seed_base=101,
        device="metal",
        linear_rgb=dummy_rgb,
        block_first=4,
        block_seed=101,
        gpu_resident=True,
        gpu_cache_key_lo=0x1001,
        gpu_cache_key_hi=0x2002,
    )

    # Validate helper rejects None, wrong shape, wrong dtype, and NaN/Inf.
    assert inc._has_valid_persisted_control(inc._BaseFrameEntry(**base_kwargs, control=None), 12, 16) is False
    assert inc._has_valid_persisted_control(
        inc._BaseFrameEntry(**base_kwargs, control=np.ones((12, 16, 3), dtype=np.float32)), 12, 16
    ) is False
    assert inc._has_valid_persisted_control(
        inc._BaseFrameEntry(**base_kwargs, control=np.ones((12, 16, 4), dtype=np.float64)), 12, 16
    ) is False
    bad_nan = np.ones((12, 16, 4), dtype=np.float32)
    bad_nan[0, 0, 0] = np.nan
    assert inc._has_valid_persisted_control(inc._BaseFrameEntry(**base_kwargs, control=bad_nan), 12, 16) is False
    good_ctrl = np.full((12, 16, 4), 0.5, dtype=np.float32)
    assert inc._has_valid_persisted_control(inc._BaseFrameEntry(**base_kwargs, control=good_ctrl), 12, 16) is True

    # Replay with entry.control=None and persist_shm_copy=True MUST clear PERSIST_SHM_COPY and keep fd == 96 B.
    observed: dict[str, Any] = {}

    def _mock_render_cache_miss(write_still: bool = False, scene: str = "") -> None:
        fd = int(os.environ["ALBEDO_RESIDUAL_FD"])
        shm_out = os.environ["CYCLES_ALBEDO_SHM_OUT"]
        observed["fd_size"] = os.fstat(fd).st_size
        hdr = list(inc._NATIVE_V2_HEADER.unpack(os.pread(fd, 96, 0)))
        observed["req_flags"] = hdr[13]
        # Simulate C++ VRAM cache miss (session A cleared GPU cache).
        hdr[14] = inc._RES_STATUS_CACHE_MISS
        os.pwrite(fd, inc._NATIVE_V2_HEADER.pack(*hdr), 0)
        rgba = np.zeros((12, 16, 4), dtype=np.float32)
        payload = rgba.tobytes()
        with open(shm_out, "wb") as fh:
            fh.write(struct.pack("<8sIIIIQ", b"ALBEDO01", 16, 12, 4, 1, len(payload)))
            fh.write(payload)

    entry_no_ctrl = inc._BaseFrameEntry(**base_kwargs, control=None)
    with tempfile.TemporaryDirectory(prefix="albedo_p0_5_") as tmpdir:
        with mock.patch.object(inc.bpy.ops.render, "render", side_effect=_mock_render_cache_miss):
            got_miss = False
            try:
                inc._native_gpu_block_render(
                    sc,
                    tmpdir,
                    os.path.join(tmpdir, "unused.exr"),
                    64,
                    4,
                    4,
                    (0, 0, 16, 12),
                    cache_key_lo=0x1001,
                    cache_key_hi=0x2002,
                    entry=entry_no_ctrl,
                    save_gbuf=False,
                    allow_adaptive=False,
                    persist_shm_copy=True,
                )
            except inc._NativeGpuCacheMissError:
                got_miss = True
    assert got_miss, "Missing GPU VRAM + entry.control=None must raise recoverable _NativeGpuCacheMissError"
    assert observed["fd_size"] == 96, f"Must not allocate zero-filled payload when control=None: {observed}"
    assert (observed["req_flags"] & inc._RES_FLAG_PERSIST_SHM_COPY) == 0

    # When entry.control IS a valid finite float32 (H,W,4), persist_shm_copy=True MUST advertise & transmit it.
    observed_valid: dict[str, Any] = {}

    def _mock_render_with_ctrl(write_still: bool = False, scene: str = "") -> None:
        fd = int(os.environ["ALBEDO_RESIDUAL_FD"])
        shm_out = os.environ["CYCLES_ALBEDO_SHM_OUT"]
        observed_valid["fd_size"] = os.fstat(fd).st_size
        hdr = list(inc._NATIVE_V2_HEADER.unpack(os.pread(fd, 96, 0)))
        observed_valid["req_flags"] = hdr[13]
        raw_ctrl = os.pread(fd, 12 * 16 * 16, 96)
        observed_valid["ctrl"] = np.frombuffer(raw_ctrl, dtype=np.float32).reshape(12, 16, 4).copy()
        hdr[11] = hdr[4]
        hdr[14] = inc._RES_STATUS_FINALIZED | inc._RES_STATUS_GPU_RESIDENT
        os.pwrite(fd, inc._NATIVE_V2_HEADER.pack(*hdr), 0)
        rgba = np.ones((12, 16, 4), dtype=np.float32) * 0.4
        payload = rgba.tobytes()
        with open(shm_out, "wb") as fh:
            fh.write(struct.pack("<8sIIIIQ", b"ALBEDO01", 16, 12, 4, 1, len(payload)))
            fh.write(payload)

    entry_good_ctrl = inc._BaseFrameEntry(**base_kwargs, control=good_ctrl)
    with tempfile.TemporaryDirectory(prefix="albedo_p0_5_ok_") as tmpdir:
        with mock.patch.object(inc.bpy.ops.render, "render", side_effect=_mock_render_with_ctrl):
            inc._native_gpu_block_render(
                sc,
                tmpdir,
                os.path.join(tmpdir, "unused.exr"),
                64,
                4,
                4,
                (0, 0, 16, 12),
                cache_key_lo=0x1001,
                cache_key_hi=0x2002,
                entry=entry_good_ctrl,
                save_gbuf=False,
                allow_adaptive=False,
                persist_shm_copy=True,
            )
    assert observed_valid["fd_size"] == 96 + 12 * 16 * 16
    assert (observed_valid["req_flags"] & inc._RES_FLAG_PERSIST_SHM_COPY) != 0
    np.testing.assert_allclose(observed_valid["ctrl"], good_ctrl)


# ---------------------------------------------------------------------------
# Regression #6 (P0): Centralized Anchor Identity, Clamping, Adaptive Min, Value Outputs, Revisions
# ---------------------------------------------------------------------------


def test_regression_p0_6_anchor_identity_clamping_adaptive_min_shader_outputs_and_revision() -> None:
    """Verify clamp_direct/indirect, adaptive_min_samples, shader node outputs, and scene_revision all isolate cache."""
    inc.clear_incremental_cache()
    sc = _build_mock_jozi_scene()

    # 1. ShaderNodeValue output default_value change MUST mutate _node_tree_fingerprint & _compute_scene_digest!
    val_node = types.SimpleNamespace(
        name="Emission_Driver",
        type="VALUE",
        mute=False,
        inputs=[],
        outputs=[_MockSocket("Value", 1.0)],
        image=None,
    )
    rgb_node = types.SimpleNamespace(
        name="Tint_Driver",
        type="RGB",
        mute=False,
        inputs=[],
        outputs=[_MockSocket("Color", [0.2, 0.4, 0.8, 1.0])],
        image=None,
    )
    sc._materials["Car_Paint"].node_tree.nodes.extend([val_node, rgb_node])

    dig_before = inc._compute_scene_digest(sc, sc.camera, sc._deps, include_light_radiance=True)
    val_node.outputs[0].default_value = 7.5
    dig_after_val = inc._compute_scene_digest(sc, sc.camera, sc._deps, include_light_radiance=True)
    assert dig_after_val != dig_before, "ShaderNodeValue output change must change scene digest!"

    rgb_node.outputs[0].default_value = [0.9, 0.1, 0.1, 1.0]
    dig_after_rgb = inc._compute_scene_digest(sc, sc.camera, sc._deps, include_light_radiance=True)
    assert dig_after_rgb != dig_after_val, "ShaderNodeRGB output change must change scene digest!"

    # 2. Direct find_gpu_anchor collision checks (adaptive_min_samples + clamp_direct/indirect + scene_revision).
    dummy = np.zeros((12, 16, 3), dtype=np.float32)
    adapt_id = inc._build_gpu_anchor_identity(
        session_id="s6",
        camera_digest="cam_0",
        frame_number=1.0,
        res_x=16,
        res_y=12,
        base_samples=64,
        bg_samples=4,
        seed_base=101,
        device="metal",
        denoised=False,
        denoiser_backend="none",
        adaptive_sampling=True,
        adaptive_threshold=0.01,
        adaptive_min_samples=16,
        clamp_direct=0.0,
        clamp_indirect=0.0,
        sampling_pattern="TABULATED_SOBOL",
        film_exposure=1.0,
        pixel_aspect=(1.0, 1.0),
    )
    k_hex, k_lo, k_hi = inc._make_gpu_anchor_keys(adapt_id, scene_digest="sd_0", scene_revision=1, block_first=12)
    inc._CACHE.put_frame(
        inc._make_gpu_base_entry(
            adapt_id,
            cache_key=k_hex,
            scene_digest="sd_0",
            scene_revision=1,
            committed_revision=1,
            linear_rgb=dummy,
            orig_render_ms=10.0,
            control=None,
            block_first=12,
            block_seed=101,
            key_lo=k_lo,
            key_hi=k_hi,
            gpu_vram_kb=128,
        )
    )
    # Matching lookup hits:
    assert inc._CACHE.find_gpu_anchor(identity=adapt_id, scene_digest="sd_0", scene_revision=1) is not None
    # Different adaptive_min_samples (8 vs 16 with block_first=12) MUST miss:
    adapt_id_min8 = inc._build_gpu_anchor_identity(
        session_id="s6",
        camera_digest="cam_0",
        frame_number=1.0,
        res_x=16,
        res_y=12,
        base_samples=64,
        bg_samples=4,
        seed_base=101,
        device="metal",
        denoised=False,
        denoiser_backend="none",
        adaptive_sampling=True,
        adaptive_threshold=0.01,
        adaptive_min_samples=8,
        clamp_direct=0.0,
        clamp_indirect=0.0,
        sampling_pattern="TABULATED_SOBOL",
        film_exposure=1.0,
        pixel_aspect=(1.0, 1.0),
    )
    assert inc._CACHE.find_gpu_anchor(identity=adapt_id_min8, scene_digest="sd_0", scene_revision=1) is None
    # Different clamp_direct (1.0 vs 0.0) MUST miss:
    clamp_id = inc._build_gpu_anchor_identity(
        session_id="s6",
        camera_digest="cam_0",
        frame_number=1.0,
        res_x=16,
        res_y=12,
        base_samples=64,
        bg_samples=4,
        seed_base=101,
        device="metal",
        denoised=False,
        denoiser_backend="none",
        adaptive_sampling=True,
        adaptive_threshold=0.01,
        adaptive_min_samples=16,
        clamp_direct=1.0,
        clamp_indirect=0.0,
        sampling_pattern="TABULATED_SOBOL",
        film_exposure=1.0,
        pixel_aspect=(1.0, 1.0),
    )
    assert inc._CACHE.find_gpu_anchor(identity=clamp_id, scene_digest="sd_0", scene_revision=1) is None
    # Advanced out-of-band scene_revision (2 vs 1) MUST miss even with identical scene_digest!
    assert inc._CACHE.find_gpu_anchor(identity=adapt_id, scene_digest="sd_0", scene_revision=2) is None

    # 3. End-to-end clamp_direct & out-of-band scene_revision miss through render_residual_edit!
    inc.clear_incremental_cache()
    captures: list[tuple[float, float]] = []

    def _fake_clamp_gpu(scene: Any, _t, _e, total, block, first, roi, **_kw):
        h, w = scene.render.resolution_y, scene.render.resolution_x
        cd = float(scene.cycles.sample_clamp_direct)
        ci = float(scene.cycles.sample_clamp_indirect)
        captures.append((cd, ci))
        img = np.full((h, w, 3), 10.0 if cd == 0.0 else cd, dtype=np.float32)
        return img, 10.0, {
            "seed": 101,
            "progress": total,
            "samples_traced": total,
            "gpu_kernel_ms": 0.1,
            "cache_vram_kb": 128,
            "gbuf_active": False,
            "adaptive_active": False,
            "lightgroup_scaled": False,
            "gpu_cache_hit": False,
            "early_converged": False,
            "persisted_control": None,
        }

    with mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_clamp_gpu):
        r_unclamped = inc.render_residual_edit(
            sc,
            {"ops": [], "res": [16, 12], "base_samples": 64, "bg_samples": 4, "native_residual": True, "clamp_direct": 0.0},
            session_id="s6_e2e",
            scene_revision=1,
        )
        assert r_unclamped["base_cache_hit"] is False and len(captures) == 1
        # Same params & same rev -> cache hit!
        r_hit = inc.render_residual_edit(
            sc,
            {"ops": [], "res": [16, 12], "base_samples": 64, "bg_samples": 4, "native_residual": True, "clamp_direct": 0.0},
            session_id="s6_e2e",
            scene_revision=1,
        )
        assert r_hit["base_cache_hit"] is True and len(captures) == 1
        # Request clamp_direct=1e-7 -> MUST miss & recapture (never collide with 0.0)!
        r_tiny_clamp = inc.render_residual_edit(
            sc,
            {"ops": [], "res": [16, 12], "base_samples": 64, "bg_samples": 4, "native_residual": True, "clamp_direct": 1e-7},
            session_id="s6_e2e",
            scene_revision=1,
        )
        assert r_tiny_clamp["base_cache_hit"] is False and len(captures) == 2
        assert captures[-1][0] == float(np.float32(1e-7)) and captures[-1][0] > 0.0
        # Repeat clamp_direct=1e-7 -> exact float32 hit!
        r_tiny_hit = inc.render_residual_edit(
            sc,
            {"ops": [], "res": [16, 12], "base_samples": 64, "bg_samples": 4, "native_residual": True, "clamp_direct": 1e-7},
            session_id="s6_e2e",
            scene_revision=1,
        )
        assert r_tiny_hit["base_cache_hit"] is True and len(captures) == 2
        # Request clamp_indirect=1e-7 vs 0.0 -> MUST miss & recapture!
        r_tiny_indirect = inc.render_residual_edit(
            sc,
            {
                "ops": [],
                "res": [16, 12],
                "base_samples": 64,
                "bg_samples": 4,
                "native_residual": True,
                "clamp_direct": 1e-7,
                "clamp_indirect": 1e-7,
            },
            session_id="s6_e2e",
            scene_revision=1,
        )
        assert r_tiny_indirect["base_cache_hit"] is False and len(captures) == 3
        # Request clamp_direct=-0.0 -> canonicalizes to 0.0 and hits the original 0.0 anchor!
        r_neg_zero = inc.render_residual_edit(
            sc,
            {"ops": [], "res": [16, 12], "base_samples": 64, "bg_samples": 4, "native_residual": True, "clamp_direct": -0.0},
            session_id="s6_e2e",
            scene_revision=1,
        )
        assert r_neg_zero["base_cache_hit"] is True and len(captures) == 3
        # Request clamp_direct=1.0 -> MUST miss & recapture!
        r_clamped = inc.render_residual_edit(
            sc,
            {"ops": [], "res": [16, 12], "base_samples": 64, "bg_samples": 4, "native_residual": True, "clamp_direct": 1.0},
            session_id="s6_e2e",
            scene_revision=1,
        )
        assert r_clamped["base_cache_hit"] is False and len(captures) == 4 and captures[-1][0] == 1.0
        # Bump scene_revision out-of-band (1 -> 2) with unchanged scene -> MUST miss & recapture!
        r_rev2 = inc.render_residual_edit(
            sc,
            {"ops": [], "res": [16, 12], "base_samples": 64, "bg_samples": 4, "native_residual": True, "clamp_direct": 1.0},
            session_id="s6_e2e",
            scene_revision=2,
        )
        assert r_rev2["base_cache_hit"] is False and len(captures) == 5


# ---------------------------------------------------------------------------
# Regression #7 (P0): Reject set_fcurve_bulk in Native Residual Validation
# ---------------------------------------------------------------------------


def test_regression_p0_7_reject_fcurve_bulk_in_native_validation() -> None:
    """Native residual validation must reject set_fcurve_bulk for both preview and committed edits."""
    inc.clear_incremental_cache()
    sc = _build_mock_jozi_scene()
    fcurve_op = [{"op": "set_fcurve_bulk", "object": "Hero_Car", "data_path": "location", "index": 0, "keyframes": [[1, 0.0], [10, 5.0]]}]

    for apply_flag in (False, True):
        rejected = False
        try:
            inc._validate_native_ops(sc, sc.camera, fcurve_op, apply_edit=apply_flag)
        except ValueError as exc:
            rejected = "set_fcurve_bulk" in str(exc)
        assert rejected, f"Expected _validate_native_ops to reject set_fcurve_bulk (apply_edit={apply_flag})"

        apply_calls = {"n": 0}

        def _never_apply(_s: Any, _o: list[dict[str, Any]]) -> dict[str, Any]:
            apply_calls["n"] += 1
            return {"applied": len(_o)}

        for native_mode in (True, "auto", False):
            rejected_e2e = False
            try:
                inc.render_residual_edit(
                    sc,
                    {
                        "ops": fcurve_op,
                        "res": [32, 24],
                        "base_samples": 16,
                        "bg_samples": 4,
                        "native_residual": native_mode,
                        "apply_edit": apply_flag,
                    },
                    session_id=f"p0_7_{native_mode}",
                    scene_revision=1,
                    apply_ir_fn=_never_apply,
                )
            except ValueError as exc:
                rejected_e2e = "set_fcurve_bulk" in str(exc)
            assert rejected_e2e and apply_calls["n"] == 0, (
                f"Expected pre-dispatch rejection for set_fcurve_bulk in mode={native_mode}, apply_edit={apply_flag}"
            )


# ---------------------------------------------------------------------------
# Regression #8 (P0): Pre-Mutation Parameter Validation & Camera/Light Rollback
# ---------------------------------------------------------------------------


def test_regression_p0_8_pre_mutation_validation_and_camera_light_rollback() -> None:
    """Verify invalid native divisor rejects BEFORE mutating camera, and failed camera/light commits roll back."""
    inc.clear_incremental_cache()
    sc = _build_mock_jozi_scene()
    cam = sc.camera
    orig_cam_loc = tuple(cam.location)
    orig_cam_lens = float(cam.data.lens)
    sun = sc.objects["Sun_Jozi"]
    orig_sun_energy = float(sun.data.energy)
    orig_sun_color = tuple(sun.data.color)

    def _apply_cam_or_light(target_sc: Any, ops: list[dict[str, Any]]) -> dict[str, Any]:
        for op in ops:
            kind = op.get("op")
            if kind == "set_transform":
                obj = target_sc.objects[op["object"]]
                if "location" in op:
                    obj.location = Vector(op["location"])
            elif kind == "set_camera":
                c = target_sc.objects[op["object"]]
                if "location" in op:
                    c.location = Vector(op["location"])
                if "lens" in op:
                    c.data.lens = float(op["lens"])
            elif kind == "set_light":
                lobj = target_sc.objects[op["object"]]
                if "energy" in op:
                    lobj.data.energy = float(op["energy"])
                if "color" in op:
                    lobj.data.color = tuple(op["color"])
        return {"applied": len(ops)}

    # 1. Exact audit repro: active-camera transform with native_residual=True, apply_edit=True, N=64, bg_samples=3!
    raised = False
    try:
        inc.render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_transform", "object": "Cam_Street", "location": [9.0, -5.0, 4.0]}],
                "res": [64, 48],
                "base_samples": 64,
                "bg_samples": 3,
                "native_residual": True,
                "apply_edit": True,
            },
            session_id="p0_8",
            scene_revision=1,
            apply_ir_fn=_apply_cam_or_light,
        )
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for non-divisor bg_samples=3 with base_samples=64"
    assert tuple(cam.location) == orig_cam_loc, f"Camera leaked mutation on invalid divisor: {cam.location}"

    # 2. Failed committed camera_cut (exception during export AFTER render) MUST roll back camera & skip cache commit!
    def _fake_gpu_ok(scene: Any, _t, _e, total, _b, _f, _roi, **_kw):
        h, w = scene.render.resolution_y, scene.render.resolution_x
        return np.full((h, w, 3), 0.3, dtype=np.float32), 10.0, {
            "seed": 101,
            "progress": total,
            "samples_traced": total,
            "gpu_kernel_ms": 0.1,
            "cache_vram_kb": 128,
            "gbuf_active": False,
            "adaptive_active": False,
            "lightgroup_scaled": False,
            "gpu_cache_hit": False,
            "early_converged": False,
            "persisted_control": None,
        }

    with (
        mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_gpu_ok),
        mock.patch.object(inc, "_save_output_image", side_effect=OSError("disk_full_cam_cut")),
    ):
        failed_cam = False
        try:
            inc.render_residual_edit(
                sc,
                {
                    "ops": [{"op": "set_camera", "object": "Cam_Street", "location": [8.0, -9.0, 5.0], "lens": 85.0}],
                    "res": [32, 24],
                    "base_samples": 16,
                    "bg_samples": 4,
                    "native_residual": True,
                    "apply_edit": True,
                    "output_path": "/tmp/should_fail_cam_cut.png",
                },
                session_id="p0_8_cam",
                scene_revision=1,
                apply_ir_fn=_apply_cam_or_light,
            )
        except OSError:
            failed_cam = True
    assert failed_cam
    assert tuple(cam.location) == orig_cam_loc, f"Failed camera_cut leaked location: {cam.location}"
    assert float(cam.data.lens) == orig_cam_lens, f"Failed camera_cut leaked lens: {cam.data.lens}"
    assert len(inc._CACHE._frames) == 0, "Failed camera_cut must not publish stale cache entry"

    # 3. Failed committed pure_light (exact_linear_relight) MUST roll back light energy & color on export failure!
    basis_mock = inc._RelightBasisEntry(
        cache_key="b_key",
        geom_key="g_key",
        session_id="p0_8_light",
        scene_revision=1,
        light_names=["Sun_Jozi"],
        orig_energies={"Sun_Jozi": orig_sun_energy},
        orig_colors={"Sun_Jozi": orig_sun_color},
        res_x=32,
        res_y=24,
        basis_samples=16,
        seed=101,
        device="metal",
        basis_matrix=np.full((1, 32 * 24 * 3), 0.5, dtype=np.float32),
        fixed_emission=np.zeros((32 * 24 * 3,), dtype=np.float32),
        additivity_max_err=0.0,
        reconstruction_max_err_f32=0.0,
        has_fixed_emission=False,
        fixed_emission_mean=0.0,
        fixed_emission_max=0.0,
        orig_basis_render_ms=10.0,
    )
    with (
        mock.patch.object(inc, "_capture_lightgroup_basis", return_value=(basis_mock, 10.0, "metal")),
        mock.patch.object(inc, "_save_output_image", side_effect=OSError("disk_full_light")),
    ):
        failed_light = False
        try:
            inc.render_residual_edit(
                sc,
                {
                    "ops": [{"op": "set_light", "object": "Sun_Jozi", "energy": 12.0, "color": [0.2, 0.5, 0.9]}],
                    "res": [32, 24],
                    "base_samples": 16,
                    "apply_edit": True,
                    "output_path": "/tmp/should_fail_light.png",
                },
                session_id="p0_8_light",
                scene_revision=1,
                apply_ir_fn=_apply_cam_or_light,
            )
        except OSError:
            failed_light = True
    assert failed_light
    assert abs(float(sun.data.energy) - orig_sun_energy) < 1e-6, f"Failed pure_light leaked energy: {sun.data.energy}"
    assert tuple(round(c, 5) for c in sun.data.color) == tuple(round(c, 5) for c in orig_sun_color)

    # 4. Failed committed pure_light fallback (zero-energy light turned on) MUST roll back light & skip cache!
    sun.data.energy = 0.0
    with (
        mock.patch.object(
            inc,
            "_render_linear_exr",
            return_value=(np.full((24, 32, 3), 0.2, dtype=np.float32), 5.0),
        ),
        mock.patch.object(inc, "_save_output_image", side_effect=OSError("disk_full_zero_light")),
    ):
        failed_zl = False
        try:
            inc.render_residual_edit(
                sc,
                {
                    "ops": [{"op": "set_light", "object": "Sun_Jozi", "energy": 9.0}],
                    "res": [32, 24],
                    "base_samples": 16,
                    "apply_edit": True,
                    "output_path": "/tmp/should_fail_zero_light.png",
                },
                session_id="p0_8_zl",
                scene_revision=1,
                apply_ir_fn=_apply_cam_or_light,
            )
        except OSError:
            failed_zl = True
    assert failed_zl
    assert float(sun.data.energy) == 0.0, f"Failed zero-light fallback leaked energy: {sun.data.energy}"
    assert len(inc._CACHE._frames) == 0

    # 5. Round-2 #8: Camera alias resolution (targeting "Camera" mutates "Camera.001") MUST roll back!
    cam_alias_data = types.SimpleNamespace(
        type="PERSP",
        lens=35.0,
        ortho_scale=6.0,
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit="AUTO",
        shift_x=0.0,
        shift_y=0.0,
        clip_start=0.1,
        clip_end=1000.0,
        dof=types.SimpleNamespace(use_dof=False, focus_distance=10.0, aperture_fstop=2.8),
        users=1,
        name="Camera.001_Data",
    )
    cam_alias = _MockObject("Camera.001", "CAMERA", location=(0.0, -10.0, 2.0), data=cam_alias_data)
    cam_alias.users_scene = [sc]
    sc.objects["Camera.001"] = cam_alias

    def _apply_alias_and_cow(target_sc: Any, ops: list[dict[str, Any]]) -> dict[str, Any]:
        for op in ops:
            kind = op.get("op")
            obj = inc.resolve_scene_object(target_sc, str(op.get("object", "")))
            assert obj is not None, f"Failed to resolve {op.get('object')}"
            if kind == "set_camera":
                if int(getattr(obj.data, "users", 1)) > 1:
                    obj.data = obj.data.copy()
                if "lens" in op:
                    obj.data.lens = float(op["lens"])
            elif kind == "set_light":
                if int(getattr(obj.data, "users", 1)) > 1:
                    obj.data = obj.data.copy()
                if "energy" in op:
                    obj.data.energy = float(op["energy"])
        return {"applied": len(ops)}

    with (
        mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_gpu_ok),
        mock.patch.object(inc, "_save_output_image", side_effect=OSError("disk_full_cam_alias")),
    ):
        failed_alias = False
        try:
            inc.render_residual_edit(
                sc,
                {
                    "ops": [{"op": "set_camera", "object": "Camera", "lens": 85.0}],
                    "res": [32, 24],
                    "base_samples": 16,
                    "bg_samples": 4,
                    "native_residual": True,
                    "apply_edit": True,
                    "output_path": "/tmp/should_fail_alias.png",
                },
                session_id="p0_8_alias",
                scene_revision=1,
                apply_ir_fn=_apply_alias_and_cow,
            )
        except OSError:
            failed_alias = True
    assert failed_alias
    assert float(cam_alias.data.lens) == 35.0, f"Camera.001 alias leaked lens={cam_alias.data.lens}!"

    # 6. Round-2 #8: Shared light datablock COW MUST restore original shared datablock & drop temp clone!
    class _CopyableLightData:
        def __init__(self, name: str, energy: float = 100.0):
            self.name = name
            self.type = "POINT"
            self.energy = energy
            self.color = (1.0, 1.0, 1.0)
            self.shadow_soft_size = 0.25
            self.users = 0

        def copy(self) -> "_CopyableLightData":
            clone = _CopyableLightData(f"{self.name}.001", energy=self.energy)
            clone.type = self.type
            clone.color = tuple(self.color)
            clone.shadow_soft_size = self.shadow_soft_size
            inc.bpy.data.lights.append(clone)
            return clone

    class _RefCountedObject(_MockObject):
        @property
        def data(self):
            return self._rc_data

        @data.setter
        def data(self, new_data):
            old = getattr(self, "_rc_data", None)
            if old is new_data:
                return
            if old is not None and hasattr(old, "users"):
                old.users = max(0, int(old.users) - 1)
            self._rc_data = new_data
            if new_data is not None and hasattr(new_data, "users"):
                new_data.users = int(new_data.users) + 1

    shared_ld = _CopyableLightData("Shared_Lamp_Data", energy=100.0)
    inc.bpy.data.lights.append(shared_ld)
    lamp_a = _RefCountedObject("Shared_Lamp_A", "LIGHT", location=(-2.0, 0.0, 3.0), data=shared_ld)
    lamp_b = _RefCountedObject("Shared_Lamp_B", "LIGHT", location=(2.0, 0.0, 3.0), data=shared_ld)
    lamp_a.users_scene = [sc]
    lamp_b.users_scene = [sc]
    sc.objects["Shared_Lamp_A"] = lamp_a
    sc.objects["Shared_Lamp_B"] = lamp_b
    assert shared_ld.users == 2 and lamp_a.data is lamp_b.data is shared_ld
    pre_lights_count = len(inc.bpy.data.lights)

    shared_basis_mock = inc._RelightBasisEntry(
        cache_key="b_shared",
        geom_key="g_shared",
        session_id="p0_8_shared_light",
        scene_revision=1,
        light_names=["Shared_Lamp_A", "Shared_Lamp_B"],
        orig_energies={"Shared_Lamp_A": 100.0, "Shared_Lamp_B": 100.0},
        orig_colors={"Shared_Lamp_A": (1.0, 1.0, 1.0), "Shared_Lamp_B": (1.0, 1.0, 1.0)},
        res_x=32,
        res_y=24,
        basis_samples=16,
        seed=101,
        device="metal",
        basis_matrix=np.full((2, 32 * 24 * 3), 0.25, dtype=np.float32),
        fixed_emission=np.zeros((32 * 24 * 3,), dtype=np.float32),
        additivity_max_err=0.0,
        reconstruction_max_err_f32=0.0,
        has_fixed_emission=False,
        fixed_emission_mean=0.0,
        fixed_emission_max=0.0,
        orig_basis_render_ms=5.0,
    )
    with (
        mock.patch.object(inc, "_capture_lightgroup_basis", return_value=(shared_basis_mock, 5.0, "metal")),
        mock.patch.object(inc, "_save_output_image", side_effect=OSError("disk_full_shared_light")),
    ):
        failed_shared = False
        try:
            inc.render_residual_edit(
                sc,
                {
                    "ops": [{"op": "set_light", "object": "Shared_Lamp_A", "energy": 500.0}],
                    "res": [32, 24],
                    "base_samples": 16,
                    "apply_edit": True,
                    "output_path": "/tmp/should_fail_shared_light.png",
                },
                session_id="p0_8_shared_light",
                scene_revision=1,
                apply_ir_fn=_apply_alias_and_cow,
            )
        except OSError:
            failed_shared = True
    assert failed_shared
    assert lamp_a.data is shared_ld and lamp_b.data is shared_ld, "Shared light datablock remained detached!"
    assert shared_ld.users == 2, f"Expected shared_ld.users == 2, got {shared_ld.users}"
    assert float(shared_ld.energy) == 100.0, f"Shared light energy mutated: {shared_ld.energy}"
    assert len(inc.bpy.data.lights) == pre_lights_count, "Detached temporary light datablock leaked!"

    # 7. Round-2 #8: Shared camera datablock COW MUST also restore original shared camera datablock!
    class _CopyableCameraData:
        def __init__(self, name: str, lens: float = 35.0):
            self.name = name
            self.type = "PERSP"
            self.lens = lens
            self.ortho_scale = 6.0
            self.sensor_width = 36.0
            self.sensor_height = 24.0
            self.sensor_fit = "AUTO"
            self.shift_x = 0.0
            self.shift_y = 0.0
            self.clip_start = 0.1
            self.clip_end = 1000.0
            self.dof = types.SimpleNamespace(use_dof=False, focus_distance=10.0, aperture_fstop=2.8)
            self.users = 0

        def copy(self) -> "_CopyableCameraData":
            clone = _CopyableCameraData(f"{self.name}.001", lens=self.lens)
            inc.bpy.data.cameras.append(clone)
            return clone

    shared_cd = _CopyableCameraData("Shared_Cam_Data", lens=35.0)
    inc.bpy.data.cameras.append(shared_cd)
    cam_a = _RefCountedObject("Shared_Cam_A", "CAMERA", location=(0.0, -12.0, 2.0), data=shared_cd)
    cam_b = _RefCountedObject("Shared_Cam_B", "CAMERA", location=(2.0, -12.0, 2.0), data=shared_cd)
    cam_a.users_scene = [sc]
    cam_b.users_scene = [sc]
    sc.objects["Shared_Cam_A"] = cam_a
    sc.objects["Shared_Cam_B"] = cam_b
    pre_cams_count = len(inc.bpy.data.cameras)
    assert shared_cd.users == 2 and cam_a.data is cam_b.data is shared_cd

    with (
        mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_gpu_ok),
        mock.patch.object(inc, "_save_output_image", side_effect=OSError("disk_full_shared_cam")),
    ):
        failed_scam = False
        try:
            inc.render_residual_edit(
                sc,
                {
                    "ops": [{"op": "set_camera", "object": "Shared_Cam_A", "lens": 85.0}],
                    "res": [32, 24],
                    "base_samples": 16,
                    "bg_samples": 4,
                    "native_residual": True,
                    "apply_edit": True,
                    "output_path": "/tmp/should_fail_shared_cam.png",
                },
                session_id="p0_8_shared_cam",
                scene_revision=1,
                apply_ir_fn=_apply_alias_and_cow,
            )
        except OSError:
            failed_scam = True
    assert failed_scam
    assert cam_a.data is shared_cd and cam_b.data is shared_cd, "Shared camera datablock remained detached!"
    assert shared_cd.users == 2 and float(shared_cd.lens) == 35.0
    assert len(inc.bpy.data.cameras) == pre_cams_count, "Detached temporary camera datablock leaked!"


# ---------------------------------------------------------------------------
# Regression #9 (P1): Recoverable GPU Cache Miss -> Invalidate Stale Entry & Recapture
# ---------------------------------------------------------------------------


def test_regression_p1_9_recoverable_gpu_cache_miss_and_recapture() -> None:
    """When device VRAM evicts an anchor, CACHE_MISS triggers clean host invalidation & fresh capture."""
    inc.clear_incremental_cache()
    sc = _build_mock_jozi_scene()
    vram_resident: set[tuple[int, int]] = set()
    call_log: list[str] = []

    def _apply_car(target_sc: Any, ops: list[dict[str, Any]]) -> dict[str, Any]:
        for op in ops:
            if op.get("op") == "set_transform":
                target_sc.objects[op["object"]].location = Vector(op["location"])
        return {"applied": len(ops)}

    def _sim_gpu_with_eviction(
        scene: Any,
        _tmpdir: str,
        _exr: str,
        total: int,
        _block: int,
        _first: int,
        _roi: tuple[int, int, int, int],
        *,
        cache_key_lo: int,
        cache_key_hi: int,
        entry: Any,
        **_kw: Any,
    ):
        h, w = scene.render.resolution_y, scene.render.resolution_x
        key = (cache_key_lo, cache_key_hi)
        if entry is None:
            call_log.append("capture")
            vram_resident.add(key)
            hit = False
        else:
            if key not in vram_resident:
                call_log.append("replay_cache_miss")
                raise inc._NativeGpuCacheMissError("Evicted from Metal VRAM")
            call_log.append("replay_hit")
            hit = True
        img = np.full((h, w, 3), 0.3, dtype=np.float32)
        return img, 15.0, {
            "seed": 101,
            "progress": total,
            "samples_traced": total,
            "gpu_kernel_ms": 0.15,
            "cache_vram_kb": 14400,
            "gbuf_active": False,
            "adaptive_active": False,
            "lightgroup_scaled": False,
            "gpu_cache_hit": hit,
            "early_converged": False,
            "persisted_control": None,
        }

    with mock.patch.object(inc, "_native_gpu_block_render", side_effect=_sim_gpu_with_eviction):
        # 1. Initial capture succeeds and populates both host cache and simulated GPU VRAM.
        r0 = inc.render_residual_edit(
            sc,
            {"ops": [], "res": [64, 48], "base_samples": 64, "bg_samples": 4, "native_residual": True},
            session_id="p1_9",
            scene_revision=1,
            apply_ir_fn=_apply_car,
        )
        assert r0["strategy"] == "native_block_capture"
        stale_host_keys = set(inc._CACHE._frames.keys())
        assert len(stale_host_keys) == 1

        # 2. Simulate GPU VRAM eviction (e.g. VRAM budget exceeded or another session cleared GPU cache)
        # while Python host cache still holds the entry!
        vram_resident.clear()

        # 3. Replay edit MUST catch CACHE_MISS, evict stale host entry, and seamlessly fall back to fresh capture!
        r1 = inc.render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_transform", "object": "Hero_Car", "location": [-1.0, -2.8, 0.75]}],
                "res": [64, 48],
                "base_samples": 64,
                "bg_samples": 4,
                "native_residual": True,
                "apply_edit": True,
            },
            session_id="p1_9",
            scene_revision=1,
            apply_ir_fn=_apply_car,
        )
        assert r1["strategy"] == "full_rerender_native", r1
        assert r1["base_cache_hit"] is False and r1["gpu_cache_hit"] is False
        assert r1["applied"] is True
        assert call_log == ["capture", "replay_cache_miss", "capture"], call_log
        assert stale_host_keys.isdisjoint(set(inc._CACHE._frames.keys())), "Stale host entry must be invalidated!"

        # 4. Subsequent edit at rev=2 MUST immediately hit the newly recaptured GPU anchor!
        r2 = inc.render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_transform", "object": "Hero_Car", "location": [-0.8, -2.6, 0.75]}],
                "res": [64, 48],
                "base_samples": 64,
                "bg_samples": 4,
                "native_residual": True,
                "apply_edit": True,
            },
            session_id="p1_9",
            scene_revision=2,
            apply_ir_fn=_apply_car,
        )
        assert r2["strategy"] == "native_correlated_block", r2
        assert r2["gpu_cache_hit"] is True
        assert call_log[-1] == "replay_hit"


# ---------------------------------------------------------------------------
# Regression #11 (P1): Pre-Dispatch film_transparent Rejection Across All Modes
# ---------------------------------------------------------------------------


def test_regression_p1_11_film_transparent_rejected_in_native_arb2() -> None:
    """Reject film_transparent=True BEFORE backend dispatch across True, auto, and False modes."""
    inc.clear_incremental_cache()
    sc = _build_mock_jozi_scene()
    sc.render.film_transparent = True
    apply_called = {"n": 0}
    render_called = {"n": 0}

    def _never_apply(_s: Any, _o: list[dict[str, Any]]) -> dict[str, Any]:
        apply_called["n"] += 1
        return {"applied": len(_o)}

    def _never_render(*_a: Any, **_k: Any):
        render_called["n"] += 1
        raise AssertionError("Neither GPU ARB2 nor RGB fallback may run when film_transparent=True")

    with (
        mock.patch.object(inc, "_native_gpu_block_render", side_effect=_never_render),
        mock.patch.object(inc, "_render_linear_exr", side_effect=_never_render),
    ):
        for mode in (True, "auto", False):
            rejected = False
            try:
                inc.render_residual_edit(
                    sc,
                    {
                        "ops": [{"op": "set_transform", "object": "Hero_Car", "location": [0.0, -2.0, 0.75]}],
                        "res": [64, 48],
                        "base_samples": 64,
                        "bg_samples": 4,
                        "native_residual": mode,
                        "shm_out": True,
                        "apply_edit": True,
                    },
                    session_id=f"p1_11_{mode}",
                    scene_revision=1,
                    apply_ir_fn=_never_apply,
                )
            except ValueError as exc:
                rejected = "film_transparent" in str(exc)
            assert rejected, f"Expected ValueError rejecting film_transparent in mode={mode}"
            assert apply_called["n"] == 0 and render_called["n"] == 0

    # Direct _native_gpu_block_render must also reject film_transparent=True.
    with tempfile.TemporaryDirectory(prefix="albedo_p1_11_") as tmpdir:
        rejected_direct = False
        try:
            inc._native_gpu_block_render(
                sc,
                tmpdir,
                os.path.join(tmpdir, "unused.exr"),
                64,
                4,
                0,
                (0, 0, 16, 12),
                cache_key_lo=1,
                cache_key_hi=2,
                entry=None,
                save_gbuf=False,
                allow_adaptive=False,
            )
        except ValueError:
            rejected_direct = True
        assert rejected_direct


# ---------------------------------------------------------------------------
# Regression #10 (P1): PASS_DENOISING_DEPTH / denoising_store_passes without save_gbuf
# ---------------------------------------------------------------------------


def test_regression_p1_10_denoising_depth_without_save_gbuf_rejected() -> None:
    """Reject ARB2 when denoising_store_passes is active without save_gbuf (denoise=False)."""
    inc.clear_incremental_cache()
    sc = _build_mock_jozi_scene()
    sc.view_layers[0].cycles = types.SimpleNamespace(denoising_store_passes=True)

    # 1. Explicit native_residual=True with denoise=False MUST raise ValueError before rendering.
    rejected_explicit = False
    try:
        inc.render_residual_edit(
            sc,
            {"ops": [], "res": [32, 24], "base_samples": 64, "bg_samples": 4, "native_residual": True, "denoise": False},
            session_id="p1_10_explicit",
            scene_revision=1,
        )
    except ValueError as exc:
        rejected_explicit = "denoising_store_passes" in str(exc)
    assert rejected_explicit, "Expected ValueError when denoising_store_passes=True and denoise=False"

    # 2. Auto mode with denoise=False MUST exclude GPU ARB2 cleanly.
    gpu_called = {"n": 0}

    def _fail_gpu(*_a: Any, **_k: Any):
        gpu_called["n"] += 1
        raise AssertionError("GPU ARB2 must not run with denoising_store_passes=True and denoise=False")

    with (
        mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fail_gpu),
        mock.patch.object(
            inc,
            "_render_linear_exr",
            return_value=(np.full((24, 32, 3), 0.2, dtype=np.float32), 2.0),
        ),
    ):
        res_auto = inc.render_residual_edit(
            sc,
            {"ops": [], "res": [32, 24], "base_samples": 64, "bg_samples": 4, "native_residual": "auto", "denoise": False},
            session_id="p1_10_auto",
            scene_revision=1,
        )
    assert gpu_called["n"] == 0 and res_auto["gpu_residual"] is False

    # 3. Direct _native_gpu_block_render(..., save_gbuf=False) must reject too.
    with tempfile.TemporaryDirectory(prefix="albedo_p1_10_") as tmpdir:
        rejected_direct = False
        try:
            inc._native_gpu_block_render(
                sc,
                tmpdir,
                os.path.join(tmpdir, "unused.exr"),
                64,
                4,
                0,
                (0, 0, 16, 12),
                cache_key_lo=1,
                cache_key_hi=2,
                entry=None,
                save_gbuf=False,
                allow_adaptive=False,
            )
        except ValueError:
            rejected_direct = True
        assert rejected_direct

    # 4. Verify C++ ARB2 sources enforce the PASS_DENOISING_DEPTH / !save_gbuf check when available.
    blender_src = os.environ.get("ALBEDO_BLENDER_SRC")
    if blender_src:
        ptw_path = os.path.join(blender_src, "intern", "cycles", "integrator", "path_trace_work_gpu.cpp")
        mm_path = os.path.join(blender_src, "intern", "cycles", "device", "metal", "albedo_residual_gpu.mm")
        if os.path.isfile(ptw_path):
            with open(ptw_path, "r", encoding="utf-8") as fh:
                ptw_src = fh.read()
            assert "PASS_DENOISING_DEPTH" in ptw_src and "!save_gbuf" in ptw_src
        if os.path.isfile(mm_path):
            with open(mm_path, "r", encoding="utf-8") as fh:
                mm_src = fh.read()
            assert "!p.save_gbuf && p.pass_denoising_depth >= 0" in mm_src
            assert "!use_gbuf && params.pass_denoising_depth >= 0" in mm_src


# ---------------------------------------------------------------------------
# Regression #17 (P0): Material Previews & Failed Edits Never Mutate Shader Graphs
# ---------------------------------------------------------------------------


def test_regression_p0_17_unconnected_material_output_preview_and_failure_rollback() -> None:
    """Preview or failed edit on an existing unconnected Material Output leaves exact 1 node unconnected."""
    inc.clear_incremental_cache()
    sc = _build_mock_jozi_scene()

    class _CopyableShaderNode:
        def __init__(self, name: str, node_type: str, inputs: list[_MockSocket]):
            self.name = name
            self.type = node_type
            self.inputs = _MockInputList(inputs)
            self.outputs = _MockInputList([_MockSocket("BSDF", None)]) if node_type == "BSDF_PRINCIPLED" else _MockInputList([])
            self.mute = False
            self.image = None

    class _CopyableNodeList(list):
        def get(self, name: str):
            for n in self:
                if n.name == name:
                    return n
            return None

        def new(self, idname: str):
            if idname == "ShaderNodeBsdfPrincipled":
                node = _CopyableShaderNode(
                    "Principled BSDF",
                    "BSDF_PRINCIPLED",
                    [
                        _MockSocket("Base Color", [0.8, 0.8, 0.8, 1.0]),
                        _MockSocket("Roughness", 0.5),
                        _MockSocket("Metallic", 0.0),
                    ],
                )
            elif idname == "ShaderNodeOutputMaterial":
                node = _CopyableShaderNode("Material Output", "OUTPUT_MATERIAL", [_MockSocket("Surface", None, is_linked=False)])
            else:
                raise ValueError(idname)
            self.append(node)
            return node

    class _CopyableLinkList(list):
        def new(self, from_sock: Any, to_sock: Any):
            to_sock.is_linked = True
            lk = types.SimpleNamespace(
                from_node=types.SimpleNamespace(name="Principled BSDF"),
                from_socket=from_sock,
                to_node=types.SimpleNamespace(name="Material Output"),
                to_socket=to_sock,
                is_valid=True,
            )
            self.append(lk)
            return lk

    class _CopyableMaterial:
        def __init__(self, name: str):
            self.name = name
            self.diffuse_color = [0.8, 0.8, 0.8, 1.0]
            self.roughness = 0.5
            self.metallic = 0.0
            self.users = 0
            self._props: dict[str, Any] = {}
            out = _CopyableShaderNode("Material Output", "OUTPUT_MATERIAL", [_MockSocket("Surface", None, is_linked=False)])
            self.node_tree = types.SimpleNamespace(nodes=_CopyableNodeList([out]), links=_CopyableLinkList())

        def get(self, k: str, default=None):
            return self._props.get(k, default)

        def __setitem__(self, k: str, v: Any):
            self._props[k] = v

        def as_pointer(self) -> int:
            return id(self)

        def update_tag(self) -> None:
            pass

        def copy(self) -> "_CopyableMaterial":
            dup = _CopyableMaterial(f"{self.name}.001")
            dup.diffuse_color = list(self.diffuse_color)
            dup.roughness = self.roughness
            dup.metallic = self.metallic
            dup._props = dict(self._props)
            dup.node_tree.nodes.clear()
            for n in self.node_tree.nodes:
                dup.node_tree.nodes.append(
                    _CopyableShaderNode(
                        n.name,
                        n.type,
                        [
                            _MockSocket(
                                s.name,
                                list(s.default_value) if isinstance(s.default_value, list) else s.default_value,
                                is_linked=s.is_linked,
                            )
                            for s in n.inputs
                        ],
                    )
                )
            inc.bpy.data.materials.append(dup)
            return dup

    unconn_mat = _CopyableMaterial("Unconnected_Mat")
    inc.bpy.data.materials.append(unconn_mat)
    box = _MockObject("Unconn_Box", "MESH", location=(0.0, 0.0, 0.5), materials=[unconn_mat])
    unconn_mat.users = 1
    box.users_scene = [sc]
    sc.objects["Unconn_Box"] = box
    pre_mat_count = len(inc.bpy.data.materials)

    # Emulate real scene_ir._op_set_material_pbr + utils._ensure_principled_nodes!
    def _real_like_apply_mat(target_sc: Any, ops: list[dict[str, Any]]) -> dict[str, Any]:
        for op in ops:
            if op.get("op") == "set_material_pbr":
                mname = str(op["material"])
                mat = inc.resolve_scene_material(target_sc, mname)
                assert mat is not None
                nt = mat.node_tree
                bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
                out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
                if bsdf is None:
                    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
                if out is None:
                    out = nt.nodes.new("ShaderNodeOutputMaterial")
                if not out.inputs["Surface"].is_linked:
                    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
                if "base_color" in op:
                    bsdf.inputs["Base Color"].default_value = list(op["base_color"])
        return {"applied": len(ops)}

    def _fake_gpu(scene: Any, _t, _e, total, _b, _f, _roi, **_kw):
        h, w = scene.render.resolution_y, scene.render.resolution_x
        return np.full((h, w, 3), 0.3, dtype=np.float32), 5.0, {
            "seed": 101,
            "progress": total,
            "samples_traced": total,
            "gpu_kernel_ms": 0.1,
            "cache_vram_kb": 128,
            "gbuf_active": False,
            "adaptive_active": False,
            "lightgroup_scaled": False,
            "gpu_cache_hit": False,
            "early_converged": False,
            "persisted_control": None,
        }

    def _fake_exr(scene: Any, _out: str, border_px=None, res_x=0, res_y=0):
        if border_px is not None:
            x0, y0, x1, y1 = border_px
            return np.full((y1 - y0, x1 - x0, 3), 0.25, dtype=np.float32), 2.0
        return np.full((scene.render.resolution_y, scene.render.resolution_x, 3), 0.25, dtype=np.float32), 2.0

    mat_op = [{"op": "set_material_pbr", "material": "Unconnected_Mat", "base_color": [0.9, 0.1, 0.1, 1.0]}]

    # 1. Preview (apply_edit=False) in BOTH native_residual=True AND fallback (native_residual=False):
    for native_mode in (True, False):
        with (
            mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_gpu),
            mock.patch.object(inc, "_render_linear_via_shm", return_value=(np.full((24, 32, 3), 0.3, dtype=np.float32), 2.0)),
            mock.patch.object(inc, "_render_linear_exr", side_effect=_fake_exr),
        ):
            res_prev = inc.render_residual_edit(
                sc,
                {
                    "ops": mat_op,
                    "res": [32, 24],
                    "base_samples": 16,
                    "bg_samples": 4,
                    "native_residual": native_mode,
                    "apply_edit": False,
                },
                session_id=f"p0_17_prev_{native_mode}",
                scene_revision=1,
                apply_ir_fn=_real_like_apply_mat,
            )
        assert res_prev["applied"] is False
        assert box.material_slots[0].material is unconn_mat
        assert unconn_mat.name == "Unconnected_Mat"
        assert len(unconn_mat.node_tree.nodes) == 1, f"Preview mutated node count: {len(unconn_mat.node_tree.nodes)}"
        assert unconn_mat.node_tree.nodes[0].inputs["Surface"].is_linked is False
        assert len(inc.bpy.data.materials) == pre_mat_count, "Temporary shadow material leaked after preview!"

    # 2. Failed commit (apply_edit=True, export OSError) in BOTH native AND fallback:
    for native_mode in (True, False):
        with (
            mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_gpu),
            mock.patch.object(inc, "_render_linear_exr", side_effect=_fake_exr),
            mock.patch.object(inc, "_save_output_image", side_effect=OSError("disk_full_mat")),
        ):
            failed = False
            try:
                inc.render_residual_edit(
                    sc,
                    {
                        "ops": mat_op,
                        "res": [32, 24],
                        "base_samples": 16,
                        "bg_samples": 4,
                        "native_residual": native_mode,
                        "apply_edit": True,
                        "output_path": "/tmp/should_fail_mat.png",
                    },
                    session_id=f"p0_17_fail_{native_mode}",
                    scene_revision=1,
                    apply_ir_fn=_real_like_apply_mat,
                )
            except OSError:
                failed = True
        assert failed
        assert box.material_slots[0].material is unconn_mat
        assert unconn_mat.name == "Unconnected_Mat"
        assert len(unconn_mat.node_tree.nodes) == 1
        assert unconn_mat.node_tree.nodes[0].inputs["Surface"].is_linked is False
        assert len(inc.bpy.data.materials) == pre_mat_count

    # 3. Successful commit (apply_edit=True) cleanly commits shadow material and updates box slot!
    with mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_gpu):
        res_commit = inc.render_residual_edit(
            sc,
            {
                "ops": mat_op,
                "res": [32, 24],
                "base_samples": 16,
                "bg_samples": 4,
                "native_residual": True,
                "apply_edit": True,
            },
            session_id="p0_17_commit",
            scene_revision=1,
            apply_ir_fn=_real_like_apply_mat,
        )
    assert res_commit["applied"] is True
    committed_mat = box.material_slots[0].material
    assert committed_mat is not None and len(committed_mat.node_tree.nodes) == 2
    assert committed_mat.node_tree.nodes[0].inputs["Surface"].is_linked is True
    assert inc.resolve_scene_material(sc, "Unconnected_Mat") is committed_mat


# ---------------------------------------------------------------------------
# Regression #19 (P1): Committed Camera Switch Preserves Active scene.camera
# ---------------------------------------------------------------------------


def test_regression_p1_19_committed_camera_switch_preserves_active_camera() -> None:
    """Committed camera switch (Cam_Street -> Second, apply_edit=True) keeps Second active."""
    inc.clear_incremental_cache()
    sc = _build_mock_jozi_scene()
    cam_street = sc.camera
    assert cam_street.name == "Cam_Street"

    second_pos = Vector((6.0, -12.0, 3.0))
    second_data = types.SimpleNamespace(
        type="PERSP",
        lens=50.0,
        ortho_scale=6.0,
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit="AUTO",
        shift_x=0.0,
        shift_y=0.0,
        clip_start=0.1,
        clip_end=1000.0,
        dof=types.SimpleNamespace(use_dof=False, focus_distance=10.0, aperture_fstop=2.8),
        users=1,
    )
    second_cam = _MockObject(
        "Second",
        "CAMERA",
        location=second_pos,
        data=second_data,
        matrix_world=_look_at_matrix(second_pos, Vector((0.0, 4.0, 1.5))),
    )
    second_cam.users_scene = [sc]
    sc.objects["Second"] = second_cam

    def _apply_cam_switch(target_sc: Any, ops: list[dict[str, Any]]) -> dict[str, Any]:
        for op in ops:
            if op.get("op") == "set_camera":
                obj = inc.resolve_scene_object(target_sc, str(op.get("object", "Camera")))
                assert obj is not None
                if op.get("active", target_sc.camera is None):
                    target_sc.camera = obj
            elif op.get("op") == "set_transform":
                obj = inc.resolve_scene_object(target_sc, str(op["object"]))
                obj.location = Vector(op["location"])
        return {"applied": len(ops)}

    def _fake_gpu(scene: Any, _t, _e, total, _b, _f, _roi, **_kw):
        h, w = scene.render.resolution_y, scene.render.resolution_x
        return np.full((h, w, 3), 0.3, dtype=np.float32), 5.0, {
            "seed": 101,
            "progress": total,
            "samples_traced": total,
            "gpu_kernel_ms": 0.1,
            "cache_vram_kb": 128,
            "gbuf_active": False,
            "adaptive_active": False,
            "lightgroup_scaled": False,
            "gpu_cache_hit": False,
            "early_converged": False,
            "persisted_control": None,
        }

    switch_op = [{"op": "set_camera", "object": "Second", "active": True}]

    # 1. Preview (apply_edit=False) MUST revert active camera back to Cam_Street.
    with (
        mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_gpu),
        mock.patch.object(inc, "_render_linear_exr", return_value=(np.full((24, 32, 3), 0.3, dtype=np.float32), 2.0)),
    ):
        r_prev = inc.render_residual_edit(
            sc,
            {"ops": switch_op, "res": [32, 24], "base_samples": 16, "bg_samples": 4, "native_residual": True, "apply_edit": False},
            session_id="p1_19_prev",
            scene_revision=1,
            apply_ir_fn=_apply_cam_switch,
        )
    assert r_prev["applied"] is False and sc.camera is cam_street

    # 2. Failed commit (export OSError) MUST revert active camera back to Cam_Street.
    with (
        mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_gpu),
        mock.patch.object(inc, "_save_output_image", side_effect=OSError("disk_full_switch")),
    ):
        failed_sw = False
        try:
            inc.render_residual_edit(
                sc,
                {
                    "ops": switch_op,
                    "res": [32, 24],
                    "base_samples": 16,
                    "bg_samples": 4,
                    "native_residual": True,
                    "apply_edit": True,
                    "output_path": "/tmp/should_fail_switch.png",
                },
                session_id="p1_19_fail",
                scene_revision=1,
                apply_ir_fn=_apply_cam_switch,
            )
        except OSError:
            failed_sw = True
    assert failed_sw and sc.camera is cam_street

    # 3. Successful committed switch (native_residual=True AND native_residual=False) MUST keep Second active!
    for native_mode in (True, False):
        sc.camera = cam_street
        with (
            mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_gpu),
            mock.patch.object(inc, "_render_linear_exr", return_value=(np.full((24, 32, 3), 0.3, dtype=np.float32), 2.0)),
        ):
            r_ok = inc.render_residual_edit(
                sc,
                {
                    "ops": switch_op,
                    "res": [32, 24],
                    "base_samples": 16,
                    "bg_samples": 4,
                    "native_residual": native_mode,
                    "apply_edit": True,
                },
                session_id=f"p1_19_ok_{native_mode}",
                scene_revision=1,
                apply_ir_fn=_apply_cam_switch,
            )
        assert r_ok["applied"] is True
        assert sc.camera is second_cam and sc.camera.name == "Second", (
            f"Committed camera switch reverted active camera to {sc.camera.name} (native={native_mode})!"
        )

    # 4. Rendering from an explicit override `camera="Cam_Street"` WITHOUT switching active camera MUST keep Second!
    with mock.patch.object(inc, "_native_gpu_block_render", side_effect=_fake_gpu):
        r_override = inc.render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_transform", "object": "Hero_Car", "location": [-1.2, -3.0, 0.75]}],
                "camera": "Cam_Street",
                "res": [32, 24],
                "base_samples": 16,
                "bg_samples": 4,
                "native_residual": True,
                "apply_edit": True,
            },
            session_id="p1_19_override",
            scene_revision=2,
            apply_ir_fn=_apply_cam_switch,
        )
    assert r_override["applied"] is True
    assert sc.camera is second_cam, f"Render camera override mutated scene.camera to {sc.camera.name}!"


def main() -> int:
    tests = [
        test_arb2_protocol_struct_parity,
        test_gpu_control_variate_exact_unbiasedness_and_signed_deltas,
        test_fixed_sample_count_gbuf_lightgroups_and_bijection,
        test_jozi_city_roi_tightness_and_material_validation,
        test_end_to_end_gpu_lifecycle_no_teardown_and_multi_edit_anchor,
        test_arb2_fd_and_shm_roundtrip_signed_float32,
        test_regression_p0_1_adaptive_counterexample_and_rejection,
        test_regression_p0_5_persisted_control_never_advertised_when_missing,
        test_regression_p0_6_anchor_identity_clamping_adaptive_min_shader_outputs_and_revision,
        test_regression_p0_7_reject_fcurve_bulk_in_native_validation,
        test_regression_p0_8_pre_mutation_validation_and_camera_light_rollback,
        test_regression_p1_9_recoverable_gpu_cache_miss_and_recapture,
        test_regression_p1_10_denoising_depth_without_save_gbuf_rejected,
        test_regression_p1_11_film_transparent_rejected_in_native_arb2,
        test_regression_p0_17_unconnected_material_output_preview_and_failure_rollback,
        test_regression_p1_19_committed_camera_switch_preserves_active_camera,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} WAVE 10 GPU RESIDUAL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
