"""Wave 7 tests for Forward Linear Relighting & Correlated Residual Path Integrals.

Runs directly inside Blender Python (`blender --background --factory-startup --python tests/test_incremental_wave7.py`)
using CPU + small resolutions so tests stay fast and avoid hogging the Metal GPU.
Also supports being imported/run via pytest when executed inside Blender's Python.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest import mock

import numpy as np

# Ensure worker package is importable without hardcoded user paths.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORKER_DIR = _REPO_ROOT / "worker"
if str(_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKER_DIR))

import bpy  # type: ignore[import-not-found]

from albedo_worker import incremental_engine as _inc_mod
from albedo_worker.incremental_engine import (
    _CACHE,
    _apply_agx_tonemap,
    _compute_batch_frame_stats,
    _generate_diverse_weight_vectors,
    _read_exr_rgb_f32,
    _recombine_chunk,
    clear_incremental_cache,
    get_incremental_cache_stats,
    register_incremental_handlers,
    render_relight_batch,
    render_residual_edit,
)
from albedo_worker.scene_ir import apply_ir
from albedo_worker.utils import resolve_scene_material


def _build_studio_scene(name: str = "Wave7_Studio", *, with_fixed_emitter: bool = True) -> bpy.types.Scene:
    """Create a deterministic, clean studio test scene with 3 lights + floor + cube + optional emitter."""
    sc = bpy.data.scenes.new(name)
    win = getattr(bpy.context, "window", None)
    if win is not None:
        win.scene = sc

    # Dark world so lightgroup additivity and shadow deltas are crisp.
    world = bpy.data.worlds.new(f"World_{name}")
    sc.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs["Strength"].default_value = 0.0

    ops = [
        {
            "op": "set_camera",
            "object": "Cam_Main",
            "location": [0.0, -6.5, 3.0],
            "target": [0.0, 0.0, 0.65],
            "lens": 42.0,
        },
        {
            "op": "set_material_pbr",
            "material": "Floor_Clay",
            "base_color": [0.55, 0.55, 0.55, 1.0],
            "roughness": 0.72,
        },
        {
            "op": "set_material_pbr",
            "material": "Box_Red",
            "base_color": [0.78, 0.22, 0.18, 1.0],
            "roughness": 0.45,
        },
        {
            "op": "set_material_pbr",
            "material": "Sphere_Blue",
            "base_color": [0.20, 0.42, 0.85, 1.0],
            "roughness": 0.35,
        },
        {
            "op": "create_primitive",
            "mesh": "plane",
            "name": "Floor",
            "size": 10.0,
            "location": [0.0, 0.0, 0.0],
            "material": "Floor_Clay",
        },
        {
            "op": "create_primitive",
            "mesh": "cube",
            "name": "Hero_Box",
            "size": 1.0,
            "location": [-1.1, 0.0, 0.5],
            "material": "Box_Red",
        },
        {
            "op": "create_primitive",
            "mesh": "sphere",
            "name": "Prop_Sphere",
            "radius": 0.55,
            "location": [1.2, 0.2, 0.55],
            "material": "Sphere_Blue",
        },
        {
            "op": "set_light",
            "object": "Key_Light",
            "light_type": "AREA",
            "location": [-3.0, -2.5, 4.0],
            "target": [0.0, 0.0, 0.5],
            "size": 1.2,
            "energy": 220.0,
            "color": [1.0, 0.90, 0.78],
        },
        {
            "op": "set_light",
            "object": "Fill_Light",
            "light_type": "AREA",
            "location": [3.2, -2.2, 3.0],
            "target": [0.0, 0.0, 0.5],
            "size": 2.0,
            "energy": 90.0,
            "color": [0.55, 0.75, 1.0],
        },
        {
            "op": "set_light",
            "object": "Rim_Light",
            "light_type": "AREA",
            "location": [0.5, 3.2, 3.2],
            "target": [0.0, 0.0, 0.6],
            "size": 1.5,
            "energy": 140.0,
            "color": [0.90, 1.0, 0.80],
        },
    ]
    if with_fixed_emitter:
        ops.extend(
            [
                {
                    "op": "set_material_pbr",
                    "material": "Neon_Strip",
                    "base_color": [0.1, 0.1, 0.1, 1.0],
                    "emission_color": [1.0, 0.35, 0.85, 1.0],
                    "emission_strength": 5.0,
                },
                {
                    "op": "create_primitive",
                    "mesh": "cube",
                    "name": "Fixed_Neon",
                    "size": 0.4,
                    "location": [0.0, 1.8, 0.25],
                    "scale": [3.0, 0.3, 0.6],
                    "material": "Neon_Strip",
                },
            ]
        )
    apply_ir(sc, ops=ops)
    return sc


def _cleanup_scene(sc: bpy.types.Scene) -> None:
    if len(bpy.data.scenes) <= 1:
        idle = bpy.data.scenes.new("_idle_tmp")
        win = getattr(bpy.context, "window", None)
        if win is not None:
            win.scene = idle
    else:
        other = next(s for s in bpy.data.scenes if s != sc)
        win = getattr(bpy.context, "window", None)
        if win is not None:
            win.scene = other
    objs = list(sc.objects)
    bpy.data.scenes.remove(sc, do_unlink=True)
    for o in objs:
        if o.users == 0:
            try:
                bpy.data.objects.remove(o, do_unlink=True)
            except Exception:
                pass


def test_agx_lut_matches_exact_ocio() -> dict[str, float]:
    """Verify fast 33^3 log2 AgX LUT closely matches Blender's exact PyOpenColorIO AgX."""
    sc = _build_studio_scene("Wave7_AgX", with_fixed_emitter=False)
    try:
        rng = np.random.default_rng(7)
        # Span dark shadows, mid-grey 0.18, white 1.0, and HDR highlights up to 16.0.
        lin = np.power(2.0, rng.uniform(-8.0, 4.0, size=(128, 128, 3))).astype(np.float32)
        lin[0, 0] = 0.0
        lin[0, 1] = 0.18
        lin[0, 2] = 1.0

        t0 = time.perf_counter()
        disp_lut, bk_lut = _apply_agx_tonemap(sc, lin, agx_mode="fast_lut")
        _ = (time.perf_counter() - t0) * 1000.0  # warm cache
        t1 = time.perf_counter()
        disp_lut, bk_lut = _apply_agx_tonemap(sc, lin, agx_mode="fast_lut")
        lut_ms = (time.perf_counter() - t1) * 1000.0

        disp_exact, bk_exact = _apply_agx_tonemap(sc, lin, agx_mode="exact")
        diff = np.abs(disp_lut - disp_exact)
        mae = float(diff.mean())
        p99 = float(np.percentile(diff, 99.0))
        assert bk_lut == "ocio_agx_lut33", bk_lut
        assert bk_exact == "ocio_agx_exact", bk_exact
        assert mae < 0.005, f"AgX LUT MAE too high: {mae}"
        assert p99 < 0.02, f"AgX LUT p99 err too high: {p99}"
        return {"mae": round(mae, 6), "p99": round(p99, 6), "lut_ms_128": round(lut_ms, 3)}
    finally:
        _cleanup_scene(sc)


def test_relight_batch_additivity_cache_and_1024_throughput() -> dict[str, object]:
    """Verify exact linear additivity (< 1e-4), cold vs warm cache hit, 64 & 1,024-rig bounded-RAM batch."""
    clear_incremental_cache()
    sc = _build_studio_scene("Wave7_Relight", with_fixed_emitter=True)
    tmpdir = tempfile.mkdtemp(prefix="albedo_w7_relight_")
    try:
        # 1. Cold 64-rig batch (CPU, small res for fast CI) + verify exact additivity & fixed emission.
        r64 = render_relight_batch(
            sc,
            {
                "res": [160, 120],
                "basis_samples": 16,
                "count": 64,
                "export_mode": "top_k_png",
                "top_k": 4,
                "output_dir": os.path.join(tmpdir, "top4"),
                "device": "cpu",
                "max_working_mb": 64.0,
            },
            session_id="w7_rel",
            scene_revision=1,
        )
        assert r64["basis_cache_hit"] is False, r64
        assert r64["basis_render_ms"] > 0.0, r64
        assert r64["additivity_max_err"] < 1e-4, f"additivity_max_err={r64['additivity_max_err']}"
        assert r64["reconstruction_max_err_f32"] < 1e-3, r64["reconstruction_max_err_f32"]
        assert r64["has_fixed_emission"] is True and r64["fixed_emission_mean"] > 0.0, r64
        assert r64["count"] == 64 and len(r64["saved_files"]) == 4, r64
        assert all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in r64["saved_files"])
        assert r64["peak_working_mb"] <= 64.5, r64["peak_working_mb"]

        # 2. Warm 1,024-rig batch -> cache hit, bounded RAM <= 64 MiB, fast linear throughput!
        r1024 = render_relight_batch(
            sc,
            {
                "res": [160, 120],
                "basis_samples": 16,
                "count": 1024,
                "export_mode": "linear_stats",
                "device": "cpu",
                "max_working_mb": 64.0,
                "vary_color": False,
            },
            session_id="w7_rel",
            scene_revision=1,
        )
        assert r1024["basis_cache_hit"] is True, r1024
        assert r1024["basis_render_ms"] == 0.0, r1024
        assert r1024["count"] == 1024, r1024
        assert r1024["num_chunks"] >= 1, r1024
        assert r1024["peak_working_mb"] <= 64.5, r1024["peak_working_mb"]
        assert r1024["effective_fps"] > 1000.0, f"Too slow: {r1024['effective_fps']} fps"

        # 3. Interactive single-rig forward relight with RGB tint + AgX PNG output (< 15 ms linear+AgX).
        single_png = os.path.join(tmpdir, "single.png")
        r1 = render_relight_batch(
            sc,
            {
                "res": [160, 120],
                "basis_samples": 16,
                "weights": {"Key_Light": [1.8, 0.9, 0.4], "Fill_Light": 0.3, "Rim_Light": 1.4},
                "output_path": single_png,
                "agx_mode": "fast_lut",
                "device": "cpu",
            },
            session_id="w7_rel",
            scene_revision=1,
        )
        assert r1["basis_cache_hit"] is True and r1["rgb_weights"] is True, r1
        assert os.path.isfile(single_png) and os.path.getsize(single_png) > 0
        assert (r1["recombine_ms"] + r1["tonemap_ms"]) < 15.0, (
            f"Warm single relight exceeded 15ms: recombine={r1['recombine_ms']} tonemap={r1['tonemap_ms']}"
        )

        # 3b. Exercise all_exr and all_jpeg export modes on warm cache.
        r_exr = render_relight_batch(
            sc,
            {
                "res": [160, 120],
                "basis_samples": 16,
                "count": 2,
                "export_mode": "all_exr",
                "output_dir": os.path.join(tmpdir, "all_exr"),
                "device": "cpu",
            },
            session_id="w7_rel",
            scene_revision=1,
        )
        assert r_exr["basis_cache_hit"] is True and len(r_exr["saved_files"]) == 2
        assert all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in r_exr["saved_files"])

        r_jpg = render_relight_batch(
            sc,
            {
                "res": [160, 120],
                "basis_samples": 16,
                "count": 2,
                "export_mode": "all_jpeg",
                "output_dir": os.path.join(tmpdir, "all_jpeg"),
                "device": "cpu",
            },
            session_id="w7_rel",
            scene_revision=1,
        )
        assert r_jpg["basis_cache_hit"] is True and len(r_jpg["saved_files"]) == 2
        assert all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in r_jpg["saved_files"])

        # 4. Also prove chunked RAM cap strictly chunks even at tiny budget (16 MiB) for larger 1024x(320x240).
        # 1024 frames of 320x240x3 f32 = 900 MiB full batch -> MUST chunk heavily under 16 MiB cap!
        fake_k, fake_res_x, fake_res_y = 3, 320, 240
        p = fake_res_x * fake_res_y * 3
        rng = np.random.default_rng(11)
        b_mat = rng.uniform(0, 1, size=(fake_k, p)).astype(np.float32)
        fixed = rng.uniform(0, 0.2, size=(p,)).astype(np.float32)
        w_1024, is_rgb = _generate_diverse_weight_vectors(1024, fake_k, 0.0, 2.5, 42, False)
        assert not is_rgb
        # Verify chunked GEMM matches direct single-frame formula identically.
        out_chunk = _recombine_chunk(w_1024[:4], False, b_mat, fixed)
        expected_0 = fixed + w_1024[0, 0] * b_mat[0] + w_1024[0, 1] * b_mat[1] + w_1024[0, 2] * b_mat[2]
        assert np.allclose(out_chunk[0], expected_0, atol=1e-5)
        ml, _, _, _, _ = _compute_batch_frame_stats(out_chunk, fake_res_x, fake_res_y)
        assert ml.shape == (4,) and np.all(np.isfinite(ml))

        # 5. Scene revision change invalidates relight cache strictly.
        r_miss = render_relight_batch(
            sc,
            {
                "res": [160, 120],
                "basis_samples": 16,
                "count": 4,
                "device": "cpu",
            },
            session_id="w7_rel",
            scene_revision=2,
        )
        assert r_miss["basis_cache_hit"] is False, r_miss

        return {
            "r64_additivity_max_err": r64["additivity_max_err"],
            "r64_basis_render_ms": r64["basis_render_ms"],
            "r1024_recombine_ms": r1024["recombine_ms"],
            "r1024_stats_ms": r1024["stats_ms"],
            "r1024_total_ms": r1024["total_ms"],
            "r1024_effective_fps": r1024["effective_fps"],
            "r1024_recombine_fps": r1024["recombine_fps"],
            "r1024_peak_working_mb": r1024["peak_working_mb"],
            "r1_recombine_plus_agx_ms": round(r1["recombine_ms"] + r1["tonemap_ms"], 3),
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        _cleanup_scene(sc)


def test_residual_edit_routing_shadows_and_camera_cut() -> dict[str, object]:
    """Verify routing: light dim -> exact_linear_relight, move -> residual_path_integral (neg Δ preserved), camera cut -> hard invalidation."""
    clear_incremental_cache()
    sc = _build_studio_scene("Wave7_Residual", with_fixed_emitter=False)
    tmpdir = tempfile.mkdtemp(prefix="albedo_w7_res_")
    try:
        # 1. Pure light intensity edit -> exact_linear_relight (cold basis once, then O(1) warm hit!).
        rl1 = render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_light", "object": "Key_Light", "energy": 80.0}],
                "res": [160, 120],
                "base_samples": 16,
                "apply_edit": False,
                "device": "cpu",
            },
            session_id="w7_res",
            scene_revision=1,
        )
        assert rl1["strategy"] == "exact_linear_relight", rl1
        assert rl1["delta_neg_frac"] > 0.2, f"Expected darkening delta on light dim, got {rl1}"

        # Second pure light edit (color + intensity) -> WARM exact linear relight!
        rl2 = render_residual_edit(
            sc,
            {
                "ops": [
                    {"op": "set_light", "object": "Key_Light", "energy": 160.0, "color": [1.0, 0.7, 0.5]}
                ],
                "res": [160, 120],
                "base_samples": 16,
                "apply_edit": False,
                "device": "cpu",
            },
            session_id="w7_res",
            scene_revision=1,
        )
        assert rl2["strategy"] == "exact_linear_relight", rl2
        assert rl2["basis_cache_hit"] is True, rl2
        assert rl2["edit_only_ms"] < 25.0, rl2

        # 2. Zero-channel recolor guard: (1, 0.9, 0.78) -> ok, but if light is pure red -> fallback!
        apply_ir(sc, ops=[{"op": "set_light", "object": "Fill_Light", "color": [1.0, 0.0, 0.0]}])
        rl_bad_col = render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_light", "object": "Fill_Light", "color": [0.0, 0.0, 1.0]}],
                "res": [160, 120],
                "base_samples": 8,
                "apply_edit": False,
                "device": "cpu",
            },
            session_id="w7_res",
            scene_revision=2,
        )
        assert rl_bad_col["strategy"] == "full_rerender_recolor_basis_invalid", rl_bad_col
        # Restore Fill_Light color cleanly.
        apply_ir(sc, ops=[{"op": "set_light", "object": "Fill_Light", "color": [0.55, 0.75, 1.0]}])

        # 3. Rigid object move -> residual_path_integral with signed negative shadow Δ preserved + compare_ref!
        delta_exr = os.path.join(tmpdir, "delta.exr")
        out_png = os.path.join(tmpdir, "residual.png")
        rm = render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_transform", "object": "Hero_Box", "location": [-0.35, 0.0, 0.5]}],
                "res": [160, 120],
                "base_samples": 24,
                "residual_samples": 16,
                "bg_samples": 2,
                "halo_pad": 0.08,
                "apply_edit": False,
                "compare_ref": True,
                "ref_samples": 24,
                "output_path": out_png,
                "delta_output_path": delta_exr,
                "device": "cpu",
            },
            session_id="w7_res",
            scene_revision=3,
        )
        assert rm["strategy"] == "residual_path_integral", rm
        assert rm["delta_min"] < -0.02, f"Expected negative shadow delta preserved, got {rm['delta_min']}"
        assert rm["delta_max"] > 0.02, f"Expected positive unshadowed/moved delta, got {rm['delta_max']}"
        assert rm["roi_delta_neg_frac"] > 0.05, rm
        assert 0.0 < rm["roi_fraction"] < 0.95, rm["roi_fraction"]
        assert abs(rm["signed_bias"]) < 0.03, f"Unbiasedness check failed: signed_bias={rm['signed_bias']}"
        assert rm["psnr_db"] > 20.0, f"Unexpectedly low PSNR: {rm['psnr_db']}"
        assert os.path.isfile(out_png) and os.path.isfile(delta_exr)

        # Warm base cache check on another localized material edit (pre-edit scene unchanged since apply_edit=False).
        # Regression for P1 #8: session-scoped logical material must produce real non-zero delta & tight ROI!
        rmat = render_residual_edit(
            sc,
            {
                "ops": [
                    {
                        "op": "set_material_pbr",
                        "material": "Sphere_Blue",
                        "base_color": [0.9, 0.8, 0.1, 1.0],
                        "roughness": 0.15,
                    }
                ],
                "res": [160, 120],
                "base_samples": 24,
                "residual_samples": 12,
                "bg_samples": 2,
                "apply_edit": False,
                "device": "cpu",
            },
            session_id="w7_res",
            scene_revision=3,
        )
        assert rmat["strategy"] == "residual_path_integral", rmat
        assert rmat["base_cache_hit"] is True, rmat
        assert rmat["base_render_ms"] == 0.0, rmat
        assert 0.0 < rmat["roi_fraction"] < 0.95, f"Expected tight ROI on Sphere_Blue edit, got {rmat}"
        assert rmat["delta_mean_abs"] > 1e-3, f"Material residual silently produced zero delta: {rmat}"
        assert rmat["delta_max"] > 0.02 and rmat["delta_min"] < -0.01, rmat
        mat_sphere = resolve_scene_material(sc, "Sphere_Blue")
        assert mat_sphere is not None and mat_sphere.node_tree is not None
        bsdf_sphere = next(n for n in mat_sphere.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bc_after = list(bsdf_sphere.inputs["Base Color"].default_value[:4])
        assert all(abs(bc_after[i] - [0.20, 0.42, 0.85, 1.0][i]) < 1e-3 for i in range(4)), bc_after

        # 4. Camera cut -> HARD INVALIDATION (`full_rerender_camera_cut`), zero stale ghosting!
        rc = render_residual_edit(
            sc,
            {
                "ops": [
                    {
                        "op": "set_camera",
                        "object": "Cam_Main",
                        "location": [4.5, -4.0, 2.5],
                        "target": [0.0, 0.0, 0.5],
                        "lens": 35.0,
                    }
                ],
                "res": [160, 120],
                "base_samples": 16,
                "apply_edit": True,
                "compare_ref": True,
                "ref_samples": 16,
                "device": "cpu",
            },
            session_id="w7_res",
            scene_revision=3,
        )
        assert rc["strategy"] == "full_rerender_camera_cut", rc
        assert rc["applied"] is True, rc
        assert rc["base_cache_hit"] is False, rc
        assert abs(rc["signed_bias"]) < 0.02, rc
        assert rc["psnr_db"] > 22.0, rc

        return {
            "pure_light_warm_edit_ms": rl2["edit_only_ms"],
            "pure_light_warm_cache_hit": rl2["basis_cache_hit"],
            "bad_recolor_strategy": rl_bad_col["strategy"],
            "move_roi_fraction": rm["roi_fraction"],
            "move_delta_min": rm["delta_min"],
            "move_delta_max": rm["delta_max"],
            "move_signed_bias": rm["signed_bias"],
            "move_psnr_db": rm["psnr_db"],
            "move_static_bg_rmse": rm["static_bg_rmse"],
            "move_speedup": rm["speedup"],
            "mat_base_cache_hit": rmat["base_cache_hit"],
            "cam_cut_strategy": rc["strategy"],
            "cam_cut_psnr_db": rc["psnr_db"],
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        _cleanup_scene(sc)


def test_register_handlers_contract() -> dict[str, object]:
    """Verify register_incremental_handlers works with server._ensure_session_scene & _bump_session_revision."""
    sc = _build_studio_scene("Wave7_Handlers", with_fixed_emitter=False)
    try:
        class _DummySess:
            session_id = "dummy_s"
            scene_revision = 10

        class _DummyServer:
            allow_exec_safe = False

            def __init__(self, scene):
                self._scene = scene
                self._sess = _DummySess()

            def _ensure_session_scene(self, _sid):
                return self._sess, self._scene

            def _bump_session_revision(self, sess):
                sess.scene_revision += 1
                return sess.scene_revision

        srv = _DummyServer(sc)
        handlers: dict[str, object] = {}
        register_incremental_handlers(handlers, srv)
        assert "render.relight_batch" in handlers
        assert "render.residual_edit" in handlers

        res_rel = handlers["render.relight_batch"](
            {"res": [96, 72], "basis_samples": 4, "count": 8, "device": "cpu"}
        )
        assert res_rel["count"] == 8 and res_rel["scene_revision"] == 10

        res_ed = handlers["render.residual_edit"](
            {
                "ops": [{"op": "set_transform", "object": "Hero_Box", "location": [-0.8, 0.0, 0.5]}],
                "res": [96, 72],
                "base_samples": 6,
                "residual_samples": 4,
                "bg_samples": 1,
                "apply_edit": True,
                "device": "cpu",
            }
        )
        assert res_ed["applied"] is True
        assert res_ed["scene_revision"] == 11
        return {
            "registered": sorted(handlers.keys()),
            "cache_stats": get_incremental_cache_stats(),
        }
    finally:
        clear_incremental_cache()
        _cleanup_scene(sc)


def test_preview_delete_and_exception_rollback() -> dict[str, object]:
    """Regression for P0 #4: apply_edit=False never destroys delete_object targets and restores on exception."""
    clear_incremental_cache()
    sc = _build_studio_scene("Wave7_Rollback", with_fixed_emitter=False)
    try:
        orig_box = sc.objects["Hero_Box"]
        orig_box_ptr = orig_box.as_pointer()
        orig_box_loc = tuple(orig_box.location)
        orig_cam_loc = tuple(sc.objects["Cam_Main"].location)

        # 1. Preview delete_object + compare_ref=True must leave Hero_Box intact in scene & bpy.data.objects.
        r_del = render_residual_edit(
            sc,
            {
                "ops": [{"op": "delete_object", "object": "Hero_Box"}],
                "res": [96, 72],
                "base_samples": 6,
                "residual_samples": 4,
                "bg_samples": 1,
                "apply_edit": False,
                "compare_ref": True,
                "ref_samples": 6,
                "device": "cpu",
            },
            session_id="w7_rb",
            scene_revision=1,
        )
        assert r_del["applied"] is False, r_del
        assert "Hero_Box" in sc.objects, "Preview delete_object permanently removed Hero_Box!"
        assert sc.objects["Hero_Box"].as_pointer() == orig_box_ptr
        assert sc.objects["Hero_Box"].hide_render is False

        # 2. Preview camera_cut + delete_object must restore both deleted object and camera pose.
        r_cut_del = render_residual_edit(
            sc,
            {
                "ops": [
                    {"op": "set_camera", "object": "Cam_Main", "location": [3.5, -4.0, 2.2]},
                    {"op": "delete_object", "object": "Hero_Box"},
                ],
                "res": [96, 72],
                "base_samples": 4,
                "apply_edit": False,
                "device": "cpu",
            },
            session_id="w7_rb",
            scene_revision=1,
        )
        assert r_cut_del["strategy"] == "full_rerender_camera_cut", r_cut_del
        assert "Hero_Box" in sc.objects and sc.objects["Hero_Box"].as_pointer() == orig_box_ptr
        assert all(abs(sc.objects["Cam_Main"].location[i] - orig_cam_loc[i]) < 1e-4 for i in range(3))

        # 3. Mid-render exception during local_edit preview MUST restore all mutations & remove created objects.
        orig_render_exr = _inc_mod._render_linear_exr
        call_count = {"n": 0}

        def _failing_render_exr(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] >= 2:
                raise RuntimeError("injected_mid_render_boom")
            return orig_render_exr(*args, **kwargs)

        with mock.patch.object(_inc_mod, "_render_linear_exr", side_effect=_failing_render_exr):
            raised = False
            try:
                render_residual_edit(
                    sc,
                    {
                        "ops": [
                            {"op": "set_transform", "object": "Hero_Box", "location": [2.5, 1.5, 0.5]},
                            {"op": "set_material_pbr", "material": "Box_Red", "base_color": [0.05, 0.95, 0.1, 1.0]},
                            {"op": "create_primitive", "mesh": "cube", "name": "Temp_Preview_Cube", "size": 0.5},
                            {"op": "delete_object", "object": "Prop_Sphere"},
                        ],
                        "res": [96, 72],
                        "base_samples": 4,
                        "residual_samples": 4,
                        "bg_samples": 1,
                        "apply_edit": False,
                        "use_cache": False,
                        "device": "cpu",
                    },
                    session_id="w7_rb",
                    scene_revision=1,
                )
            except RuntimeError as exc:
                raised = "injected_mid_render_boom" in str(exc)
            assert raised, "Expected injected RuntimeError"

        assert all(abs(sc.objects["Hero_Box"].location[i] - orig_box_loc[i]) < 1e-4 for i in range(3))
        assert "Prop_Sphere" in sc.objects and sc.objects["Prop_Sphere"].hide_render is False
        assert "Temp_Preview_Cube" not in sc.objects, "Leaked preview object after exception"
        box_mat = resolve_scene_material(sc, "Box_Red")
        assert box_mat is not None and box_mat.node_tree is not None
        bsdf = next(n for n in box_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bc = list(bsdf.inputs["Base Color"].default_value[:4])
        assert all(abs(bc[i] - [0.78, 0.22, 0.18, 1.0][i]) < 1e-3 for i in range(4)), f"Leaked material color: {bc}"

        return {"delete_preview_ok": True, "camera_cut_delete_ok": True, "exception_rollback_ok": True}
    finally:
        clear_incremental_cache()
        _cleanup_scene(sc)


def test_relight_memory_preflight_and_top_k_chunking() -> dict[str, object]:
    """Regression for P1 #7: basis preflight cap rejects OOM before capture & top_k_png chunks strictly within chunk_buf."""
    clear_incremental_cache()
    sc = _build_studio_scene("Wave7_MemCap", with_fixed_emitter=False)
    tmpdir = tempfile.mkdtemp(prefix="albedo_w7_memcap_")
    try:
        # 1. Explicit max_basis_mb cap must fail BEFORE _capture_lightgroup_basis is ever invoked.
        with mock.patch.object(_inc_mod, "_capture_lightgroup_basis", side_effect=AssertionError("Must not capture")):
            err_msg = ""
            try:
                render_relight_batch(
                    sc,
                    {
                        "res": [2048, 2048],
                        "basis_samples": 4,
                        "count": 4,
                        "vary_color": True,
                        "max_basis_mb": 64.0,
                        "device": "cpu",
                    },
                    session_id="w7_mc",
                    scene_revision=1,
                )
            except ValueError as exc:
                err_msg = str(exc)
            assert "Requested relight basis requires" in err_msg and "reduce res, lights, or vary_color" in err_msg, err_msg

            # 2. Hard cap cannot be bypassed with huge max_basis_mb on <=16 GB hosts.
            err_hard = ""
            try:
                render_relight_batch(
                    sc,
                    {
                        "res": [4096, 4096],
                        "basis_samples": 4,
                        "count": 4,
                        "vary_color": True,
                        "max_basis_mb": 99999.0,
                        "device": "cpu",
                    },
                    session_id="w7_mc",
                    scene_revision=1,
                )
            except ValueError as exc:
                err_hard = str(exc)
            assert "Requested relight basis requires" in err_hard, err_hard

        # 3. top_k_png with top_k > chunk_size must NEVER allocate out-of-budget batch buffer (out_buf=None).
        observed_recombine: list[tuple[int, bool, int]] = []
        orig_recombine = _inc_mod._recombine_chunk

        def _spy_recombine(w_chunk, *args, **kwargs):
            out_buf = kwargs.get("out_buf")
            observed_recombine.append(
                (int(w_chunk.shape[0]), out_buf is not None, int(out_buf.shape[0]) if out_buf is not None else -1)
            )
            return orig_recombine(w_chunk, *args, **kwargs)

        with mock.patch.object(_inc_mod, "_recombine_chunk", side_effect=_spy_recombine):
            r_topk = render_relight_batch(
                sc,
                {
                    "res": [96, 72],
                    "basis_samples": 4,
                    "count": 8,
                    "chunk_size": 2,
                    "top_k": 6,
                    "export_mode": "top_k_png",
                    "output_dir": os.path.join(tmpdir, "top6"),
                    "device": "cpu",
                },
                session_id="w7_mc",
                scene_revision=1,
            )
        assert len(r_topk["saved_files"]) == 6, r_topk
        assert r_topk["chunk_size"] == 2
        assert observed_recombine and all(has_buf and rows <= 2 for rows, has_buf, _ in observed_recombine), (
            f"Out-of-budget top_k_png allocation detected: {observed_recombine}"
        )
        return {"preflight_rejected": True, "hard_cap_rejected": True, "top_k_calls": len(observed_recombine)}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        clear_incremental_cache()
        _cleanup_scene(sc)


def test_geometry_digest_invalidates_inplace_replace() -> dict[str, object]:
    """Regression for P1 #9: in-place primitive replacement with identical topology invalidates caches."""
    clear_incremental_cache()
    sc = _build_studio_scene("Wave7_GeomDigest", with_fixed_emitter=False)
    try:
        box = sc.objects["Hero_Box"]
        orig_ptr = box.data.as_pointer()
        orig_counts = (len(box.data.vertices), len(box.data.polygons))

        # Prime both residual base cache and relight basis cache at scene_revision=1.
        r_base1 = render_residual_edit(
            sc,
            {"ops": [], "res": [96, 72], "base_samples": 4, "device": "cpu"},
            session_id="w7_gd",
            scene_revision=1,
        )
        assert r_base1["base_cache_hit"] is False
        r_rel1 = render_relight_batch(
            sc,
            {"res": [96, 72], "basis_samples": 4, "count": 4, "device": "cpu"},
            session_id="w7_gd",
            scene_revision=1,
        )
        assert r_rel1["basis_cache_hit"] is False

        # In-place replace with SAME (8, 6) cube topology and SAME mesh datablock pointer, different size!
        apply_ir(
            sc,
            ops=[
                {
                    "op": "create_primitive",
                    "mesh": "cube",
                    "name": "Hero_Box",
                    "size": 2.4,
                    "location": [-1.1, 0.0, 0.5],
                    "replace": True,
                }
            ],
        )
        assert box.data.as_pointer() == orig_ptr, "Expected in-place mesh replacement"
        assert (len(box.data.vertices), len(box.data.polygons)) == orig_counts

        # Even at the SAME scene_revision=1, both base-frame cache and relight basis cache MUST miss!
        r_base2 = render_residual_edit(
            sc,
            {"ops": [], "res": [96, 72], "base_samples": 4, "device": "cpu"},
            session_id="w7_gd",
            scene_revision=1,
        )
        assert r_base2["base_cache_hit"] is False, "Base cache hit stale geometry after in-place replace!"

        r_rel2 = render_relight_batch(
            sc,
            {"res": [96, 72], "basis_samples": 4, "count": 4, "device": "cpu"},
            session_id="w7_gd",
            scene_revision=1,
        )
        assert r_rel2["basis_cache_hit"] is False, "Relight cache hit stale geometry after in-place replace!"

        return {"base_invalidated": True, "relight_invalidated": True}
    finally:
        clear_incremental_cache()
        _cleanup_scene(sc)


def test_cached_zero_energy_light_recapture() -> dict[str, object]:
    """Regression for P1 #10: reactivating a light that was zero at basis capture forces basis recapture."""
    clear_incremental_cache()
    sc = _build_studio_scene("Wave7_ZeroLight", with_fixed_emitter=False)
    try:
        # 1. Zero out Key_Light, then capture a cached basis by editing Fill_Light.
        apply_ir(sc, ops=[{"op": "set_light", "object": "Key_Light", "energy": 0.0}])
        r1 = render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_light", "object": "Fill_Light", "energy": 60.0}],
                "res": [96, 72],
                "base_samples": 8,
                "apply_edit": True,
                "device": "cpu",
            },
            session_id="w7_zl",
            scene_revision=1,
        )
        assert r1["strategy"] == "exact_linear_relight" and r1["basis_cache_hit"] is False

        # 2. Reactivate Key_Light in scene, then perform a pure_light edit on Key_Light.
        apply_ir(sc, ops=[{"op": "set_light", "object": "Key_Light", "energy": 220.0}])
        r2 = render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_light", "object": "Key_Light", "energy": 140.0}],
                "res": [96, 72],
                "base_samples": 8,
                "apply_edit": False,
                "compare_ref": True,
                "ref_samples": 8,
                "device": "cpu",
            },
            session_id="w7_zl",
            scene_revision=2,
        )
        assert r2["strategy"] == "exact_linear_relight", r2
        assert r2["basis_cache_hit"] is False, f"Stale zero-energy basis was wrongly reused: {r2}"
        assert r2["basis_render_ms"] > 0.0
        assert r2["delta_mean_abs"] > 1e-3, f"Reactivated light produced zero delta: {r2}"
        assert r2["psnr_db"] > 18.0, f"Reactivated light missing vs reference: {r2}"

        # 3. Same check for zero RGB channel reactivation on Fill_Light.
        apply_ir(sc, ops=[{"op": "set_light", "object": "Fill_Light", "color": [1.0, 0.0, 0.0]}])
        r3 = render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_light", "object": "Rim_Light", "energy": 100.0}],
                "res": [96, 72],
                "base_samples": 8,
                "apply_edit": True,
                "use_cache": False,
                "device": "cpu",
            },
            session_id="w7_zl_ch",
            scene_revision=1,
        )
        assert r3["strategy"] == "exact_linear_relight"
        # Capture into cache with Fill_Light = pure red.
        r3_cached = render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_light", "object": "Rim_Light", "energy": 120.0}],
                "res": [96, 72],
                "base_samples": 8,
                "apply_edit": True,
                "device": "cpu",
            },
            session_id="w7_zl_ch",
            scene_revision=2,
        )
        assert r3_cached["basis_cache_hit"] is False
        # Restore green & blue channels on Fill_Light and edit Fill_Light -> must reject stale pure-red basis!
        apply_ir(sc, ops=[{"op": "set_light", "object": "Fill_Light", "color": [0.55, 0.75, 1.0]}])
        r4 = render_residual_edit(
            sc,
            {
                "ops": [{"op": "set_light", "object": "Fill_Light", "energy": 80.0}],
                "res": [96, 72],
                "base_samples": 8,
                "apply_edit": False,
                "device": "cpu",
            },
            session_id="w7_zl_ch",
            scene_revision=3,
        )
        assert r4["basis_cache_hit"] is False, f"Stale zero-channel basis wrongly reused: {r4}"

        return {"zero_energy_recaptured": True, "zero_channel_recaptured": True, "psnr_db": r2["psnr_db"]}
    finally:
        clear_incremental_cache()
        _cleanup_scene(sc)


def test_residual_cache_unclamped_and_samples_semantics() -> dict[str, object]:
    """Regressions for P1 #11 (unclamped cached residuals) & P1 #15 (independent samples param)."""
    clear_incremental_cache()
    sc = _build_studio_scene("Wave7_UnclampedSpp", with_fixed_emitter=False)
    tmpdir = tempfile.mkdtemp(prefix="albedo_w7_uncl_")
    try:
        # 1. Regression for P1 #11: cached _BaseFrameEntry must store RAW UNCLAMPED signed float32,
        # while output EXR/display is clamped at 0.0.
        out_exr = os.path.join(tmpdir, "clamped_out.exr")

        def _fake_render_exr(_scene, out_path, border_px=None, res_x=0, res_y=0):
            if border_px is not None:
                x0, y0, x1, y1 = border_px
                h, w = y1 - y0, x1 - x0
            else:
                h, w = 48, 64
            name = os.path.basename(out_path)
            if "base_frame" in name:
                val = 0.05
            elif "p_new" in name:
                val = 0.05
            elif "p_old" in name:
                val = 0.25  # delta = -0.20 -> est_unclamped = -0.15!
            else:
                val = 0.05
            return np.full((h, w, 3), val, dtype=np.float32), 1.0

        with mock.patch.object(_inc_mod, "_render_linear_exr", side_effect=_fake_render_exr):
            r_uncl = render_residual_edit(
                sc,
                {
                    "ops": [{"op": "set_transform", "object": "Hero_Box", "location": [-0.5, 0.0, 0.5]}],
                    "res": [64, 48],
                    "base_samples": 8,
                    "residual_samples": 4,
                    "bg_samples": 1,
                    "apply_edit": True,
                    "output_path": out_exr,
                    "device": "cpu",
                },
                session_id="w7_uncl",
                scene_revision=1,
            )
        assert r_uncl["neg_clamped_frac"] > 0.0, r_uncl
        cached_entries = [e for e in _CACHE._frames.values() if e.session_id == "w7_uncl" and e.chain_depth == 1]
        assert len(cached_entries) == 1, f"Expected chained cached frame, got {len(cached_entries)}"
        cached_min = float(cached_entries[0].linear_rgb.min())
        assert cached_min < -0.10, f"Cached residual frame was prematurely clamped! min={cached_min}"
        disk_out = _read_exr_rgb_f32(out_exr)
        assert float(disk_out.min()) >= 0.0, f"Output EXR was not clamped to >= 0: min={disk_out.min()}"

        # 2. Regression for P1 #15: CLI/MCP `samples` controls residual_samples independently of base_samples!
        with mock.patch.object(_inc_mod, "_render_linear_exr", side_effect=_fake_render_exr):
            s1 = render_residual_edit(
                sc,
                {"ops": [], "res": [64, 48], "samples": 6, "use_cache": False, "device": "cpu"},
                session_id="w7_spp",
                scene_revision=1,
            )
            assert s1["base_samples"] == 32 and s1["residual_samples"] == 6, s1

            s2 = render_residual_edit(
                sc,
                {"ops": [], "res": [64, 48], "base_samples": 16, "samples": 5, "use_cache": False, "device": "cpu"},
                session_id="w7_spp",
                scene_revision=1,
            )
            assert s2["base_samples"] == 16 and s2["residual_samples"] == 5, s2

            s3 = render_residual_edit(
                sc,
                {
                    "ops": [],
                    "res": [64, 48],
                    "base_samples": 16,
                    "residual_samples": 3,
                    "samples": 9,
                    "use_cache": False,
                    "device": "cpu",
                },
                session_id="w7_spp",
                scene_revision=1,
            )
            assert s3["base_samples"] == 16 and s3["residual_samples"] == 3, s3

        return {
            "cached_unclamped_min": round(cached_min, 4),
            "output_clamped_min": round(float(disk_out.min()), 4),
            "samples_semantics_ok": True,
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        clear_incremental_cache()
        _cleanup_scene(sc)


def main() -> None:
    report = {}
    t0 = time.perf_counter()
    report["agx_lut"] = test_agx_lut_matches_exact_ocio()
    report["relight_batch"] = test_relight_batch_additivity_cache_and_1024_throughput()
    report["residual_edit"] = test_residual_edit_routing_shadows_and_camera_cut()
    report["handlers"] = test_register_handlers_contract()
    report["preview_rollback"] = test_preview_delete_and_exception_rollback()
    report["memory_preflight"] = test_relight_memory_preflight_and_top_k_chunking()
    report["geometry_digest"] = test_geometry_digest_invalidates_inplace_replace()
    report["zero_light_recapture"] = test_cached_zero_energy_light_recapture()
    report["unclamped_and_samples"] = test_residual_cache_unclamped_and_samples_semantics()
    report["total_test_s"] = round(time.perf_counter() - t0, 3)
    print("WAVE7_INCREMENTAL_PASS " + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
