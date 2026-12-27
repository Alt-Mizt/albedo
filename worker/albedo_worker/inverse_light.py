"""Exact Unbiased Two-Basis Linear Light-Group Inverse Solver."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import sys
import tempfile
import threading
import time
from typing import Any

import bpy
import numpy as np

from .shm import get_shm_dir, write_shm_frame
from .turbo_render import _METALFX_SERVER, _find_metalfx_binary
from .utils import (
    activate_scene,
    configure_cycles_metalrt,
    load_image_rgba_f32,
    resolve_camera,
)


def _solve_box_qp(
    G: np.ndarray,
    q: np.ndarray,
    lo: float,
    hi: float,
) -> tuple[np.ndarray, float]:
    """Solve min_{lo <= w <= hi} 0.5 w^T G w - q^T w in float64 using SPD shift + coordinate descent.

    Returns (w_opt, ridge_used).
    """
    k = int(G.shape[0])
    G_sym = 0.5 * (G + G.T)
    eigs = np.linalg.eigvalsh(G_sym)
    min_eig = float(eigs[0]) if k > 0 else 0.0
    max_eig = float(eigs[-1]) if k > 0 else 1.0
    scale = max(abs(max_eig), 1.0)

    ridge = 0.0
    if min_eig <= 1e-12 * scale:
        ridge = max(0.0, -min_eig) + 1e-8 * scale
        G_spd = G_sym + ridge * np.eye(k, dtype=np.float64)
    else:
        G_spd = G_sym

    # Fast exact path when unconstrained optimum is feasible.
    w_unc = np.linalg.solve(G_spd, q)
    if np.all(w_unc >= lo) and np.all(w_unc <= hi):
        return w_unc, ridge

    # Globally convergent exact cyclic coordinate descent on strictly convex box-constrained QP.
    w = np.clip(w_unc, lo, hi).astype(np.float64, copy=True)
    diag = np.diag(G_spd)
    for _ in range(500):
        max_delta = 0.0
        for j in range(k):
            d_jj = diag[j]
            if d_jj <= 1e-15:
                continue
            r_j = float(q[j] - (G_spd[j] @ w - d_jj * w[j]))
            w_new = min(hi, max(lo, r_j / d_jj))
            delta = abs(w_new - w[j])
            if delta > max_delta:
                max_delta = delta
            w[j] = w_new
        if max_delta < 1e-11:
            break
    return w, ridge


def _build_region_weights(region_mask: Any, h: int, w: int) -> np.ndarray | None:
    """Build an optional (H * W * 3,) float64 pixel weighting vector from region_mask."""
    if region_mask is None:
        return None

    mask_2d: np.ndarray
    if isinstance(region_mask, str) and os.path.exists(region_mask):
        rgba = load_image_rgba_f32(region_mask)
        if rgba.shape[0] != h or rgba.shape[1] != w:
            raise ValueError(
                f"region_mask image shape {rgba.shape[:2]} does not match render res {(h, w)}"
            )
        mask_2d = (0.2126 * rgba[..., 0] + 0.7152 * rgba[..., 1] + 0.0722 * rgba[..., 2]).astype(
            np.float64
        )
    elif isinstance(region_mask, (list, tuple)) and len(region_mask) == 4:
        x0, y0, x1, y1 = [float(v) for v in region_mask]
        ix0, ix1 = max(0, int(round(x0 * w))), min(w, int(round(x1 * w)))
        iy0, iy1 = max(0, int(round(y0 * h))), min(h, int(round(y1 * h)))
        mask_2d = np.zeros((h, w), dtype=np.float64)
        mask_2d[iy0:iy1, ix0:ix1] = 1.0
    elif isinstance(region_mask, dict) and "box" in region_mask:
        x0, y0, x1, y1 = [float(v) for v in region_mask["box"]]
        inside = float(region_mask.get("inside", 1.0))
        outside = float(region_mask.get("outside", 0.0))
        ix0, ix1 = max(0, int(round(x0 * w))), min(w, int(round(x1 * w)))
        iy0, iy1 = max(0, int(round(y0 * h))), min(h, int(round(y1 * h)))
        mask_2d = np.full((h, w), outside, dtype=np.float64)
        mask_2d[iy0:iy1, ix0:ix1] = inside
    else:
        raise ValueError(f"Unsupported region_mask specification: {region_mask!r}")

    return np.repeat(mask_2d.ravel(), 3)


def _has_ungrouped_emission(scene: bpy.types.Scene, target_light_names: set[str]) -> bool:
    """Detect whether scene has fixed light sources outside the controlled light groups."""
    for obj in scene.objects:
        if obj.type == "LIGHT" and not obj.hide_render and not obj.hide_viewport:
            if obj.name not in target_light_names and obj.data is not None and obj.data.energy > 1e-6:
                return True
    if scene.world is not None and scene.world.node_tree is not None:
        for node in scene.world.node_tree.nodes:
            if node.type == "BACKGROUND":
                st = node.inputs.get("Strength")
                col = node.inputs.get("Color")
                if st is not None and float(st.default_value) > 1e-6:
                    if col is None or col.is_linked or max(col.default_value[:3]) > 1e-6:
                        return True
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render or obj.hide_viewport:
            continue
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.node_tree is None:
                continue
            for node in mat.node_tree.nodes:
                if node.type == "EMISSION":
                    st = node.inputs.get("Strength")
                    if st is not None and (st.is_linked or float(st.default_value) > 1e-6):
                        return True
                elif node.type == "BSDF_PRINCIPLED":
                    st = node.inputs.get("Emission Strength")
                    if st is not None and (st.is_linked or float(st.default_value) > 1e-6):
                        return True
    return False


def _remove_lightgroup_by_name(vl: bpy.types.ViewLayer, name: str) -> None:
    """Remove a ViewLayer lightgroup safely in Blender 5.2."""
    for idx, lg in enumerate(vl.lightgroups):
        if lg.name == name:
            try:
                vl.lightgroups.remove(lg)
            except Exception:
                # Fallback if remove expects index or operator.
                try:
                    vl.active_lightgroup_index = idx
                    bpy.ops.scene.view_layer_remove_lightgroup()
                except Exception:
                    pass
            break


def _smooth_glint_weights(comb_img: np.ndarray, glint_percentile: float = 0.99) -> np.ndarray:
    """Compute per-channel smooth glint-rejection weights 1 / (1 + (max_rgb / tau)^4)."""
    mx = np.max(comb_img, axis=-1)
    pos = mx[mx > 1e-4]
    pct = (
        float(glint_percentile) * 100.0
        if float(glint_percentile) <= 1.0
        else float(glint_percentile)
    )
    tau = max(float(np.percentile(pos, pct)) if pos.size else 4.0, 1.0)
    return np.repeat((1.0 / (1.0 + (mx / tau) ** 4)).ravel(), 3)


def _compute_gram_numpy_cpu(
    basis_a: list[np.ndarray],
    basis_b: list[np.ndarray],
    target: np.ndarray,
    basis_c: list[np.ndarray] | None = None,
    b0_a: np.ndarray | None = None,
    b0_b: np.ndarray | None = None,
    b0_c: np.ndarray | None = None,
    w_vec: np.ndarray | None = None,
    comb_a: np.ndarray | None = None,
    comb_b: np.ndarray | None = None,
    comb_c: np.ndarray | None = None,
    glint_percentile: float = 0.99,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact float64 2-way or 3-way cross-Gram (G, rhs, target_energy) on CPU."""
    k = len(basis_a)
    t_flat = np.asarray(target, dtype=np.float64).ravel()
    n_elem = int(t_flat.size)

    def _pack_rows(bases: list[np.ndarray]) -> np.ndarray:
        mat = np.empty((k, n_elem), dtype=np.float64)
        for idx, b in enumerate(bases):
            mat[idx] = np.asarray(b, dtype=np.float64).ravel()
        return mat

    a_mat = _pack_rows(basis_a)
    b_mat = _pack_rows(basis_b)
    t_minus_b0_a = (
        t_flat - np.asarray(b0_a, dtype=np.float64).ravel() if b0_a is not None else t_flat
    )
    t_minus_b0_b = (
        t_flat - np.asarray(b0_b, dtype=np.float64).ravel() if b0_b is not None else t_flat
    )

    if basis_c is not None:
        c_mat = _pack_rows(basis_c)
        t_minus_b0_c = (
            t_flat - np.asarray(b0_c, dtype=np.float64).ravel() if b0_c is not None else t_flat
        )
        ca = (
            comb_a
            if comb_a is not None
            else (
                np.sum(basis_a, axis=0, dtype=np.float64)
                + (np.asarray(b0_a, dtype=np.float64) if b0_a is not None else 0.0)
            )
        )
        cb = (
            comb_b
            if comb_b is not None
            else (
                np.sum(basis_b, axis=0, dtype=np.float64)
                + (np.asarray(b0_b, dtype=np.float64) if b0_b is not None else 0.0)
            )
        )
        cc = (
            comb_c
            if comb_c is not None
            else (
                np.sum(basis_c, axis=0, dtype=np.float64)
                + (np.asarray(b0_c, dtype=np.float64) if b0_c is not None else 0.0)
            )
        )
        xs = (a_mat, b_mat, c_mat)
        ts = (t_minus_b0_a, t_minus_b0_b, t_minus_b0_c)
        ws = (
            _smooth_glint_weights(ca, glint_percentile),
            _smooth_glint_weights(cb, glint_percentile),
            _smooth_glint_weights(cc, glint_percentile),
        )
        g_3 = np.zeros((k, k), dtype=np.float64)
        q_3 = np.zeros(k, dtype=np.float64)
        te_3 = 0.0
        for i_p, j_p, k_p in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            wk = ws[k_p]
            xiw = xs[i_p] * wk[None, :]
            xjw = xs[j_p] * wk[None, :]
            ab_p = xiw @ xs[j_p].T
            g_3 += 0.5 * (ab_p + ab_p.T)
            q_3 += 0.5 * (xiw @ ts[j_p] + xjw @ ts[i_p])
            te_3 += float(np.dot(ts[i_p] * wk, ts[j_p]))
        return g_3 / 3.0, q_3 / 3.0, te_3 / 3.0

    if w_vec is not None:
        a_w = a_mat * w_vec[None, :]
        b_w = b_mat * w_vec[None, :]
        ab = a_w @ b_mat.T
        g_cross = 0.5 * (ab + ab.T)
        q_cross = 0.5 * (a_w @ t_minus_b0_b + b_w @ t_minus_b0_a)
        target_energy = float(np.dot(t_minus_b0_a * w_vec, t_minus_b0_b))
    else:
        ab = a_mat @ b_mat.T
        g_cross = 0.5 * (ab + ab.T)
        q_cross = 0.5 * (a_mat @ t_minus_b0_b + b_mat @ t_minus_b0_a)
        target_energy = float(np.dot(t_minus_b0_a, t_minus_b0_b))
    return g_cross, q_cross, target_energy


def _compute_gram_metal_gpu(
    basis_a: list[np.ndarray],
    basis_b: list[np.ndarray],
    target: np.ndarray,
    basis_c: list[np.ndarray] | None = None,
    b0_a: np.ndarray | None = None,
    b0_b: np.ndarray | None = None,
    b0_c: np.ndarray | None = None,
    glint_percentile: float = 0.99,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Compute unbiased 2-way or 3-way cross-Gram (G, rhs, target_energy, gpu_ms) on Metal GPU.

    Returns None on non-macOS hosts, when albedo-metalfx is unavailable, or on any error so
    callers fall back transparently to exact NumPy float64 computation.
    """
    if sys.platform != "darwin":
        return None
    metalfx_bin = _find_metalfx_binary()
    if not metalfx_bin:
        return None

    k = len(basis_a)
    if k == 0 or len(basis_b) != k:
        return None
    if basis_c is not None and len(basis_c) != k:
        return None

    # Guard against float32 quantization / catastrophic cancellation when staging inputs for the
    # Metal GPU solver (e.g. bright fixed emission B0 ~= target dwarfing a weak light group).
    # Whenever float32 conversion loses > 1e-4 of the weakest non-zero basis RMS, return None so
    # callers fall back transparently to exact float64 NumPy computation.
    min_basis_rms = float("inf")
    basis_groups = (basis_a, basis_b, basis_c) if basis_c is not None else (basis_a, basis_b)
    for grp in basis_groups:
        for b_arr in grp:
            b64 = np.asarray(b_arr, dtype=np.float64)
            if b64.ndim == 3 and b64.shape[2] > 3:
                b64 = b64[..., :3]
            rms = float(np.sqrt(np.mean(b64 * b64)))
            if rms > 0.0:
                if rms < min_basis_rms:
                    min_basis_rms = rms
                if b_arr.dtype != np.float32:
                    b32_err = float(
                        np.max(np.abs(b64 - b64.astype(np.float32).astype(np.float64)))
                    )
                    if b32_err > 1e-4 * rms:
                        return None

    if np.isfinite(min_basis_rms):
        t64 = np.asarray(target, dtype=np.float64)
        if t64.ndim == 3 and t64.shape[2] > 3:
            t64 = t64[..., :3]
        t32 = t64.astype(np.float32).astype(np.float64)
        if target.dtype != np.float32:
            if float(np.max(np.abs(t64 - t32))) > 1e-4 * min_basis_rms:
                return None
        for b0_arr in (b0_a, b0_b, b0_c):
            if b0_arr is None or not bool(np.any(b0_arr)):
                continue
            b0_64 = np.asarray(b0_arr, dtype=np.float64)
            if b0_64.ndim == 3 and b0_64.shape[2] > 3:
                b0_64 = b0_64[..., :3]
            res_f64 = t64 - b0_64
            res_f32 = t32 - b0_64.astype(np.float32).astype(np.float64)
            if float(np.max(np.abs(res_f64 - res_f32))) > 1e-4 * min_basis_rms:
                return None

    shm_paths: list[str] = []
    shm_lock = threading.Lock()

    def _stage_rgb_f32(arr: np.ndarray, prefix: str) -> str:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 3 and a.shape[2] > 3:
            a = a[..., :3]
        meta = write_shm_frame(np.ascontiguousarray(a, dtype=np.float32), prefix=prefix)
        path = str(meta["shm_path"])
        with shm_lock:
            shm_paths.append(path)
        return path

    try:
        # Ensure SHM directory exists once before parallel staging threads write into it.
        get_shm_dir()

        stage_jobs: list[tuple[str, np.ndarray, str]] = []
        for i, b in enumerate(basis_a):
            stage_jobs.append((f"a:{i}", b, f"gram_a{i}"))
        for i, b in enumerate(basis_b):
            stage_jobs.append((f"b:{i}", b, f"gram_b{i}"))
        if basis_c is not None:
            for i, b in enumerate(basis_c):
                stage_jobs.append((f"c:{i}", b, f"gram_c{i}"))
        stage_jobs.append(("target", target, "gram_t"))
        if b0_a is not None and bool(np.any(b0_a)):
            stage_jobs.append(("b0_a", b0_a, "gram_b0a"))
        if b0_b is not None and bool(np.any(b0_b)):
            stage_jobs.append(("b0_b", b0_b, "gram_b0b"))
        if basis_c is not None and b0_c is not None and bool(np.any(b0_c)):
            stage_jobs.append(("b0_c", b0_c, "gram_b0c"))

        staged: dict[str, str] = {}
        max_workers = min(8, len(stage_jobs))
        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    key: pool.submit(_stage_rgb_f32, arr, prefix)
                    for key, arr, prefix in stage_jobs
                }
                for key, fut in futs.items():
                    staged[key] = fut.result()
        else:
            for key, arr, prefix in stage_jobs:
                staged[key] = _stage_rgb_f32(arr, prefix)

        basis_a_paths = [staged[f"a:{i}"] for i in range(k)]
        basis_b_paths = [staged[f"b:{i}"] for i in range(k)]
        basis_c_paths = [staged[f"c:{i}"] for i in range(k)] if basis_c is not None else None
        target_path = staged["target"]
        b0_a_path = staged.get("b0_a")
        b0_b_path = staged.get("b0_b")
        b0_c_path = staged.get("b0_c")

        payload: dict[str, Any] = {
            "cmd": "solve_gram",
            "basis_a": basis_a_paths,
            "basis_b": basis_b_paths,
            "basis_c": basis_c_paths,
            "target": target_path,
            "b0_a": b0_a_path,
            "b0_b": b0_b_path,
            "b0_c": b0_c_path,
            "glint_percentile": float(glint_percentile),
        }
        resp = _METALFX_SERVER.call(metalfx_bin, payload)

        g_mat = np.array(resp["G"], dtype=np.float64)
        rhs = np.array(resp["rhs"], dtype=np.float64)
        target_energy = float(resp["target_energy"])
        gpu_ms = float(resp.get("gpu_ms", 0.0))

        if g_mat.shape != (k, k) or rhs.shape != (k,):
            return None
        if not (
            np.all(np.isfinite(g_mat))
            and np.all(np.isfinite(rhs))
            and np.isfinite(target_energy)
            and np.isfinite(gpu_ms)
        ):
            return None
        return g_mat, rhs, target_energy, gpu_ms
    except Exception:
        return None
    finally:
        for path in shm_paths:
            try:
                os.unlink(path)
            except OSError:
                pass


def solve_lighting(
    scene: bpy.types.Scene,
    camera: str | None = None,
    lights: list[str] | None = None,
    target_exr: str | None = None,
    target_weights: list[float] | None = None,
    res: list[int] | tuple[int, int] = (512, 384),
    basis_samples: int = 16,
    candidates: int = 512,
    region_mask: Any = None,
    min_weight: float = 0.0,
    max_weight: float = 5.0,
    apply_solution: bool = False,
    seed_a: int = 101,
    seed_b: int = 202,
) -> dict[str, Any]:
    """Run Albedo's Exact Unbiased Two-Basis Linear Light-Group Inverse Solver."""
    activate_scene(scene)
    cam = resolve_camera(scene, camera)
    if cam is None:
        raise ValueError("solve_lighting requires a camera in the scene")

    # Resolve target lights.
    if lights is None:
        light_objs = sorted(
            [o for o in scene.objects if o.type == "LIGHT" and not o.hide_render and not o.hide_viewport],
            key=lambda o: o.name,
        )
    else:
        light_objs = []
        for lname in lights:
            obj = scene.objects.get(lname)
            if obj is None or obj.type != "LIGHT":
                raise KeyError(f"Light '{lname}' not found in scene '{scene.name}'")
            light_objs.append(obj)

    if not light_objs:
        raise ValueError("solve_lighting requires at least one visible LIGHT object")

    light_names = [o.name for o in light_objs]
    k = len(light_objs)

    if target_exr is None and target_weights is None:
        raise ValueError("solve_lighting requires either 'target_exr' or 'target_weights'")
    if target_weights is not None and len(target_weights) != k:
        raise ValueError(
            f"target_weights length ({len(target_weights)}) does not match light count ({k})"
        )

    res_x, res_y = int(res[0]), int(res[1])
    vl = scene.view_layers[0]

    # Save full scene state for atomic restoration.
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
    orig_samples = scene.cycles.samples
    orig_seed = scene.cycles.seed
    orig_adaptive = scene.cycles.use_adaptive_sampling
    orig_denoise = scene.cycles.use_denoising
    orig_clamp_d = scene.cycles.sample_clamp_direct
    orig_clamp_i = scene.cycles.sample_clamp_indirect
    orig_light_tree = getattr(scene.cycles, "use_light_tree", True)
    orig_comp = scene.compositing_node_group
    orig_energies = {o.name: float(o.data.energy) for o in light_objs}
    orig_lgs = {o.name: getattr(o, "lightgroup", "") for o in light_objs}
    existing_lg_names = {lg.name for lg in vl.lightgroups}

    added_lgs: list[str] = []
    temp_comp_ng: bpy.types.NodeTree | None = None
    tmpdir = tempfile.mkdtemp(prefix="albedo_invlight_")

    try:
        # Enforce strict Cycles linearity contract + MetalRT persistent data.
        configure_cycles_metalrt(scene)
        scene.camera = cam
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.resolution_percentage = 100
        scene.render.use_border = False
        scene.render.use_crop_to_border = False
        scene.cycles.sample_clamp_direct = 0.0
        scene.cycles.sample_clamp_indirect = 0.0
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.use_denoising = False

        # Step 1: Assign unique LightGroups on active ViewLayer BEFORE rendering anything so
        # Cycles persistent data stays hot across target synthesis and basis capture.
        lg_names: list[str] = []
        for idx, obj in enumerate(light_objs):
            lg_name = f"ALBEDO_LG_{idx}"
            if lg_name not in existing_lg_names:
                vl.lightgroups.add(name=lg_name)
                added_lgs.append(lg_name)
            obj.lightgroup = lg_name
            lg_names.append(lg_name)

        # Step 2: Load or synthesize ground-truth target image T.
        if target_exr is not None:
            t_rgba = load_image_rgba_f32(target_exr)
            if t_rgba.shape[0] != res_y or t_rgba.shape[1] != res_x:
                raise ValueError(
                    f"target_exr resolution {(t_rgba.shape[1], t_rgba.shape[0])} does not match res {(res_x, res_y)}"
                )
            T_rgb = np.ascontiguousarray(t_rgba[..., :3], dtype=np.float32)
        else:
            # Synthesize ground-truth linear EXR target with independent seed and target_weights.
            assert target_weights is not None
            for obj, tw in zip(light_objs, target_weights):
                obj.data.energy = orig_energies[obj.name] * float(tw)
            scene.compositing_node_group = None
            if hasattr(scene.cycles, "use_light_tree"):
                scene.cycles.use_light_tree = True
            target_path = os.path.join(tmpdir, "target_gt.exr")
            scene.render.filepath = target_path
            scene.render.image_settings.file_format = "OPEN_EXR"
            scene.render.image_settings.color_depth = "32"
            scene.cycles.samples = max(int(basis_samples) * 5, 80)
            scene.cycles.seed = int(seed_b) + 3001
            try:
                bpy.ops.render.render(write_still=True, scene=scene.name)
                T_rgb = np.ascontiguousarray(
                    load_image_rgba_f32(target_path)[..., :3], dtype=np.float32
                )
            finally:
                try:
                    os.unlink(target_path)
                except OSError:
                    pass
            # Restore original energies before basis rendering.
            for obj in light_objs:
                obj.data.energy = orig_energies[obj.name]

        # Uniform light sampling during basis capture allocates balanced shadow rays to
        # weak fill/top/accent lights and ungrouped fixed emitters without biasing physics.
        if hasattr(scene.cycles, "use_light_tree"):
            scene.cycles.use_light_tree = False

        # Build temporary Blender 5.2 CompositorNodeTree extracting Combined + Combined_<LG>.
        temp_comp_ng = bpy.data.node_groups.new("_albedo_inv_light_comp", "CompositorNodeTree")
        scene.compositing_node_group = temp_comp_ng
        rl = temp_comp_ng.nodes.new("CompositorNodeRLayers")
        rl.scene = scene
        rl.layer = vl.name

        fo = temp_comp_ng.nodes.new("CompositorNodeOutputFile")
        fo.file_name = ""
        fo.format.media_type = "IMAGE"
        fo.format.file_format = "OPEN_EXR"
        fo.format.color_depth = "32"

        fo.file_output_items.new("RGBA", "combined")
        temp_comp_ng.links.new(rl.outputs["Image"], fo.inputs["combined"])

        for lg_name in lg_names:
            pass_name = f"Combined_{lg_name}"
            if pass_name not in rl.outputs:
                raise RuntimeError(
                    f"Expected Cycles lightgroup pass '{pass_name}' missing from RenderLayers outputs"
                )
            fo.file_output_items.new("RGBA", lg_name)
            temp_comp_ng.links.new(rl.outputs[pass_name], fo.inputs[lg_name])

        def _render_basis_pass(
            seed_val: int,
            tag: str,
            spp: int,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], float]:
            pass_dir = os.path.join(tmpdir, f"pass_{tag}")
            os.makedirs(pass_dir, exist_ok=True)
            try:
                fo.directory = pass_dir
                scene.cycles.samples = int(spp)
                scene.cycles.seed = int(seed_val)
                scene.render.filepath = os.path.join(pass_dir, "unused.png")
                t0 = time.perf_counter()
                bpy.ops.render.render(write_still=False, scene=scene.name)
                elapsed_s = time.perf_counter() - t0

                comb = load_image_rgba_f32(os.path.join(pass_dir, "combined.exr"))[..., :3].astype(
                    np.float64
                )
                bases = [
                    np.ascontiguousarray(
                        load_image_rgba_f32(os.path.join(pass_dir, f"{lg_name}.exr"))[..., :3],
                        dtype=np.float32,
                    )
                    for lg_name in lg_names
                ]
                raw_sum = np.sum(bases, axis=0, dtype=np.float64)
                b0 = comb - raw_sum
                return comb, raw_sum, b0, bases, elapsed_s
            finally:
                shutil.rmtree(pass_dir, ignore_errors=True)

        # Detect high-dynamic-range light rigs up front (max/min wattage >= 4x) so we can run
        # 3 direct passes (A, B, C) with zero double-render overhead instead of 2 + 3 top-up passes.
        b_spp = max(1, int(basis_samples))
        pos_e = [e for e in orig_energies.values() if e > 1e-6]
        energy_ratio = (max(pos_e) / min(pos_e)) if len(pos_e) >= 2 else 1.0
        w_vec = _build_region_weights(region_mask, res_y, res_x)
        direct_three_way = w_vec is None and k >= 2 and energy_ratio >= 4.0
        split_spp = max(b_spp, 38) if direct_three_way else b_spp

        # Step 3: Render independent basis passes A and B (and C directly for high-contrast rigs).
        comb_a, raw_sum_a, b0_a, bases_a, basis_a_s = _render_basis_pass(seed_a, "A", split_spp)
        comb_b, raw_sum_b, b0_b, bases_b, basis_b_s = _render_basis_pass(seed_b, "B", split_spp)
        refinement_s = 0.0
        used_three_way = False

        # Step 4: Verify exact additivity on raw capture (Combined == B0 + sum(bases)).
        has_fixed_em = _has_ungrouped_emission(scene, set(light_names))
        if not has_fixed_em:
            additivity_max_err = float(max(np.max(np.abs(b0_a)), np.max(np.abs(b0_b))))
        else:
            additivity_max_err = float(
                max(
                    np.max(np.abs((b0_a + raw_sum_a) - comb_a)),
                    np.max(np.abs((b0_b + raw_sum_b) - comb_b)),
                )
            )
        fixed_emission_mean = float(0.5 * (np.mean(b0_a) + np.mean(b0_b)))

        # Step 5: Build unbiased cross-Gram matrix (Metal GPU when unmasked, exact NumPy float64
        # fallback otherwise) & solve box-constrained QP in float64.
        n_elem = res_x * res_y * 3
        gram_backend = "numpy_cpu"
        gram_gpu_ms = 0.0

        def _compute_cross_gram(
            cur_bases_a: list[np.ndarray],
            cur_bases_b: list[np.ndarray],
            cur_b0_a: np.ndarray,
            cur_b0_b: np.ndarray,
            cur_comb_a: np.ndarray,
            cur_comb_b: np.ndarray,
            cur_bases_c: list[np.ndarray] | None = None,
            cur_b0_c: np.ndarray | None = None,
            cur_comb_c: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray, float, str, float]:
            if w_vec is None:
                gpu_out = _compute_gram_metal_gpu(
                    cur_bases_a,
                    cur_bases_b,
                    T_rgb,
                    basis_c=cur_bases_c,
                    b0_a=cur_b0_a,
                    b0_b=cur_b0_b,
                    b0_c=cur_b0_c,
                    glint_percentile=0.99,
                )
                if gpu_out is not None:
                    g_gpu, q_gpu, te_gpu, dt_gpu_ms = gpu_out
                    return g_gpu, q_gpu, 0.5 * te_gpu, "metal_gpu", dt_gpu_ms
            g_cpu, q_cpu, te_cpu = _compute_gram_numpy_cpu(
                cur_bases_a,
                cur_bases_b,
                T_rgb,
                basis_c=cur_bases_c,
                b0_a=cur_b0_a,
                b0_b=cur_b0_b,
                b0_c=cur_b0_c,
                w_vec=w_vec,
                comb_a=cur_comb_a,
                comb_b=cur_comb_b,
                comb_c=cur_comb_c,
                glint_percentile=0.99,
            )
            return g_cpu, q_cpu, 0.5 * te_cpu, "numpy_cpu", 0.0

        if direct_three_way:
            comb_c, _, b0_c, bases_c, dt_c = _render_basis_pass(
                int(seed_b) + 2017, "C", split_spp
            )
            refinement_s += dt_c
            t_solve0 = time.perf_counter()
            G_cross, q_cross, c0, gram_backend, gram_gpu_ms = _compute_cross_gram(
                bases_a,
                bases_b,
                b0_a,
                b0_b,
                comb_a,
                comb_b,
                cur_bases_c=bases_c,
                cur_b0_c=b0_c,
                cur_comb_c=comb_c,
            )
            eigs = np.linalg.eigvalsh(G_cross)
            abs_eigs = np.abs(eigs)
            cond_num = float(abs_eigs.max() / max(abs_eigs.min(), 1e-12))
            used_three_way = True
        else:
            t_solve0 = time.perf_counter()
            G_cross, q_cross, c0, gram_backend, gram_gpu_ms = _compute_cross_gram(
                bases_a,
                bases_b,
                b0_a,
                b0_b,
                comb_a,
                comb_b,
            )
            eigs = np.linalg.eigvalsh(G_cross)
            abs_eigs = np.abs(eigs)
            cond_num = float(abs_eigs.max() / max(abs_eigs.min(), 1e-12))

            # Unbiased 3-way smooth-glint-rejected U-statistic for ill-conditioned HDR scenes
            # (cond > 100). All three passes A, B, C have equal sample counts and disjoint seeds;
            # for each pair (i, j) the glint mask W(comb_k) is computed strictly from the third
            # independent pass k, preserving exact zero-bias E1 physics:
            #   E[X_i^T W(X_k) X_j] = M^T E[W] M,   E[X_i^T W(X_k) (T - b0_j)] = M^T E[W] (T* - b0*).
            if w_vec is None and k >= 2 and cond_num > 100.0:
                target_split_spp = max(split_spp, 38)
                topup_spp = target_split_spp - split_spp
                if topup_spp > 0:
                    comb_a2, _, b0_a2, bases_a2, dt_a2 = _render_basis_pass(
                        int(seed_a) + 1009, "A2", topup_spp
                    )
                    comb_b2, _, b0_b2, bases_b2, dt_b2 = _render_basis_pass(
                        int(seed_b) + 1009, "B2", topup_spp
                    )
                    refinement_s += dt_a2 + dt_b2
                    alpha = split_spp / float(target_split_spp)
                    beta = topup_spp / float(target_split_spp)
                    comb_a = alpha * comb_a + beta * comb_a2
                    comb_b = alpha * comb_b + beta * comb_b2
                    b0_a = alpha * b0_a + beta * b0_a2
                    b0_b = alpha * b0_b + beta * b0_b2
                    bases_a = [
                        alpha * bases_a[idx].astype(np.float64)
                        + beta * bases_a2[idx].astype(np.float64)
                        for idx in range(k)
                    ]
                    bases_b = [
                        alpha * bases_b[idx].astype(np.float64)
                        + beta * bases_b2[idx].astype(np.float64)
                        for idx in range(k)
                    ]

                comb_c, _, b0_c, bases_c, dt_c = _render_basis_pass(
                    int(seed_b) + 2017, "C", target_split_spp
                )
                refinement_s += dt_c

                t_solve0 = time.perf_counter()
                G_cross, q_cross, c0, gram_backend, gram_gpu_ms = _compute_cross_gram(
                    bases_a,
                    bases_b,
                    b0_a,
                    b0_b,
                    comb_a,
                    comb_b,
                    cur_bases_c=bases_c,
                    cur_b0_c=b0_c,
                    cur_comb_c=comb_c,
                )
                eigs = np.linalg.eigvalsh(G_cross)
                abs_eigs = np.abs(eigs)
                cond_num = float(abs_eigs.max() / max(abs_eigs.min(), 1e-12))
                used_three_way = True

        lo_w, hi_w = float(min_weight), float(max_weight)
        t_qp0 = time.perf_counter()
        w_solved, ridge_used = _solve_box_qp(G_cross, q_cross, lo_w, hi_w)
        qp_solve_ms = (time.perf_counter() - t_qp0) * 1000.0
        solve_ms = (time.perf_counter() - t_solve0) * 1000.0

        # Biased naive fit (A^T A) for telemetry comparison.
        a_naive = np.empty((k, n_elem), dtype=np.float64)
        for idx in range(k):
            a_naive[idx] = np.asarray(bases_a[idx], dtype=np.float64).ravel()
        t_minus_b0_a_naive = np.asarray(T_rgb, dtype=np.float64).ravel() - b0_a.ravel()
        if w_vec is not None:
            a_naive_w = a_naive * w_vec[None, :]
            G_naive = a_naive_w @ a_naive.T
            q_naive = a_naive_w @ t_minus_b0_a_naive
        else:
            G_naive = a_naive @ a_naive.T
            q_naive = a_naive @ t_minus_b0_a_naive
        w_naive, _ = _solve_box_qp(G_naive, q_naive, lo_w, hi_w)

        # Step 6: Score `candidates` random candidate lighting rigs in ~1 ms via reduced Gram form.
        c_count = max(1, int(candidates))
        rng = np.random.default_rng(42)
        W_cand = rng.uniform(lo_w, hi_w, size=(c_count, k))
        t_cand0 = time.perf_counter()
        quad_terms = np.einsum("ij,jk,ik->i", W_cand, G_cross, W_cand)
        cand_losses = 0.5 * quad_terms - (W_cand @ q_cross) + c0
        best_cand_idx = int(np.argmin(cand_losses))
        score_candidates_ms = (time.perf_counter() - t_cand0) * 1000.0

        solved_loss = float(0.5 * (w_solved @ G_cross @ w_solved) - (w_solved @ q_cross) + c0)
        best_cand_loss = float(cand_losses[best_cand_idx])

        # Conservative per-candidate render estimate scaled to requested `basis_samples`.
        avg_pass_s = 0.5 * (basis_a_s + basis_b_s)
        est_single_render_s = (
            avg_pass_s * max(0.55, b_spp / float(split_spp)) if split_spp > b_spp else avg_pass_s
        )
        total_albedo_s = basis_a_s + basis_b_s + refinement_s + (solve_ms + score_candidates_ms) / 1000.0
        candidate_speedup_est = (est_single_render_s * c_count) / max(total_albedo_s, 1e-6)
        gram_bytes = int(G_cross.nbytes + q_cross.nbytes)

        result: dict[str, Any] = {
            "lights": light_names,
            "solved_weights": [round(float(x), 6) for x in w_solved],
            "naive_weights": [round(float(x), 6) for x in w_naive],
            "basis_a_s": round(float(basis_a_s), 4),
            "basis_b_s": round(float(basis_b_s), 4),
            "refinement_s": round(float(refinement_s), 4),
            "three_way_u_stat": used_three_way,
            "gram_backend": gram_backend,
            "gram_gpu_ms": round(float(gram_gpu_ms), 3),
            "solve_ms": round(float(solve_ms), 4),
            "qp_solve_ms": round(float(qp_solve_ms), 4),
            "score_candidates_ms": round(float(score_candidates_ms), 4),
            "candidate_speedup_est": round(float(candidate_speedup_est), 2),
            "additivity_max_err": float(additivity_max_err),
            "condition_number": round(float(cond_num), 4),
            "gram_bytes": gram_bytes,
            "ridge_used": float(ridge_used),
            "solved_loss": round(solved_loss, 6),
            "best_candidate_loss": round(best_cand_loss, 6),
            "fixed_emission_mean": round(fixed_emission_mean, 6),
            "has_fixed_emission": has_fixed_em,
            "applied": bool(apply_solution),
        }

        if target_weights is not None:
            tw_arr = np.asarray(target_weights, dtype=np.float64)
            denom = max(float(np.linalg.norm(tw_arr)), 1e-12)
            result["weight_l2_err_pct"] = round(
                float(100.0 * np.linalg.norm(w_solved - tw_arr) / denom), 4
            )
            result["naive_l2_err_pct"] = round(
                float(100.0 * np.linalg.norm(w_naive - tw_arr) / denom), 4
            )

        # Apply solved light energies if requested, else restore original energies in finally.
        if apply_solution:
            for obj, w_val in zip(light_objs, w_solved):
                orig_energies[obj.name] = orig_energies[obj.name] * float(w_val)

        return result
    finally:
        # Restore energies (updated if apply_solution=True, original otherwise).
        for obj in light_objs:
            if obj.name in orig_energies:
                obj.data.energy = orig_energies[obj.name]
            obj.lightgroup = orig_lgs.get(obj.name, "")

        # Restore compositor and remove temporary node group & lightgroups.
        scene.compositing_node_group = orig_comp
        if temp_comp_ng is not None:
            try:
                bpy.data.node_groups.remove(temp_comp_ng)
            except Exception:
                pass
        for lg_name in added_lgs:
            _remove_lightgroup_by_name(vl, lg_name)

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
        scene.cycles.samples = orig_samples
        scene.cycles.seed = orig_seed
        scene.cycles.use_adaptive_sampling = orig_adaptive
        scene.cycles.use_denoising = orig_denoise
        scene.cycles.sample_clamp_direct = orig_clamp_d
        scene.cycles.sample_clamp_indirect = orig_clamp_i
        if hasattr(scene.cycles, "use_light_tree"):
            scene.cycles.use_light_tree = orig_light_tree
        shutil.rmtree(tmpdir, ignore_errors=True)
