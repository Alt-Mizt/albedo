"""Zero-LLM-turn inner-loop scene optimizer combining oracle hints, pattern search, and Nelder-Mead."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import bpy
import numpy as np

from .branch import BranchStore
from .oracles import verify_scene
from .utils import (
    activate_scene,
    compute_object_world_aabb,
    get_gn_input,
    set_gn_input,
)

_DEFAULT_CHECKS = ["geometry", "visibility", "grounding", "framing", "materials"]
_AXIS_MAP = {"x": 0, "y": 1, "z": 2}
_SPATIAL_METRICS = frozenset({"height", "width", "depth", "min_z", "max_z", "center_x", "center_y", "center_z"})


@dataclass
class _ParamSpec:
    object_name: str
    kind: str
    attr: str
    axis: int | None
    label: str
    lo: float
    hi: float
    getter: Callable[[], float]
    setter: Callable[[float], None]


def _resolve_param_spec(
    scene: bpy.types.Scene,
    param: dict[str, Any],
    default_object: str | None = None,
) -> _ParamSpec:
    obj_name = str(param.get("object") or default_object or "").strip()
    if not obj_name:
        raise ValueError("Each optimize_until param requires 'object' (or top-level 'object')")
    obj = scene.objects.get(obj_name)
    if obj is None:
        raise KeyError(f"Object '{obj_name}' not found in scene '{scene.name}'")

    kind = str(param.get("kind", "transform")).lower()
    target = str(param["target"])
    lo = float(param.get("min", -1e4))
    hi = float(param.get("max", 1e4))
    if hi < lo:
        lo, hi = hi, lo

    if kind == "modifier_input":
        mod = None
        sock_key = target
        for sep in (".", ":"):
            if sep in target:
                mod_name, sock_key = target.split(sep, 1)
                mod = obj.modifiers.get(mod_name)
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
            raise KeyError(f"Modifier input '{target}' not found on object '{obj.name}'")

        def _get() -> float:
            return float(get_gn_input(mod, sock_key))

        def _set(val: float) -> None:
            set_gn_input(obj, mod, sock_key, float(val))

        return _ParamSpec(
            object_name=obj.name,
            kind="modifier_input",
            attr=f"{mod.name}.{sock_key}",
            axis=None,
            label=f"{obj.name}.{mod.name}.{sock_key}",
            lo=lo,
            hi=hi,
            getter=_get,
            setter=_set,
        )

    if kind == "transform":
        low = target.lower()
        if low in ("scale", "scale_uniform"):

            def _get() -> float:
                return float((obj.scale[0] + obj.scale[1] + obj.scale[2]) / 3.0)

            def _set(val: float) -> None:
                v = float(val)
                obj.scale = (v, v, v)
                obj.update_tag()

            return _ParamSpec(
                object_name=obj.name,
                kind="transform",
                attr="scale_uniform",
                axis=None,
                label=f"{obj.name}.scale_uniform",
                lo=lo,
                hi=hi,
                getter=_get,
                setter=_set,
            )

        if "." not in low:
            raise ValueError(f"Transform target must specify axis (e.g. 'location.z'): {target}")
        prop, axis_name = low.split(".", 1)
        if axis_name not in _AXIS_MAP:
            raise ValueError(f"Unsupported transform axis '{axis_name}' in '{target}'")
        ax = _AXIS_MAP[axis_name]

        if prop in ("location", "loc"):
            attr = "location"
        elif prop in ("rotation", "rotation_euler", "rot"):
            attr = "rotation_euler"
        elif prop in ("scale", "scl"):
            attr = "scale"
        else:
            raise ValueError(f"Unsupported transform property '{prop}' in '{target}'")

        def _get() -> float:
            return float(getattr(obj, attr)[ax])

        def _set(val: float) -> None:
            vec = list(getattr(obj, attr))
            vec[ax] = float(val)
            setattr(obj, attr, tuple(vec))
            obj.update_tag()

        return _ParamSpec(
            object_name=obj.name,
            kind="transform",
            attr=attr,
            axis=ax,
            label=f"{obj.name}.{attr}.{axis_name}",
            lo=lo,
            hi=hi,
            getter=_get,
            setter=_set,
        )

    raise ValueError(f"Unsupported optimize_until parameter kind: '{kind}'")


def _auto_infer_params_from_verify(
    scene: bpy.types.Scene,
    report: dict[str, Any],
) -> list[dict[str, Any]]:
    """Derive sensible transform bounds from oracle issues when caller omits `params`."""
    inferred: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add(obj_name: str, axis_target: str, cur_val: float, pad: float) -> None:
        key = (obj_name, axis_target)
        if key in seen:
            return
        seen.add(key)
        inferred.append(
            {
                "object": obj_name,
                "kind": "transform",
                "target": axis_target,
                "min": cur_val - pad,
                "max": cur_val + pad,
            }
        )

    for issue in report.get("issues", []):
        code = issue.get("code")
        obj_name = issue.get("object")
        obj = scene.objects.get(str(obj_name)) if obj_name else None
        if obj is None:
            continue
        if code in ("BURIED_OBJECT", "INTERPENETRATION"):
            for ax_idx, ax_name in enumerate(("x", "y", "z")):
                _add(obj.name, f"location.{ax_name}", float(obj.location[ax_idx]), 3.0)
        elif code in ("FLOATING_OBJECT", "SUNK_OBJECT"):
            _add(obj.name, "location.z", float(obj.location[2]), 3.0)
    return inferred


def _compute_composite_loss(
    scene: bpy.types.Scene,
    report: dict[str, Any],
    targets: list[dict[str, Any]],
    default_object: str | None,
) -> tuple[float, float, float, float, int]:
    """Return (total_loss, target_loss, grounding_excess, framing_overshoot, overlap_count)."""
    summary = report.get("summary") or {}
    errors = int(summary.get("errors", 0))
    warnings = int(summary.get("warnings", 0))
    loss = 10.0 * errors + 1.0 * warnings

    # Visibility continuous hill: penalize occluded_fraction smoothly.
    vis = report.get("visibility")
    if isinstance(vis, dict):
        for entry in (vis.get("objects") or {}).values():
            occ = float(entry.get("occluded_fraction", 0.0))
            if occ > 0.0:
                loss += 5.0 * occ

    # Grounding continuous hill: penalize unsupported |gap_m| > 0.005 m.
    grounding_excess = 0.0
    gnd = report.get("grounding")
    if isinstance(gnd, dict):
        for entry in (gnd.get("objects") or {}).values():
            if entry.get("supported", False) and entry.get("status") == "supported":
                continue
            gap = abs(float(entry.get("gap_m", 0.0)))
            if gap > 0.005:
                loss += 4.0 * gap
                if gap > grounding_excess:
                    grounding_excess = gap

    # Geometry overlap penalty.
    overlap_count = 0
    geom = report.get("geometry")
    if isinstance(geom, dict):
        overlaps = geom.get("interpenetrations") or []
        overlap_count = len(overlaps)
        if overlap_count > 0:
            loss += 5.0 * overlap_count

    # Framing continuous overshoot outside [0.02, 0.98] NDC.
    framing_overshoot = 0.0
    frame = report.get("framing")
    if isinstance(frame, dict) and frame.get("x_min") is not None:
        x_min = float(frame["x_min"])
        x_max = float(frame["x_max"])
        y_min = float(frame["y_min"])
        y_max = float(frame["y_max"])
        d_min = frame.get("depth_min")
        if x_min < 0.02:
            framing_overshoot += 0.02 - x_min
        if x_max > 0.98:
            framing_overshoot += x_max - 0.98
        if y_min < 0.02:
            framing_overshoot += 0.02 - y_min
        if y_max > 0.98:
            framing_overshoot += y_max - 0.98
        if d_min is not None and float(d_min) <= 0.0:
            framing_overshoot += 0.05 - float(d_min)
        if framing_overshoot > 0.0:
            loss += 5.0 * framing_overshoot

    # Optional explicit metric targets.
    target_loss = 0.0
    if targets:
        depsgraph: bpy.types.Depsgraph | None = None
        aabb_cache: dict[str, tuple[list[float], list[float]]] = {}

        for tgt in targets:
            metric = str(tgt["metric"]).lower()
            expected = float(tgt["value"])
            weight = float(tgt.get("weight", 1.0))
            obj_name = str(tgt.get("object") or default_object or "")

            if metric == "occluded_fraction":
                measured = float(
                    ((vis or {}).get("objects") or {}).get(obj_name, {}).get("occluded_fraction", 0.0)
                )
            elif metric == "camera_occluded_fraction":
                measured = float(
                    ((vis or {}).get("objects") or {}).get(obj_name, {}).get("camera_occluded_fraction", 0.0)
                )
            elif metric == "gap_m":
                measured = float(
                    ((gnd or {}).get("objects") or {}).get(obj_name, {}).get("gap_m", 0.0)
                )
            elif metric == "framing_clipped":
                measured = float(len((frame or {}).get("clipped_edges") or []))
            elif metric in _SPATIAL_METRICS:
                obj = scene.objects.get(obj_name)
                if obj is None:
                    raise KeyError(f"Target object '{obj_name}' not found in scene '{scene.name}'")
                if obj_name not in aabb_cache:
                    if depsgraph is None:
                        depsgraph = activate_scene(scene)
                    aabb_cache[obj_name] = compute_object_world_aabb(obj, depsgraph)
                lo, hi = aabb_cache[obj_name]
                if metric == "width":
                    measured = hi[0] - lo[0]
                elif metric == "depth":
                    measured = hi[1] - lo[1]
                elif metric == "height":
                    measured = hi[2] - lo[2]
                elif metric == "min_z":
                    measured = lo[2]
                elif metric == "max_z":
                    measured = hi[2]
                elif metric == "center_x":
                    measured = 0.5 * (lo[0] + hi[0])
                elif metric == "center_y":
                    measured = 0.5 * (lo[1] + hi[1])
                else:
                    measured = 0.5 * (lo[2] + hi[2])
            else:
                raise ValueError(f"Unsupported optimize_until target metric: '{metric}'")

            diff = measured - expected
            target_loss += weight * diff * diff

        loss += target_loss

    return loss, target_loss, grounding_excess, framing_overshoot, overlap_count


def _build_oracle_hint_candidates(
    scene: bpy.types.Scene,
    report: dict[str, Any],
    specs: list[_ParamSpec],
    cur_x: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
) -> list[np.ndarray]:
    """Translate verify_scene fix_hints (escape_vector, delta_z, interpenetration) into jump candidates."""
    # Map (object_name, axis) -> param index for location transforms.
    loc_idx: dict[tuple[str, int], int] = {}
    for idx, sp in enumerate(specs):
        if sp.kind == "transform" and sp.attr == "location" and sp.axis is not None:
            loc_idx[(sp.object_name, sp.axis)] = idx

    if not loc_idx:
        return []

    dx_escape = np.zeros_like(cur_x)
    dx_ground = np.zeros_like(cur_x)
    has_escape = False
    has_ground = False
    moved_buried: set[str] = set()

    # 1. Buried object escape_vector hints.
    vis = report.get("visibility") or {}
    for b_entry in vis.get("buried") or []:
        obj_name = b_entry.get("object")
        esc = b_entry.get("escape_vector")
        if not obj_name or not isinstance(esc, (list, tuple)) or len(esc) != 3:
            continue
        applied_norm = 0.0
        tunable_axes = [ax for ax in range(3) if (obj_name, ax) in loc_idx]
        if not tunable_axes:
            continue
        for ax in tunable_axes:
            delta = float(esc[ax])
            dx_escape[loc_idx[(obj_name, ax)]] += delta
            applied_norm += delta * delta
        if math.sqrt(applied_norm) < 1e-3:
            # Escape vector was orthogonal to tunable axes; probe outward along first tunable axis.
            mag = max(0.25, math.sqrt(sum(float(v) * float(v) for v in esc)))
            dx_escape[loc_idx[(obj_name, tunable_axes[0])]] += mag
        moved_buried.add(obj_name)
        has_escape = True

    # 2. Grounding delta_z hints (exact snap for floating, sunk, or >5mm unsupported gaps).
    gnd = report.get("grounding") or {}
    gnd_objects = gnd.get("objects") or {}
    for obj_name, g_entry in gnd_objects.items():
        if (obj_name, 2) not in loc_idx:
            continue
        if g_entry.get("supported", False) and g_entry.get("status") == "supported":
            continue
        gap = abs(float(g_entry.get("gap_m", 0.0)))
        dz = g_entry.get("delta_z")
        if dz is not None and (gap > 0.005 or g_entry.get("status") in ("floating", "sunk")):
            dx_ground[loc_idx[(obj_name, 2)]] = float(dz)
            has_ground = True

    # 3. Interpenetration separation hints (only when object has no burial shift yet).
    geom = report.get("geometry") or {}
    for ov in geom.get("interpenetrations") or []:
        centroid = ov.get("centroid")
        depth = float(ov.get("est_depth_m", 0.05))
        if not isinstance(centroid, (list, tuple)) or len(centroid) != 3:
            continue
        c_vec = np.asarray([float(v) for v in centroid], dtype=np.float64)
        for key in ("object_a", "object_b"):
            obj_name = ov.get(key)
            if not obj_name or obj_name in moved_buried:
                continue
            tunable_axes = [ax for ax in range(3) if (obj_name, ax) in loc_idx]
            if not tunable_axes:
                continue
            obj = scene.objects.get(obj_name)
            if obj is None:
                continue
            away = np.asarray(list(obj.location), dtype=np.float64) - c_vec
            norm = float(np.linalg.norm(away))
            if norm < 1e-5:
                away = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                away = away / norm
            push = max(depth + 0.05, 0.15)
            for ax in tunable_axes:
                dx_escape[loc_idx[(obj_name, ax)]] += float(away[ax]) * push
            has_escape = True
            break

    if not has_escape and not has_ground:
        return []

    candidates: list[np.ndarray] = []

    def _push_unique(vec: np.ndarray) -> None:
        clipped = np.clip(vec, lows, highs)
        if np.linalg.norm(clipped - cur_x) > 1e-9 and all(
            np.linalg.norm(clipped - prev) > 1e-6 for prev in candidates
        ):
            candidates.append(clipped)

    if has_escape and has_ground:
        # Candidate 1: Escape in XY + exact grounding in Z for all objects simultaneously.
        dx_combo = dx_escape.copy()
        for obj_name, g_entry in gnd_objects.items():
            if (obj_name, 2) in loc_idx and abs(dx_ground[loc_idx[(obj_name, 2)]]) > 1e-9:
                dx_combo[loc_idx[(obj_name, 2)]] = dx_ground[loc_idx[(obj_name, 2)]]
        _push_unique(cur_x + dx_combo)

    # Candidate 2: Full 3D escape vector + grounding on non-buried objects.
    dx_full = dx_escape.copy()
    for (obj_name, ax), idx in loc_idx.items():
        if ax == 2 and obj_name not in moved_buried and abs(dx_ground[idx]) > 1e-9:
            dx_full[idx] = dx_ground[idx]
    _push_unique(cur_x + dx_full)

    # Candidate 3: Scaled escape alternatives (never distorting exact grounding delta_z).
    if has_escape:
        for scale in (1.15, 0.92):
            dx_s = scale * dx_escape
            for (obj_name, ax), idx in loc_idx.items():
                if ax == 2 and obj_name not in moved_buried and abs(dx_ground[idx]) > 1e-9:
                    dx_s[idx] = dx_ground[idx]
            _push_unique(cur_x + dx_s)

    return candidates


def optimize_until(
    scene: bpy.types.Scene,
    branch_store: BranchStore,
    camera: str | None = None,
    ground_z: float = 0.0,
    max_evals: int = 48,
    time_budget_ms: float = 500.0,
    checks: list[str] | None = None,
    targets: list[dict[str, Any]] | None = None,
    params: list[dict[str, Any]] | None = None,
    stop_loss: float = 1e-4,
    default_object: str | None = None,
    rollback_on_fail: bool = False,
) -> dict[str, Any]:
    """Autonomously optimize scene parameters in-process until oracles and targets converge."""
    t0 = time.perf_counter()
    activate_scene(scene)

    target_list = list(targets or [])
    active_checks = list(checks) if checks is not None else list(_DEFAULT_CHECKS)
    # Ensure checks required by explicit targets are active.
    for tgt in target_list:
        m = str(tgt.get("metric", "")).lower()
        if m in ("occluded_fraction", "camera_occluded_fraction") and "visibility" not in active_checks:
            active_checks.append("visibility")
        elif m == "gap_m" and "grounding" not in active_checks:
            active_checks.append("grounding")
        elif m == "framing_clipped" and "framing" not in active_checks:
            active_checks.append("framing")

    max_evals_i = max(1, int(max_evals))
    budget_ms = max(1.0, float(time_budget_ms))
    stop_tol = max(0.0, float(stop_loss))

    # 1. Snapshot initial state for safe rollback.
    snap = branch_store.snapshot(scene, label="_opt_init")
    init_commit_id = snap["commit_id"]

    # Resolve parameters (or infer automatically from initial verify if none given).
    raw_params = list(params or [])
    pre_report: dict[str, Any] | None = None
    if not raw_params:
        pre_report = verify_scene(
            scene,
            camera=camera,
            checks=active_checks,
            ground_z=float(ground_z),
            radiance_probe=False,
        )
        raw_params = _auto_infer_params_from_verify(scene, pre_report)

    if not raw_params:
        report = pre_report or verify_scene(
            scene,
            camera=camera,
            checks=active_checks,
            ground_z=float(ground_z),
            radiance_probe=False,
        )
        loss, target_loss, gnd_exc, frm_over, ov_cnt = _compute_composite_loss(
            scene, report, target_list, default_object
        )
        passed = bool(report["passed"])
        warnings = int((report.get("summary") or {}).get("warnings", 0))
        converged = passed and warnings == 0 and ov_cnt == 0 and gnd_exc <= 0.005 and frm_over <= 1e-4 and (
            (target_loss <= stop_tol) if target_list else True
        )
        return {
            "converged": converged,
            "verify_passed": passed,
            "initial_loss": round(loss, 6),
            "final_loss": round(loss, 6),
            "evaluations": 1,
            "best_params": {},
            "verify_summary": report["summary"],
            "verify_issues": report["issues"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    specs = [_resolve_param_spec(scene, p, default_object=default_object) for p in raw_params]
    dim = len(specs)
    lows = np.asarray([s.lo for s in specs], dtype=np.float64)
    highs = np.asarray([s.hi for s in specs], dtype=np.float64)
    spans = np.maximum(highs - lows, 1e-6)
    labels = [s.label for s in specs]

    x0 = np.asarray([s.getter() for s in specs], dtype=np.float64)
    x0_clamped = np.clip(x0, lows, highs)

    eval_count = 0
    best_x = x0_clamped.copy()
    best_loss = float("inf")
    best_report: dict[str, Any] | None = None
    best_converged = False

    def _has_budget() -> bool:
        if eval_count >= max_evals_i:
            return False
        if eval_count > 0 and ((time.perf_counter() - t0) * 1000.0) >= budget_ms:
            return False
        return True

    def _apply_x(x_vec: np.ndarray) -> None:
        for sp, val in zip(specs, x_vec):
            sp.setter(float(val))

    def _is_converged(
        report: dict[str, Any],
        loss: float,
        target_loss: float,
        gnd_exc: float,
        frm_over: float,
        ov_cnt: int,
    ) -> bool:
        if not bool(report.get("passed", False)):
            return False
        if loss <= stop_tol:
            return True
        warnings = int((report.get("summary") or {}).get("warnings", 0))
        if warnings > 0 or ov_cnt > 0 or gnd_exc > 0.005 or frm_over > 1e-4:
            return False
        if target_list:
            return target_loss <= stop_tol
        # Pure oracle-repair mode: all errors, warnings, grounding, overlaps, and framing are clean.
        return True

    def _evaluate(x_vec: np.ndarray, reuse_report: dict[str, Any] | None = None) -> tuple[float, dict[str, Any], bool]:
        nonlocal eval_count, best_x, best_loss, best_report, best_converged
        xc = np.clip(np.asarray(x_vec, dtype=np.float64), lows, highs)
        if reuse_report is None:
            _apply_x(xc)
            report = verify_scene(
                scene,
                camera=camera,
                checks=active_checks,
                ground_z=float(ground_z),
                radiance_probe=False,
            )
        else:
            report = reuse_report
        eval_count += 1
        loss, target_loss, gnd_exc, frm_over, ov_cnt = _compute_composite_loss(
            scene, report, target_list, default_object
        )
        conv = _is_converged(report, loss, target_loss, gnd_exc, frm_over, ov_cnt)
        # Prefer converged states, then strictly lower scalar loss.
        better = (conv and not best_converged) or (conv == best_converged and loss < best_loss - 1e-12)
        if better:
            best_loss = loss
            best_x = xc.copy()
            best_report = report
            best_converged = conv
        return loss, report, conv

    # 2. Evaluate initial point x0.
    reuse_init = pre_report if np.linalg.norm(x0_clamped - x0) < 1e-12 else None
    initial_loss, _, _ = _evaluate(x0_clamped, reuse_report=reuse_init)

    # 3. Smart oracle-guided jump rounds (often solves buried + floating in 2-3 evals!).
    for _ in range(4):
        if best_converged or not _has_budget() or best_report is None:
            break
        candidates = _build_oracle_hint_candidates(scene, best_report, specs, best_x, lows, highs)
        if not candidates:
            break
        prev_best = best_loss
        for cand in candidates:
            if best_converged or not _has_budget():
                break
            _evaluate(cand)
        if best_loss >= prev_best - 1e-6:
            break

    # Map (object_name, axis) -> param index for coupled grounding companion steps.
    loc_z_idx: dict[str, int] = {
        sp.object_name: idx
        for idx, sp in enumerate(specs)
        if sp.kind == "transform" and sp.attr == "location" and sp.axis == 2
    }

    # 4. Adaptive coordinate pattern search (Hooke-Jeeves style) within [min, max].
    step = 0.25 * spans
    min_step = 1e-4 * spans
    while not best_converged and _has_budget() and float(np.max(step / spans)) >= 1e-4:
        base_x = best_x.copy()
        improved_round = False
        for j in range(dim):
            if best_converged or not _has_budget():
                break
            if step[j] < min_step[j]:
                continue
            found_j = False
            sp_j = specs[j]
            coupled_z = loc_z_idx.get(sp_j.object_name)
            if coupled_z == j:
                coupled_z = None

            f_center = best_loss
            x_center = best_x.copy()
            probe_pts: dict[float, tuple[np.ndarray, float]] = {}

            for sign in (1.0, -1.0):
                if best_converged or not _has_budget():
                    break
                cand = x_center.copy()
                cand[j] = float(np.clip(cand[j] + sign * step[j], lows[j], highs[j]))
                if abs(cand[j] - x_center[j]) < 1e-9:
                    continue
                prev = best_loss
                f_cand, cand_rep, _ = _evaluate(cand)
                best_probe_x, best_probe_f = cand, f_cand
                if best_loss < prev - 1e-9:
                    found_j = True
                    improved_round = True
                    break

                # If changing scale/modifier/rotation shifted the object off ground_z and location.z is tunable,
                # evaluate the exact oracle-grounded companion point to traverse coupled manifolds smoothly.
                if coupled_z is not None and not best_converged and _has_budget():
                    g_obj = ((cand_rep.get("grounding") or {}).get("objects") or {}).get(sp_j.object_name)
                    if g_obj and abs(float(g_obj.get("gap_m", 0.0))) > 0.005 and g_obj.get("delta_z") is not None:
                        cand_g = cand.copy()
                        cand_g[coupled_z] = float(
                            np.clip(cand_g[coupled_z] + float(g_obj["delta_z"]), lows[coupled_z], highs[coupled_z])
                        )
                        if abs(cand_g[coupled_z] - cand[coupled_z]) > 1e-6:
                            f_g, _, _ = _evaluate(cand_g)
                            if f_g < best_probe_f:
                                best_probe_x, best_probe_f = cand_g, f_g
                            if best_loss < prev - 1e-9:
                                found_j = True
                                improved_round = True
                                break
                probe_pts[sign] = (best_probe_x, best_probe_f)

            if not found_j and 1.0 in probe_pts and -1.0 in probe_pts and not best_converged and _has_budget():
                # Parabolic interpolation across bracketed (-step, 0, +step) probes.
                x_p, f_p = probe_pts[1.0]
                x_m, f_m = probe_pts[-1.0]
                denom = f_p - 2.0 * f_center + f_m
                if denom > 1e-12:
                    t_star = -0.5 * (f_p - f_m) / denom
                    if abs(t_star) < 0.95 and abs(t_star) > 1e-4:
                        if t_star > 0.0:
                            q_cand = x_center + t_star * (x_p - x_center)
                        else:
                            q_cand = x_center + (-t_star) * (x_m - x_center)
                        prev = best_loss
                        _evaluate(q_cand)
                        if best_loss < prev - 1e-9:
                            found_j = True
                            improved_round = True

            if not found_j:
                step[j] *= 0.5

        if improved_round and not best_converged and _has_budget():
            # Extrapolate along successful pattern direction.
            pattern_cand = np.clip(best_x + (best_x - base_x), lows, highs)
            if np.linalg.norm(pattern_cand - best_x) > 1e-7:
                _evaluate(pattern_cand)

        if not improved_round and float(np.max(step / spans)) < 0.005:
            break

    # 5. Bounded Nelder-Mead simplex for coupled multi-parameter descent.
    if not best_converged and _has_budget() and (max_evals_i - eval_count) >= (dim + 2):
        simplex = [best_x.copy()]
        fvals = [best_loss]
        for j in range(dim):
            if best_converged or not _has_budget():
                break
            v = best_x.copy()
            delta = max(min(0.15 * spans[j], float(step[j]) * 2.0), 0.02 * spans[j])
            if v[j] + delta <= highs[j]:
                v[j] += delta
            else:
                v[j] = max(lows[j], v[j] - delta)
            if abs(v[j] - best_x[j]) < 1e-9:
                v[j] = float(0.5 * (lows[j] + highs[j]))
            fv, _, _ = _evaluate(v)
            simplex.append(v)
            fvals.append(fv)

        if len(simplex) == dim + 1:
            nm_budget = max(dim * 2, int(0.65 * (max_evals_i - eval_count)))
            nm_start = eval_count
            while not best_converged and _has_budget() and (eval_count - nm_start) < nm_budget:
                order = np.argsort(fvals)
                simplex = [simplex[i] for i in order]
                fvals = [fvals[i] for i in order]
                if fvals[-1] - fvals[0] < 1e-8:
                    break
                centroid = np.mean(simplex[:-1], axis=0)
                worst = simplex[-1]

                # Reflection
                xr = np.clip(centroid + 1.0 * (centroid - worst), lows, highs)
                fr, _, _ = _evaluate(xr)
                if best_converged or not _has_budget():
                    break

                if fvals[0] <= fr < fvals[-2]:
                    simplex[-1], fvals[-1] = xr, fr
                    continue

                if fr < fvals[0]:
                    # Expansion
                    xe = np.clip(centroid + 2.0 * (xr - centroid), lows, highs)
                    fe, _, _ = _evaluate(xe)
                    if fe < fr:
                        simplex[-1], fvals[-1] = xe, fe
                    else:
                        simplex[-1], fvals[-1] = xr, fr
                    continue

                # Contraction
                if fr < fvals[-1]:
                    xc = np.clip(centroid + 0.5 * (xr - centroid), lows, highs)
                else:
                    xc = np.clip(centroid + 0.5 * (worst - centroid), lows, highs)
                fc, _, _ = _evaluate(xc)
                if fc < min(fr, fvals[-1]):
                    simplex[-1], fvals[-1] = xc, fc
                    continue

                # Shrink toward best vertex
                x_top = simplex[0]
                for i in range(1, dim + 1):
                    if best_converged or not _has_budget():
                        break
                    xs = np.clip(x_top + 0.5 * (simplex[i] - x_top), lows, highs)
                    fs, _, _ = _evaluate(xs)
                    simplex[i], fvals[i] = xs, fs

    # 6. Latin-Hypercube global restarts if still not converged and budget remains.
    if not best_converged and _has_budget():
        remaining = max_evals_i - eval_count
        n_lhs = min(remaining, max(4, min(12, remaining)))
        rng = np.random.default_rng(42)
        lhs = np.empty((n_lhs, dim), dtype=np.float64)
        for j in range(dim):
            perm = rng.permutation(n_lhs)
            u = (perm + rng.random(n_lhs)) / float(n_lhs)
            lhs[:, j] = lows[j] + u * spans[j]

        for i in range(n_lhs):
            if best_converged or not _has_budget():
                break
            prev = best_loss
            _evaluate(lhs[i])
            # Quick local coordinate polish when a restart enters a better basin.
            if best_loss < prev - 1e-6 and not best_converged and _has_budget():
                local_step = 0.08 * spans
                for j in range(dim):
                    for sign in (1.0, -1.0):
                        if best_converged or not _has_budget():
                            break
                        cand = best_x.copy()
                        cand[j] = float(np.clip(cand[j] + sign * local_step[j], lows[j], highs[j]))
                        _evaluate(cand)

    # 7. Apply best solution or roll back to _opt_init if nothing beat initial_loss.
    should_rollback = (best_loss >= initial_loss - 1e-12 and not best_converged) or (
        rollback_on_fail and not (best_report is not None and bool(best_report.get("passed", False)))
    )
    if should_rollback:
        branch_store.checkout(scene, init_commit_id)
        final_x = x0.copy()
    else:
        _apply_x(best_x)
        final_x = best_x.copy()

    final_report = verify_scene(
        scene,
        camera=camera,
        checks=active_checks,
        ground_z=float(ground_z),
        radiance_probe=False,
    )
    final_loss, target_loss, gnd_exc, frm_over, ov_cnt = _compute_composite_loss(
        scene, final_report, target_list, default_object
    )
    final_converged = _is_converged(final_report, final_loss, target_loss, gnd_exc, frm_over, ov_cnt)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "converged": bool(final_converged),
        "verify_passed": bool(final_report["passed"]),
        "initial_loss": round(float(initial_loss), 6),
        "final_loss": round(float(final_loss), 6),
        "evaluations": int(eval_count),
        "best_params": {lbl: round(float(val), 6) for lbl, val in zip(labels, final_x)},
        "verify_summary": final_report["summary"],
        "verify_issues": final_report["issues"],
        "elapsed_ms": elapsed_ms,
    }
