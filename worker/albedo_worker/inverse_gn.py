"""Inverse procedural & geometry constraint solver via sparse finite-difference Gauss-Newton."""

from __future__ import annotations

import time
from typing import Any

import bpy
import numpy as np

from .utils import (
    activate_scene,
    compute_object_world_aabb,
    get_gn_input,
    set_gn_input,
)


def _resolve_param_accessor(
    obj: bpy.types.Object,
    param: dict[str, Any],
) -> tuple[Any, Any, str]:
    """Build (getter, setter, canonical_label) for a modifier_input or transform parameter."""
    kind = str(param.get("kind", "modifier_input")).lower()
    target = str(param["target"])

    if kind == "modifier_input":
        mod = None
        sock_key = target
        for sep in (".", ":"):
            if sep in target:
                mod_name, sock_key = target.split(sep, 1)
                mod = obj.modifiers.get(mod_name)
                break
        if mod is None:
            # Search Geometry Nodes or standard modifiers for a matching input key.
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

        return _get, _set, f"{mod.name}.{sock_key}"

    if kind == "transform":
        low = target.lower()
        if low in ("scale", "scale_uniform"):

            def _get() -> float:
                return float((obj.scale[0] + obj.scale[1] + obj.scale[2]) / 3.0)

            def _set(val: float) -> None:
                v = float(val)
                obj.scale = (v, v, v)
                obj.update_tag()

            return _get, _set, "transform.scale_uniform"

        if "." in low:
            prop, axis = low.split(".", 1)
        else:
            raise ValueError(f"Transform target must specify axis (e.g. 'scale.z' or 'location.z'): {target}")

        axis_map = {"x": 0, "y": 1, "z": 2}
        if axis not in axis_map:
            raise ValueError(f"Unsupported transform axis '{axis}' in '{target}'")
        ax = axis_map[axis]

        if prop in ("location", "loc"):
            attr = "location"
        elif prop in ("scale", "scl"):
            attr = "scale"
        elif prop in ("rotation", "rotation_euler", "rot"):
            attr = "rotation_euler"
        else:
            raise ValueError(f"Unsupported transform property '{prop}' in '{target}'")

        def _get() -> float:
            return float(getattr(obj, attr)[ax])

        def _set(val: float) -> None:
            vec = list(getattr(obj, attr))
            vec[ax] = float(val)
            setattr(obj, attr, tuple(vec))
            obj.update_tag()

        return _get, _set, f"transform.{attr}.{axis}"

    raise ValueError(f"Unsupported constraint parameter kind: '{kind}'")


def _eval_object_metrics(
    scene: bpy.types.Scene,
    obj: bpy.types.Object,
    metric_names: list[str],
) -> np.ndarray:
    """Re-evaluate depsgraph and compute requested spatial bounding metrics for `obj`."""
    obj.update_tag()
    deps = activate_scene(scene)
    lo, hi = compute_object_world_aabb(obj, deps)
    values: list[float] = []
    for name in metric_names:
        m = name.lower()
        if m == "width":
            values.append(hi[0] - lo[0])
        elif m == "depth":
            values.append(hi[1] - lo[1])
        elif m == "height":
            values.append(hi[2] - lo[2])
        elif m == "min_z":
            values.append(lo[2])
        elif m == "max_z":
            values.append(hi[2])
        elif m == "center_z":
            values.append(0.5 * (lo[2] + hi[2]))
        elif m == "center_x":
            values.append(0.5 * (lo[0] + hi[0]))
        elif m == "center_y":
            values.append(0.5 * (lo[1] + hi[1]))
        else:
            raise ValueError(f"Unsupported constraint metric: '{name}'")
    return np.asarray(values, dtype=np.float64)


def solve_constraints(
    scene: bpy.types.Scene,
    object_name: str,
    targets: list[dict[str, Any]],
    params: list[dict[str, Any]],
    max_iters: int = 12,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Solve geometry/procedural constraints via damped Gauss-Newton with automatic rollback."""
    t0 = time.perf_counter()
    activate_scene(scene)

    obj = scene.objects.get(object_name)
    if obj is None:
        raise KeyError(f"Object '{object_name}' not found in scene '{scene.name}'")
    if not targets:
        raise ValueError("solve_constraints requires at least one target metric")
    if not params:
        raise ValueError("solve_constraints requires at least one controllable parameter")

    metric_names = [str(t["metric"]) for t in targets]
    y_target = np.asarray([float(t["value"]) for t in targets], dtype=np.float64)

    accessors = [_resolve_param_accessor(obj, p) for p in params]
    getters = [a[0] for a in accessors]
    setters = [a[1] for a in accessors]
    labels = [a[2] for a in accessors]
    lows = np.asarray([float(p.get("min", -1e6)) for p in params], dtype=np.float64)
    highs = np.asarray([float(p.get("max", 1e6)) for p in params], dtype=np.float64)

    p_count = len(params)
    m_count = len(targets)

    def _apply_x(x_vec: np.ndarray) -> None:
        for setter, val in zip(setters, x_vec):
            setter(float(val))

    x_init = np.asarray([g() for g in getters], dtype=np.float64)
    x_cur = np.clip(x_init, lows, highs)
    _apply_x(x_cur)

    y_init = _eval_object_metrics(scene, obj, metric_names)
    r_init = y_init - y_target
    init_res_norm = float(np.linalg.norm(r_init))

    x_best = x_cur.copy()
    y_best = y_init.copy()
    best_loss = 0.5 * float(np.dot(r_init, r_init))
    cur_loss = best_loss
    y_cur = y_init.copy()

    lam = 1e-3
    converged = float(np.max(np.abs(r_init))) <= tol
    iters_run = 0

    for it in range(1, max(1, int(max_iters)) + 1):
        if converged:
            break
        iters_run = it
        r = y_cur - y_target

        # Finite-difference Jacobian J (M x P).
        J = np.zeros((m_count, p_count), dtype=np.float64)
        for j in range(p_count):
            span = max(float(highs[j] - lows[j]), 1.0)
            eps = max(1e-3, 1e-3 * min(span, 10.0))
            can_plus = (x_cur[j] + eps) <= highs[j]
            can_minus = (x_cur[j] - eps) >= lows[j]

            if can_plus and can_minus:
                x_p = x_cur.copy()
                x_p[j] += eps
                _apply_x(x_p)
                y_p = _eval_object_metrics(scene, obj, metric_names)

                x_m = x_cur.copy()
                x_m[j] -= eps
                _apply_x(x_m)
                y_m = _eval_object_metrics(scene, obj, metric_names)
                J[:, j] = (y_p - y_m) / (2.0 * eps)
            elif can_plus:
                x_p = x_cur.copy()
                x_p[j] += eps
                _apply_x(x_p)
                y_p = _eval_object_metrics(scene, obj, metric_names)
                J[:, j] = (y_p - y_cur) / eps
            elif can_minus:
                x_m = x_cur.copy()
                x_m[j] -= eps
                _apply_x(x_m)
                y_m = _eval_object_metrics(scene, obj, metric_names)
                J[:, j] = (y_cur - y_m) / eps

        _apply_x(x_cur)

        # Damped Gauss-Newton (Levenberg-Marquardt) step.
        jtj = J.T @ J
        grad = J.T @ r
        lhs = jtj + lam * np.eye(p_count, dtype=np.float64)
        try:
            dx = np.linalg.solve(lhs, -grad)
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(lhs, -grad, rcond=None)[0]

        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1):
            x_try = np.clip(x_cur + alpha * dx, lows, highs)
            if np.linalg.norm(x_try - x_cur) < 1e-12:
                continue
            _apply_x(x_try)
            y_try = _eval_object_metrics(scene, obj, metric_names)
            r_try = y_try - y_target
            loss_try = 0.5 * float(np.dot(r_try, r_try))
            if loss_try < cur_loss - 1e-12:
                x_cur = x_try
                y_cur = y_try
                cur_loss = loss_try
                if loss_try < best_loss:
                    best_loss = loss_try
                    x_best = x_cur.copy()
                    y_best = y_cur.copy()
                lam = max(lam * 0.5, 1e-6)
                accepted = True
                break

        if not accepted:
            _apply_x(x_cur)
            lam = min(lam * 5.0, 1e4)
            if lam >= 1e4:
                break

        if float(np.max(np.abs(y_cur - y_target))) <= tol:
            converged = True
            break

    # Automatic rollback if final state is no better than initial state.
    rolled_back = False
    if best_loss > 0.5 * float(np.dot(r_init, r_init)) + 1e-12:
        _apply_x(x_init)
        y_final = _eval_object_metrics(scene, obj, metric_names)
        x_final = x_init
        rolled_back = True
    else:
        _apply_x(x_best)
        y_final = _eval_object_metrics(scene, obj, metric_names)
        x_final = x_best

    final_res = y_final - y_target
    final_res_norm = float(np.linalg.norm(final_res))
    if float(np.max(np.abs(final_res))) <= tol:
        converged = True

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "object": obj.name,
        "converged": converged,
        "iterations": iters_run,
        "initial_residual": round(init_res_norm, 6),
        "final_residual": round(final_res_norm, 6),
        "rolled_back": rolled_back,
        "params_solved": {lbl: round(float(val), 6) for lbl, val in zip(labels, x_final)},
        "metrics_achieved": {m: round(float(val), 6) for m, val in zip(metric_names, y_final)},
        "elapsed_ms": elapsed_ms,
    }
