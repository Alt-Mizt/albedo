"""Recover a hidden studio rig from an EXR and optionally solve the hair tiger.

Use a disposable worker for --tiger PATH. Loading a blend replaces the
worker's scenes. Time a prefix of 512 brute-force renders until the measured
time alone proves the speedup, without extrapolating to later rigs.
"""

import argparse
import json
import math
import random
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from rpc_client import AlbedoClient


WEIGHTS = [1.6, 0.35, 1.9, 0.5]
CANDIDATES = 512
STUDIO_LIGHTS = [
    ("Studio_Key", [-3, -3, 4], [1, 0.45, 0.25]),
    ("Studio_Fill", [3, -2, 3], [0.25, 0.5, 1]),
    ("Studio_Rim", [2, 2.5, 3], [0.35, 1, 0.45]),
    ("Studio_Top", [-1, 1, 5], [1, 0.7, 0.95]),
]


def studio(rpc):
    ops = [
        {"op": "set_camera", "object": "Studio_Camera", "location": [0, -7, 3.6],
         "target": [0, 0, 0.7], "lens": 45},
        {"op": "set_material_pbr", "material": "Studio_Clay",
         "base_color": [0.48, 0.48, 0.48, 1], "roughness": 0.65},
        {"op": "set_material_pbr", "material": "Studio_Emitter",
         "base_color": [0.2, 0.2, 0.2, 1],
         "emission_color": [1, 0.6, 0.35, 1], "emission_strength": 6},
        {"op": "create_primitive", "mesh": "plane", "name": "Studio_Floor",
         "scale": [6, 6, 1], "material": "Studio_Clay"},
        {"op": "create_primitive", "mesh": "sphere", "name": "Studio_Ball",
         "location": [-0.85, 0.15, 0.85], "scale": [0.85] * 3, "material": "Studio_Clay"},
        {"op": "create_primitive", "mesh": "cube", "name": "Studio_Box",
         "location": [0.85, 0.25, 0.6], "scale": [0.6] * 3, "material": "Studio_Clay"},
        {"op": "create_primitive", "mesh": "sphere", "name": "Fixed_Emission",
         "location": [0.25, -0.95, 0.32], "scale": [0.32] * 3, "material": "Studio_Emitter"},
    ]
    for name, location, color in STUDIO_LIGHTS:
        ops.append({"op": "set_light", "object": name, "light_type": "AREA",
                    "location": location, "target": [0, 0, 0.5], "size": 1.8,
                    "energy": 300, "color": color})
    rpc("scene.apply_ir", ops=ops)
    scene = rpc("scene.inspect", include_materials=True)
    assert len(scene["lights"]) == 4 and all(
        light["light_type"] == "AREA" for light in scene["lights"]
    ), scene["lights"]
    emission = next(m for m in scene["materials"] if m["name"] == "Studio_Emitter")
    assert emission["emission_strength"] > 0, emission
    return scene


def set_energies(rpc, lights, energies, weights):
    rpc("scene.apply_ir", ops=[
        {"op": "set_light", "object": name, "energy": energies[name] * weight}
        for name, weight in zip(lights, weights, strict=True)
    ])


def render(rpc, camera, res, samples, path):
    result = rpc("render", engine="CYCLES", camera=camera, res=res,
                 samples=samples, output_path=str(path))
    assert result["res"] == res and result["samples"] == samples, result
    assert result["elapsed_ms"] > 0 and path.stat().st_size > 0, result
    return result["elapsed_ms"] / 1000


def solve(rpc, camera, lights, res, samples, limit_pct, **target):
    start = time.perf_counter()
    result = rpc("solve_lighting", camera=camera, lights=lights, res=res,
                 basis_samples=samples, candidates=CANDIDATES, min_weight=0.0,
                 max_weight=5.0, apply_solution=False, **target)
    elapsed = time.perf_counter() - start
    assert result["lights"] == lights, result["lights"]
    solved = result["solved_weights"]
    assert len(solved) == len(WEIGHTS) and all(0 <= x <= 5 for x in solved), solved
    error = 100 * math.dist(solved, WEIGHTS) / math.hypot(*WEIGHTS)
    assert error < limit_pct, f"Relative L2 error {error:.3f}% for {solved}, expected {WEIGHTS}"
    assert 0 <= result["additivity_max_err"] < 1e-3, result["additivity_max_err"]
    assert result["basis_a_s"] > 0 and result["basis_b_s"] > 0, result
    assert result["has_fixed_emission"] and result["fixed_emission_mean"] > 0, result
    if "target_weights" in target:
        assert math.isclose(error, result["weight_l2_err_pct"], abs_tol=0.001), result
    return {
        "lights": lights, "weights": solved, "relative_l2_error_pct": error,
        "additivity_max_err": result["additivity_max_err"], "solve_wall_s": elapsed,
        "candidate_speedup_est": result["candidate_speedup_est"],
        "score_candidates_ms": result["score_candidates_ms"],
        "fixed_emission_mean": result["fixed_emission_mean"],
        "basis_a_s": result["basis_a_s"], "basis_b_s": result["basis_b_s"],
    }


def run_studio(client, tmp):
    with client.session(f"studio_{uuid4().hex[:8]}") as rpc:
        scene = studio(rpc)
        lights = [name for name, _, _ in STUDIO_LIGHTS]
        energies = {light["name"]: light["energy"] for light in scene["lights"]}
        camera = scene["active_camera"]
        res = [320, 240]
        path = tmp / "target.exr"
        # The fixed emitter contributes to the target but has no adjustable weight.
        set_energies(rpc, lights, energies, WEIGHTS)
        render(rpc, camera, res, 128, path)
        set_energies(rpc, lights, energies, [1.0] * len(lights))
        with path.open("rb") as stream:
            assert stream.read(4) == b"\x76\x2f\x31\x01", "Expected a linear OpenEXR target"
        return solve(rpc, camera, lights, res, 64, 5.0, target_exr=str(path))


def run_tiger(client, path, tmp):
    health = client.call("health")
    if set(health["sessions"]) - {"default"} or (health["sessions"] and health["loaded_blend"]):
        raise RuntimeError("Use a fresh, dedicated worker. Loading the tiger clears all sessions.")
    with client.session(f"tiger_{uuid4().hex[:8]}", str(path.resolve(strict=True))) as rpc:
        scene = rpc("scene.inspect", include_materials=False)
        assert scene["total_curves"] == 489_531, scene["total_curves"]
        # Keep the eye catch light fixed during the search.
        lights = ["Light_Key", "Light_Fill", "Light_Rim_Back", "Light_Top_Strip"]
        energies = {light["name"]: light["energy"] for light in scene["lights"]}
        assert all(energies[name] > 0 for name in lights), energies
        camera = scene["active_camera"]
        res, samples = [512, 384], 16
        report = solve(rpc, camera, lights, res, samples, 6.0, target_weights=WEIGHTS)
        report["total_curves"] = scene["total_curves"]
        assert report["candidate_speedup_est"] > 50, report

        # Include the EXR write on the brute-force side. Exclude edits and RPC latency.
        rng = random.Random(42)
        brute_s = 0.0
        for count in range(1, CANDIDATES + 1):
            weights = [rng.uniform(0.0, 5.0) for _ in lights]
            set_energies(rpc, lights, energies, weights)
            brute_s += render(rpc, camera, res, samples, tmp / "candidate.exr")
            if brute_s > 50 * report["solve_wall_s"]:
                break
        report["brute_force_renders"] = count
        report["brute_force_render_s"] = brute_s
        report["speedup_lower_bound"] = brute_s / report["solve_wall_s"]
        assert report["speedup_lower_bound"] > 50, report
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket")
    parser.add_argument("--tiger", type=Path, help="Path to panthera_tigris.blend")
    args = parser.parse_args()
    client = AlbedoClient(args.socket)
    with tempfile.TemporaryDirectory(prefix="albedo-light-") as directory:
        results = {"studio": run_studio(client, Path(directory))}
        if args.tiger:
            results["tiger"] = run_tiger(client, args.tiger, Path(directory))
    print(json.dumps(results, indent=2))
