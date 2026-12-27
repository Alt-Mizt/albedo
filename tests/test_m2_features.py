"""Live Milestone 2 checks. Run with python3 tests/test_m2_features.py --socket PATH.

Use a disposable albedo serve instance. Optional --tiger PATH runs last because
opening a blend file replaces the worker's scenes and branch history.
"""

import argparse
import json
import math
import mmap
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import uuid4

from rpc_client import AlbedoClient, RpcError


SHARED = "shared_m2"
A, B = "agent_a", "agent_b"
SKULL, EYE, BLOCK = "Test_Skull", "Test_Eye", "Test_Block"
CAMERA = "Test_Camera"
CHECKS = ["geometry", "visibility", "grounding"]


def move(name, location):
    return {"op": "set_transform", "object": name, "location": location}


def objects(rpc):
    return {o["name"]: o for o in rpc("scene.inspect", include_materials=False)["objects"]}


def expect_conflict(rpc, method, name, **params):
    try:
        rpc(method, agent_id=B, **params)
    except RpcError as exc:
        assert exc.code == -32011, exc
        conflicts = exc.data["conflicts"]
        assert any(c["object"] == name and c["owner"] == A for c in conflicts), conflicts
        return
    raise AssertionError(f"{method} allowed {B} to override {A}'s lease on {name}")


def check_leases(rpc):
    def acquire(agent, names):
        result = rpc("lease.acquire", agent_id=agent, objects=names, ttl_secs=30.0)
        assert result["ok"] is True, result

    def owners():
        leases = rpc("lease.list")["leases"]
        assert all(entry["session"] == SHARED and entry["remaining_secs"] > 0
                   for entry in leases), leases
        table = {entry["object"]: entry["owner"] for entry in leases}
        assert len(table) == len(leases), leases
        return table

    baseline = rpc("branch.snapshot", label="before-leases")["commit_id"]
    acquire(A, ["Body", "Eye"])
    acquire(B, ["KeyLight"])
    initial = {"Body": A, "Eye": A, "KeyLight": B}
    assert owners() == initial
    expect_conflict(rpc, "lease.acquire", "Eye", objects=["Eye"], ttl_secs=30.0)
    expect_conflict(rpc, "scene.apply_ir", "Eye", ops=[move("Eye", [9, 9, 9])])
    assert owners() == initial
    assert objects(rpc)["Eye"]["location"] == [0, -1, 1]

    ready = Barrier(2)

    def edit(agent, op):
        ready.wait(timeout=10)
        return rpc("scene.apply_ir", agent_id=agent, ops=[op])

    with ThreadPoolExecutor(max_workers=2) as pool:
        eye = pool.submit(edit, A, move("Eye", [0.25, -1, 1]))
        light = pool.submit(edit, B, {"op": "set_light", "object": "KeyLight", "energy": 725})
        assert eye.result()["modified"] == ["Eye"], eye.result()
        assert light.result()["modified"] == ["KeyLight"], light.result()

    expect_conflict(rpc, "branch.checkout", "Body", commit_id=baseline)
    scene = rpc("scene.inspect")
    assert next(o for o in scene["objects"] if o["name"] == "Eye")["location"] == [0.25, -1, 1]
    assert next(o for o in scene["lights"] if o["name"] == "KeyLight")["energy"] == 725
    released = rpc("lease.release", agent_id=A, objects=["Eye"])
    assert released["released"] == ["Eye"], released
    assert owners() == {"Body": A, "KeyLight": B}
    acquire(B, ["Eye"])
    rpc("scene.apply_ir", agent_id=B, ops=[move("Eye", [-0.25, -1, 1])])
    assert objects(rpc)["Eye"]["location"] == [-0.25, -1, 1]
    final = owners()
    assert final == {"Body": A, "Eye": B, "KeyLight": B}, final
    for agent in (A, B):
        rpc("lease.release", agent_id=agent, objects=None)
    assert not owners()
    return {"conflicts_rejected": 3, "concurrent_edits": 2, "after_handoff": final}


def check_skeleton(rpc):
    result = rpc("scene.skeleton", max_objects=128)
    assert result["object_count"] >= 3 and 0 < result["approx_tokens"] < 600, result
    names = {node["name"] for node in result["hierarchy"]}
    assert {"Body", "Eye", "KeyLight"} <= names, result
    envelope = result["world_envelope"]
    low, high = envelope
    assert len(low) == len(high) == 3, envelope
    assert all(math.isfinite(lo) and math.isfinite(hi) and lo < hi
               for lo, hi in zip(low, high)), envelope
    material = rpc("scene.impact", material="SharedMat")
    assert material["affected_count"] >= 2, material
    assert {"Body", "Eye"} <= set(material["shared_data_users"]), material
    assert material["shader_recompile_likely"] is True, material
    body = rpc("scene.impact", object="Body")
    assert body["target_kind"] == "object" and body["target"] == "Body", body
    assert body["elapsed_ms"] >= 0, body
    return {"objects": result["object_count"], "approx_tokens": result["approx_tokens"],
            "material_users": material["affected_count"], "body_impact_ms": body["elapsed_ms"]}


def shared_scene(client):
    if SHARED in client.call("health")["sessions"]:
        raise RuntimeError(f"Use a fresh worker. Session {SHARED} is already open.")
    with client.session(SHARED) as rpc:
        rpc("scene.apply_ir", ops=[
            {"op": "set_material_pbr", "material": "SharedMat", "base_color": [0.6, 0.4, 0.2, 1]},
            {"op": "create_primitive", "mesh": "sphere", "name": "Body",
             "material": "SharedMat", "location": [0, 0, 1]},
            {"op": "create_primitive", "mesh": "sphere", "name": "Eye",
             "material": "SharedMat", "location": [0, -1, 1], "scale": [0.15] * 3},
            {"op": "set_light", "object": "KeyLight", "light_type": "AREA",
             "location": [0, -2, 5], "size": 3, "energy": 400},
        ])
        return {"leases": check_leases(rpc), "scene": check_skeleton(rpc)}


def check_optimizer(rpc):
    skull_center = [-0.8, 0, 1.0]
    eye_center = [-0.8, -0.25, 1.0]
    # An attached eye has no independent ground contact. Parent space and
    # world space have identical Y coordinates for this unrotated skull.
    local_eye = [p - q for p, q in zip(eye_center, skull_center)]
    rpc("scene.apply_ir", ops=[
        {"op": "set_camera", "object": CAMERA, "location": [0, -8, 3],
         "target": [0, 0, 1], "lens": 42},
        {"op": "set_light", "object": "Test_Key", "light_type": "AREA",
         "location": [0, -2, 5], "target": skull_center, "size": 3, "energy": 500},
        {"op": "create_primitive", "mesh": "sphere", "name": SKULL,
         "location": skull_center, "radius": 1.0},
        {"op": "create_primitive", "mesh": "sphere", "name": EYE, "parent": SKULL,
         "location": local_eye, "radius": 0.16},
        {"op": "create_primitive", "mesh": "cube", "name": BLOCK,
         "location": [1.7, 0, 0.38 + 0.15], "scale": [0.38] * 3},
    ])
    low, high = objects(rpc)[EYE]["world_aabb"]
    assert math.dist([(a + b) / 2 for a, b in zip(low, high)], eye_center) < 1e-4, (low, high)
    options = {"camera": CAMERA, "ground_z": 0.0, "checks": CHECKS}
    before = rpc("verify", radiance_probe=False, **options)
    errors = {(i["code"], i["object"]) for i in before["issues"] if i["severity"] == "error"}
    assert before["passed"] is False, before
    assert ("BURIED_OBJECT", EYE) in errors and ("FLOATING_OBJECT", BLOCK) in errors, errors
    assert before["visibility"]["objects"][EYE]["occluder"] == SKULL, before
    gap = before["grounding"]["objects"][BLOCK]["gap_m"]
    assert math.isclose(gap, 0.15, abs_tol=1e-4), gap

    # AlbedoClient.call reserves its params argument for the whole RPC payload.
    result = rpc("agent.optimize_until", {
        **options, "max_evals": 48, "time_budget_ms": 1000.0, "targets": [],
        "params": [
            {"kind": "transform", "object": EYE, "target": "location.y", "min": -2.5, "max": 0.0},
            {"kind": "transform", "object": BLOCK, "target": "location.z", "min": 0.1, "max": 1.5},
        ],
    })
    assert result["verify_passed"] is True, result
    assert result["final_loss"] < result["initial_loss"], result
    assert 0 < result["evaluations"] <= 48, result
    after = rpc("verify", radiance_probe=False, **options)
    assert after["passed"] is True and after["summary"]["errors"] == 0, after["issues"]
    fixed = objects(rpc)
    assert -2.5 <= fixed[EYE]["location"][1] < -0.25, fixed[EYE]
    assert 0.1 <= fixed[BLOCK]["location"][2] <= 1.5, fixed[BLOCK]
    return {"initial_loss": result["initial_loss"], "final_loss": result["final_loss"],
            "evaluations": result["evaluations"], "errors": after["summary"]["errors"]}


def check_frame(rpc):
    roi = rpc("render_roi", camera=CAMERA, object=SKULL, pad=1.25, res=[384, 288],
              samples=4, shm_out=True)
    path = Path(roi["shm_path"])
    assert path.is_file(), roi
    try:
        with path.open("rb") as stream:
            magic, width, height, channels, dtype, byte_len = struct.unpack("<8sIIIIQ", stream.read(32))
            assert magic == b"ALBEDO01" and channels == 4 and dtype == 1, roi
            assert [width, height] == roi["crop_px"] and 0 < width < 384 and 0 < height < 288, roi
            assert byte_len == width * height * channels * 4, roi
            assert roi["shm_bytes"] == path.stat().st_size == 32 + byte_len, roi
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as frame:
                # Ignore alpha so a fully opaque black image cannot pass.
                energy = 0.0
                for offset in range(32, len(frame), 16):
                    r, g, b, a = struct.unpack_from("<4f", frame, offset)
                    assert math.isfinite(a), a
                    energy += r * r + g * g + b * b
                assert 0 < energy < math.inf, energy
        return {"crop_px": [width, height], "payload_bytes": byte_len,
                "rgb_energy": round(energy, 4)}
    finally:
        if path.match(f"roi_{SKULL}_*.shm"):
            path.unlink(missing_ok=True)


def check_tiger(client, path):
    health = client.call("health")
    if set(health["sessions"]) - {"default"} or health["loaded_blend"]:
        raise RuntimeError("Use a fresh worker. Opening the tiger clears all sessions.")
    with client.session(f"tiger_m2_{uuid4().hex[:8]}", str(path.resolve(strict=True))) as rpc:
        skeleton = rpc("scene.skeleton", max_objects=128)
        assert skeleton["object_count"] >= 3 and skeleton["hierarchy"], skeleton
        scene = rpc("scene.inspect", include_materials=False)
        assert scene["total_curves"] > 0, scene["total_curves"]
        coat = max(scene["objects"], key=lambda o: o["curves"])
        impact = rpc("scene.impact", object=coat["name"])
        assert impact["elapsed_ms"] >= 0, impact
        return {"objects": skeleton["object_count"], "approx_tokens": skeleton["approx_tokens"],
                "total_curves": scene["total_curves"], "impact_ms": impact["elapsed_ms"]}


def run(client, tiger=None):
    report = shared_scene(client)
    with client.session(f"opt_m2_{uuid4().hex[:8]}") as rpc:
        report["optimizer"] = check_optimizer(rpc)
        report["shm"] = check_frame(rpc)
    if tiger:
        report["tiger"] = check_tiger(client, tiger)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket")
    parser.add_argument("--tiger", type=Path, help="Path to panthera_tigris.blend")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled")
    print(json.dumps(run(AlbedoClient(args.socket), args.tiger), indent=2, allow_nan=False))
