"""Live adversarial fixtures. Run with python3 tests/test_oracles_adversarial.py --socket PATH."""

import argparse
import json
import math
import struct
import tempfile
from pathlib import Path
from uuid import uuid4

from rpc_client import AlbedoClient


SKULL = "Test_Skull"
EYE = "Test_Eye"
BLOCK = "Test_Block"
CAMERA = "Test_Camera"
COAT = "Test_Coat"
CHECKS = ["geometry", "visibility", "grounding", "materials", "framing"]


def move(name, location):
    return {"op": "set_transform", "object": name, "location": location}


def control_scene(rpc):
    ops = [
        {"op": "set_camera", "object": CAMERA, "location": [0, -8, 3],
         "target": [0, 0, 1], "lens": 42},
        {"op": "set_light", "object": "Test_Key", "light_type": "AREA",
         "size": 3, "energy": 500, "location": [0, -1, 5]},
        {"op": "set_material_pbr", "material": COAT, "base_color": [0.5, 0.4, 0.3, 1],
         "roughness": 0.6, "coat_weight": 0.0},
        {"op": "create_primitive", "mesh": "sphere", "name": SKULL,
         "location": [-0.8, 0, 1], "scale": [1.0] * 3},
        {"op": "create_primitive", "mesh": "sphere", "name": EYE,
         "location": [0.6, 0, 0.16], "scale": [0.16] * 3},
        {"op": "create_primitive", "mesh": "cube", "name": BLOCK, "material": COAT,
         "location": [1.7, 0, 0.38], "scale": [0.38] * 3},
    ]
    rpc("scene.apply_ir", ops=ops)
    objects = {o["name"]: o for o in rpc("scene.inspect", include_materials=True)["objects"]}
    for name in (SKULL, EYE, BLOCK):
        assert abs(objects[name]["world_aabb"][0][2]) < 1e-4, objects[name]
    assert COAT in objects[BLOCK]["materials"], objects[BLOCK]


def verify(rpc, *checks):
    return rpc("verify", camera=CAMERA, checks=list(checks or CHECKS),
               ground_z=0.0, radiance_probe=False)


def clean(rpc):
    result = verify(rpc)
    assert result["passed"] is True and result["summary"]["errors"] == 0, result["issues"]
    assert not result["issues"], result["issues"]
    return result["summary"]


def expect_issue(result, code, name, severity="error"):
    expected = (code, name, severity)
    assert expected in [(i["code"], i["object"], i["severity"]) for i in result["issues"]], (
        expected, result["issues"]
    )
    if severity == "error":
        assert result["passed"] is False and result["summary"]["errors"] > 0, result


def check_history(rpc, baseline):
    commits = [baseline]
    edits = [
        move(EYE, [0.65, -0.2, 0.16]),
        move(EYE, [-0.8, -0.25, 1.0]),
        move(BLOCK, [1.75, 0, 0.38]),
        move(BLOCK, [1.8, 0, 0.38]),
    ]
    for step, edit in enumerate(edits, 1):
        rpc("scene.apply_ir", ops=[edit])
        commits.append(rpc("branch.snapshot", label=f"edit-{step}")["commit_id"])
        result = verify(rpc, "visibility")
        if step == 1:
            assert result["passed"] and not result["visibility"]["buried"], result
        else:
            expect_issue(result, "BURIED_OBJECT", EYE)
        if step == 2:
            eye = result["visibility"]["objects"][EYE]
            assert eye["occluder"] == SKULL and 0.8 < eye["occluded_fraction"] <= 1, eye
            vector = eye["escape_vector"]
            assert len(vector) == 3 and 0 < math.hypot(*vector) < math.inf, eye
    assert len(set(commits)) == 5, commits
    found = rpc("branch.bisect", commits=commits, oracle_code="BURIED_OBJECT")
    assert found["culprit_commit"] == commits[2], (found, commits)
    assert found["last_good_commit"] == commits[1], (found, commits)
    rpc("branch.checkout", commit_id=baseline)
    clean(rpc)
    return {"occluded_fraction": eye["occluded_fraction"], "escape_vector": vector,
            "first_bad_edit": commits.index(found["culprit_commit"])}


def check_defects(rpc, baseline):
    def plant(op, check):
        rpc("branch.checkout", commit_id=baseline)
        rpc("scene.apply_ir", ops=[op])
        return verify(rpc, check)

    # Cross the skull surface well above the ground to avoid coplanar contact.
    result = plant(move(BLOCK, [0.2, 0, 1.0]), "geometry")
    overlaps = result["geometry"]["interpenetrations"]
    assert any({p["object_a"], p["object_b"]} == {SKULL, BLOCK}
               and p["piercing_tris"] > 0 for p in overlaps), result
    expect_issue(result, "INTERPENETRATION", BLOCK)

    result = plant(move(BLOCK, [1.7, 0, 0.38 + 0.08]), "grounding")
    expect_issue(result, "FLOATING_OBJECT", BLOCK)
    floating = result["grounding"]["objects"][BLOCK]
    assert floating["status"] == "floating", floating
    assert math.isclose(floating["min_z"], 0.08, abs_tol=1e-4), floating
    assert math.isclose(floating["gap_m"], 0.08, abs_tol=1e-4), floating
    assert math.isclose(floating["delta_z"], -0.08, abs_tol=1e-4), floating

    result = plant(move(BLOCK, [40, 0, 0.38]), "framing")
    expect_issue(result, "FRAMING_CLIPPED", CAMERA, "warning")
    assert "right" in result["framing"]["clipped_edges"], result

    result = plant({"op": "set_material_pbr", "material": COAT,
                    "base_color": [0.01, 0.01, 0.01, 1], "roughness": 0.3,
                    "coat_weight": 0.45, "coat_roughness": 0.04}, "materials")
    expect_issue(result, "COAT_GLARE_ON_DARK", COAT)
    assert "COAT_GLARE_ON_DARK" in result["materials"]["materials"][COAT]["flags"], result
    rpc("branch.checkout", commit_id=baseline)
    clean(rpc)
    return {"overlap": [SKULL, BLOCK], "gap_m": floating["gap_m"],
            "framing": BLOCK, "glare": COAT}


def check_animation_and_crop(rpc):
    frames = list(range(1, 1001))
    result = rpc("scene.apply_ir", ops=[
        {"op": "set_fcurve_bulk", "object": BLOCK, "data_path": "location", "index": 0,
         "frames": frames, "values": [1.7 + 0.1 * math.sin(f / 30) for f in frames]},
    ])
    assert result["results"][0]["keyframes"] == len(frames), result
    assert result["results"][0]["object"] == BLOCK, result
    res = [384, 288]
    with tempfile.TemporaryDirectory(prefix="albedo-roi-") as tmp:
        image = Path(tmp) / "skull.png"
        roi = rpc("render_roi", camera=CAMERA, object=SKULL, pad=1.2, res=res,
                  samples=4, output_path=str(image))
        with image.open("rb") as stream:
            header = stream.read(24)
        assert header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR", header
        width, height = struct.unpack(">II", header[16:24])
        assert 0 < width < res[0] and 0 < height < res[1], (width, height, roi)
        x0, y0, x1, y1 = roi["border_ndc"]
        assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, roi
        assert x0 < 0.39 < x1 and y0 < 0.5 < y1, roi
        assert abs(width - roi["crop_px"][0]) <= 1 and abs(height - roi["crop_px"][1]) <= 1, roi
        fraction = width * height / math.prod(res)
        assert 0 < roi["pixel_fraction"] < 1 and abs(fraction - roi["pixel_fraction"]) < 0.01, roi
    return {"keyframes": len(frames), "crop_px": [width, height], "pixel_fraction": fraction}


def run(client):
    with client.session(f"oracles_{uuid4().hex[:8]}") as rpc:
        control_scene(rpc)
        report = {"control": clean(rpc)}
        baseline = rpc("branch.snapshot", label="clean")["commit_id"]
        report.update(check_history(rpc, baseline))
        report.update(check_defects(rpc, baseline))
        report.update(check_animation_and_crop(rpc))
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket")
    args = parser.parse_args()
    print(json.dumps(run(AlbedoClient(args.socket)), indent=2))
