"""Wave 7 multi-tenancy isolation, export scoping, seed independence, subframes guard, and oracle filtering tests.

Run directly with Albedo-Blender.app:
    <Blender> --background --factory-startup --python tests/test_isolation_wave7.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import bpy
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_DIR = REPO_ROOT / "worker"
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

from albedo_worker import oracles, render_engine, selective_refine, server as srv_mod, turbo_render  # noqa: E402
from albedo_worker.utils import get_material_logical_name, load_image_rgba_f32  # noqa: E402


def _blender_binary() -> str:
    env_bin = os.environ.get("ALBEDO_BLENDER_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    if bpy.app.binary_path and os.path.isfile(bpy.app.binary_path):
        return bpy.app.binary_path
    cand = Path.home() / "Applications" / "Albedo-Blender.app" / "Contents" / "MacOS" / "Blender"
    if cand.is_file():
        return str(cand)
    raise RuntimeError("Could not locate Blender binary for subprocess checks")


def _reset_blender_clean() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.data.scenes.new("albedo_sess_default")
    win = getattr(bpy.context, "window", None)
    if win is not None:
        win.scene = sc


def _make_server() -> srv_mod.AlbedoWorkerServer:
    _reset_blender_clean()
    sock = os.path.join(tempfile.gettempdir(), f"albedo_w7_unit_{os.getpid()}.sock")
    return srv_mod.AlbedoWorkerServer(sock, allow_exec_safe=True, quiet=True)


def _rpc(srv: srv_mod.AlbedoWorkerServer, method: str, **params):
    return srv._dispatch(method, params)


def _assert_close(a, b, tol=1e-4, msg=""):
    assert all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b)), f"{msg}: {a} != {b}"


def _inspect_blend_in_clean_subprocess(blend_path: str) -> dict:
    probe_code = (
        "import bpy, json\n"
        "mats = {}\n"
        "for m in bpy.data.materials:\n"
        "    bc = None\n"
        "    if m.node_tree:\n"
        "        bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)\n"
        "        if bsdf is not None:\n"
        "            bc = [round(float(x), 4) for x in bsdf.inputs['Base Color'].default_value[:4]]\n"
        "    mats[m.name] = bc\n"
        "out = {\n"
        "    'scenes': sorted(s.name for s in bpy.data.scenes),\n"
        "    'objects': sorted(o.name for o in bpy.data.objects),\n"
        "    'materials': mats,\n"
        "}\n"
        "print('W7_PROBE=' + json.dumps(out))\n"
    )
    proc = subprocess.run(
        [_blender_binary(), "--background", "--factory-startup", blend_path, "--python-expr", probe_code],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("W7_PROBE="):
            return json.loads(line[len("W7_PROBE=") :])
    raise AssertionError(f"Subprocess probe produced no JSON.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def _write_fixture_blend(path: str, *, prim: str, obj_name: str, color: list[float], lens: float = 50.0) -> None:
    _reset_blender_clean()
    srv = srv_mod.AlbedoWorkerServer(os.path.join(tempfile.gettempdir(), f"alb_fix_{os.getpid()}.sock"), quiet=True)
    _rpc(
        srv,
        "scene.apply_ir",
        session="default",
        ops=[
            {"op": "create_primitive", "mesh": prim, "name": obj_name, "size": 1.0, "location": [0, 0, 0.5]},
            {"op": "set_material_pbr", "material": "Paint", "object": obj_name, "base_color": color, "roughness": 0.3},
            {"op": "set_camera", "object": "Camera", "location": [0, -4, 1.5], "target": [0, 0, 0.5], "lens": lens, "active": True},
            {"op": "set_light", "object": "Key", "light_type": "AREA", "location": [2, -2, 3], "target": [0, 0, 0.5], "energy": 200.0},
        ],
    )
    sc = bpy.data.scenes[srv._sessions["default"].scene_name]
    render_engine.export_scene(sc, "blend", path)


def test_1_paint_collision_across_5_sessions() -> None:
    srv = _make_server()
    palette = [
        [0.01, 0.01, 0.01, 1.0],  # dark + high coat -> triggers COAT_GLARE_ON_DARK only here
        [0.9, 0.1, 0.1, 1.0],
        [0.1, 0.8, 0.2, 1.0],
        [0.1, 0.2, 0.95, 1.0],
        [0.95, 0.75, 0.05, 1.0],
    ]
    mat_ptrs: set[int] = set()
    phys_names: set[str] = set()
    commits: dict[str, str] = {}

    for i, col in enumerate(palette):
        sid = f"s{i}"
        _rpc(srv, "session.open", session=sid, reset=True)
        coat = 0.6 if i == 0 else 0.0
        _rpc(
            srv,
            "scene.apply_ir",
            session=sid,
            ops=[
                {"op": "create_primitive", "mesh": "cube", "name": f"Hero_{i}", "size": 1.0, "location": [0, 0, 0.5]},
                {
                    "op": "set_material_pbr",
                    "material": "Paint",
                    "object": f"Hero_{i}",
                    "base_color": col,
                    "roughness": 0.1 + 0.15 * i,
                    "coat_weight": coat,
                },
                {"op": "set_camera", "object": f"Cam_{i}", "location": [0, -4, 1.2], "target": [0, 0, 0.5], "active": True},
            ],
        )
        sc = bpy.data.scenes[srv._sessions[sid].scene_name]
        obj = sc.objects[f"Hero_{i}"]
        mat = obj.material_slots[0].material
        assert mat is not None
        assert len(mat.name.encode("utf-8")) <= 63, f"Material name >63 bytes: {mat.name}"
        assert get_material_logical_name(mat) == "Paint"
        mat_ptrs.add(mat.as_pointer())
        phys_names.add(mat.name)

        # Attach an independent custom shader node per session to prove node-tree isolation.
        nt = mat.node_tree
        val_node = nt.nodes.new("ShaderNodeValue")
        val_node.label = f"SessionNode_{i}"
        val_node.outputs[0].default_value = float(i)

        snap = _rpc(srv, "branch.snapshot", session=sid, label="init")
        commits[sid] = snap["commit_id"]

    assert len(mat_ptrs) == 5, f"Expected 5 distinct material datablocks, got {len(mat_ptrs)}"
    assert len(phys_names) == 5, f"Expected 5 distinct physical material names, got {phys_names}"

    # Verify all 5 sessions still inspect their own independent logical "Paint" & node values.
    for i, col in enumerate(palette):
        sid = f"s{i}"
        insp = _rpc(srv, "scene.inspect", session=sid, include_materials=True)
        mats = {m["name"]: m for m in insp["materials"]}
        assert list(mats.keys()) == ["Paint"], f"{sid} materials: {mats}"
        _assert_close(mats["Paint"]["base_color"], col, msg=f"{sid} Paint color leaked")
        assert abs(mats["Paint"]["roughness"] - (0.1 + 0.15 * i)) < 1e-3

        ver = _rpc(srv, "verify", session=sid, checks=["materials"])
        assert "Paint" in ver["materials"]["materials"], f"{sid} verify missing logical Paint"
        flags = ver["materials"]["materials"]["Paint"]["flags"]
        if i == 0:
            assert "COAT_GLARE_ON_DARK" in flags, f"Expected coat glare flag on s0, got {flags}"
        else:
            assert "COAT_GLARE_ON_DARK" not in flags, f"Unexpected coat glare flag on {sid}: {flags}"

        sc = bpy.data.scenes[srv._sessions[sid].scene_name]
        mat = sc.objects[f"Hero_{i}"].material_slots[0].material
        labels = [n.label for n in mat.node_tree.nodes if n.type == "VALUE"]
        assert labels == [f"SessionNode_{i}"], f"{sid} node tree leaked: {labels}"

    # Undo/diff isolation: mutate s2's Paint, diff shows logical "Paint", checkout restores only s2.
    _rpc(
        srv,
        "scene.apply_ir",
        session="s2",
        ops=[{"op": "set_material_pbr", "material": "Paint", "base_color": [0.5, 0.5, 0.5, 1.0]}],
    )
    snap2 = _rpc(srv, "branch.snapshot", session="s2", label="gray")
    diff = _rpc(srv, "branch.diff", session="s2", **{"from": commits["s2"], "to": snap2["commit_id"]})
    assert "Paint" in diff["materials_modified"], f"Expected logical Paint in diff: {diff}"
    _rpc(srv, "branch.checkout", session="s2", commit_id=commits["s2"])
    insp2 = _rpc(srv, "scene.inspect", session="s2", include_materials=True)
    _assert_close(insp2["materials"][0]["base_color"], palette[2], msg="s2 Paint checkout failed")
    for i in (0, 1, 3, 4):
        insp_o = _rpc(srv, "scene.inspect", session=f"s{i}", include_materials=True)
        _assert_close(insp_o["materials"][0]["base_color"], palette[i], msg=f"s{i} corrupted by s2 undo")

    # Closing s4 removes s4's scoped Paint without touching s0..s3.
    _rpc(srv, "session.close", session="s4")
    for i in range(4):
        insp_o = _rpc(srv, "scene.inspect", session=f"s{i}", include_materials=True)
        _assert_close(insp_o["materials"][0]["base_color"], palette[i], msg=f"s{i} corrupted by s4 close")

    print("PASS test_1_paint_collision_across_5_sessions")


def test_2_scoped_blend_export_in_clean_process(tmpdir: Path) -> None:
    srv = _make_server()
    palette = [
        [0.9, 0.1, 0.1, 1.0],
        [0.9, 0.5, 0.1, 1.0],
        [0.1, 0.85, 0.25, 1.0],  # export target
        [0.1, 0.3, 0.95, 1.0],
        [0.8, 0.1, 0.85, 1.0],
    ]
    for i, col in enumerate(palette):
        sid = f"exp_{i}"
        _rpc(srv, "session.open", session=sid, reset=True)
        _rpc(
            srv,
            "scene.apply_ir",
            session=sid,
            ops=[
                {"op": "create_primitive", "mesh": "cube", "name": f"Hero_{i}", "size": 1.0, "location": [0, 0, 0.5]},
                {"op": "set_material_pbr", "material": "Paint", "object": f"Hero_{i}", "base_color": col},
                {"op": "set_camera", "object": f"Cam_{i}", "location": [0, -4, 1.2], "target": [0, 0, 0.5], "active": True},
            ],
        )

    out_blend = str(tmpdir / "session2_only.blend")
    exp_res = _rpc(srv, "export", session="exp_2", format="blend", output_path=out_blend)
    assert exp_res["bytes"] > 0

    reopened = _inspect_blend_in_clean_subprocess(out_blend)
    assert reopened["scenes"] == ["albedo_sess_exp_2"], f"Leaked scenes: {reopened}"
    assert reopened["objects"] == ["Cam_2", "Hero_2"], f"Leaked objects: {reopened}"
    assert list(reopened["materials"].keys()) == ["Paint"], f"Leaked/unclean materials: {reopened}"
    _assert_close(reopened["materials"]["Paint"], palette[2], tol=1e-3, msg="Exported Paint color mismatch")

    # Verify live worker kept all 5 sessions intact with scoped names after export!
    for i, col in enumerate(palette):
        insp = _rpc(srv, "scene.inspect", session=f"exp_{i}", include_materials=True)
        _assert_close(insp["materials"][0]["base_color"], col, msg=f"Live exp_{i} altered by export")

    # Also test exporting a cloned session whose shared static mesh uses OBJECT-linked override!
    donor_blend = str(tmpdir / "donor_shared.blend")
    _write_fixture_blend(donor_blend, prim="cube", obj_name="SharedHero", color=[0.95, 0.05, 0.8, 1.0])
    srv2 = _make_server()
    _rpc(srv2, "session.open", session="donor", blend_path=donor_blend, reset=True)
    _rpc(srv2, "session.open", session="clone", blend_path=donor_blend, reset=False)
    _rpc(
        srv2,
        "scene.apply_ir",
        session="clone",
        ops=[{"op": "set_material_pbr", "material": "Paint", "base_color": [0.05, 0.9, 0.95, 1.0]}],
    )
    clone_out = str(tmpdir / "clone_only.blend")
    _rpc(srv2, "export", session="clone", format="blend", output_path=clone_out)
    clone_reopened = _inspect_blend_in_clean_subprocess(clone_out)
    assert len(clone_reopened["scenes"]) == 1
    assert list(clone_reopened["materials"].keys()) == ["Paint"], f"Shared-mesh leak: {clone_reopened}"
    _assert_close(clone_reopened["materials"]["Paint"], [0.05, 0.9, 0.95, 1.0], tol=1e-3, msg="Clone Paint mismatch")

    print("PASS test_2_scoped_blend_export_in_clean_process")


def test_3_alternating_open_two_blends(tmpdir: Path) -> None:
    blend_a = str(tmpdir / "proj_a.blend")
    blend_b = str(tmpdir / "proj_b.blend")
    _write_fixture_blend(blend_a, prim="cube", obj_name="ObjA", color=[0.95, 0.1, 0.1, 1.0], lens=35.0)
    _write_fixture_blend(blend_b, prim="uv_sphere", obj_name="ObjB", color=[0.1, 0.25, 0.95, 1.0], lens=85.0)

    srv = _make_server()
    res_a1 = _rpc(srv, "session.open", session="A1", blend_path=blend_a, reset=True)
    res_b1 = _rpc(srv, "session.open", session="B1", blend_path=blend_b, reset=True)
    res_a2 = _rpc(srv, "session.open", session="A2", blend_path=blend_a, reset=True)
    res_b2 = _rpc(srv, "session.open", session="B2", blend_path=blend_b, reset=True)

    for res in (res_a1, res_b1, res_a2, res_b2):
        assert res["load_mode"] == "libraries_load", res

    health = _rpc(srv, "health")
    assert {"default", "A1", "B1", "A2", "B2"}.issubset(set(health["sessions"])), health

    # Verify reset_all=True is refused while other sessions exist.
    try:
        _rpc(srv, "session.open", session="A1", blend_path=blend_a, reset=True, reset_all=True)
        raise AssertionError("Expected reset_all=True to be refused with active sibling sessions")
    except srv_mod._RpcError as err:
        assert err.code == -32602

    # Check contents and independent Paint colors across all 4 sessions.
    for sid, expected_obj, expected_col in (
        ("A1", "ObjA", [0.95, 0.1, 0.1, 1.0]),
        ("B1", "ObjB", [0.1, 0.25, 0.95, 1.0]),
        ("A2", "ObjA", [0.95, 0.1, 0.1, 1.0]),
        ("B2", "ObjB", [0.1, 0.25, 0.95, 1.0]),
    ):
        insp = _rpc(srv, "scene.inspect", session=sid, include_materials=True)
        obj_names = {o["name"] for o in insp["objects"]}
        assert any(n.startswith(expected_obj) for n in obj_names), f"{sid} missing {expected_obj}: {obj_names}"
        mats = {m["name"]: m for m in insp["materials"]}
        assert list(mats.keys()) == ["Paint"], f"{sid} mats: {mats}"
        _assert_close(mats["Paint"]["base_color"], expected_col, tol=1e-3, msg=f"{sid} Paint mismatch")

    # Verify sole-session reset_all=True still allows open_mainfile.
    for sid in ("A1", "B1", "A2", "B2"):
        _rpc(srv, "session.close", session=sid)
    sole_res = _rpc(srv, "session.open", session="default", blend_path=blend_a, reset=True, reset_all=True)
    assert sole_res["load_mode"] == "open_mainfile", sole_res

    print("PASS test_3_alternating_open_two_blends")


def test_4_independent_cameras_8_views_shared_meshes(tmpdir: Path) -> None:
    base_blend = str(tmpdir / "shared_views.blend")
    _write_fixture_blend(base_blend, prim="cube", obj_name="StaticMesh", color=[0.6, 0.6, 0.6, 1.0], lens=50.0)

    srv = _make_server()
    lenses = [24.0, 28.0, 35.0, 50.0, 70.0, 85.0, 105.0, 135.0]
    _rpc(srv, "session.open", session="view_0", blend_path=base_blend, reset=True)
    for i in range(1, 8):
        res = _rpc(srv, "session.open", session=f"view_{i}", blend_path=base_blend, reset=False)
        assert res["reused"] is True

    cam_ptrs: set[int] = set()
    mesh_ptrs: set[int] = set()
    for i, lens in enumerate(lenses):
        sid = f"view_{i}"
        sc = bpy.data.scenes[srv._sessions[sid].scene_name]
        cam_name = sc.camera.name
        _rpc(
            srv,
            "scene.apply_ir",
            session=sid,
            ops=[
                {
                    "op": "set_camera",
                    "object": cam_name,
                    "lens": lens,
                    "fstop": 1.4 + 0.5 * i,
                    "clip_end": 100.0 + 50.0 * i,
                }
            ],
        )
        cam_ptrs.add(sc.camera.data.as_pointer())
        mesh_obj = next(o for o in sc.objects if o.type == "MESH")
        mesh_ptrs.add(mesh_obj.data.as_pointer())

    assert len(cam_ptrs) == 8, f"Expected 8 distinct camera datablocks, got {len(cam_ptrs)}"
    assert len(mesh_ptrs) == 1, f"Expected 1 shared static mesh datablock, got {len(mesh_ptrs)}"

    for i, lens in enumerate(lenses):
        sid = f"view_{i}"
        sc = bpy.data.scenes[srv._sessions[sid].scene_name]
        cd = sc.camera.data
        assert abs(cd.lens - lens) < 1e-3, f"{sid} lens leaked: {cd.lens} != {lens}"
        assert abs(cd.dof.aperture_fstop - (1.4 + 0.5 * i)) < 1e-3
        assert abs(cd.clip_end - (100.0 + 50.0 * i)) < 1e-3

    # Material edit in view_3 must NOT leak to other views and must KEEP static mesh shared!
    _rpc(
        srv,
        "scene.apply_ir",
        session="view_3",
        ops=[{"op": "set_material_pbr", "material": "Paint", "base_color": [0.95, 0.2, 0.05, 1.0]}],
    )
    mesh_ptrs_after_mat = set()
    for i in range(8):
        sc = bpy.data.scenes[srv._sessions[f"view_{i}"].scene_name]
        mesh_obj = next(o for o in sc.objects if o.type == "MESH")
        mesh_ptrs_after_mat.add(mesh_obj.data.as_pointer())
        insp = _rpc(srv, "scene.inspect", session=f"view_{i}", include_materials=True)
        expected = [0.95, 0.2, 0.05, 1.0] if i == 3 else [0.6, 0.6, 0.6, 1.0]
        _assert_close(insp["materials"][0]["base_color"], expected, tol=1e-3, msg=f"view_{i} mat leak")
    assert len(mesh_ptrs_after_mat) == 1, "Material edit unexpectedly duplicated shared static mesh"

    # Geometry mutation in view_7 must COW view_7's mesh without mutating view_0..view_6!
    sc7 = bpy.data.scenes[srv._sessions["view_7"].scene_name]
    mesh7_name = next(o.name for o in sc7.objects if o.type == "MESH")
    _rpc(
        srv,
        "scene.apply_ir",
        session="view_7",
        ops=[{"op": "create_primitive", "mesh": "uv_sphere", "name": mesh7_name, "radius": 0.7, "replace": True}],
    )
    sc0 = bpy.data.scenes[srv._sessions["view_0"].scene_name]
    mesh0 = next(o for o in sc0.objects if o.type == "MESH")
    mesh7 = next(o for o in sc7.objects if o.type == "MESH")
    assert mesh0.data.as_pointer() != mesh7.data.as_pointer(), "view_7 geometry edit did not COW mesh"
    assert len(mesh0.data.vertices) == 8, f"view_0 cube corrupted: {len(mesh0.data.vertices)} verts"
    assert len(mesh7.data.vertices) > 100

    print("PASS test_4_independent_cameras_8_views_shared_meshes")


def test_5_cycles_seed_independence(tmpdir: Path) -> None:
    srv = _make_server()
    _rpc(
        srv,
        "scene.apply_ir",
        session="seed_test",
        ops=[
            {"op": "create_primitive", "mesh": "cube", "name": "Cube", "size": 1.5, "location": [0, 0, 0.75]},
            {"op": "set_material_pbr", "material": "Matte", "object": "Cube", "base_color": [0.7, 0.4, 0.3, 1.0], "roughness": 0.8},
            {"op": "set_camera", "object": "Camera", "location": [2.2, -3.0, 2.0], "target": [0, 0, 0.75], "active": True},
            {"op": "set_light", "object": "Key", "light_type": "AREA", "size": 2.0, "location": [2.0, -1.5, 3.5], "target": [0, 0, 0.75], "energy": 120.0},
        ],
    )
    sc = bpy.data.scenes[srv._sessions["seed_test"].scene_name]
    sc.cycles.use_denoising = False
    sc.cycles.seed = 42

    p1 = str(tmpdir / "seed_11.exr")
    p2 = str(tmpdir / "seed_7777.exr")
    render_engine.render_scene(sc, res=(64, 64), samples=2, output_path=p1, seed=11)
    assert sc.cycles.seed == 42, "render_scene did not restore orig_seed"
    render_engine.render_scene(sc, res=(64, 64), samples=2, output_path=p2, seed=7777)
    assert sc.cycles.seed == 42, "render_scene did not restore orig_seed"

    a1 = load_image_rgba_f32(p1)
    a2 = load_image_rgba_f32(p2)
    diff_explicit = float(np.abs(a1[..., :3] - a2[..., :3]).max())
    assert diff_explicit > 1e-4, f"Explicit seed change returned identical pixels! max_diff={diff_explicit}"

    # Also test mutating scene.cycles.seed directly across consecutive calls without seed kwarg.
    p3 = str(tmpdir / "direct_seed_1.exr")
    p4 = str(tmpdir / "direct_seed_2.exr")
    sc.cycles.seed = 101
    render_engine.render_scene(sc, res=(64, 64), samples=2, output_path=p3)
    sc.cycles.seed = 90909
    render_engine.render_scene(sc, res=(64, 64), samples=2, output_path=p4)
    a3 = load_image_rgba_f32(p3)
    a4 = load_image_rgba_f32(p4)
    diff_direct = float(np.abs(a3[..., :3] - a4[..., :3]).max())
    assert diff_direct > 1e-4, f"Direct seed change returned identical pixels! max_diff={diff_direct}"

    print(f"PASS test_5_cycles_seed_independence (explicit_diff={diff_explicit:.5f}, direct_diff={diff_direct:.5f})")


def test_6_subframes_and_refine_guard(tmpdir: Path) -> None:
    srv = _make_server()
    _rpc(
        srv,
        "scene.apply_ir",
        session="sref",
        ops=[
            {"op": "create_primitive", "mesh": "cube", "name": "Cube", "size": 1.2, "location": [0, 0, 0.6]},
            {"op": "set_material_pbr", "material": "M", "object": "Cube", "base_color": [0.8, 0.2, 0.15, 1.0], "roughness": 0.4},
            {"op": "set_camera", "object": "Camera", "location": [2.0, -3.5, 1.8], "target": [0, 0, 0.6], "active": True},
            {"op": "set_light", "object": "Key", "light_type": "AREA", "location": [2, -2, 3], "target": [0, 0, 0.6], "energy": 180.0},
        ],
    )
    sc = bpy.data.scenes[srv._sessions["sref"].scene_name]

    # Part A: Deterministic env-guard test (works with or without MetalFX SDK).
    seen_envs: list[dict[str, str | None]] = []

    def _fake_render(**_kwargs):
        seen_envs.append(
            {
                "CYCLES_ALBEDO_METALFX_SUBFRAMES": os.environ.get("CYCLES_ALBEDO_METALFX_SUBFRAMES"),
                "CYCLES_ALBEDO_METALFX_UPSCALE": os.environ.get("CYCLES_ALBEDO_METALFX_UPSCALE"),
                "CYCLES_ALBEDO_METALFX_TEMPORAL": os.environ.get("CYCLES_ALBEDO_METALFX_TEMPORAL"),
                "CYCLES_ALBEDO_METALFX_RESET": os.environ.get("CYCLES_ALBEDO_METALFX_RESET"),
                "CYCLES_ALBEDO_SHM_OUT": os.environ.get("CYCLES_ALBEDO_SHM_OUT"),
                "ALBEDO_METALFX_SUBFRAMES": os.environ.get("ALBEDO_METALFX_SUBFRAMES"),
            }
        )
        # Write dummy valid ALBEDO01 SHM matching border crop so no fallback EXR render runs.
        shm_p = os.environ.get("CYCLES_ALBEDO_SHM_OUT")
        if shm_p:
            import struct
            from albedo_worker.shm import DTYPE_F32, HEADER_FMT, SHM_MAGIC
            rx = np.float32(sc.render.resolution_x)
            ry = np.float32(sc.render.resolution_y)
            x0 = int(np.float32(sc.render.border_min_x) * rx)
            x1 = int(np.float32(sc.render.border_max_x) * rx)
            y0 = int(np.float32(sc.render.border_min_y) * ry)
            y1 = int(np.float32(sc.render.border_max_y) * ry)
            bw = max(1, x1 - x0)
            bh = max(1, y1 - y0)
            payload = np.full((bh, bw, 4), 0.25, dtype=np.float32).tobytes()
            with open(shm_p, "wb") as fh:
                fh.write(struct.pack(HEADER_FMT, SHM_MAGIC, bw, bh, 4, DTYPE_F32, len(payload)))
                fh.write(payload)

    yy, xx = np.mgrid[0:128, 0:128]
    base_rgba = np.zeros((128, 128, 4), dtype=np.float32)
    base_rgba[..., 0] = ((xx > 32) & (xx < 96) & (yy > 32) & (yy < 96)).astype(np.float32)
    base_rgba[..., 3] = 1.0

    prev_env = {
        "CYCLES_ALBEDO_METALFX_SUBFRAMES": "4",
        "CYCLES_ALBEDO_METALFX_UPSCALE": "2.0",
        "CYCLES_ALBEDO_METALFX_RESET": "0",
        "ALBEDO_METALFX_SUBFRAMES": "4",
        "CYCLES_ALBEDO_SHM_OUT": "/tmp/caller_sentinel.shm",
    }
    saved = {k: os.environ.get(k) for k in prev_env}
    try:
        os.environ.update(prev_env)

        class _FakeRenderOps:
            render = staticmethod(_fake_render)

        class _FakeOps:
            render = _FakeRenderOps()

        class _FakeBpy:
            ops = _FakeOps()

            def __getattr__(self, name: str):
                return getattr(bpy, name)

        with mock.patch.object(selective_refine, "bpy", _FakeBpy()):
            _, tele = selective_refine.run_selective_native_refinement(
                scene=sc,
                base_rgba=base_rgba,
                output_w=128,
                output_h=128,
                refine_fraction=0.25,
                refine_samples=4,
                denoiser="metalfx_1x",
            )
        assert tele["boxes_rendered"] >= 1, tele
        assert len(seen_envs) == tele["boxes_rendered"], f"seen={len(seen_envs)} tele={tele}"
        for snap in seen_envs:
            assert snap["CYCLES_ALBEDO_METALFX_SUBFRAMES"] == "1", snap
            assert snap["ALBEDO_METALFX_SUBFRAMES"] == "1", snap
            assert snap["CYCLES_ALBEDO_METALFX_UPSCALE"] == "1.0", snap
            assert snap["CYCLES_ALBEDO_METALFX_TEMPORAL"] == "0", snap
            assert snap["CYCLES_ALBEDO_METALFX_RESET"] == "1", snap
            assert snap["CYCLES_ALBEDO_SHM_OUT"] and snap["CYCLES_ALBEDO_SHM_OUT"] != "/tmp/caller_sentinel.shm", snap
        # Assert exact restoration in finally!
        for k, v in prev_env.items():
            assert os.environ.get(k) == v, f"Env {k} not restored: {os.environ.get(k)} != {v}"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # Part B: Light live turbo smoke test combining subframes=4 + refine_fraction=0.25 (256x256, 4spp).
    out_png = str(tmpdir / "turbo_sub4_ref25.png")
    res = turbo_render.render_turbo(
        sc,
        res=(256, 256),
        samples=4,
        scale=0.5,
        backend="inprocess_metalfx",
        subframes=4,
        refine_fraction=0.25,
        refine_samples=4,
        output_path=out_png,
    )
    assert os.path.isfile(out_png) and os.path.getsize(out_png) > 0, res
    assert os.environ.get("CYCLES_ALBEDO_METALFX_SUBFRAMES") is None
    assert os.environ.get("CYCLES_ALBEDO_SHM_OUT") is None

    print(f"PASS test_6_subframes_and_refine_guard (backend={res['backend_used']}, total_ms={res['total_ms']})")


def test_7_smart_oracle_filtering() -> None:
    srv = _make_server()
    _rpc(
        srv,
        "scene.apply_ir",
        session="ora",
        ops=[
            {"op": "create_primitive", "mesh": "uv_sphere", "name": "Eyeball", "radius": 0.4, "location": [0, 0, 1.0]},
            {"op": "set_material_pbr", "material": "Sclera", "object": "Eyeball", "base_color": [0.9, 0.9, 0.9, 1.0]},
            {"op": "create_primitive", "mesh": "uv_sphere", "name": "Cornea", "radius": 0.55, "location": [0, 0, 1.0]},
            {
                "op": "set_material_pbr",
                "material": "CorneaGlass",
                "object": "Cornea",
                "base_color": [1.0, 1.0, 1.0, 1.0],
                "roughness": 0.02,
                "transmission_weight": 0.98,
            },
            # Oversized backdrop mesh without floor/backdrop keyword, marked via role="backdrop".
            {
                "op": "create_primitive",
                "mesh": "cube",
                "name": "RearPanel",
                "size": 20.0,
                "location": [0, 15.0, 10.0],
                "role": "backdrop",
            },
            {"op": "set_camera", "object": "Camera", "location": [0, -5.0, 1.0], "target": [0, 0, 1.0], "lens": 50.0, "active": True},
        ],
    )
    sc = bpy.data.scenes[srv._sessions["ora"].scene_name]
    rep = oracles.verify_scene(sc, checks=["visibility", "framing"])
    vis_codes = {i["code"] for i in rep["issues"] if i.get("object") == "Eyeball"}
    assert "BURIED_OBJECT" not in vis_codes and "CAMERA_OCCLUDED" not in vis_codes, rep["issues"]
    frame_codes = {i["code"] for i in rep["issues"]}
    assert "FRAMING_CLIPPED" not in frame_codes, f"Backdrop should be excluded from framing: {rep['issues']}"

    # Confirm opaque shell DOES still flag Eyeball as buried.
    _rpc(
        srv,
        "scene.apply_ir",
        session="ora",
        ops=[{"op": "set_material_pbr", "material": "CorneaGlass", "transmission_weight": 0.0}],
    )
    rep_opaque = oracles.verify_scene(sc, checks=["visibility"])
    opaque_codes = {i["code"] for i in rep_opaque["issues"] if i.get("object") == "Eyeball"}
    assert "BURIED_OBJECT" in opaque_codes, f"Opaque shell should bury Eyeball: {rep_opaque['issues']}"

    # Also test explicit backdrop_objects argument for untagged mesh.
    sc.objects["RearPanel"].pop("albedo_role", None)
    rep_untagged = oracles.verify_scene(sc, checks=["framing"])
    assert any(i["code"] == "FRAMING_CLIPPED" for i in rep_untagged["issues"]), rep_untagged["issues"]
    rep_explicit = _rpc(srv, "verify", session="ora", checks=["framing"], backdrop_objects=["RearPanel"])
    assert not any(i["code"] == "FRAMING_CLIPPED" for i in rep_explicit["issues"]), rep_explicit["issues"]

    print("PASS test_7_smart_oracle_filtering")


def test_8_incremental_engine_optional_hook() -> None:
    calls: list[tuple] = []
    fake_mod = types.ModuleType("albedo_worker.incremental_engine")

    def fake_register(handlers, _server):
        handlers["render.relight_batch"] = lambda params: {"ok": True, "kind": "relight", "params": params}

    def fake_residual(scene, params, *, session_id="default", scene_revision=1, apply_ir_fn=None):
        calls.append(("residual", scene.name, session_id, scene_revision, callable(apply_ir_fn)))
        return {"ok": True, "kind": "residual"}

    def fake_clear(session_id=None):
        calls.append(("clear", session_id))

    fake_mod.register_incremental_handlers = fake_register
    fake_mod.render_relight_batch = lambda *_a, **_kw: {"ok": True}
    fake_mod.render_residual_edit = fake_residual
    fake_mod.clear_incremental_cache = fake_clear

    prev_mod = sys.modules.get("albedo_worker.incremental_engine")
    try:
        sys.modules["albedo_worker.incremental_engine"] = fake_mod
        import importlib
        reloaded = importlib.reload(srv_mod)
        _reset_blender_clean()
        srv = reloaded.AlbedoWorkerServer(
            os.path.join(tempfile.gettempdir(), f"alb_inc_{os.getpid()}.sock"),
            quiet=True,
        )
        r1 = reloaded.AlbedoWorkerServer._dispatch(srv, "render.relight_batch", {"lights": 2})
        assert r1 == {"ok": True, "kind": "relight", "params": {"lights": 2}}, r1
        r2 = reloaded.AlbedoWorkerServer._dispatch(srv, "render.residual_edit", {"ops": []})
        assert r2["ok"] is True and r2["kind"] == "residual", r2
        reloaded.AlbedoWorkerServer._dispatch(srv, "session.close", {"session": "default"})
        assert any(c[0] == "residual" and c[4] is True for c in calls), calls
        assert ("clear", "default") in calls, calls
    finally:
        if prev_mod is None:
            sys.modules.pop("albedo_worker.incremental_engine", None)
        else:
            sys.modules["albedo_worker.incremental_engine"] = prev_mod
        import importlib
        importlib.reload(srv_mod)

    print("PASS test_8_incremental_engine_optional_hook")


def test_9_donor_cow_and_branch_checkout_isolation(tmpdir: Path) -> None:
    """Regression for P0 #3: donor writes after clone & branch.checkout COW shared materials."""
    base_blend = str(tmpdir / "donor_cow.blend")
    blue = [0.2, 0.4, 0.9, 1.0]
    red = [0.95, 0.1, 0.1, 1.0]
    yellow = [0.9, 0.85, 0.1, 1.0]
    _write_fixture_blend(base_blend, prim="cube", obj_name="SharedCube", color=blue, lens=50.0)

    srv = _make_server()
    _rpc(srv, "session.open", session="donor", blend_path=base_blend, reset=True)
    _rpc(srv, "session.open", session="clone", blend_path=base_blend, reset=False)

    # Donor mutates its own-tagged material AFTER clone inherited it -> must COW donor!
    _rpc(
        srv,
        "scene.apply_ir",
        session="donor",
        ops=[{"op": "set_material_pbr", "material": "Paint", "base_color": red}],
    )
    insp_d = _rpc(srv, "scene.inspect", session="donor", include_materials=True)
    insp_c = _rpc(srv, "scene.inspect", session="clone", include_materials=True)
    _assert_close(insp_d["materials"][0]["base_color"], red, tol=1e-3, msg="donor Paint write failed")
    _assert_close(insp_c["materials"][0]["base_color"], blue, tol=1e-3, msg="donor write leaked into clone!")

    sc_d = bpy.data.scenes[srv._sessions["donor"].scene_name]
    sc_c = bpy.data.scenes[srv._sessions["clone"].scene_name]
    obj_d = next(o for o in sc_d.objects if o.type == "MESH")
    obj_c = next(o for o in sc_c.objects if o.type == "MESH")
    assert obj_d.data.as_pointer() == obj_c.data.as_pointer(), "Shared static mesh unexpectedly duplicated"
    assert obj_d.material_slots[0].link == "OBJECT", f"Expected OBJECT link on donor, got {obj_d.material_slots[0].link}"
    assert obj_d.material_slots[0].material.as_pointer() != obj_c.material_slots[0].material.as_pointer()

    # Branch checkout on shared material: snapshot blue, mutate to yellow, clone inherits yellow,
    # then donor checks out blue -> clone MUST remain yellow!
    _rpc(srv, "session.open", session="donor2", blend_path=base_blend, reset=True)
    snap_blue = _rpc(srv, "branch.snapshot", session="donor2", label="blue")
    _rpc(
        srv,
        "scene.apply_ir",
        session="donor2",
        ops=[{"op": "set_material_pbr", "material": "Paint", "base_color": yellow}],
    )
    # Close earlier sessions using base_blend so clone2 clones donor2 specifically.
    _rpc(srv, "session.close", session="donor")
    _rpc(srv, "session.close", session="clone")
    _rpc(srv, "session.open", session="clone2", blend_path=base_blend, reset=False)
    insp_c2_pre = _rpc(srv, "scene.inspect", session="clone2", include_materials=True)
    _assert_close(insp_c2_pre["materials"][0]["base_color"], yellow, tol=1e-3, msg="clone2 did not inherit yellow")

    _rpc(srv, "branch.checkout", session="donor2", commit_id=snap_blue["commit_id"])
    insp_d2 = _rpc(srv, "scene.inspect", session="donor2", include_materials=True)
    insp_c2 = _rpc(srv, "scene.inspect", session="clone2", include_materials=True)
    _assert_close(insp_d2["materials"][0]["base_color"], blue, tol=1e-3, msg="donor2 checkout failed")
    _assert_close(insp_c2["materials"][0]["base_color"], yellow, tol=1e-3, msg="branch.checkout leaked into clone2!")

    sc_d2 = bpy.data.scenes[srv._sessions["donor2"].scene_name]
    sc_c2 = bpy.data.scenes[srv._sessions["clone2"].scene_name]
    mesh_d2 = next(o for o in sc_d2.objects if o.type == "MESH")
    mesh_c2 = next(o for o in sc_c2.objects if o.type == "MESH")
    assert mesh_d2.data.as_pointer() == mesh_c2.data.as_pointer(), "branch.checkout unexpectedly unshared mesh"

    # Also verify incremental_engine material undo/restore preserves shared mesh & donor isolation (P1 #8).
    from albedo_worker import incremental_engine as inc_mod
    from albedo_worker.scene_ir import apply_ir as sc_apply_ir

    mat_ops = [{"op": "set_material_pbr", "material": "Paint", "base_color": [0.05, 0.95, 0.25, 1.0]}]
    _kind, _reason, aff, _ml = inc_mod._classify_ops(sc_c2, sc_c2.camera, mat_ops)
    assert mesh_c2.name in aff, f"Logical material match missed cloned mesh: {aff}"
    undo = inc_mod._capture_undo_state(sc_c2, mat_ops, aff)
    try:
        sc_apply_ir(sc_c2, ops=mat_ops)
        insp_c2_mut = _rpc(srv, "scene.inspect", session="clone2", include_materials=True)
        _assert_close(insp_c2_mut["materials"][0]["base_color"], [0.05, 0.95, 0.25, 1.0], tol=1e-3)
        insp_d2_still = _rpc(srv, "scene.inspect", session="donor2", include_materials=True)
        _assert_close(insp_d2_still["materials"][0]["base_color"], blue, tol=1e-3, msg="clone2 edit leaked to donor2")
    finally:
        inc_mod._restore_undo_state(sc_c2, undo, remove_created=True)
        undo.cleanup()
    insp_c2_rest = _rpc(srv, "scene.inspect", session="clone2", include_materials=True)
    _assert_close(insp_c2_rest["materials"][0]["base_color"], yellow, tol=1e-3, msg="clone2 undo restore failed")
    assert mesh_d2.data.as_pointer() == mesh_c2.data.as_pointer(), "undo restore unexpectedly unshared mesh"

    print("PASS test_9_donor_cow_and_branch_checkout_isolation")


def main() -> None:
    tmpdir = Path(tempfile.mkdtemp(prefix="albedo_w7_tests_"))
    try:
        test_1_paint_collision_across_5_sessions()
        test_2_scoped_blend_export_in_clean_process(tmpdir)
        test_3_alternating_open_two_blends(tmpdir)
        test_4_independent_cameras_8_views_shared_meshes(tmpdir)
        test_5_cycles_seed_independence(tmpdir)
        test_6_subframes_and_refine_guard(tmpdir)
        test_7_smart_oracle_filtering()
        test_8_incremental_engine_optional_hook()
        test_9_donor_cow_and_branch_checkout_isolation(tmpdir)
        print("ALL_WAVE7_ISOLATION_TESTS_PASSED")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
