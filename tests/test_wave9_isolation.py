"""Run in Blender background mode with --python-exit-code 1.

Build eight concurrent private projects, then inspect each exported file in a
fresh process. Include both the object slot and the material datablock itself.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_isolation_wave7 import _make_server, _rpc

PROBE = """
import json, bpy
sc = bpy.context.scene
ob, = [o for o in sc.objects if o.type == 'MESH']
m, = bpy.data.materials
bsdf, = [n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED']
assert ob.active_material == m
assert len(bpy.data.cameras) == len(bpy.data.meshes) == len(bpy.data.scenes) == 1
print('W9_REOPEN=' + json.dumps(dict(
    scene=sc.name, objects=sorted(bpy.data.objects.keys()), material=m.name,
    rgba=list(bsdf.inputs['Base Color'].default_value), lens=sc.camera.data.lens)))
"""


def run(directory):
    server = _make_server()
    expected = {}
    for i, lens in enumerate([24, 28, 35, 50, 70, 85, 105, 135]):
        name = f"private_{i}"
        rgba = [float(i >> bit & 1) * 0.75 + 0.125 for bit in range(3)] + [1.0]
        expected[name] = dict(scene=f"albedo_sess_{name}", objects=[f"Cam_{i}", f"Hero_{i}"],
                              material="Paint", rgba=rgba, lens=lens)
        _rpc(server, "session.open", session=name, reset=True)
        _rpc(server, "scene.apply_ir", session=name, ops=[
            dict(op="create_primitive", mesh="cube", name=f"Hero_{i}", size=1.0, location=[0, 0, 0.5]),
            dict(op="set_material_pbr", material="Paint", object=f"Hero_{i}", base_color=rgba),
            dict(op="set_camera", object=f"Cam_{i}", lens=lens, location=[0, -4, 1.2],
                 target=[0, 0, 0.5], active=True),
        ])
    observed = {}
    for name in reversed(expected):
        path = directory / f"{name}.blend"
        _rpc(server, "export", session=name, format="blend", output_path=str(path))
        probe = subprocess.run(
            [bpy.app.binary_path, "-b", "--factory-startup", "--disable-autoexec", "-t", "1",
             str(path), "--python-exit-code", "1", "--python-expr", PROBE],
            stdout=subprocess.PIPE, check=True, timeout=60, text=True)
        (record,) = [line.split("=", 1)[1] for line in probe.stdout.splitlines()
                     if line.startswith("W9_REOPEN=")]
        observed[name] = json.loads(record)
    mismatches = [name for name in expected if observed[name] != expected[name]]
    for name, spec in expected.items():
        scene = bpy.data.scenes[server._sessions[name].scene_name]
        mats = _rpc(server, "scene.inspect", session=name, include_materials=True)["materials"]
        if (len(mats) != 1 or mats[0]["name"] != spec["material"]
                or list(mats[0]["base_color"]) != spec["rgba"] or scene.camera.data.lens != spec["lens"]):
            mismatches.append(name)
    bleed = max(abs(x - y) for name, spec in expected.items()
                for x, y in zip(spec["rgba"], observed[name]["rgba"], strict=True))
    print("W9_ISOLATION=" + json.dumps(dict(reopened=observed, max_color_error=bleed,
                                            errors=len(set(mismatches)), failures=mismatches)))
    if mismatches:
        raise AssertionError(mismatches)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
