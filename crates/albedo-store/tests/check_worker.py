"""Worker checkpoint round trips on a real scene with an optional private Blender reopen.

Run with Python, or in a dedicated Blender process using --python-exit-code 1
--python crates/albedo-store/tests/check_worker.py -- --helper PATH --scene PATH.
The latter replaces the current scene.
"""

import argparse
from dataclasses import replace
import filecmp
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "worker"))
from albedo_worker.cow_store import Revision, Store, materialize, restore_private, scene_edit


def check_bindings(store, folder):
    """Two users of the same mesh, material and image in a private worker."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("Triangle")
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    mesh.from_pydata(vertices, [], [(0, 1, 2)])
    material = bpy.data.materials.new("Paint")
    material.use_nodes = True
    bsdf = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (1, 0, 0, 1)
    image = bpy.data.images.new("Pixels", width=2, height=2, alpha=True, float_buffer=True)
    image.generated_color = (0, 0, 0, 1)
    node = material.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    mesh.materials.append(material)
    for name in ("A", "B"):
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)

    path = folder / "fixture.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True, compress=False)
    base = store.checkpoint("fixture", path)
    edits = scene_edit("mesh", "A", [0, 0, 1, 1, 0, 0, 0, 1, 0])
    edits.update(scene_edit("material", "A", [0, 1, 0, 1], slot=0, node=bsdf.name))
    edits.update(scene_edit("texture", "A", [0, 0, 1, 1] * 4, slot=0, node=node.name))
    shader_name, image_name = bsdf.name, node.name
    store.commit("variant", edits, base=base)
    result = restore_private(store.read("variant"), folder / "restored.blend")
    a, b = result.objects["A"], result.objects["B"]
    assert a.data.vertices[0].co.z == 1 and b.data.vertices[0].co.z == 0
    nodes_a = a.material_slots[0].material.node_tree.nodes
    nodes_b = b.material_slots[0].material.node_tree.nodes
    assert tuple(nodes_a[shader_name].inputs["Base Color"].default_value) == (0, 1, 0, 1)
    assert tuple(nodes_b[shader_name].inputs["Base Color"].default_value) == (1, 0, 0, 1)
    assert nodes_a[image_name].image.pixels[2] == 1
    assert nodes_b[image_name].image.pixels[2] == 0
    return True


def run(helper, scene_path):
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(tmp, helper, "street")
        primary = store.checkpoint("primary", scene_path)
        director = store.commit("director", {"camera/lens_mm": b"51"}, base=primary)
        shared = store.read("director", share=director)
        assert shared.assets["camera/lens_mm"] is director.assets["camera/lens_mm"]
        wrong = {**director.assets, "camera/lens_mm": b"99"}
        for altered in (
            replace(director, assets=wrong),
            Revision(director.project, director.branch, director.root, wrong, director.hashes),
        ):
            for operation in (
                lambda: store.read("director", share=altered),
                lambda: store.commit("director", {}, base=altered),
            ):
                try:
                    operation()
                except ValueError:
                    continue
                raise AssertionError("mismatched local bytes accepted under a durable hash")
        assert store.read("director") == director
        resource = store.commit("test", {
            "mesh/car": b"vertex data", "texture/0": b"texels", "material/Paint": b"black",
        }, base=director)
        branch = store.commit("color", {"material/Paint": b"red"}, base=resource)
        assert branch.assets["mesh/car"] is resource.assets["mesh/car"]
        assert branch.assets["texture/0"] is resource.assets["texture/0"]
        assert resource.assets["material/Paint"] == b"black"
        second = store.commit("color", {"material/Paint": b"blue"}, base=branch)
        try:
            store.commit("color", {"material/Paint": b"green"}, base=branch)
        except RuntimeError as error:
            if "Conflict" not in str(error):
                raise
        else:
            raise AssertionError("stale write succeeded")
        assert store.read("color").root == second.root
        restarted = Store(tmp, helper, "street")
        restored = restarted.read("director")
        assert restored == director
        assert restarted.read("primary") == primary
        roundtrip = materialize(restored, Path(tmp) / "roundtrip.blend")
        assert filecmp.cmp(roundtrip, scene_path, shallow=False)
        report = {"roundtrip_equal": True, "stale_rejected": True,
                  "mismatched_revision_rejected": True, "director": director.root}
        if "bpy" in sys.modules:
            scene = restore_private(restored, Path(tmp) / "camera.blend")
            assert scene.camera.data.lens == 51.0
            report.update(objects=len(scene.objects), lens_mm=scene.camera.data.lens)
            assert len(scene.objects) > 0
            report["resource_isolation"] = check_bindings(restarted, Path(tmp))
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--helper", required=True)
    parser.add_argument("--scene", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    run(args.helper, args.scene)
