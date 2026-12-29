"""Turn the Jozi dusk street fixture into an editable 120-frame Cycles shot.

    "$BLENDER" -b -t 2 --factory-startup --disable-autoexec --python-exit-code 1 \
        -P tests/build_jozi_film_v2.py -- --source jozi_street_shot.blend \
        --out jozi_film_v2.blend

The original street, glass, puddles, lamps, sign and skyline remain editable.
The companion .json records the source hash and projected reveal coordinates
after reopening. Run with --verify instead of --source to repeat those checks.
For example, to render selected frames on a configured Metal machine use

    "$BLENDER" -b jozi_film_v2.blend -o "//film_####" -F OPEN_EXR \
        -f 1,6..12,21,26,36,72,96..98 -- --cycles-device METAL

The geometric checks locate possible history errors. Image quality still needs
comparison with independently rendered reference frames, especially reflections.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


END = 120
CUT = 97
FPS = 24
TARGET = (11.10, 15.0, 0.96)
REQUIRED = (
    "Hero_Car", "Street_Rain_Puddles", "Storefront_Glass", "Sign_Neon_Text",
    "Street_Lamps", "Light_Sign_Neon", "Cam_Street_Storefront", "Cam_Skyline_Cut",
    *(f"Jacaranda_Tree_{i:02d}" for i in range(1, 7)),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def interpolation(owner, mode, hold=None):
    """Change only the channel bag belonging to this animation slot."""
    animation = owner.animation_data
    for layer in animation.action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(animation.action_slot)
            if bag is None:
                continue
            for curve in bag.fcurves:
                for point in curve.keyframe_points:
                    point.interpolation = "CONSTANT" if point.co.x == hold else mode
                curve.update()


def film_camera(scene, collection):
    camera = bpy.data.objects.new("Cam_Film", bpy.data.cameras.new("Cam_Film"))
    collection.objects.link(camera)
    scene.camera = camera
    camera.data.clip_end = 4000
    camera.data.lens = 26
    camera.data.sensor_width = 36
    # Keep a single active camera for renderers which resolve it at frame one.
    # No interpolation across the edit, even when evaluated at subframes.
    crane = [
        (1, (-4.2, 2.3, 0.85), (6.4, 14.6, 2.15)),
        (24, (-3.7, 3.3, 1.35), (6.0, 17.0, 3.15)),
        (48, (-2.4, 6.0, 3.6), (3.7, 25.0, 6.2)),
        (72, (-0.8, 10.8, 13.5), (1.8, 65.0, 22.0)),
        (CUT - 1, (0.8, 19.0, 34.0), (2.0, 170.0, 53.0)),
    ]
    # Bake the look direction, avoiding a tracking constraint that might
    # follow a different dependency graph after a file is linked elsewhere.
    for frame, eye, aim in crane:
        camera.location = eye
        camera.rotation_euler = (Vector(aim) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
        camera.keyframe_insert("location", frame=frame)
        camera.keyframe_insert("rotation_euler", frame=frame)
    skyline = scene.objects["Cam_Skyline_Cut"]
    for frame, shift in [(CUT, (0, 0, 0)), (END, (6, 3, 1.5))]:
        camera.location = skyline.location + Vector(shift)
        camera.rotation_euler = skyline.rotation_euler
        camera.keyframe_insert("location", frame=frame)
        camera.keyframe_insert("rotation_euler", frame=frame)
    interpolation(camera, "BEZIER", hold=CUT - 1)
    for frame, lens in [(1, 26), (CUT - 1, 26), (CUT, skyline.data.lens), (END, skyline.data.lens)]:
        camera.data.lens = lens
        camera.data.keyframe_insert("lens", frame=frame)
    interpolation(camera.data, "CONSTANT")


def separate_brakes(wheel, collection):
    """Keep the red caliper fixed to the axle when the rim rolls."""
    mesh = wheel.data
    brake = mesh.materials.find("Mat_Hero_Car_Caliper")
    require(brake >= 0, "Missing caliper material")
    for retain in (True, False):
        bm = bmesh.new()
        bm.from_mesh(mesh)
        remove = [face for face in bm.faces if (face.material_index == brake) != retain]
        bmesh.ops.delete(bm, geom=remove, context="FACES")
        if retain:
            caliper = bpy.data.meshes.new(wheel.name + "_Brake")
            for material in mesh.materials:
                caliper.materials.append(material)
            bm.to_mesh(caliper)
            obj = bpy.data.objects.new(caliper.name, caliper)
            collection.objects.link(obj)
            obj.parent = wheel.parent
            obj.location = wheel.location
        else:
            bm.to_mesh(mesh)
        bm.free()


def traffic(scene, collection):
    hero = scene.objects["Hero_Car"]
    wheels = [child for child in hero.children if "_Wheel_" in child.name]
    require(len(wheels) == 4, "Expected the four original wheels")
    for wheel in wheels:
        separate_brakes(wheel, collection)
    # Share mesh data including the glass and wheels. Only the taxi's paint
    # and moving light sources have independent data.
    taxi = hero.copy()
    taxi.name = "Taxi_Car"
    collection.objects.link(taxi)
    paint = hero.material_slots[0].material.copy()
    paint.name = "Mat_Taxi_Gold"
    bsdf = next(n for n in paint.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.86, 0.32, 0.016, 1)
    taxi.material_slots[0].link = "OBJECT"
    taxi.material_slots[0].material = paint
    taxi.rotation_euler.z = math.pi
    for original in hero.children:
        child = original.copy()
        child.name = original.name.replace("Hero_Car", "Taxi_Car")
        child.parent = taxi
        if child.type == "LIGHT":
            child.data = original.data.copy()
        collection.objects.link(child)
    # Local forward is +Y for each rig. The camera lifts above oncoming
    # traffic before it crosses the centreline.
    for car, x, y, speed in ((hero, 3.2, 8.6, 9.6), (taxi, -2.1, 34, -8.0)):
        rolling = [obj for obj in car.children if "_Wheel_" in obj.name and not obj.name.endswith("_Brake")]
        require(len(rolling) == 4, "Missing wheel animation target")
        for frame in (1, END):
            travel = speed * (frame - 1) / FPS
            car.location = (x, y + travel, 0)
            car.keyframe_insert("location", frame=frame)
            for wheel in rolling:
                wheel.rotation_euler.x = -abs(travel) / wheel.location.z
                wheel.keyframe_insert("rotation_euler", index=0, frame=frame)
        for obj in [car, *rolling]:
            interpolation(obj, "LINEAR")


def gusts(scene):
    """Bend branches with stable topology and a different phase per tree."""
    for index in range(1, 7):
        tree = scene.objects[f"Jacaranda_Tree_{index:02d}"]
        basis = tree.shape_key_add(name="Basis")
        wind = tree.shape_key_add(name="Crosswind")
        wind.slider_min = -1
        for vertex, bent in zip(basis.data, wind.data):
            x, y, z = vertex.co
            weight = min(1.0, max(0.0, (z - 1.5) / 5.0)) ** 2
            bent.co.x += weight * (0.22 + 0.045 * math.sin(2 * y + z))
            bent.co.y += weight * 0.09 * math.cos(1.5 * x + z)
        for frame in range(1, END + 6, 6):
            phase = index * 0.71
            wind.value = 0.7 * math.sin(frame / 8 + phase) + 0.25 * math.sin(frame / 3 + phase)
            wind.keyframe_insert("value", frame=frame)


def neon(scene, collection):
    # Concentric luminous record in the central window bay, behind both
    # sides of the storefront glazing. The centre is an explicit ray target.
    mesh = bpy.data.meshes.new("Window_Record")
    vertices = [(0, 0, 0)]
    faces = []
    slots = []
    count = 96
    for ring, (radius, slot) in enumerate(((0.115, 1), (0.28, 0), (0.30, 2), (0.37, 0), (0.40, 1))):
        vertices.extend((0, radius * math.cos(math.tau * i / count),
                         radius * math.sin(math.tau * i / count)) for i in range(count))
        for i in range(count):
            a = 1 + ring * count + i
            b = 1 + ring * count + (i + 1) % count
            faces.append((0, b, a) if not ring else (a - count, b - count, b, a))
            slots.append(slot)
    mesh.from_pydata(vertices, [], faces)
    for name in ("Mat_Sign_Backing", "Mat_Sign_Neon_Emitter", "Mat_Sign_Neon_Crimson"):
        mesh.materials.append(bpy.data.materials[name])
    mesh.polygons.foreach_set("material_index", slots)
    mesh.update()
    record = bpy.data.objects.new(mesh.name, mesh)
    record.location = TARGET
    collection.objects.link(record)
    # A separate change following the moving occluder tests stale illumination.
    light = scene.objects["Light_Sign_Neon"].data
    energy = light.energy
    materials = [bpy.data.materials[name] for name in ("Mat_Sign_Neon_Emitter", "Mat_Sign_Neon_Crimson")]
    sockets = [next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
               .inputs["Emission Strength"] for mat in materials]
    original = [socket.default_value for socket in sockets]
    for frame, factor in ((21, 1), (26, 0.12), (31, 0.12), (36, 1)):
        light.energy = energy * factor
        light.keyframe_insert("energy", frame=frame)
        for socket, strength in zip(sockets, original):
            socket.default_value = strength * factor
            socket.keyframe_insert("default_value", frame=frame)


def build(scene):
    require(all(name in scene.objects for name in REQUIRED), "Expected original Jozi street shot")
    require("Cam_Film" not in scene.objects, "Source already animated")
    scene.name = "Jozi_Film_v2"
    scene.frame_start, scene.frame_end = 1, END
    scene.render.fps, scene.render.fps_base = FPS, 1
    scene.render.filepath = "//frames/jozi_####"
    scene.render.use_motion_blur = False
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 2026
    scene["cut_frames"] = [CUT]
    collection = bpy.data.collections.new("Film_v2")
    scene.collection.children.link(collection)
    film_camera(scene, collection)
    traffic(scene, collection)
    gusts(scene)
    neon(scene, collection)
    for frame, name in [(1, "Street"), (21, "Dim"), (26, "Dimmed"), (36, "Restore"),
                        (48, "Crane"), (CUT, "CUT_Skyline")]:
        scene.timeline_markers.new(name, frame=frame)
    scene.frame_set(1)


def verify(scene):
    require(scene.camera.name == "Cam_Film", "Lost active film camera")
    require(scene.frame_end == END and list(scene["cut_frames"]) == [CUT], "Invalid cut metadata")
    require(all(name in scene.objects for name in REQUIRED), "Missing fixture geometry")
    target = scene.objects["Window_Record"].matrix_world.translation
    trace = []
    reveal = None
    width = scene.render.resolution_x
    height = scene.render.resolution_y
    for frame in range(1, 21):
        scene.frame_set(frame)
        origin = scene.camera.matrix_world.translation
        screen = world_to_camera_view(scene, scene.camera, target)
        require(0 < screen.x < 1 and 0 < screen.y < 1 and screen.z > 0, "Target left the frame")
        graph = bpy.context.evaluated_depsgraph_get()
        ray = target - origin
        hit, _, _, _, obj, _ = scene.ray_cast(graph, origin, ray.normalized(), distance=ray.length + 0.01)
        require(hit and (obj.name.startswith("Hero_Car") or obj.name == "Storefront_Glass"),
                f"Unexpected occluder at {frame}: {obj}")
        if obj.name == "Storefront_Glass":
            reveal = reveal or frame
        else:
            require(reveal is None, "Unexpected second occlusion")
        trace.append({"frame": frame, "x": int(width * screen.x), "y": int(height * (1 - screen.y)),
                      "first_surface": obj.name})
    require(reveal is not None and 1 < reveal < 20, "Missing car-to-window reveal")
    scene.frame_set(CUT - 1)
    before = scene.camera.matrix_world.copy()
    scene.frame_set(CUT - 1, subframe=0.9)
    require(before == scene.camera.matrix_world, "Interpolated camera across cut")
    scene.frame_set(CUT)
    after = scene.camera.matrix_world.copy()
    require((after.translation - before.translation).length > 100, "Lost cut")
    require(after == scene.objects["Cam_Skyline_Cut"].matrix_world, "Unexpected skyline view")
    scene.frame_set(1)
    return {"source_sha256": scene["source_sha256"], "frames": END, "fps": FPS, "cut": CUT,
            "resolution": [width, height], "reveal": reveal, "target_pixels_top_left": trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--out", required=True, type=Path, help="Film .blend to create or verify")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    out = args.out.expanduser().resolve()
    require(out.suffix == ".blend", "Output must have .blend suffix")
    manifest = out.with_suffix(".json")
    if args.source:
        source = args.source.expanduser().resolve(strict=True)
        require(not out.exists() and not manifest.exists(), "Choose a fresh output path")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
        scene = bpy.context.scene
        scene["source_sha256"] = digest
        build(scene)
        preview = verify(scene)
        scene.timeline_markers.new("Reveal", frame=preview["reveal"])
        out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True, check_existing=True)
    bpy.ops.wm.open_mainfile(filepath=str(out), load_ui=False, use_scripts=False)
    result = verify(bpy.context.scene)
    if args.source:
        require(result == preview, "Reveal trace changed on reopen")
        with manifest.open("x", encoding="utf8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")
    else:
        require(result == json.loads(manifest.read_text(encoding="utf8")), "Fixture trace changed")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
