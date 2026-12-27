"""Compare two Blender 5.2 executables on a synthetic scene or a supplied .blend.

Each side starts a fresh factory process for startup and another for the probes.
The first render warms Cycles. Timed renders exclude EXR export and comparison.
PSNR uses a fixed peak of 1.0 on unclipped scene-linear RGB. Exact matches are
reported as "Infinity". Ratios are stock / patched, null for unusable divisors.
"""

import argparse
import ctypes
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from array import array
from pathlib import Path


PSNR_LIMIT = 42.0


def elapsed_ms(start):
    return (time.perf_counter() - start) * 1000


# These probes run inside each Blender process. Only the embedded interpreter
# needs Blender's modules.
def memory_reader():
    if sys.platform == "darwin":
        # rusage_info_v0: UUID, six counters, resident size, footprint, start/end.
        class Usage(ctypes.Structure):
            _fields_ = [("uuid", ctypes.c_uint8 * 16), ("counters", ctypes.c_uint64 * 6),
                        ("rss", ctypes.c_uint64), ("footprint", ctypes.c_uint64),
                        ("times", ctypes.c_uint64 * 2)]

        usage = Usage()
        query = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage

        def read():
            if query(os.getpid(), 0, ctypes.byref(usage)):
                raise OSError(ctypes.get_errno(), "proc_pid_rusage")
            return {"rss": usage.rss, "phys_footprint": usage.footprint}
    else:
        def read():
            # Current resident bytes, not the lifetime ru_maxrss high-water mark.
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            return {"rss": pages * os.sysconf("SC_PAGE_SIZE")}

    return read


def probe_cow(bpy):
    count = 500_000
    mesh = bpy.data.meshes.new("Shared attribute probe")
    mesh.vertices.add(count)
    attr = mesh.attributes.new("probe", "FLOAT_VECTOR", "POINT")
    buffer = array("f", [1.0, 2.0, 3.0]) * count
    attr.data.foreach_set("vector", buffer)
    # Touch every output page and warm the RNA path before sharing storage.
    attr.data.foreach_get("vector", buffer)
    copies = [mesh.copy() for _ in range(8)]
    sources = [copy.attributes["probe"].data for copy in copies]
    read = memory_reader()
    before = read()
    start = time.perf_counter()
    for data in sources:
        buffer[-1] = 0
        data.foreach_get("vector", buffer)
        if buffer[-1] != 3:
            raise ValueError("Incomplete shared attribute read")
    duration = elapsed_ms(start)
    after = read()
    for item in copies + [mesh]:
        bpy.data.meshes.remove(item)
    return {"vertices": count, "shared_copies": len(copies), "elapsed_ms": duration,
            "bytes_if_unshared": len(copies) * len(buffer) * buffer.itemsize,
            **{key + "_delta_bytes": after[key] - value for key, value in before.items()}}


def link(bpy, scene, data):
    obj = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(obj)
    return obj


def add_hair(bpy, scene):
    hair = bpy.data.hair_curves.new("Coated strands")
    link(bpy, scene, hair)
    hair.add_curves([4] * (200 * 160))
    xyz = array("f")
    for i in range(200 * 160):
        x, y = (i % 200 - 100) / 100, (i // 200 - 80) / 100
        for k in range(4):
            xyz.extend((x + 0.008 * k * math.sin(10 * y), y, 0.07 * k))
    hair.attributes["position"].data.foreach_set("vector", xyz)
    radius = hair.attributes.new("radius", "FLOAT", "POINT")
    radius.data.foreach_set("value", array("f", [0.003, 0.0025, 0.002, 0.0005]) * len(hair.curves))
    mat = bpy.data.materials.new("Coated hair")
    tree = mat.node_tree
    shader = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    shader.model = "CHIANG"
    shader.inputs["Coat"].default_value = 0.2
    tree.links.new(shader.outputs[0], tree.nodes.get("Material Output").inputs["Surface"])
    hair.materials.append(mat)
    hair.update_tag()
    return hair


def synthetic_scene(bpy, scene):
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    # Cross the 300-shader sorting threshold with distinct visible mesh faces.
    mesh = bpy.data.meshes.new("Shader grid")
    link(bpy, scene, mesh)
    points = [((x - 10) / 8, (y - 8) / 8, 0) for y in range(17) for x in range(21)]
    faces = [(i, i + 1, i + 22, i + 21) for i in range(21 * 16) if i % 21 < 20]
    mesh.from_pydata(points, [], faces)
    for i in range(len(faces)):
        mat = bpy.data.materials.new(f"Tile {i}")
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.08 + (i % 20) / 35, 0.2, 0.1 + i / 800, 1)
        mesh.materials.append(mat)
        mesh.polygons[i].material_index = i
    mesh.update()
    add_hair(bpy, scene)
    light = link(bpy, scene, bpy.data.lights.new("Key", "AREA"))
    light.location = (0, -1, 3)
    light.data.energy, light.data.size = 120, 3
    scene.camera = link(bpy, scene, bpy.data.cameras.new("Camera"))
    scene.camera.location = (0, -2.5, 3.8)
    scene.camera.rotation_euler = (-scene.camera.location).to_track_quat("-Z", "Y").to_euler()


def configure(bpy, scene, config):
    render = scene.render
    render.engine = "CYCLES"
    render.use_persistent_data = True
    render.use_border = render.use_multiview = False
    render.use_compositing = render.use_sequencer = False
    render.resolution_x, render.resolution_y = config["res"]
    render.resolution_percentage = 100
    render.image_settings.file_format = "OPEN_EXR"
    render.image_settings.color_depth = "32"
    render.image_settings.color_mode = "RGBA"
    if not scene.camera:
        from mathutils import Vector

        scene.camera = link(bpy, scene, bpy.data.cameras.new("Benchmark camera"))
        scene.camera.rotation_euler = (math.radians(60), 0, 0)
        graph = bpy.context.evaluated_depsgraph_get()
        coords = [v for obj in graph.objects if obj.type in {"MESH", "CURVE", "CURVES"}
                  for corner in obj.bound_box for v in obj.matrix_world @ Vector(corner)]
        scene.camera.location = (scene.camera.camera_fit_coords(graph, coords)[0]
                                 if coords else (0, -4, 2))
    cycles = scene.cycles
    cycles.samples, cycles.seed = config["samples"], 42
    cycles.use_animated_seed = cycles.use_adaptive_sampling = cycles.use_denoising = False
    cycles.time_limit = 0
    cycles.device = "CPU"
    device = config["device"]
    if device == "metal" or (device == "auto" and sys.platform == "darwin"):
        prefs = bpy.context.preferences.addons["cycles"].preferences
        if any(d.type == "METAL" for d in prefs.get_devices_for_type("METAL")):
            prefs.compute_device_type = "METAL"
            prefs.metalrt = "ON"
            for dev in prefs.devices:
                dev.use = dev.type == "METAL"
            cycles.device = "GPU"
            return "METALRT"
        if device == "metal":
            raise RuntimeError("No Cycles Metal device available")
    return "CPU"


def hair_states(hair):
    count = len(hair.points)
    radius = hair.attributes.get("radius")
    if radius is None:
        radius = hair.attributes.new("radius", "FLOAT", "POINT")
        radius.data.foreach_set("value", array("f", [0.005]) * count)
    positions = array("f", [0]) * (3 * count)
    radii = array("f", [0]) * count
    hair.attributes["position"].data.foreach_get("vector", positions)
    radius.data.foreach_get("value", radii)
    displaced, thicker = positions[:], radii[:]
    for i in range(0, count, max(1, count // 4096)):
        displaced[3 * i] += max(0.0001, radii[i] * 0.5)
        thicker[i] = max(0.00001, radii[i] * 1.05)
    return [(displaced, thicker), (positions, radii)]


def capture(bpy, scene, folder, label):
    # Render Result is a render slot. Read the exported float buffer via Blender
    # so neither the host nor the child needs a third-party EXR decoder.
    path = str(folder / "frame.exr")
    bpy.data.images["Render Result"].save_render(path, scene=scene)
    image = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = image.size
        if (w, h) != (scene.render.resolution_x, scene.render.resolution_y):
            raise ValueError(f"Unexpected frame size {w}x{h}")
        rgba = array("f", [0]) * (w * h * 4)
        image.pixels.foreach_get(rgba)
        del rgba[3::4]
        with (folder / f"{label}.rgb").open("wb") as stream:
            rgba.tofile(stream)
    finally:
        bpy.data.images.remove(image)


def probe_blender(folder, config):
    import bpy

    def render():
        start = time.perf_counter()
        if "FINISHED" not in bpy.ops.render.render(write_still=False):
            raise RuntimeError("Render cancelled")
        return elapsed_ms(start)

    memory = probe_cow(bpy)
    scene = bpy.context.scene
    if not config["blend"]:
        synthetic_scene(bpy, scene)
    device = configure(bpy, scene, config)
    frames = config["frames"]
    first = scene.frame_current
    render()
    warm = []
    for i in range(frames):
        scene.frame_set(first + i)
        warm.append(render())
        capture(bpy, scene, folder, f"warm-{i}")

    # Keep the frame fixed across edits so animation cannot invalidate topology.
    candidates = [o.data for o in scene.objects if o.type == "CURVES" and not o.hide_render
                  and o.data.is_editable and len(o.data.points)]
    hair = max(candidates, key=lambda h: len(h.points)) if candidates else add_hair(bpy, scene)
    states = hair_states(hair)
    render()
    edits, rerenders = [], []
    for i in range(frames):
        positions, radii = states[i % 2]
        start = time.perf_counter()
        hair.attributes["radius"].data.foreach_set("value", radii)
        hair.attributes["position"].data.foreach_set("vector", positions)
        hair.update_tag()
        edits.append(elapsed_ms(start))
        rerenders.append(render())
        capture(bpy, scene, folder, f"hair-{i}")
    result = {
        "version": bpy.app.version_string, "build": bpy.app.build_hash.decode(),
        "device": device, "foreach_get": memory, "first_frame": first,
        "warm_render_ms": warm, "hair_edit_ms": edits, "hair_rerender_ms": rerenders,
        "hair": {"source": "blend" if candidates and config["blend"] else "synthetic",
                 "curves": len(hair.curves), "points": len(hair.points)},
    }
    (folder / "result.json").write_text(json.dumps(result, allow_nan=False))


def sync_times(log, frames):
    # Blender 5.2 logs both clocks in seconds per render. Skip both warmups.
    total = re.findall(r"Total render time: ([\d.eE+-]+)", log)
    bare = re.findall(r"Render time \(without synchronization\): ([\d.eE+-]+)", log)
    if len(total) != len(bare) or len(total) != 2 * (frames + 1):
        return None  # No trustworthy mapping, e.g. multiple enabled view layers.
    times = [(float(t) - float(b)) * 1000 for t, b in zip(total, bare)]
    return times[-frames:]


def run_side(binary, folder, config):
    folder.mkdir()
    cmd = [str(binary), "--background", "--factory-startup", "--disable-autoexec"]

    def launch(args):
        proc = subprocess.run(cmd + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace")
        if proc.returncode:
            raise RuntimeError(f"{binary} exited {proc.returncode}\n{proc.stdout[-3000:]}")
        return proc.stdout

    start = time.perf_counter()
    launch([])
    boot = elapsed_ms(start)
    args = ["--log", "cycles", "--log-level", "info", "--python-exit-code", "1"]
    if config["blend"]:
        args.append(config["blend"])
    log = launch(args + ["--python", str(Path(__file__).resolve()), "--", str(folder),
                         json.dumps(config)])
    result = json.loads((folder / "result.json").read_text())
    result["binary"] = str(binary)
    result["cold_boot_to_exit_ms"] = boot
    result["hair_sync_ms"] = sync_times(log, config["frames"])
    return result


def fidelity(stock, patched, size):
    def read(path):
        if path.stat().st_size != size * 4:
            raise ValueError(f"Invalid RGB buffer length for {path}")
        values = array("f")
        with path.open("rb") as stream:
            values.fromfile(stream, size)
        return values

    a, b = read(stock), read(patched)
    absolute = squared = 0.0
    for x, y in zip(a, b):
        delta = x - y
        absolute += abs(delta)
        squared += delta * delta
    if not math.isfinite(squared):
        raise ValueError(f"Non-finite pixels in {stock.name}")
    psnr = 10 * math.log10(size / squared) if squared else math.inf
    return {"frame": stock.stem, "mae": absolute / size,
            "psnr_db": psnr if squared else "Infinity", "passed": psnr >= PSNR_LIMIT}


def ratios(stock, patched):
    def ratio(a, b):
        return a / b if a >= 0 and b > 0 else None

    out = {"cold_boot": ratio(stock["cold_boot_to_exit_ms"], patched["cold_boot_to_exit_ms"])}
    for key in ("warm_render_ms", "hair_edit_ms", "hair_rerender_ms", "hair_sync_ms"):
        a, b = stock[key], patched[key]
        out[key[:-3]] = ratio(statistics.median(a), statistics.median(b)) if a and b else None
    for key, value in stock["foreach_get"].items():
        if key == "elapsed_ms" or key.endswith("_delta_bytes"):
            out["foreach_get_" + key] = ratio(value, patched["foreach_get"][key])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-blender", type=Path, required=True, metavar="PATH")
    parser.add_argument("--patched-blender", type=Path, required=True, metavar="PATH")
    parser.add_argument("--blend", type=Path, help="Use a scene such as panthera_tigris.blend")
    parser.add_argument("--frames", type=int, default=3, help="Frames per phase (default 3)")
    parser.add_argument("--samples", type=int, default=16, help="Cycles samples per pixel")
    parser.add_argument("--res", type=int, nargs=2, default=[320, 240], metavar=("W", "H"))
    parser.add_argument("--device", choices=["auto", "cpu", "metal"], default="auto",
                        help="Auto prefers MetalRT on macOS and otherwise uses CPU")
    parser.add_argument("--output", type=Path, help="Also write the JSON report here")
    parser.add_argument("--strict", action="store_true",
                        help="Fail if any warm or edited frame falls below 42.0 dB PSNR")
    args = parser.parse_args()
    if args.frames < 2 or args.samples < 1 or min(args.res) < 4:
        parser.error("Use at least 2 frames, 1 sample and a 4 by 4 resolution")
    for binary in [args.stock_blender, args.patched_blender]:
        if not binary.is_file() or not os.access(binary, os.X_OK):
            parser.error(f"Expected a Blender executable at {binary}")
    if args.blend and not args.blend.is_file():
        parser.error(f"Missing blend file: {args.blend}")
    if args.output and args.output.resolve() in {
        path.resolve() for path in (args.stock_blender, args.patched_blender, args.blend) if path
    }:
        parser.error("Choose a separate output path for the JSON report")
    config = {"blend": str(args.blend.resolve()) if args.blend else None, "frames": args.frames,
              "res": args.res, "samples": args.samples, "device": args.device}
    with tempfile.TemporaryDirectory(prefix="albedo-ab-") as tmp:
        a, b = Path(tmp) / "stock", Path(tmp) / "patched"
        stock = run_side(args.stock_blender.resolve(), a, config)
        patched = run_side(args.patched_blender.resolve(), b, config)
        for key in ("device", "first_frame", "hair"):
            if stock[key] != patched[key]:
                raise ValueError(f"Mismatched {key}: {stock[key]} vs {patched[key]}")
        pixels = [fidelity(a / f"{phase}-{i}.rgb", b / f"{phase}-{i}.rgb", math.prod(args.res) * 3)
                  for phase in ("warm", "hair") for i in range(args.frames)]
    passed = all(frame["passed"] for frame in pixels)
    report = {
        "settings": config, "stock": stock, "patched": patched,
        "stock_over_patched": ratios(stock, patched),
        "foreach_get_bytes_saved": {
            key.removesuffix("_delta_bytes"): value - patched["foreach_get"][key]
            for key, value in stock["foreach_get"].items() if key.endswith("_delta_bytes")
        },
        "fidelity": {"min_psnr_db": PSNR_LIMIT, "peak": 1.0, "passed": passed, "frames": pixels},
        "notes": [
            "Frame timing ratios use medians. A null sync time means no unique Cycles log pair per render.",
            "Background Cycles uses a static BVH. Hair timings do not establish a dynamic BVH refit.",
        ],
    }
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n")
    print(output)
    return int(args.strict and not passed)


if __name__ == "__main__":
    if "bpy" in sys.modules and "--" in sys.argv:
        directory, settings = sys.argv[sys.argv.index("--") + 1:]
        probe_blender(Path(directory), json.loads(settings))
    else:
        sys.exit(main())
