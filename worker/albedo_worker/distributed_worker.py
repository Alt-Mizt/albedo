"""Serial CPU Cycles sample-subset renderer and opt-in loopback parity audit.

The node supplies an approved, self-contained scene. Tasks share the same
sample count, seed and sampling pattern so Cycles generates the same stream
regardless of subset boundaries. Merge before any nonlinear postprocessing.
"""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import struct
import subprocess
import sys
import tempfile
import time


def render(task, output):
    import bpy
    import numpy as np

    if any(bpy.utils.blend_paths(packed=False)):
        raise RuntimeError("Burst requires a self-contained, packed scene")
    frame = task["frame"]
    scene = bpy.context.scene
    if len(scene.view_layers) != 1 or scene.render.use_multiview:
        raise RuntimeError("Burst requires one view and one view layer")
    scene.frame_set(frame["frame"])
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x = frame["width"]
    render.resolution_y = frame["height"]
    render.resolution_percentage = 100
    render.use_border = False
    render.use_sequencer = False
    render.use_stamp = False
    scene.compositing_node_group = None

    scene.view_layers[0].samples = 0
    cycles = scene.cycles
    cycles.device = "CPU"
    cycles.use_denoising = False
    cycles.use_adaptive_sampling = False
    cycles.use_guiding = False
    cycles.time_limit = 0
    cycles.seed = frame["seed"]
    cycles.use_animated_seed = False
    cycles.sampling_pattern = "TABULATED_SOBOL"
    cycles.samples = frame["samples"]
    cycles.use_sample_subset = task["length"] != frame["samples"]
    cycles.sample_offset = task["offset"]
    cycles.sample_subset_length = task["length"]
    if (cycles.samples, cycles.sample_offset, cycles.sample_subset_length) != (
        frame["samples"], task["offset"], task["length"]
    ):
        raise RuntimeError("Cycles clamped the requested sample range")

    render.image_settings.file_format = "OPEN_EXR"
    render.image_settings.color_depth = "32"
    render.image_settings.color_mode = "RGBA"
    render.image_settings.exr_codec = "NONE"
    render.filepath = str(output.with_suffix(".exr"))
    print("BURST_RENDER", json.dumps(task, sort_keys=True), flush=True)
    def progress(stats):
        # Blender suppresses info logs in some background configurations.
        # Flush the actual Cycles progress used for the disconnect audit.
        if "Sample " in str(stats):
            print("BURST_PROGRESS", stats, flush=True)

    bpy.app.handlers.render_stats.append(progress)
    try:
        if bpy.ops.render.render(write_still=True, scene=scene.name) != {"FINISHED"}:
            raise RuntimeError("Cycles did not complete")
    finally:
        bpy.app.handlers.render_stats.remove(progress)
    image = bpy.data.images.load(render.filepath, check_existing=False)
    try:
        if tuple(image.size) != (frame["width"], frame["height"]) or not image.is_float:
            raise RuntimeError("Unexpected linear film dimensions or precision")
        rgba = np.empty((frame["height"], frame["width"], 4), dtype=np.float32)
        image.pixels.foreach_get(rgba.ravel())
        rgb = np.ascontiguousarray(rgba[..., :3], dtype="<f4")
        if not np.isfinite(rgb).all():
            raise RuntimeError("Non-finite radiance")
        rgb.tofile(output)
    finally:
        bpy.data.images.remove(image)


def compare(reference, candidate):
    a = reference.read_bytes()
    b = candidate.read_bytes()
    if not a or len(a) != len(b) or len(a) % 12:
        raise ValueError("Invalid RGB buffers")
    signed = squares = peak = signal_power = 0.0
    for (x,), (y,) in zip(struct.iter_unpack("<f", a), struct.iter_unpack("<f", b)):
        d = y - x
        signed += d
        squares += d * d
        signal_power += x * x
        peak = max(peak, abs(d))
    n = len(a) // 4
    if not math.isfinite(squares) or not signal_power:
        raise ValueError("Non-finite error or empty reference signal")
    return {
        "psnr_db_peak_1": -10 * math.log10(squares / n) if squares else "infinite",
        "rmse": math.sqrt(squares / n),
        "bias": signed / n,
        "reference_rms": math.sqrt(signal_power / n),
        "max_error": peak,
        "equal": a == b,
    }


def wait_log(process, log, expression, timeout):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        m = re.search(expression, log.read_text(errors="replace"))
        if m:
            return m
        if process.poll() is not None:
            break
        time.sleep(0.01)
    raise RuntimeError(f"Missing {expression!r} in {log}")


def stop(process):
    # Only signal the dedicated session created by this audit. The node and
    # its Blender subprocess terminate together, even on interrupted tests.
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)


def audit(args):
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use an empty output directory")
    ocio = args.ocio
    if ocio is None:
        ocio = args.blender.parent.parent / "Resources/5.2/datafiles/colormanagement/config.ocio"
    common = [
        "--blender", str(args.blender.resolve()), "--ocio", str(ocio.resolve()),
        "--worker", str(Path(__file__).resolve()),
    ]
    cli = [str(args.albedo.resolve()), "sync"]
    file_args = ["--file", str(args.blend.resolve())]
    manifest = json.loads(subprocess.check_output(cli + ["fingerprint"] + file_args))
    if not 0 < manifest["bytes"] <= 2**31:
        raise ValueError("Use a packed scene up to 2 GiB")

    # Three caches, two reconstructed scenes after the victim dies, chunk
    # filesystem overhead and complete output films. All live on this volume.
    if not (4 <= args.width <= 65536 and 4 <= args.height <= 65536
            and args.width * args.height <= 2**24 and 3 <= args.samples <= 2**24):
        raise ValueError("Invalid audit dimensions or sample count")
    estimate = 7 * manifest["bytes"] + 128 * args.width * args.height + (128 << 20)
    if estimate > (8 << 30) or shutil.disk_usage(out).free < (15 << 30) + estimate:
        raise OSError("Insufficient disk headroom for the complete loopback audit")

    with ExitStack() as stack:
        cache = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=out)))

        def node(name):
            log = out / f"{name}.log"
            stream = stack.enter_context(log.open("wb"))
            process = subprocess.Popen(
                cli + ["node", "--bind", "127.0.0.1:0", "--root", str(cache / name),
                       "--approve", manifest["scene"]] + common,
                stderr=subprocess.STDOUT, stdout=stream, start_new_session=True,
            )
            stack.callback(stop, process)
            addr = wait_log(process, log, r"BURST_LISTEN (127\.0\.0\.1:\d+)", 30).group(1)
            return process, addr, log

        def run(name, nodes, kill=False):
            path = out / f"{name}.rgb"
            cmd = cli + ["burst", "--nodes", ",".join(n[1] for n in nodes),
                         "--output", str(path), "--width", str(args.width),
                         "--height", str(args.height), "--samples", str(args.samples),
                         "--seed", "103"] + common + file_args
            start = time.monotonic()
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, start_new_session=True)
            stack.callback(stop, process)
            fault = None
            if kill:
                worker, _, log = nodes[0]
                sample = wait_log(worker, log, r"Sample\s+([1-9]\d*)\s*/\s*(\d+)", 180)
                current, count = map(int, sample.groups())
                if current >= count:
                    raise RuntimeError("No in-progress sample recorded. Increase sample count")
                stop(worker)
                if worker.returncode != -signal.SIGKILL:
                    raise RuntimeError("Worker stopped before fault injection")
                fault = {"node_pid": worker.pid, "exit": worker.returncode,
                         "sample": current, "range_samples": count}
            stdout, _ = process.communicate(timeout=900)
            if process.returncode:
                raise RuntimeError(f"{name} failed. Inspect {out}/*.log")
            report = json.loads(stdout)
            report["wall_seconds"] = time.monotonic() - start
            if fault:
                report["fault"] = fault
            return report

        first = node("first")
        second = node("second")
        single = run("single", [first])
        split = run("split", [first, second])
        recovery = run("recovery", [node("victim"), second], kill=True)
        reports = {"single": single, "split": split, "recovery": recovery}
        for name in ("split", "recovery"):
            reports[name]["linear_rgb"] = compare(out / "single.rgb", out / f"{name}.rgb")
        reports["passed"] = (
            not single["failures"]
            and not split["failures"]
            and len({r["node"] for r in split["ranges"]}) == 2
            and len({r["rgb"] for r in split["ranges"]}) == 2
            and split["ranges"][0]["transfer_bytes"] == 0
            and split["ranges"][1]["transfer_bytes"] > 0
            and len(recovery["failures"]) == 1
            and recovery["failures"][0][1] == 0
            and len(recovery["ranges"]) == 2
            and all(r["node"] == second[1] and r["transfer_bytes"] == 0
                    for r in recovery["ranges"])
            and all(p["scene"] == manifest["scene"] for p in (single, split, recovery))
            and all(p["engine"] == single["engine"] for p in (split, recovery))
            and all(p["linear_rgb"]["rmse"] <= 10 ** (-95 / 20) for p in (split, recovery))
        )
        result = json.dumps(reports, indent=2, allow_nan=False)
        (out / "report.json").write_text(result + "\n")
        print(result)
        return 0 if reports["passed"] else 1


if __name__ == "__main__":
    if "--" not in sys.argv:
        parser = argparse.ArgumentParser(description="CPU loopback split and SIGKILL parity test")
        parser.add_argument("--check", action="store_true", required=True)
        for flag in ("albedo", "blender", "blend", "out-dir"):
            parser.add_argument("--" + flag, type=Path, required=True)
        parser.add_argument("--ocio", type=Path)
        parser.add_argument("--width", type=int, default=320)
        parser.add_argument("--height", type=int, default=160)
        parser.add_argument("--samples", type=int, default=17)
        sys.exit(audit(parser.parse_args()))
    else:
        lease, output_path = sys.argv[sys.argv.index("--") + 1:]
        render(json.loads(lease), Path(output_path))
