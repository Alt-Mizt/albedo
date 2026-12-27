"""Compare four concurrent sessions with four concurrent stock Blender starts.

Run with python3 tests/bench_multi_agent_m3.py --socket PATH [--blender PATH].
Each side makes one Cycles MetalRT image. The factory baseline uses direct
Blender transforms, bounds checks and matrix copies in place of server RPCs.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4


AGENTS = 4
RES = [320, 240]
SAMPLES = 8
CAMERA = [0, -7, 3]
TARGET = [0, 0, 0.5]
LIGHT = [2, -3, 5]
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"


def position(agent, step):
    return [0.15 * (agent - 1.5) + 0.01 * (step % 10), 0, 0.5]


def stock_scene(agent, rounds, output):
    """Executed by each stock Blender process via --python."""
    import bpy
    from mathutils import Vector

    scene = bpy.context.scene
    cube = scene.objects["Cube"]
    cube.scale = (0.5,) * 3
    scene.camera.location = CAMERA
    direction = Vector(TARGET) - Vector(CAMERA)
    scene.camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera.data.lens = 45
    light = scene.objects["Light"]
    light.location = LIGHT
    light.data.energy = 500
    snapshots = []
    for step in range(rounds):
        cube.location = position(agent, step)
        bpy.context.view_layer.update()
        snapshots.append(cube.matrix_world.copy())
        if abs(min((cube.matrix_world @ Vector(v)).z for v in cube.bound_box)) > 1e-5:
            raise RuntimeError("Stock cube is off the ground")

    if agent == 0:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.refresh_devices()
        prefs.metalrt = "ON"
        for device in prefs.devices:
            device.use = device.type == "METAL"
        if not any(device.use for device in prefs.devices):
            raise RuntimeError("No Metal device")
        scene.render.engine = "CYCLES"
        scene.cycles.device = "GPU"
        scene.cycles.auto_scrambling_distance = True
        scene.cycles.scrambling_distance = 0.35
        scene.cycles.samples = SAMPLES
        scene.render.resolution_x, scene.render.resolution_y = RES
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = output
        bpy.ops.render.render(write_still=True)


class PeakRSS:
    """Sample the simultaneous RSS sum, never the sum of individual peaks."""

    def __init__(self, pids):
        self.pids = pids
        self.peak = 0
        self.stop = threading.Event()
        self.pool = ThreadPoolExecutor(max_workers=1)

    def _sample(self):
        while True:
            result = subprocess.run(
                ["ps", "-o", "rss=", "-p", ",".join(map(str, self.pids))],
                capture_output=True, text=True, timeout=5,
            )
            if result.stdout.strip():
                self.peak = max(self.peak, sum(map(int, result.stdout.split())) * 1024)
            if self.stop.wait(0.05):
                break

    def __enter__(self):
        self.sampling = self.pool.submit(self._sample)
        return self

    def __exit__(self, exc_type, *_):
        self.stop.set()
        self.pool.shutdown()
        if exc_type is None:
            self.sampling.result()
            if not self.peak:
                raise RuntimeError("No RSS samples from ps")


def cold(blender, rounds, directory):
    output = directory / "stock.png"
    children = []
    start = time.perf_counter()
    try:
        for i in range(AGENTS):
            with (directory / f"stock-{i}.log").open("wb") as log:
                children.append(subprocess.Popen(
                    [blender, "--background", "--factory-startup", "--python-exit-code", "1",
                     "--python", str(Path(__file__).resolve()), "--", "stock", str(i),
                     str(rounds), str(output)],
                    stdout=log, stderr=subprocess.STDOUT,
                ))
        with PeakRSS([p.pid for p in children]) as rss:
            for i, child in enumerate(children):
                if child.wait(timeout=300):
                    detail = (directory / f"stock-{i}.log").read_text(errors="replace")
                    raise RuntimeError(f"Stock Blender {i} failed\n{detail[-2000:]}")
            elapsed = time.perf_counter() - start
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
    if not output.stat().st_size:
        raise RuntimeError("Empty stock render")
    return {"wall_s": elapsed, "peak_rss_bytes": rss.peak, "processes": len(children)}


def percentiles(values):
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "p50_ms": ordered[math.ceil(0.50 * len(ordered)) - 1],
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def warm(socket_path, rounds, directory):
    from rpc_client import AlbedoClient, RpcError

    control = AlbedoClient(socket_path)
    before = control.call("health")
    pid = before["pid"]
    pids = [pid]
    try:
        pids.append(control.call("arbiter.status", skip_worker_health=True)["daemon_pid"])
    except RpcError as error:
        if error.code != -32601:
            raise

    barrier = threading.Barrier(AGENTS, timeout=320)
    run_id = uuid4().hex[:8]
    names = [f"Cube_{run_id}_{i}" for i in range(AGENTS)]
    output = directory / "shared.png"
    samples = [[] for _ in names]

    def agent(i):
        client = AlbedoClient(socket_path)
        camera = f"Camera_{run_id}_{i}"
        light = f"Light_{run_id}_{i}"
        with client.session(f"bench_{run_id}_{i}") as rpc:
            rpc("scene.apply_ir", ops=[
                {"op": "create_primitive", "name": names[i], "mesh": "cube",
                 "location": TARGET, "scale": [0.5] * 3},
                {"op": "set_camera", "object": camera, "location": CAMERA,
                 "target": TARGET, "lens": 45},
                {"op": "set_light", "object": light, "light_type": "POINT", "energy": 500,
                 "location": LIGHT},
            ])
            barrier.wait()

            def timed(method, **params):
                start = time.perf_counter()
                result = rpc(method, **params)
                samples[i].append((method, (time.perf_counter() - start) * 1000))
                return result

            for step in range(rounds):
                location = position(i, step)
                timed("scene.apply_ir", ops=[
                    {"op": "set_transform", "object": names[i], "location": location}
                ])
                check = timed("verify", camera=camera, ground_z=0.0)
                if not check["passed"] or check["summary"]["errors"]:
                    raise RuntimeError(f"Agent {i} verification failed {check['issues']}")
                commit = timed("branch.snapshot", label=f"step-{step}")
                if not commit["commit_id"]:
                    raise RuntimeError("Missing snapshot ID")
                scene = timed("scene.inspect", include_materials=True)
                objects = {o["name"]: o for o in scene["objects"]}
                if set(objects).intersection(names) != {names[i]}:
                    raise RuntimeError(f"Session isolation failed for agent {i} with {list(objects)}")
                if math.dist(location, objects[names[i]]["location"]) > 1e-4:
                    raise RuntimeError(f"Agent {i} did not observe its transform")

            barrier.wait()
            if i == 0:
                health = control.call("health")
                if health["pid"] != pid or not all(
                    f"bench_{run_id}_{j}" in health["sessions"] for j in range(AGENTS)
                ):
                    raise RuntimeError("Expected four live sessions on one worker")
                render = rpc("render", camera=camera, engine="CYCLES", res=RES,
                             samples=SAMPLES, output_path=str(output))
                if render["metalrt"] is not True or not output.stat().st_size:
                    raise RuntimeError("Expected a nonempty Cycles MetalRT image")
            barrier.wait()
            if i == 0:
                return render["elapsed_ms"]

    def run_agent(i):
        try:
            return agent(i)
        except BaseException:
            barrier.abort()
            raise

    with PeakRSS(pids) as rss:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=AGENTS) as pool:
            futures = [pool.submit(run_agent, i) for i in range(AGENTS)]
        elapsed = time.perf_counter() - start
        for future in futures:
            if not isinstance(future.exception(), threading.BrokenBarrierError):
                future.result()
        render_ms = futures[0].result()
    after = control.call("health")
    if after["pid"] != pid:
        raise RuntimeError("Worker restarted during the benchmark")
    calls = [item for thread in samples for item in thread]
    return {
        "wall_s": elapsed, "peak_rss_bytes": rss.peak, "sampled_pids": pids,
        "blender_peak_before_bytes": before["blender_peak_bytes"],
        "blender_peak_after_bytes": after["blender_peak_bytes"],
        "render_ms": render_ms,
        "ipc": percentiles([ms for _, ms in calls]),
        "by_method": {
            method: percentiles([ms for name, ms in calls if name == method])
            for method in sorted({name for name, _ in calls})
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket")
    parser.add_argument("--blender", default=os.getenv("ALBEDO_BLENDER", BLENDER))
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    with tempfile.TemporaryDirectory(prefix="albedo-bench-") as tmp:
        resident = warm(args.socket, args.rounds, Path(tmp))
        stock = cold(args.blender, args.rounds, Path(tmp))
    print(json.dumps({
        "agents": AGENTS, "rounds": args.rounds, "res": RES, "samples": SAMPLES,
        "resident": resident, "stock": stock,
        "wall_speedup": stock["wall_s"] / resident["wall_s"],
        "rss_ratio_stock_to_resident": stock["peak_rss_bytes"] / resident["peak_rss_bytes"],
    }, indent=2))


if __name__ == "__main__":
    if sys.argv[-5:-3] == ["--", "stock"]:
        index, count, file_path = sys.argv[-3:]
        stock_scene(int(index), int(count), file_path)
    else:
        main()
