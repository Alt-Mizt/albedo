"""Sustained daemon workload. Run under the sole GPU benchmark owner.

    python3 tests/bench_16client_trace.py --blender "$BLENDER" --city "$JOZI" --out trace

One fresh two-worker daemon per workload. Worker 0 hosts either N independent
scene sessions or one collaborative city session. Worker 1 renders snapshots.
Each editor owns a unique object, changes it, then checks the actual readback
before issuing another edit. A single serial producer rotates render, lookdev,
relight, export and cancellation jobs among those same identities. All work
submitted before the deadline drains afterwards. A short --seconds value is
a smoke test. The default trace is 15 minutes per mode.
"""

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from rpc_client import AlbedoClient, RpcError

ROOT = Path(__file__).resolve().parents[1]
CLOCK = time.monotonic
GIB = 1024 ** 3


def percentiles(values):
    values = sorted(values)
    result = {"count": len(values)}
    if values:
        for q in (50, 95, 99, 100):
            result[f"p{q}_ms"] = values[math.ceil(len(values) * q / 100) - 1]
    return result


def swap_bytes():
    # System wide. A missing measurement is distinct from no swap growth.
    try:
        text = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"used\s*=\s*([\d.]+)\s*([KMGT]?)", text)
    return int(float(match[1]) * 1024 ** " KMGT".index(match[2])) if match else None


def process_tree_rss(pid):
    """Simultaneous RSS sum of daemon and descendants, including snapshot processes."""
    rows = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="], text=True, timeout=5)
    children = {}
    rss = {}
    for row in rows.splitlines():
        child, parent, kb = map(int, row.split())
        children.setdefault(parent, []).append(child)
        rss[child] = kb * 1024
    pids = [pid]
    for child in pids:
        pids.extend(children.get(child, ()))
    return sum(rss[p] for p in pids), pids


@contextmanager
def daemon(args, tmp, output):
    socket = tmp / "rpc"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ALBEDO_", "CYCLES_"))}
    env["ALBEDO_FAIR_GPU"] = "1"
    cmd = [args.albedo, "--socket", socket, "serve", "--blender", args.blender,
           "--worker-dir", ROOT / "worker", "--store-dir", tmp / "store", "--max-workers", "2"]
    with (output / "daemon.log").open("wb") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            deadline = CLOCK() + 60
            while CLOCK() < deadline and proc.poll() is None:
                try:
                    status = AlbedoClient(socket, 5).call("albedo.status", skip_worker_health=True)
                except (ConnectionError, FileNotFoundError):
                    status = None
                if status and status["ok"] and status["daemon_pid"] == proc.pid:
                    yield socket, proc.pid
                    return
                time.sleep(0.1)
            raise RuntimeError(f"daemon startup failed, see {output / 'daemon.log'}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    raise RuntimeError("daemon shutdown timed out")


def project_ops(i, name):
    return [
        {"op": "create_primitive", "mesh": ("cube", "sphere", "cone", "torus")[i % 4],
         "name": name, "size": 1.0, "location": [0, 0, 0.5]},
        {"op": "set_material_pbr", "object": name, "material": "Paint",
         "base_color": [(i + 1) / 25, 0.8 - i / 40, 0.2, 1]},
        {"op": "set_camera", "object": f"TraceCam{i}", "location": [0, -6, 2],
         "target": [0, 0, 0.5], "lens": 35 + i},
        {"op": "set_light", "object": f"TraceKey{i}", "light_type": "POINT",
         "location": [2, -3, 5], "energy": 500 + i * 5},
    ]


class Trace:
    def __init__(self, args, mode, socket, pid, tmp, out):
        self.args = args
        self.shared = mode == "shared"
        self.socket, self.pid, self.tmp, self.out = socket, pid, tmp, out
        self.ids = range(args.clients)
        self.names = [f"TraceHero{i}" for i in self.ids]
        self.sessions = ["trace_jozi" if self.shared else f"trace_{i}" for i in self.ids]
        self.clients = [AlbedoClient(socket, 620) for i in self.ids]
        self.errors, self.memory, self.jobs, self.windows = [], [], [], []
        self.edits = [[] for _ in self.ids]
        self.stop = threading.Event()
        self.start = CLOCK()

    def elapsed(self):
        return CLOCK() - self.start

    def call(self, i, method, **kw):
        return self.clients[i].call(method, session=self.sessions[i], agent_id=f"client{i}", **kw)

    def prepare(self):
        if self.shared:
            self.call(0, "session.open", isolation="shared", reset=True, blend_path=str(self.args.city))
            self.call(0, "scene.apply_ir", ops=[
                {"op": "create_primitive", "name": self.names[i], "mesh": "cube",
                 "size": 0.2, "location": [0, i * 0.3, 0.5]} for i in self.ids
            ])
            city = self.call(0, "scene.inspect", include_materials=False)
            if not city.get("active_camera") or not city.get("lights"):
                raise ValueError("need a city containing an active camera and a light")
            return
        # Independent projects use separate scene data and files on one worker.
        # This deliberately does not claim N simultaneously resident processes.
        for i in self.ids:
            self.call(i, "session.open", isolation="shared", reset=True)
            self.call(i, "scene.apply_ir", ops=project_ops(i, self.names[i]))
            path = self.tmp / f"project{i}.blend"
            self.call(i, "export", format="blend", output_path=str(path))
            if not path.stat().st_size:
                raise ValueError(f"empty project {i}")
        self.verify_projects()
        for i in self.ids:
            self.call(i, "session.close")
        for i in self.ids:
            self.call(i, "session.open", isolation="shared", reset=True,
                      blend_path=str(self.tmp / f"project{i}.blend"))
        self.verify_projects()

    def verify_projects(self):
        for i in self.ids:
            state = self.call(i, "scene.inspect", include_materials=True)
            if {obj["name"] for obj in state["objects"]} != {
                self.names[i], f"TraceCam{i}", f"TraceKey{i}"
            }:
                raise ValueError(f"foreign or missing objects in project {i}")
            expected = project_ops(i, self.names[i])
            colors = [m.get("base_color") for m in state["materials"] if m["name"] == "Paint"]
            if len(colors) != 1 or not math.dist(expected[1]["base_color"], colors[0]) < 1e-5:
                raise ValueError(f"project {i} Paint was modified")
            if [c["lens"] for c in state["cameras"]] != [expected[2]["lens"]]:
                raise ValueError(f"project {i} camera was modified")

    def telemetry(self):
        client = AlbedoClient(self.socket, 10)
        while not self.stop.is_set():
            try:
                status = client.call("albedo.status", skip_worker_health=True)
                mem = status["memory"]
                if not mem["daemon_phys_footprint_bytes"] or not mem["worker_phys_footprint_bytes"]:
                    raise RuntimeError("missing process footprint")
                rss, pids = process_tree_rss(self.pid)
                free = shutil.disk_usage(self.tmp).free
                self.memory.append({
                    "t": self.elapsed(), "rss_bytes": rss, "pids": pids, "free_bytes": free,
                    "ri_phys_footprint_bytes": mem["total_phys_footprint_bytes"],
                    "workers": status["worker_pool"]["active_workers"],
                    "pressure": mem["pressure"],
                })
                if free < 17 * GIB:
                    raise RuntimeError("disk reserve reached")
            except Exception as exc:
                self.errors.append(f"telemetry: {exc}")
                self.stop.set()
                return
            self.stop.wait(0.2)

    def editor(self, i, gate):
        gate.wait()
        records = self.edits[i]
        while not self.stop.is_set() and self.elapsed() < self.args.seconds:
            step = len(records) + 1
            # scene.inspect rounds positions to four decimals. Encode the sequence
            # across x and z so a stale transform cannot pass after an x wrap.
            location = [((step % 101) - 50) / 100, i * 0.3 if self.shared else 0, 0.5 + (step // 101) / 1000]
            row = {"client": i, "step": step, "t": self.elapsed(), "location": location,
                   "ack": False, "verified": False}
            records.append(row)
            try:
                reply = self.call(i, "scene.apply_ir", ops=[
                    {"op": "set_transform", "object": self.names[i], "location": location}
                ])
                row.update(ack=True, ack_t=self.elapsed(), revision=reply.get("scene_revision"))
                if reply.get("applied") != 1 or self.names[i] not in reply.get("modified", []):
                    raise ValueError("worker did not confirm exactly the expected change")
                state = self.call(i, "scene.inspect", include_materials=False)
                positions = {obj["name"]: obj["location"] for obj in state["objects"]}
                observed = positions[self.names[i]]
                row.update(observed=observed, read_t=self.elapsed())
                expected = set(self.names) if self.shared else {self.names[i]}
                if expected != positions.keys() & set(self.names):
                    raise ValueError("cross-project leak or missing project objects")
                if not math.dist(observed, location) < 1e-5:
                    raise ValueError("readback mismatch")
                row["verified"] = True
            except Exception as exc:
                row["error"] = str(exc)
                self.errors.append(f"client {i} edit {step}: {exc}")
                break
            self.stop.wait(self.args.think_ms / 1000)

    def render(self, i, row, cancel):
        # Active windows include only periods bracketed by native acknowledgements.
        # Never count time producing, loading or saving a snapshot as active sampling.
        job = row["job_id"]
        path = self.tmp / ("cancel.png" if cancel else "final.png")
        if cancel:
            path.write_bytes(b"prior-frame")
        else:
            path.unlink(missing_ok=True)
        row["progress"] = []
        cancel_at = None
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(self.call, i, "render", job_id=job, yield_every_samples=1,
                               isolate_render=True, res=[960, 540], engine="CYCLES",
                               samples=self.args.samples, output_path=str(path))
            while not task.done():
                try:
                    state = self.call(i, "render.progress", job_id=job)
                except RpcError as exc:
                    if exc.code != -32602:
                        raise
                else:
                    if state["state"] == "cancelled" and cancel_at is not None:
                        if "cancel_to_observed_ack_ms" not in row:
                            row["cancel_to_observed_ack_ms"] = 1000 * (self.elapsed() - cancel_at)
                    elif state["state"] == "running" and state.get("samples_completed"):
                        progress = row["progress"]
                        if not progress or progress[-1][1] != state["samples_completed"]:
                            progress.append([self.elapsed(), state["samples_completed"]])
                        if cancel and cancel_at is None:
                            cancel_at = self.elapsed()
                            self.call(i, "render.cancel", job_id=job)
                time.sleep(0.005 if cancel_at is not None else 0.02)
            try:
                result = task.result()
            except RpcError as exc:
                if not cancel or cancel_at is None or exc.code != -32800:
                    raise
                row["cancel_to_reply_ms"] = (self.elapsed() - cancel_at) * 1000
                if path.read_bytes() != b"prior-frame":
                    raise ValueError("cancellation published partial image")
                return
        if cancel:
            raise RuntimeError("cancellation missed the sampling window")
        if not result["metalrt"] or not result["isolate_render"] or not path.stat().st_size:
            raise RuntimeError("expected isolated nonempty MetalRT output")
        row["snapshot_bytes"] = result["snapshot_bytes"]
        row["revision"] = result["scene_revision"]
        samples = row["progress"]
        if len(samples) < 2:
            raise RuntimeError("too few native sampling acknowledgements")
        self.windows.append((samples[0][0], samples[-1][0], i))
        row["samples_completed"] = result.get("last_tile_samples")
        row["longest_progress_gap_s"] = max(b[0] - a[0] for a, b in zip(samples, samples[1:]))

    def producer(self):
        # One GPU operation at a time, including all failure paths. Never put
        # a second heavy request in the editing queue while the final runs.
        kinds = ("final", "lookdev", "relight", "export", "cancel")
        while not self.stop.is_set() and self.elapsed() < self.args.seconds:
            k = len(self.jobs)
            i = (k // len(kinds) + k % len(kinds)) % self.args.clients
            kind = kinds[k % len(kinds)]
            row = {"kind": kind, "client": i, "t": self.elapsed(), "job_id": f"job{k}"}
            self.jobs.append(row)
            try:
                if kind in ("final", "cancel"):
                    self.render(i, row, kind == "cancel")
                elif kind == "relight":
                    res = self.call(i, "render.relight_batch", res=[160, 90], count=8,
                                    basis_samples=2, device="metal", export_mode="linear_stats")
                    row["additivity_max_err"] = res["additivity_max_err"]
                    if res["count"] != 8 or res["device"] != "metal" or not row["additivity_max_err"] < 1e-4:
                        raise RuntimeError("relight device, count or linearity failure")
                else:
                    path = self.tmp / ("lookdev.png" if kind == "lookdev" else "export.blend")
                    path.unlink(missing_ok=True)
                    if kind == "lookdev":
                        self.call(i, "render.lookdev", res=[640, 360], samples=1,
                                  raytracing=False, output_path=str(path))
                    else:
                        self.call(i, "export", format="blend", output_path=str(path))
                    row["bytes"] = path.stat().st_size
                    if not row["bytes"]:
                        raise ValueError("missing output")
            except Exception as exc:
                row["error"] = str(exc)
                self.errors.append(f"{kind}: {exc}")
                # On ambiguous transport failure, another GPU job would be unsafe.
                self.stop.set()
                break
            finally:
                row["end"] = self.elapsed()
            self.stop.wait(0.05)

    def run(self):
        self.prepare()
        control = AlbedoClient(self.socket)
        initial = control.call("albedo.status", skip_worker_health=True)
        before = swap_bytes()
        gate = threading.Barrier(self.args.clients + 1, timeout=30)
        with ThreadPoolExecutor(max_workers=self.args.clients + 1) as pool:
            tasks = [pool.submit(self.editor, i, gate) for i in self.ids]
            self.start = CLOCK()
            monitor = pool.submit(self.telemetry)
            gate.wait()
            try:
                self.producer()
                for task in tasks:
                    task.result()
            finally:
                self.stop.set()
            monitor.result()
        end = self.elapsed()
        after = swap_bytes()
        final = control.call("albedo.status", skip_worker_health=True)
        credits = control.call("arbiter.credits")
        if not self.shared:
            try:
                self.verify_projects()
            except (ValueError, KeyError, RpcError) as exc:
                self.errors.append(str(exc))
        if final["worker_restarts"] != initial["worker_restarts"]:
            self.errors.append("worker restarted")
        if not self.memory or before is None or after is None:
            self.errors.append("incomplete footprint or swap telemetry")
        for session in sorted(set(self.sessions)):
            try:
                control.call("session.close", session=session)
            except RpcError as exc:
                self.errors.append(f"close {session}: {exc}")
        raw = {"edits": self.edits, "jobs": self.jobs, "memory": self.memory,
               "initial": initial, "final": final, "credits": credits}
        (self.out / "events.json").write_text(json.dumps(raw, allow_nan=False))
        return self.summarize(end, before, after)

    def summarize(self, end, before, after):
        def delays(rows):
            return percentiles((row["ack_t"] - row["t"]) * 1000 for row in rows if row["ack"])

        rows = [row for group in self.edits for row in group]
        verified = [row for row in rows if row["verified"]]
        concurrent = [row for row in rows if row["ack"] and any(
            begin <= row["t"] < finish for begin, finish, _ in self.windows)]
        same = [row for row in concurrent if any(
            begin <= row["t"] < finish and self.sessions[owner] == self.sessions[row["client"]]
            for begin, finish, owner in self.windows)]
        deadline = self.args.seconds
        counts = [sum(row["verified"] and row["read_t"] <= deadline for row in group) for group in self.edits]
        lost = sum(row["ack"] and not row["verified"] for row in rows)
        completed = [job for job in self.jobs if "error" not in job]
        jobs = {kind: percentiles(1000 * (j["end"] - j["t"]) for j in completed if j["kind"] == kind)
                for kind in ("final", "lookdev", "relight", "export", "cancel")}
        coverage = all(v["count"] for v in jobs.values()) and all(counts) and bool(same)
        return {
            "clients": self.args.clients, "shared_city": self.shared,
            "requested_s": deadline, "wall_including_drain_s": end, "samples": self.args.samples,
            "think_ms": self.args.think_ms, "full_duration": deadline >= 900 and end >= deadline,
            "errors": self.errors, "error_count": len(self.errors), "coverage": coverage,
            "attempted_edits": len(rows), "verified_edits": len(verified),
            "lost_or_unverified_acknowledged_edits": lost,
            "edit_ack": delays(rows), "edit_ack_submitted_during_final": delays(concurrent),
            "same_session_ack_submitted_during_final": delays(same),
            "same_session_clients_during_final": len({r["client"] for r in same}),
            "same_session_under_100ms_p95": bool(same) and delays(same)["p95_ms"] < 100,
            "verified_roundtrip": percentiles((r["read_t"] - r["t"]) * 1000 for r in verified),
            "per_client_ack": [delays(group) for group in self.edits],
            "verified_per_client_within_window": counts,
            "fairness_min_over_max_verified": min(counts) / max(counts) if max(counts) else None,
            "workloads": jobs,
            "cancel_to_reply": percentiles(j["cancel_to_reply_ms"] for j in completed if j["kind"] == "cancel"),
            "cancel_to_observed_ack": percentiles(
                j["cancel_to_observed_ack_ms"] for j in completed if "cancel_to_observed_ack_ms" in j),
            "peak_ri_phys_footprint_bytes": max((v["ri_phys_footprint_bytes"] for v in self.memory), default=None),
            "peak_rss_bytes": max((v["rss_bytes"] for v in self.memory), default=None),
            "memory_samples": len(self.memory),
            "swap_before_bytes": before, "swap_after_bytes": after,
            "swap_delta_bytes": after - before if None not in (before, after) else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--albedo", type=Path, default=ROOT / "target/release/albedo")
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--city", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("isolated", "shared", "both"), default="both")
    parser.add_argument("--clients", type=int, choices=(1, 4, 5, 8, 16), default=16)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--think-ms", type=int, default=100)
    args = parser.parse_args()
    if args.seconds < 1 or args.samples < 4 or args.think_ms < 0:
        parser.error("require positive seconds, samples >= 4 and nonnegative think time")
    if args.mode != "isolated":
        if args.city is None or not args.city.is_file():
            parser.error("--city must name a real .blend for a shared workload")
        args.city = args.city.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in (("isolated", "shared") if args.mode == "both" else (args.mode,)):
        out = args.out / mode
        out.mkdir()
        if shutil.disk_usage(out).free < 17 * GIB:
            raise RuntimeError("insufficient free space")
        with tempfile.TemporaryDirectory(prefix="albedo-trace-", dir="/tmp") as scratch:
            tmp = Path(scratch)
            try:
                with daemon(args, tmp, out) as (socket, pid):
                    results[mode] = Trace(args, mode, socket, pid, tmp, out).run()
            except Exception as exc:
                results[mode] = {"error_count": 1, "errors": [str(exc)], "coverage": False}
                # Never proceed to a second daemon after an uncertain shutdown.
                break
            finally:
                (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(json.dumps(results, indent=2, allow_nan=False))
    return int(any(r["error_count"] or not r["coverage"] or
                   r["lost_or_unverified_acknowledged_edits"] for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
