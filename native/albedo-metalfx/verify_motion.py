"""Run inside Blender with Jozi v2 open. Pass -- OUTPUT_DIR [--external].

Control and candidate use identical samples, scene frame and seed. A fresh render
of the reveal and cut provide a history-free diagnostic, not a high-spp reference.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "worker"))
from albedo_worker.sequence_render import render_sequence
from albedo_worker.shm import read_shm_frame
from albedo_worker.turbo_render import _scoped_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    scene = bpy.context.scene
    vl = scene.view_layers[0]
    report = {"runs": {}, "checks": {}}
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def snapshot():
        return (scene.frame_current, scene.frame_subframe, scene.camera.name,
                vl.use_pass_vector, scene.cycles.samples, scene.cycles.seed,
                scene.render.resolution_x, scene.render.resolution_y,
                scene.render.resolution_percentage, scene.render.filepath)

    def render(name, start, count):
        initial = snapshot()
        result = render_sequence(
            scene, res=(640, 360), timeline_start=start, frames=count,
            warmup_samples=4, samples=4, scale=0.5, output_dir=str(out / name),
            color_pipeline="blender_exact", sequence_id="film-verification", shm_out=True,
        )
        frames = result["frames"]
        report["runs"][name] = result
        try:
            assert snapshot() == initial, "Timeline render mutated scene state"
            assert [f["timeline_frame"] for f in frames] == list(range(start, start + count))
            for frame in frames:
                assert Path(frame["output_path"]).is_file()
                if args.external:
                    assert frame["motion"] == "cycles_vector" and frame["reveal_mask"]
                    expected_history = frame["reset_reason"] is None
                    assert frame.get("history_preserved") is expected_history, (
                        f"Unexpected helper history at frame {frame['timeline_frame']} "
                        f"(expected {expected_history}, got {frame.get('history_preserved')})"
                    )
                else:
                    assert frame["backend"] == "inprocess_metalfx"
            if args.external and name == "travel":
                assert frames[1]["motion_nonzero"] > 0, "Empty Cycles motion"
                assert frames[1]["reset_reason"] is None, "No temporal history to score"
            if name == "cut":
                assert frames[-1]["reset_reason"] == "cut_marker"
            _, view = read_shm_frame(frames[-1]["shm_path"])
            pixels = np.array(view[..., :3], copy=True)
            del view
            assert pixels.shape == (360, 640, 3) and np.isfinite(pixels).all()
            return pixels
        finally:
            for frame in frames:
                if "shm_path" in frame:
                    Path(frame.pop("shm_path")).unlink(missing_ok=True)

    def compare(a, b):
        delta = a.astype(np.float64) - b.astype(np.float64)
        return {"max_abs": float(np.max(np.abs(delta))), "bias": float(delta.mean()),
                "rmse": float(np.sqrt(np.mean(delta ** 2)))}

    with _scoped_env({"ALBEDO_INPROCESS_METALFX": "0" if args.external else "1"}):
        travel = render("travel", 6, 2)
        reveal = render("fresh_reveal", 7, 1)
        # Top-left pixel (402, 217) on the glass reveal, bottom-up linear SHM.
        region = np.s_[123:163, 370:434]
        report["checks"]["reveal"] = compare(travel[region], reveal[region])
        cut = render("cut", 96, 2)
        fresh = render("fresh_cut", 97, 1)
        report["checks"]["cut"] = compare(cut, fresh)
    (out / "motion.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("MOTION", json.dumps(report["checks"], allow_nan=False))
    if report["checks"]["cut"]["max_abs"] != 0:
        raise RuntimeError("Cut differs from independent frame, inspect motion.json")


if __name__ == "__main__":
    main()
