"""Measure Milestone 4 on a dedicated Apple Silicon Albedo daemon.

The memory fixture purges orphans. Loading a generated fixture or the optional
tiger replaces the worker's scenes. Use a fresh disposable worker. If SceneIR
exec_safe is disabled, local Blender builds the memory fixture in a temp directory.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from rpc_client import AlbedoClient, RpcError
from test_m3_turbo_render import BACKENDS, fidelity, png_rgb, render, resolution, studio


ANGLES = [0, 60, 120, 180, 240, 300]
PIPELINES = ("blender_exact", "fast_agx")
# This code runs inside Blender. Link the image to an in-use material so the
# scene-local audit counts it. All four objects have distinct mesh datablocks.
MEMORY_SCENE = """
mesh = bpy.data.meshes.new("RooflineSphere")
bm = bmesh.new()
try:
    bmesh.ops.create_icosphere(bm, subdivisions=7, radius=1.0)
    bm.to_mesh(mesh)
finally:
    bm.free()
mesh.update()
image = bpy.data.images.new("RooflineHDR", width=2048, height=2048, float_buffer=True)
image.generated_color = (1.5, 0.25, 0.125, 1.0)
material = bpy.data.materials.new("RooflineTexture")
if material.node_tree is None:
    material.use_nodes = True
tree = material.node_tree
texture = tree.nodes.new("ShaderNodeTexImage")
texture.image = image
tree.links.new(texture.outputs["Color"], tree.nodes.get("Principled BSDF").inputs["Base Color"])
mesh.materials.append(material)
for i in range(4):
    obj = bpy.data.objects.new("RooflineCopy%d" % i, mesh.copy() if i else mesh)
    obj.location.x = i * 3.0
    scene.collection.objects.link(obj)
"""


def session_name(label):
    return f"roof_{label}_{uuid4().hex[:8]}"


def require_idle(client, previous_blend=None):
    health = client.call("health")
    loaded = health["loaded_blend"]
    if set(health["sessions"]) - {"default"} or (loaded and loaded != previous_blend):
        raise RuntimeError("Use a fresh dedicated worker. Loading a blend replaces its scenes.")


def positive(result, key):
    value = result[key]
    assert type(value) in (int, float) and math.isfinite(value) and value > 0, (key, value)
    return value


def timed(rpc, method, **params):
    start = time.perf_counter()
    result = rpc(method, **params)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert elapsed_ms > 0, method
    return result, elapsed_ms


def burst(rpc, directory, res, baseline_ms, *, temporal):
    directory.mkdir()
    if temporal:
        method = "render.sequence"
        count = 8
        params = dict(frames=count, orbit_deg=45.0, warmup_samples=16, samples=4,
                      scale=0.5, mode="denoised", color_pipeline="fast_agx")
        timing = "steady_frame_ms"
    else:
        method = "render.lookdev"
        count = len(ANGLES)
        params = dict(angles=ANGLES, samples=4, scale=1.0, raytracing=False)
        timing = "avg_frame_ms"
    result, wall_ms = timed(rpc, method, camera=None, res=res, output_dir=str(directory),
                            shm_out=False, **params)
    frames = result["frames" if temporal else "outputs"]
    assert result["frame_count"] == len(frames) == count, (method, result["frame_count"])
    paths = [Path(frame["output_path"]) for frame in frames]
    assert len(set(paths)) == count and set(paths) == set(directory.glob("*.png")), (method, paths)
    for path in paths:
        png_rgb(path, res)
    frame_ms = positive(result, timing)
    metrics = {
        "frames": count, "fps": positive(result, "fps"), timing: frame_ms,
        "wall_ms": wall_ms, "wall_ms_per_frame": wall_ms / count,
        "speedup_vs_stock_64spp_est": count * baseline_ms / wall_ms,
    }
    if temporal:
        assert result["mode_used"] in ("denoised", BACKENDS["denoised"]), result["mode_used"]
        assert result["color_pipeline"] == "fast_agx", result["color_pipeline"]
        for i, frame in enumerate(frames):
            assert frame["index"] == i, frame
            assert frame["samples"] == (16 if i == 0 else 4), frame
            assert math.isclose(frame["angle_deg"], 45 * i / (count - 1), abs_tol=0.0001), frame
            positive(frame, "metalfx_ms")
        metrics.update(orbit_deg=params["orbit_deg"], warmup_samples=16, samples=4,
                       mode=result["mode_used"], color_pipeline=result["color_pipeline"])
    else:
        assert result["engine"] in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"), result["engine"]
        assert [frame["angle_deg"] for frame in frames] == ANGLES, frames
        metrics.update(angles=ANGLES, engine=result["engine"], sub_50ms=frame_ms < 50)
    return metrics


def benchmark(rpc, directory, res, *, tiger=False):
    directory.mkdir()
    if not tiger:
        studio(rpc)
    path = directory / "stock.png"
    stock, seconds = render(rpc, path, res, 64)
    reference = png_rgb(path, res)
    baseline_ms = seconds * 1000
    assert baseline_ms > 0, baseline_ms
    metrics = {"res": res, "stock_64spp_ms": baseline_ms, "metalrt": stock["metalrt"]}
    turbo = {}
    for pipeline in PIPELINES:
        path = directory / f"{pipeline}.png"
        result, ms = timed(rpc, "render.turbo", camera=None, res=res, samples=8,
                           mode="denoised", scale=0.5, jitter_frames=1, color_pipeline=pipeline,
                           output_path=str(path), shm_out=False, session_history=False,
                           reset_history=True)
        assert Path(result["output_path"]) == path and result["res"] == res, result
        assert result["color_pipeline"] == pipeline, result
        assert result["mode_used"] in ("denoised", BACKENDS["denoised"]), result
        score = fidelity(reference, png_rgb(path, res), res[0], (0, 0, *res))
        score.update(wall_ms=ms, speedup_vs_stock_64spp=baseline_ms / ms,
                     metalfx_ms=positive(result, "metalfx_ms"))
        assert float(score["psnr_db"]) > 0 and score["speedup_vs_stock_64spp"] > 0, score
        turbo[pipeline] = score
    metrics["turbo"] = turbo
    metrics["lookdev"] = burst(rpc, directory / "lookdev", res, baseline_ms, temporal=False)
    metrics["sequence"] = burst(rpc, directory / "sequence", res, baseline_ms, temporal=True)
    return metrics


def audit_summary(audit):
    return {
        "total_scene_bytes": positive(audit, "total_scene_bytes"),
        "duplicate_groups": len(audit["duplicate_mesh_groups"]),
        "large_textures": len(audit["large_textures"]),
        "orphan_count": audit["orphan_count"],
    }


def compress(rpc):
    # Unused datablocks would be discarded on file load. Create one in the worker.
    rpc("scene.apply_ir", ops=[{"op": "set_material_pbr", "material": "RooflineOrphan"}])
    audit = rpc("scene.memory_audit")
    assert any(len(g["duplicates"]) >= 3 for g in audit["duplicate_mesh_groups"]), audit
    assert any(t["is_float"] and t["res"] == [2048, 2048] for t in audit["large_textures"]), audit
    assert audit["orphan_count"] > 0, audit
    result = rpc("scene.compress", dedup_meshes=True, max_tex_res=512, purge_orphans=True)
    assert result["meshes_deduped"] >= 3, result
    assert positive(result, "reduction_ratio") > 1.0, result
    positive(result, "saved_bytes")
    assert result["textures_compressed"] >= 1 and result["orphans_purged"] >= 1, result
    return {"audit": audit_summary(audit), "compress": result}


def memory_test(client, fixture):
    try:
        with client.session(session_name("memory")) as rpc:
            rpc("scene.apply_ir", ops=[{"op": "exec_safe", "code": MEMORY_SCENE}])
            return compress(rpc)
    except RpcError as exc:
        if "exec_safe is disabled" not in str(exc):
            raise

    # Strict workers can load ordinary blend files. Generate one without changing
    # the daemon's execution policy or installing any Python packages.
    blender = (os.environ.get("ALBEDO_BLENDER") or shutil.which("blender")
               or "/Applications/Blender.app/Contents/MacOS/Blender")
    script = ("import bpy, bmesh\nbpy.ops.wm.read_factory_settings(use_empty=True)\n"
              "scene = bpy.context.scene\n" + MEMORY_SCENE
              + f"\nbpy.ops.wm.save_as_mainfile(filepath={str(fixture)!r})")
    built = subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec",
                            "--python-exit-code", "1", "--python-expr", script],
                           capture_output=True, text=True, timeout=180)
    if built.returncode or not fixture.is_file():
        raise RuntimeError(f"Could not build memory scene: {(built.stdout + built.stderr)[-800:]}")
    require_idle(client)
    with client.session(session_name("memory"), str(fixture)) as rpc:
        return compress(rpc)


def inverse_test(rpc, path):
    res = [160, 120]
    material, key = "RooflinePBR", "RooflineKey"

    def settings(red, green, roughness, energy):
        return [
            {"op": "set_material_pbr", "material": material,
             "base_color": [red, green, 0.1, 1.0], "roughness": roughness},
            {"op": "set_light", "object": key, "light_type": "AREA", "energy": energy,
             "location": [-2.0, -3.0, 4.0], "target": [0, 0, 1], "size": 2.0},
        ]

    rpc("scene.apply_ir", ops=settings(0.82, 0.18, 0.22, 850.0) + [
        {"op": "set_camera", "object": "RooflineCamera", "active": True,
         "location": [0, -4.8, 1.5], "target": [0, 0, 1], "lens": 52},
        {"op": "create_primitive", "mesh": "sphere", "name": "RooflineBall",
         "segments": 96, "rings": 48, "location": [0, 0, 1], "material": material},
    ])
    rpc("render", camera=None, engine="BLENDER_EEVEE", samples=4, res=res, output_path=str(path))
    png_rgb(path, res)
    rpc("scene.apply_ir", ops=settings(0.2, 0.7, 0.8, 300.0))
    # The target pixels are the only observation supplied to the optimizer.
    parameters = [
        {"kind": "material", "target": material, "prop": "base_color", "index": i,
         "min": 0.0, "max": 1.0} for i in (0, 1)
    ] + [
        {"kind": "material", "target": material, "prop": "roughness", "min": 0.0, "max": 1.0},
        {"kind": "light", "target": key, "prop": "energy", "min": 0.0, "max": 1500.0},
    ]
    result = rpc("solve.differentiable", target_image=str(path), parameters=parameters,
                 res=res, camera=None, mode="eevee", max_steps=20, seed=42, apply=True)
    assert result["applied"] is True, result
    assert 0 <= result["final_loss"] < positive(result, "initial_loss") * 0.5, result
    assert result["final_psnr_db"] > result["initial_psnr_db"] + 3.0, result
    return result


def run(client, tiger=None, res=(1920, 1440)):
    if tiger:
        tiger = tiger.resolve(strict=True)
    require_idle(client)
    with tempfile.TemporaryDirectory(prefix="albedo-roofline-") as tmp:
        directory = Path(tmp).resolve()
        with client.session(session_name("studio")) as rpc:
            report = {"studio": benchmark(rpc, directory / "studio", [640, 480])}
        with client.session(session_name("inverse")) as rpc:
            report["inverse"] = inverse_test(rpc, directory / "target.png")
        fixture = directory / "memory.blend"
        report["memory"] = memory_test(client, fixture)
        if tiger:
            require_idle(client, str(fixture) if fixture.exists() else None)
            with client.session(session_name("tiger"), str(tiger)) as rpc:
                audit = audit_summary(rpc("scene.memory_audit"))
                report["tiger"] = benchmark(rpc, directory / "tiger", list(res), tiger=True)
                report["tiger"]["audit"] = audit
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, metavar="PATH", help="Albedo daemon socket")
    parser.add_argument("--tiger", type=Path, metavar="PATH", help="Optional panthera_tigris.blend")
    parser.add_argument("--res", type=resolution, default="1920x1440", metavar="WxH",
                        help="Tiger resolution (default 1920x1440)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled")
    try:
        report = run(AlbedoClient(args.socket, timeout=900), args.tiger, args.res)
        output = json.dumps({"ok": True, **report}, indent=2, allow_nan=False)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
