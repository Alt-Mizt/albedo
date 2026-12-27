"""Compare spatial and denoised MetalFX with 64-spp Cycles on a live Albedo worker.

Use a disposable worker for --tiger. Opening the blend replaces its scenes.
Wall times cover each complete render RPC. Fidelity uses display RGB in the PNGs.
"""

import argparse
import json
import math
import mmap
import os
import struct
import tempfile
import time
import zlib
from pathlib import Path
from uuid import uuid4

from rpc_client import AlbedoClient


HEADER = struct.Struct("<8sIIIIQ")
TIMINGS = ("cycles_ms", "gbuffer_ms", "metalfx_ms", "total_ms")
BACKENDS = {"spatial": "metalfx_spatial_oidn", "denoised": "metalfx_denoised"}
MIN_STUDIO_PSNR = 26.0


def studio(rpc):
    rpc("scene.apply_ir", ops=[
        {"op": "set_camera", "object": "Turbo_Camera", "location": [0, -7, 3.4],
         "target": [0, 0, 0.75], "lens": 48, "active": True},
        {"op": "set_light", "object": "Turbo_Key", "light_type": "AREA", "size": 4,
         "location": [-3, -3, 5], "target": [0, 0, 0.5], "energy": 650},
        {"op": "set_light", "object": "Turbo_Fill", "light_type": "AREA", "size": 3,
         "location": [3, 1, 4], "target": [0, 0, 0.5], "energy": 350},
        {"op": "set_material_pbr", "material": "Turbo_Clay",
         "base_color": [0.35, 0.35, 0.35, 1], "roughness": 0.8},
        {"op": "set_material_pbr", "material": "Turbo_Ceramic",
         "base_color": [0.08, 0.27, 0.52, 1], "roughness": 0.35, "coat_weight": 0.25},
        {"op": "set_material_pbr", "material": "Turbo_Copper",
         "base_color": [0.75, 0.31, 0.15, 1], "metallic": 0.85, "roughness": 0.4},
        {"op": "create_primitive", "mesh": "plane", "name": "Turbo_Floor",
         "size": 40, "material": "Turbo_Clay"},
        {"op": "create_primitive", "mesh": "sphere", "name": "Turbo_Ball", "radius": 0.95,
         "location": [-0.85, 0, 0.95], "material": "Turbo_Ceramic"},
        {"op": "create_primitive", "mesh": "cube", "name": "Turbo_Box", "size": 1.3,
         "location": [0.95, 0.1, 0.65], "material": "Turbo_Copper"},
    ])


def paeth(left, above, corner):
    dl, da = abs(above - corner), abs(left - corner)
    dc = abs(left + above - 2 * corner)
    if dl <= da and dl <= dc:
        return left
    return above if da <= dc else corner


def png_rgb(path, res):
    """Decode Blender's non-interlaced RGB/RGBA PNGs, discarding alpha."""
    width, height = res
    compressed = bytearray()
    with path.open("rb") as stream:
        assert stream.read(8) == b"\x89PNG\r\n\x1a\n", path
        channels = None
        while True:
            size, kind = struct.unpack(">I4s", stream.read(8))
            data = stream.read(size)
            crc, = struct.unpack(">I", stream.read(4))
            assert zlib.crc32(kind + data) == crc, (path, kind)
            if kind == b"IHDR":
                w, h, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", data)
                assert [w, h] == res, (path, w, h, res)
                assert (depth, compression, filtering, interlace) == (8, 0, 0, 0), path
                assert color in (2, 6), (path, color)
                channels = 3 if color == 2 else 4
            elif kind == b"IDAT":
                compressed.extend(data)
            elif kind == b"IEND":
                break

    assert channels is not None, path
    stride = width * channels
    raw = zlib.decompress(compressed)
    assert len(raw) == height * (stride + 1), path
    previous = bytearray(stride)
    rgb = bytearray()
    for start in range(0, len(raw), stride + 1):
        kind = raw[start]
        assert kind <= 4, (path, kind)
        row = bytearray(raw[start + 1:start + 1 + stride])
        if kind:
            for i, value in enumerate(row):
                left = row[i - channels] if i >= channels else 0
                above = previous[i]
                if kind == 1:
                    prediction = left
                elif kind == 2:
                    prediction = above
                elif kind == 3:
                    prediction = (left + above) // 2
                else:
                    prediction = paeth(left, above, previous[i - channels] if i >= channels else 0)
                row[i] = (value + prediction) & 255
        previous = row
        if channels == 4:
            row = row.copy()
            del row[3::4]
        rgb.extend(row)
    assert rgb.count(rgb[:3]) != width * height, f"Flat frame in {path}"
    return rgb


def check_shm(result, res):
    path = Path(result["shm_path"])
    assert path.is_absolute() and path.is_file() and not path.is_symlink(), path
    size = math.prod(res) * 4 * 4
    try:
        assert type(result["shm_bytes"]) is int, result
        assert result["shm_bytes"] == path.stat().st_size == HEADER.size + size, result
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            header = HEADER.unpack_from(buf)
            assert header == (b"ALBEDO01", *res, 4, 1, size), header
            energy = 0.0
            for offset in range(HEADER.size, len(buf), 16):
                r, g, b, a = struct.unpack_from("<4f", buf, offset)
                assert math.isfinite(a), (path, offset)
                energy += r * r + g * g + b * b
            assert 0 < energy < math.inf, (path, energy)
    finally:
        root = Path(os.environ.get("ALBEDO_SHM_DIR") or f"/tmp/albedo-shm-{os.getuid()}")
        if path.parent.resolve() == root.resolve() and path.match("turbo_*.shm"):
            path.unlink(missing_ok=True)


def fidelity(reference, actual, width, box):
    """Use the same top-left, half-open pixel box for both images. MAE is in [0, 1]."""
    x0, y0, x1, y1 = box
    absolute = squared = 0
    for y in range(y0, y1):
        row = slice((y * width + x0) * 3, (y * width + x1) * 3)
        for a, b in zip(reference[row], actual[row], strict=True):
            diff = a - b
            absolute += abs(diff)
            squared += diff * diff
    count = (x1 - x0) * (y1 - y0) * 3
    # Exact matches have infinite PSNR. Keep the JSON report standards-compliant.
    psnr = 10 * math.log10(count * 255**2 / squared) if squared else "inf"
    return {"psnr_db": psnr, "mae": absolute / (255 * count)}


def tiger_crop(rpc, res, directory):
    scene = rpc("scene.inspect", include_materials=False)
    assert scene["total_curves"] > 0 and scene["active_camera"], "Expected a camera and tiger hair"
    eyes = [obj["name"] for obj in scene["objects"] if obj["type"] == "MESH"
            and "eye" in obj["name"].lower() and obj["visible"]]
    assert eyes, "Could not locate a visible tiger eye mesh"
    eye = "Tiger_EyeIris_R" if "Tiger_EyeIris_R" in eyes else eyes[0]
    # Only the projection is needed. Score the full renders, never this warm-up crop.
    roi = rpc("render_roi", camera=None, object=eye, res=res, samples=1, pad=6.0,
              output_path=str(directory / "eye.png"))
    left, bottom, right, top = roi["border_ndc"]
    assert 0 <= left < right <= 1 and 0 <= bottom < top <= 1, roi
    w, h = res
    return eye, [math.floor(left * w), math.floor((1 - top) * h),
                 math.ceil(right * w), math.ceil((1 - bottom) * h)]


def render(rpc, path, res, samples, mode=None):
    params = dict(camera=None, res=res, samples=samples, output_path=str(path))
    if mode:
        params.update(scale=0.5, mode=mode, jitter_frames=1, shm_out=True)
    else:
        params.update(engine="CYCLES")
    start = time.perf_counter()
    result = rpc("render.turbo" if mode else "render", **params)
    wall_s = time.perf_counter() - start
    if mode:
        check_shm(result, res)
        # Explicit denoised requests can fall back to spatial on unsupported devices.
        assert result["mode_used"] in (mode, BACKENDS[mode]), (mode, result)
        # The worker rounds each half-size input down to an even number of pixels.
        internal = [d // 4 * 2 for d in res]
        assert result["internal_res"] == internal, result
        assert type(result["jitter_frames"]) is int and result["jitter_frames"] == 1, result
        for key in (*TIMINGS, "effective_ray_reduction"):
            value = result[key]
            assert type(value) in (int, float) and math.isfinite(value) and value >= 0, (key, value)
        assert result["effective_ray_reduction"] >= 4.0, result
        assert min(result["cycles_ms"], result["metalfx_ms"], result["total_ms"]) > 0, result
    assert result["res"] == res, result
    assert type(result["samples"]) is int and result["samples"] == samples, result
    assert type(result["metalrt"]) is bool, result
    assert Path(result["output_path"]) == path and path.stat().st_size > 0, result
    return result, wall_s


def benchmark(rpc, directory, res, samples, *, tiger=False):
    report = {"res": res, "reference_samples": 64, "turbo_samples": samples}
    if tiger:
        report["eye"], report["crop_px"] = tiger_crop(rpc, res, directory)
    else:
        studio(rpc)
        exr = directory / "studio.exr"
        _, report["exr_wall_s"] = render(rpc, exr, res, 64)
        with exr.open("rb") as stream:
            assert stream.read(4) == b"\x76\x2f\x31\x01", exr
            # Blender writes a single full-frame OpenEXR with an inclusive data window.
            window = b"dataWindow\0box2i\0" + struct.pack("<I4i", 16, 0, 0, res[0] - 1, res[1] - 1)
            assert window in stream.read(65536), f"Unexpected OpenEXR data window in {exr}"

    name = "tiger" if tiger else "studio"
    path = directory / f"{name}_reference.png"
    stock, baseline = render(rpc, path, res, 64)
    report.update(reference_wall_s=baseline, reference_metalrt=stock["metalrt"])
    reference = png_rgb(path, res)
    for mode in ("spatial", "denoised"):
        path = directory / f"{name}_{mode}.png"
        result, wall_s = render(rpc, path, res, samples, mode)
        actual = png_rgb(path, res)
        metrics = fidelity(reference, actual, res[0], (0, 0, *res))
        metrics.update(wall_s=wall_s, speedup=baseline / wall_s)
        for field in (*TIMINGS, "effective_ray_reduction", "internal_res", "metalrt", "mode_used"):
            metrics[field] = result[field]
        if tiger:
            metrics["eye_face"] = fidelity(reference, actual, res[0], report["crop_px"])
        report[mode] = metrics
    if not tiger:
        for mode in ("spatial", "denoised"):
            assert float(report[mode]["psnr_db"]) >= MIN_STUDIO_PSNR, (mode, report)
    return report


def run(client, tiger=None, res=(1280, 960)):
    with tempfile.TemporaryDirectory(prefix="albedo-turbo-") as tmp:
        directory = Path(tmp).resolve()
        with client.session(f"turbo_{uuid4().hex[:8]}") as rpc:
            report = {"studio": benchmark(rpc, directory, [640, 480], 8)}
        if tiger:
            health = client.call("health")
            if set(health["sessions"]) - {"default"} or health["loaded_blend"]:
                raise RuntimeError("Use a fresh worker. Opening the tiger clears all sessions.")
            with client.session(f"tiger_{uuid4().hex[:8]}", str(tiger.resolve(strict=True))) as rpc:
                report["tiger"] = benchmark(rpc, directory, list(res), 16, tiger=True)
        return report


def resolution(value):
    try:
        w, h = map(int, value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("Expected WxH, e.g. 1920x1440") from None
    if min(w, h) < 128 or w % 2 or h % 2:
        raise argparse.ArgumentTypeError("Use even dimensions of at least 128 for half-scale rendering")
    return w, h


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", metavar="PATH", help="Albedo daemon or worker socket")
    parser.add_argument("--tiger", type=Path, metavar="PATH", help="Optional panthera_tigris.blend")
    parser.add_argument("--res", type=resolution, default="1280x960", metavar="WxH",
                        help="Tiger resolution (default 1280x960, e.g. 1920x1440)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled")
    print(json.dumps(run(AlbedoClient(args.socket), args.tiger, args.res), indent=2, allow_nan=False))
