"""Measure unique procedural page demand and exact box-city secondary rays.

    python3 tests/bench_streaming_ooc.py --gib 2 4 8 16
    "$BLENDER" -b --factory-startup --python-exit-code 1 \
      --python tests/bench_streaming_ooc.py -- --metal --gib 2 4 8 16

No generated assets are persisted. --metal requires the patched _cycles module.
The measured path traces worker rays and round-trips their texels through Metal.
This does not benchmark general Cycles scene traversal or render full frames.
"""

from __future__ import annotations

import argparse
import ctypes
from functools import partial
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import sys
import time
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker"))
from albedo_worker.streaming_pager import BUILDING, Page, PageCache, PagedCity, TexturePages, Tile

MIB = 1 << 20
GIB = 1 << 30
CAP = int(2.2 * GIB)
WIDTH = 128


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def expect_error(kind, call):
    try:
        call()
    except kind:
        return
    raise RuntimeError(f"expected {kind.__name__}")


class Footprint:
    """Sample the current process and retain the kernel lifetime high-water mark."""

    def __init__(self):
        self.peak = self.lifetime = self.pageins = None
        self.samples = 0
        if sys.platform == "darwin":
            self.lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            self.lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            self.lib.proc_pid_rusage.restype = ctypes.c_int
            # rusage_info_v4 in sys/resource.h starts with a 16-byte UUID.
            self.words = (ctypes.c_uint64 * 37)()
        self.sample()
        self.first_pageins = self.pageins

    def sample(self):
        if sys.platform == "darwin":
            if self.lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(self.words)):
                raise OSError(ctypes.get_errno(), "proc_pid_rusage")
            self.pageins = self.words[6]
            self.peak = max(self.peak or 0, self.words[9])
            self.lifetime = self.words[30]
            require(self.peak > 0 and self.lifetime >= self.peak, "invalid process footprint")
            require(self.lifetime <= CAP, "process exceeded 2.2 GiB")
            self.samples += 1

    def report(self):
        self.sample()
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return {
            "peak_sampled_ri_phys_footprint": self.peak,
            "ri_lifetime_max_phys_footprint": self.lifetime,
            "cap_bytes": CAP,
            "under_cap": self.lifetime <= CAP if self.lifetime else None,
            "footprint_samples": self.samples,
            "pageins_delta": self.pageins - self.first_pageins if self.samples else None,
            "process_peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        }


def guard_tests():
    cache = PageCache(4)
    a, b = Page("a", 4, lambda: b"abcd"), Page("b", 4, lambda: b"efgh")
    with cache.pin(a) as before:
        with cache.pin(a) as again:
            require(before is again, "missed shared resident page")
        expect_error(BufferError, lambda: cache.pin(b).__enter__())
        expect_error(BufferError, cache.clear)
    with cache.pin(b) as after:
        require(after == b"efgh" and cache.evictions == 1, "failed eviction")
    expect_error(ValueError, lambda: cache.pin(Page("short", 3, lambda: b"x")).__enter__())
    require(cache.resident == 0, "failed decode leaked reservation")


def facade(material: int, mip: int) -> bytes:
    """Generate a unique weathered RGB facade with a repeating window roughness mask."""
    side = 512 >> mip
    noise = hashlib.shake_128(f"jozi-facade-v1/{material}/{mip}".encode()).digest(side * side)
    texels = bytearray(4 * side * side)
    for channel in range(3):
        base = 32 + ((material * (17 + 2 * channel)) % 144)
        lut = bytes(base + (v >> 2) for v in range(256))
        texels[channel::4] = noise.translate(lut)
    glass, wall = bytes([34]), bytes([205])
    pane = (glass * (12 >> mip) + wall * (4 >> mip)) * 32
    texels[3::4] = (pane * (20 >> mip) + wall * (side * (12 >> mip))) * 16
    return bytes(texels)


def texture(material: int, mip: int = 0, record=None) -> Page:
    def decode():
        pixels = facade(material, mip)
        if record is not None:
            record(material, pixels)
        return pixels

    return Page(f"facade-v1/{material}/{mip}", MIB >> (2 * mip), decode)


def secondary_test(metal: bool):
    """A horizontal mirror reflects a tower above frame. The sun passes a side wall."""
    # Camera at (0,-8,4) facing (0,1,-1), half-angle 15 degrees.
    # Direct camera rays miss every off-frame object. A mirror hit is at (0,-4,0).
    requests = []

    def tile(name, material, bounds, coarse=None):
        def decode():
            requests.append(name)
            return BUILDING.pack(*bounds, material)

        return Tile(coarse or bounds, Page(name, BUILDING.size, decode))

    cache = PageCache(BUILDING.size)
    city = PagedCity([
        tile("reflected", 11, (-1, 4, 7, 1, 5, 10)),
        tile("shadow", 23, (4, -5, 3, 5, -3, 6)),
        # This loose bound intersects both rays, its actual geometry misses.
        tile("empty_gap", 37, (2, -3, 0, 3, -2, 1), (-1, -5, 0, 3, -1, 4)),
    ], cache)
    camera, incident = (0, -8, 4), (0, 1, -1)
    require(city.trace(camera, incident) is None, "foreground obstruction")
    require(not {"reflected", "shadow"}.intersection(requests), "targets already resident")
    origin = tuple(camera[i] + 4 * incident[i] for i in range(3))
    reflected = (*incident[:2], -incident[2])
    sun = (1, 0, 1)
    seen = city.trace(origin, reflected)
    shadow = city.trace(origin, sun)
    require(seen and seen.distance == 8 and seen.material == 11, "reflection lost")
    require(shadow and shadow.distance == 4 and shadow.material == 23, "shadow lost")
    require(city.trace(origin, sun, limit=3.99) is None, "false shadow before blocker")
    require(city.trace(origin, reflected) == seen and requests.count("reflected") >= 2,
            "missing refetch after eviction")
    require(city.trace((0, 6, 8), (0, -1, 0)).distance == 1, "reverse ray")
    require(city.trace((0, 4.5, 8), (1, 0, 0)).distance == 1, "inside ray")
    missing = PagedCity([Tile((-1, 4, 7, 1, 5, 10),
                              Page("missing", BUILDING.size, lambda: b""))], cache)
    expect_error(ValueError, lambda: missing.trace(origin, reflected))
    sampler = TexturePages(PageCache(2 * MIB), 1 if metal else 0)
    values = []
    for material, mip in [(11, 0), (11, 0), (23, 1), (11, 0)]:
        side = 512 >> mip
        value = sampler.sample(texture(material, mip), mip, side - 1, side - 1)
        require(value == facade(material, mip)[-4:], "stale mip or wrong tile")
        values.append(value.hex())
    if metal:
        require(sampler.uploads == 3 and sampler.readbacks == 4, "incorrect GPU LRU")
    return {"geometry_requests": requests, "reflection_material": seen.material,
            "shadow_material": shadow.material, "secondary_misses": 0,
            "checked_texels": values, "metal_uploads": sampler.uploads,
            "metal_readbacks": sampler.readbacks}


def proof_images(directory, metal):
    """Compare orthographic mirror and sun visibility with analytic projected bounds.

    The floor is z=0. All primary rays travel along (0,1,-1). Both buildings
    lie entirely outside the primary beam, so frustum-only loading erases both.
    """
    directory.mkdir(parents=True, exist_ok=True)
    width, height = 96, 64
    cache = PageCache(BUILDING.size)
    textures = TexturePages(PageCache(MIB), 1 if metal else 0)

    def tower(key, bounds, material):
        return Tile(bounds, Page(key, BUILDING.size, lambda: BUILDING.pack(*bounds, material)))

    city = PagedCity([
        tower("tower", (-1, 4, 7, 1, 5, 10), 11),
        tower("blocker", (4, -5, 3, 5, -3, 6), 23),
    ], cache)
    source = facade(11, 0)
    page = texture(11)
    reference, paged, camera_only = bytearray(), bytearray(), bytearray()
    reflected_pixels = shadow_pixels = 0

    def shade(texel, shadow):
        # Two visible terms in fixed exposure, reflected light and diffuse sun.
        sky = (35, 54, 86)
        reflected = (texel[0], texel[1] // 2, 18) if texel else sky
        return bytes(v + (16 if shadow else 82) for v in reflected)

    for row in range(height):
        for col in range(width):
            x = (col + 0.5) * 6 / width - 3
            y = -1 - (row + 0.5) * 6 / height
            require(city.trace((x, y - 4, 4), (0, 1, -1)) is None, "primary hit")
            mirror = city.trace((x, y, 0), (0, 1, 1))
            blocker = city.trace((x, y, 0), (1, 0, 1))
            # Project both box extents onto the floor without using the BVH.
            visible = -1 <= x <= 1 and 4 - 10 <= y <= 5 - 7
            dark = -5 <= y <= -3 and 4 - 6 <= x <= 5 - 3
            require(visible == bool(mirror) and dark == bool(blocker), "visibility mismatch")
            reflected_pixels += int(visible)
            shadow_pixels += int(dark)
            u, v = int((x + 1) * 256), int((-2 - y) * 128)
            offset = 4 * (512 * v + u)
            expected = source[offset:offset + 4] if visible else None
            texel = textures.sample(page, 0, u, v) if mirror else None
            reference.extend(shade(expected, dark))
            paged.extend(shade(texel, blocker))
            camera_only.extend(shade(None, False))
    require(reference == paged and reference != camera_only, "image control failed")

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    for name, pixels in [("reference", reference), ("paged", paged), ("camera_only", camera_only)]:
        rows = b"".join(b"\0" + pixels[i:i + width * 3] for i in range(0, len(pixels), width * 3))
        header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
        (directory / f"{name}.png").write_bytes(png)
    return {"pixels": width * height, "reflected": reflected_pixels, "shadowed": shadow_pixels,
            "paged_mismatches": 0, "metal_readbacks": textures.readbacks,
            "camera_only_mismatches": sum(reference[i:i + 3] != camera_only[i:i + 3]
                                          for i in range(0, len(reference), 3)),
            "geometry_evictions": cache.evictions}


def buildings(index, x, y):
    rows = []
    for k in range(16):
        left, bottom = x + 8 * (k % 4) + 1, y + 8 * (k // 4) + 1
        height = 6 + ((index * 37 + 13 * k) % 53)
        rows.append(BUILDING.pack(left, bottom, 0, left + 6, bottom + 6, height, index))
    return b"".join(rows)


def block(i):
    x, y = 32 * (i % WIDTH), 32 * (i // WIDTH)
    page = Page(f"block-v1/{i}", 16 * BUILDING.size, partial(buildings, i, x, y))
    return Tile((x, y, 0, x + 32, y + 32, 60), page)


def measure(count: int, metal: bool):
    gc.collect()
    memory = Footprint()
    start = time.perf_counter()
    cache = PageCache(64 * MIB)
    sampler = TexturePages(cache, 32 if metal else 0)
    city = PagedCity([block(i) for i in range(count)], cache)
    indexed = time.perf_counter()
    memory.sample()
    seen = set()
    digest = hashlib.sha256()
    visited = bytearray(count)
    worst = 0

    def record(material, pixels):
        key = hashlib.sha256(pixels).digest()
        if not visited[material]:
            require(key not in seen, "duplicate decoded tile")
            seen.add(key)
            digest.update(key)
            visited[material] = 1

    def visit(i):
        # Street-level route, one full-resolution facade demand per block.
        x, y = 32 * (i % WIDTH), 32 * (i // WIDTH)
        hit = city.trace((x + 3, y + 0.5, 2), (0, 1, 0), limit=32)
        require(hit and hit.material == i and hit.distance == 0.5, "missing tower")
        u = int(512 * (x + 3 - hit.bounds[0]) / (hit.bounds[3] - hit.bounds[0]))
        v = int(512 * 2 / hit.bounds[5])
        return sampler.sample(texture(hit.material, record=record), 0, u, v)

    for i in range(count):
        t = time.perf_counter()
        rgba = visit(i)
        if i == 0:
            first = rgba
        if i % 32 == 0:
            memory.sample()
        worst = max(worst, time.perf_counter() - t)
    require(len(seen) == count and all(visited), "incomplete city traversal")
    require(visit(0) == first, "stale return after cut")
    end = time.perf_counter()
    require(cache.peak <= cache.budget, "decoded cache overflow")
    if metal:
        require(sampler.uploads >= count and sampler.readbacks == count + 1, "missed GPU pages")
    return {
        "tiles": count,
        "unique_texture_bytes_decoded_and_hashed": len(seen) * MIB,
        "unique_geometry_bytes": count * 16 * BUILDING.size,
        "sha256_of_ordered_tile_digests": digest.hexdigest(),
        "temporary_asset_disk_bytes": 0,
        "host_cache_budget_bytes": cache.budget,
        "host_cache_peak_bytes": cache.peak,
        "host_bytes_loaded": cache.bytes_loaded,
        "host_page_faults": cache.faults,
        "host_evictions": cache.evictions,
        "host_cache_hits": cache.hits,
        "metal_slot_limit": sampler.capacity,
        "metal_upload_bytes": sampler.upload_bytes,
        "metal_readbacks": sampler.readbacks,
        "index_s": indexed - start,
        "host_page_fill_s_including_hash": cache.stall_ns / 1e9,
        "worst_visit_s": worst,
        "wall_s": end - start,
        "errors": 0,
        **memory.report(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gib", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--smoke", action="store_true", help="96 MiB only")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--proof-dir", type=Path, help="also render reference and mirror/shadow PNGs")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    if any(n < 1 or n > 128 for n in args.gib):
        parser.error("expected 1..128 GiB")
    guard_tests()
    result = {
        "route": "procedural box city, CPU ray traversal, point samples",
        "metal_sparse_atlas": args.metal,
        "secondary": secondary_test(args.metal),
        "measurements": [],
    }
    if args.proof_dir:
        result["secondary_images"] = proof_images(args.proof_dir, args.metal)
    for count in ([96] if args.smoke else [n * 1024 for n in args.gib]):
        row = measure(count, args.metal)
        result["measurements"].append(row)
        print(json.dumps(row), file=sys.stderr, flush=True)
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
