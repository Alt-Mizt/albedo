"""Explicitly paged box cities with conservative secondary-ray demand.

Each immutable tile carries a trusted conservative bound and an independently
decodable page of axis-aligned buildings. Texture pages are RGBA8. Revisions
must be part of each page key. This worker path does not cull Blender objects
or change the visibility rules of general Cycles scenes.
"""

from __future__ import annotations

import math
import struct
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, Sequence

Vec3 = tuple[float, float, float]
Bounds = tuple[float, float, float, float, float, float]
BUILDING = struct.Struct("<6fI")  # world bounds and material index


@dataclass(frozen=True, slots=True)
class Page:
    key: str
    size: int
    decode: Callable[[], bytes]


class PageCache:
    """Bound cache-owned decoded payloads, including pinned pages.

    The budget excludes decoder scratch space, metadata, GPU allocations
    and references retained by callers after a pin ends. Consumers should
    release borrowed data within the pin. Decoders must return immutable
    bytes and must not reenter the pager. The cache lock serializes fills.
    """

    def __init__(self, budget: int):
        if budget <= 0:
            raise ValueError("positive byte budget required")
        self.budget = budget
        self.resident = self.peak = self.hits = self.faults = 0
        self.bytes_loaded = self.evictions = self.stall_ns = 0
        self._pages: OrderedDict[str, bytes] = OrderedDict()
        self._pins: dict[str, int] = {}
        self._lock = threading.Lock()

    @contextmanager
    def pin(self, page: Page) -> Iterator[bytes]:
        key = page.key
        if not 0 < page.size <= self.budget:
            raise BufferError("page exceeds cache capacity")
        with self._lock:
            if key in self._pages:
                data = self._pages[key]
                if len(data) != page.size:
                    raise ValueError("immutable page key changed length")
                self._pages.move_to_end(key)
                self.hits += 1
            else:
                start = time.perf_counter_ns()
                while self.resident + page.size > self.budget:
                    victim = next((k for k in self._pages if k not in self._pins), None)
                    if victim is None:
                        raise BufferError("all eviction candidates are pinned")
                    self.resident -= len(self._pages.pop(victim))
                    self.evictions += 1
                data = page.decode()
                if not isinstance(data, bytes) or len(data) != page.size:
                    raise ValueError("short or invalid page")
                self._pages[key] = data
                self.resident += page.size
                self.peak = max(self.peak, self.resident)
                self.bytes_loaded += page.size
                self.faults += 1
                self.stall_ns += time.perf_counter_ns() - start
            self._pins[key] = self._pins.get(key, 0) + 1
        try:
            yield data
        finally:
            del data
            with self._lock:
                self._pins[key] -= 1
                if self._pins[key] == 0:
                    del self._pins[key]

    def clear(self) -> None:
        with self._lock:
            if self._pins:
                raise BufferError("outstanding page consumers")
            self._pages.clear()
            self.resident = 0


class TexturePages:
    """Fetch a point texel. An optional sparse atlas mirrors the GPU working set.

    Slot ownership is serialized through completed Metal readback. Never sample
    an unmapped page or downgrade a requested mip to satisfy the budget.
    """

    def __init__(self, cache: PageCache, metal_slots: int = 0):
        if not 0 <= metal_slots <= 256:
            raise ValueError("expected 0..256 Metal slots")
        self.cache = cache
        self.capacity = metal_slots
        self._slots: OrderedDict[tuple[str, int], int] = OrderedDict()
        self._lock = threading.Lock()
        self.uploads = self.upload_bytes = self.readbacks = 0
        if metal_slots:
            import _cycles

            self._atlas = _cycles.albedo_sparse_create(metal_slots)
            self._transfer = _cycles.albedo_sparse_sample

    def sample(self, page: Page, mip: int, x: int, y: int) -> bytes:
        if mip not in (0, 1):
            raise ValueError("expected mip 0 or 1")
        side = 512 >> mip
        if not 0 <= x < side or not 0 <= y < side or page.size != side * side * 4:
            raise ValueError("invalid RGBA8 texture request")
        with self.cache.pin(page) as pixels:
            offset = (side * y + x) * 4
            expected = pixels[offset : offset + 4]
            if not self.capacity:
                return expected
            with self._lock:
                key = (page.key, mip)
                upload = key not in self._slots
                if not upload:
                    slot = self._slots[key]
                elif len(self._slots) < self.capacity:
                    slot = next(i for i in range(self.capacity) if i not in self._slots.values())
                else:
                    _, slot = self._slots.popitem(last=False)
                result = self._transfer(self._atlas, slot, mip, x, y, pixels if upload else None)
                self.readbacks += 1
                if result != expected:
                    self._slots.pop(key, None)
                    raise RuntimeError("incorrect Metal texel after demand paging")
                self._slots[key] = slot
                self._slots.move_to_end(key)
                if upload:
                    self.uploads += 1
                    self.upload_bytes += page.size
                return result


@dataclass(frozen=True, slots=True)
class Tile:
    bounds: Bounds
    geometry: Page


@dataclass(frozen=True, slots=True)
class Hit:
    distance: float
    material: int
    page: str
    bounds: Bounds


@dataclass(frozen=True, slots=True)
class _Node:
    bounds: Bounds
    left: _Node | Tile
    right: _Node | Tile


def _build(tiles: list[Tile]) -> _Node | Tile:
    if len(tiles) == 1:
        return tiles[0]
    low = tuple(min(t.bounds[i] for t in tiles) for i in range(3))
    high = tuple(max(t.bounds[i] for t in tiles) for i in range(3, 6))
    axis = max(range(3), key=lambda i: high[i] - low[i])
    tiles.sort(key=lambda t: t.bounds[axis] + t.bounds[axis + 3])
    middle = len(tiles) // 2
    return _Node(low + high, _build(tiles[:middle]), _build(tiles[middle:]))


def _valid(box: Bounds) -> bool:
    return (
        len(box) == 6
        and all(map(math.isfinite, box))
        and all(box[i] < box[i + 3] for i in range(3))
    )


def _interval(box: Bounds, origin: Vec3, direction: Vec3) -> tuple[float, float] | None:
    near, far = -math.inf, math.inf
    for i, d in enumerate(direction):
        if d == 0:
            if not box[i] <= origin[i] <= box[i + 3]:
                return None
            continue
        a = (box[i] - origin[i]) / d
        b = (box[i + 3] - origin[i]) / d
        if a > b:
            a, b = b, a
        near, far = max(near, a), min(far, b)
        if far < near:
            return None
    return near, far


class PagedCity:
    """Compact resident spatial index, pageable geometry, no camera-only filter.

    Use trace again for a reflected ray or for the segment toward a light.
    Missing pages either load or raise. A bounding-box match only creates a
    demand for geometry, never a shadow or a hit by itself.
    """

    def __init__(self, tiles: Sequence[Tile], cache: PageCache):
        if not tiles or any(not _valid(t.bounds) or t.geometry.size <= 0
                            or t.geometry.size % BUILDING.size for t in tiles):
            raise ValueError("invalid tile index")
        self.root = _build(list(tiles))
        self.cache = cache

    def trace(
        self, origin: Vec3, direction: Vec3, limit: float = math.inf, minimum: float = 0.0
    ) -> Hit | None:
        if (len(origin) != 3 or len(direction) != 3
                or not all(map(math.isfinite, (*origin, *direction, minimum)))
                or not any(direction) or not 0 <= minimum < limit):
            raise ValueError("invalid ray")
        hit = None
        stack = [self.root]
        while stack:
            node = stack.pop()
            t = _interval(node.bounds, origin, direction)
            if t is None or t[1] < minimum or t[0] > limit:
                continue
            if isinstance(node, _Node):
                stack.extend((node.right, node.left))
                continue
            with self.cache.pin(node.geometry) as data:
                for row in BUILDING.iter_unpack(data):
                    bounds = row[:6]
                    if not _valid(bounds) or any(
                        bounds[i] < node.bounds[i] or bounds[i + 3] > node.bounds[i + 3]
                        for i in range(3)
                    ):
                        raise ValueError("geometry outside declared tile")
                    t = _interval(bounds, origin, direction)
                    if t is not None:
                        distance = t[0] if t[0] >= minimum else t[1]
                        if minimum <= distance <= limit and math.isfinite(distance):
                            limit = distance
                            hit = Hit(distance, row[6], node.geometry.key, bounds)
                # A with block does not scope its target. Release it before unpinning.
                del data
        return hit
