"""Opt-in immutable snapshots for private workers.

Build the pipe helper with `cargo build --release -p albedo-store`. Resource
keys identify project-local objects such as mesh/id/positions, material/id,
texture/id/tile or camera/lens_mm. Payloads are immutable bytes, with one
version per changed resource. Never pass live mutable Blender IDs to another
worker. The optional .blend adapter preserves exact file bytes. External assets
remain external and require their original paths or packing before capture.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import tempfile
import sys
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True, slots=True)
class Revision:
    project: str
    branch: str
    root: str
    assets: Mapping[str, bytes]
    hashes: Mapping[str, str]
    # Bound only after a successful helper response. dataclasses.replace()
    # and public construction intentionally leave this field unset.
    _issued: tuple | None = field(default=None, init=False, repr=False, compare=False)

    def _identity(self):
        return self.project, self.branch, self.root, self.assets, self.hashes


def _require_issued(revision: Revision):
    if (type(revision) is not Revision or revision._issued is None
            or any(a is not b for a, b in zip(revision._issued, revision._identity(), strict=True))):
        raise ValueError("expected an unchanged revision from Store.read or Store.commit")


class Store:
    """Local CAS worker bridge. A write must name its base revision after creation."""

    def __init__(self, root, helper, project: str):
        self.root = Path(root)
        self.helper = Path(helper).resolve(strict=True)
        self.project = project

    def _request(self, header, send=None, known=None):
        header["project"] = self.project
        data = json.dumps(header, separators=(",", ":")).encode() + b"\n"
        if len(data) > 8 << 20:
            raise ValueError("manifest exceeds the 8 MiB pipe header limit")
        with tempfile.TemporaryFile() as errors, subprocess.Popen(
            [self.helper, self.root],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
        ) as worker:
            try:
                worker.stdin.write(data)
                if send is not None:
                    for payload in send:
                        worker.stdin.write(payload)
                    worker.stdin.write(b"\n")
                worker.stdin.close()
                record = json.loads(worker.stdout.readline())
                if record["session"] != self.project or record["label"] != header["branch"]:
                    raise ValueError("checkpoint identity mismatch")
                if known is not None:
                    for entry in record["blobs"].values():
                        digest = entry["hash"]
                        if digest not in known:
                            size = entry["size_bytes"]
                            payload = worker.stdout.read(size)
                            if len(payload) != size:
                                raise EOFError("truncated object")
                            known[digest] = payload
                if worker.stdout.read(1) or worker.wait() != 0:
                    raise OSError("unexpected checkpoint response")
                return record
            except BaseException as exc:
                if worker.poll() is None:
                    worker.kill()
                worker.wait()
                errors.seek(0)
                message = errors.read(4096).decode(errors="replace").strip()
                if message:
                    raise RuntimeError(message) from exc
                raise

    def _revision(self, record, assets):
        hashes = {}
        for name, entry in record["blobs"].items():
            if len(assets[name]) != entry["size_bytes"]:
                raise ValueError(f"invalid resource length for {name!r}")
            hashes[name] = entry["hash"]
        if assets.keys() != hashes.keys():
            raise ValueError("checkpoint resources differ from the submitted edit")
        revision = Revision(
            self.project, record["label"], record["root_hash"],
            MappingProxyType(assets), MappingProxyType(hashes),
        )
        object.__setattr__(revision, "_issued", revision._identity())
        return revision

    def read(self, branch: str, *, share: Revision | None = None) -> Revision:
        """Verify the durable revision. Reuse matching bytes of a live revision."""
        known = {}
        if share is not None:
            _require_issued(share)
            if share.project != self.project:
                raise ValueError("cannot share across projects")
            known = {digest: share.assets[k] for k, digest in share.hashes.items()}
        record = self._request(
            {"action": "read", "branch": branch, "known": sorted(known)}, known=known,
        )
        return self._revision(record, {
            k: known[v["hash"]] for k, v in record["blobs"].items()
        })

    def commit(self, branch: str, edits: Mapping[str, bytes | None], *,
               base: Revision | None = None) -> Revision:
        """Create, advance or fork. A None payload deletes an existing key."""
        if base is not None:
            _require_issued(base)
            if base.project != self.project:
                raise ValueError("cannot fork across projects")
        assets = {} if base is None else dict(base.assets)
        expected = base.root if base and base.branch == branch else None
        fork = base.root if base and base.branch != branch else None
        changes = []
        send = []
        for key, payload in edits.items():
            if not isinstance(key, str):
                raise TypeError("resource names must be strings")
            if payload is None:
                del assets[key]
                changes.append([key, None])
            else:
                if type(payload) is not bytes:
                    raise TypeError("checkpoint payloads must be immutable bytes")
                if len(payload) > 64 << 20:
                    raise ValueError("split payloads larger than 64 MiB into pages")
                if assets.get(key) != payload:
                    assets[key] = payload
                    changes.append([key, len(payload)])
                    send.append(payload)
        record = self._request({
            "action": "commit", "branch": branch, "edits": changes,
            "expected": expected, "fork": fork,
        }, send=send)
        return self._revision(record, assets)

    def checkpoint(self, branch: str, path, *, base: Revision | None = None) -> Revision:
        """Snapshot a closed file. Reuse unchanged pages, drop obsolete scene overrides."""
        edits = {}
        if base is not None:
            _require_issued(base)
            edits.update({key: None for key in base.assets
                          if key.startswith(("scene/blend/", "mesh/", "texture/", "material/"))
                          or key == "camera/lens_mm"})
        with Path(path).open("rb") as source:
            number = 0
            while page := source.read(1 << 20):
                edits[f"scene/blend/{number:08d}"] = page
                number += 1
        if not number:
            raise ValueError("empty scene file")
        return self.commit(branch, edits, base=base)


def materialize(revision: Revision, destination) -> Path:
    """Reconstruct exact source bytes at a *new* path before applying overrides."""
    _require_issued(revision)
    path = Path(destination)
    keys = sorted(key for key in revision.assets if key.startswith("scene/blend/"))
    if not keys or any(k != f"scene/blend/{i:08d}" for i, k in enumerate(keys)):
        raise ValueError("missing or noncontiguous scene pages")
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        for key in keys:
            temp.write(revision.assets[key])
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)
    return path


def scene_edit(kind, object_name, values, *, slot=None, node=None):
    """One supported override as {stable resource key: float32 payload}.

    Name bindings are valid for one immutable source file. Rebind explicitly
    after a source change. Mesh positions are local XYZ, colors are RGBA and
    texture pixels follow Blender's float RGBA order.
    """
    from array import array

    if kind == "mesh":
        identity = [object_name]
        if slot is not None or node is not None:
            raise ValueError("mesh edits do not take a material binding")
    elif kind in ("texture", "material"):
        identity = [object_name, slot, node]
        if type(slot) is not int or slot < 0 or not isinstance(node, str):
            raise ValueError("expected a material slot and node name")
    else:
        raise ValueError("unsupported scene edit")
    if not isinstance(object_name, str):
        raise ValueError("expected an object name")
    key = kind + "/" + json.dumps(identity, separators=(",", ":"))
    payload = array("f", values)
    if not payload or not all(map(math.isfinite, payload)):
        raise ValueError("expected finite float values")
    if sys.byteorder != "little":
        payload.byteswap()
    return {key: payload.tobytes()}


def _apply_resources(scene, overrides):
    from array import array

    private_materials = {}
    for key in sorted(overrides):
        kind, suffix = key.split("/", 1)
        identity = json.loads(suffix)
        obj = scene.objects[identity[0]]
        data = array("f")
        data.frombytes(overrides[key])
        if sys.byteorder != "little":
            data.byteswap()
        if obj.library or obj.type != "MESH" or not all(map(math.isfinite, data)):
            raise ValueError(f"unsupported object or nonfinite data for {key}")
        if kind == "mesh":
            if len(identity) != 1 or len(data) != 3 * len(obj.data.vertices) or obj.data.shape_keys:
                raise ValueError(f"incompatible mesh for {key}")
            if obj.data.users > 1 or obj.data.library:
                obj.data = obj.data.copy()
            obj.data.vertices.foreach_set("co", data)
            obj.data.update()
            continue
        name, index, node_name = identity
        if type(index) is not int or index < 0:
            raise ValueError(f"invalid slot for {key}")
        binding = name, index
        if binding not in private_materials:
            slot = obj.material_slots[index]
            material = slot.material.copy()
            slot.link = "OBJECT"
            slot.material = material
            private_materials[binding] = material
        target = private_materials[binding].node_tree.nodes[node_name]
        if kind == "material":
            if (target.type != "BSDF_PRINCIPLED" or len(data) != 4
                    or target.inputs["Base Color"].is_linked):
                raise ValueError(f"expected unlinked Principled Base Color for {key}")
            target.inputs["Base Color"].default_value = tuple(data)
        elif kind == "texture":
            if target.type != "TEX_IMAGE" or target.image.source not in {"FILE", "GENERATED"}:
                raise ValueError(f"expected a static image for {key}")
            image = target.image.copy()
            if len(data) != len(image.pixels) or image.channels != 4 or not image.is_float:
                raise ValueError(f"expected matching float RGBA image for {key}")
            image.pixels.foreach_set(data)
            image.update()
            target.image = image
        else:
            raise ValueError(f"unknown binding {key}")


def restore_private(revision: Revision, destination):
    """Open a trusted snapshot in a dedicated worker, replacing its current scene.

    On any error discard the private worker before accepting further commands.
    """
    import bpy

    overrides = {k: v for k, v in revision.assets.items()
                 if not k.startswith("scene/blend/") and k != "camera/lens_mm"}
    lens = None
    if "camera/lens_mm" in revision.assets:
        lens = float(revision.assets["camera/lens_mm"])
        if not math.isfinite(lens) or not 1 <= lens <= 5000:
            raise ValueError("invalid lens")
    path = materialize(revision, destination)
    result = bpy.ops.wm.open_mainfile(filepath=str(path.resolve()), load_ui=False, use_scripts=False)
    if "FINISHED" not in result:
        raise OSError("Blender could not reopen the checkpoint")
    scene = bpy.context.scene
    if lens is not None:
        if scene.camera is None:
            raise ValueError("scene has no active camera")
        if scene.camera.data.users > 1:
            scene.camera.data = scene.camera.data.copy()
        scene.camera.data.lens = lens
        if not math.isclose(scene.camera.data.lens, lens, rel_tol=1e-6):
            raise ValueError("lens override could not be applied")
    _apply_resources(scene, overrides)
    return scene


def _measure(store, share):
    """Sample the worker process after each helper exits. Darwin only."""
    import ctypes
    import gc
    import time

    usage = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage

    def resident():
        gc.collect()
        # rusage_info_v0 starts with a 16-byte UUID, then ten u64 fields.
        stats = (ctypes.c_uint64 * 12)()
        if usage(os.getpid(), 0, ctypes.byref(stats)) != 0:
            raise OSError(ctypes.get_errno(), "proc_pid_rusage")
        return {"rss": stats[8], "ri_phys_footprint": stats[9]}

    revisions = []
    trace = [resident()]
    for index in range(8):
        start = time.perf_counter()
        revision = store.read(f"camera-{index}", share=revisions[0] if share and index else None)
        elapsed_ms = 1000 * (time.perf_counter() - start)
        if revision.assets["camera/lens_mm"] != str(35 + index).encode():
            raise RuntimeError("camera override mismatch")
        if index:
            for name, data in revision.assets.items():
                if name.startswith("scene/blend/") and (data is revisions[0].assets[name]) != share:
                    raise RuntimeError("incorrect sharing mode")
        revisions.append(revision)
        trace.append({**resident(), "read_ms": elapsed_ms})
    return {
        "trace": trace,
        "mean_extra_branch_bytes": {
            k: (trace[-1][k] - trace[1][k]) / 7 for k in ("rss", "ri_phys_footprint")
        },
    }


def _benchmark(args):
    import datetime

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "decoded.blend"
        source = Path(args.benchmark)
        with source.open("rb") as file:
            compressed = file.read(4) == b"\x28\xb5\x2f\xfd"
        if compressed:
            with path.open("wb") as out:
                subprocess.run(["zstd", "-dc", "--", source], stdout=out, check=True)
        else:
            path = source
        with path.open("rb") as file:
            if file.read(7) != b"BLENDER":
                raise ValueError("expected an uncompressed or Zstandard Blender file")
        store = Store(tmp, args.helper, "benchmark")
        base = store.checkpoint("base", path)
        for index in range(8):
            store.commit(f"camera-{index}", {"camera/lens_mm": str(35 + index).encode()}, base=base)
        restored = materialize(store.read("base"), Path(tmp) / "roundtrip.blend")
        import filecmp
        if not filecmp.cmp(restored, path, shallow=False):
            raise RuntimeError("decoded scene did not round trip")
        results = {
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source_bytes": source.stat().st_size,
            "decoded_file_bytes": path.stat().st_size,
            "roundtrip_equal": True,
            "scope": "resident decoded file pages and lens overlays, excludes Blender and helper",
        }
        for mode in ("shared", "private"):
            command = [
                sys.executable, __file__, "--helper", str(args.helper),
                "--measure", mode, "--root", tmp,
            ]
            results[mode] = json.loads(subprocess.check_output(command))
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--benchmark", type=Path)
    action.add_argument("--measure", choices=["shared", "private"], help=argparse.SUPPRESS)
    parser.add_argument("--root", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.measure:
        print(json.dumps(_measure(Store(options.root, options.helper, "benchmark"),
                                  options.measure == "shared")))
    else:
        _benchmark(options)
