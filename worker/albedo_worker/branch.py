"""Millisecond in-memory scene snapshot, checkout, typed diff, and automated oracle bisect."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import bpy
import numpy as np
from mathutils import Euler

from .utils import (
    activate_scene,
    assign_object_material,
    ensure_unique_object_data,
    ensure_writable_session_material,
    get_material_logical_name,
    list_gn_inputs,
    resolve_scene_material,
    set_gn_input,
)

_MAX_SNAP_MESH_VERTS = 50_000

_PRINCIPLED_SCALAR_SOCKETS = (
    "Roughness",
    "Metallic",
    "Coat Weight",
    "Coat Roughness",
    "Emission Strength",
    "IOR",
    "Alpha",
    "Specular IOR Level",
    "Subsurface Weight",
)


def _rlist(vals: Any, ndigits: int = 6) -> list[float]:
    return [round(float(v), ndigits) for v in vals]


@dataclass
class _CommitRecord:
    commit_id: str
    root_hash: str
    label: str
    created_at: float
    state: dict[str, Any]
    mesh_coords: dict[str, bytes] = field(default_factory=dict)


class BranchStore:
    """Per-session in-memory commit DAG supporting instant checkout, diff, and bisect."""

    def __init__(self) -> None:
        self._commits: dict[str, _CommitRecord] = {}
        self._order: list[str] = []
        self._seq: int = 0
        # Keep unlinked object references alive while commits referencing them exist.
        self._tracked_objects: dict[str, bpy.types.Object] = {}

    def clear(self) -> None:
        self._commits.clear()
        self._order.clear()
        self._tracked_objects.clear()

    def _capture_scene_state(
        self,
        scene: bpy.types.Scene,
    ) -> tuple[dict[str, Any], dict[str, bytes]]:
        objects_state: dict[str, dict[str, Any]] = {}
        mesh_coords: dict[str, bytes] = {}
        used_materials: dict[str, bpy.types.Material] = {}

        for obj in sorted(scene.objects, key=lambda o: o.name):
            self._tracked_objects[obj.name] = obj
            mat_slots = [
                get_material_logical_name(slot.material) if slot.material is not None else None
                for slot in obj.material_slots
            ]
            for slot in obj.material_slots:
                if slot.material is not None:
                    used_materials[get_material_logical_name(slot.material)] = slot.material

            entry: dict[str, Any] = {
                "type": obj.type,
                "location": _rlist(obj.location),
                "rotation_euler": _rlist(obj.rotation_euler),
                "scale": _rlist(obj.scale),
                "parent": obj.parent.name if obj.parent is not None else None,
                "hide_viewport": bool(obj.hide_viewport),
                "hide_render": bool(obj.hide_render),
                "lightgroup": str(getattr(obj, "lightgroup", "")),
                "material_slots": mat_slots,
            }

            if obj.type == "LIGHT" and obj.data is not None:
                ld = obj.data
                entry["light"] = {
                    "light_type": str(ld.type),
                    "energy": round(float(ld.energy), 6),
                    "color": _rlist(ld.color),
                    "size": round(float(getattr(ld, "size", getattr(ld, "shadow_soft_size", 0.0))), 6),
                    "angle": round(float(getattr(ld, "angle", 0.0)), 6),
                }
            elif obj.type == "CAMERA" and obj.data is not None:
                cd = obj.data
                entry["camera"] = {
                    "lens": round(float(cd.lens), 6),
                    "sensor_width": round(float(cd.sensor_width), 6),
                    "use_dof": bool(cd.dof.use_dof),
                    "aperture_fstop": round(float(cd.dof.aperture_fstop), 6),
                    "focus_distance": round(float(cd.dof.focus_distance), 6),
                    "clip_start": round(float(cd.clip_start), 6),
                    "clip_end": round(float(cd.clip_end), 6),
                }
            elif obj.type == "MESH" and obj.data is not None:
                me = obj.data
                nv = len(me.vertices)
                mesh_digest = ""
                if nv > 0:
                    co = np.empty(nv * 3, dtype=np.float32)
                    me.vertices.foreach_get("co", co)
                    raw_bytes = co.tobytes()
                    mesh_digest = hashlib.blake2b(raw_bytes, digest_size=12).hexdigest()
                    if nv <= _MAX_SNAP_MESH_VERTS:
                        mesh_coords[obj.name] = raw_bytes
                entry["mesh"] = {
                    "verts": nv,
                    "polys": len(me.polygons),
                    "digest": mesh_digest,
                }

            mods_state: dict[str, dict[str, Any]] = {}
            for mod in obj.modifiers:
                mods_state[mod.name] = {
                    "type": mod.type,
                    "show_viewport": bool(mod.show_viewport),
                    "show_render": bool(mod.show_render),
                    "inputs": list_gn_inputs(mod),
                }
            if mods_state:
                entry["modifiers"] = mods_state

            objects_state[obj.name] = entry

        materials_state: dict[str, dict[str, Any]] = {}
        for mat_name in sorted(used_materials.keys()):
            mat = used_materials[mat_name]
            m_entry: dict[str, Any] = {"principled": {}, "image_colorspaces": {}}
            if mat.node_tree is not None:
                bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf is not None:
                    bc = bsdf.inputs.get("Base Color")
                    if bc is not None:
                        m_entry["principled"]["Base Color"] = _rlist(bc.default_value[:4])
                    ec = bsdf.inputs.get("Emission Color")
                    if ec is not None:
                        m_entry["principled"]["Emission Color"] = _rlist(ec.default_value[:4])
                    for sock_name in _PRINCIPLED_SCALAR_SOCKETS:
                        sock = bsdf.inputs.get(sock_name)
                        if sock is not None:
                            m_entry["principled"][sock_name] = round(float(sock.default_value), 6)
                for node in mat.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image is not None:
                        m_entry["image_colorspaces"][node.image.name] = node.image.colorspace_settings.name
            materials_state[mat_name] = m_entry

        world_bg = None
        if scene.world is not None and scene.world.node_tree is not None:
            bg = scene.world.node_tree.nodes.get("Background")
            if bg is not None:
                world_bg = {
                    "color": _rlist(bg.inputs["Color"].default_value[:4]),
                    "strength": round(float(bg.inputs["Strength"].default_value), 6),
                }

        state = {
            "scene": {
                "active_camera": scene.camera.name if scene.camera is not None else None,
                "frame_current": int(scene.frame_current),
                "world_bg": world_bg,
            },
            "objects": objects_state,
            "materials": materials_state,
        }
        return state, mesh_coords

    def snapshot(self, scene: bpy.types.Scene, label: str = "") -> dict[str, Any]:
        """Capture lightweight scene state and return {commit_id, root_hash, elapsed_ms}."""
        t0 = time.perf_counter()
        activate_scene(scene)
        state, mesh_coords = self._capture_scene_state(scene)
        canonical = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
        root_hash = hashlib.blake2b(canonical, digest_size=16).hexdigest()

        self._seq += 1
        commit_id = f"c{self._seq:04d}_{root_hash[:8]}"
        rec = _CommitRecord(
            commit_id=commit_id,
            root_hash=root_hash,
            label=str(label or ""),
            created_at=time.time(),
            state=state,
            mesh_coords=mesh_coords,
        )
        self._commits[commit_id] = rec
        self._order.append(commit_id)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "commit_id": commit_id,
            "root_hash": root_hash,
            "label": rec.label,
            "object_count": len(state["objects"]),
            "elapsed_ms": elapsed_ms,
        }

    def _apply_record(self, scene: bpy.types.Scene, rec: _CommitRecord) -> tuple[int, int]:
        state = rec.state
        target_objs = state["objects"]

        # 1. Reconcile scene collection membership cleanly without destroying datablocks.
        current_names = {o.name for o in scene.objects}
        for name in current_names - set(target_objs.keys()):
            obj = scene.objects.get(name)
            if obj is not None:
                self._tracked_objects[name] = obj
                for col in list(obj.users_collection):
                    if col == scene.collection or col.name in scene.collection.children:
                        try:
                            col.objects.unlink(obj)
                        except RuntimeError:
                            pass

        for name in target_objs.keys():
            if name not in scene.objects:
                obj = self._tracked_objects.get(name) or bpy.data.objects.get(name)
                if obj is not None:
                    try:
                        scene.collection.objects.link(obj)
                    except RuntimeError:
                        pass

        # 2. Restore object transforms, properties, lights, cameras, modifiers, and mesh vertices.
        restored_objs = 0
        for name, entry in target_objs.items():
            obj = scene.objects.get(name)
            if obj is None:
                continue
            obj.location = tuple(entry["location"])
            obj.rotation_euler = Euler(tuple(entry["rotation_euler"]), "XYZ")
            obj.scale = tuple(entry["scale"])
            obj.hide_viewport = bool(entry["hide_viewport"])
            obj.hide_render = bool(entry["hide_render"])
            if hasattr(obj, "lightgroup"):
                obj.lightgroup = str(entry.get("lightgroup", ""))

            # Restore material slots without leaking across shared static meshes.
            mat_slots = entry.get("material_slots") or []
            if obj.data is not None and hasattr(obj.data, "materials") and mat_slots:
                for idx, mname in enumerate(mat_slots):
                    mat = resolve_scene_material(scene, mname) if mname else None
                    assign_object_material(obj, mat, idx)

            if obj.type == "LIGHT" and "light" in entry and obj.data is not None:
                ld = ensure_unique_object_data(obj)
                linfo = entry["light"]
                ld.type = linfo["light_type"]
                ld.energy = float(linfo["energy"])
                ld.color = tuple(linfo["color"])
                if ld.type == "AREA":
                    ld.size = float(linfo["size"])
                elif ld.type == "SUN":
                    ld.angle = float(linfo["angle"])
                elif hasattr(ld, "shadow_soft_size"):
                    ld.shadow_soft_size = float(linfo["size"])

            elif obj.type == "CAMERA" and "camera" in entry and obj.data is not None:
                cd = ensure_unique_object_data(obj)
                cinfo = entry["camera"]
                cd.lens = float(cinfo["lens"])
                cd.sensor_width = float(cinfo["sensor_width"])
                cd.dof.use_dof = bool(cinfo["use_dof"])
                cd.dof.aperture_fstop = float(cinfo["aperture_fstop"])
                cd.dof.focus_distance = float(cinfo["focus_distance"])
                cd.clip_start = float(cinfo["clip_start"])
                cd.clip_end = float(cinfo["clip_end"])

            elif obj.type == "MESH" and obj.data is not None and name in rec.mesh_coords:
                raw_bytes = rec.mesh_coords[name]
                me = obj.data
                if len(me.vertices) * 3 * 4 == len(raw_bytes):
                    cur_arr = np.empty(len(me.vertices) * 3, dtype=np.float32)
                    me.vertices.foreach_get("co", cur_arr)
                    if cur_arr.tobytes() != raw_bytes:
                        me = ensure_unique_object_data(obj)
                        arr = np.frombuffer(raw_bytes, dtype=np.float32)
                        me.vertices.foreach_set("co", arr)
                        me.update()

            mods = entry.get("modifiers") or {}
            for mod_name, minfo in mods.items():
                mod = obj.modifiers.get(mod_name)
                if mod is None:
                    continue
                mod.show_viewport = bool(minfo["show_viewport"])
                mod.show_render = bool(minfo["show_render"])
                for k, v in (minfo.get("inputs") or {}).items():
                    try:
                        set_gn_input(obj, mod, k, v)
                    except Exception:
                        pass

            obj.update_tag()
            restored_objs += 1

        # Second pass for parenting after all objects are linked.
        for name, entry in target_objs.items():
            obj = scene.objects.get(name)
            if obj is None:
                continue
            pname = entry.get("parent")
            obj.parent = scene.objects.get(pname) if pname else None

        # 3. Restore material Principled BSDF sockets and image colorspaces (session-scoped COW).
        restored_mats = 0
        for mat_name, m_entry in state["materials"].items():
            mat = resolve_scene_material(scene, mat_name)
            if mat is None or mat.node_tree is None:
                continue
            principled_vals = m_entry.get("principled", {})
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            needs_write = False
            if bsdf is not None and principled_vals:
                for sock_name, val in principled_vals.items():
                    sock = bsdf.inputs.get(sock_name)
                    if sock is None:
                        continue
                    if isinstance(val, list):
                        cur_v = [round(float(x), 6) for x in sock.default_value[: len(val)]]
                        if any(abs(a - float(b)) > 1e-6 for a, b in zip(cur_v, val)):
                            needs_write = True
                            break
                    elif abs(float(sock.default_value) - float(val)) > 1e-6:
                        needs_write = True
                        break
            if needs_write:
                mat = ensure_writable_session_material(scene, mat, logical_name=mat_name)
                bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf is not None:
                    for sock_name, val in principled_vals.items():
                        sock = bsdf.inputs.get(sock_name)
                        if sock is None:
                            continue
                        if isinstance(val, list):
                            sock.default_value = tuple(float(x) for x in val)
                        else:
                            sock.default_value = float(val)
                mat.update_tag()
            for img_name, cs_name in m_entry.get("image_colorspaces", {}).items():
                img = bpy.data.images.get(img_name)
                if img is not None:
                    try:
                        img.colorspace_settings.name = cs_name
                    except Exception:
                        pass
            restored_mats += 1

        # 4. Restore scene-level settings.
        sc_state = state["scene"]
        cam_name = sc_state.get("active_camera")
        scene.camera = scene.objects.get(cam_name) if cam_name else None
        scene.frame_current = int(sc_state.get("frame_current", scene.frame_current))
        wb = sc_state.get("world_bg")
        if wb is not None and scene.world is not None and scene.world.node_tree is not None:
            bg = scene.world.node_tree.nodes.get("Background")
            if bg is not None:
                bg.inputs["Color"].default_value = tuple(wb["color"])
                bg.inputs["Strength"].default_value = float(wb["strength"])

        activate_scene(scene)
        return restored_objs, restored_mats

    def checkout(self, scene: bpy.types.Scene, commit_id: str) -> dict[str, Any]:
        """Atomically restore scene state to `commit_id` in milliseconds."""
        t0 = time.perf_counter()
        rec = self._commits.get(commit_id)
        if rec is None:
            raise KeyError(f"Unknown commit_id '{commit_id}'")
        n_obj, n_mat = self._apply_record(scene, rec)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "commit_id": commit_id,
            "root_hash": rec.root_hash,
            "label": rec.label,
            "restored_objects": n_obj,
            "restored_materials": n_mat,
            "elapsed_ms": elapsed_ms,
        }

    def diff(self, from_id: str, to_id: str) -> dict[str, Any]:
        """Compute exact typed delta between two scene commits."""
        rec_a = self._commits.get(from_id)
        rec_b = self._commits.get(to_id)
        if rec_a is None:
            raise KeyError(f"Unknown commit_id '{from_id}'")
        if rec_b is None:
            raise KeyError(f"Unknown commit_id '{to_id}'")

        sa, sb = rec_a.state, rec_b.state
        objs_a, objs_b = sa["objects"], sb["objects"]
        keys_a, keys_b = set(objs_a.keys()), set(objs_b.keys())

        objects_added = sorted(keys_b - keys_a)
        objects_removed = sorted(keys_a - keys_b)
        objects_modified: dict[str, list[dict[str, Any]]] = {}
        lights_modified: dict[str, list[dict[str, Any]]] = {}
        cameras_modified: dict[str, list[dict[str, Any]]] = {}

        for name in sorted(keys_a & keys_b):
            oa, ob = objs_a[name], objs_b[name]
            if oa == ob:
                continue
            changes: list[dict[str, Any]] = []
            for field_name in sorted(set(oa.keys()) | set(ob.keys())):
                va, vb = oa.get(field_name), ob.get(field_name)
                if va != vb:
                    changes.append({"field": field_name, "before": copy.deepcopy(va), "after": copy.deepcopy(vb)})
            objects_modified[name] = changes
            if ob.get("type") == "LIGHT" and oa.get("light") != ob.get("light"):
                lights_modified[name] = [c for c in changes if c["field"] == "light"]
            if ob.get("type") == "CAMERA" and oa.get("camera") != ob.get("camera"):
                cameras_modified[name] = [c for c in changes if c["field"] == "camera"]

        mats_a, mats_b = sa["materials"], sb["materials"]
        materials_modified: dict[str, list[dict[str, Any]]] = {}
        for mname in sorted(set(mats_a.keys()) | set(mats_b.keys())):
            ma, mb = mats_a.get(mname), mats_b.get(mname)
            if ma != mb:
                m_changes: list[dict[str, Any]] = []
                pa = (ma or {}).get("principled", {})
                pb = (mb or {}).get("principled", {})
                for sock in sorted(set(pa.keys()) | set(pb.keys())):
                    if pa.get(sock) != pb.get(sock):
                        m_changes.append({"socket": sock, "before": pa.get(sock), "after": pb.get(sock)})
                ca = (ma or {}).get("image_colorspaces", {})
                cb = (mb or {}).get("image_colorspaces", {})
                for img in sorted(set(ca.keys()) | set(cb.keys())):
                    if ca.get(img) != cb.get(img):
                        m_changes.append({"image_colorspace": img, "before": ca.get(img), "after": cb.get(img)})
                materials_modified[mname] = m_changes

        scene_modified: list[dict[str, Any]] = []
        for sk in sorted(set(sa["scene"].keys()) | set(sb["scene"].keys())):
            if sa["scene"].get(sk) != sb["scene"].get(sk):
                scene_modified.append(
                    {"field": sk, "before": sa["scene"].get(sk), "after": sb["scene"].get(sk)}
                )

        total_changes = (
            len(objects_added)
            + len(objects_removed)
            + len(objects_modified)
            + len(materials_modified)
            + len(scene_modified)
        )
        return {
            "from": from_id,
            "to": to_id,
            "same_hash": rec_a.root_hash == rec_b.root_hash,
            "objects_added": objects_added,
            "objects_removed": objects_removed,
            "objects_modified": objects_modified,
            "lights_modified": lights_modified,
            "cameras_modified": cameras_modified,
            "materials_modified": materials_modified,
            "scene_modified": scene_modified,
            "total_changes": total_changes,
        }

    def bisect(
        self,
        scene: bpy.types.Scene,
        commits: list[str],
        oracle_code: str | None,
        verify_fn: Callable[[bpy.types.Scene], dict[str, Any]],
    ) -> dict[str, Any]:
        """Binary-search ordered commit list to find the exact first commit failing `oracle_code`."""
        t0 = time.perf_counter()
        if not commits:
            raise ValueError("branch.bisect requires a non-empty list of commits")
        for cid in commits:
            if cid not in self._commits:
                raise KeyError(f"Unknown commit_id '{cid}' in bisect list")

        # Save live scene state so bisect is non-destructive.
        orig_state, orig_coords = self._capture_scene_state(scene)
        orig_rec = _CommitRecord(
            commit_id="_bisect_restore",
            root_hash="",
            label="",
            created_at=time.time(),
            state=orig_state,
            mesh_coords=orig_coords,
        )

        tested: list[dict[str, Any]] = []
        cache: dict[str, bool] = {}

        def _is_bad(cid: str) -> bool:
            if cid in cache:
                return cache[cid]
            self._apply_record(scene, self._commits[cid])
            report = verify_fn(scene)
            if oracle_code:
                bad = any(item["code"] == oracle_code for item in report.get("issues", []))
            else:
                bad = not bool(report.get("passed", True))
            cache[cid] = bad
            tested.append({"commit_id": cid, "failed": bad})
            return bad

        try:
            n = len(commits)
            if not _is_bad(commits[-1]):
                return {
                    "culprit_commit": None,
                    "last_good_commit": commits[-1],
                    "oracle_code": oracle_code,
                    "steps": len(tested),
                    "tested_commits": tested,
                    "diff_from_last_good": None,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            if n == 1 or _is_bad(commits[0]):
                return {
                    "culprit_commit": commits[0],
                    "last_good_commit": None,
                    "oracle_code": oracle_code,
                    "steps": len(tested),
                    "tested_commits": tested,
                    "diff_from_last_good": None,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

            lo = 0  # known good
            hi = n - 1  # known bad
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if _is_bad(commits[mid]):
                    hi = mid
                else:
                    lo = mid

            culprit = commits[hi]
            last_good = commits[lo]
            delta = self.diff(last_good, culprit)
            return {
                "culprit_commit": culprit,
                "last_good_commit": last_good,
                "oracle_code": oracle_code,
                "steps": len(tested),
                "tested_commits": tested,
                "diff_from_last_good": delta,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        finally:
            self._apply_record(scene, orig_rec)
