"""Persistent Unix Domain Socket NDJSON JSON-RPC 2.0 server for Blender 5.2."""

from __future__ import annotations

import inspect
import json
import os
import selectors
import signal
import socket
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import bpy

from . import lookdev_render
from .yield_control import RenderCancelled, render_controlled
from .branch import BranchStore
from .diff_solver import solve_differentiable
from .inverse_gn import solve_constraints
from .inverse_light import clear_basis_cache, solve_lighting
from .lookdev_render import render_lookdev
from .memory_optimizer import compress_scene, memory_audit
from .optimizer import optimize_until
from .oracles import verify_scene
from .render_engine import export_scene, render_roi, render_scene
from .scene_ir import apply_ir, inspect_scene
from .sequence_render import clear_sequence_checkpoint_state, render_sequence
from .skeleton import analyze_scene_impact, build_scene_skeleton
from .turbo_render import clear_session_temporal_state, render_turbo
from .utils import (
    activate_scene,
    configure_cycles_metalrt,
    ensure_scene_owner_tag,
    ensure_scene_world,
    get_material_logical_name,
    get_process_memory_bytes,
    is_metalrt_active,
    make_scoped_material_name,
    purge_orphans,
    reset_scene_owner_tag,
    scoped_material_name_park,
    set_scene_mat_map,
)

try:
    from .incremental_engine import (
        clear_incremental_cache as _clear_incremental_cache,
        register_incremental_handlers as _register_incremental_handlers,
        render_relight_batch as _render_relight_batch,
        render_residual_edit as _render_residual_edit,
    )
except ImportError:
    _clear_incremental_cache = None
    _register_incremental_handlers = None
    _render_relight_batch = None
    _render_residual_edit = None
    try:
        from incremental_engine import register_incremental_handlers as _register_incremental_handlers
    except ImportError:
        pass

MAX_CONTROL_MSG_BYTES = 16 * 1024 * 1024


def _filter_supported_kwargs(fn: Any, extra_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return only optional keyword arguments accepted by `fn` (or all if **kwargs exists)."""
    if not extra_kwargs:
        return {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return extra_kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return extra_kwargs
    return {k: v for k, v in extra_kwargs.items() if k in params}


@dataclass
class _SessionState:
    session_id: str
    scene_name: str
    branch_store: BranchStore = field(default_factory=BranchStore)
    scene_revision: int = 1
    blend_path: str | None = None


class _RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


class AlbedoWorkerServer:
    """Single-process persistent MetalRT Blender 5.2 JSON-RPC 2.0 worker."""

    def __init__(
        self,
        socket_path: str,
        allow_exec_safe: bool = False,
        quiet: bool = False,
    ) -> None:
        self.socket_path = os.path.abspath(socket_path)
        self.allow_exec_safe = bool(allow_exec_safe)
        self.quiet = bool(quiet)
        self._running = False
        self._server_sock: socket.socket | None = None
        self._selector = selectors.DefaultSelector()
        self._client_buffers: dict[socket.socket, bytearray] = {}

        self._sessions: dict[str, _SessionState] = {}
        self._extra_handlers: dict[str, Any] = {}
        self._rev_counter: int = 0
        self._global_data_revision: int = 0
        self.active_session: str = "default"
        self.loaded_blend: str | None = None

        self._bootstrap_default_session()
        self._register_optional_handlers()

    def register_handler(self, method: str, fn: Any) -> None:
        """Register an optional extension RPC handler on this worker instance."""
        self._extra_handlers[str(method)] = fn

    def _clear_incremental(self, session_id: str | None = None) -> None:
        if _clear_incremental_cache is not None:
            try:
                _clear_incremental_cache(session_id)
            except Exception:
                pass

    def _register_optional_handlers(self) -> None:
        if _register_incremental_handlers is None:
            return
        try:
            sig = inspect.signature(_register_incremental_handlers)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if len(positional) >= 2:
                ret = _register_incremental_handlers(self._extra_handlers, self)
            else:
                ret = _register_incremental_handlers(self)
            if isinstance(ret, dict):
                self._extra_handlers.update(ret)
        except Exception as exc:
            if not self.quiet:
                sys.stderr.write(f"ALBEDO_INCREMENTAL_HOOK_WARN error={exc}\n")
                sys.stderr.flush()

    def _next_revision(self) -> int:
        self._rev_counter += 1
        return self._rev_counter

    def _bump_global_data_revision(self) -> int:
        self._global_data_revision += 1
        return self._global_data_revision

    def _bump_session_revision(self, sess: _SessionState) -> int:
        sess.scene_revision = self._next_revision()
        self._bump_global_data_revision()
        clear_sequence_checkpoint_state(sess.session_id)
        return sess.scene_revision

    def _bootstrap_default_session(self) -> None:
        """Initialize the default isolated session and warm up Cycles MetalRT once."""
        sc = bpy.context.scene
        if sc is None:
            sc = bpy.data.scenes.new("albedo_sess_default")
        else:
            sc.name = "albedo_sess_default"
        ensure_scene_world(sc)
        reset_scene_owner_tag(sc, clear_mat_map=True)
        configure_cycles_metalrt(sc, force_refresh=True)
        activate_scene(sc)
        self._sessions["default"] = _SessionState(
            session_id="default",
            scene_name=sc.name,
            scene_revision=self._next_revision(),
        )
        self._bump_global_data_revision()
        self.active_session = "default"

    def _exit_lookdev_mode(self, scene: bpy.types.Scene | None) -> None:
        """Tear down persistent lookdev mode (EEVEE/proxy curves) before non-lookdev ops."""
        if scene is None:
            return
        exit_fn = getattr(lookdev_render, "exit_lookdev_mode", None)
        if callable(exit_fn):
            exit_fn(scene)

    def _exit_all_lookdev_modes(self) -> None:
        """Tear down persistent lookdev mode across all scenes (reload / GC / shutdown)."""
        exit_all_fn = getattr(lookdev_render, "exit_all_lookdev_modes", None)
        if callable(exit_all_fn):
            exit_all_fn()
            return
        exit_fn = getattr(lookdev_render, "exit_lookdev_mode", None)
        if callable(exit_fn):
            for sc in list(bpy.data.scenes):
                try:
                    exit_fn(sc)
                except Exception:
                    pass

    def _ensure_session_scene(
        self,
        session_id: str | None,
        *,
        exit_lookdev: bool = True,
    ) -> tuple[_SessionState, bpy.types.Scene]:
        """Resolve an existing session or auto-create a clean isolated scene for it."""
        sid = str(session_id or "default").strip() or "default"
        sess = self._sessions.get(sid)
        if sess is not None:
            sc = bpy.data.scenes.get(sess.scene_name)
            if sc is not None:
                if exit_lookdev:
                    self._exit_all_lookdev_modes()
                else:
                    # Keep target scene hot for consecutive lookdev frames, but exit persistent
                    # lookdev on any other scene so shared hair objects cannot stay hidden.
                    for other_sc in list(bpy.data.scenes):
                        if other_sc != sc:
                            self._exit_lookdev_mode(other_sc)
                self.active_session = sid
                activate_scene(sc)
                return sess, sc

        if exit_lookdev:
            self._exit_all_lookdev_modes()

        # Auto-create isolated blank session scene on first access.
        sc = self._create_clean_scene(f"albedo_sess_{sid}")
        sess = _SessionState(
            session_id=sid,
            scene_name=sc.name,
            scene_revision=self._next_revision(),
        )
        self._sessions[sid] = sess
        self.active_session = sid
        activate_scene(sc)
        return sess, sc

    def _create_clean_scene(self, target_name: str) -> bpy.types.Scene:
        """Create a fresh empty scene with Cycles MetalRT configured, replacing existing if needed."""
        old = bpy.data.scenes.get(target_name)
        temp_name = f"{target_name}_new" if old is not None else target_name
        sc = bpy.data.scenes.new(temp_name)
        ensure_scene_world(sc)
        reset_scene_owner_tag(sc, clear_mat_map=True)
        configure_cycles_metalrt(sc)
        activate_scene(sc)

        if old is not None:
            # Remove objects exclusively used by old scene before removing old scene.
            old_objs = list(old.objects)
            bpy.data.scenes.remove(old, do_unlink=True)
            for obj in old_objs:
                if obj.users == 0:
                    try:
                        bpy.data.objects.remove(obj, do_unlink=True)
                    except Exception:
                        pass
            sc.name = target_name
        return sc

    def _prune_stale_sessions(self) -> None:
        live_names = {s.name for s in bpy.data.scenes}
        for sid in list(self._sessions.keys()):
            if self._sessions[sid].scene_name not in live_names:
                self._sessions[sid].branch_store.clear()
                del self._sessions[sid]

    # ------------------------------------------------------------------
    # RPC Method Handlers
    # ------------------------------------------------------------------

    def _handle_ping(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "share_scene_inspect": True,
            "blender_version": list(bpy.app.version),
            "metalrt": is_metalrt_active(),
            "pid": os.getpid(),
            "sessions": sorted(self._sessions.keys()),
        }

    def _handle_health(self, _params: dict[str, Any]) -> dict[str, Any]:
        cur_mem, peak_mem = get_process_memory_bytes()
        return {
            "pid": os.getpid(),
            "blender_mem_bytes": cur_mem,
            "blender_peak_bytes": peak_mem,
            "sessions": sorted(self._sessions.keys()),
            "session_revisions": {
                sid: s.scene_revision for sid, s in sorted(self._sessions.items())
            },
            "global_data_revision": self._global_data_revision,
            "active_session": self.active_session,
            "loaded_blend": self.loaded_blend,
            "metalrt": is_metalrt_active(),
            "blender_version": list(bpy.app.version),
        }

    def _clone_scene_isolated(self, base_scene: bpy.types.Scene, target_name: str) -> bpy.types.Scene:
        """Clone `base_scene` with independent objects/cameras/lights/world and shared static meshes."""
        old = bpy.data.scenes.get(target_name)
        temp_name = f"{target_name}_new" if old is not None else target_name

        sc = base_scene.copy()
        sc.name = temp_name
        # Ensure unique world datablock so lighting/env edits never leak across views/sessions.
        if base_scene.world is not None:
            sc.world = base_scene.world.copy()
        else:
            ensure_scene_world(sc)

        # Preserve inherited logical material mapping; writes will COW with OBJECT-linked slots.
        reset_scene_owner_tag(sc, clear_mat_map=False)

        # Replace shared object/collection links with per-scene Object copies.
        # Static MESH/CURVES datablocks stay shared (COW on mutation); CAMERA and LIGHT
        # datablocks are deep-copied so lens/DOF/clip/energy changes never leak across views.
        obj_map: dict[bpy.types.Object, bpy.types.Object] = {}

        def _populate_collection(
            src_col: bpy.types.Collection,
            dst_col: bpy.types.Collection,
        ) -> None:
            for orig_obj in list(src_col.objects):
                new_obj = obj_map.get(orig_obj)
                if new_obj is None:
                    new_obj = orig_obj.copy()
                    if new_obj.type == "CAMERA" and new_obj.data is not None:
                        new_obj.data = orig_obj.data.copy()
                    elif new_obj.type == "LIGHT" and new_obj.data is not None:
                        new_obj.data = orig_obj.data.copy()
                    obj_map[orig_obj] = new_obj
                dst_col.objects.link(new_obj)
            for src_child in list(src_col.children):
                dst_child = bpy.data.collections.new(src_child.name)
                dst_col.children.link(dst_child)
                _populate_collection(src_child, dst_child)

        for linked_obj in list(sc.collection.objects):
            sc.collection.objects.unlink(linked_obj)
        for linked_col in list(sc.collection.children):
            sc.collection.children.unlink(linked_col)
        _populate_collection(base_scene.collection, sc.collection)

        # Remap internal parent, camera focus, and constraint target references.
        for orig_obj, new_obj in obj_map.items():
            if orig_obj.parent in obj_map:
                new_obj.parent = obj_map[orig_obj.parent]
            if new_obj.type == "CAMERA" and new_obj.data is not None:
                focus_obj = getattr(new_obj.data.dof, "focus_object", None)
                if focus_obj in obj_map:
                    new_obj.data.dof.focus_object = obj_map[focus_obj]
            for con in new_obj.constraints:
                tgt = getattr(con, "target", None)
                if tgt in obj_map:
                    con.target = obj_map[tgt]

        if base_scene.camera in obj_map:
            sc.camera = obj_map[base_scene.camera]
        elif base_scene.camera is not None:
            cam_copy = base_scene.camera.copy()
            if cam_copy.data is not None:
                cam_copy.data = base_scene.camera.data.copy()
            sc.collection.objects.link(cam_copy)
            sc.camera = cam_copy

        configure_cycles_metalrt(sc)
        activate_scene(sc)

        if old is not None:
            old_objs = list(old.objects)
            bpy.data.scenes.remove(old, do_unlink=True)
            for obj in old_objs:
                if obj.users == 0:
                    try:
                        bpy.data.objects.remove(obj, do_unlink=True)
                    except Exception:
                        pass
            sc.name = target_name
        return sc

    def _remove_scene_safely(self, scene_name: str) -> None:
        sc = bpy.data.scenes.get(scene_name)
        if sc is None:
            return
        self._exit_lookdev_mode(sc)
        if len(bpy.data.scenes) <= 1:
            idle = bpy.data.scenes.new("_albedo_idle")
            activate_scene(idle)
        else:
            other = next(s for s in bpy.data.scenes if s != sc)
            activate_scene(other)
        sc_objs = list(sc.objects)
        bpy.data.scenes.remove(sc, do_unlink=True)
        for obj in sc_objs:
            if obj.users == 0:
                try:
                    bpy.data.objects.remove(obj, do_unlink=True)
                except Exception:
                    pass

    def _refresh_loaded_blend_summary(self) -> None:
        paths = {s.blend_path for s in self._sessions.values()}
        if len(paths) == 1:
            self.loaded_blend = next(iter(paths))
        else:
            self.loaded_blend = None

    def _load_blend_isolated(
        self,
        sid: str,
        abs_path: str,
        req_scene_name: str | None = None,
        *,
        snapshot: bool = False,
    ) -> bpy.types.Scene:
        """Append one scene and its reachable datablocks from `abs_path` without disturbing other sessions."""
        prev_scenes = set(bpy.data.scenes)
        prev_mats = set(bpy.data.materials)

        with bpy.data.libraries.load(abs_path, link=False) as (data_from, _data_to):
            available_scenes = list(data_from.scenes)
            if not available_scenes:
                raise ValueError(f"Blend file contains no scenes: {abs_path}")
            if snapshot and req_scene_name not in available_scenes:
                raise ValueError("The exported scene is missing from the render snapshot")
            src_mat_names = set(data_from.materials)
            src_scene_name = (
                req_scene_name
                if (req_scene_name and req_scene_name in available_scenes)
                else available_scenes[0]
            )

        # Park colliding existing material names so imported materials preserve exact logical names.
        with scoped_material_name_park(src_mat_names):
            with bpy.data.libraries.load(abs_path, link=False) as (_df, data_to):
                data_to.scenes = [src_scene_name]

        # Additional scenes can arrive through compositor dependencies. The
        # library loader gives us the actual requested ID even after renaming.
        if snapshot:
            sc = data_to.scenes[0]
        else:
            sc = next((s for s in bpy.data.scenes if s not in prev_scenes), None)
        if sc is None:
            raise RuntimeError(f"Failed to append scene '{src_scene_name}' from {abs_path}")

        owner_tag = reset_scene_owner_tag(sc, clear_mat_map=True)
        mat_map: dict[str, str] = {}
        new_mats = [m for m in bpy.data.materials if m not in prev_mats]
        for mat in new_mats:
            logical = get_material_logical_name(mat)
            mat["_albedo_logical_name"] = logical
            mat["_albedo_owner_tag"] = owner_tag
            mat.name = make_scoped_material_name(owner_tag, logical)
            mat_map[logical] = mat.name
        set_scene_mat_map(sc, mat_map)

        # Ensure unique world datablock and camera/light independence inside the new scene.
        if sc.world is not None and int(getattr(sc.world, "users", 1)) > 1:
            sc.world = sc.world.copy()
        else:
            ensure_scene_world(sc)
        seen_cam_data: set[Any] = set()
        for obj in sc.objects:
            if obj.type == "CAMERA" and obj.data is not None:
                if obj.data in seen_cam_data or int(getattr(obj.data, "users", 1)) > 1:
                    obj.data = obj.data.copy()
                seen_cam_data.add(obj.data)

        configure_cycles_metalrt(sc, force_refresh=False)
        return sc

    def _handle_session_open(self, params: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        sid = str(params.get("session") or "default").strip() or "default"
        blend_path = params.get("blend_path")
        reset = bool(params.get("reset", True))
        reset_all = bool(params.get("reset_all", False))
        req_scene_name = str(params["scene_name"]) if params.get("scene_name") else None
        snapshot = params.get("_snapshot") is True
        if snapshot and (not blend_path or not req_scene_name or not reset or reset_all):
            raise ValueError("A render snapshot requires an isolated reopen of a named scene")

        if not blend_path:
            # Blank isolated scene inside the shared persistent MetalRT worker.
            existing = self._sessions.get(sid)
            if existing is not None and not reset:
                sc = bpy.data.scenes.get(existing.scene_name)
                if sc is not None:
                    self._exit_lookdev_mode(sc)
                    self.active_session = sid
                    activate_scene(sc)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    return {
                        "session": sid,
                        "scene_name": sc.name,
                        "scene_revision": existing.scene_revision,
                        "objects": len(sc.objects),
                        "elapsed_ms": elapsed_ms,
                    }

            if existing is not None:
                self._exit_lookdev_mode(bpy.data.scenes.get(existing.scene_name))
                existing.branch_store.clear()
            clear_session_temporal_state(sid)
            clear_sequence_checkpoint_state(sid)
            self._clear_incremental(sid)
            sc = self._create_clean_scene(f"albedo_sess_{sid}")
            rev = self._next_revision()
            self._bump_global_data_revision()
            self._sessions[sid] = _SessionState(
                session_id=sid,
                scene_name=sc.name,
                scene_revision=rev,
                blend_path=None,
            )
            self._refresh_loaded_blend_summary()
            self.active_session = sid
            activate_scene(sc)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "session": sid,
                "scene_name": sc.name,
                "scene_revision": rev,
                "objects": len(sc.objects),
                "elapsed_ms": elapsed_ms,
            }

        # Loading a .blend file.
        abs_path = os.path.abspath(str(blend_path))
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Blend file not found: {abs_path}")

        other_sessions = {k: v for k, v in self._sessions.items() if k != sid}
        if reset_all and other_sessions:
            raise _RpcError(
                -32602,
                f"reset_all=True refused while other sessions are active: {sorted(other_sessions)}",
            )

        if not reset:
            existing = self._sessions.get(sid)
            if (
                existing is not None
                and existing.blend_path == abs_path
                and bpy.data.scenes.get(existing.scene_name) is not None
            ):
                sc = bpy.data.scenes[existing.scene_name]
                self._exit_lookdev_mode(sc)
                configure_cycles_metalrt(sc)
                self.active_session = sid
                activate_scene(sc)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return {
                    "session": sid,
                    "scene_name": sc.name,
                    "scene_revision": existing.scene_revision,
                    "objects": len(sc.objects),
                    "blend_path": abs_path,
                    "reused": True,
                    "elapsed_ms": elapsed_ms,
                }
            # Clone an existing live session holding this exact .blend (shared static meshes,
            # deep-copied cameras/lights/world, lazy COW materials).
            donor = next(
                (
                    s
                    for s in self._sessions.values()
                    if s.blend_path == abs_path and bpy.data.scenes.get(s.scene_name) is not None
                ),
                None,
            )
            if donor is not None:
                base_scene = bpy.data.scenes[donor.scene_name]
                self._exit_lookdev_mode(base_scene)
                if existing is not None:
                    self._exit_lookdev_mode(bpy.data.scenes.get(existing.scene_name))
                    existing.branch_store.clear()
                clear_session_temporal_state(sid)
                clear_sequence_checkpoint_state(sid)
                self._clear_incremental(sid)
                sc = self._clone_scene_isolated(base_scene, f"albedo_sess_{sid}")
                rev = self._next_revision()
                self._bump_global_data_revision()
                self._sessions[sid] = _SessionState(
                    session_id=sid,
                    scene_name=sc.name,
                    scene_revision=rev,
                    blend_path=abs_path,
                )
                self._refresh_loaded_blend_summary()
                self.active_session = sid
                activate_scene(sc)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return {
                    "session": sid,
                    "scene_name": sc.name,
                    "scene_revision": rev,
                    "objects": len(sc.objects),
                    "blend_path": abs_path,
                    "reused": True,
                    "elapsed_ms": elapsed_ms,
                }

        # Destructive open_mainfile is strictly restricted to sole-session reset_all=True.
        if reset_all and not other_sessions:
            self._exit_all_lookdev_modes()
            for s in self._sessions.values():
                s.branch_store.clear()
                clear_session_temporal_state(s.session_id)
                clear_sequence_checkpoint_state(s.session_id)
                self._clear_incremental(s.session_id)
            self._sessions.clear()
            clear_session_temporal_state(sid)
            clear_sequence_checkpoint_state(sid)
            self._clear_incremental(sid)
            clear_basis_cache()

            bpy.ops.wm.open_mainfile(filepath=abs_path)
            sc = bpy.context.scene or bpy.data.scenes[0]
            reset_scene_owner_tag(sc, clear_mat_map=True)
            configure_cycles_metalrt(sc, force_refresh=False)
            rev = self._next_revision()
            self._bump_global_data_revision()
            self._sessions[sid] = _SessionState(
                session_id=sid,
                scene_name=sc.name,
                scene_revision=rev,
                blend_path=abs_path,
            )
            self._refresh_loaded_blend_summary()
            self.active_session = sid
            activate_scene(sc)

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "session": sid,
                "scene_name": sc.name,
                "scene_revision": rev,
                "objects": len(sc.objects),
                "blend_path": abs_path,
                "reused": False,
                "load_mode": "open_mainfile",
                "elapsed_ms": elapsed_ms,
            }

        # Isolated multi-tenant .blend load via bpy.data.libraries.load.
        existing = self._sessions.get(sid)
        old_scene_name = existing.scene_name if existing is not None else None
        target_name = f"albedo_sess_{sid}"
        sc = self._load_blend_isolated(
            sid, abs_path, req_scene_name=req_scene_name, snapshot=snapshot
        )

        if existing is not None:
            existing.branch_store.clear()
        clear_session_temporal_state(sid)
        clear_sequence_checkpoint_state(sid)
        self._clear_incremental(sid)

        if old_scene_name is not None and old_scene_name != sc.name:
            self._remove_scene_safely(old_scene_name)
        elif bpy.data.scenes.get(target_name) is not None and bpy.data.scenes.get(target_name) != sc:
            other_owned = any(
                s.scene_name == target_name for k, s in self._sessions.items() if k != sid
            )
            if not other_owned:
                self._remove_scene_safely(target_name)

        if bpy.data.scenes.get(target_name) is None:
            sc.name = target_name

        rev = self._next_revision()
        self._bump_global_data_revision()
        self._sessions[sid] = _SessionState(
            session_id=sid,
            scene_name=sc.name,
            scene_revision=rev,
            blend_path=abs_path,
        )
        self._refresh_loaded_blend_summary()
        self.active_session = sid
        activate_scene(sc)
        if old_scene_name is not None:
            purge_orphans()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "session": sid,
            "scene_name": sc.name,
            "scene_revision": rev,
            "objects": len(sc.objects),
            "blend_path": abs_path,
            "reused": False,
            "load_mode": "libraries_load",
            "elapsed_ms": elapsed_ms,
        }

    def _handle_session_close(self, params: dict[str, Any]) -> dict[str, Any]:
        sid = str(params.get("session") or "default").strip() or "default"
        clear_session_temporal_state(sid)
        clear_sequence_checkpoint_state(sid)
        self._clear_incremental(sid)
        sess = self._sessions.pop(sid, None)
        if sess is not None:
            sess.branch_store.clear()
            sc = bpy.data.scenes.get(sess.scene_name)
            if sc is not None:
                self._exit_lookdev_mode(sc)
                # Blender requires at least one scene to remain in bpy.data.scenes.
                if len(bpy.data.scenes) <= 1:
                    idle = bpy.data.scenes.new("_albedo_idle")
                    activate_scene(idle)
                else:
                    other = next(s for s in bpy.data.scenes if s != sc)
                    activate_scene(other)
                sc_objs = list(sc.objects)
                bpy.data.scenes.remove(sc, do_unlink=True)
                for obj in sc_objs:
                    if obj.users == 0:
                        try:
                            bpy.data.objects.remove(obj, do_unlink=True)
                        except Exception:
                            pass

        self._prune_stale_sessions()
        self._refresh_loaded_blend_summary()
        if self.active_session == sid:
            self.active_session = next(iter(self._sessions.keys()), "")

        gc_stats = purge_orphans()
        self._bump_global_data_revision()
        return {
            "closed": sid,
            "purged_datablocks": gc_stats["purged_datablocks"],
            "freed_bytes": gc_stats["freed_bytes"],
            "blender_mem_bytes": gc_stats["mem_after_bytes"],
            "sessions": sorted(self._sessions.keys()),
        }

    def _handle_scene_inspect(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        include_materials = bool(params.get("include_materials", True))
        res = inspect_scene(
            sc, include_materials=include_materials, fast_meshes=os.getenv("ALBEDO_FAIR_GPU") == "1"
        )
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_scene_skeleton(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        max_objects = int(params.get("max_objects", 128))
        raw_max_tokens = params.get("max_tokens", 380)
        max_tokens = int(raw_max_tokens) if raw_max_tokens is not None else None
        res = build_scene_skeleton(sc, max_objects=max_objects, max_tokens=max_tokens)
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_scene_impact(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        obj_name = params.get("object")
        mat_name = params.get("material")
        if not obj_name and not mat_name:
            raise _RpcError(-32602, "scene.impact requires 'object' or 'material'")
        res = analyze_scene_impact(
            sc,
            object=str(obj_name) if obj_name else None,
            material=str(mat_name) if mat_name else None,
            change_kind=str(params["change_kind"]) if params.get("change_kind") else None,
        )
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_agent_optimize_until(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        raw_max_evals = params.get("max_evals")
        if raw_max_evals is None:
            raw_max_evals = params.get("max_iters", 48)
        res = optimize_until(
            sc,
            branch_store=sess.branch_store,
            camera=params.get("camera"),
            ground_z=float(params.get("ground_z", 0.0)),
            max_evals=int(raw_max_evals),
            time_budget_ms=float(params.get("time_budget_ms", 500.0)),
            checks=params.get("checks"),
            targets=params.get("targets"),
            params=params.get("params"),
            stop_loss=float(params.get("stop_loss", 1e-4)),
            default_object=str(params["object"]) if params.get("object") else None,
            rollback_on_fail=bool(params.get("rollback_on_fail", False)),
        )
        rev = self._bump_session_revision(sess)
        res["scene_revision"] = rev
        return res

    def _handle_scene_apply_ir(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        ops = params.get("ops")
        if not isinstance(ops, list):
            raise _RpcError(-32602, "scene.apply_ir requires 'ops' list")
        res = apply_ir(sc, ops=ops, allow_exec_safe=self.allow_exec_safe)
        rev = self._bump_session_revision(sess)
        res["scene_revision"] = rev
        return res

    def _handle_verify(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        verify_extra = _filter_supported_kwargs(
            verify_scene,
            {"backdrop_objects": params.get("backdrop_objects")}
            if params.get("backdrop_objects") is not None
            else {},
        )
        res = verify_scene(
            sc,
            camera=params.get("camera"),
            checks=params.get("checks"),
            ground_z=float(params.get("ground_z", 0.0)),
            radiance_probe=bool(params.get("radiance_probe", False)),
            **verify_extra,
        )
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_solve_lighting(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        res = solve_lighting(
            sc,
            camera=params.get("camera"),
            lights=params.get("lights"),
            target_exr=params.get("target_exr"),
            target_weights=params.get("target_weights"),
            res=params.get("res") or (512, 384),
            basis_samples=int(params.get("basis_samples", 16)),
            candidates=int(params.get("candidates", 512)),
            region_mask=params.get("region_mask"),
            min_weight=float(params.get("min_weight", 0.0)),
            max_weight=float(params.get("max_weight", 5.0)),
            apply_solution=bool(params.get("apply_solution", False)),
            seed_a=int(params.get("seed_a", 101)),
            seed_b=int(params.get("seed_b", 202)),
            scene_revision=sess.scene_revision,
            global_data_revision=self._global_data_revision,
            use_basis_cache=bool(params.get("use_basis_cache", True)),
        )
        if res.get("applied"):
            self._bump_session_revision(sess)
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_solve_constraints(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        if "object" not in params:
            raise _RpcError(-32602, "solve_constraints requires 'object'")
        res = solve_constraints(
            sc,
            object_name=str(params["object"]),
            targets=list(params.get("targets") or []),
            params=list(params.get("params") or []),
            max_iters=int(params.get("max_iters", 12)),
        )
        rev = self._bump_session_revision(sess)
        res["scene_revision"] = rev
        return res

    def _handle_render(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        raw_upscale = params.get("upscale_factor")
        raw_inproc = params.get("inprocess_metalfx")
        raw_seed = params.get("seed")
        render_extra = _filter_supported_kwargs(
            render_scene,
            {"seed": int(raw_seed)} if raw_seed is not None else {},
        )
        render_args = dict(
            camera=params.get("camera"),
            res=params.get("res") or (960, 720),
            samples=int(params.get("samples", 64)),
            output_path=str(params.get("output_path") or ""),
            engine=str(params.get("engine") or "CYCLES"),
            curve_shape=str(params.get("curve_shape") or "RIBBONS"),
            shm_out=bool(params.get("shm_out", False)),
            shm_direct=bool(params.get("shm_direct", False)),
            upscale_factor=float(raw_upscale) if raw_upscale is not None else None,
            inprocess_metalfx=bool(raw_inproc) if raw_inproc is not None else None,
            **render_extra,
        )
        if "_yield_control" in params or params.get("yield_every_samples") is not None:
            try:
                res = render_controlled(render_scene, sc, params, **render_args)
            except RenderCancelled as exc:
                raise _RpcError(-32800, str(exc)) from exc
            except ValueError as exc:
                raise _RpcError(-32602, str(exc)) from exc
        else:
            res = render_scene(sc, **render_args)
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_render_roi(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        if "object" not in params:
            raise _RpcError(-32602, "render_roi requires 'object'")
        raw_seed = params.get("seed")
        roi_extra = _filter_supported_kwargs(
            render_roi,
            {"seed": int(raw_seed)} if raw_seed is not None else {},
        )
        res = render_roi(
            sc,
            object_name=str(params["object"]),
            camera=params.get("camera"),
            pad=float(params.get("pad", 1.8)),
            res=params.get("res") or (1024, 768),
            samples=int(params.get("samples", 48)),
            output_path=str(params.get("output_path") or ""),
            shm_out=bool(params.get("shm_out", False)),
            shm_direct=bool(params.get("shm_direct", False)),
            **roi_extra,
        )
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_render_turbo(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        raw_jitter = params.get("jitter_frames")
        raw_reset = params.get("reset_history")
        raw_inproc = params.get("inprocess_metalfx")
        raw_upscale = params.get("upscale_factor")
        extra: dict[str, Any] = {}
        if params.get("subframes") is not None:
            extra["subframes"] = int(params["subframes"])
        if params.get("refine_fraction") is not None:
            extra["refine_fraction"] = float(params["refine_fraction"])
        if params.get("refine_samples") is not None:
            extra["refine_samples"] = int(params["refine_samples"])
        if params.get("native_edge") is not None:
            extra["native_edge"] = bool(params["native_edge"])
        supported_extra = _filter_supported_kwargs(render_turbo, extra)
        res = render_turbo(
            sc,
            camera=params.get("camera"),
            res=params.get("res") or (1280, 960),
            samples=int(params.get("samples", 16)),
            scale=float(params.get("scale", 0.5)),
            mode=str(params.get("mode") or "auto"),
            jitter_frames=int(raw_jitter) if raw_jitter is not None else None,
            output_path=str(params.get("output_path") or ""),
            shm_out=bool(params.get("shm_out", False)),
            curve_shape=str(params.get("curve_shape") or "RIBBONS"),
            color_pipeline=str(params.get("color_pipeline") or "blender_exact"),
            session_history=bool(params.get("session_history", False)),
            reset_history=bool(raw_reset) if raw_reset is not None else None,
            session_id=sess.session_id,
            backend=str(params.get("backend") or "auto"),
            inprocess_metalfx=bool(raw_inproc) if raw_inproc is not None else None,
            upscale_factor=float(raw_upscale) if raw_upscale is not None else None,
            shm_direct=bool(params.get("shm_direct", False)),
            **supported_extra,
        )
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_render_sequence(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        raw_total = params.get("total_frames")
        raw_frames_param = (
            params.get("frames")
            if params.get("frames") is not None
            else params.get("frame_count")
        )
        if raw_frames_param is not None:
            req_frames_val = int(raw_frames_param)
            if req_frames_val < 1 or req_frames_val > 10_000:
                raise ValueError(
                    f"render.sequence requires 1 <= frames <= 10000, got {req_frames_val}"
                )
        if raw_total is not None:
            total_val = int(raw_total)
            if total_val < 1 or total_val > 10_000:
                raise ValueError(
                    f"render.sequence requires 1 <= total_frames <= 10000, got {total_val}"
                )
            if raw_frames_param is not None and int(raw_frames_param) != total_val:
                raise ValueError(
                    f"render.sequence 'frames' ({int(raw_frames_param)}) disagrees with 'total_frames' ({total_val})"
                )
            frames = total_val
        elif raw_frames_param is not None:
            frames = int(raw_frames_param)
        else:
            frames = 8
        orbit_deg = 45.0 if params.get("orbit_deg") is None else float(params["orbit_deg"])
        warmup_samples = 16 if params.get("warmup_samples") is None else int(params["warmup_samples"])
        samples = 4 if params.get("samples") is None else int(params["samples"])
        scale = 0.5 if params.get("scale") is None else float(params["scale"])
        raw_start = (
            params.get("start_frame_idx")
            if params.get("start_frame_idx") is not None
            else params.get("frame_start")
        )
        raw_max_frames = params.get("max_frames")
        raw_ckpt = params.get("checkpoint_frames")
        raw_seq_id = (
            params.get("sequence_id")
            if params.get("sequence_id") is not None
            else params.get("checkpoint_token")
        )
        res = render_sequence(
            sc,
            camera=params.get("camera"),
            res=params.get("res") or (1280, 960),
            frames=frames,
            orbit_deg=orbit_deg,
            warmup_samples=warmup_samples,
            samples=samples,
            scale=scale,
            mode=str(params.get("mode") or "denoised"),
            output_dir=str(params.get("output_dir") or ""),
            shm_out=bool(params.get("shm_out", False)),
            color_pipeline=str(params.get("color_pipeline") or "fast_agx"),
            curve_shape=str(params.get("curve_shape") or "RIBBONS"),
            start_frame_idx=int(raw_start) if raw_start is not None else 0,
            timeline_start=int(params["timeline_start"]) if params.get("timeline_start") is not None else None,
            max_frames=int(raw_max_frames) if raw_max_frames is not None else None,
            checkpoint_frames=int(raw_ckpt) if raw_ckpt is not None else None,
            sequence_id=str(raw_seq_id) if raw_seq_id is not None else None,
            session_id=sess.session_id,
        )
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_render_lookdev(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"), exit_lookdev=False)
        raw_angles = params.get("angles")
        angles = [float(a) for a in raw_angles] if raw_angles is not None else None
        samples = 8 if params.get("samples") is None else int(params["samples"])
        scale = 1.0 if params.get("scale") is None else float(params["scale"])
        raytracing = True if params.get("raytracing") is None else bool(params["raytracing"])
        hair_lod = "auto" if params.get("hair_lod") is None else str(params["hair_lod"])
        extra: dict[str, Any] = {}
        if params.get("format") is not None:
            extra["format"] = str(params["format"])
        if params.get("jpeg_quality") is not None:
            extra["jpeg_quality"] = float(params["jpeg_quality"])
        if params.get("persistent_preview") is not None:
            extra["persistent_preview"] = bool(params["persistent_preview"])
        if params.get("inprocess_upscale") is not None:
            extra["inprocess_upscale"] = bool(params["inprocess_upscale"])
        lookdev_fn = getattr(lookdev_render, "render_lookdev", render_lookdev)
        supported_extra = _filter_supported_kwargs(lookdev_fn, extra)
        res = lookdev_fn(
            sc,
            camera=params.get("camera"),
            res=params.get("res") or (1280, 960),
            samples=samples,
            angles=angles,
            scale=scale,
            output_path=str(params.get("output_path") or ""),
            output_dir=str(params.get("output_dir") or ""),
            shm_out=bool(params.get("shm_out", False)),
            raytracing=raytracing,
            hair_lod=hair_lod,
            scene_revision=self._global_data_revision,
            **supported_extra,
        )
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_scene_memory_audit(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        res = memory_audit(sc)
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_scene_compress(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        dedup_meshes = True if params.get("dedup_meshes") is None else bool(params["dedup_meshes"])
        max_tex_res = 2048 if params.get("max_tex_res") is None else int(params["max_tex_res"])
        purge_orphans = True if params.get("purge_orphans") is None else bool(params["purge_orphans"])
        extra: dict[str, Any] = {}
        if params.get("astc_sidecars") is not None:
            extra["astc_sidecars"] = bool(params["astc_sidecars"])
        for opt_key in (
            "astc_block_size",
            "astc_quality",
            "astc_include_data_maps",
            "force_regenerate_sidecars",
            "sidecar_dir",
        ):
            if params.get(opt_key) is not None:
                extra[opt_key] = params[opt_key]
        supported_extra = _filter_supported_kwargs(compress_scene, extra)
        res = compress_scene(
            sc,
            dedup_meshes=dedup_meshes,
            max_tex_res=max_tex_res,
            purge_orphans=purge_orphans,
            curve_shape=str(params.get("curve_shape") or "RIBBONS"),
            **supported_extra,
        )
        rev = self._bump_session_revision(sess)
        if self.loaded_blend is not None:
            for other in self._sessions.values():
                if other is not sess:
                    self._bump_session_revision(other)
        res["scene_revision"] = rev
        return res

    def _handle_solve_differentiable(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        target_image = params.get("target_image")
        if not target_image:
            raise _RpcError(-32602, "solve.differentiable requires 'target_image'")
        raw_params = params.get("parameters")
        if not isinstance(raw_params, list) or not raw_params:
            raise _RpcError(-32602, "solve.differentiable requires a non-empty 'parameters' list")
        max_steps = 24 if params.get("max_steps") is None else int(params["max_steps"])
        apply_flag = True if params.get("apply") is None else bool(params["apply"])
        seed = 42 if params.get("seed") is None else int(params["seed"])
        extra: dict[str, Any] = {}
        if params.get("backend") is not None:
            extra["backend"] = str(params["backend"])
        if params.get("prb_max_mem_mb") is not None:
            extra["prb_max_mem_mb"] = float(params["prb_max_mem_mb"])
        for opt_key in ("prb_samples", "prb_chunk_samples", "loss_mode"):
            if params.get(opt_key) is not None:
                extra[opt_key] = params[opt_key]
        supported_extra = _filter_supported_kwargs(solve_differentiable, extra)
        res = solve_differentiable(
            sc,
            target_image=str(target_image),
            parameters=raw_params,
            max_steps=max_steps,
            res=params.get("res") or (160, 120),
            mode=str(params.get("mode") or "eevee"),
            apply=apply_flag,
            camera=params.get("camera"),
            seed=seed,
            **supported_extra,
        )
        if res.get("applied"):
            self._bump_session_revision(sess)
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_branch_snapshot(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        res = sess.branch_store.snapshot(sc, label=str(params.get("label") or ""))
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_branch_checkout(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        if "commit_id" not in params:
            raise _RpcError(-32602, "branch.checkout requires 'commit_id'")
        res = sess.branch_store.checkout(sc, commit_id=str(params["commit_id"]))
        rev = self._bump_session_revision(sess)
        res["scene_revision"] = rev
        return res

    def _handle_branch_diff(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, _ = self._ensure_session_scene(params.get("session"))
        if "from" not in params or "to" not in params:
            raise _RpcError(-32602, "branch.diff requires 'from' and 'to'")
        res = sess.branch_store.diff(str(params["from"]), str(params["to"]))
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_branch_bisect(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        commits = params.get("commits")
        if not isinstance(commits, list) or not commits:
            raise _RpcError(-32602, "branch.bisect requires a non-empty 'commits' list")
        oracle_code = params.get("oracle_code")
        ground_z = float(params.get("ground_z", 0.0))
        camera = params.get("camera")
        checks = params.get("checks")

        def _verify_cb(target_scene: bpy.types.Scene) -> dict[str, Any]:
            return verify_scene(
                target_scene,
                camera=camera,
                checks=checks,
                ground_z=ground_z,
                radiance_probe=False,
            )

        res = sess.branch_store.bisect(
            sc,
            commits=[str(c) for c in commits],
            oracle_code=str(oracle_code) if oracle_code else None,
            verify_fn=_verify_cb,
        )
        rev = self._bump_session_revision(sess)
        res["scene_revision"] = rev
        return res

    def _handle_export(self, params: dict[str, Any]) -> dict[str, Any]:
        sess, sc = self._ensure_session_scene(params.get("session"))
        res = export_scene(
            sc,
            fmt=str(params.get("format") or "glb"),
            output_path=str(params.get("output_path") or ""),
        )
        res["scene_revision"] = sess.scene_revision
        if params.get("_snapshot") is True:
            res["scene_name"] = sc.name
        return res

    def _handle_render_relight_batch(self, params: dict[str, Any]) -> dict[str, Any]:
        if _render_relight_batch is None:
            raise _RpcError(-32601, "Method not found: 'render.relight_batch'")
        sess, sc = self._ensure_session_scene(params.get("session"))
        res = _render_relight_batch(
            sc,
            params,
            session_id=sess.session_id,
            scene_revision=sess.scene_revision,
        )
        res["scene_revision"] = sess.scene_revision
        return res

    def _handle_render_residual_edit(self, params: dict[str, Any]) -> dict[str, Any]:
        if _render_residual_edit is None:
            raise _RpcError(-32601, "Method not found: 'render.residual_edit'")
        sess, sc = self._ensure_session_scene(params.get("session"))
        res = _render_residual_edit(
            sc,
            params,
            session_id=sess.session_id,
            scene_revision=sess.scene_revision,
            apply_ir_fn=lambda target_scene, ops: apply_ir(
                target_scene, ops=ops, allow_exec_safe=self.allow_exec_safe
            ),
        )
        if res.get("applied"):
            res["scene_revision"] = self._bump_session_revision(sess)
        else:
            res["scene_revision"] = sess.scene_revision
        return res

    def _handle_gc(self, _params: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._exit_all_lookdev_modes()
        stats = purge_orphans()
        self._bump_global_data_revision()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {"ok": True, **stats, "elapsed_ms": elapsed_ms}

    def _dispatch(self, method: str, params: dict[str, Any]) -> Any:
        handlers = {
            "ping": self._handle_ping,
            "health": self._handle_health,
            "session.open": self._handle_session_open,
            "session.close": self._handle_session_close,
            "scene.inspect": self._handle_scene_inspect,
            "scene.skeleton": self._handle_scene_skeleton,
            "scene.impact": self._handle_scene_impact,
            "scene.memory_audit": self._handle_scene_memory_audit,
            "scene.compress": self._handle_scene_compress,
            "scene.apply_ir": self._handle_scene_apply_ir,
            "agent.optimize_until": self._handle_agent_optimize_until,
            "verify": self._handle_verify,
            "solve_lighting": self._handle_solve_lighting,
            "solve_constraints": self._handle_solve_constraints,
            "solve.differentiable": self._handle_solve_differentiable,
            "render": self._handle_render,
            "render_roi": self._handle_render_roi,
            "render.turbo": self._handle_render_turbo,
            "render.sequence": self._handle_render_sequence,
            "render.lookdev": self._handle_render_lookdev,
            "branch.snapshot": self._handle_branch_snapshot,
            "branch.checkout": self._handle_branch_checkout,
            "branch.diff": self._handle_branch_diff,
            "branch.bisect": self._handle_branch_bisect,
            "export": self._handle_export,
            "gc": self._handle_gc,
        }
        if _render_relight_batch is not None:
            handlers["render.relight_batch"] = self._handle_render_relight_batch
        if _render_residual_edit is not None:
            handlers["render.residual_edit"] = self._handle_render_residual_edit
        if self._extra_handlers:
            handlers.update(self._extra_handlers)
        fn = handlers.get(method)
        if fn is None:
            raise _RpcError(-32601, f"Method not found: '{method}'")
        return fn(params)

    # ------------------------------------------------------------------
    # JSON-RPC 2.0 Framing & Socket Loop
    # ------------------------------------------------------------------

    def _process_line(self, raw_line: bytes) -> bytes | None:
        if not raw_line.strip():
            return None
        req_id: Any = None
        try:
            msg = json.loads(raw_line.decode("utf-8"))
        except Exception as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            return (json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8")

        if not isinstance(msg, dict) or not isinstance(msg.get("method"), str):
            resp = {
                "jsonrpc": "2.0",
                "id": msg.get("id") if isinstance(msg, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
            }
            return (json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8")

        req_id = msg.get("id")
        method = msg["method"]
        params = msg.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Request 'params' must be a JSON object"},
            }
            return (json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8")

        try:
            result = self._dispatch(method, params)
            resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
        except _RpcError as rpc_err:
            err_obj: dict[str, Any] = {"code": rpc_err.code, "message": rpc_err.message}
            if rpc_err.data is not None:
                err_obj["data"] = rpc_err.data
            resp = {"jsonrpc": "2.0", "id": req_id, "error": err_obj}
        except Exception as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32000,
                    "message": str(exc),
                    "data": {
                        "type": type(exc).__name__,
                        "traceback": traceback.format_exc(limit=8),
                    },
                },
            }

        return (json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8")

    def _close_client(self, conn: socket.socket) -> None:
        self._client_buffers.pop(conn, None)
        try:
            self._selector.unregister(conn)
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass

    def _accept_client(self, server_sock: socket.socket) -> None:
        try:
            conn, _ = server_sock.accept()
            conn.setblocking(False)
            self._client_buffers[conn] = bytearray()
            self._selector.register(conn, selectors.EVENT_READ, data="client")
        except OSError:
            pass

    def _read_client(self, conn: socket.socket) -> None:
        buf = self._client_buffers.get(conn)
        if buf is None:
            self._close_client(conn)
            return
        try:
            chunk = conn.recv(65536)
        except BlockingIOError:
            return
        except OSError:
            self._close_client(conn)
            return

        if not chunk:
            self._close_client(conn)
            return

        buf.extend(chunk)
        if len(buf) > MAX_CONTROL_MSG_BYTES:
            err_payload = (
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32000,
                            "message": f"Control message exceeds {MAX_CONTROL_MSG_BYTES} byte limit",
                        },
                    },
                    separators=(",", ":"),
                )
                + "\n"
            ).encode("utf-8")
            try:
                conn.setblocking(True)
                conn.sendall(err_payload)
            except OSError:
                pass
            self._close_client(conn)
            return

        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            line = bytes(buf[:nl])
            del buf[: nl + 1]
            reply = self._process_line(line)
            if reply is not None:
                try:
                    conn.setblocking(True)
                    conn.sendall(reply)
                    conn.setblocking(False)
                except OSError:
                    self._close_client(conn)
                    return

    def request_shutdown(self, *_args: Any) -> None:
        self._running = False

    def serve_forever(self) -> None:
        """Bind Unix Domain Socket and run the main-thread NDJSON JSON-RPC 2.0 event loop."""
        parent_dir = os.path.dirname(self.socket_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)

        server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server_sock.bind(self.socket_path)
        os.chmod(self.socket_path, 0o600)
        server_sock.listen(32)
        server_sock.setblocking(False)
        self._server_sock = server_sock
        self._selector.register(server_sock, selectors.EVENT_READ, data="server")

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGTERM, self.request_shutdown)
        signal.signal(signal.SIGINT, self.request_shutdown)

        self._running = True
        if not self.quiet:
            sys.stderr.write(
                f"ALBEDO_WORKER_READY socket={self.socket_path} pid={os.getpid()} "
                f"metalrt={is_metalrt_active()}\n"
            )
            sys.stderr.flush()

        try:
            while self._running:
                try:
                    events = self._selector.select(timeout=0.25)
                except InterruptedError:
                    continue
                for key, _mask in events:
                    if key.data == "server":
                        self._accept_client(key.fileobj)  # type: ignore[arg-type]
                    else:
                        self._read_client(key.fileobj)  # type: ignore[arg-type]
        finally:
            self._exit_all_lookdev_modes()
            if prev_sigterm is not None:
                try:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                except Exception:
                    pass
            if prev_sigint is not None:
                try:
                    signal.signal(signal.SIGINT, prev_sigint)
                except Exception:
                    pass
            for conn in list(self._client_buffers.keys()):
                self._close_client(conn)
            try:
                self._selector.unregister(server_sock)
            except Exception:
                pass
            try:
                server_sock.close()
            except Exception:
                pass
            try:
                self._selector.close()
            except Exception:
                pass
            if os.path.exists(self.socket_path):
                try:
                    os.unlink(self.socket_path)
                except OSError:
                    pass
