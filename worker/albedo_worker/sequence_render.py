"""M4 Temporal Turntable & Sequence Turbo Renderer using persistent MetalFX history."""

from __future__ import annotations

from collections import OrderedDict
import math
import os
import shutil
import tempfile
import time
from typing import Any

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .shm import write_shm_frame
from .turbo_render import (
    _VALID_MODES,
    _DenoisedGBufferPipeline,
    _allocate_shm_output_path,
    _camera_shift_reference_dim,
    _compute_camera_matrices_metal,
    _compute_internal_res,
    _configure_cycles_curves,
    _enable_cycles_oidn,
    _find_metalfx_binary,
    _halton_jitter_pixels,
    _infer_image_format,
    _invoke_metalfx_denoised,
    _invoke_metalfx_spatial,
    _matrix_to_col_major_list,
    _query_metalfx_info,
    _render_combined_direct_shm,
    _resolve_color_pipeline,
    _resolve_turbo_mode,
    _restore_image_settings,
    _safe_invert_mat4,
    _scoped_env,
    _set_image_settings,
    _snapshot_image_settings,
    _validate_albedo01_shm,
    _view_to_clip_metal_col_major,
    render_turbo,
)
from .utils import (
    activate_scene,
    compute_object_world_aabb,
    configure_cycles_metalrt,
    is_metalrt_active,
    load_image_rgba_f32,
    resolve_camera,
)

_GEOM_TYPES = frozenset({"MESH", "CURVES", "CURVE", "SURFACE", "FONT", "META"})
_TRACK_CONSTRAINT_TYPES = frozenset({"TRACK_TO", "DAMPED_TRACK", "LOCKED_TRACK"})
_MAX_SEQUENCE_FRAMES = 10_000
_MAX_CHECKPOINT_STATES = 16
_SEQUENCE_CHECKPOINT_STATE: OrderedDict[str, dict[str, Any]] = OrderedDict()


def clear_sequence_checkpoint_state(session_id: str | None = None) -> None:
    """Clear preserved temporal sequence checkpoint state (for one session or all)."""
    if session_id is None:
        _SEQUENCE_CHECKPOINT_STATE.clear()
        return
    sid = str(session_id)
    for key in [
        k for k, v in _SEQUENCE_CHECKPOINT_STATE.items() if v.get("session_id") == sid
    ]:
        _SEQUENCE_CHECKPOINT_STATE.pop(key, None)


def _store_sequence_checkpoint_state(seq_key: str, state: dict[str, Any]) -> None:
    if seq_key in _SEQUENCE_CHECKPOINT_STATE:
        _SEQUENCE_CHECKPOINT_STATE.move_to_end(seq_key)
    _SEQUENCE_CHECKPOINT_STATE[seq_key] = state
    while len(_SEQUENCE_CHECKPOINT_STATE) > _MAX_CHECKPOINT_STATES:
        _SEQUENCE_CHECKPOINT_STATE.popitem(last=False)


def _compute_orbit_center(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
) -> Vector:
    """Determine clean world-space orbit pivot for `cam` in `scene`.

    Priority:
      1. Active TrackTo / DampedTrack / LockedTrack constraint target on the camera.
      2. Bounding-box centroid of visible scene meshes/curves (preferring 3D subjects
         over flat oversized ground planes when 3D subjects are present).
      3. Ray-cast hit along camera forward axis, DOF focus distance, or forward projection.
    """
    ev_cam = cam.evaluated_get(depsgraph)
    cam_world = ev_cam.matrix_world
    cam_pos = cam_world.translation.copy()
    cam_fwd = (cam_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()

    # 1. Explicit camera tracking constraint target.
    for con in cam.constraints:
        if getattr(con, "mute", False):
            continue
        if getattr(con, "type", "") in _TRACK_CONSTRAINT_TYPES:
            tgt = getattr(con, "target", None)
            if tgt is not None:
                tgt_pos = tgt.evaluated_get(depsgraph).matrix_world.translation.copy()
                if (tgt_pos - cam_pos).length > 1e-4:
                    return tgt_pos

    # 2. Visible meshes/curves world AABB centroid.
    all_boxes: list[tuple[list[float], list[float], list[float]]] = []
    for obj in scene.objects:
        if obj.type not in _GEOM_TYPES:
            continue
        if obj.hide_render or obj.hide_viewport:
            continue
        try:
            lo, hi = compute_object_world_aabb(obj, depsgraph)
        except Exception:
            continue
        dims = [hi[i] - lo[i] for i in range(3)]
        if max(dims) <= 1e-6:
            continue
        all_boxes.append((lo, hi, dims))

    if all_boxes:
        # Exclude flat oversized floor planes when genuine 3D subject geometry exists.
        non_flat = [b for b in all_boxes if b[2][2] > 1e-3]
        candidates = non_flat if non_flat else all_boxes

        union_lo = [min(b[0][i] for b in candidates) for i in range(3)]
        union_hi = [max(b[1][i] for b in candidates) for i in range(3)]
        centroid = Vector(
            (
                0.5 * (union_lo[0] + union_hi[0]),
                0.5 * (union_lo[1] + union_hi[1]),
                0.5 * (union_lo[2] + union_hi[2]),
            )
        )
        to_centroid = centroid - cam_pos
        if to_centroid.length > 1e-3 and to_centroid.dot(cam_fwd) > 0.0:
            return centroid

    # 3. Ray-cast along camera forward axis, else DOF focus distance, else forward projection.
    try:
        hit, hit_loc, _hit_norm, _hit_idx, _hit_obj, _hit_mat = scene.ray_cast(
            depsgraph, cam_pos, cam_fwd
        )
        if hit and (hit_loc - cam_pos).length > 1e-3:
            return hit_loc.copy()
    except Exception:
        pass

    dof_dist = float(getattr(getattr(cam.data, "dof", None), "focus_distance", 0.0) or 0.0)
    if dof_dist > 0.05:
        return cam_pos + cam_fwd * dof_dist

    origin_proj = (-cam_pos).dot(cam_fwd)
    fallback_dist = origin_proj if origin_proj > 0.25 else max(1.0, cam_pos.length)
    return cam_pos + cam_fwd * fallback_dist


def _orbit_camera_world_matrix(
    orig_cam_world: Matrix,
    target: Vector,
    angle_deg: float,
) -> Matrix:
    """Rotate `orig_cam_world` by `angle_deg` yaw around world Z through `target`."""
    if abs(angle_deg) < 1e-9:
        return orig_cam_world.copy()
    rot_z = Matrix.Rotation(math.radians(angle_deg), 4, "Z")
    return Matrix.Translation(target) @ rot_z @ Matrix.Translation(-target) @ orig_cam_world


def _unlink_paths(paths: list[str]) -> None:
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.unlink(p)
        except OSError:
            pass


def _backward_vectors(
    vector: np.ndarray | None,
    width: int,
    height: int,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray | None, str | None]:
    """Cycles XY is pre minus center in bottom-up pixel units. Flip Y once for Metal.

    Sanitizes sky pixels (valid_mask == False) and Blender's PASS_VECTOR_MAX (10000.0)
    uninitialized sentinel so bogus huge vectors never leak into MetalFX.
    """
    if vector is None or vector.ndim != 3 or vector.shape[:2] != (height, width) or vector.shape[2] < 2:
        return None, "missing_vector"
    xy = np.array(vector[..., :2], dtype=np.float32, order="C", copy=True)
    if not np.isfinite(xy).all() or np.max(np.abs(xy)) > 65504.0:
        return None, "invalid_vector"
    sentinel_mask = (np.abs(xy[..., 0]) >= 9999.0) | (np.abs(xy[..., 1]) >= 9999.0)
    if np.any(sentinel_mask):
        xy[sentinel_mask] = 0.0
    if valid_mask is not None and valid_mask.shape == (height, width):
        xy[~valid_mask] = 0.0
    xy[..., 1] *= -1.0
    return xy, None


def _timeline_cut(
    scene: bpy.types.Scene, cam: bpy.types.Object, previous: tuple | None
) -> tuple[str | None, tuple]:
    """Check explicit cuts, camera replacement and discontinuous view changes."""
    world = cam.matrix_world
    position = world.translation.copy()
    orientation = world.to_quaternion().normalized()
    data = cam.data
    projection = (
        data.type, data.lens, data.shift_x, data.shift_y, data.clip_start,
        data.clip_end, data.ortho_scale, data.sensor_width, data.sensor_height,
        data.sensor_fit, scene.render.pixel_aspect_x, scene.render.pixel_aspect_y,
    )
    state = (cam.name, position, orientation, projection)
    frame = scene.frame_current
    marked = frame in scene.get("cut_frames", ()) or any(
        marker.frame == frame and marker.name.upper().startswith("CUT")
        for marker in scene.timeline_markers
    )
    if marked:
        return "cut_marker", state
    if previous is None:
        return "start_or_resume", state
    name, prev_pos, prev_orientation, prev_projection = previous
    if name != cam.name:
        return "camera_switch", state
    if projection != prev_projection:
        return "projection_change", state
    # cos(angle) from the quaternion dot product includes roll and is
    # invariant to opposite quaternion signs for the same camera pose.
    cos_angle = 2.0 * orientation.dot(prev_orientation) ** 2 - 1.0
    if cos_angle < 0.95 or (position - prev_pos).length > 5.0:
        return "camera_jump", state
    return None, state


def _needs_reveal_reset(scene: bpy.types.Scene) -> bool:
    """In-process 0037 exposes a frame reset for the entire image.

    Invalidate the whole history for independently animated geometry, including
    off-screen casters and deformations. Camera-only motion can reuse history.
    """
    def animated(data: Any) -> bool:
        return getattr(data, "animation_data", None) is not None

    def animated_shader(data: Any) -> bool:
        return animated(data) or animated(getattr(data, "node_tree", None))

    if animated_shader(scene.world):
        return True
    for obj in scene.objects:
        if obj.type == "CAMERA":
            continue
        if (
            animated(obj) or obj.constraints or animated_shader(obj.data)
            or animated(getattr(obj.data, "shape_keys", None))
            or obj.instance_type != "NONE"
            or any(mod.show_render for mod in obj.modifiers if mod.type in {
                "NODES", "CLOTH", "FLUID", "MESH_SEQUENCE_CACHE", "PARTICLE_SYSTEM"
            })
            or obj.is_deform_modified(scene, "RENDER")
        ):
            return True
        if any(animated_shader(slot.material) for slot in obj.material_slots):
            return True
    return False


def render_sequence(
    scene: bpy.types.Scene,
    camera: str | None = None,
    res: list[int] | tuple[int, int] = (1280, 960),
    frames: int = 8,
    orbit_deg: float = 45.0,
    warmup_samples: int = 16,
    samples: int = 4,
    scale: float = 0.5,
    mode: str = "denoised",
    output_dir: str = "",
    shm_out: bool = False,
    color_pipeline: str = "fast_agx",
    curve_shape: str = "RIBBONS",
    start_frame_idx: int = 0,
    max_frames: int | None = None,
    checkpoint_frames: int | None = None,
    sequence_id: str | None = None,
    session_id: str | None = None,
    timeline_start: int | None = None,
) -> dict[str, Any]:
    """Render an N-frame temporal turntable/static sequence with persistent MetalFX history.

    Supports interruptible frame-step execution via `start_frame_idx` and `max_frames` /
    `checkpoint_frames` while preserving MetalFX temporal history and analytical camera motion
    matrices across interleaved agent RPCs. Setting timeline_start selects a
    consecutive, keyframed film preview instead of an orbit. Each checkpoint
    restarts history so edits or interleaved renders cannot leak into the shot.
    ALBEDO_INPROCESS_METALFX=0 selects per-pixel reactive masks in the helper.
    """
    n_frames = int(frames)
    if n_frames < 1 or n_frames > _MAX_SEQUENCE_FRAMES:
        raise ValueError(
            f"render_sequence requires 1 <= frames <= {_MAX_SEQUENCE_FRAMES}, got {frames}"
        )

    start_idx = int(start_frame_idx)
    if start_idx < 0 or start_idx > n_frames:
        raise ValueError(
            f"render_sequence requires 0 <= start_frame_idx <= {n_frames}, got {start_frame_idx}"
        )

    step_limit_candidates: list[int] = []
    if max_frames is not None:
        mf = int(max_frames)
        if mf < 1:
            raise ValueError(f"render_sequence requires max_frames >= 1, got {max_frames}")
        step_limit_candidates.append(mf)
    if checkpoint_frames is not None:
        cf = int(checkpoint_frames)
        if cf < 0:
            raise ValueError(
                f"render_sequence requires checkpoint_frames >= 0, got {checkpoint_frames}"
            )
        if cf > 0:
            step_limit_candidates.append(cf)

    if not output_dir or not str(output_dir).strip():
        raise ValueError("render_sequence requires a non-empty 'output_dir'")

    if not isinstance(res, (list, tuple)) or len(res) != 2:
        raise ValueError("render_sequence 'res' must be a 2-element [W, H] list")
    out_w, out_h = int(res[0]), int(res[1])
    if out_w < 64 or out_h < 64:
        raise ValueError(f"render_sequence requires res >= [64, 64], got [{out_w}, {out_h}]")

    timeline = timeline_start is not None
    if timeline:
        first = int(timeline_start)
        if first < -1048574 or first + n_frames - 1 > 1048574:
            raise ValueError("Timeline lies outside Blender's frame range")
        if scene.render.use_motion_blur or len(scene.view_layers) != 1:
            raise ValueError("Timeline vectors require a single view layer with motion blur off")
    orbit_deg_f = 0.0 if timeline else float(orbit_deg)
    if not math.isfinite(orbit_deg_f):
        raise ValueError(f"render_sequence 'orbit_deg' must be finite, got {orbit_deg}")

    mode_req = str(mode or "denoised").strip().lower()
    if mode_req not in _VALID_MODES:
        raise ValueError(
            f"Unsupported render_sequence mode '{mode}' (expected 'auto', 'denoised', or 'spatial')"
        )

    if timeline and mode_req == "spatial":
        raise ValueError("Timeline vectors require mode=denoised or auto")
    color_pipeline_req = _resolve_color_pipeline(color_pipeline)
    req_warmup_spp = max(1, int(warmup_samples))
    req_steady_spp = max(1, int(samples))
    in_w, in_h = _compute_internal_res(out_w, out_h, scale)

    abs_out_dir = os.path.abspath(str(output_dir))
    os.makedirs(abs_out_dir, exist_ok=True)

    sid = str(session_id) if session_id else f"scene:{scene.name}"
    seq_key = str(sequence_id).strip() if sequence_id else f"{sid}:{abs_out_dir}"
    seq_session_id = f"seq:{seq_key}"
    if timeline:
        seq_session_id = f"film:{sid}:{seq_key}"

    if start_idx == n_frames:
        if not timeline:
            _SEQUENCE_CHECKPOINT_STATE.pop(seq_key, None)
        return {
            "frames": [],
            "frame_count": 0,
            "total_frames": n_frames,
            "start_frame_idx": n_frames,
            "frames_done": n_frames,
            "next_frame_idx": n_frames,
            "next_frame": n_frames,
            "completed": True,
            "checkpoint": False,
            "sequence_id": seq_key,
            "checkpoint_token": seq_key,
            "res": [out_w, out_h],
            "internal_res": [in_w, in_h],
            "warmup_samples": int(req_warmup_spp),
            "samples": int(req_steady_spp),
            "mode_used": mode_req,
            "color_pipeline": color_pipeline_req,
            "shm_direct": False,
            "total_ms": 0.0,
            "avg_frame_ms": 0.0,
            "steady_frame_ms": 0.0,
            "fps": 0.0,
            "metalrt": is_metalrt_active(),
        }

    step_limit = min(step_limit_candidates) if step_limit_candidates else (n_frames - start_idx)
    end_idx = min(n_frames, start_idx + step_limit)

    t_seq0 = time.perf_counter()
    depsgraph = activate_scene(scene)
    cam = resolve_camera(scene, camera)
    if cam is None:
        raise ValueError("render_sequence requires a camera in the scene")

    metalfx_bin = _find_metalfx_binary()
    mfx_info = _query_metalfx_info(metalfx_bin) if metalfx_bin else {}
    selected_mode = _resolve_turbo_mode(mode_req, metalfx_bin, mfx_info)

    native_motion = timeline and os.getenv("ALBEDO_INPROCESS_METALFX", "1").lower() not in (
        "0", "false", "off", "no"
    )
    if timeline and not native_motion and (
        selected_mode != "metalfx_denoised" or not mfx_info.get("reveal_mask")
    ):
        raise RuntimeError("Timeline helper requires a MetalFX build with reveal_mask support")
    if selected_mode == "cycles_fallback" and not native_motion:
        eff_in_w, eff_in_h = out_w, out_h
    else:
        eff_in_w, eff_in_h = in_w, in_h

    vl = scene.view_layers[0]

    # Snapshot ALL mutable Blender scene / view-layer / camera / compositor state for atomic restore.
    # Deliberately keep scene.render.use_persistent_data = True warm across frames and calls.
    orig_engine = scene.render.engine
    orig_cam = scene.camera
    orig_frame = scene.frame_current
    orig_subframe = scene.frame_subframe
    last_camera = None
    native_fallback = False
    orig_rx = scene.render.resolution_x
    orig_ry = scene.render.resolution_y
    orig_pct = scene.render.resolution_percentage
    orig_border = scene.render.use_border
    orig_crop = scene.render.use_crop_to_border
    orig_fp = scene.render.filepath
    orig_use_ext = bool(scene.render.use_file_extension)
    orig_ims = _snapshot_image_settings(scene)
    orig_use_comp = scene.render.use_compositing
    orig_comp_ng = scene.compositing_node_group

    orig_samples = scene.cycles.samples
    orig_seed = scene.cycles.seed
    orig_adaptive = scene.cycles.use_adaptive_sampling
    orig_denoise = scene.cycles.use_denoising
    orig_denoiser = getattr(scene.cycles, "denoiser", None)
    orig_denoise_gpu = getattr(scene.cycles, "denoising_use_gpu", None)
    orig_denoise_qual = getattr(scene.cycles, "denoising_quality", None)
    orig_denoise_input_passes = getattr(scene.cycles, "denoising_input_passes", None)
    orig_vl_denoise = getattr(vl.cycles, "use_denoising", None) if hasattr(vl, "cycles") else None
    orig_curve_shape = getattr(scene.cycles_curves, "shape", None) if hasattr(scene, "cycles_curves") else None

    orig_shift_x = float(cam.data.shift_x)
    orig_shift_y = float(cam.data.shift_y)
    orig_cam_loc = cam.location.copy()
    orig_cam_rot_mode = cam.rotation_mode
    orig_cam_rot_euler = cam.rotation_euler.copy()
    orig_cam_rot_quat = cam.rotation_quaternion.copy()
    orig_cam_rot_axis = tuple(cam.rotation_axis_angle)
    orig_cam_scale = cam.scale.copy()

    orig_store_denoise_passes = bool(vl.cycles.denoising_store_passes)
    orig_pass_diff_col = bool(vl.use_pass_diffuse_color)
    orig_pass_gloss_col = bool(vl.use_pass_glossy_color)
    orig_pass_z = bool(vl.use_pass_z)
    orig_pass_normal = bool(vl.use_pass_normal)
    orig_pass_vector = bool(vl.use_pass_vector)

    depsgraph.update()
    live_cam_eval_world = cam.evaluated_get(depsgraph).matrix_world.copy()

    # Resume preserved checkpoint state when continuing a multi-step sequence (start_idx > 0).
    resumed_ckpt: dict[str, Any] | None = None
    if start_idx == 0 and not timeline:
        _SEQUENCE_CHECKPOINT_STATE.pop(seq_key, None)
    elif not timeline:
        cand = _SEQUENCE_CHECKPOINT_STATE.get(seq_key)
        if (
            cand is not None
            and cand.get("res") == (out_w, out_h)
            and cand.get("internal_res") == (eff_in_w, eff_in_h)
            and cand.get("n_frames") == n_frames
            and abs(float(cand.get("orbit_deg", 0.0)) - orbit_deg_f) < 1e-6
            and cand.get("mode") == selected_mode
            and int(cand.get("last_frame_idx", -1)) == start_idx - 1
        ):
            resumed_ckpt = cand
            _SEQUENCE_CHECKPOINT_STATE.move_to_end(seq_key)

    if resumed_ckpt is not None:
        orig_cam_eval_world = resumed_ckpt["orig_cam_eval_world"].copy()
        orbit_center = resumed_ckpt["orbit_center"].copy()
        base_seed = int(resumed_ckpt["base_seed"])
        prev_vp: np.ndarray | None = (
            resumed_ckpt["prev_vp"].copy() if resumed_ckpt.get("prev_vp") is not None else None
        )
        history_live = True
    else:
        orig_cam_eval_world = live_cam_eval_world
        orbit_center = (
            _compute_orbit_center(scene, cam, depsgraph)
            if (n_frames > 1 and abs(orbit_deg_f) >= 1e-9)
            else orig_cam_eval_world.translation.copy()
        )
        base_seed = int(orig_seed)
        prev_vp = None
        history_live = False

    tmpdir = tempfile.mkdtemp(prefix="albedo_seq_")
    gbuf_pipe: _DenoisedGBufferPipeline | None = None
    shared_shm_files: list[str] = []
    frame_temp_shm: list[str] = []
    owned_out_shm_paths: list[str] = []
    transfer_out_shm = False
    frame_results: list[dict[str, Any]] = []
    effective_color_pipeline = "blender_exact"
    any_shm_direct = False

    try:
        metalrt = configure_cycles_metalrt(scene)
        _configure_cycles_curves(scene, curve_shape)
        scene.camera = cam
        scene.render.resolution_percentage = 100
        scene.render.use_border = False
        scene.render.use_crop_to_border = False
        scene.cycles.use_adaptive_sampling = False

        clip_start = float(cam.data.clip_start)
        clip_end = float(cam.data.clip_end)
        is_ortho = str(getattr(cam.data, "type", "PERSP")).upper() == "ORTHO"
        shift_ref = _camera_shift_reference_dim(cam.data, eff_in_w, eff_in_h)

        # One-time setup outside the frame loop so Cycles MetalRT BVH stays hot.
        motion_shm_path = ""
        if native_motion:
            # 0037/0045 work on the in-process Cycles GPU denoiser buffer. Pre-configure
            # resolution, OIDN/denoising passes, and compositor state ONCE outside the
            # frame loop so render_turbo's finally-restore does not toggle use_denoising
            # off between frames and tear down DenoiserGPU / MetalFX temporal history.
            scene.render.resolution_x, scene.render.resolution_y = out_w, out_h
            _enable_cycles_oidn(scene, metalrt)
            if hasattr(scene.cycles, "denoising_input_passes"):
                try:
                    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
                except Exception:
                    pass
            if hasattr(vl, "cycles") and hasattr(vl.cycles, "use_denoising"):
                try:
                    vl.cycles.use_denoising = True
                except Exception:
                    pass
            scene.compositing_node_group = None
            scene.render.use_compositing = False
            scene.render.use_file_extension = False
        elif selected_mode == "metalfx_denoised":
            assert metalfx_bin is not None
            scene.render.resolution_x = eff_in_w
            scene.render.resolution_y = eff_in_h
            scene.cycles.use_denoising = False

            gbuf_pipe = _DenoisedGBufferPipeline(scene, vl, eff_in_w, eff_in_h, tmpdir)
            gbuf_pipe.capture_motion = timeline
            gbuf_pipe.setup()

            motion_zeros = np.zeros((eff_in_h, eff_in_w, 2), dtype=np.float32)
            motion_shm_path = write_shm_frame(motion_zeros, prefix="seq_mot")["shm_path"]
            shared_shm_files.append(motion_shm_path)

        elif selected_mode == "metalfx_spatial_oidn":
            assert metalfx_bin is not None
            scene.render.resolution_x = eff_in_w
            scene.render.resolution_y = eff_in_h
            _enable_cycles_oidn(scene, metalrt)
            scene.compositing_node_group = None
            scene.render.use_compositing = False
            scene.render.use_file_extension = False
            _set_image_settings(
                scene,
                file_format="OPEN_EXR",
                color_depth="32",
                color_mode="RGBA",
                media_type="IMAGE",
                exr_codec="NONE",
            )
        else:
            scene.render.resolution_x = out_w
            scene.render.resolution_y = out_h
            _enable_cycles_oidn(scene, metalrt)

        manifest_path = os.path.join(tmpdir, "seq_metalfx_manifest.json")

        for i in range(start_idx, end_idx):
            t_f0 = time.perf_counter()
            frame_temp_shm = []
            frame_out_path = os.path.join(abs_out_dir, f"frame_{i:04d}.png")
            frame_spp = req_warmup_spp if i == 0 else req_steady_spp
            angle_deg = (
                0.0
                if (n_frames <= 1 or abs(orbit_deg_f) < 1e-9)
                else orbit_deg_f * (float(i) / float(n_frames - 1))
            )

            reset_reason = None
            frame_meta: dict[str, Any] = {}
            if timeline:
                scene.frame_set(first + i)
                cam = resolve_camera(scene, camera)
                if cam is None or cam.data.type not in {"PERSP", "ORTHO"}:
                    raise ValueError("Timeline requires a perspective or orthographic camera")
                scene.camera = cam
                depsgraph.update()
                reset_reason, last_camera = _timeline_cut(scene, cam, last_camera)
                clip_start, clip_end = float(cam.data.clip_start), float(cam.data.clip_end)
                is_ortho = cam.data.type == "ORTHO"
                frame_meta = {"timeline_frame": first + i, "camera": cam.name}

            # Position camera smoothly around orbit_center (or leave untouched if static).
            if abs(orbit_deg_f) >= 1e-9:
                if abs(angle_deg) >= 1e-9:
                    cam.matrix_world = _orbit_camera_world_matrix(
                        orig_cam_eval_world, orbit_center, angle_deg
                    )
                else:
                    cam.rotation_mode = orig_cam_rot_mode
                    cam.location = orig_cam_loc
                    cam.rotation_euler = orig_cam_rot_euler
                    cam.rotation_quaternion = orig_cam_rot_quat
                    cam.rotation_axis_angle = orig_cam_rot_axis
                    cam.scale = orig_cam_scale
                cam.update_tag()

            if not timeline:
                cam.data.shift_x = orig_shift_x
                cam.data.shift_y = orig_shift_y
                depsgraph.update()

            scene.cycles.samples = frame_spp

            f_cycles_ms = 0.0
            f_gbuffer_ms = 0.0
            f_metalfx_ms = 0.0
            f_encode_ms = 0.0
            f_out_shm_path: str | None = None
            f_shm_bytes = 0
            f_shm_direct = False

            try:
                if native_motion:
                    # Patch 0045 wires per-pixel GPU G-buffer disocclusion + moving-boundary
                    # reactiveMaskTexture directly inside Cycles MetalFX, so animated timelines
                    # preserve temporal accumulation without hard-resetting every frame.
                    # Explicit cut markers / camera switches / projection changes still hard-reset.
                    # Set CYCLES_ALBEDO_METALFX_REACTIVE=0 to force Wave 9's conservative full-frame reset.
                    inproc_reactive = os.getenv("CYCLES_ALBEDO_METALFX_REACTIVE", "1").strip().lower() not in (
                        "0", "false", "off", "no", "none"
                    )
                    if native_fallback:
                        reset_reason = "unpatched_backend"
                    elif reset_reason is None and (not inproc_reactive) and _needs_reveal_reset(scene):
                        reset_reason = "animated_scene"
                    # The native denoising pass carries backward motion and
                    # depth delta. Avoid also allocating the raw XYZW pass.
                    vl.use_pass_vector = False
                    scene.cycles.seed = base_seed
                    edge_spp_env = os.environ.get("ALBEDO_NATIVE_PRIMARY_EDGE_SPP", "4")
                    with _scoped_env({
                        "ALBEDO_NATIVE_PRIMARY_EDGE_SPP": edge_spp_env,
                        "CYCLES_ALBEDO_METALFX_MOTION": "1",
                        "CYCLES_ALBEDO_METALFX_REACTIVE": "1" if inproc_reactive else "0",
                    }):
                        rendered = render_turbo(
                            scene, camera=cam.name, res=(out_w, out_h), samples=frame_spp,
                            scale=scale, mode="denoised", output_path=frame_out_path,
                            shm_out=shm_out, curve_shape=curve_shape,
                            color_pipeline=color_pipeline_req, session_history=True,
                            reset_history=reset_reason is not None, session_id=seq_session_id,
                            backend="inprocess_metalfx", subframes=1, native_edge=True,
                        )
                    f_out_shm_path = rendered.get("shm_path")
                    if f_out_shm_path:
                        owned_out_shm_paths.append(f_out_shm_path)
                    native_fallback = not rendered["inprocess_metalfx"]
                    selected_mode = rendered["mode_used"]
                    eff_in_w, eff_in_h = rendered["internal_res"]
                    effective_color_pipeline = rendered["color_pipeline"]
                    f_shm_bytes = rendered.get("shm_bytes", 0)
                    f_shm_direct = rendered["shm_direct"]
                    any_shm_direct |= f_shm_direct
                    f_cycles_ms = rendered["cycles_ms"]
                    f_gbuffer_ms = rendered["gbuffer_ms"]
                    f_metalfx_ms = rendered["metalfx_ms"]
                    f_encode_ms = rendered["encode_ms"]
                    frame_meta.update(
                        backend=rendered["backend_used"],
                        motion="fallback" if native_fallback else "cycles_backward_requested",
                        reactive_mask=bool(inproc_reactive and not native_fallback),
                        native_edge_spp_requested=int(edge_spp_env) if edge_spp_env.isdigit() else 4,
                    )
                elif selected_mode == "cycles_fallback":
                    file_fmt, depth, color_mode = _infer_image_format(frame_out_path)
                    scene.render.filepath = frame_out_path
                    scene.cycles.seed = base_seed + i * 1009
                    _set_image_settings(scene, file_fmt, depth, color_mode, media_type="IMAGE")
                    effective_color_pipeline = "blender_exact"

                    if shm_out:
                        direct_fb_shm = _allocate_shm_output_path(f"seq_fb_{i:04d}")
                        frame_temp_shm.append(direct_fb_shm)
                        t_c0 = time.perf_counter()
                        with _scoped_env({"CYCLES_ALBEDO_SHM_OUT": direct_fb_shm}):
                            bpy.ops.render.render(write_still=True, scene=scene.name)
                        f_cycles_ms = (time.perf_counter() - t_c0) * 1000.0

                        t_e0 = time.perf_counter()
                        meta = _validate_albedo01_shm(
                            direct_fb_shm, expected_w=out_w, expected_h=out_h
                        )
                        if meta is not None:
                            f_out_shm_path = meta["shm_path"]
                            f_shm_bytes = int(meta["shm_bytes"])
                            f_shm_direct = True
                            any_shm_direct = True
                            frame_temp_shm.remove(direct_fb_shm)
                            owned_out_shm_paths.append(f_out_shm_path)
                        else:
                            _unlink_paths([direct_fb_shm])
                            rgba = load_image_rgba_f32(frame_out_path)
                            shm_info = write_shm_frame(rgba, prefix=f"seq_fb_{i:04d}")
                            f_out_shm_path = shm_info["shm_path"]
                            f_shm_bytes = int(shm_info["shm_bytes"])
                            owned_out_shm_paths.append(f_out_shm_path)
                        f_encode_ms = (time.perf_counter() - t_e0) * 1000.0
                    else:
                        t_c0 = time.perf_counter()
                        bpy.ops.render.render(write_still=True, scene=scene.name)
                        f_cycles_ms = (time.perf_counter() - t_c0) * 1000.0

                elif selected_mode == "metalfx_spatial_oidn":
                    assert metalfx_bin is not None
                    low_exr = os.path.join(tmpdir, f"sp_{i:04d}.exr")
                    scene.cycles.seed = base_seed + i * 1009

                    in_shm_path, _in_bytes, f_cycles_ms, f_gbuffer_ms, f_shm_direct = (
                        _render_combined_direct_shm(
                            scene=scene,
                            expected_w=eff_in_w,
                            expected_h=eff_in_h,
                            shm_prefix=f"seq_sp_in_{i:04d}",
                            fallback_exr_path=low_exr,
                        )
                    )
                    frame_temp_shm.append(in_shm_path)
                    if f_shm_direct:
                        any_shm_direct = True

                    effective_color_pipeline, f_out_shm_path, f_shm_bytes, f_metalfx_ms, f_encode_ms = (
                        _invoke_metalfx_spatial(
                            scene=scene,
                            metalfx_bin=metalfx_bin,
                            mfx_info=mfx_info,
                            in_shm_path=in_shm_path,
                            out_w=out_w,
                            out_h=out_h,
                            abs_out=frame_out_path,
                            shm_out=shm_out,
                            color_pipeline_req=color_pipeline_req,
                        )
                    )
                    if f_out_shm_path is not None:
                        if shm_out:
                            owned_out_shm_paths.append(f_out_shm_path)
                        else:
                            frame_temp_shm.append(f_out_shm_path)
                            f_out_shm_path = None

                else:
                    assert metalfx_bin is not None and gbuf_pipe is not None
                    # Compute unjittered world_to_view & view_proj for analytical camera motion.
                    w2v_mat, _v2c_unjit, curr_vp, cam_world_rot = _compute_camera_matrices_metal(
                        cam, depsgraph, eff_in_w, eff_in_h
                    )
                    world_to_view_cm = _matrix_to_col_major_list(w2v_mat)

                    # Apply Halton sub-pixel jitter across multi-frame sequences for temporal AA/SR.
                    jitter_x, jitter_y = (
                        (0.0, 0.0) if timeline or i == 0
                        else _halton_jitter_pixels(i % 8, max(2, n_frames))
                    )
                    if jitter_x != 0.0 or jitter_y != 0.0:
                        cam.data.shift_x = orig_shift_x - (jitter_x / shift_ref)
                        cam.data.shift_y = orig_shift_y + (jitter_y / shift_ref)
                        depsgraph.update()
                    view_to_clip_cm = _view_to_clip_metal_col_major(cam, depsgraph, eff_in_w, eff_in_h)

                    shm_paths, f_cycles_ms, f_gbuffer_ms = gbuf_pipe.render_and_write_shm(
                        frame_tag=f"seq_{i:04d}",
                        seed=base_seed if timeline else base_seed + i * 1009,
                        cam_world_rot=cam_world_rot,
                        clip_start=clip_start,
                        clip_end=clip_end,
                        is_ortho=is_ortho,
                    )
                    frame_temp_shm.extend(shm_paths.values())

                    frame_motion = motion_shm_path
                    if timeline:
                        motion, problem = _backward_vectors(
                            gbuf_pipe.motion, eff_in_w, eff_in_h, valid_mask=gbuf_pipe.valid_mask
                        )
                        gbuf_pipe.motion = None
                        gbuf_pipe.valid_mask = None
                        if problem:
                            reset_reason = problem
                            frame_meta["motion"] = "fallback"
                        else:
                            frame_motion = write_shm_frame(motion, prefix="seq_vec")["shm_path"]
                            frame_temp_shm.append(frame_motion)
                            active = int(np.count_nonzero(np.any(motion != 0, axis=2)))
                            if not active and not reset_reason and _needs_reveal_reset(scene):
                                reset_reason = "empty_motion"
                            frame_meta.update(
                                motion="cycles_vector", motion_max_px=float(np.abs(motion).max()),
                                motion_nonzero=active,
                            )
                        frame_meta.update(backend="external_metalfx", reveal_mask=True)
                    is_reset = (i == 0) or (not history_live) or reset_reason is not None
                    frame_entry: dict[str, Any] = {
                        "color": shm_paths["color"],
                        "depth": shm_paths["depth"],
                        "motion": frame_motion,
                        "diffuse_albedo": shm_paths["diffuse_albedo"],
                        "specular_albedo": shm_paths["specular_albedo"],
                        "normal": shm_paths["normal"],
                        "roughness": shm_paths["roughness"],
                        "jitter_x": jitter_x,
                        "jitter_y": jitter_y,
                        "motion_vector_scale_x": 1.0,
                        "motion_vector_scale_y": 1.0,
                        "reset_history": is_reset,
                        "world_to_view": world_to_view_cm,
                        "view_to_clip": view_to_clip_cm,
                    }

                    manifest_payload: dict[str, Any] = {
                        "out_width": out_w,
                        "out_height": out_h,
                        "flip_y": True,
                        "depth_reversed": False,
                        "motion_vector_scale_x": 1.0,
                        "motion_vector_scale_y": 1.0,
                        "session_id": seq_session_id,
                        "frames": [frame_entry],
                    }

                    if timeline:
                        manifest_payload["reveal_mask"] = True
                    elif (not is_reset) and (prev_vp is not None):
                        curr_inv_vp = _safe_invert_mat4(curr_vp)
                        if curr_inv_vp is not None:
                            prev_vp_cm = _matrix_to_col_major_list(prev_vp)
                            curr_inv_vp_cm = _matrix_to_col_major_list(curr_inv_vp)
                            frame_entry["motion_mode"] = "analytical"
                            frame_entry["prev_view_proj"] = prev_vp_cm
                            frame_entry["curr_inv_view_proj"] = curr_inv_vp_cm
                            manifest_payload["motion_mode"] = "analytical"
                            manifest_payload["prev_view_proj"] = prev_vp_cm
                            manifest_payload["curr_inv_view_proj"] = curr_inv_vp_cm

                    effective_color_pipeline, f_out_shm_path, f_shm_bytes, f_metalfx_ms, f_encode_ms = (
                        _invoke_metalfx_denoised(
                            scene=scene,
                            metalfx_bin=metalfx_bin,
                            mfx_info=mfx_info,
                            manifest_path=manifest_path,
                            manifest_payload=manifest_payload,
                            abs_out=frame_out_path,
                            shm_out=shm_out,
                            color_pipeline_req=color_pipeline_req,
                            session_id=seq_session_id,
                            history_out=frame_meta if timeline else None,
                        )
                    )
                    if f_out_shm_path is not None:
                        if shm_out:
                            owned_out_shm_paths.append(f_out_shm_path)
                        else:
                            frame_temp_shm.append(f_out_shm_path)
                            f_out_shm_path = None

                    prev_vp = curr_vp.copy()
                    history_live = True
            finally:
                # Immediately unlink per-frame temporary SHM inputs to bound /tmp usage.
                _unlink_paths(frame_temp_shm)
                frame_temp_shm = []

            f_total_ms = (time.perf_counter() - t_f0) * 1000.0
            frame_rec: dict[str, Any] = {
                "index": i,
                "angle_deg": round(angle_deg, 4),
                "output_path": frame_out_path,
                "samples": int(frame_spp),
                "cycles_ms": round(f_cycles_ms, 3),
                "gbuffer_ms": round(f_gbuffer_ms, 3),
                "metalfx_ms": None if f_metalfx_ms is None else round(f_metalfx_ms, 3),
                "encode_ms": round(f_encode_ms, 3),
                "total_ms": round(f_total_ms, 3),
            }
            if timeline:
                frame_rec.update(frame_meta, reset_reason=reset_reason)
            if f_shm_direct:
                frame_rec["shm_direct"] = True
            if shm_out and f_out_shm_path is not None:
                frame_rec["shm_path"] = f_out_shm_path
                frame_rec["shm_bytes"] = f_shm_bytes
            frame_results.append(frame_rec)

        completed = end_idx >= n_frames
        if completed and not timeline:
            _SEQUENCE_CHECKPOINT_STATE.pop(seq_key, None)
        elif not timeline:
            _store_sequence_checkpoint_state(
                seq_key,
                {
                    "session_id": sid,
                    "res": (out_w, out_h),
                    "internal_res": (eff_in_w, eff_in_h),
                    "n_frames": n_frames,
                    "orbit_deg": orbit_deg_f,
                    "mode": selected_mode,
                    "orig_cam_eval_world": orig_cam_eval_world.copy(),
                    "orbit_center": orbit_center.copy(),
                    "base_seed": base_seed,
                    "prev_vp": prev_vp.copy() if prev_vp is not None else None,
                    "last_frame_idx": end_idx - 1,
                },
            )

        rendered_count = len(frame_results)
        total_ms = (time.perf_counter() - t_seq0) * 1000.0
        avg_frame_ms = total_ms / float(rendered_count) if rendered_count > 0 else 0.0
        if start_idx == 0 and rendered_count > 1:
            steady_frame_ms = sum(f["total_ms"] for f in frame_results[1:]) / float(rendered_count - 1)
        elif rendered_count > 0:
            steady_frame_ms = sum(f["total_ms"] for f in frame_results) / float(rendered_count)
        else:
            steady_frame_ms = 0.0
        fps = (1000.0 / steady_frame_ms) if steady_frame_ms > 0.0 else 0.0

        result_payload: dict[str, Any] = {
            "frames": frame_results,
            "frame_count": rendered_count,
            "total_frames": n_frames,
            "start_frame_idx": start_idx,
            "frames_done": end_idx,
            "next_frame_idx": end_idx,
            "next_frame": end_idx,
            "completed": completed,
            "checkpoint": not completed,
            "sequence_id": seq_key,
            "checkpoint_token": seq_key,
            "res": [out_w, out_h],
            "internal_res": [eff_in_w, eff_in_h],
            "warmup_samples": int(req_warmup_spp),
            "samples": int(req_steady_spp),
            "mode_used": selected_mode,
            "color_pipeline": effective_color_pipeline,
            "shm_direct": any_shm_direct,
            "total_ms": round(total_ms, 3),
            "avg_frame_ms": round(avg_frame_ms, 3),
            "steady_frame_ms": round(steady_frame_ms, 3),
            "fps": round(fps, 3),
            "metalrt": is_metalrt_active(),
        }
        transfer_out_shm = bool(shm_out)
        return result_payload

    finally:
        # Atomically restore camera transform, shift, scene, view-layer, and compositor state.
        if not timeline:
            cam.data.shift_x = orig_shift_x
            cam.data.shift_y = orig_shift_y
            cam.rotation_mode = orig_cam_rot_mode
            cam.location = orig_cam_loc
            cam.rotation_euler = orig_cam_rot_euler
            cam.rotation_quaternion = orig_cam_rot_quat
            cam.rotation_axis_angle = orig_cam_rot_axis
            cam.scale = orig_cam_scale
            cam.update_tag()

        vl.cycles.denoising_store_passes = orig_store_denoise_passes
        vl.use_pass_diffuse_color = orig_pass_diff_col
        vl.use_pass_glossy_color = orig_pass_gloss_col
        vl.use_pass_z = orig_pass_z
        vl.use_pass_normal = orig_pass_normal
        if hasattr(vl, "use_pass_vector"):
            vl.use_pass_vector = orig_pass_vector

        scene.compositing_node_group = orig_comp_ng
        scene.render.use_compositing = orig_use_comp
        if gbuf_pipe is not None:
            gbuf_pipe.cleanup()

        if scene.render.engine != orig_engine:
            scene.render.engine = orig_engine
        scene.camera = orig_cam
        scene.render.resolution_x = orig_rx
        scene.render.resolution_y = orig_ry
        scene.render.resolution_percentage = orig_pct
        scene.render.use_border = orig_border
        scene.render.use_crop_to_border = orig_crop
        scene.render.filepath = orig_fp
        scene.render.use_file_extension = orig_use_ext
        _restore_image_settings(scene, orig_ims)

        scene.cycles.samples = orig_samples
        scene.cycles.seed = orig_seed
        scene.cycles.use_adaptive_sampling = orig_adaptive
        scene.cycles.use_denoising = orig_denoise
        if orig_denoiser is not None and hasattr(scene.cycles, "denoiser"):
            try:
                scene.cycles.denoiser = orig_denoiser
            except Exception:
                pass
        if orig_denoise_gpu is not None and hasattr(scene.cycles, "denoising_use_gpu"):
            try:
                scene.cycles.denoising_use_gpu = orig_denoise_gpu
            except Exception:
                pass
        if orig_denoise_qual is not None and hasattr(scene.cycles, "denoising_quality"):
            try:
                scene.cycles.denoising_quality = orig_denoise_qual
            except Exception:
                pass
        if orig_denoise_input_passes is not None and hasattr(scene.cycles, "denoising_input_passes"):
            try:
                scene.cycles.denoising_input_passes = orig_denoise_input_passes
            except Exception:
                pass
        if orig_vl_denoise is not None and hasattr(vl, "cycles") and hasattr(vl.cycles, "use_denoising"):
            try:
                vl.cycles.use_denoising = orig_vl_denoise
            except Exception:
                pass
        if orig_curve_shape is not None and hasattr(scene, "cycles_curves"):
            try:
                scene.cycles_curves.shape = orig_curve_shape
            except Exception:
                pass

        try:
            depsgraph.update()
        except Exception:
            pass

        _unlink_paths(frame_temp_shm)
        _unlink_paths(shared_shm_files)
        if not transfer_out_shm:
            _unlink_paths(owned_out_shm_paths)
        shutil.rmtree(tmpdir, ignore_errors=True)
        if timeline:
            try:
                scene.frame_set(orig_frame, subframe=orig_subframe)
            finally:
                scene.camera = orig_cam
