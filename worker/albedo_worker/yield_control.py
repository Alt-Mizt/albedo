"""One private, single-use command channel per offline Cycles job.

Only the arbiter writes the command byte. Cycles acknowledges at completed
sample batches. A pause retains all scene and accumulation buffers. A
cancelled or unsupported render must never publish its partial output.
"""

from __future__ import annotations

import os
import stat
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable


class RenderCancelled(Exception):
    """A cancellation was acknowledged before publication."""


def _check_control(fd: int) -> None:
    info = os.fstat(fd)
    if (
        not stat.S_ISREG(info.st_mode)
        or stat.S_IMODE(info.st_mode) != 0o600
        or info.st_uid != os.geteuid()
        or info.st_nlink != 1
        or info.st_size != 16
    ):
        raise ValueError("render control must be a private 16-byte file")
    initial = os.pread(fd, 16, 0)
    if initial[0:1] not in (b"R", b"P", b"C") or initial[1:] != b" " * 15:
        raise ValueError("render control must be unused")
    if initial[0:1] == b"C":
        raise RenderCancelled("Render cancelled before submission")


def _terminal_status(fd: int) -> bytes:
    import fcntl

    # Pair with the arbiter's exclusive lock. Its last command may have to
    # roll back if Cycles finished between the command read and write.
    fcntl.flock(fd, fcntl.LOCK_SH)
    try:
        return os.pread(fd, 11, 0)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def _preserve_scene_settings(scene: Any):
    """Undo per-render overrides before publication, including on cancellation."""
    from .render_engine import _LAST_RENDER_SIG

    # render_scene restores the camera, border, output path, format and seed.
    # Its resolution and device overrides normally persist across requests.
    # A cooperative render is read-only with respect to the project revision.
    with ExitStack() as restore:
        restore.callback(_LAST_RENDER_SIG.pop, scene.name, None)
        for owner, fields in (
            (scene.render, ("engine", "use_persistent_data", "resolution_x",
                            "resolution_y", "resolution_percentage")),
            (scene.render.image_settings, ("color_mode",)),
            (scene.cycles, ("device", "samples", "auto_scrambling_distance",
                            "scrambling_distance")),
            (getattr(scene, "cycles_curves", None), ("shape",)),
        ):
            for field in fields:
                if hasattr(owner, field):
                    restore.callback(setattr, owner, field, getattr(owner, field))
        yield


def render_controlled(
    render: Callable[..., dict[str, Any]],
    scene: Any,
    params: dict[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute synchronously on the worker main thread, using a staged output."""
    from .render_engine import _scoped_env

    control = params.get("_yield_control")
    interval = params.get("yield_every_samples")
    if not isinstance(control, str) or not os.path.isabs(control):
        raise ValueError("sample yielding requires an arbiter control channel")
    if type(interval) is not int or not 1 <= interval <= 1 << 24:
        raise ValueError("yield_every_samples must be an integer from 1 to 16777216")
    if (
        kwargs["engine"].upper() != "CYCLES"
        or kwargs["shm_out"]
        or kwargs["shm_direct"]
        or kwargs["inprocess_metalfx"]
        or (kwargs["upscale_factor"] or 1) > 1
        or not kwargs["output_path"]
        or scene.cycles.time_limit
        or scene.render.use_multiview
        or sum(layer.use for layer in scene.view_layers) != 1
        or getattr(scene.cycles, "use_guiding", False)
    ):
        raise ValueError("sample yielding requires an untimed, single-view, unguided Cycles file render")

    target = Path(os.path.abspath(kwargs["output_path"]))
    fd = os.open(control, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        _check_control(fd)
        if target.exists() and os.path.samefile(fd, target):
            raise ValueError("output and render control must differ")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".albedo-render-", dir=target.parent) as scratch:
            staged = Path(scratch) / target.name
            kwargs["output_path"] = str(staged)
            # A worker handles only one request at a time. Restore the environment
            # even if Blender aborts the operator or throws during cancellation.
            with _preserve_scene_settings(scene), _scoped_env({
                "ALBEDO_YIELD_EVERY_SAMPLES": str(interval),
                "ALBEDO_YIELD_CONTROL": control,
                "CYCLES_ALBEDO_SHM_OUT": None,
                "CYCLES_ALBEDO_METALFX": None,
            }):
                try:
                    result = render(scene, **kwargs)
                finally:
                    status = _terminal_status(fd)
                    if status[1:2] == b"C" or status[0:1] == b"C":
                        raise RenderCancelled("Render cancelled at sample boundary")
            if (
                status[1:2] != b"R"
                or status[10:11] != b"D"
                or not status[2:10].isdigit()
                or int(status[2:10]) == 0
                or not os.fstat(fd).st_nlink
            ):
                raise RuntimeError("Cycles did not acknowledge render completion")
            if not staged.is_file() or staged.stat().st_size == 0:
                raise RuntimeError("Cycles did not produce the requested output")
            os.replace(staged, target)
            result["output_path"] = str(target)
            result["yield_every_samples"] = interval
            result["last_tile_samples"] = int(status[2:10])
            return result
    finally:
        os.close(fd)
