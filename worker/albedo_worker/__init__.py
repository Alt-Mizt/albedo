"""Albedo persistent Blender 5.2 engine worker package."""

from __future__ import annotations

from typing import Any

__all__ = ["AlbedoWorkerServer"]


def __getattr__(name: str) -> Any:
    if name == "AlbedoWorkerServer":
        from .server import AlbedoWorkerServer

        return AlbedoWorkerServer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
