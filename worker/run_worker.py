"""Entrypoint for the persistent Blender 5.2 Albedo engine worker.

Usage:
    blender --background --factory-startup --python worker/run_worker.py -- --socket /tmp/albedo.sock
"""

from __future__ import annotations

import argparse
import os
import sys


def _parse_worker_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        worker_argv = argv[argv.index("--") + 1 :]
    else:
        worker_argv = []
    parser = argparse.ArgumentParser(prog="albedo_worker")
    parser.add_argument(
        "--socket",
        required=True,
        help="Path to the Unix Domain Socket to bind.",
    )
    parser.add_argument(
        "--allow-exec-safe",
        action="store_true",
        default=False,
        help="Opt-in flag enabling SceneIR exec_safe operations.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress readiness banner on stderr.",
    )
    return parser.parse_args(worker_argv)


def main() -> None:
    worker_dir = os.path.dirname(os.path.abspath(__file__))
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)

    args = _parse_worker_args(sys.argv)

    from albedo_worker.server import AlbedoWorkerServer

    server = AlbedoWorkerServer(
        socket_path=args.socket,
        allow_exec_safe=args.allow_exec_safe,
        quiet=args.quiet,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
