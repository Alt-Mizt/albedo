"""Small synchronous Albedo v1 client for the daemon or a direct worker."""

import json
import os
import socket
from contextlib import contextmanager
from functools import partial
from itertools import count
from pathlib import Path


MAX_FRAME = 16 * 1024 * 1024


def default_socket():
    runtime = os.getenv("XDG_RUNTIME_DIR")
    return os.getenv("ALBEDO_SOCKET") or (
        str(Path(runtime) / "albedo.sock") if runtime else f"/tmp/albedo-{os.geteuid()}.sock"
    )


class RpcError(RuntimeError):
    def __init__(self, method, error):
        self.code = error["code"]
        self.data = error.get("data")
        super().__init__(f"{method} ({self.code}) {error['message']}")


class AlbedoClient:
    """Use one connection per call so a single-threaded worker can serve other sessions."""

    def __init__(self, socket_path=None, timeout=300):
        self.path = os.fspath(socket_path or default_socket())
        self.timeout = timeout
        self._ids = count(1)

    def call(self, method, params=None, **kwargs):
        request_id = next(self._ids)
        request = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": {**(params or {}), **kwargs},
        }
        payload = json.dumps(request, allow_nan=False, separators=(",", ":")).encode()
        if len(payload) > MAX_FRAME:
            raise ValueError(f"{method} request exceeds 16 MiB")

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout)
            sock.connect(self.path)
            sock.sendall(payload + b"\n")
            with sock.makefile("rb") as stream:
                line = stream.readline(MAX_FRAME + 2)
        if not line.endswith(b"\n"):
            raise ConnectionError(f"{method} missing or unterminated response")
        data = line[:-1].removesuffix(b"\r")
        if len(data) > MAX_FRAME:
            raise ValueError(f"{method} response exceeds 16 MiB")
        reply = json.loads(data.decode("utf-8"))
        if (
            not isinstance(reply, dict)
            or reply.get("jsonrpc") != "2.0"
            or type(reply.get("id")) is not int
            or reply["id"] != request_id
            or ("result" in reply) == ("error" in reply)
        ):
            raise ValueError(f"{method} invalid JSON-RPC response for id {request_id}")
        if "error" in reply:
            raise RpcError(method, reply["error"])
        return reply["result"]

    @contextmanager
    def session(self, name, blend_path=None):
        rpc = partial(self.call, session=name)
        opened = rpc("session.open", reset=True, blend_path=blend_path)
        try:
            if opened["session"] != name:
                raise ValueError(f"Expected session {name}, got {opened['session']}")
            yield rpc
        finally:
            rpc("session.close")
