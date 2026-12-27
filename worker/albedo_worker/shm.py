"""Zero-copy binary frame bus (ALBEDO01) over file-backed POSIX mmap."""

from __future__ import annotations

import itertools
import mmap
import os
import secrets
import stat
import struct
from typing import Any

import numpy as np

SHM_MAGIC = b"ALBEDO01"
HEADER_FMT = "<8sIIIIQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 32 bytes exact

DTYPE_F32 = 1
DTYPE_U8 = 2

MAX_SHM_DIMENSION = 65_536
MAX_SHM_CHANNELS = 64
MAX_SHM_PAYLOAD_BYTES = 2 * 1024 * 1024 * 1024

_CODE_TO_DTYPE: dict[int, tuple[np.dtype[Any], str, int]] = {
    DTYPE_F32: (np.dtype("<f4"), "f32", 4),
    DTYPE_U8: (np.dtype("u1"), "u8", 1),
}

_FRAME_SEQ = itertools.count(1)


def get_shm_dir() -> str:
    """Return and safely ensure the per-user 0700 shared-memory frame directory."""
    uid = os.getuid()
    env_dir = os.environ.get("ALBEDO_SHM_DIR", "").strip()
    shm_dir = os.path.abspath(env_dir) if env_dir else f"/tmp/albedo-shm-{uid}"

    if os.path.lexists(shm_dir):
        st = os.lstat(shm_dir)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f"SHM path '{shm_dir}' is not a regular directory")
        if st.st_uid != uid:
            raise PermissionError(f"SHM directory '{shm_dir}' is not owned by uid {uid}")
        if (st.st_mode & 0o777) != 0o700:
            os.chmod(shm_dir, 0o700)
    else:
        os.makedirs(shm_dir, mode=0o700, exist_ok=True)
        os.chmod(shm_dir, 0o700)

    return shm_dir


def _sanitize_prefix(prefix: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(prefix or "frame"))
    cleaned = cleaned.strip("_")[:48]
    return cleaned or "frame"


def write_shm_frame(arr: np.ndarray, prefix: str = "frame") -> dict[str, Any]:
    """Write a contiguous C-order (H, W, C) array to an atomic ALBEDO01 shared-memory frame."""
    a = np.asarray(arr)
    if a.ndim == 2:
        a = a[:, :, np.newaxis]
    elif a.ndim != 3:
        raise ValueError(f"write_shm_frame expects a 2D or 3D (H, W, C) array, got shape {a.shape}")

    if a.dtype == np.uint8:
        dtype_code = DTYPE_U8
        dtype_str = "u8"
        elem_size = 1
        wire_dtype = np.dtype("u1")
    else:
        dtype_code = DTYPE_F32
        dtype_str = "f32"
        elem_size = 4
        wire_dtype = np.dtype("<f4")

    buf = np.ascontiguousarray(a, dtype=wire_dtype)
    height, width, channels = int(buf.shape[0]), int(buf.shape[1]), int(buf.shape[2])
    if (
        width <= 0
        or height <= 0
        or channels <= 0
        or width > MAX_SHM_DIMENSION
        or height > MAX_SHM_DIMENSION
        or channels > MAX_SHM_CHANNELS
    ):
        raise ValueError(f"Invalid frame dimensions: {width}x{height}x{channels}")

    byte_len = width * height * channels * elem_size
    if byte_len > MAX_SHM_PAYLOAD_BYTES:
        raise ValueError(f"Frame payload ({byte_len} bytes) exceeds {MAX_SHM_PAYLOAD_BYTES} byte limit")

    header = struct.pack(HEADER_FMT, SHM_MAGIC, width, height, channels, dtype_code, byte_len)
    total_bytes = HEADER_SIZE + byte_len

    shm_dir = get_shm_dir()
    safe_prefix = _sanitize_prefix(prefix)
    seq = next(_FRAME_SEQ)
    token = secrets.token_hex(4)
    fname = f"{safe_prefix}_{os.getpid()}_{seq}_{token}.shm"
    final_path = os.path.join(shm_dir, fname)
    tmp_path = os.path.join(shm_dir, f".{fname}.tmp")

    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(header)
                fh.write(memoryview(buf).cast("B"))
                fh.flush()
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        os.replace(tmp_path, final_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

    return {
        "shm_path": final_path,
        "shm_bytes": total_bytes,
        "width": width,
        "height": height,
        "channels": channels,
        "dtype": dtype_str,
    }


def read_shm_frame(path: str) -> tuple[dict[str, Any], np.ndarray]:
    """Memory-map an ALBEDO01 binary frame and return (metadata, zero-copy ndarray view)."""
    abs_path = os.path.abspath(path)
    with open(abs_path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        file_size = fh.tell()
        if file_size < HEADER_SIZE:
            raise ValueError(
                f"SHM frame truncated ({file_size} bytes < {HEADER_SIZE}-byte header): {abs_path}"
            )
        fh.seek(0)
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)

    try:
        magic, width, height, channels, dtype_code, byte_len = struct.unpack(
            HEADER_FMT, mm[:HEADER_SIZE]
        )
        if magic != SHM_MAGIC:
            raise ValueError(f"Invalid ALBEDO01 magic {magic!r} in {abs_path}")
        if dtype_code not in _CODE_TO_DTYPE:
            raise ValueError(f"Unsupported ALBEDO01 dtype code {dtype_code} in {abs_path}")
        if (
            width <= 0
            or height <= 0
            or channels <= 0
            or width > MAX_SHM_DIMENSION
            or height > MAX_SHM_DIMENSION
            or channels > MAX_SHM_CHANNELS
        ):
            raise ValueError(f"Invalid ALBEDO01 dimensions {width}x{height}x{channels} in {abs_path}")

        wire_dtype, dtype_str, elem_size = _CODE_TO_DTYPE[dtype_code]
        expected_len = int(width) * int(height) * int(channels) * elem_size
        if byte_len != expected_len:
            raise ValueError(
                f"ALBEDO01 byte_len mismatch in {abs_path}: header={byte_len}, expected={expected_len}"
            )
        expected_file_size = HEADER_SIZE + byte_len
        if file_size != expected_file_size:
            raise ValueError(
                f"ALBEDO01 file size mismatch in {abs_path}: file={file_size}, expected={expected_file_size}"
            )

        elem_count = int(width) * int(height) * int(channels)
        # Zero-copy view backed directly by the read-only mmap object.
        raw_view = np.frombuffer(mm, dtype=wire_dtype, count=elem_count, offset=HEADER_SIZE)
        arr = np.asarray(raw_view, copy=False).reshape((int(height), int(width), int(channels)))
    except Exception:
        mm.close()
        raise

    meta = {
        "magic": "ALBEDO01",
        "shm_path": abs_path,
        "shm_bytes": expected_file_size,
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "dtype_code": int(dtype_code),
        "dtype": dtype_str,
        "byte_len": int(byte_len),
    }
    return meta, arr
