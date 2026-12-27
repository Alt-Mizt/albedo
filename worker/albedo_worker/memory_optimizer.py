"""Live Blender 5.2 memory auditor and RAM/VRAM capacity optimizer for Apple Silicon."""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os
import resource
import secrets
import struct
import sys
import time
from typing import Any

import bpy
import numpy as np

from .utils import activate_scene

RUSAGE_INFO_V4 = 4
LARGE_TEXTURE_MIN_BYTES = 4 * 1024 * 1024
LARGE_TEXTURE_MIN_DIM = 1024
FLOAT_SRGB_CONVERT_MIN_PIXELS = 256 * 256

_ATTR_DTYPE_BYTES: dict[str, int] = {
    "FLOAT": 4,
    "INT": 4,
    "FLOAT_VECTOR": 12,
    "FLOAT_COLOR": 16,
    "BYTE_COLOR": 4,
    "STRING": 64,
    "BOOLEAN": 1,
    "FLOAT2": 8,
    "INT8": 1,
    "INT32_2D": 8,
    "QUATERNION": 16,
    "FLOAT4X4": 64,
}

_MESH_BUILTIN_ATTRS = frozenset({"position", ".edge_verts", ".corner_vert", ".corner_edge"})
_NON_USER_IMAGE_TYPES = frozenset({"RENDER_RESULT", "COMPOSITING"})
_VALID_CURVE_SHAPES = frozenset({"RIBBONS", "THICK"})

KTX2_MAGIC = b"\xABKTX 20\xBB\r\n\x1A\n"
ASTC_MAGIC = b"\x13\xAB\xA1\x5C"
VK_FORMAT_ASTC_4X4_UNORM_BLOCK = 157
VK_FORMAT_ASTC_4X4_SRGB_BLOCK = 158
KTX2_MAX_DIMENSION = 16384
KTX2_MAX_KVD_BYTES = 256 * 1024
KTX2_MAX_META_BYTES = 64 * 1024

_HDR_IMAGE_EXTENSIONS = frozenset({".exr", ".hdr", ".hdri", ".pic", ".tx"})
_SRGB_COLORSPACES = frozenset({"srgb", "srgb - texture", "srgb (rec.709)"})
_DATA_MAP_NODE_TYPES = frozenset({"NORMAL_MAP", "BUMP", "DISPLACEMENT", "VECTOR_DISPLACEMENT"})
_DATA_MAP_INPUT_NAMES = frozenset(
    {
        "normal",
        "coat normal",
        "tangent",
        "displacement",
        "height",
        "roughness",
        "metallic",
        "specular ior level",
        "alpha",
        "transmission weight",
        "ior",
        "subsurface weight",
        "anisotropic",
    }
)
_DATA_MAP_NAME_TOKENS = (
    "_normal",
    "_nrm",
    "_nor",
    "_bump",
    "_disp",
    "_displacement",
    "_height",
    "_rough",
    "_roughness",
    "_metal",
    "_metallic",
    "_ao",
    "_orm",
    "_mask",
    "_alpha",
    "_opacity",
)


class _AstcSkipError(Exception):
    """Internal control-flow exception classifying why a texture is ineligible for ASTC."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason


class _CGRect(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("w", ctypes.c_double),
        ("h", ctypes.c_double),
    ]


class _MacOSImageIOASTCEncoder:
    """Zero-subprocess macOS CoreGraphics + ImageIO ASTC 4x4 block encoder."""

    _K_CF_STRING_ENCODING_UTF8 = 0x08000100
    _K_CG_BITMAP_FLOAT_COMPONENTS = 1 << 8
    _K_CG_IMAGE_ALPHA_NONE = 0
    _K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST = 1
    _K_CG_IMAGE_ALPHA_NONE_SKIP_LAST = 5
    _K_CG_IMAGE_ALPHA_NONE_SKIP_FIRST = 6
    _K_CG_BLEND_MODE_COPY = 17

    def __init__(self) -> None:
        self._available = False
        self._init_done = False
        self._cf: ctypes.CDLL | None = None
        self._cg: ctypes.CDLL | None = None
        self._imageio: ctypes.CDLL | None = None

    def is_available(self) -> bool:
        if not self._init_done:
            self._init_frameworks()
        return self._available

    def _init_frameworks(self) -> None:
        self._init_done = True
        if sys.platform != "darwin":
            return
        try:
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            imageio = ctypes.CDLL("/System/Library/Frameworks/ImageIO.framework/ImageIO")

            cf.CFStringCreateWithCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            cf.CFURLCreateFromFileSystemRepresentation.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_long,
                ctypes.c_bool,
            ]
            cf.CFURLCreateFromFileSystemRepresentation.restype = ctypes.c_void_p
            cf.CFDataCreateMutable.argtypes = [ctypes.c_void_p, ctypes.c_long]
            cf.CFDataCreateMutable.restype = ctypes.c_void_p
            cf.CFDataGetLength.argtypes = [ctypes.c_void_p]
            cf.CFDataGetLength.restype = ctypes.c_long
            cf.CFDataGetBytePtr.argtypes = [ctypes.c_void_p]
            cf.CFDataGetBytePtr.restype = ctypes.c_void_p
            cf.CFDictionaryCreateMutable.argtypes = [
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            cf.CFDictionaryCreateMutable.restype = ctypes.c_void_p
            cf.CFDictionarySetValue.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
            cf.CFArrayGetCount.restype = ctypes.c_long
            cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
            cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
            cf.CFStringGetCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_long,
                ctypes.c_uint32,
            ]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFRelease.argtypes = [ctypes.c_void_p]

            cg.CGImageGetWidth.argtypes = [ctypes.c_void_p]
            cg.CGImageGetWidth.restype = ctypes.c_size_t
            cg.CGImageGetHeight.argtypes = [ctypes.c_void_p]
            cg.CGImageGetHeight.restype = ctypes.c_size_t
            cg.CGImageGetBitsPerComponent.argtypes = [ctypes.c_void_p]
            cg.CGImageGetBitsPerComponent.restype = ctypes.c_size_t
            cg.CGImageGetBitmapInfo.argtypes = [ctypes.c_void_p]
            cg.CGImageGetBitmapInfo.restype = ctypes.c_uint32
            cg.CGImageGetAlphaInfo.argtypes = [ctypes.c_void_p]
            cg.CGImageGetAlphaInfo.restype = ctypes.c_uint32
            cg.CGImageGetColorSpace.argtypes = [ctypes.c_void_p]
            cg.CGImageGetColorSpace.restype = ctypes.c_void_p
            cg.CGColorSpaceCreateWithName.argtypes = [ctypes.c_void_p]
            cg.CGColorSpaceCreateWithName.restype = ctypes.c_void_p
            cg.CGColorSpaceCreateDeviceRGB.restype = ctypes.c_void_p
            cg.CGDataProviderCreateWithData.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            cg.CGDataProviderCreateWithData.restype = ctypes.c_void_p
            cg.CGImageCreate.argtypes = [
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_bool,
                ctypes.c_int,
            ]
            cg.CGImageCreate.restype = ctypes.c_void_p
            cg.CGBitmapContextCreate.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            cg.CGBitmapContextCreate.restype = ctypes.c_void_p
            cg.CGContextSetBlendMode.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            cg.CGContextSetBlendMode.restype = None
            cg.CGContextDrawImage.argtypes = [ctypes.c_void_p, _CGRect, ctypes.c_void_p]

            imageio.CGImageDestinationCopyTypeIdentifiers.restype = ctypes.c_void_p
            imageio.CGImageSourceCreateWithURL.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            imageio.CGImageSourceCreateWithURL.restype = ctypes.c_void_p
            imageio.CGImageSourceCreateImageAtIndex.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            imageio.CGImageSourceCreateImageAtIndex.restype = ctypes.c_void_p
            imageio.CGImageDestinationCreateWithData.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ]
            imageio.CGImageDestinationCreateWithData.restype = ctypes.c_void_p
            imageio.CGImageDestinationAddImage.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            imageio.CGImageDestinationFinalize.argtypes = [ctypes.c_void_p]
            imageio.CGImageDestinationFinalize.restype = ctypes.c_bool

            # Confirm org.khronos.astc is advertised by this macOS ImageIO runtime.
            arr = imageio.CGImageDestinationCopyTypeIdentifiers()
            has_astc = False
            if arr:
                try:
                    n_utis = int(cf.CFArrayGetCount(arr))
                    str_buf = ctypes.create_string_buffer(256)
                    for i in range(n_utis):
                        item = cf.CFArrayGetValueAtIndex(arr, i)
                        if cf.CFStringGetCString(item, str_buf, 256, self._K_CF_STRING_ENCODING_UTF8):
                            if str_buf.value == b"org.khronos.astc":
                                has_astc = True
                                break
                finally:
                    cf.CFRelease(arr)

            if has_astc:
                self._cf = cf
                self._cg = cg
                self._imageio = imageio
                self._available = True
        except Exception:
            self._available = False

    def encode_file_to_astc_4x4(
        self,
        src_path: str,
        *,
        is_srgb: bool = True,
        require_opaque: bool = True,
    ) -> tuple[int, int, bytes]:
        """Load an LDR image file via ImageIO and emit raw bottom-up ASTC 4x4 16-byte blocks."""
        if not self.is_available():
            raise _AstcSkipError("unsupported_platform")
        assert self._cf is not None and self._cg is not None and self._imageio is not None
        cf, cg, imageio = self._cf, self._cg, self._imageio

        encoded_path = os.fsencode(os.path.abspath(src_path))
        url = cf.CFURLCreateFromFileSystemRepresentation(None, encoded_path, len(encoded_path), False)
        if not url:
            raise _AstcSkipError("encode_failed", f"Could not create CFURL for {src_path}")

        src = None
        cg_img = None
        owned_encode_img = None
        owned_dp = None
        owned_cs = None
        owned_ctx = None
        cf_data = None
        cf_uti = None
        dest = None
        opts = None
        # Keep NumPy pixel buffer alive across CGDataProvider/CGImageDestination lifetime.
        rgba_keepalive: np.ndarray | None = None

        try:
            src = imageio.CGImageSourceCreateWithURL(url, None)
            if not src:
                raise _AstcSkipError("encode_failed", f"ImageIO could not open {src_path}")
            cg_img = imageio.CGImageSourceCreateImageAtIndex(src, 0, None)
            if not cg_img:
                raise _AstcSkipError("encode_failed", f"ImageIO could not decode {src_path}")

            w = int(cg.CGImageGetWidth(cg_img))
            h = int(cg.CGImageGetHeight(cg_img))
            if w <= 0 or h <= 0 or w > KTX2_MAX_DIMENSION or h > KTX2_MAX_DIMENSION:
                raise _AstcSkipError("dimensions_out_of_range")

            bitmap_info = int(cg.CGImageGetBitmapInfo(cg_img))
            if (bitmap_info & self._K_CG_BITMAP_FLOAT_COMPONENTS) != 0:
                raise _AstcSkipError("hdr_float")

            bpc = int(cg.CGImageGetBitsPerComponent(cg_img))
            alpha_info = int(cg.CGImageGetAlphaInfo(cg_img))
            is_inherently_opaque = alpha_info in (
                self._K_CG_IMAGE_ALPHA_NONE,
                self._K_CG_IMAGE_ALPHA_NONE_SKIP_LAST,
                self._K_CG_IMAGE_ALPHA_NONE_SKIP_FIRST,
            )

            encode_img = cg_img
            if (not is_inherently_opaque) or bpc != 8:
                # Decode into 8-bit RGBA to verify strict opacity and guarantee 8-bit LDR input.
                if is_srgb:
                    cs_sym = ctypes.c_void_p.in_dll(cg, "kCGColorSpaceSRGB")
                    owned_cs = cg.CGColorSpaceCreateWithName(cs_sym)
                else:
                    owned_cs = cg.CGColorSpaceCreateDeviceRGB()
                if not owned_cs:
                    raise _AstcSkipError("encode_failed", "Failed to create CGColorSpace")

                rgba_keepalive = np.zeros((h, w, 4), dtype=np.uint8)
                owned_ctx = cg.CGBitmapContextCreate(
                    rgba_keepalive.ctypes.data,
                    w,
                    h,
                    8,
                    w * 4,
                    owned_cs,
                    self._K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST,
                )
                if not owned_ctx:
                    raise _AstcSkipError("encode_failed", "Failed to create CGBitmapContext")
                cg.CGContextSetBlendMode(owned_ctx, self._K_CG_BLEND_MODE_COPY)
                cg.CGContextDrawImage(owned_ctx, _CGRect(0.0, 0.0, float(w), float(h)), cg_img)

                if require_opaque and not bool(np.all(rgba_keepalive[..., 3] == 255)):
                    raise _AstcSkipError("non_opaque_alpha")

                owned_dp = cg.CGDataProviderCreateWithData(
                    None,
                    rgba_keepalive.ctypes.data,
                    int(rgba_keepalive.nbytes),
                    None,
                )
                if not owned_dp:
                    raise _AstcSkipError("encode_failed", "Failed to create CGDataProvider")
                owned_encode_img = cg.CGImageCreate(
                    w,
                    h,
                    8,
                    32,
                    w * 4,
                    owned_cs,
                    self._K_CG_IMAGE_ALPHA_NONE_SKIP_LAST,
                    owned_dp,
                    None,
                    False,
                    0,
                )
                if not owned_encode_img:
                    raise _AstcSkipError("encode_failed", "Failed to create opaque CGImage")
                encode_img = owned_encode_img

            cf_data = cf.CFDataCreateMutable(None, 0)
            cf_uti = cf.CFStringCreateWithCString(
                None, b"org.khronos.astc", self._K_CF_STRING_ENCODING_UTF8
            )
            dest = imageio.CGImageDestinationCreateWithData(cf_data, cf_uti, 1, None)
            if not dest:
                raise _AstcSkipError("encode_failed", "Failed to create ASTC CGImageDestination")

            try:
                k_bs = ctypes.c_void_p.in_dll(imageio, "kCGImagePropertyASTCBlockSize")
                v_4x4 = ctypes.c_void_p.in_dll(imageio, "kCGImagePropertyASTCBlockSize4x4")
                k_cb = ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")
                v_cb = ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryValueCallBacks")
                opts = cf.CFDictionaryCreateMutable(None, 0, ctypes.byref(k_cb), ctypes.byref(v_cb))
                if opts:
                    cf.CFDictionarySetValue(opts, k_bs, v_4x4)
            except Exception:
                opts = None

            imageio.CGImageDestinationAddImage(dest, encode_img, opts)
            if not bool(imageio.CGImageDestinationFinalize(dest)):
                raise _AstcSkipError("encode_failed", f"ImageIO ASTC finalize failed for {src_path}")

            total_len = int(cf.CFDataGetLength(cf_data))
            if total_len < 16:
                raise _AstcSkipError("encode_failed", "Truncated ASTC output")
            raw_ptr = cf.CFDataGetBytePtr(cf_data)
            astc_bytes = ctypes.string_at(raw_ptr, total_len)

            if astc_bytes[:4] != ASTC_MAGIC:
                raise _AstcSkipError("encode_failed", "Invalid ASTC magic")
            bx, by, bz = astc_bytes[4], astc_bytes[5], astc_bytes[6]
            dim_x = astc_bytes[7] | (astc_bytes[8] << 8) | (astc_bytes[9] << 16)
            dim_y = astc_bytes[10] | (astc_bytes[11] << 8) | (astc_bytes[12] << 16)
            dim_z = astc_bytes[13] | (astc_bytes[14] << 8) | (astc_bytes[15] << 16)
            if (bx, by, bz) != (4, 4, 1) or (dim_x, dim_y, dim_z) != (w, h, 1):
                raise _AstcSkipError(
                    "encode_failed",
                    f"Unexpected ASTC header block={bx}x{by}x{bz} dims={dim_x}x{dim_y}x{dim_z}",
                )

            blocks = astc_bytes[16:]
            expected_blocks = ((w + 3) // 4) * ((h + 3) // 4) * 16
            if len(blocks) != expected_blocks:
                raise _AstcSkipError(
                    "encode_failed",
                    f"ASTC block byte count mismatch: got {len(blocks)}, expected {expected_blocks}",
                )
            return w, h, blocks
        finally:
            for obj in (
                opts,
                dest,
                cf_uti,
                cf_data,
                owned_encode_img,
                owned_dp,
                owned_ctx,
                owned_cs,
                cg_img,
                src,
                url,
            ):
                if obj:
                    cf.CFRelease(obj)


_MACOS_ASTC_ENCODER = _MacOSImageIOASTCEncoder()


def is_macos_astc_encoder_available() -> bool:
    """Return True if macOS native ImageIO ASTC 4x4 encoding is available."""
    return _MACOS_ASTC_ENCODER.is_available()


def _compute_file_sha256(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _sidecar_ktx2_path(filepath: str) -> str:
    if filepath.lower().endswith(".ktx2"):
        return filepath
    directory, base = os.path.split(filepath)
    if not base:
        return ""
    dot = base.rfind(".")
    if dot > 0:
        stem = base[:dot]
    else:
        stem = base
    return os.path.join(directory, stem + ".ktx2")


def _build_astc_4x4_dfd(is_srgb: bool) -> bytes:
    """Build a 44-byte Khronos Basic Data Format Descriptor (DFD) for ASTC 4x4."""
    color_model = 162  # KHR_DF_MODEL_ASTC
    color_primaries = 1  # KHR_DF_PRIMARIES_BT709
    transfer_fn = 2 if is_srgb else 1  # KHR_DF_TRANSFER_SRGB / KHR_DF_TRANSFER_LINEAR
    flags = 0
    return struct.pack(
        "<11I",
        44,  # totalSize
        0,  # vendorId=0, descriptorType=0
        2 | (40 << 16),  # versionNumber=2, descriptorBlockSize=40
        color_model | (color_primaries << 8) | (transfer_fn << 16) | (flags << 24),
        3 | (3 << 8),  # texelBlockDimension0=3 (4-1), texelBlockDimension1=3 (4-1), z=0, w=0
        16,  # bytesPlane0=16
        0,  # bytesPlane4..7=0
        (127 << 16),  # sample 0: bitOffset=0, bitLength=127 (128-1), channelType=0
        0,  # samplePosition0..3=0
        0,  # sampleLower=0
        0xFFFFFFFF,  # sampleUpper
    )


def _encode_ktx2_kvd(entries: dict[str, str]) -> bytes:
    """Encode KTX2 v2.0 Key/Value Data with keys sorted strictly by UTF-8 bytes."""
    buf = bytearray()
    for key in sorted(entries.keys(), key=lambda s: s.encode("utf-8")):
        k_bytes = key.encode("utf-8")
        v_bytes = str(entries[key]).encode("utf-8")
        kv = k_bytes + b"\x00" + v_bytes + b"\x00"
        buf.extend(struct.pack("<I", len(kv)))
        buf.extend(kv)
        pad = (4 - (len(kv) % 4)) % 4
        if pad:
            buf.extend(b"\x00" * pad)
    return bytes(buf)


def pack_astc_4x4_ktx2(
    width: int,
    height: int,
    astc_blocks: bytes,
    *,
    is_srgb: bool = True,
    kvd_entries: dict[str, str] | None = None,
) -> bytes:
    """Wrap raw bottom-up ASTC 4x4 blocks into a 100% spec-compliant uncompressed KTX2 v2 container."""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0 or w > KTX2_MAX_DIMENSION or h > KTX2_MAX_DIMENSION:
        raise ValueError(f"Invalid KTX2 dimensions: {w}x{h}")
    expected_bytes = ((w + 3) // 4) * ((h + 3) // 4) * 16
    if len(astc_blocks) != expected_bytes:
        raise ValueError(
            f"ASTC 4x4 block size mismatch for {w}x{h}: got {len(astc_blocks)}, expected {expected_bytes}"
        )

    vk_format = VK_FORMAT_ASTC_4X4_SRGB_BLOCK if is_srgb else VK_FORMAT_ASTC_4X4_UNORM_BLOCK
    dfd = _build_astc_4x4_dfd(is_srgb=is_srgb)
    dfd_offset = 104  # 80-byte KTX2 header + 1 * 24-byte level index entry
    dfd_length = len(dfd)

    kvd = _encode_ktx2_kvd(kvd_entries) if kvd_entries else b""
    if len(kvd) > KTX2_MAX_KVD_BYTES:
        raise ValueError(f"KTX2 KVD length {len(kvd)} exceeds limit {KTX2_MAX_KVD_BYTES}")
    kvd_offset = (dfd_offset + dfd_length) if kvd else 0
    kvd_length = len(kvd)

    meta_end = dfd_offset + dfd_length + kvd_length
    level0_offset = (meta_end + 15) & ~15  # 16-byte alignment for 16-byte ASTC blocks
    level0_pad = level0_offset - meta_end

    header = struct.pack(
        "<12s13IQQ",
        KTX2_MAGIC,
        vk_format,
        1,  # typeSize (must be 1 for block-compressed formats)
        w,
        h,
        0,  # pixelDepth
        0,  # layerCount
        1,  # faceCount
        1,  # levelCount
        0,  # supercompressionScheme (0 = raw GPU blocks)
        dfd_offset,
        dfd_length,
        kvd_offset,
        kvd_length,
        0,  # sgdByteOffset
        0,  # sgdByteLength
    )
    assert len(header) == 80
    level0_entry = struct.pack("<3Q", level0_offset, expected_bytes, expected_bytes)
    assert len(level0_entry) == 24
    return header + level0_entry + dfd + kvd + (b"\x00" * level0_pad) + astc_blocks


def _is_hex_sha256(val: str) -> bool:
    s = str(val or "").strip().lower()
    return len(s) == 64 and all(ch in "0123456789abcdef" for ch in s)


def _parse_ktx2_kvd_bytes(kvd_raw: bytes) -> dict[str, str]:
    """Parse validated KTX2 Key/Value Data bytes into a key -> value dict."""
    parsed_kvd: dict[str, str] = {}
    pos = 0
    total = len(kvd_raw)
    while pos + 4 <= total:
        (kv_len,) = struct.unpack_from("<I", kvd_raw, pos)
        pos += 4
        if kv_len == 0 or pos + kv_len > total:
            raise ValueError("Truncated KTX2 KVD entry")
        entry = kvd_raw[pos : pos + kv_len]
        nul_idx = entry.find(b"\x00")
        if nul_idx < 0:
            raise ValueError("Unterminated KTX2 KVD key")
        k_str = entry[:nul_idx].decode("utf-8", errors="replace")
        v_str = entry[nul_idx + 1 :].rstrip(b"\x00").decode("utf-8", errors="replace")
        parsed_kvd[k_str] = v_str
        pad = (4 - (kv_len % 4)) % 4
        pos += kv_len + pad
    return parsed_kvd


def _read_ktx2_kvd_bounded(ktx2_path: str) -> dict[str, str]:
    """Parse KTX2 header + KVD with native size and truncation bounds regardless of vkFormat."""
    file_size = int(os.path.getsize(ktx2_path))
    if file_size < 80:
        raise ValueError(f"KTX2 file too small ({file_size} bytes): {ktx2_path}")

    with open(ktx2_path, "rb") as fh:
        raw_hdr = fh.read(80)
        if len(raw_hdr) < 80:
            raise ValueError(f"Truncated KTX2 header ({len(raw_hdr)} < 80 bytes): {ktx2_path}")
        (
            magic,
            _vk_format,
            _type_size,
            _w,
            _h,
            _depth,
            _layers,
            _faces,
            _levels,
            _supercomp,
            _dfd_off,
            _dfd_len,
            kvd_off,
            kvd_len,
            _sgd_off,
            _sgd_len,
        ) = struct.unpack("<12s13IQQ", raw_hdr)

        if magic != KTX2_MAGIC:
            raise ValueError("Invalid KTX2 identifier magic")

        if kvd_len == 0:
            if kvd_off != 0:
                raise ValueError("Non-zero kvdByteOffset with zero kvdByteLength")
            return {}

        if kvd_len > KTX2_MAX_KVD_BYTES:
            raise ValueError(
                f"KTX2 KVD length {kvd_len} exceeds limit {KTX2_MAX_KVD_BYTES}: {ktx2_path}"
            )
        if kvd_off < 80 or kvd_off + kvd_len > file_size:
            raise ValueError("Invalid KTX2 KVD bounds")

        fh.seek(kvd_off)
        kvd_raw = fh.read(kvd_len)
        if len(kvd_raw) < kvd_len:
            raise ValueError(
                f"Truncated KTX2 KVD read: got {len(kvd_raw)} bytes, expected {kvd_len}"
            )

    return _parse_ktx2_kvd_bytes(kvd_raw)


def read_ktx2_meta_file(meta_path: str) -> dict[str, Any]:
    """Read and parse a companion KTX2 .meta JSON file enforcing native 64 KiB and truncation limits."""
    meta_size = int(os.path.getsize(meta_path))
    if meta_size <= 0 or meta_size > KTX2_MAX_META_BYTES:
        raise ValueError(
            f"KTX2 .meta file size {meta_size} out of bounds (1..{KTX2_MAX_META_BYTES}): {meta_path}"
        )
    with open(meta_path, "rb") as fh:
        raw = fh.read(KTX2_MAX_META_BYTES + 1)
    if len(raw) > KTX2_MAX_META_BYTES:
        raise ValueError(
            f"KTX2 .meta file exceeds limit {KTX2_MAX_META_BYTES} bytes: {meta_path}"
        )
    if len(raw) < meta_size:
        raise ValueError(
            f"Truncated KTX2 .meta read: got {len(raw)} bytes, expected {meta_size}"
        )
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"KTX2 .meta root must be a JSON object: {meta_path}")
    return parsed


def verify_ktx2_file(
    ktx2_path: str,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_vk_format: int | None = None,
    expected_src_sha256: str | None = None,
) -> dict[str, Any]:
    """Strictly parse and validate a KTX2 file against AlbedoKTX2Loader's header and block rules."""
    file_size = os.path.getsize(ktx2_path)
    if file_size < 104:
        raise ValueError(f"KTX2 file too small ({file_size} bytes): {ktx2_path}")

    with open(ktx2_path, "rb") as fh:
        raw_head = fh.read(104)
        if len(raw_head) < 104:
            raise ValueError(f"Truncated KTX2 header ({len(raw_head)} < 104 bytes): {ktx2_path}")
        magic, vk_format, type_size, w, h, depth, layers, faces, levels, supercomp, dfd_off, dfd_len, kvd_off, kvd_len, sgd_off, sgd_len = struct.unpack(
            "<12s13IQQ", raw_head[:80]
        )
        l0_off, l0_len, l0_uncomp = struct.unpack("<3Q", raw_head[80:104])

        if magic != KTX2_MAGIC:
            raise ValueError("Invalid KTX2 identifier magic")
        if vk_format not in (VK_FORMAT_ASTC_4X4_UNORM_BLOCK, VK_FORMAT_ASTC_4X4_SRGB_BLOCK):
            raise ValueError(f"Unsupported vkFormat={vk_format}")
        if expected_vk_format is not None and vk_format != int(expected_vk_format):
            raise ValueError(f"vkFormat mismatch: got {vk_format}, expected {expected_vk_format}")
        if type_size != 1 or supercomp != 0 or sgd_off != 0 or sgd_len != 0:
            raise ValueError("KTX2 must have typeSize=1 and supercompressionScheme=0")
        if w <= 0 or h <= 0 or w > KTX2_MAX_DIMENSION or h > KTX2_MAX_DIMENSION:
            raise ValueError(f"Invalid KTX2 dimensions: {w}x{h}")
        if expected_width is not None and w != int(expected_width):
            raise ValueError(f"KTX2 width mismatch: got {w}, expected {expected_width}")
        if expected_height is not None and h != int(expected_height):
            raise ValueError(f"KTX2 height mismatch: got {h}, expected {expected_height}")
        if depth != 0 or layers != 0 or faces != 1 or levels != 1:
            raise ValueError(
                f"Invalid KTX2 2D single-level geometry: depth={depth} layers={layers} faces={faces} levels={levels}"
            )

        min_l0_off = 104
        if dfd_len > 0:
            if dfd_off < 104 or dfd_off + dfd_len > file_size:
                raise ValueError("Invalid KTX2 DFD bounds")
            min_l0_off = max(min_l0_off, dfd_off + dfd_len)
        elif dfd_off != 0:
            raise ValueError("Non-zero dfdByteOffset with zero dfdByteLength")

        parsed_kvd: dict[str, str] = {}
        if kvd_len > 0:
            if kvd_len > KTX2_MAX_KVD_BYTES:
                raise ValueError(
                    f"KTX2 KVD length {kvd_len} exceeds limit {KTX2_MAX_KVD_BYTES}"
                )
            if kvd_off < 104 or kvd_off + kvd_len > file_size:
                raise ValueError("Invalid KTX2 KVD bounds")
            min_l0_off = max(min_l0_off, kvd_off + kvd_len)
            fh.seek(kvd_off)
            kvd_raw = fh.read(kvd_len)
            if len(kvd_raw) < kvd_len:
                raise ValueError(
                    f"Truncated KTX2 KVD read: got {len(kvd_raw)} bytes, expected {kvd_len}"
                )
            parsed_kvd = _parse_ktx2_kvd_bytes(kvd_raw)
        elif kvd_off != 0:
            raise ValueError("Non-zero kvdByteOffset with zero kvdByteLength")

        expected_blocks = ((w + 3) // 4) * ((h + 3) // 4) * 16
        if l0_len != expected_blocks or l0_uncomp != expected_blocks:
            raise ValueError(
                f"KTX2 level-0 block byte count mismatch: got {l0_len}/{l0_uncomp}, expected {expected_blocks}"
            )
        if l0_off < min_l0_off or l0_off + l0_len > file_size:
            raise ValueError(f"KTX2 level-0 out of bounds: offset={l0_off}, len={l0_len}, file={file_size}")

        if expected_src_sha256 is not None:
            actual_sha = parsed_kvd.get("albedo.src_sha256", "").lower()
            if actual_sha != expected_src_sha256.lower():
                raise ValueError(
                    f"KTX2 KVD albedo.src_sha256 mismatch: got {actual_sha!r}, expected {expected_src_sha256!r}"
                )

    return {
        "width": int(w),
        "height": int(h),
        "vk_format": int(vk_format),
        "level0_offset": int(l0_off),
        "level0_byte_length": int(l0_len),
        "file_size": int(file_size),
        "kvd": parsed_kvd,
    }


def _atomic_write_bytes(target_path: str, payload: bytes) -> str:
    parent = os.path.dirname(target_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{target_path}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        return tmp_path
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def encode_image_file_to_astc_ktx2(
    src_path: str,
    ktx2_path: str | None = None,
    *,
    is_srgb: bool = True,
    colorspace: str = "sRGB",
    alpha_mode: str = "opaque",
    require_opaque: bool = True,
    force_regenerate: bool = False,
) -> dict[str, Any]:
    """Encode an eligible disk image to a verified, fingerprinted ASTC 4x4 KTX2 + .meta sidecar."""
    abs_src = os.path.abspath(src_path)
    if not os.path.isfile(abs_src):
        raise _AstcSkipError("missing_source_file")

    out_ktx2 = os.path.abspath(ktx2_path) if ktx2_path else _sidecar_ktx2_path(abs_src)
    if not out_ktx2:
        raise _AstcSkipError("missing_source_file")
    out_meta = out_ktx2 + ".meta"

    st = os.stat(abs_src)
    src_size = int(st.st_size)
    src_mtime_ns = int(st.st_mtime_ns)
    src_sha256 = _compute_file_sha256(abs_src)
    expected_vk_format = VK_FORMAT_ASTC_4X4_SRGB_BLOCK if is_srgb else VK_FORMAT_ASTC_4X4_UNORM_BLOCK

    # When <stem>.ktx2 already exists and not force_regenerate:
    # - Never overwrite unowned/manual KTX2 files (e.g. hand-authored BC7) or sidecars
    #   belonging to a different source file sharing the same stem.
    # - Reuse verified Albedo-owned sidecars whose SHA-256 and format match this source.
    # - Only regenerate stale sidecars that prove Albedo ownership for this exact source file.
    if (not force_regenerate) and os.path.exists(out_ktx2):
        if not os.path.isfile(out_ktx2):
            raise _AstcSkipError("existing_ktx2_conflict", f"Non-regular file at {out_ktx2}")
        try:
            existing_kvd = _read_ktx2_kvd_bounded(out_ktx2)
        except Exception as exc:
            raise _AstcSkipError("existing_ktx2_conflict", f"Unverified existing KTX2: {exc}") from exc

        existing_meta: dict[str, Any] | None = None
        if os.path.exists(out_meta):
            if not os.path.isfile(out_meta):
                raise _AstcSkipError("existing_ktx2_conflict", f"Non-regular .meta at {out_meta}")
            try:
                existing_meta = read_ktx2_meta_file(out_meta)
            except Exception as exc:
                raise _AstcSkipError(
                    "existing_ktx2_conflict", f"Invalid or oversized existing .meta: {exc}"
                ) from exc

        kvd_writer = str(existing_kvd.get("KTXwriter", "")).strip()
        kvd_sha = str(existing_kvd.get("albedo.src_sha256", "")).strip().lower()
        kvd_src_name = str(existing_kvd.get("albedo.src_name", "")).strip()
        kvd_has_valid_sha = _is_hex_sha256(kvd_sha)

        meta_sha = ""
        meta_src_path = ""
        meta_has_valid_sha = False
        if existing_meta is not None:
            meta_sha = str(existing_meta.get("src_sha256", "")).strip().lower()
            meta_has_valid_sha = _is_hex_sha256(meta_sha)
            raw_meta_src = existing_meta.get("src_path")
            if isinstance(raw_meta_src, str) and raw_meta_src.strip():
                meta_src_path = os.path.abspath(raw_meta_src.strip())

        # Reject conflicting KVD vs .meta SHA-256 identities.
        if kvd_has_valid_sha and meta_has_valid_sha and kvd_sha != meta_sha:
            raise _AstcSkipError("existing_ktx2_conflict", "KVD and .meta src_sha256 disagree")

        # Reject sidecars explicitly owned by a different source file sharing the same stem.
        if meta_src_path and meta_src_path != abs_src:
            raise _AstcSkipError(
                "existing_ktx2_conflict",
                f"Existing KTX2 .meta belongs to different source {meta_src_path}",
            )
        if kvd_src_name and kvd_src_name != os.path.basename(abs_src):
            raise _AstcSkipError(
                "existing_ktx2_conflict",
                f"Existing KTX2 KVD belongs to different source {kvd_src_name}",
            )

        albedo_owned = (
            kvd_has_valid_sha
            or kvd_writer.lower().startswith("albedo")
            or (existing_meta is not None and (meta_has_valid_sha or meta_src_path == abs_src))
        )
        if not albedo_owned:
            raise _AstcSkipError(
                "existing_ktx2_conflict",
                f"Refusing to overwrite unowned/manual KTX2 file: {out_ktx2}",
            )

        recorded_sha = kvd_sha if kvd_has_valid_sha else (meta_sha if meta_has_valid_sha else "")
        same_source_proven = (meta_src_path == abs_src) or (
            bool(kvd_src_name) and kvd_src_name == os.path.basename(abs_src)
        )

        # Reuse if SHA-256 matches this source and container/meta are valid and up-to-date.
        if recorded_sha == src_sha256:
            meta_fresh = True
            if existing_meta is not None:
                try:
                    meta_fresh = (
                        int(existing_meta.get("src_size", -1)) == src_size
                        and int(existing_meta.get("src_mtime_ns", -1)) == src_mtime_ns
                        and int(existing_meta.get("vk_format", -1)) == expected_vk_format
                    )
                except Exception:
                    meta_fresh = False
            if meta_fresh:
                try:
                    verified = verify_ktx2_file(
                        out_ktx2,
                        expected_vk_format=expected_vk_format,
                        expected_src_sha256=src_sha256 if kvd_has_valid_sha else None,
                    )
                    return {
                        "ktx2_path": out_ktx2,
                        "meta_path": out_meta,
                        "width": verified["width"],
                        "height": verified["height"],
                        "vk_format": verified["vk_format"],
                        "block_bytes": verified["level0_byte_length"],
                        "src_sha256": src_sha256,
                        "reused": True,
                    }
                except Exception:
                    if not same_source_proven:
                        raise _AstcSkipError(
                            "existing_ktx2_conflict",
                            f"Existing KTX2 does not match expected ASTC format/fingerprint: {out_ktx2}",
                        )
            elif not same_source_proven:
                raise _AstcSkipError(
                    "existing_ktx2_conflict",
                    f"Existing KTX2 .meta differs without exact src_path ownership: {out_ktx2}",
                )
        elif not same_source_proven:
            raise _AstcSkipError(
                "existing_ktx2_conflict",
                f"Existing KTX2 SHA-256 belongs to a different or unverified source: {out_ktx2}",
            )

    w, h, blocks = _MACOS_ASTC_ENCODER.encode_file_to_astc_4x4(
        abs_src,
        is_srgb=is_srgb,
        require_opaque=require_opaque,
    )
    kvd = {
        "KTXorientation": "ru",
        "KTXwriter": "albedo-memory-optimizer",
        "albedo.alpha_mode": str(alpha_mode),
        "albedo.colorspace": str(colorspace),
        "albedo.src_name": os.path.basename(abs_src),
        "albedo.src_sha256": src_sha256,
        "albedo.src_size": str(src_size),
    }
    ktx2_bytes = pack_astc_4x4_ktx2(w, h, blocks, is_srgb=is_srgb, kvd_entries=kvd)

    tmp_ktx2: str | None = None
    tmp_meta: str | None = None
    try:
        tmp_ktx2 = _atomic_write_bytes(out_ktx2, ktx2_bytes)
        verified = verify_ktx2_file(
            tmp_ktx2,
            expected_width=w,
            expected_height=h,
            expected_vk_format=expected_vk_format,
            expected_src_sha256=src_sha256,
        )
        os.replace(tmp_ktx2, out_ktx2)
        tmp_ktx2 = None

        meta_obj = {
            "version": 1,
            "src_path": abs_src,
            "src_size": src_size,
            "src_mtime_ns": src_mtime_ns,
            "src_sha256": src_sha256,
            "colorspace": str(colorspace),
            "alpha_mode": str(alpha_mode),
            "vk_format": int(expected_vk_format),
            "width": int(w),
            "height": int(h),
            "block_bytes": int(verified["level0_byte_length"]),
        }
        meta_bytes = (json.dumps(meta_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
        tmp_meta = _atomic_write_bytes(out_meta, meta_bytes)
        os.replace(tmp_meta, out_meta)
        tmp_meta = None
    finally:
        for tp in (tmp_ktx2, tmp_meta):
            if tp and os.path.exists(tp):
                try:
                    os.unlink(tp)
                except OSError:
                    pass

    return {
        "ktx2_path": out_ktx2,
        "meta_path": out_meta,
        "width": int(w),
        "height": int(h),
        "vk_format": int(expected_vk_format),
        "block_bytes": int(verified["level0_byte_length"]),
        "src_sha256": src_sha256,
        "reused": False,
    }


class _RusageInfoV4(ctypes.Structure):
    """Exact macOS <sys/resource.h> struct rusage_info_v4 layout (296 bytes)."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


_LIBSYSTEM: ctypes.CDLL | None = None


def _get_libsystem() -> ctypes.CDLL:
    global _LIBSYSTEM
    if _LIBSYSTEM is None:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pid_rusage.restype = ctypes.c_int
        _LIBSYSTEM = lib
    return _LIBSYSTEM


def get_process_phys_footprint_bytes() -> int:
    """Return real process physical footprint via macOS proc_pid_rusage(RUSAGE_INFO_V4), with getrusage fallback."""
    if sys.platform == "darwin":
        try:
            lib = _get_libsystem()
            info = _RusageInfoV4()
            rc = lib.proc_pid_rusage(os.getpid(), RUSAGE_INFO_V4, ctypes.byref(info))
            if rc == 0:
                val = int(info.ri_phys_footprint or info.ri_resident_size)
                if val > 0:
                    return val
        except Exception:
            pass

    ru = resource.getrusage(resource.RUSAGE_SELF)
    return int(ru.ru_maxrss) if sys.platform == "darwin" else int(ru.ru_maxrss) * 1024


def _fmt_mib(num_bytes: int) -> str:
    return f"{num_bytes / (1024.0 * 1024.0):.1f} MiB"


def _linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Vectorized IEC 61966-2-1 scene-linear -> sRGB OETF for float32 RGB arrays in [0, 1]."""
    clipped = np.clip(rgb, 0.0, 1.0)
    return np.where(
        clipped <= 0.0031308,
        clipped * 12.92,
        1.055 * np.power(clipped, 1.0 / 2.4) - 0.055,
    ).astype(np.float32, copy=False)


def _walk_node_tree_images_and_mats(
    node_tree: bpy.types.NodeTree | None,
    images: dict[int, bpy.types.Image],
    materials: dict[int, bpy.types.Material],
    visited_trees: set[int],
) -> None:
    """Recursively gather Image and Material references from a node tree without cycles."""
    if node_tree is None:
        return
    tree_ptr = node_tree.as_pointer()
    if tree_ptr in visited_trees:
        return
    visited_trees.add(tree_ptr)

    for node in node_tree.nodes:
        img = getattr(node, "image", None)
        if isinstance(img, bpy.types.Image) and img.type not in _NON_USER_IMAGE_TYPES:
            images[img.as_pointer()] = img

        sub_tree = getattr(node, "node_tree", None)
        if isinstance(sub_tree, bpy.types.NodeTree):
            _walk_node_tree_images_and_mats(sub_tree, images, materials, visited_trees)

        for inp in getattr(node, "inputs", ()):
            dv = getattr(inp, "default_value", None)
            if isinstance(dv, bpy.types.Image) and dv.type not in _NON_USER_IMAGE_TYPES:
                images[dv.as_pointer()] = dv
            elif isinstance(dv, bpy.types.Material):
                materials[dv.as_pointer()] = dv


def _collect_scene_datablocks(scene: bpy.types.Scene) -> dict[str, Any]:
    """Collect unique meshes, curves, materials, and images actively referenced by `scene`."""
    meshes: dict[int, bpy.types.Mesh] = {}
    mesh_users: dict[int, list[bpy.types.Object]] = {}
    hair_curves: dict[int, bpy.types.Curves] = {}
    legacy_curves: dict[int, bpy.types.Curve] = {}
    materials: dict[int, bpy.types.Material] = {}
    images: dict[int, bpy.types.Image] = {}
    visited_trees: set[int] = set()

    for obj in scene.objects:
        data = obj.data
        if obj.type == "MESH" and isinstance(data, bpy.types.Mesh):
            ptr = data.as_pointer()
            meshes[ptr] = data
            mesh_users.setdefault(ptr, []).append(obj)
        elif obj.type == "CURVES" and isinstance(data, bpy.types.Curves):
            hair_curves[data.as_pointer()] = data
        elif obj.type == "CURVE" and isinstance(data, bpy.types.Curve):
            legacy_curves[data.as_pointer()] = data
        elif obj.type == "LIGHT" and data is not None:
            _walk_node_tree_images_and_mats(
                getattr(data, "node_tree", None), images, materials, visited_trees
            )
        elif obj.type == "CAMERA" and data is not None:
            for bg in getattr(data, "background_images", ()):
                bg_img = getattr(bg, "image", None)
                if isinstance(bg_img, bpy.types.Image) and bg_img.type not in _NON_USER_IMAGE_TYPES:
                    images[bg_img.as_pointer()] = bg_img

        for slot in obj.material_slots:
            if slot.material is not None:
                materials[slot.material.as_pointer()] = slot.material

        if data is not None and hasattr(data, "materials"):
            for mat in data.materials:
                if mat is not None:
                    materials[mat.as_pointer()] = mat

        for mod in obj.modifiers:
            tex = getattr(mod, "texture", None)
            if tex is not None:
                tex_img = getattr(tex, "image", None)
                if isinstance(tex_img, bpy.types.Image) and tex_img.type not in _NON_USER_IMAGE_TYPES:
                    images[tex_img.as_pointer()] = tex_img

            if mod.type == "NODES":
                ng = getattr(mod, "node_group", None)
                if ng is not None:
                    _walk_node_tree_images_and_mats(ng, images, materials, visited_trees)
                    props = getattr(mod, "properties", None)
                    inps = getattr(props, "inputs", None) if props is not None else None
                    if inps is not None and hasattr(ng, "interface"):
                        for item in ng.interface.items_tree:
                            if (
                                getattr(item, "item_type", None) != "SOCKET"
                                or getattr(item, "in_out", None) != "INPUT"
                            ):
                                continue
                            sprop = getattr(inps, item.identifier, None)
                            val = getattr(sprop, "value", None) if sprop is not None else None
                            if isinstance(val, bpy.types.Image) and val.type not in _NON_USER_IMAGE_TYPES:
                                images[val.as_pointer()] = val
                            elif isinstance(val, bpy.types.Material):
                                materials[val.as_pointer()] = val

    if scene.world is not None:
        _walk_node_tree_images_and_mats(
            getattr(scene.world, "node_tree", None), images, materials, visited_trees
        )

    comp_tree = getattr(scene, "node_tree", None)
    if comp_tree is not None and getattr(scene, "use_nodes", False):
        _walk_node_tree_images_and_mats(comp_tree, images, materials, visited_trees)

    # Traverse materials (including any newly discovered via GN/nodes) until fixed point.
    processed_mats: set[int] = set()
    while True:
        pending = [ptr for ptr in materials if ptr not in processed_mats]
        if not pending:
            break
        for ptr in pending:
            processed_mats.add(ptr)
            mat = materials[ptr]
            _walk_node_tree_images_and_mats(
                getattr(mat, "node_tree", None), images, materials, visited_trees
            )

    return {
        "meshes": meshes,
        "mesh_users": mesh_users,
        "hair_curves": hair_curves,
        "legacy_curves": legacy_curves,
        "materials": materials,
        "images": images,
    }


def _mesh_domain_count(mesh: bpy.types.Mesh, domain: str) -> int:
    if domain == "POINT":
        return len(mesh.vertices)
    if domain == "EDGE":
        return len(mesh.edges)
    if domain == "FACE":
        return len(mesh.polygons)
    if domain == "CORNER":
        return len(mesh.loops)
    return 0


def _estimate_mesh_bytes(mesh: bpy.types.Mesh) -> int:
    """Exact deterministic RAM estimate for a Mesh datablock's geometry, UV, color, and custom buffers."""
    n_verts = len(mesh.vertices)
    n_edges = len(mesh.edges)
    n_loops = len(mesh.loops)
    n_polys = len(mesh.polygons)
    n_tris = max(0, n_loops - 2 * n_polys)

    # Core geometry buffers:
    # - Vertices: position (12B) + cached normal (12B) = 24B/vert
    # - Edges: int32[2] = 8B/edge
    # - Loops: corner_vert (4B) + corner_edge (4B) = 8B/loop
    # - Polygons: face offset (4B) + face normal (12B) = 16B/poly
    # - Corner triangles cache: int32[3] = 12B/tri
    total = (
        n_verts * 24
        + n_edges * 8
        + n_loops * 8
        + n_polys * 16
        + n_tris * 12
    )

    uv_names: set[str] = set()
    for uv_layer in mesh.uv_layers:
        uv_names.add(uv_layer.name)
        total += n_loops * 8

    color_names: set[str] = set()
    for ca in mesh.color_attributes:
        color_names.add(ca.name)
        dom_len = _mesh_domain_count(mesh, ca.domain)
        elem_size = 16 if ca.data_type == "FLOAT_COLOR" else 4
        total += dom_len * elem_size

    for attr in mesh.attributes:
        name = attr.name
        if name in _MESH_BUILTIN_ATTRS or name in uv_names or name in color_names:
            continue
        dom_len = _mesh_domain_count(mesh, attr.domain)
        elem_size = _ATTR_DTYPE_BYTES.get(attr.data_type, 4)
        total += dom_len * elem_size

    if mesh.shape_keys is not None and len(mesh.shape_keys.key_blocks) > 0:
        total += len(mesh.shape_keys.key_blocks) * n_verts * 12

    return int(total)


def _estimate_hair_curves_bytes(curves: bpy.types.Curves) -> int:
    """Exact deterministic RAM estimate for a Blender 5.2 Curves (hair) datablock."""
    n_points = len(curves.points)
    n_curves = len(curves.curves)
    # Curve offset table: (n_curves + 1) * int32.
    total = (n_curves + 1) * 4 if n_curves > 0 else 0

    has_position = False
    for attr in curves.attributes:
        if attr.name == "position":
            has_position = True
        dom_len = n_points if attr.domain == "POINT" else n_curves if attr.domain == "CURVE" else 0
        elem_size = _ATTR_DTYPE_BYTES.get(attr.data_type, 4)
        total += dom_len * elem_size

    if not has_position and n_points > 0:
        total += n_points * 12

    return int(total)


def _estimate_legacy_curve_bytes(curve: bpy.types.Curve) -> int:
    """Deterministic RAM estimate for a legacy Curve datablock."""
    total = 0
    for spline in curve.splines:
        total += 64
        if spline.type == "BEZIER":
            total += len(spline.bezier_points) * 56
        else:
            total += len(spline.points) * 32
    return int(total)


def _estimate_image_info(img: bpy.types.Image) -> tuple[int, int, int, int]:
    """Return (width, height, channels, estimated_uncompressed_bytes) for an Image datablock."""
    w = int(img.size[0])
    h = int(img.size[1])
    channels = int(img.channels) if int(img.channels) > 0 else 4
    if w > 0 and h > 0:
        bpc = 4 if bool(img.is_float) else 1
        return w, h, channels, int(w * h * channels * bpc)
    packed = getattr(img, "packed_file", None)
    if packed is not None:
        return w, h, channels, int(getattr(packed, "size", 0))
    return w, h, channels, 0


def _count_node_tree_elements(
    node_tree: bpy.types.NodeTree | None,
    visited: set[int],
) -> tuple[int, int]:
    if node_tree is None:
        return 0, 0
    ptr = node_tree.as_pointer()
    if ptr in visited:
        return 0, 0
    visited.add(ptr)
    nodes = len(node_tree.nodes)
    links = len(node_tree.links)
    for node in node_tree.nodes:
        sub = getattr(node, "node_tree", None)
        if isinstance(sub, bpy.types.NodeTree):
            sn, sl = _count_node_tree_elements(sub, visited)
            nodes += sn
            links += sl
    return nodes, links


def _estimate_material_bytes(mat: bpy.types.Material) -> int:
    """Deterministic RAM estimate for a Material datablock and its shader node graph."""
    nodes, links = _count_node_tree_elements(getattr(mat, "node_tree", None), set())
    return int(4096 + nodes * 512 + links * 128)


def _compute_mesh_canonical_hash(
    mesh: bpy.types.Mesh,
    users: list[bpy.types.Object],
) -> bytes | None:
    """Fast canonical Blake2b geometry hash for 100% lossless (E0) duplicate mesh detection."""
    n_verts = len(mesh.vertices)
    n_polys = len(mesh.polygons)
    n_loops = len(mesh.loops)
    n_edges = len(mesh.edges)
    if n_verts == 0:
        return None

    n_uvs = len(mesh.uv_layers)
    n_color_attrs = len(mesh.color_attributes)
    n_mat_slots = len(mesh.materials)
    has_shape_keys = int(mesh.shape_keys is not None and len(mesh.shape_keys.key_blocks) > 0)

    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(
        struct.pack(
            "<8Q",
            n_verts,
            n_edges,
            n_polys,
            n_loops,
            n_uvs,
            n_color_attrs,
            n_mat_slots,
            has_shape_keys,
        )
    )

    # Quantized float32 vertex coordinates at 1e-5 precision (canonical <i8 eliminates -0.0/fp jitter).
    co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    q_co = np.rint(co.astype(np.float64) * 1e5).astype(np.dtype("<i8"))
    hasher.update(q_co.tobytes())

    # Exact edge endpoint topology so wire/edge-only meshes with different connectivity never collide.
    if n_edges > 0:
        edge_verts = np.empty(n_edges * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", edge_verts)
        hasher.update(edge_verts.astype(np.dtype("<i4"), copy=False).tobytes())

    # Exact polygon vertex topology (handles arbitrary tris, quads, and mixed n-gons).
    if n_loops > 0:
        loop_verts = np.empty(n_loops, dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loop_verts)
        hasher.update(loop_verts.astype(np.dtype("<i4"), copy=False).tobytes())

    if n_polys > 0:
        poly_starts = np.empty(n_polys, dtype=np.int32)
        poly_totals = np.empty(n_polys, dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", poly_starts)
        mesh.polygons.foreach_get("loop_total", poly_totals)
        hasher.update(poly_starts.astype(np.dtype("<i4"), copy=False).tobytes())
        hasher.update(poly_totals.astype(np.dtype("<i4"), copy=False).tobytes())

        if n_mat_slots > 1:
            mat_idx = np.empty(n_polys, dtype=np.int32)
            mesh.polygons.foreach_get("material_index", mat_idx)
            hasher.update(mat_idx.astype(np.dtype("<i4"), copy=False).tobytes())

        smooth = np.empty(n_polys, dtype=np.bool_)
        mesh.polygons.foreach_get("use_smooth", smooth)
        hasher.update(smooth.tobytes())

    # UV coordinates & layer names so meshes with distinct UV unwraps are never merged.
    if n_loops > 0 and n_uvs > 0:
        uv_buf = np.empty(n_loops * 2, dtype=np.float32)
        for uv_layer in mesh.uv_layers:
            hasher.update(uv_layer.name.encode("utf-8"))
            hasher.update(b"\x00")
            uv_layer.uv.foreach_get("vector", uv_buf)
            q_uv = np.rint(uv_buf.astype(np.float64) * 1e5).astype(np.dtype("<i8"))
            hasher.update(q_uv.tobytes())

    # Color attributes so meshes with distinct vertex/corner colors are never merged.
    for ca in mesh.color_attributes:
        dom_len = _mesh_domain_count(mesh, ca.domain)
        hasher.update(f"{ca.name}:{ca.domain}:{ca.data_type}\x00".encode("utf-8"))
        if dom_len > 0:
            col_buf = np.empty(dom_len * 4, dtype=np.float32)
            ca.data.foreach_get("color", col_buf)
            q_col = np.rint(col_buf.astype(np.float64) * 1e4).astype(np.dtype("<i4"))
            hasher.update(q_col.tobytes())

    # Shape keys: include block names & deformed positions to avoid merging distinct morph targets.
    if has_shape_keys and mesh.shape_keys is not None:
        kb_buf = np.empty(n_verts * 3, dtype=np.float32)
        for kb in mesh.shape_keys.key_blocks:
            hasher.update(kb.name.encode("utf-8"))
            hasher.update(b"\x00")
            kb.data.foreach_get("co", kb_buf)
            q_kb = np.rint(kb_buf.astype(np.float64) * 1e5).astype(np.dtype("<i8"))
            hasher.update(q_kb.tobytes())

    # Protect skinned meshes carrying vertex group weights from accidental merge.
    if any(len(obj.vertex_groups) > 0 for obj in users):
        hasher.update(struct.pack("<Q", mesh.as_pointer()))

    return hasher.digest()


def _audit_orphans() -> tuple[int, int, dict[str, int]]:
    """Count orphaned datablocks (users == 0) across meshes, images, materials, node_groups, and curves."""
    breakdown: dict[str, int] = {
        "meshes": 0,
        "images": 0,
        "materials": 0,
        "node_groups": 0,
        "curves": 0,
    }
    est_bytes = 0

    for m in bpy.data.meshes:
        if m.users == 0:
            breakdown["meshes"] += 1
            est_bytes += _estimate_mesh_bytes(m)

    for img in bpy.data.images:
        if img.type in _NON_USER_IMAGE_TYPES:
            continue
        if img.users == 0:
            breakdown["images"] += 1
            _, _, _, ib = _estimate_image_info(img)
            est_bytes += ib

    for mat in bpy.data.materials:
        if mat.users == 0:
            breakdown["materials"] += 1
            est_bytes += _estimate_material_bytes(mat)

    for ng in bpy.data.node_groups:
        if ng.users == 0:
            breakdown["node_groups"] += 1
            nodes, links = _count_node_tree_elements(ng, set())
            est_bytes += 2048 + nodes * 512 + links * 128

    for c in bpy.data.curves:
        if c.users == 0:
            breakdown["curves"] += 1
            est_bytes += _estimate_legacy_curve_bytes(c)

    hair_col = getattr(bpy.data, "hair_curves", None)
    if hair_col is not None:
        for hc in hair_col:
            if hc.users == 0:
                breakdown["curves"] += 1
                est_bytes += _estimate_hair_curves_bytes(hc)

    total_count = sum(breakdown.values())
    return total_count, int(est_bytes), breakdown


def _build_recommendations(
    scene: bpy.types.Scene,
    duplicate_mesh_groups: list[dict[str, Any]],
    large_textures: list[dict[str, Any]],
    orphan_count: int,
    orphan_bytes: int,
    curves_bytes: int,
    total_hair_strands: int,
) -> list[str]:
    """Generate ranked actionable memory optimization recommendations ordered by highest impact."""
    ranked: list[tuple[int, str]] = []

    if duplicate_mesh_groups:
        dup_count = sum(len(g["duplicates"]) for g in duplicate_mesh_groups)
        dup_savable = sum(int(g["savable_bytes"]) for g in duplicate_mesh_groups)
        ranked.append(
            (
                dup_savable,
                f"Deduplicate {dup_count} identical mesh datablock(s) to save {_fmt_mib(dup_savable)}",
            )
        )

    float_large = [t for t in large_textures if t["is_float"]]
    if float_large:
        float_savable = 0
        over_2048 = 0
        actionable_float = 0
        for t in float_large:
            w, h = int(t["res"][0]), int(t["res"][1])
            est = int(t["estimated_bytes"])
            if max(w, h) > 2048:
                over_2048 += 1
                scale = 2048.0 / float(max(w, h))
                target_bytes = int(est * scale * scale)
            elif max(w, h) > 1024:
                scale = 1024.0 / float(max(w, h))
                target_bytes = int(est * scale * scale)
            else:
                target_bytes = est
            if t["colorspace"] == "sRGB":
                target_bytes //= 4
            saving = max(0, est - target_bytes)
            if saving > 0:
                actionable_float += 1
                float_savable += saving
        if actionable_float > 0:
            if over_2048 == actionable_float:
                label = (
                    f"Downscale/compress {actionable_float} float texture(s) > 2048px "
                    f"to save {_fmt_mib(float_savable)}"
                )
            else:
                label = (
                    f"Downscale/compress {actionable_float} float texture(s) (>= 1024px) "
                    f"to save {_fmt_mib(float_savable)}"
                )
            ranked.append((float_savable, label))
        else:
            # All remaining float textures are <= 1024px Non-Color/Linear; suggest 512px budget if still >= 16 MiB.
            heavy_1k_float = [t for t in float_large if int(t["estimated_bytes"]) >= 16 * 1024 * 1024]
            if heavy_1k_float:
                sav_512 = sum(int(t["estimated_bytes"]) * 3 // 4 for t in heavy_1k_float)
                ranked.append(
                    (
                        sav_512,
                        f"Downscale {len(heavy_1k_float)} float data texture(s) to max_tex_res=512 to save {_fmt_mib(sav_512)}",
                    )
                )

    byte_over_1024 = [
        t for t in large_textures if (not t["is_float"]) and max(int(t["res"][0]), int(t["res"][1])) > 1024
    ]
    if byte_over_1024:
        byte_savable = 0
        for t in byte_over_1024:
            w, h = int(t["res"][0]), int(t["res"][1])
            est = int(t["estimated_bytes"])
            scale = 1024.0 / float(max(w, h))
            byte_savable += max(0, est - int(est * scale * scale))
        ranked.append(
            (
                byte_savable,
                f"Downscale {len(byte_over_1024)} texture(s) > 1024px to max_tex_res=1024 to save {_fmt_mib(byte_savable)}",
            )
        )

    if curves_bytes > 0 and hasattr(scene, "cycles_curves"):
        cur_shape = str(getattr(scene.cycles_curves, "shape", "RIBBONS")).upper()
        if cur_shape != "RIBBONS":
            ranked.append(
                (
                    curves_bytes // 2,
                    f"Set scene.cycles_curves.shape='RIBBONS' (currently '{cur_shape}') to cut MetalRT hair BVH memory",
                )
            )
        elif total_hair_strands >= 100_000:
            ranked.append(
                (
                    curves_bytes // 4,
                    f"High hair curve count ({total_hair_strands:,} strands, {_fmt_mib(curves_bytes)}): keep RIBBONS shape enabled for MetalRT BVH efficiency",
                )
            )

    if orphan_count > 0:
        ranked.append(
            (
                max(orphan_bytes, 1),
                f"Purge {orphan_count} orphaned datablock(s) ({_fmt_mib(orphan_bytes)}) via purge_orphans=True",
            )
        )

    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [msg for _, msg in ranked]


def memory_audit(scene: bpy.types.Scene) -> dict[str, Any]:
    """Compute an exact, deterministic scene memory breakdown and real process physical footprint."""
    t0 = time.perf_counter()

    collected = _collect_scene_datablocks(scene)
    meshes: dict[int, bpy.types.Mesh] = collected["meshes"]
    mesh_users: dict[int, list[bpy.types.Object]] = collected["mesh_users"]
    hair_curves: dict[int, bpy.types.Curves] = collected["hair_curves"]
    legacy_curves: dict[int, bpy.types.Curve] = collected["legacy_curves"]
    materials: dict[int, bpy.types.Material] = collected["materials"]
    images: dict[int, bpy.types.Image] = collected["images"]

    # 1. Meshes + canonical Blake2b duplicate detection.
    mesh_bytes_by_ptr: dict[int, int] = {}
    hash_groups: dict[bytes, list[int]] = {}
    meshes_bytes = 0

    for ptr, mesh in meshes.items():
        m_bytes = _estimate_mesh_bytes(mesh)
        mesh_bytes_by_ptr[ptr] = m_bytes
        meshes_bytes += m_bytes
        digest = _compute_mesh_canonical_hash(mesh, mesh_users.get(ptr, []))
        if digest is not None:
            hash_groups.setdefault(digest, []).append(ptr)

    duplicate_mesh_groups: list[dict[str, Any]] = []
    for ptrs in hash_groups.values():
        if len(ptrs) < 2:
            continue
        # Deterministic canonical pick: highest scene user count, then shortest/lexicographic name.
        ptrs_sorted = sorted(
            ptrs,
            key=lambda p: (-len(mesh_users.get(p, [])), len(meshes[p].name), meshes[p].name),
        )
        canonical_ptr = ptrs_sorted[0]
        dup_ptrs = ptrs_sorted[1:]
        savable = sum(mesh_bytes_by_ptr[p] for p in dup_ptrs)
        duplicate_mesh_groups.append(
            {
                "canonical": meshes[canonical_ptr].name,
                "duplicates": sorted(meshes[p].name for p in dup_ptrs),
                "savable_bytes": int(savable),
            }
        )
    duplicate_mesh_groups.sort(key=lambda g: (-int(g["savable_bytes"]), str(g["canonical"])))

    # 2. Curves / Hair.
    curves_bytes = 0
    total_hair_strands = 0
    total_hair_points = 0
    for hc in hair_curves.values():
        curves_bytes += _estimate_hair_curves_bytes(hc)
        total_hair_strands += len(hc.curves)
        total_hair_points += len(hc.points)
    for lc in legacy_curves.values():
        curves_bytes += _estimate_legacy_curve_bytes(lc)
        total_hair_strands += len(lc.splines)
        for sp in lc.splines:
            total_hair_points += len(sp.bezier_points) if sp.type == "BEZIER" else len(sp.points)

    # 3. Images / Textures.
    images_bytes = 0
    large_textures: list[dict[str, Any]] = []
    for img in images.values():
        w, h, channels, est_bytes = _estimate_image_info(img)
        images_bytes += est_bytes
        if est_bytes >= LARGE_TEXTURE_MIN_BYTES or max(w, h) >= LARGE_TEXTURE_MIN_DIM:
            cs_name = str(getattr(img.colorspace_settings, "name", "sRGB"))
            large_textures.append(
                {
                    "name": img.name,
                    "res": [w, h],
                    "size": [w, h],
                    "channels": channels,
                    "is_float": bool(img.is_float),
                    "colorspace": cs_name,
                    "estimated_bytes": int(est_bytes),
                }
            )
    large_textures.sort(key=lambda item: (-int(item["estimated_bytes"]), str(item["name"])))

    # 4. Materials & Orphans.
    materials_bytes = sum(_estimate_material_bytes(mat) for mat in materials.values())
    orphan_count, orphan_bytes, orphan_breakdown = _audit_orphans()

    total_scene_bytes = int(meshes_bytes + curves_bytes + images_bytes + materials_bytes)
    process_phys_bytes = get_process_phys_footprint_bytes()

    recommendations = _build_recommendations(
        scene=scene,
        duplicate_mesh_groups=duplicate_mesh_groups,
        large_textures=large_textures,
        orphan_count=orphan_count,
        orphan_bytes=orphan_bytes,
        curves_bytes=curves_bytes,
        total_hair_strands=total_hair_strands,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "total_scene_bytes": total_scene_bytes,
        "process_phys_footprint_bytes": int(process_phys_bytes),
        "categories": {
            "meshes": int(meshes_bytes),
            "curves": int(curves_bytes),
            "images": int(images_bytes),
            "materials": int(materials_bytes),
        },
        "duplicate_mesh_groups": duplicate_mesh_groups,
        "large_textures": large_textures,
        "orphan_count": int(orphan_count),
        "recommendations": recommendations,
        "counts": {
            "objects": len(scene.objects),
            "meshes": len(meshes),
            "curves": len(hair_curves) + len(legacy_curves),
            "hair_strands": int(total_hair_strands),
            "hair_points": int(total_hair_points),
            "images": len(images),
            "materials": len(materials),
            "orphans": orphan_breakdown,
        },
        "elapsed_ms": elapsed_ms,
    }


def _deduplicate_scene_meshes(
    scene: bpy.types.Scene,
    duplicate_mesh_groups: list[dict[str, Any]],
) -> int:
    """Rebind duplicate mesh objects to their canonical Mesh datablock while preserving transforms, modifiers, and material links."""
    rebound_mesh_names: set[str] = set()

    for group in duplicate_mesh_groups:
        canonical_mesh = bpy.data.meshes.get(str(group["canonical"]))
        if canonical_mesh is None:
            continue
        dup_names = set(group["duplicates"])
        if not dup_names:
            continue

        for obj in scene.objects:
            if obj.type != "MESH" or obj.data is None or obj.data.name not in dup_names:
                continue

            old_mesh_name = obj.data.name
            saved_slots = [(slot.link, slot.material) for slot in obj.material_slots]

            obj.data = canonical_mesh

            # Restore exact material bindings: preserve OBJECT-linked slots and promote
            # differing DATA-linked slots to OBJECT so canonical_mesh is never mutated.
            for idx, (orig_link, orig_mat) in enumerate(saved_slots):
                if idx >= len(obj.material_slots):
                    break
                canonical_mat = (
                    canonical_mesh.materials[idx]
                    if idx < len(canonical_mesh.materials)
                    else None
                )
                if orig_link == "OBJECT" or orig_mat != canonical_mat:
                    obj.material_slots[idx].link = "OBJECT"
                    obj.material_slots[idx].material = orig_mat
                else:
                    obj.material_slots[idx].link = "DATA"

            obj.update_tag()
            rebound_mesh_names.add(old_mesh_name)

    return len(rebound_mesh_names)


def _try_convert_non_hdr_srgb_float_to_byte(img: bpy.types.Image) -> bool:
    """Convert an oversized non-HDR 32-bit float sRGB image (values in [0, 1]) to 8-bit sRGB with Cycles color parity."""
    if not img.is_float or not img.has_data:
        return False
    orig_cs = str(getattr(img.colorspace_settings, "name", ""))
    if orig_cs != "sRGB":
        return False

    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0 or (w * h) < FLOAT_SRGB_CONVERT_MIN_PIXELS:
        return False

    n_px = w * h
    buf = np.empty(n_px * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)

    if not np.all(np.isfinite(buf)):
        return False
    if float(buf.min()) < -1e-6 or float(buf.max()) > 1.0 + 1e-6:
        # Preserve HDR or signed float buffers untouched to prevent highlight/value clipping.
        return False

    rgba = np.clip(buf, 0.0, 1.0, out=buf).reshape(n_px, 4)
    orig_alpha_mode = str(getattr(img, "alpha_mode", "STRAIGHT"))
    has_partial_alpha = bool(np.any(rgba[:, 3] < 0.999))
    if orig_alpha_mode == "STRAIGHT" and has_partial_alpha:
        rgba[:, :3] *= rgba[:, 3:4]
        target_alpha_mode = "PREMUL"
    else:
        target_alpha_mode = orig_alpha_mode

    rgba[:, :3] = _linear_to_srgb(rgba[:, :3])

    orig_name = img.name
    has_alpha = int(img.channels) >= 4
    tmp_name = f"__albedo_8bit_{orig_name}"
    new_img = bpy.data.images.new(
        name=tmp_name,
        width=w,
        height=h,
        alpha=has_alpha,
        float_buffer=False,
    )
    new_img.colorspace_settings.name = orig_cs
    new_img.alpha_mode = target_alpha_mode
    new_img.pixels.foreach_set(buf)
    del rgba, buf
    try:
        new_img.pack()
    except Exception:
        pass

    img.user_remap(new_img)
    bpy.data.images.remove(img)
    new_img.name = orig_name
    return True


def _compress_scene_textures(
    scene: bpy.types.Scene,
    max_tex_res: int,
) -> int:
    """Resize oversized textures while preserving aspect ratio & colorspace, and compact non-HDR float sRGB maps."""
    collected = _collect_scene_datablocks(scene)
    images = list(collected["images"].values())
    compressed_count = 0

    for img in images:
        if img.type in _NON_USER_IMAGE_TYPES or img.source in ("MOVIE", "SEQUENCE"):
            continue
        if not img.has_data:
            continue

        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            continue

        orig_cs = str(getattr(img.colorspace_settings, "name", "sRGB"))
        modified = False
        replaced = False

        # 1. Aspect-preserving downscale when exceeding max_tex_res.
        # Note: never reassign colorspace_settings.name before pack(), as Blender's
        # IMA_SIGNAL_COLORMANAGE handler reloads the old packed_file ImBuf on dirty packed images.
        if max_tex_res > 0 and max(w, h) > max_tex_res:
            scale_factor = float(max_tex_res) / float(max(w, h))
            new_w = min(max_tex_res, max(1, int(round(w * scale_factor))))
            new_h = min(max_tex_res, max(1, int(round(h * scale_factor))))
            if new_w != w or new_h != h:
                img.scale(new_w, new_h)
                modified = True

        # 2. Compact non-HDR 32-bit float sRGB color textures to 8-bit without clipping.
        if img.is_float and orig_cs == "sRGB":
            if _try_convert_non_hdr_srgb_float_to_byte(img):
                modified = True
                replaced = True

        if modified and not replaced:
            try:
                img.pack()
            except Exception:
                pass
            if str(getattr(img.colorspace_settings, "name", "")) != orig_cs:
                img.colorspace_settings.name = orig_cs

        if modified:
            compressed_count += 1

    return compressed_count


def _walk_data_map_nodes(
    node_tree: bpy.types.NodeTree | None,
    data_map_ptrs: set[int],
    visited_trees: set[int],
) -> None:
    """Identify Image datablocks feeding normal, bump, displacement, or non-color data sockets."""
    if node_tree is None:
        return
    tree_ptr = node_tree.as_pointer()
    if tree_ptr in visited_trees:
        return
    visited_trees.add(tree_ptr)

    # Walk backward from any data/normal/displacement node or input socket to upstream TEX_IMAGE nodes.
    def _mark_upstream_images(start_node: bpy.types.Node, seen_nodes: set[int]) -> None:
        stack = [start_node]
        while stack:
            cur = stack.pop()
            n_ptr = cur.as_pointer()
            if n_ptr in seen_nodes:
                continue
            seen_nodes.add(n_ptr)
            img = getattr(cur, "image", None)
            if isinstance(img, bpy.types.Image):
                data_map_ptrs.add(img.as_pointer())
            for inp in getattr(cur, "inputs", ()):
                if getattr(inp, "is_linked", False):
                    for link in inp.links:
                        if link.from_node is not None:
                            stack.append(link.from_node)

    seen_data_nodes: set[int] = set()
    for node in node_tree.nodes:
        sub_tree = getattr(node, "node_tree", None)
        if isinstance(sub_tree, bpy.types.NodeTree):
            _walk_data_map_nodes(sub_tree, data_map_ptrs, visited_trees)

        if node.type in _DATA_MAP_NODE_TYPES:
            _mark_upstream_images(node, seen_data_nodes)
            continue

        for inp in getattr(node, "inputs", ()):
            if not getattr(inp, "is_linked", False):
                continue
            if str(inp.name).strip().lower() in _DATA_MAP_INPUT_NAMES:
                for link in inp.links:
                    if link.from_node is not None:
                        _mark_upstream_images(link.from_node, seen_data_nodes)


def _collect_data_map_image_ptrs(
    scene: bpy.types.Scene,
    materials: dict[int, bpy.types.Material],
) -> set[int]:
    """Collect pointers of images used as normal, bump, displacement, or scalar data maps."""
    data_map_ptrs: set[int] = set()
    visited_trees: set[int] = set()

    for mat in materials.values():
        _walk_data_map_nodes(getattr(mat, "node_tree", None), data_map_ptrs, visited_trees)

    for obj in scene.objects:
        for mod in obj.modifiers:
            if mod.type == "DISPLACE":
                tex = getattr(mod, "texture", None)
                tex_img = getattr(tex, "image", None) if tex is not None else None
                if isinstance(tex_img, bpy.types.Image):
                    data_map_ptrs.add(tex_img.as_pointer())

    return data_map_ptrs


def _looks_like_data_map_name(name: str) -> bool:
    stem = os.path.splitext(os.path.basename(name))[0].strip().lower()
    return any(tok in stem for tok in _DATA_MAP_NAME_TOKENS)


def _generate_scene_astc_sidecars(
    scene: bpy.types.Scene,
    *,
    include_data_maps: bool = False,
    force_regenerate: bool = False,
) -> tuple[int, int, int, dict[str, int]]:
    """Generate fingerprinted ASTC 4x4 KTX2 sidecars for eligible disk textures in `scene`."""
    collected = _collect_scene_datablocks(scene)
    images: dict[int, bpy.types.Image] = collected["images"]
    materials: dict[int, bpy.types.Material] = collected["materials"]
    data_map_ptrs = _collect_data_map_image_ptrs(scene, materials)

    written = 0
    reused = 0
    bytes_saved = 0
    skipped: dict[str, int] = {}
    processed_paths: set[str] = set()
    claimed_sidecars: set[str] = set()

    def _skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    if not is_macos_astc_encoder_available():
        if images:
            skipped["unsupported_platform"] = len(images)
        return 0, 0, 0, skipped

    for ptr, img in images.items():
        if img.type in _NON_USER_IMAGE_TYPES or img.source != "FILE":
            _skip("non_file_source")
            continue

        # Packed or dirty images are loaded via BlenderImageLoader in Cycles, bypassing disk sidecars.
        if getattr(img, "packed_file", None) is not None or bool(getattr(img, "is_dirty", False)):
            _skip("packed_or_dirty")
            continue

        # IMAGE_ALPHA_IGNORE ("NONE") is explicitly rejected by AlbedoKTX2Loader.
        alpha_mode_raw = str(getattr(img, "alpha_mode", "STRAIGHT")).upper()
        if alpha_mode_raw == "NONE":
            _skip("alpha_ignore")
            continue

        raw_fp = str(getattr(img, "filepath", "") or "")
        if not raw_fp:
            _skip("missing_source_file")
            continue
        abs_fp = os.path.abspath(bpy.path.abspath(raw_fp, library=getattr(img, "library", None)))
        if abs_fp.lower().endswith(".ktx2"):
            _skip("already_ktx2")
            continue
        if not os.path.isfile(abs_fp):
            _skip("missing_source_file")
            continue
        if abs_fp in processed_paths:
            continue
        processed_paths.add(abs_fp)

        ext = os.path.splitext(abs_fp)[1].lower()
        if ext in _HDR_IMAGE_EXTENSIONS:
            _skip("hdr_float")
            continue

        if bool(getattr(img, "is_float", False)):
            if img.has_data:
                w0, h0 = int(img.size[0]), int(img.size[1])
                if w0 > 0 and h0 > 0:
                    fbuf = np.empty(w0 * h0 * 4, dtype=np.float32)
                    img.pixels.foreach_get(fbuf)
                    if (
                        not np.all(np.isfinite(fbuf))
                        or float(fbuf.min()) < -1e-6
                        or float(fbuf.max()) > 1.0 + 1e-6
                    ):
                        _skip("hdr_float")
                        continue
                else:
                    _skip("hdr_float")
                    continue
            else:
                _skip("hdr_float")
                continue

        cs_name = str(getattr(img.colorspace_settings, "name", "sRGB") or "sRGB")
        is_srgb = cs_name.strip().lower() in _SRGB_COLORSPACES
        is_data_map = (
            (ptr in data_map_ptrs)
            or (not is_srgb)
            or _looks_like_data_map_name(img.name)
            or _looks_like_data_map_name(abs_fp)
        )
        if is_data_map and not include_data_maps:
            _skip("data_or_normal_map")
            continue

        target_ktx2 = _sidecar_ktx2_path(abs_fp)
        if target_ktx2 in claimed_sidecars:
            _skip("existing_ktx2_conflict")
            continue

        try:
            res = encode_image_file_to_astc_ktx2(
                abs_fp,
                is_srgb=is_srgb,
                colorspace=cs_name if is_srgb else "Linear",
                alpha_mode="opaque",
                require_opaque=True,
                force_regenerate=force_regenerate,
            )
        except _AstcSkipError as exc:
            _skip(exc.reason)
            continue
        except Exception:
            _skip("encode_failed")
            continue

        claimed_sidecars.add(target_ktx2)

        w = int(res["width"])
        h = int(res["height"])
        block_bytes = int(res["block_bytes"])
        bpc = 4 if bool(getattr(img, "is_float", False)) else 1
        uncompressed_gpu_bytes = w * h * 4 * bpc
        saving = max(0, uncompressed_gpu_bytes - block_bytes)

        if res.get("reused"):
            reused += 1
            _skip("up_to_date")
        else:
            written += 1
            bytes_saved += saving

    return written, reused, bytes_saved, skipped


def compress_scene(
    scene: bpy.types.Scene,
    dedup_meshes: bool = True,
    max_tex_res: int = 2048,
    purge_orphans: bool = True,
    curve_shape: str = "RIBBONS",
    astc_sidecars: bool = False,
    astc_include_data_maps: bool = False,
    force_regenerate_sidecars: bool = False,
) -> dict[str, Any]:
    """Apply lossless/budget memory optimizations to `scene` and return exact before/after metrics."""
    t0 = time.perf_counter()

    shape_norm = str(curve_shape or "RIBBONS").upper()
    if shape_norm not in _VALID_CURVE_SHAPES:
        raise ValueError(f"curve_shape must be one of {sorted(_VALID_CURVE_SHAPES)}, got '{curve_shape}'")

    before_audit = memory_audit(scene)
    before_bytes = int(before_audit["total_scene_bytes"])
    process_before_bytes = int(before_audit["process_phys_footprint_bytes"])

    meshes_deduped = 0
    if dedup_meshes and before_audit["duplicate_mesh_groups"]:
        meshes_deduped = _deduplicate_scene_meshes(scene, before_audit["duplicate_mesh_groups"])

    textures_compressed = _compress_scene_textures(scene, max_tex_res=int(max_tex_res))

    astc_sidecars_written = 0
    astc_sidecars_reused = 0
    astc_bytes_saved = 0
    astc_skipped_reasons: dict[str, int] = {}
    if astc_sidecars:
        (
            astc_sidecars_written,
            astc_sidecars_reused,
            astc_bytes_saved,
            astc_skipped_reasons,
        ) = _generate_scene_astc_sidecars(
            scene,
            include_data_maps=bool(astc_include_data_maps),
            force_regenerate=bool(force_regenerate_sidecars),
        )

    if hasattr(scene, "cycles_curves"):
        scene.cycles_curves.shape = shape_norm

    orphans_purged = 0
    if purge_orphans:
        try:
            orphans_purged = int(
                bpy.data.orphans_purge(
                    do_local_ids=True,
                    do_linked_ids=False,
                    do_recursive=True,
                )
            )
        except TypeError:
            orphans_purged = int(bpy.data.orphans_purge())
        gc.collect()

    activate_scene(scene)

    after_audit = memory_audit(scene)
    after_bytes = int(after_audit["total_scene_bytes"])
    process_after_bytes = int(after_audit["process_phys_footprint_bytes"])

    saved_bytes = max(0, before_bytes - after_bytes)
    reduction_ratio = (
        round(float(before_bytes) / float(max(1, after_bytes)), 4)
        if before_bytes > 0
        else 1.0
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "saved_bytes": saved_bytes,
        "reduction_ratio": reduction_ratio,
        "process_before_bytes": process_before_bytes,
        "process_after_bytes": process_after_bytes,
        "meshes_deduped": int(meshes_deduped),
        "textures_compressed": int(textures_compressed),
        "orphans_purged": int(orphans_purged),
        "astc_sidecars_written": int(astc_sidecars_written),
        "astc_sidecars_reused": int(astc_sidecars_reused),
        "astc_bytes_saved": int(astc_bytes_saved),
        "astc_skipped_reasons": astc_skipped_reasons,
        "elapsed_ms": elapsed_ms,
    }
