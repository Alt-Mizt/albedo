//! Zero-copy file-backed binary frame transport (`ALBEDO01`) for bulk pixel/tensor exchange.
//!
//! Wire layout (little-endian):
//! - bytes `0..8`:   magic `b"ALBEDO01"` (8 bytes)
//! - bytes `8..12`:  `width: u32`
//! - bytes `12..16`: `height: u32`
//! - bytes `16..20`: `channels: u32`
//! - bytes `20..24`: `dtype: u32` (`1 = f32`, `2 = u8`)
//! - bytes `24..32`: `byte_len: u64`
//! - bytes `32..32 + byte_len`: contiguous row-major payload bytes

use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// 8-byte binary frame magic identifying Albedo SHM frame format v1.
pub const SHM_MAGIC: [u8; 8] = *b"ALBEDO01";

/// Fixed little-endian binary header length in bytes.
pub const SHM_HEADER_SIZE: usize = 32;

/// Element dtype tag for 32-bit IEEE 754 floating-point pixels (`f32`).
pub const SHM_DTYPE_F32: u32 = 1;

/// Element dtype tag for unsigned 8-bit integer pixels (`u8`).
pub const SHM_DTYPE_U8: u32 = 2;

/// Upper safety bound on frame width or height to reject corrupted headers.
pub const MAX_SHM_DIMENSION: u32 = 65_536;

/// Upper safety bound on channel count per pixel.
pub const MAX_SHM_CHANNELS: u32 = 64;

/// Upper safety bound on payload size (2 GiB).
pub const MAX_SHM_PAYLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;

static TMP_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Pixel storage type stored in a binary `ALBEDO01` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum ShmDtype {
    F32 = SHM_DTYPE_F32,
    U8 = SHM_DTYPE_U8,
}

impl ShmDtype {
    /// Decode a raw little-endian `u32` dtype discriminant.
    pub fn from_u32(raw: u32) -> Result<Self, ShmError> {
        match raw {
            SHM_DTYPE_F32 => Ok(Self::F32),
            SHM_DTYPE_U8 => Ok(Self::U8),
            other => Err(ShmError::UnsupportedDtype(other)),
        }
    }

    /// Return the wire `u32` tag for this dtype.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Size of a single scalar element in bytes.
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::U8 => 1,
        }
    }
}

/// Errors produced when reading, validating, or writing `ALBEDO01` binary frames.
#[derive(Debug, Error)]
pub enum ShmError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("file too small for 32-byte ALBEDO01 header: got {actual} bytes")]
    TruncatedHeader { actual: u64 },
    #[error("invalid ALBEDO01 magic bytes: {actual:?}")]
    InvalidMagic { actual: [u8; 8] },
    #[error("unsupported frame dtype tag: {0}")]
    UnsupportedDtype(u32),
    #[error("invalid frame dimensions: {width}x{height}x{channels}")]
    InvalidDimensions {
        width: u32,
        height: u32,
        channels: u32,
    },
    #[error("frame byte length mismatch: header declares {declared} bytes, expected {expected}")]
    ByteLenMismatch { declared: u64, expected: u64 },
    #[error("frame payload size {actual} bytes exceeds maximum allowed {limit} bytes")]
    PayloadTooLarge { actual: u64, limit: u64 },
    #[error("file size mismatch: file has {file_len} bytes, expected {expected_len} bytes")]
    FileSizeMismatch { file_len: u64, expected_len: u64 },
    #[error("element count mismatch: got {actual} elements, expected {expected}")]
    ElementCountMismatch { actual: usize, expected: usize },
    #[error("dtype mismatch: frame stores dtype {actual}, requested {expected}")]
    DtypeMismatch { actual: u32, expected: u32 },
    #[error("zero-copy f32 view requires little-endian host with 4-byte aligned payload")]
    AlignmentOrEndianness,
}

/// Parsed 32-byte little-endian header of an `ALBEDO01` shared-memory frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShmFrameHeader {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub dtype: u32,
    pub byte_len: u64,
}

impl ShmFrameHeader {
    /// Construct and validate a new frame header for `dtype`.
    pub fn new(width: u32, height: u32, channels: u32, dtype: ShmDtype) -> Result<Self, ShmError> {
        let byte_len = compute_expected_byte_len(width, height, channels, dtype)?;
        let header = Self {
            width,
            height,
            channels,
            dtype: dtype.as_u32(),
            byte_len,
        };
        header.validate()?;
        Ok(header)
    }

    /// Return the typed [`ShmDtype`] for this header.
    pub fn dtype_enum(&self) -> Result<ShmDtype, ShmError> {
        ShmDtype::from_u32(self.dtype)
    }

    /// Total scalar elements (`width * height * channels`).
    pub fn element_count(&self) -> Result<usize, ShmError> {
        let count = u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .and_then(|v| v.checked_mul(u64::from(self.channels)))
            .ok_or(ShmError::InvalidDimensions {
                width: self.width,
                height: self.height,
                channels: self.channels,
            })?;
        usize::try_from(count).map_err(|_| ShmError::InvalidDimensions {
            width: self.width,
            height: self.height,
            channels: self.channels,
        })
    }

    /// Validate bounds, dtype, and exact `byte_len` consistency.
    pub fn validate(&self) -> Result<(), ShmError> {
        let dtype = ShmDtype::from_u32(self.dtype)?;
        let expected = compute_expected_byte_len(self.width, self.height, self.channels, dtype)?;
        if self.byte_len != expected {
            return Err(ShmError::ByteLenMismatch {
                declared: self.byte_len,
                expected,
            });
        }
        Ok(())
    }

    /// Serialize into the exact 32-byte little-endian wire header.
    pub fn to_bytes(&self) -> [u8; SHM_HEADER_SIZE] {
        let mut out = [0u8; SHM_HEADER_SIZE];
        out[0..8].copy_from_slice(&SHM_MAGIC);
        out[8..12].copy_from_slice(&self.width.to_le_bytes());
        out[12..16].copy_from_slice(&self.height.to_le_bytes());
        out[16..20].copy_from_slice(&self.channels.to_le_bytes());
        out[20..24].copy_from_slice(&self.dtype.to_le_bytes());
        out[24..32].copy_from_slice(&self.byte_len.to_le_bytes());
        out
    }

    /// Parse and validate a 32-byte little-endian wire header.
    pub fn from_bytes(raw: &[u8; SHM_HEADER_SIZE]) -> Result<Self, ShmError> {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&raw[0..8]);
        if magic != SHM_MAGIC {
            return Err(ShmError::InvalidMagic { actual: magic });
        }

        let width = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let height = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let channels = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let dtype = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
        let byte_len = u64::from_le_bytes([
            raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
        ]);

        let header = Self {
            width,
            height,
            channels,
            dtype,
            byte_len,
        };
        header.validate()?;
        Ok(header)
    }
}

fn compute_expected_byte_len(
    width: u32,
    height: u32,
    channels: u32,
    dtype: ShmDtype,
) -> Result<u64, ShmError> {
    if width == 0
        || height == 0
        || channels == 0
        || width > MAX_SHM_DIMENSION
        || height > MAX_SHM_DIMENSION
        || channels > MAX_SHM_CHANNELS
    {
        return Err(ShmError::InvalidDimensions {
            width,
            height,
            channels,
        });
    }

    let bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|v| v.checked_mul(u64::from(channels)))
        .and_then(|v| v.checked_mul(dtype.element_bytes() as u64))
        .ok_or(ShmError::PayloadTooLarge {
            actual: u64::MAX,
            limit: MAX_SHM_PAYLOAD_BYTES,
        })?;

    if bytes > MAX_SHM_PAYLOAD_BYTES {
        return Err(ShmError::PayloadTooLarge {
            actual: bytes,
            limit: MAX_SHM_PAYLOAD_BYTES,
        });
    }
    Ok(bytes)
}

/// Read-only POSIX `mmap` region released cleanly via `munmap` on drop.
struct ReadOnlyMmap {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: The mapped region is read-only (`PROT_READ`) and owned exclusively by `ReadOnlyMmap`.
unsafe impl Send for ReadOnlyMmap {}
// SAFETY: Shared immutable references `&[u8]` to a `PROT_READ` mapping are safe across threads.
unsafe impl Sync for ReadOnlyMmap {}

impl ReadOnlyMmap {
    fn map_file(file: &File, len: usize) -> Result<Self, ShmError> {
        debug_assert!(len > 0);
        // SAFETY: `file` is a valid open descriptor of length `len > 0`; `mmap` returns either
        // a valid page-aligned read-only mapping of `len` bytes or `MAP_FAILED`.
        let raw_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw_ptr == libc::MAP_FAILED {
            return Err(ShmError::Io(std::io::Error::last_os_error()));
        }
        let Some(ptr) = NonNull::new(raw_ptr.cast::<u8>()) else {
            return Err(ShmError::Io(std::io::Error::other(
                "mmap returned null pointer",
            )));
        };
        Ok(Self { ptr, len })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to a valid read-only mapping of `self.len` bytes
        // alive for the full lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` came directly from a successful `libc::mmap` call.
        unsafe {
            let _ = libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.len);
        }
    }
}

/// Zero-copy `mmap`-backed binary `ALBEDO01` frame.
pub struct ShmFrame {
    header: ShmFrameHeader,
    mapping: ReadOnlyMmap,
}

impl fmt::Debug for ShmFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShmFrame")
            .field("header", &self.header)
            .field("mapped_bytes", &self.mapping.len)
            .finish()
    }
}

impl ShmFrame {
    /// Open and memory-map an `ALBEDO01` binary frame file, validating magic, bounds,
    /// and exact file size (`32 + byte_len`).
    pub fn read_file(path: impl AsRef<Path>) -> Result<Self, ShmError> {
        let file = File::open(path.as_ref())?;
        let file_len = file.metadata()?.len();
        if file_len < SHM_HEADER_SIZE as u64 {
            return Err(ShmError::TruncatedHeader { actual: file_len });
        }

        let max_file_len = (SHM_HEADER_SIZE as u64).saturating_add(MAX_SHM_PAYLOAD_BYTES);
        if file_len > max_file_len {
            return Err(ShmError::PayloadTooLarge {
                actual: file_len.saturating_sub(SHM_HEADER_SIZE as u64),
                limit: MAX_SHM_PAYLOAD_BYTES,
            });
        }

        let map_len = usize::try_from(file_len).map_err(|_| ShmError::PayloadTooLarge {
            actual: file_len.saturating_sub(SHM_HEADER_SIZE as u64),
            limit: MAX_SHM_PAYLOAD_BYTES,
        })?;
        let mapping = ReadOnlyMmap::map_file(&file, map_len)?;

        let bytes = mapping.as_slice();
        let header_arr: &[u8; SHM_HEADER_SIZE] = bytes[..SHM_HEADER_SIZE]
            .try_into()
            .expect("slice length checked >= SHM_HEADER_SIZE");
        let header = ShmFrameHeader::from_bytes(header_arr)?;

        let expected_len = (SHM_HEADER_SIZE as u64).saturating_add(header.byte_len);
        if file_len != expected_len {
            return Err(ShmError::FileSizeMismatch {
                file_len,
                expected_len,
            });
        }

        Ok(Self { header, mapping })
    }

    /// Atomically write an `f32` frame to `path` with the 32-byte `ALBEDO01` header.
    pub fn write_f32_file(
        path: impl AsRef<Path>,
        width: u32,
        height: u32,
        channels: u32,
        pixels: &[f32],
    ) -> Result<ShmFrameHeader, ShmError> {
        let header = ShmFrameHeader::new(width, height, channels, ShmDtype::F32)?;
        let expected_elems = header.element_count()?;
        if pixels.len() != expected_elems {
            return Err(ShmError::ElementCountMismatch {
                actual: pixels.len(),
                expected: expected_elems,
            });
        }

        #[cfg(target_endian = "little")]
        {
            // SAFETY: On little-endian targets, `&[f32]` has the exact wire representation
            // of contiguous 32-bit little-endian IEEE 754 floats with no padding.
            let payload_bytes = unsafe {
                std::slice::from_raw_parts(
                    pixels.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(pixels),
                )
            };
            write_atomic_frame(path.as_ref(), &header, payload_bytes)?;
        }

        #[cfg(not(target_endian = "little"))]
        {
            let mut payload_bytes = Vec::with_capacity(pixels.len() * 4);
            for &px in pixels {
                payload_bytes.extend_from_slice(&px.to_le_bytes());
            }
            write_atomic_frame(path.as_ref(), &header, &payload_bytes)?;
        }

        Ok(header)
    }

    /// Atomically write a `u8` frame to `path` with the 32-byte `ALBEDO01` header.
    pub fn write_u8_file(
        path: impl AsRef<Path>,
        width: u32,
        height: u32,
        channels: u32,
        pixels: &[u8],
    ) -> Result<ShmFrameHeader, ShmError> {
        let header = ShmFrameHeader::new(width, height, channels, ShmDtype::U8)?;
        let expected_elems = header.element_count()?;
        if pixels.len() != expected_elems {
            return Err(ShmError::ElementCountMismatch {
                actual: pixels.len(),
                expected: expected_elems,
            });
        }
        write_atomic_frame(path.as_ref(), &header, pixels)?;
        Ok(header)
    }

    /// Return the validated 32-byte frame header.
    pub fn header(&self) -> &ShmFrameHeader {
        &self.header
    }

    /// Return the zero-copy raw payload bytes immediately following the 32-byte header.
    pub fn payload_bytes(&self) -> &[u8] {
        &self.mapping.as_slice()[SHM_HEADER_SIZE..]
    }

    /// Return a zero-copy `&[f32]` view over the memory-mapped payload.
    ///
    /// Succeeds when `dtype == SHM_DTYPE_F32` on little-endian targets (the 32-byte header
    /// preserves 4-byte alignment relative to the page-aligned `mmap` base).
    pub fn as_f32_slice(&self) -> Result<&[f32], ShmError> {
        if self.header.dtype != SHM_DTYPE_F32 {
            return Err(ShmError::DtypeMismatch {
                actual: self.header.dtype,
                expected: SHM_DTYPE_F32,
            });
        }
        #[cfg(target_endian = "little")]
        {
            let bytes = self.payload_bytes();
            let align_offset = bytes.as_ptr().align_offset(std::mem::align_of::<f32>());
            if align_offset != 0 || !bytes.len().is_multiple_of(std::mem::size_of::<f32>()) {
                return Err(ShmError::AlignmentOrEndianness);
            }
            let count = bytes.len() / std::mem::size_of::<f32>();
            // SAFETY: `bytes` is 4-byte aligned, has length `count * 4`, is backed by a
            // read-only `mmap` valid for `&self`, and host endianness is little-endian.
            Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), count) })
        }
        #[cfg(not(target_endian = "little"))]
        {
            Err(ShmError::AlignmentOrEndianness)
        }
    }

    /// Return a zero-copy `&[u8]` view over a `u8` frame payload.
    pub fn as_u8_slice(&self) -> Result<&[u8], ShmError> {
        if self.header.dtype != SHM_DTYPE_U8 {
            return Err(ShmError::DtypeMismatch {
                actual: self.header.dtype,
                expected: SHM_DTYPE_U8,
            });
        }
        Ok(self.payload_bytes())
    }
}

/// Resolve the default shared-memory buffer directory (`/tmp/albedo-shm-<uid>/`).
pub fn default_shm_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("ALBEDO_SHM_DIR")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    // SAFETY: `geteuid` has no preconditions on Unix.
    let uid = unsafe { libc::geteuid() };
    PathBuf::from(format!("/tmp/albedo-shm-{uid}"))
}

fn write_atomic_frame(
    path: &Path,
    header: &ShmFrameHeader,
    payload: &[u8],
) -> Result<(), ShmError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent)?;
    }

    let seq = TMP_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("frame.shm");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> Result<(), ShmError> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(&header.to_bytes())?;
        file.write_all(payload)?;
        file.flush()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(ShmError::Io(err));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "albedo-shm-test-{tag}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn path(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn f32_frame_round_trip_zero_copy_mmap() {
        let dir = TempDir::new("f32");
        let path = dir.path("render_pass.albedo");
        let pixels: Vec<f32> = (0..(4 * 3 * 4)).map(|i| (i as f32) * 0.125 - 1.5).collect();

        let written_hdr =
            ShmFrame::write_f32_file(&path, 4, 3, 4, &pixels).expect("write f32 frame");
        assert_eq!(written_hdr.width, 4);
        assert_eq!(written_hdr.height, 3);
        assert_eq!(written_hdr.channels, 4);
        assert_eq!(written_hdr.dtype, SHM_DTYPE_F32);
        assert_eq!(written_hdr.byte_len, (4 * 3 * 4 * 4) as u64);

        let frame = ShmFrame::read_file(&path).expect("read f32 frame");
        assert_eq!(*frame.header(), written_hdr);
        assert_eq!(frame.payload_bytes().len(), 4 * 3 * 4 * 4);
        let view = frame.as_f32_slice().expect("zero-copy f32 view");
        assert_eq!(view, pixels.as_slice());

        // Calling as_u8_slice on an f32 frame fails cleanly with DtypeMismatch.
        let err = frame.as_u8_slice().expect_err("wrong dtype view");
        assert!(matches!(
            err,
            ShmError::DtypeMismatch {
                actual: SHM_DTYPE_F32,
                expected: SHM_DTYPE_U8
            }
        ));
    }

    #[test]
    fn u8_frame_round_trip_and_f32_rejection() {
        let dir = TempDir::new("u8");
        let path = dir.path("mask.albedo");
        let pixels = vec![0u8, 64, 128, 255, 10, 20];

        let hdr = ShmFrame::write_u8_file(&path, 3, 2, 1, &pixels).expect("write u8 frame");
        assert_eq!(hdr.dtype, SHM_DTYPE_U8);
        assert_eq!(hdr.byte_len, 6);

        let frame = ShmFrame::read_file(&path).expect("read u8 frame");
        assert_eq!(frame.as_u8_slice().expect("u8 slice"), pixels.as_slice());
        let err = frame.as_f32_slice().expect_err("f32 on u8 must fail");
        assert!(matches!(
            err,
            ShmError::DtypeMismatch {
                actual: SHM_DTYPE_U8,
                expected: SHM_DTYPE_F32
            }
        ));
    }

    #[test]
    fn header_validation_rejects_bad_magic_dtype_dimensions_and_byte_len() {
        let dir = TempDir::new("invalid");

        // 1) Truncated file (< 32 bytes).
        let trunc = dir.path("trunc.bin");
        fs::write(&trunc, b"ALBEDO01short").expect("write trunc");
        assert!(matches!(
            ShmFrame::read_file(&trunc),
            Err(ShmError::TruncatedHeader { actual: 13 })
        ));

        // 2) Bad magic.
        let bad_magic = dir.path("magic.bin");
        let mut raw = [0u8; SHM_HEADER_SIZE + 16];
        raw[0..8].copy_from_slice(b"BADMAGIC");
        fs::write(&bad_magic, raw).expect("write bad magic");
        assert!(matches!(
            ShmFrame::read_file(&bad_magic),
            Err(ShmError::InvalidMagic { .. })
        ));

        // 3) Unsupported dtype.
        let bad_dtype = dir.path("dtype.bin");
        let mut raw = ShmFrameHeader::new(2, 2, 1, ShmDtype::F32)
            .expect("hdr")
            .to_bytes()
            .to_vec();
        raw[20..24].copy_from_slice(&99u32.to_le_bytes());
        raw.extend_from_slice(&[0u8; 16]);
        fs::write(&bad_dtype, raw).expect("write bad dtype");
        assert!(matches!(
            ShmFrame::read_file(&bad_dtype),
            Err(ShmError::UnsupportedDtype(99))
        ));

        // 4) Zero dimensions.
        let zero_dim = dir.path("zero.bin");
        let mut raw = [0u8; SHM_HEADER_SIZE];
        raw[0..8].copy_from_slice(&SHM_MAGIC);
        raw[8..12].copy_from_slice(&0u32.to_le_bytes());
        raw[12..16].copy_from_slice(&4u32.to_le_bytes());
        raw[16..20].copy_from_slice(&4u32.to_le_bytes());
        raw[20..24].copy_from_slice(&SHM_DTYPE_F32.to_le_bytes());
        fs::write(&zero_dim, raw).expect("write zero dim");
        assert!(matches!(
            ShmFrame::read_file(&zero_dim),
            Err(ShmError::InvalidDimensions { width: 0, .. })
        ));

        // 5) Header byte_len mismatch vs dims.
        let bad_len = dir.path("bad_len.bin");
        let mut raw = ShmFrameHeader::new(2, 2, 4, ShmDtype::F32)
            .expect("hdr")
            .to_bytes()
            .to_vec();
        raw[24..32].copy_from_slice(&32u64.to_le_bytes());
        raw.extend_from_slice(&[0u8; 32]);
        fs::write(&bad_len, raw).expect("write bad len");
        assert!(matches!(
            ShmFrame::read_file(&bad_len),
            Err(ShmError::ByteLenMismatch {
                declared: 32,
                expected: 64
            })
        ));

        // 6) Exact file size mismatch (trailing bytes or truncated payload).
        let truncated_payload = dir.path("trunc_payload.bin");
        let hdr_bytes = ShmFrameHeader::new(2, 2, 4, ShmDtype::F32)
            .expect("hdr")
            .to_bytes();
        let mut raw = hdr_bytes.to_vec();
        raw.extend_from_slice(&[0u8; 60]); // 4 bytes short
        fs::write(&truncated_payload, raw).expect("write trunc payload");
        assert!(matches!(
            ShmFrame::read_file(&truncated_payload),
            Err(ShmError::FileSizeMismatch {
                file_len: 92,
                expected_len: 96
            })
        ));

        // 7) Writer element count check.
        let mismatch = dir.path("writer_mismatch.bin");
        assert!(matches!(
            ShmFrame::write_f32_file(&mismatch, 2, 2, 4, &[0.0f32; 8]),
            Err(ShmError::ElementCountMismatch {
                actual: 8,
                expected: 16
            })
        ));
        assert!(!mismatch.exists());
    }

    #[test]
    fn header_wire_layout_matches_exact_32_byte_spec() {
        let hdr = ShmFrameHeader::new(1920, 1080, 4, ShmDtype::F32).expect("hdr");
        let raw = hdr.to_bytes();
        assert_eq!(raw.len(), 32);
        assert_eq!(&raw[0..8], b"ALBEDO01");
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 1920);
        assert_eq!(u32::from_le_bytes(raw[12..16].try_into().unwrap()), 1080);
        assert_eq!(u32::from_le_bytes(raw[16..20].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(raw[20..24].try_into().unwrap()), 1);
        assert_eq!(
            u64::from_le_bytes(raw[24..32].try_into().unwrap()),
            1920 * 1080 * 4 * 4
        );

        let decoded = ShmFrameHeader::from_bytes(&raw).expect("decode");
        assert_eq!(decoded, hdr);
    }
}
