//! Content-defined FastCDC + `XXH3-128` delta sync engine for elastic remote-GPU burst.
//!
//! Splits large binary scene assets (`.blend`, textures, caches) into deterministic
//! content-defined chunks addressed by 128-bit `XXH3-128` digests, computes exact
//! deduplicated transfer deltas, verifies every chunk and reconstructed file bit-for-bit,
//! and streams only missing unique chunks over length-prefixed TCP connections.

pub mod burst;
pub mod chunker;
pub mod delta;
pub mod store;
pub mod transport;

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;
use xxhash_rust::xxh3::xxh3_128;

pub use chunker::{
    ChunkIter, ChunkSlice, ChunkSpan, ChunkerConfig, DEFAULT_AVG_CHUNK, DEFAULT_MAX_CHUNK,
    DEFAULT_MIN_CHUNK, DEFAULT_NORMALIZATION_LEVEL, FastCdcChunker, IndexedFile, chunk_file,
};
pub use delta::{
    ChunkRef, DeltaChunk, DeltaPack, DeltaPlan, FileManifest, ReconstructStats, apply_delta,
    diff_manifests,
};
pub use store::{ChunkStore, ChunkStoreStats, GcStats};
pub use transport::{PROTOCOL_VERSION, SyncClient, SyncServer, SyncTransferReport, WireMessage};

/// Result alias for `albedo-sync` operations.
pub type SyncResult<T> = Result<T, SyncError>;

/// Typed error enumeration for chunking, delta sync, disk cache, and transport operations.
#[derive(Debug, Error)]
pub enum SyncError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid chunker configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid XXH3-128 hex hash: {0}")]
    InvalidHash(String),
    #[error("{context} hash mismatch: expected {expected}, actual {actual}")]
    HashMismatch {
        context: String,
        expected: ChunkHash,
        actual: ChunkHash,
    },
    #[error("chunk not found in store: {0}")]
    ChunkNotFound(ChunkHash),
    #[error("file size mismatch: expected {expected} bytes, actual {actual} bytes")]
    FileSizeMismatch { expected: u64, actual: u64 },
    #[error("invalid relative sync path: {0}")]
    InvalidRelativePath(String),
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("wire frame length {len} exceeds maximum allowed {max} bytes")]
    FrameTooLarge { len: usize, max: usize },
    #[error("remote sync server rejected request: {0}")]
    RemoteError(String),
}

/// 128-bit `XXH3-128` content digest stored in big-endian byte order to match
/// lowercase 32-character hexadecimal display formatting.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkHash([u8; 16]);

impl ChunkHash {
    /// Compute the `XXH3-128` digest of `data`.
    #[inline]
    pub fn from_bytes(data: &[u8]) -> Self {
        Self::from_u128(xxh3_128(data))
    }

    /// Construct from a raw `u128` `XXH3-128` digest.
    #[inline]
    pub const fn from_u128(digest: u128) -> Self {
        Self(digest.to_be_bytes())
    }

    /// Return the digest as a `u128`.
    #[inline]
    pub const fn to_u128(self) -> u128 {
        u128::from_be_bytes(self.0)
    }

    /// Borrow the underlying 16-byte array.
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// Extract the underlying 16-byte array.
    #[inline]
    pub const fn into_bytes(self) -> [u8; 16] {
        self.0
    }

    /// Format as a 32-character lowercase hexadecimal string.
    pub fn to_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = [0u8; 32];
        for (idx, &byte) in self.0.iter().enumerate() {
            out[idx * 2] = HEX[(byte >> 4) as usize];
            out[idx * 2 + 1] = HEX[(byte & 0x0f) as usize];
        }
        // SAFETY: `out` contains exclusively lowercase ASCII hex digits.
        String::from_utf8(out.to_vec()).expect("hex bytes are valid UTF-8")
    }

    /// Parse a 32-character hexadecimal `XXH3-128` digest string.
    pub fn from_hex(hex: &str) -> SyncResult<Self> {
        let trimmed = hex.trim();
        let raw = trimmed.as_bytes();
        if raw.len() != 32 {
            return Err(SyncError::InvalidHash(trimmed.to_owned()));
        }
        let mut bytes = [0u8; 16];
        for i in 0..16 {
            let hi = decode_hex_nibble(raw[i * 2])
                .ok_or_else(|| SyncError::InvalidHash(trimmed.to_owned()))?;
            let lo = decode_hex_nibble(raw[i * 2 + 1])
                .ok_or_else(|| SyncError::InvalidHash(trimmed.to_owned()))?;
            bytes[i] = (hi << 4) | lo;
        }
        Ok(Self(bytes))
    }

    /// Return the two-character lowercase hex shard directory prefix (`hex[0..2]`).
    pub fn shard_prefix(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let byte = self.0[0];
        let buf = [HEX[(byte >> 4) as usize], HEX[(byte & 0x0f) as usize]];
        String::from_utf8(buf.to_vec()).expect("hex shard prefix is valid UTF-8")
    }
}

#[inline]
const fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl From<[u8; 16]> for ChunkHash {
    #[inline]
    fn from(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }
}

impl From<ChunkHash> for [u8; 16] {
    #[inline]
    fn from(hash: ChunkHash) -> Self {
        hash.0
    }
}

impl fmt::Debug for ChunkHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ChunkHash({})", self.to_hex())
    }
}

impl fmt::Display for ChunkHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl FromStr for ChunkHash {
    type Err = SyncError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_hex(s)
    }
}

impl Serialize for ChunkHash {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for ChunkHash {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Self::from_hex(&s).map_err(serde::de::Error::custom)
    }
}
