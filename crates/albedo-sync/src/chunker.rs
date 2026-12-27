//! Fast Content-Defined Chunking (FastCDC / Gear rolling hash) with `XXH3-128` digests.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::Xxh3;

use crate::delta::{ChunkRef, FileManifest};
use crate::{ChunkHash, SyncError, SyncResult};

/// Default minimum chunk size: 8 KiB.
pub const DEFAULT_MIN_CHUNK: usize = 8 * 1024;
/// Default target average chunk size: 32 KiB.
pub const DEFAULT_AVG_CHUNK: usize = 32 * 1024;
/// Default maximum chunk size: 128 KiB.
pub const DEFAULT_MAX_CHUNK: usize = 128 * 1024;
/// Default FastCDC normalization strength (tightens chunk size variance).
pub const DEFAULT_NORMALIZATION_LEVEL: u32 = 2;

const GEAR_WINDOW_WARMUP: usize = 64;
const MAX_ALLOWED_CHUNK: usize = 64 * 1024 * 1024;
const MIN_ALLOWED_CHUNK: usize = 64;

/// Deterministic 256-entry 64-bit Gear hash lookup table generated at compile time.
const GEAR_TABLE: [u64; 256] = build_gear_table();

const fn build_gear_table() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut state: u64 = 0xA1B3_D059_C7F1_2E4B;
    let mut i = 0;
    while i < 256 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        table[i] = z ^ (z >> 31);
        i += 1;
    }
    table
}

const fn top_bits_mask(bits: u32) -> u64 {
    if bits == 0 {
        0
    } else if bits >= 64 {
        u64::MAX
    } else {
        (!0u64) << (64 - bits)
    }
}

/// Configuration for [`FastCdcChunker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkerConfig {
    pub min_chunk: usize,
    pub avg_chunk: usize,
    pub max_chunk: usize,
    pub normalization_level: u32,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            min_chunk: DEFAULT_MIN_CHUNK,
            avg_chunk: DEFAULT_AVG_CHUNK,
            max_chunk: DEFAULT_MAX_CHUNK,
            normalization_level: DEFAULT_NORMALIZATION_LEVEL,
        }
    }
}

impl ChunkerConfig {
    /// Validate chunker parameter invariants.
    pub fn validate(&self) -> SyncResult<()> {
        if self.min_chunk < MIN_ALLOWED_CHUNK {
            return Err(SyncError::InvalidConfig(format!(
                "min_chunk ({}) must be at least {MIN_ALLOWED_CHUNK} bytes",
                self.min_chunk
            )));
        }
        if self.avg_chunk < self.min_chunk {
            return Err(SyncError::InvalidConfig(format!(
                "avg_chunk ({}) must be >= min_chunk ({})",
                self.avg_chunk, self.min_chunk
            )));
        }
        if self.max_chunk < self.avg_chunk {
            return Err(SyncError::InvalidConfig(format!(
                "max_chunk ({}) must be >= avg_chunk ({})",
                self.max_chunk, self.avg_chunk
            )));
        }
        if self.max_chunk > MAX_ALLOWED_CHUNK {
            return Err(SyncError::InvalidConfig(format!(
                "max_chunk ({}) exceeds hard cap ({MAX_ALLOWED_CHUNK} bytes)",
                self.max_chunk
            )));
        }
        if self.normalization_level > 3 {
            return Err(SyncError::InvalidConfig(format!(
                "normalization_level ({}) must be in 0..=3",
                self.normalization_level
            )));
        }
        Ok(())
    }
}

/// Byte span locating a chunk inside its source file on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkSpan {
    pub offset: u64,
    pub len: u32,
}

/// Result of streaming-indexing a file on disk: its manifest plus unique chunk byte spans.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedFile {
    pub manifest: FileManifest,
    pub spans: HashMap<ChunkHash, ChunkSpan>,
}

/// Zero-copy view of a single content-defined chunk inside a source byte slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkSlice<'a> {
    pub offset: u64,
    pub hash: ChunkHash,
    pub data: &'a [u8],
}

/// Zero-copy streaming iterator producing [`ChunkSlice`] items from a byte slice.
#[derive(Debug, Clone)]
pub struct ChunkIter<'a> {
    chunker: FastCdcChunker,
    data: &'a [u8],
    offset: usize,
}

impl<'a> Iterator for ChunkIter<'a> {
    type Item = ChunkSlice<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.data.len() {
            return None;
        }
        let remaining = &self.data[self.offset..];
        let cut = self.chunker.next_boundary(remaining);
        let slice = &remaining[..cut];
        let start = self.offset as u64;
        self.offset += cut;
        Some(ChunkSlice {
            offset: start,
            hash: ChunkHash::from_bytes(slice),
            data: slice,
        })
    }
}

/// Deterministic Gear-hash FastCDC chunker paired with `XXH3-128` content hashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastCdcChunker {
    config: ChunkerConfig,
    normal_size: usize,
    mask_s: u64,
    mask_l: u64,
}

impl Default for FastCdcChunker {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl FastCdcChunker {
    /// Construct a validated [`FastCdcChunker`] from `config`.
    pub fn new(config: ChunkerConfig) -> SyncResult<Self> {
        config.validate()?;
        let normal_size = config.avg_chunk.clamp(config.min_chunk, config.max_chunk);
        let span = config
            .avg_chunk
            .saturating_sub(config.min_chunk)
            .max(MIN_ALLOWED_CHUNK);
        let base_bits = (usize::BITS - span.leading_zeros()).saturating_sub(1);
        let nc = config.normalization_level;
        let mask_s_bits = base_bits.saturating_add(nc).clamp(1, 48);
        let mask_l_bits = base_bits.saturating_sub(nc).clamp(1, 48);

        Ok(Self {
            config,
            normal_size,
            mask_s: top_bits_mask(mask_s_bits),
            mask_l: top_bits_mask(mask_l_bits),
        })
    }

    /// Construct a chunker with the default `(8 KiB / 32 KiB / 128 KiB)` parameters.
    pub fn with_defaults() -> Self {
        Self::new(ChunkerConfig::default()).expect("default ChunkerConfig is valid")
    }

    /// Return the active [`ChunkerConfig`].
    #[inline]
    pub const fn config(&self) -> ChunkerConfig {
        self.config
    }

    /// Find the deterministic FastCDC cut offset inside `data`.
    ///
    /// Returns `data.len()` if `data.len() <= min_chunk`, otherwise a boundary in
    /// `[min_chunk, min(data.len(), max_chunk)]`.
    #[inline]
    pub fn next_boundary(&self, data: &[u8]) -> usize {
        let len = data.len();
        if len <= self.config.min_chunk {
            return len;
        }

        let limit = len.min(self.config.max_chunk);
        let normal_end = limit.min(self.normal_size);
        let warmup_start = self.config.min_chunk.saturating_sub(GEAR_WINDOW_WARMUP);

        let mut fp: u64 = 0;
        for &byte in &data[warmup_start..self.config.min_chunk] {
            fp = (fp << 1).wrapping_add(GEAR_TABLE[byte as usize]);
        }

        let mut i = self.config.min_chunk;
        let mask_s = self.mask_s;
        while i < normal_end {
            fp = (fp << 1).wrapping_add(GEAR_TABLE[data[i] as usize]);
            i += 1;
            if (fp & mask_s) == 0 {
                return i;
            }
        }

        let mask_l = self.mask_l;
        while i < limit {
            fp = (fp << 1).wrapping_add(GEAR_TABLE[data[i] as usize]);
            i += 1;
            if (fp & mask_l) == 0 {
                return i;
            }
        }

        limit
    }

    /// Create a zero-copy iterator over content-defined chunks of `data`.
    #[inline]
    pub fn chunk_bytes<'a>(&self, data: &'a [u8]) -> ChunkIter<'a> {
        ChunkIter {
            chunker: *self,
            data,
            offset: 0,
        }
    }

    /// Build a [`FileManifest`] directly from an in-memory byte slice without copying chunks.
    pub fn manifest_from_bytes(&self, path: impl Into<String>, data: &[u8]) -> FileManifest {
        let mut chunks = Vec::new();
        for chunk in self.chunk_bytes(data) {
            chunks.push(ChunkRef {
                hash: chunk.hash,
                len: u32::try_from(chunk.data.len()).expect("chunk len fits in u32"),
            });
        }
        FileManifest {
            path: path.into(),
            total_bytes: data.len() as u64,
            file_hash: ChunkHash::from_bytes(data),
            chunks,
        }
    }

    /// Stream chunks from any [`Read`] source using bounded memory (`~2 * max_chunk`),
    /// invoking `on_chunk(offset, hash, bytes)` for every chunk while computing the exact
    /// whole-file `XXH3-128` integrity digest.
    pub fn chunk_reader<R, F>(
        &self,
        mut reader: R,
        manifest_path: impl Into<String>,
        mut on_chunk: F,
    ) -> SyncResult<FileManifest>
    where
        R: Read,
        F: FnMut(u64, ChunkHash, &[u8]) -> SyncResult<()>,
    {
        let buf_cap = self.config.max_chunk.saturating_mul(2).max(256 * 1024);
        let mut buf = vec![0u8; buf_cap];
        let mut filled = 0usize;
        let mut eof = false;
        let mut file_offset = 0u64;
        let mut file_hasher = Xxh3::new();
        let mut chunks = Vec::new();

        loop {
            while !eof && filled < self.config.max_chunk {
                let n = reader.read(&mut buf[filled..])?;
                if n == 0 {
                    eof = true;
                } else {
                    filled += n;
                }
            }

            if filled == 0 {
                break;
            }

            let cut = self.next_boundary(&buf[..filled]);
            let chunk_bytes = &buf[..cut];
            let chunk_hash = ChunkHash::from_bytes(chunk_bytes);
            file_hasher.update(chunk_bytes);
            on_chunk(file_offset, chunk_hash, chunk_bytes)?;

            chunks.push(ChunkRef {
                hash: chunk_hash,
                len: u32::try_from(cut).expect("chunk len fits in u32"),
            });

            file_offset += cut as u64;
            let remaining = filled - cut;
            if remaining > 0 {
                buf.copy_within(cut..filled, 0);
            }
            filled = remaining;
        }

        Ok(FileManifest {
            path: manifest_path.into(),
            total_bytes: file_offset,
            file_hash: ChunkHash::from_u128(file_hasher.digest128()),
            chunks,
        })
    }

    /// Stream a file from disk into a [`FileManifest`] without loading the whole file into RAM.
    pub fn chunk_file(&self, path: &Path) -> SyncResult<FileManifest> {
        let display_path = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_owned();
        self.chunk_file_with_path(path, display_path)
    }

    /// Stream a file from disk into a [`FileManifest`] tagged with `manifest_path`.
    pub fn chunk_file_with_path(
        &self,
        path: &Path,
        manifest_path: impl Into<String>,
    ) -> SyncResult<FileManifest> {
        let file = File::open(path)?;
        self.chunk_reader(file, manifest_path, |_, _, _| Ok(()))
    }

    /// Stream a file from disk, returning both its [`FileManifest`] and a map from each
    /// unique [`ChunkHash`] to its [`ChunkSpan`] on disk for bounded-RAM delta reads.
    pub fn index_file(
        &self,
        path: &Path,
        manifest_path: impl Into<String>,
    ) -> SyncResult<IndexedFile> {
        let file = File::open(path)?;
        let mut spans: HashMap<ChunkHash, ChunkSpan> = HashMap::new();
        let manifest = self.chunk_reader(file, manifest_path, |offset, hash, bytes| {
            spans.entry(hash).or_insert(ChunkSpan {
                offset,
                len: u32::try_from(bytes.len()).expect("chunk len fits in u32"),
            });
            Ok(())
        })?;
        Ok(IndexedFile { manifest, spans })
    }
}

/// Chunk a file on disk using the default FastCDC `(8 KiB / 32 KiB / 128 KiB)` configuration.
pub fn chunk_file(path: &Path) -> SyncResult<FileManifest> {
    FastCdcChunker::with_defaults().chunk_file(path)
}
