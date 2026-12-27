//! Delta manifest diffing, deduplicated chunk pack framing, and verified atomic file reconstruction.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::Xxh3;

use crate::chunker::FastCdcChunker;
use crate::store::ChunkStore;
use crate::{ChunkHash, SyncError, SyncResult};

const DELTA_PACK_MAGIC: &[u8; 4] = b"ALBD";
const DELTA_PACK_VERSION: u8 = 1;
static RECONSTRUCT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Reference to a single content-defined chunk inside a [`FileManifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRef {
    pub hash: ChunkHash,
    pub len: u32,
}

/// Ordered content-addressed recipe and whole-file `XXH3-128` digest for a synced file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileManifest {
    pub path: String,
    pub total_bytes: u64,
    pub file_hash: ChunkHash,
    pub chunks: Vec<ChunkRef>,
}

impl FileManifest {
    /// Collect the set of unique 16-byte chunk hashes referenced by this manifest.
    pub fn unique_chunk_hashes(&self) -> HashSet<[u8; 16]> {
        self.chunks.iter().map(|c| c.hash.into_bytes()).collect()
    }

    /// Total unique payload bytes across deduplicated chunks in this manifest.
    pub fn unique_chunk_bytes(&self) -> u64 {
        let mut seen = HashSet::with_capacity(self.chunks.len());
        let mut sum = 0u64;
        for chunk in &self.chunks {
            if seen.insert(chunk.hash.into_bytes()) {
                sum += u64::from(chunk.len);
            }
        }
        sum
    }

    /// Bytes saved via intra-file duplicate chunk elimination alone.
    pub fn intra_file_dedup_bytes(&self) -> u64 {
        self.total_bytes.saturating_sub(self.unique_chunk_bytes())
    }
}

/// Exact transfer plan computed between a local [`FileManifest`] and remote known chunk hashes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeltaPlan {
    pub total_bytes: u64,
    pub unique_bytes: u64,
    pub tx_bytes: u64,
    pub reused_bytes: u64,
    pub dedup_saved_bytes: u64,
    pub reuse_ratio: f64,
    pub total_chunks: usize,
    pub missing_chunks: Vec<ChunkRef>,
    pub missing_hashes: Vec<[u8; 16]>,
}

/// Compute the deduplicated set of chunks missing on the remote side and exact savings metrics.
pub fn diff_manifests(local: &FileManifest, remote_known_hashes: &HashSet<[u8; 16]>) -> DeltaPlan {
    let mut seen_local = HashSet::with_capacity(local.chunks.len());
    let mut unique_bytes = 0u64;
    let mut tx_bytes = 0u64;
    let mut missing_chunks = Vec::new();
    let mut missing_hashes = Vec::new();

    for chunk in &local.chunks {
        let raw = chunk.hash.into_bytes();
        if !seen_local.insert(raw) {
            continue;
        }
        unique_bytes += u64::from(chunk.len);
        if !remote_known_hashes.contains(&raw) {
            tx_bytes += u64::from(chunk.len);
            missing_chunks.push(*chunk);
            missing_hashes.push(raw);
        }
    }

    let dedup_saved_bytes = local.total_bytes.saturating_sub(unique_bytes);
    let reused_bytes = local.total_bytes.saturating_sub(tx_bytes);
    let reuse_ratio = if local.total_bytes == 0 {
        1.0
    } else {
        1.0 - (tx_bytes as f64 / local.total_bytes as f64)
    };

    DeltaPlan {
        total_bytes: local.total_bytes,
        unique_bytes,
        tx_bytes,
        reused_bytes,
        dedup_saved_bytes,
        reuse_ratio,
        total_chunks: local.chunks.len(),
        missing_chunks,
        missing_hashes,
    }
}

/// Single chunk payload carried inside a [`DeltaPack`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaChunk {
    pub hash: ChunkHash,
    pub data: Vec<u8>,
}

/// Deduplicated binary chunk bundle containing only missing unique chunk payloads.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeltaPack {
    pub chunks: Vec<DeltaChunk>,
}

impl DeltaPack {
    /// Construct a [`DeltaPack`] from explicit chunk records without altering them.
    pub fn new(chunks: Vec<DeltaChunk>) -> Self {
        Self { chunks }
    }

    /// Build a deduplicated [`DeltaPack`] from an in-memory source buffer and [`DeltaPlan`].
    pub fn from_slice(
        source: &[u8],
        chunker: &FastCdcChunker,
        plan: &DeltaPlan,
    ) -> SyncResult<Self> {
        let mut needed: HashSet<[u8; 16]> = plan.missing_hashes.iter().copied().collect();
        let mut chunks = Vec::with_capacity(needed.len());
        if needed.is_empty() {
            return Ok(Self { chunks });
        }

        for slice in chunker.chunk_bytes(source) {
            if needed.remove(slice.hash.as_bytes()) {
                chunks.push(DeltaChunk {
                    hash: slice.hash,
                    data: slice.data.to_vec(),
                });
                if needed.is_empty() {
                    break;
                }
            }
        }

        if let Some(missing) = needed.into_iter().next() {
            return Err(SyncError::ChunkNotFound(ChunkHash::from(missing)));
        }

        Ok(Self { chunks })
    }

    /// Build a deduplicated [`DeltaPack`] by streaming chunks from a file on disk.
    pub fn from_file(path: &Path, chunker: &FastCdcChunker, plan: &DeltaPlan) -> SyncResult<Self> {
        let mut needed: HashSet<[u8; 16]> = plan.missing_hashes.iter().copied().collect();
        let mut chunks = Vec::with_capacity(needed.len());
        if needed.is_empty() {
            return Ok(Self { chunks });
        }

        let file = File::open(path)?;
        chunker.chunk_reader(file, "", |_, hash, bytes| {
            if needed.remove(hash.as_bytes()) {
                chunks.push(DeltaChunk {
                    hash,
                    data: bytes.to_vec(),
                });
            }
            Ok(())
        })?;

        if let Some(missing) = needed.into_iter().next() {
            return Err(SyncError::ChunkNotFound(ChunkHash::from(missing)));
        }

        Ok(Self { chunks })
    }

    /// Total raw chunk payload bytes carried in this pack.
    pub fn payload_bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.data.len() as u64).sum()
    }

    /// Serialize this pack into a compact framed binary representation:
    /// `[magic: 4][version: 1][count: u32 LE] ([hash: 16][len: u32 LE][payload: len])*`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let payload_len: usize = self.chunks.iter().map(|c| 20 + c.data.len()).sum();
        let mut out = Vec::with_capacity(9 + payload_len);
        out.extend_from_slice(DELTA_PACK_MAGIC);
        out.push(DELTA_PACK_VERSION);
        let count = u32::try_from(self.chunks.len()).expect("delta pack chunk count fits in u32");
        out.extend_from_slice(&count.to_le_bytes());

        for chunk in &self.chunks {
            out.extend_from_slice(chunk.hash.as_bytes());
            let len = u32::try_from(chunk.data.len()).expect("chunk length fits in u32");
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&chunk.data);
        }
        out
    }

    /// Deserialize a [`DeltaPack`] from bytes produced by [`DeltaPack::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> SyncResult<Self> {
        if bytes.len() < 9 {
            return Err(SyncError::Protocol(
                "truncated delta pack header".to_owned(),
            ));
        }
        if &bytes[..4] != DELTA_PACK_MAGIC {
            return Err(SyncError::Protocol(
                "invalid delta pack magic bytes".to_owned(),
            ));
        }
        if bytes[4] != DELTA_PACK_VERSION {
            return Err(SyncError::Protocol(format!(
                "unsupported delta pack version {}",
                bytes[4]
            )));
        }

        let count = u32::from_le_bytes(bytes[5..9].try_into().expect("4 bytes")) as usize;
        let mut cursor = 9usize;
        let mut chunks = Vec::with_capacity(count.min(4096));

        for _ in 0..count {
            if cursor + 20 > bytes.len() {
                return Err(SyncError::Protocol(
                    "truncated delta pack chunk header".to_owned(),
                ));
            }
            let hash_bytes: [u8; 16] = bytes[cursor..cursor + 16].try_into().expect("16 bytes");
            let len =
                u32::from_le_bytes(bytes[cursor + 16..cursor + 20].try_into().expect("4 bytes"))
                    as usize;
            cursor += 20;
            if cursor + len > bytes.len() {
                return Err(SyncError::Protocol(
                    "truncated delta pack chunk payload".to_owned(),
                ));
            }
            chunks.push(DeltaChunk {
                hash: ChunkHash::from(hash_bytes),
                data: bytes[cursor..cursor + len].to_vec(),
            });
            cursor += len;
        }

        if cursor != bytes.len() {
            return Err(SyncError::Protocol(format!(
                "delta pack has {} unexpected trailing bytes",
                bytes.len() - cursor
            )));
        }

        Ok(Self { chunks })
    }
}

/// Telemetry returned by [`apply_delta`] and [`reconstruct_from_store`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconstructStats {
    pub total_bytes: u64,
    pub chunks_total: usize,
    pub chunks_from_pack: usize,
    pub chunks_from_cache: usize,
    pub bytes_from_pack: u64,
    pub bytes_from_cache: u64,
    pub verified_hash: ChunkHash,
}

/// Verify every incoming chunk in `pack`, persist it into `chunk_store`, and atomically
/// reconstruct `out_path` with bit-exact whole-file `XXH3-128` verification.
pub fn apply_delta(
    manifest: &FileManifest,
    pack: &DeltaPack,
    chunk_store: &mut ChunkStore,
    out_path: &Path,
) -> SyncResult<ReconstructStats> {
    let mut incoming_hashes = HashSet::with_capacity(pack.chunks.len());

    // First verify every incoming chunk before mutating the disk cache.
    for chunk in &pack.chunks {
        let actual = ChunkHash::from_bytes(&chunk.data);
        if actual != chunk.hash {
            return Err(SyncError::HashMismatch {
                context: "incoming delta chunk".to_owned(),
                expected: chunk.hash,
                actual,
            });
        }
    }

    for chunk in &pack.chunks {
        chunk_store.put(&chunk.hash, &chunk.data)?;
        incoming_hashes.insert(chunk.hash);
    }

    reconstruct_from_store(manifest, &incoming_hashes, chunk_store, out_path)
}

/// Atomically reconstruct `out_path` from chunks already persisted in `chunk_store`,
/// verifying every chunk hash and the final whole-file `XXH3-128` digest before rename.
pub(crate) fn reconstruct_from_store(
    manifest: &FileManifest,
    newly_received: &HashSet<ChunkHash>,
    chunk_store: &ChunkStore,
    out_path: &Path,
) -> SyncResult<ReconstructStats> {
    let parent = out_path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        fs::create_dir_all(dir)?;
    }

    let tmp_dir = parent.unwrap_or_else(|| Path::new("."));
    let seq = RECONSTRUCT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_stem = out_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("sync_target");
    let tmp_path = tmp_dir.join(format!(
        ".{file_stem}.albedo-sync.{}.{}.tmp",
        std::process::id(),
        seq
    ));

    let write_and_verify = (|| -> SyncResult<ReconstructStats> {
        let tmp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, tmp_file);
        let mut whole_hasher = Xxh3::new();

        let mut written_bytes = 0u64;
        let mut chunks_from_pack = 0usize;
        let mut chunks_from_cache = 0usize;
        let mut bytes_from_pack = 0u64;
        let mut bytes_from_cache = 0u64;

        for chunk_ref in &manifest.chunks {
            let chunk_bytes = chunk_store.get(&chunk_ref.hash)?;
            if chunk_bytes.len() != chunk_ref.len as usize {
                return Err(SyncError::FileSizeMismatch {
                    expected: u64::from(chunk_ref.len),
                    actual: chunk_bytes.len() as u64,
                });
            }
            writer.write_all(&chunk_bytes)?;
            whole_hasher.update(&chunk_bytes);

            let len_u64 = chunk_bytes.len() as u64;
            written_bytes += len_u64;
            if newly_received.contains(&chunk_ref.hash) {
                chunks_from_pack += 1;
                bytes_from_pack += len_u64;
            } else {
                chunks_from_cache += 1;
                bytes_from_cache += len_u64;
            }
        }

        let inner = writer
            .into_inner()
            .map_err(|err| SyncError::Io(err.into_error()))?;
        inner.sync_all()?;
        drop(inner);

        if written_bytes != manifest.total_bytes {
            return Err(SyncError::FileSizeMismatch {
                expected: manifest.total_bytes,
                actual: written_bytes,
            });
        }

        let verified_hash = ChunkHash::from_u128(whole_hasher.digest128());
        if verified_hash != manifest.file_hash {
            return Err(SyncError::HashMismatch {
                context: format!("reconstructed file {}", out_path.display()),
                expected: manifest.file_hash,
                actual: verified_hash,
            });
        }

        fs::rename(&tmp_path, out_path)?;

        Ok(ReconstructStats {
            total_bytes: written_bytes,
            chunks_total: manifest.chunks.len(),
            chunks_from_pack,
            chunks_from_cache,
            bytes_from_pack,
            bytes_from_cache,
            verified_hash,
        })
    })();

    if write_and_verify.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }

    write_and_verify
}
