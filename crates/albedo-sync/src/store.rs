//! Content-addressed disk chunk cache (`<root>/<hex[0..2]>/<hex>.chk`).

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::{ChunkHash, SyncError, SyncResult};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Telemetry snapshot of the on-disk [`ChunkStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkStoreStats {
    pub chunk_count: usize,
    pub total_bytes: u64,
    pub shard_count: usize,
}

/// Summary returned by [`ChunkStore::gc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GcStats {
    pub kept_chunks: usize,
    pub evicted_chunks: usize,
    pub freed_bytes: u64,
}

/// Content-addressed disk cache storing verified chunks under `<root>/<hex[0..2]>/<hex>.chk`.
#[derive(Debug, Clone)]
pub struct ChunkStore {
    root: PathBuf,
    tmp_dir: PathBuf,
}

impl ChunkStore {
    /// Open or initialize a [`ChunkStore`] rooted at `root`.
    pub fn open(root: impl AsRef<Path>) -> SyncResult<Self> {
        let root = root.as_ref().to_path_buf();
        let tmp_dir = root.join(".tmp");
        fs::create_dir_all(&tmp_dir)?;
        Ok(Self { root, tmp_dir })
    }

    /// Return the root directory of the chunk cache.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolve the on-disk shard path `<root>/<hex[0..2]>/<hex>.chk` for `hash`.
    pub fn chunk_path(&self, hash: &ChunkHash) -> PathBuf {
        let hex = hash.to_hex();
        self.root.join(&hex[..2]).join(format!("{hex}.chk"))
    }

    /// Return `true` if `hash` is currently cached on disk.
    pub fn has(&self, hash: &ChunkHash) -> bool {
        self.chunk_path(hash).is_file()
    }

    /// A cache hit must still be readable and match the requested digest.
    /// Size-check first so a damaged file cannot trigger a large allocation.
    pub(crate) fn verified(&self, hash: &ChunkHash, size: usize) -> SyncResult<bool> {
        match fs::metadata(self.chunk_path(hash)) {
            Ok(meta) if meta.len() != size as u64 => return Ok(false),
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(err) => return Err(err.into()),
        }
        match self.get(hash) {
            Ok(data) => Ok(data.len() == size),
            Err(SyncError::ChunkNotFound(_) | SyncError::HashMismatch { .. }) => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// Return `true` if raw 16-byte hash `bytes` is currently cached on disk.
    pub fn has_raw(&self, bytes: &[u8; 16]) -> bool {
        self.has(&ChunkHash::from(*bytes))
    }

    /// Store `bytes` under `hash` using atomic write-and-rename after verifying its `XXH3-128` digest.
    ///
    /// Returns `Ok(true)` if the chunk was newly written, or `Ok(false)` if already cached.
    pub fn put(&mut self, hash: &ChunkHash, bytes: &[u8]) -> SyncResult<bool> {
        let actual = ChunkHash::from_bytes(bytes);
        if actual != *hash {
            return Err(SyncError::HashMismatch {
                context: "chunk store put".to_owned(),
                expected: *hash,
                actual,
            });
        }

        let target = self.chunk_path(hash);
        if self.verified(hash, bytes.len())? {
            return Ok(false);
        }

        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }

        let (tmp_path, mut file) = loop {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_path = self.tmp_dir.join(format!(
                "{}.{}.{}.tmp",
                hash.to_hex(),
                std::process::id(),
                seq
            ));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
            {
                Ok(file) => break (tmp_path, file),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err.into()),
            }
        };
        let write_result = file.write_all(bytes).and_then(|()| file.flush());
        drop(file);

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }

        if let Err(err) = fs::rename(&tmp_path, &target) {
            let _ = fs::remove_file(&tmp_path);
            if self.verified(hash, bytes.len())? {
                return Ok(false);
            }
            return Err(SyncError::Io(err));
        }

        Ok(true)
    }

    /// Compute the `XXH3-128` digest of `bytes`, persist the chunk, and return its [`ChunkHash`].
    pub fn put_bytes(&mut self, bytes: &[u8]) -> SyncResult<ChunkHash> {
        let hash = ChunkHash::from_bytes(bytes);
        self.put(&hash, bytes)?;
        Ok(hash)
    }

    /// Read a cached chunk and verify its `XXH3-128` integrity before returning the bytes.
    pub fn get(&self, hash: &ChunkHash) -> SyncResult<Vec<u8>> {
        let target = self.chunk_path(hash);
        let bytes = match fs::read(&target) {
            Ok(data) => data,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(SyncError::ChunkNotFound(*hash));
            }
            Err(err) => return Err(SyncError::Io(err)),
        };

        let actual = ChunkHash::from_bytes(&bytes);
        if actual != *hash {
            return Err(SyncError::HashMismatch {
                context: format!("cached chunk {}", target.display()),
                expected: *hash,
                actual,
            });
        }

        Ok(bytes)
    }

    /// List every valid 16-byte chunk hash currently persisted in the store.
    pub fn list_hashes(&self) -> SyncResult<HashSet<[u8; 16]>> {
        let mut hashes = HashSet::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if !file_type.is_dir() {
                continue;
            }
            let dir_name = entry.file_name();
            let Some(dir_str) = dir_name.to_str() else {
                continue;
            };
            if dir_str.len() != 2 || !dir_str.bytes().all(|b| b.is_ascii_hexdigit()) {
                continue;
            }
            for chunk_entry in fs::read_dir(entry.path())? {
                let chunk_entry = chunk_entry?;
                if !chunk_entry.file_type()?.is_file() {
                    continue;
                }
                let fname = chunk_entry.file_name();
                let Some(fname_str) = fname.to_str() else {
                    continue;
                };
                if let Some(stem) = fname_str.strip_suffix(".chk")
                    && let Ok(hash) = ChunkHash::from_hex(stem)
                {
                    hashes.insert(hash.into_bytes());
                }
            }
        }
        Ok(hashes)
    }

    /// Collect chunk count, byte footprint, and active shard directory count.
    pub fn stats(&self) -> SyncResult<ChunkStoreStats> {
        let mut chunk_count = 0usize;
        let mut total_bytes = 0u64;
        let mut shard_count = 0usize;

        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let dir_name = entry.file_name();
            let Some(dir_str) = dir_name.to_str() else {
                continue;
            };
            if dir_str.len() != 2 || !dir_str.bytes().all(|b| b.is_ascii_hexdigit()) {
                continue;
            }
            let mut shard_has_chunks = false;
            for chunk_entry in fs::read_dir(entry.path())? {
                let chunk_entry = chunk_entry?;
                if !chunk_entry.file_type()?.is_file() {
                    continue;
                }
                let fname = chunk_entry.file_name();
                let Some(fname_str) = fname.to_str() else {
                    continue;
                };
                if fname_str.ends_with(".chk") {
                    shard_has_chunks = true;
                    chunk_count += 1;
                    total_bytes += chunk_entry.metadata()?.len();
                }
            }
            if shard_has_chunks {
                shard_count += 1;
            }
        }

        Ok(ChunkStoreStats {
            chunk_count,
            total_bytes,
            shard_count,
        })
    }

    /// Garbage-collect cached chunks not present in `keep`, and remove stale `.tmp` files.
    pub fn gc(&mut self, keep: &HashSet<[u8; 16]>) -> SyncResult<GcStats> {
        let mut kept_chunks = 0usize;
        let mut evicted_chunks = 0usize;
        let mut freed_bytes = 0u64;

        if self.tmp_dir.is_dir() {
            for tmp_entry in fs::read_dir(&self.tmp_dir)? {
                let tmp_entry = tmp_entry?;
                if tmp_entry.file_type()?.is_file() {
                    let _ = fs::remove_file(tmp_entry.path());
                }
            }
        }

        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let dir_name = entry.file_name();
            let Some(dir_str) = dir_name.to_str() else {
                continue;
            };
            if dir_str.len() != 2 || !dir_str.bytes().all(|b| b.is_ascii_hexdigit()) {
                continue;
            }
            let shard_path = entry.path();
            let mut remaining_in_shard = 0usize;
            for chunk_entry in fs::read_dir(&shard_path)? {
                let chunk_entry = chunk_entry?;
                if !chunk_entry.file_type()?.is_file() {
                    continue;
                }
                let fname = chunk_entry.file_name();
                let Some(fname_str) = fname.to_str() else {
                    continue;
                };
                let Some(stem) = fname_str.strip_suffix(".chk") else {
                    continue;
                };
                let Ok(hash) = ChunkHash::from_hex(stem) else {
                    continue;
                };
                if keep.contains(hash.as_bytes()) {
                    kept_chunks += 1;
                    remaining_in_shard += 1;
                } else {
                    let len = chunk_entry.metadata()?.len();
                    fs::remove_file(chunk_entry.path())?;
                    evicted_chunks += 1;
                    freed_bytes += len;
                }
            }
            if remaining_in_shard == 0 {
                let _ = fs::remove_dir(&shard_path);
            }
        }

        Ok(GcStats {
            kept_chunks,
            evicted_chunks,
            freed_bytes,
        })
    }
}
