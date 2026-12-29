//! Content-addressed `XXH3-128` Merkle blob and scene-branch DAG store for Albedo.

pub mod revision;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use xxhash_rust::xxh3::xxh3_128;

const COMMIT_DOMAIN_TAG: &[u8] = b"albedo.merkle.commit.v1\0";
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Errors returned by [`AlbedoStore`].
#[derive(Debug, Error)]
pub enum StoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid XXH3-128 hex hash: {0}")]
    InvalidHash(String),
    #[error("blob not found: {0}")]
    BlobNotFound(BlobHash),
    #[error("commit not found: {0}")]
    CommitNotFound(BlobHash),
    #[error("blob integrity check failed for {expected}: computed {actual}")]
    CorruptedBlob {
        expected: BlobHash,
        actual: BlobHash,
    },
}

/// Lowercase 32-hex-character `XXH3-128` content address.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct BlobHash(String);

impl BlobHash {
    /// Compute the `XXH3-128` digest of `data`.
    pub fn from_bytes(data: &[u8]) -> Self {
        let digest = xxh3_128(data);
        Self(format!("{digest:032x}"))
    }

    /// Parse and validate a 32-character hexadecimal `XXH3-128` string.
    pub fn from_hex(hex: impl AsRef<str>) -> Result<Self, StoreError> {
        let raw = hex.as_ref().trim();
        if raw.len() != 32 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(StoreError::InvalidHash(raw.to_owned()));
        }
        Ok(Self(raw.to_ascii_lowercase()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Two-character directory shard prefix.
    fn shard_prefix(&self) -> &str {
        &self.0[..2]
    }
}

impl TryFrom<String> for BlobHash {
    type Error = StoreError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::from_hex(value)
    }
}

impl From<BlobHash> for String {
    fn from(value: BlobHash) -> Self {
        value.0
    }
}

impl fmt::Display for BlobHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Content-addressed blob pointer recorded inside a [`CommitRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobEntry {
    pub hash: BlobHash,
    pub size_bytes: u64,
}

/// Immutable Merkle scene-branch commit persisted in the store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitRecord {
    pub root_hash: BlobHash,
    pub session: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_hash: Option<BlobHash>,
    pub manifest_hash: BlobHash,
    pub manifest_size_bytes: u64,
    pub blobs: BTreeMap<String, BlobEntry>,
    pub total_bytes: u64,
    pub created_at_ms: u64,
}

/// Before/after blob hashes for a changed named blob in a [`BranchDiff`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobChange {
    pub from: BlobEntry,
    pub to: BlobEntry,
}

/// Exact structural and byte-transfer diff between two commits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchDiff {
    pub from_commit: BlobHash,
    pub to_commit: BlobHash,
    pub manifest_changed: bool,
    pub added: BTreeMap<String, BlobEntry>,
    pub removed: BTreeMap<String, BlobEntry>,
    pub changed: BTreeMap<String, BlobChange>,
    pub unchanged_count: usize,
    /// Unique blob bytes required to sync `to_commit` when `from_commit` is already cached.
    pub delta_bytes: u64,
    /// Total unique blob bytes represented by `to_commit`.
    pub total_bytes: u64,
    /// Percentage of `total_bytes` avoided via content-addressed deduplication.
    pub savings_pct: f64,
}

/// Summary returned by [`AlbedoStore::evict_unreferenced_blobs`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GcReport {
    pub kept_blobs: usize,
    pub evicted_blobs: usize,
    pub freed_bytes: u64,
}

/// Lightweight summary of current on-disk store contents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreStats {
    pub commits: usize,
    pub blobs: usize,
    pub total_blob_bytes: u64,
}

/// Content-addressed `XXH3-128` blob and Merkle branch store.
#[derive(Debug, Clone)]
pub struct AlbedoStore {
    root_dir: PathBuf,
    blobs_dir: PathBuf,
    commits_dir: PathBuf,
    tmp_dir: PathBuf,
}

impl AlbedoStore {
    /// Open or initialize a content-addressed store at `root_dir`.
    pub fn open(root_dir: impl AsRef<Path>) -> Result<Self, StoreError> {
        let root_dir = root_dir.as_ref().to_path_buf();
        let blobs_dir = root_dir.join("blobs");
        let commits_dir = root_dir.join("commits");
        let tmp_dir = root_dir.join("tmp");

        fs::create_dir_all(&blobs_dir)?;
        fs::create_dir_all(&commits_dir)?;
        fs::create_dir_all(&tmp_dir)?;

        Ok(Self {
            root_dir,
            blobs_dir,
            commits_dir,
            tmp_dir,
        })
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    fn blob_path(&self, hash: &BlobHash) -> PathBuf {
        self.blobs_dir.join(hash.shard_prefix()).join(hash.as_str())
    }

    fn commit_path(&self, root_hash: &BlobHash) -> PathBuf {
        self.commits_dir
            .join(format!("{}.json", root_hash.as_str()))
    }

    fn atomic_write(&self, target: &Path, data: &[u8]) -> Result<(), StoreError> {
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }

        // An interrupted writer can leave an orphan after its PID is recycled.
        // Never unlink a temporary file unless this writer created it.
        let pid = std::process::id();
        let (tmp_path, mut file) = loop {
            let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let tmp_path = self.tmp_dir.join(format!("{pid}-{seq}.tmp"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
            {
                Ok(file) => break (tmp_path, file),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        };

        let write_result = (|| -> Result<(), StoreError> {
            file.write_all(data)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&tmp_path, target)?;
            Ok(())
        })();

        if write_result.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        write_result
    }

    /// Store `data` by its `XXH3-128` digest using atomic write-rename with deduplication.
    pub fn put_blob(&self, data: &[u8]) -> Result<BlobHash, StoreError> {
        let hash = BlobHash::from_bytes(data);
        let path = self.blob_path(&hash);
        if path.exists() {
            return Ok(hash);
        }
        self.atomic_write(&path, data)?;
        Ok(hash)
    }

    /// Retrieve a blob by hash and verify its `XXH3-128` integrity digest.
    pub fn get_blob(&self, hash: &BlobHash) -> Result<Vec<u8>, StoreError> {
        let path = self.blob_path(hash);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(StoreError::BlobNotFound(hash.clone()));
            }
            Err(err) => return Err(StoreError::Io(err)),
        };

        let actual = BlobHash::from_bytes(&bytes);
        if actual != *hash {
            return Err(StoreError::CorruptedBlob {
                expected: hash.clone(),
                actual,
            });
        }
        Ok(bytes)
    }

    /// Return whether `hash` exists on disk.
    pub fn has_blob(&self, hash: &BlobHash) -> bool {
        self.blob_path(hash).exists()
    }

    /// Return the on-disk byte length of an existing blob.
    pub fn blob_size(&self, hash: &BlobHash) -> Result<u64, StoreError> {
        let path = self.blob_path(hash);
        match fs::metadata(&path) {
            Ok(meta) => Ok(meta.len()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                Err(StoreError::BlobNotFound(hash.clone()))
            }
            Err(err) => Err(StoreError::Io(err)),
        }
    }

    /// Persist a scene-branch commit with a deterministic `XXH3-128` Merkle root hash.
    ///
    /// Canonicalizes `manifest_json` (recursive sorted object keys) and deduplicates
    /// all blob payloads before computing `root_hash`.
    pub fn commit_branch(
        &self,
        session: &str,
        label: &str,
        parent_hash: Option<&BlobHash>,
        manifest_json: &Value,
        blobs: &BTreeMap<String, Vec<u8>>,
    ) -> Result<CommitRecord, StoreError> {
        let mut blob_entries = BTreeMap::new();
        for (name, bytes) in blobs {
            let hash = self.put_blob(bytes)?;
            blob_entries.insert(
                name.clone(),
                BlobEntry {
                    hash,
                    size_bytes: bytes.len() as u64,
                },
            );
        }
        self.commit_branch_entries(session, label, parent_hash, manifest_json, blob_entries)
    }

    /// Persist a scene-branch commit referencing blobs already stored via [`Self::put_blob`].
    pub fn commit_branch_entries(
        &self,
        session: &str,
        label: &str,
        parent_hash: Option<&BlobHash>,
        manifest_json: &Value,
        blobs: BTreeMap<String, BlobEntry>,
    ) -> Result<CommitRecord, StoreError> {
        let canonical_manifest = canonicalize_json(manifest_json);
        let manifest_bytes = serde_json::to_vec(&canonical_manifest)?;
        let manifest_hash = self.put_blob(&manifest_bytes)?;
        let manifest_size_bytes = manifest_bytes.len() as u64;

        let root_hash = compute_commit_root_hash(
            session,
            label,
            parent_hash,
            &manifest_hash,
            manifest_size_bytes,
            &blobs,
        );

        let commit_path = self.commit_path(&root_hash);
        if commit_path.exists() {
            return self.get_commit(&root_hash);
        }

        let unique_sizes = unique_commit_blob_sizes(&manifest_hash, manifest_size_bytes, &blobs);
        let total_bytes: u64 = unique_sizes.values().copied().sum();

        let record = CommitRecord {
            root_hash: root_hash.clone(),
            session: session.to_owned(),
            label: label.to_owned(),
            parent_hash: parent_hash.cloned(),
            manifest_hash,
            manifest_size_bytes,
            blobs,
            total_bytes,
            created_at_ms: now_epoch_ms(),
        };

        let encoded = serde_json::to_vec_pretty(&record)?;
        self.atomic_write(&commit_path, &encoded)?;
        Ok(record)
    }

    /// Load a persisted [`CommitRecord`] by its `root_hash`.
    pub fn get_commit(&self, root_hash: &BlobHash) -> Result<CommitRecord, StoreError> {
        let path = self.commit_path(root_hash);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(StoreError::CommitNotFound(root_hash.clone()));
            }
            Err(err) => return Err(StoreError::Io(err)),
        };
        Ok(serde_json::from_slice(&bytes)?)
    }

    /// Read and parse the canonical manifest JSON referenced by a commit.
    pub fn get_manifest(&self, commit: &CommitRecord) -> Result<Value, StoreError> {
        let raw = self.get_blob(&commit.manifest_hash)?;
        Ok(serde_json::from_slice(&raw)?)
    }

    /// Delete a commit metadata record (blobs are reclaimed later by [`Self::evict_unreferenced_blobs`]).
    pub fn delete_commit(&self, root_hash: &BlobHash) -> Result<bool, StoreError> {
        let path = self.commit_path(root_hash);
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(StoreError::Io(err)),
        }
    }

    /// List commits, optionally filtered to a single session, ordered by creation time.
    pub fn list_commits(&self, session: Option<&str>) -> Result<Vec<CommitRecord>, StoreError> {
        let mut commits = Vec::new();
        for entry in fs::read_dir(&self.commits_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let bytes = fs::read(&path)?;
            let record: CommitRecord = serde_json::from_slice(&bytes)?;
            if let Some(target_session) = session
                && record.session != target_session
            {
                continue;
            }
            commits.push(record);
        }
        commits.sort_by(|a, b| {
            a.created_at_ms
                .cmp(&b.created_at_ms)
                .then_with(|| a.root_hash.cmp(&b.root_hash))
        });
        Ok(commits)
    }

    /// Compute the exact structural diff and unique delta-transfer byte cost from `a` to `b`.
    pub fn diff_commits(&self, a: &BlobHash, b: &BlobHash) -> Result<BranchDiff, StoreError> {
        let from = self.get_commit(a)?;
        let to = self.get_commit(b)?;

        let mut added = BTreeMap::new();
        let mut removed = BTreeMap::new();
        let mut changed = BTreeMap::new();
        let mut unchanged_count = 0usize;

        for (name, to_entry) in &to.blobs {
            match from.blobs.get(name) {
                None => {
                    added.insert(name.clone(), to_entry.clone());
                }
                Some(from_entry) if from_entry.hash != to_entry.hash => {
                    changed.insert(
                        name.clone(),
                        BlobChange {
                            from: from_entry.clone(),
                            to: to_entry.clone(),
                        },
                    );
                }
                Some(_) => {
                    unchanged_count += 1;
                }
            }
        }

        for (name, from_entry) in &from.blobs {
            if !to.blobs.contains_key(name) {
                removed.insert(name.clone(), from_entry.clone());
            }
        }

        let from_hashes =
            unique_commit_blob_sizes(&from.manifest_hash, from.manifest_size_bytes, &from.blobs);
        let to_hashes =
            unique_commit_blob_sizes(&to.manifest_hash, to.manifest_size_bytes, &to.blobs);

        let total_bytes: u64 = to_hashes.values().copied().sum();
        let delta_bytes: u64 = to_hashes
            .iter()
            .filter(|(hash, _)| !from_hashes.contains_key(*hash))
            .map(|(_, size)| *size)
            .sum();

        let savings_pct = if total_bytes > 0 {
            (1.0 - (delta_bytes as f64 / total_bytes as f64)) * 100.0
        } else {
            0.0
        };

        Ok(BranchDiff {
            from_commit: from.root_hash,
            to_commit: to.root_hash,
            manifest_changed: from.manifest_hash != to.manifest_hash,
            added,
            removed,
            changed,
            unchanged_count,
            delta_bytes,
            total_bytes,
            savings_pct,
        })
    }

    /// Mark-and-sweep garbage collection removing blobs unreferenced by any commit.
    pub fn evict_unreferenced_blobs(&self) -> Result<GcReport, StoreError> {
        let commits = self.list_commits(None)?;
        let mut referenced = BTreeSet::new();
        for commit in &commits {
            referenced.insert(commit.manifest_hash.clone());
            for entry in commit.blobs.values() {
                referenced.insert(entry.hash.clone());
            }
        }

        let mut kept_blobs = 0usize;
        let mut evicted_blobs = 0usize;
        let mut freed_bytes = 0u64;

        for shard_entry in fs::read_dir(&self.blobs_dir)? {
            let shard_entry = shard_entry?;
            let shard_path = shard_entry.path();
            if !shard_path.is_dir() {
                continue;
            }
            for blob_entry in fs::read_dir(&shard_path)? {
                let blob_entry = blob_entry?;
                let blob_path = blob_entry.path();
                if !blob_path.is_file() {
                    continue;
                }
                let Some(name) = blob_path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let hash = match BlobHash::from_hex(name) {
                    Ok(h) => h,
                    Err(_) => continue,
                };
                if referenced.contains(&hash) {
                    kept_blobs += 1;
                } else {
                    let size = blob_entry.metadata()?.len();
                    fs::remove_file(&blob_path)?;
                    evicted_blobs += 1;
                    freed_bytes = freed_bytes.saturating_add(size);
                }
            }
        }

        Ok(GcReport {
            kept_blobs,
            evicted_blobs,
            freed_bytes,
        })
    }

    /// Return current commit and blob counts on disk.
    pub fn stats(&self) -> Result<StoreStats, StoreError> {
        let commits = self.list_commits(None)?.len();
        let mut blobs = 0usize;
        let mut total_blob_bytes = 0u64;

        for shard_entry in fs::read_dir(&self.blobs_dir)? {
            let shard_entry = shard_entry?;
            let shard_path = shard_entry.path();
            if !shard_path.is_dir() {
                continue;
            }
            for blob_entry in fs::read_dir(&shard_path)? {
                let blob_entry = blob_entry?;
                if blob_entry.path().is_file() {
                    blobs += 1;
                    total_blob_bytes =
                        total_blob_bytes.saturating_add(blob_entry.metadata()?.len());
                }
            }
        }

        Ok(StoreStats {
            commits,
            blobs,
            total_blob_bytes,
        })
    }
}

fn unique_commit_blob_sizes(
    manifest_hash: &BlobHash,
    manifest_size_bytes: u64,
    blobs: &BTreeMap<String, BlobEntry>,
) -> BTreeMap<BlobHash, u64> {
    let mut map = BTreeMap::new();
    map.insert(manifest_hash.clone(), manifest_size_bytes);
    for entry in blobs.values() {
        map.entry(entry.hash.clone()).or_insert(entry.size_bytes);
    }
    map
}

fn compute_commit_root_hash(
    session: &str,
    label: &str,
    parent_hash: Option<&BlobHash>,
    manifest_hash: &BlobHash,
    manifest_size_bytes: u64,
    blobs: &BTreeMap<String, BlobEntry>,
) -> BlobHash {
    let mut buf = Vec::with_capacity(256 + blobs.len() * 64);
    buf.extend_from_slice(COMMIT_DOMAIN_TAG);
    push_len_prefixed(&mut buf, session.as_bytes());
    push_len_prefixed(&mut buf, label.as_bytes());
    match parent_hash {
        Some(parent) => {
            buf.push(1);
            push_len_prefixed(&mut buf, parent.as_str().as_bytes());
        }
        None => buf.push(0),
    }
    push_len_prefixed(&mut buf, manifest_hash.as_str().as_bytes());
    buf.extend_from_slice(&manifest_size_bytes.to_le_bytes());
    buf.extend_from_slice(&(blobs.len() as u64).to_le_bytes());

    for (name, entry) in blobs {
        push_len_prefixed(&mut buf, name.as_bytes());
        push_len_prefixed(&mut buf, entry.hash.as_str().as_bytes());
        buf.extend_from_slice(&entry.size_bytes.to_le_bytes());
    }

    BlobHash::from_bytes(&buf)
}

fn push_len_prefixed(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut sorted: Vec<(&String, &Value)> = map.iter().collect();
            sorted.sort_by_key(|(a, _)| *a);
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in sorted {
                out.insert(k.clone(), canonicalize_json(v));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::json;

    use super::*;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(prefix: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "albedo-store-test-{prefix}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create test dir");
            Self(dir)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn blob_deduplication_and_integrity_check() {
        let dir = TestDir::new("dedup");
        let store = AlbedoStore::open(&dir.0).expect("open");

        let payload = vec![42u8; 4096];
        let h1 = store.put_blob(&payload).expect("put 1");
        let h2 = store.put_blob(&payload).expect("put 2");
        assert_eq!(h1, h2);
        assert_eq!(store.get_blob(&h1).expect("get"), payload);
        assert_eq!(store.stats().expect("stats").blobs, 1);

        // Corrupt on-disk blob and verify read catches it.
        let corrupted_path = dir
            .0
            .join("blobs")
            .join(&h1.as_str()[..2])
            .join(h1.as_str());
        fs::write(&corrupted_path, b"corrupted").expect("corrupt");
        let err = store.get_blob(&h1).expect_err("must detect corruption");
        assert!(matches!(err, StoreError::CorruptedBlob { .. }));
    }

    #[test]
    fn commit_root_hash_is_deterministic_across_json_key_orders() {
        let dir1 = TestDir::new("det1");
        let dir2 = TestDir::new("det2");
        let store1 = AlbedoStore::open(&dir1.0).expect("open 1");
        let store2 = AlbedoStore::open(&dir2.0).expect("open 2");

        let mut blobs = BTreeMap::new();
        blobs.insert("mesh/tiger.bin".into(), vec![1, 2, 3, 4, 5]);
        blobs.insert("lights/rig.bin".into(), vec![9, 8, 7]);

        let manifest_a: Value =
            serde_json::from_str(r#"{"z": 1, "a": {"second": true, "first": [1, 2]}, "m": "ok"}"#)
                .expect("json a");
        let manifest_b: Value =
            serde_json::from_str(r#"{"m": "ok", "a": {"first": [1, 2], "second": true}, "z": 1}"#)
                .expect("json b");

        let c1 = store1
            .commit_branch("s1", "base", None, &manifest_a, &blobs)
            .expect("commit 1");
        let c2 = store2
            .commit_branch("s1", "base", None, &manifest_b, &blobs)
            .expect("commit 2");

        assert_eq!(c1.manifest_hash, c2.manifest_hash);
        assert_eq!(c1.root_hash, c2.root_hash);
    }

    #[test]
    fn diff_commits_computes_exact_delta_and_savings() {
        let dir = TestDir::new("diff");
        let store = AlbedoStore::open(&dir.0).expect("open");

        let heavy_mesh = vec![7u8; 100_000];
        let small_tex = vec![3u8; 1_000];
        let light_v1 = b"key=100".to_vec();
        let light_v2 = b"key=140,rim=40".to_vec();
        let extra_mask = vec![9u8; 2_500];

        let mut blobs_v1 = BTreeMap::new();
        blobs_v1.insert("mesh/body".into(), heavy_mesh.clone());
        blobs_v1.insert("tex/fur".into(), small_tex);
        blobs_v1.insert("lights/rig".into(), light_v1);

        let c1 = store
            .commit_branch("s1", "v1", None, &json!({"step": 1}), &blobs_v1)
            .expect("c1");

        let mut blobs_v2 = BTreeMap::new();
        // Same heavy mesh unchanged (0 delta bytes).
        blobs_v2.insert("mesh/body".into(), heavy_mesh);
        // Changed light rig.
        blobs_v2.insert("lights/rig".into(), light_v2.clone());
        // Added mask; removed tex/fur.
        blobs_v2.insert("mask/roi".into(), extra_mask.clone());

        let c2 = store
            .commit_branch(
                "s1",
                "v2",
                Some(&c1.root_hash),
                &json!({"step": 2}),
                &blobs_v2,
            )
            .expect("c2");

        let diff = store
            .diff_commits(&c1.root_hash, &c2.root_hash)
            .expect("diff");
        assert!(diff.manifest_changed);
        assert_eq!(diff.unchanged_count, 1);
        assert!(diff.added.contains_key("mask/roi"));
        assert!(diff.removed.contains_key("tex/fur"));
        assert!(diff.changed.contains_key("lights/rig"));

        let expected_delta =
            c2.manifest_size_bytes + light_v2.len() as u64 + extra_mask.len() as u64;
        assert_eq!(diff.delta_bytes, expected_delta);
        assert_eq!(diff.total_bytes, c2.total_bytes);
        assert!(diff.savings_pct > 95.0, "savings was {}", diff.savings_pct);
    }

    #[test]
    fn atomic_persistence_reopen_and_gc() {
        let dir = TestDir::new("gc");
        let (keep_root, drop_root, orphan_hash, drop_blob_hash) = {
            let store = AlbedoStore::open(&dir.0).expect("open");

            let orphan = store
                .put_blob(b"unreferenced-orphan-payload")
                .expect("orphan");

            let mut keep_blobs = BTreeMap::new();
            keep_blobs.insert("shared".into(), b"shared-bytes".to_vec());
            let keep = store
                .commit_branch("s1", "keep", None, &json!({"keep": true}), &keep_blobs)
                .expect("keep");

            let mut drop_blobs = BTreeMap::new();
            drop_blobs.insert("shared".into(), b"shared-bytes".to_vec());
            drop_blobs.insert("temp".into(), b"ephemeral-temp-data".to_vec());
            let drop_commit = store
                .commit_branch("s2", "drop", None, &json!({"drop": true}), &drop_blobs)
                .expect("drop");

            // Ensure no leftover temporary files remain after atomic writes.
            let tmp_count = fs::read_dir(dir.0.join("tmp")).expect("tmp dir").count();
            assert_eq!(tmp_count, 0);

            (
                keep.root_hash,
                drop_commit.root_hash,
                orphan,
                drop_commit.blobs["temp"].hash.clone(),
            )
        };

        // Re-open store from disk and verify full persistence.
        let store = AlbedoStore::open(&dir.0).expect("reopen");
        assert_eq!(store.list_commits(Some("s1")).expect("list s1").len(), 1);
        assert_eq!(store.list_commits(Some("s2")).expect("list s2").len(), 1);
        assert_eq!(store.list_commits(None).expect("list all").len(), 2);

        // Delete s2 commit and run GC.
        assert!(store.delete_commit(&drop_root).expect("delete commit"));
        let report = store.evict_unreferenced_blobs().expect("gc");
        // Evicted: orphan + drop_commit's manifest + drop_commit's temp blob = 3 blobs.
        assert_eq!(report.evicted_blobs, 3);
        // Kept: keep's manifest + shared blob = 2 blobs.
        assert_eq!(report.kept_blobs, 2);
        assert!(report.freed_bytes > 0);

        assert!(!store.has_blob(&orphan_hash));
        assert!(!store.has_blob(&drop_blob_hash));

        // Kept commit and manifest remain fully readable.
        let kept = store.get_commit(&keep_root).expect("kept commit");
        assert_eq!(
            store.get_manifest(&kept).expect("manifest"),
            json!({"keep": true})
        );
    }
}
