//! Immutable resource revisions in a private store under the project directory.
//!
//! A writer stages its objects before taking the branch lock, then checks the
//! expected head and publishes a single pointer last. Readers never need the
//! lock. Unpublished objects are harmless and retained. Do not run the legacy
//! collector on this nested store while workers may have staged objects.
//! This protocol assumes a trusted local filesystem with atomic rename.

use super::{
    AlbedoStore, BlobEntry, BlobHash, CommitRecord, StoreError, compute_commit_root_hash,
    unique_commit_blob_sizes,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("stale or missing branch head")]
    Conflict,
    #[error("invalid project, branch or resource name")]
    InvalidName,
    #[error("invalid checkpoint or cross-project reference")]
    InvalidRevision,
}

type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub struct Checkpoints {
    db: AlbedoStore,
    refs: PathBuf,
    project: String,
}

fn sync_dir(path: &Path) -> Result<()> {
    // Windows does not expose directory handles via File::open.
    #[cfg(unix)]
    File::open(path)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

fn name(value: &str) -> Result<()> {
    if value.is_empty() || value.len() > 4096 || value.contains('\0') {
        return Err(Error::InvalidName);
    }
    Ok(())
}

impl Checkpoints {
    /// Separate the branch heads and object pools of unrelated projects.
    pub fn open(root: &Path, project: &str) -> Result<Self> {
        name(project)?;
        let base = root.join("checkpoints-v1");
        let dir = base.join(BlobHash::from_bytes(project.as_bytes()).as_str());
        let db = AlbedoStore::open(&dir)?;
        let refs = dir.join("refs");
        fs::create_dir_all(&refs)?;
        for parent in [&dir, &base, root] {
            sync_dir(parent)?;
        }
        Ok(Self {
            db,
            refs,
            project: project.into(),
        })
    }

    fn pointer(&self, branch: &str) -> Result<PathBuf> {
        name(branch)?;
        Ok(self
            .refs
            .join(BlobHash::from_bytes(branch.as_bytes()).as_str()))
    }

    fn head(&self, branch: &str) -> Result<Option<BlobHash>> {
        match fs::read_to_string(self.pointer(branch)?) {
            Ok(bytes) => Ok(Some(BlobHash::from_hex(bytes)?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Verify the Merkle root, all referenced data and the manifest before use.
    fn verified(&self, id: &BlobHash) -> Result<CommitRecord> {
        let rec = self.db.get_commit(id)?;
        let root = compute_commit_root_hash(
            &rec.session,
            &rec.label,
            rec.parent_hash.as_ref(),
            &rec.manifest_hash,
            rec.manifest_size_bytes,
            &rec.blobs,
        );
        if &root != id || rec.root_hash != root || rec.session != self.project {
            return Err(Error::InvalidRevision);
        }
        let sizes =
            unique_commit_blob_sizes(&rec.manifest_hash, rec.manifest_size_bytes, &rec.blobs);
        if sizes.values().try_fold(0u64, |sum, n| sum.checked_add(*n)) != Some(rec.total_bytes)
            || self.db.blob_size(&rec.manifest_hash)? != rec.manifest_size_bytes
            || self.db.get_manifest(&rec)? != json!({"version": 1, "resources": rec.blobs})
        {
            return Err(Error::InvalidRevision);
        }
        for entry in rec.blobs.values() {
            self.bytes(entry)?;
        }
        Ok(rec)
    }

    pub fn read(&self, branch: &str) -> Result<CommitRecord> {
        let id = self.head(branch)?.ok_or(Error::Conflict)?;
        let rec = self.verified(&id)?;
        if rec.label != branch {
            return Err(Error::InvalidRevision);
        }
        Ok(rec)
    }

    pub fn bytes(&self, entry: &BlobEntry) -> Result<Vec<u8>> {
        let data = self.db.get_blob(&entry.hash)?;
        if data.len() as u64 != entry.size_bytes {
            return Err(Error::InvalidRevision);
        }
        Ok(data)
    }

    /// Stage one immutable resource. The caller can drop each payload immediately.
    pub fn stage(&self, data: &[u8]) -> Result<BlobEntry> {
        let hash = self.db.put_blob(data)?;
        let entry = BlobEntry {
            hash,
            size_bytes: data.len() as u64,
        };
        if self.bytes(&entry)? != data {
            return Err(Error::InvalidRevision);
        }
        Ok(entry)
    }

    /// Create with no expected head, or advance exactly the expected head.
    /// A fork names its source revision and creates a previously absent branch.
    /// A None edit removes an existing resource. All other entries carry forward.
    pub fn publish(
        &self,
        branch: &str,
        expected: Option<&BlobHash>,
        fork: Option<&BlobHash>,
        edits: BTreeMap<String, Option<BlobEntry>>,
    ) -> Result<CommitRecord> {
        let target = self.pointer(branch)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(target.with_extension("lock"))?;
        lock.lock()?;
        if self.head(branch)?.as_ref() != expected || (expected.is_some() && fork.is_some()) {
            return Err(Error::Conflict);
        }
        let parent = expected.or(fork);
        let mut entries = match parent {
            Some(id) => {
                let rec = self.verified(id)?;
                if expected.is_some() && rec.label != branch {
                    return Err(Error::InvalidRevision);
                }
                rec.blobs
            }
            None => BTreeMap::new(),
        };
        for (key, value) in edits {
            name(&key)?;
            if let Some(entry) = value {
                self.bytes(&entry)?;
                entries.insert(key, entry);
            } else {
                entries.remove(&key).ok_or(Error::InvalidRevision)?;
            }
        }
        let manifest = json!({"version": 1, "resources": entries});
        let record =
            self.db
                .commit_branch_entries(&self.project, branch, parent, &manifest, entries)?;
        // Recheck the record on disk, including the deduplicated case.
        let rec = self.verified(&record.root_hash)?;
        if rec.label != branch
            || rec.parent_hash.as_ref() != parent
            || self.db.get_manifest(&rec)? != manifest
        {
            return Err(Error::InvalidRevision);
        }
        let sizes =
            unique_commit_blob_sizes(&rec.manifest_hash, rec.manifest_size_bytes, &rec.blobs);
        let mut synced = std::collections::BTreeSet::new();
        for hash in sizes.keys() {
            if synced.insert(hash.shard_prefix()) {
                sync_dir(&self.db.blobs_dir.join(hash.shard_prefix()))?;
            }
        }
        sync_dir(&self.db.blobs_dir)?;
        sync_dir(&self.db.commits_dir)?;
        self.db
            .atomic_write(&target, rec.root_hash.as_str().as_bytes())?;
        sync_dir(&self.refs)?;
        Ok(rec)
    }
}
