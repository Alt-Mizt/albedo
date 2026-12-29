//! Local pipe bridge for the worker. One bounded JSON header, then raw objects.
//! A final newline authorises publication. EOF before that discards the edit.

use albedo_store::BlobHash;
use albedo_store::revision::Checkpoints;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Read {
        project: String,
        branch: String,
        known: BTreeSet<BlobHash>,
    },
    Commit {
        project: String,
        branch: String,
        expected: Option<BlobHash>,
        fork: Option<BlobHash>,
        edits: Vec<(String, Option<usize>)>,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(std::env::args_os().nth(1).ok_or("missing store path")?);
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut line = Vec::new();
    input.by_ref().take(8 << 20).read_until(b'\n', &mut line)?;
    if line.last() != Some(&b'\n') {
        return Err("missing or oversized header".into());
    }
    match serde_json::from_slice(&line)? {
        Request::Read {
            project,
            branch,
            mut known,
        } => {
            let db = Checkpoints::open(&root, &project)?;
            let rec = db.read(&branch)?;
            serde_json::to_writer(&mut output, &rec)?;
            output.write_all(b"\n")?;
            for entry in rec.blobs.values() {
                if known.insert(entry.hash.clone()) {
                    output.write_all(&db.bytes(entry)?)?;
                }
            }
        }
        Request::Commit {
            project,
            branch,
            expected,
            fork,
            edits,
        } => {
            let db = Checkpoints::open(&root, &project)?;
            let mut changes = BTreeMap::new();
            for (name, size) in edits {
                let entry = if let Some(len) = size {
                    if len > 64 << 20 {
                        return Err("split objects larger than 64 MiB into pages".into());
                    }
                    let mut payload = vec![0; len];
                    input.read_exact(&mut payload)?;
                    Some(db.stage(&payload)?)
                } else {
                    None
                };
                if changes.insert(name, entry).is_some() {
                    return Err("duplicate edit".into());
                }
            }
            let mut seal = [0u8];
            input.read_exact(&mut seal)?;
            if seal[0] != b'\n' {
                return Err("missing publication marker".into());
            }
            let rec = db.publish(&branch, expected.as_ref(), fork.as_ref(), changes)?;
            serde_json::to_writer(&mut output, &rec)?;
            output.write_all(b"\n")?;
        }
    }
    output.flush()?;
    Ok(())
}
