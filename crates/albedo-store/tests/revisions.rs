use albedo_store::BlobHash;
use albedo_store::revision::{Checkpoints, Error};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

struct Temp(PathBuf);
impl Temp {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("albedo-rev-{}-{label}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn db(&self) -> Checkpoints {
        Checkpoints::open(&self.0, "city").unwrap()
    }
    fn store(&self) -> PathBuf {
        self.0
            .join("checkpoints-v1")
            .join(BlobHash::from_bytes(b"city").as_str())
    }
    fn blob(&self, bytes: &[u8]) -> PathBuf {
        let hash = BlobHash::from_bytes(bytes);
        self.store()
            .join("blobs")
            .join(&hash.as_str()[..2])
            .join(hash.as_str())
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn fork_changes_only_requested_resources_and_rejects_other_projects() {
    let dir = Temp::new("fork");
    let store = dir.db();
    let base = store
        .publish(
            "director",
            None,
            None,
            BTreeMap::from([
                ("mesh/car".into(), Some(store.stage(b"vertices").unwrap())),
                ("material/Paint".into(), Some(store.stage(b"red").unwrap())),
                (
                    "texture/gloss".into(),
                    Some(store.stage(b"pixels").unwrap()),
                ),
            ]),
        )
        .unwrap();
    let changed = store
        .publish(
            "alternate",
            None,
            Some(&base.root_hash),
            BTreeMap::from([(
                "material/Paint".into(),
                Some(store.stage(b"black").unwrap()),
            )]),
        )
        .unwrap();
    assert_eq!(base.blobs["mesh/car"], changed.blobs["mesh/car"]);
    assert_eq!(base.blobs["texture/gloss"], changed.blobs["texture/gloss"]);
    assert_ne!(
        base.blobs["material/Paint"],
        changed.blobs["material/Paint"]
    );
    let next = store
        .publish(
            "alternate",
            Some(&changed.root_hash),
            None,
            BTreeMap::from([("texture/gloss".into(), None)]),
        )
        .unwrap();
    assert!(!next.blobs.contains_key("texture/gloss"));
    assert_eq!(store.read("director").unwrap(), base);
    let other = Checkpoints::open(&dir.0, "other").unwrap();
    assert!(
        other
            .publish("alternate", None, Some(&base.root_hash), BTreeMap::new())
            .is_err()
    );
}

#[test]
fn simultaneous_writers_cannot_lose_edits() {
    let dir = Temp::new("race");
    let base = dir
        .db()
        .publish("main", None, None, BTreeMap::new())
        .unwrap();
    let writers: Vec<_> = (0..8u8)
        .map(|id| {
            let db = dir.db();
            let hash = base.root_hash.clone();
            thread::spawn(move || {
                db.publish(
                    "main",
                    Some(&hash),
                    None,
                    BTreeMap::from([("mesh/car".into(), Some(db.stage(&[id]).unwrap()))]),
                )
            })
        })
        .collect();
    let mut winners = Vec::new();
    for thread in writers {
        match thread.join().unwrap() {
            Ok(record) => winners.push(record),
            Err(Error::Conflict) => {}
            Err(err) => panic!("{err:?}"),
        }
    }
    assert_eq!(winners, vec![dir.db().read("main").unwrap()]);
}

#[test]
fn damaged_payload_metadata_and_head_are_rejected() {
    let dir = Temp::new("corrupt");
    let db = dir.db();
    let rec = db
        .publish(
            "main",
            None,
            None,
            BTreeMap::from([("mesh/car".into(), Some(db.stage(b"mesh").unwrap()))]),
        )
        .unwrap();
    fs::write(dir.blob(b"mesh"), b"oops").unwrap();
    assert!(db.read("main").is_err());
    assert!(db.stage(b"mesh").is_err());
    assert!(
        db.publish("main", Some(&rec.root_hash), None, BTreeMap::new())
            .is_err()
    );
    fs::write(dir.blob(b"mesh"), b"mesh").unwrap();
    let meta = dir
        .store()
        .join("commits")
        .join(format!("{}.json", rec.root_hash));
    let mut bad = rec.clone();
    bad.label = "wrong".into();
    fs::write(&meta, serde_json::to_vec(&bad).unwrap()).unwrap();
    assert!(db.read("main").is_err());
    fs::write(meta, serde_json::to_vec(&rec).unwrap()).unwrap();
    assert_eq!(db.read("main").unwrap(), rec);
    fs::write(
        dir.store()
            .join("refs")
            .join(BlobHash::from_bytes(b"main").as_str()),
        b"truncated",
    )
    .unwrap();
    assert!(db.read("main").is_err());
}

#[test]
fn kill_checkpoint_writer_mid_save_and_mid_edit() {
    let dir = Temp::new("kill");
    let db = dir.db();
    let rec = db
        .publish(
            "main",
            None,
            None,
            BTreeMap::from([(
                "blend/0".into(),
                Some(db.stage(b"last durable scene").unwrap()),
            )]),
        )
        .unwrap();
    for (key, bytes) in [("blend/0", "next scene"), ("mesh/car", "next mesh")] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_albedo-checkpoint"))
            .arg(&dir.0)
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        let input = child.stdin.as_mut().unwrap();
        writeln!(input,"{}",json!({"action":"commit","project":"city","branch":"main","expected":rec.root_hash,"edits":[[key,bytes.len()],["mesh/other",16]]})).unwrap();
        input.write_all(bytes.as_bytes()).unwrap();
        input.write_all(b"partial").unwrap();
        input.flush().unwrap();
        let staged = dir.blob(bytes.as_bytes());
        let deadline = Instant::now() + Duration::from_secs(10);
        while !staged.exists() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());
        assert!(staged.exists());
        let reopened = dir.db();
        let recovered = reopened.read("main").unwrap();
        assert_eq!(recovered, rec);
        assert_eq!(
            reopened.bytes(&recovered.blobs["blend/0"]).unwrap(),
            b"last durable scene"
        );
    }
}
