//! Opt-in fixed-work Cycles sample subsets. Each connection leases one range.
//! Use trusted local peers or a private tunnel. XXH3 checks integrity only.
//! A node admits one render at a time. It never accepts a path or a command
//! from the coordinator. Only packed scenes approved by the operator may run.

use std::collections::{HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use xxhash_rust::xxh3::Xxh3;

use crate::delta::reconstruct_from_store;
use crate::transport::MAX_FRAME_BYTES;
use crate::{
    ChunkHash, ChunkStore, FastCdcChunker, FileManifest, IndexedFile, SyncError, SyncResult,
};

const MAX_SCENE: u64 = 2 << 30;
const TIMEOUT: Duration = Duration::from_secs(600);
const MAX_NODES: usize = 16;

fn invalid(msg: impl Into<String>) -> SyncError {
    SyncError::Protocol(msg.into())
}

fn put<T: Serialize>(s: &mut TcpStream, value: &T) -> SyncResult<()> {
    let b = serde_json::to_vec(value)?;
    if b.len() > MAX_FRAME_BYTES {
        return Err(invalid("oversized burst header"));
    }
    s.write_all(&(b.len() as u32).to_be_bytes())?;
    s.write_all(&b)?;
    Ok(())
}

fn get<T: DeserializeOwned>(s: &mut TcpStream) -> SyncResult<T> {
    let mut len = [0; 4];
    s.read_exact(&mut len)?;
    let n = u32::from_be_bytes(len) as usize;
    if n > MAX_FRAME_BYTES {
        return Err(invalid("oversized burst header"));
    }
    let mut b = vec![0; n];
    s.read_exact(&mut b)?;
    Ok(serde_json::from_slice(&b)?)
}

fn setup(s: &TcpStream) -> SyncResult<()> {
    s.set_read_timeout(Some(TIMEOUT + Duration::from_secs(30)))?;
    s.set_write_timeout(Some(Duration::from_secs(30)))?;
    s.set_nodelay(true)?;
    Ok(())
}

// Socket timeouts alone can be extended indefinitely by slow partial transfers.
fn bounded<T>(
    s: &mut TcpStream,
    limit: Duration,
    operation: impl FnOnce(&mut TcpStream) -> SyncResult<T>,
) -> SyncResult<T> {
    let abort = s.try_clone()?;
    thread::scope(|scope| {
        let (done, wait) = std::sync::mpsc::channel::<()>();
        thread::Builder::new().spawn_scoped(scope, move || {
            if matches!(
                wait.recv_timeout(limit),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ) {
                let _ = abort.shutdown(Shutdown::Both);
            }
        })?;
        let result = operation(s);
        drop(done);
        result
    })
}

fn digest(path: &Path) -> SyncResult<ChunkHash> {
    let mut file = File::open(path)?;
    let mut hash = Xxh3::new();
    let mut buf = vec![0; 128 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(ChunkHash::from_u128(hash.digest128()));
        }
        hash.update(&buf[..n]);
    }
}

fn hash_ocio(dir: &Path) -> SyncResult<ChunkHash> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        let item = entry?;
        let kind = item.file_type()?;
        let hash = if kind.is_dir() {
            hash_ocio(&item.path())?
        } else if kind.is_file() {
            digest(&item.path())?
        } else {
            return Err(invalid("OCIO directory must be self-contained"));
        };
        entries.push((item.file_name(), kind.is_dir(), hash));
    }
    entries.sort();
    Ok(ChunkHash::from_bytes(&serde_json::to_vec(&entries)?))
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Engine {
    pub blender: ChunkHash,
    pub worker: ChunkHash,
    pub ocio: ChunkHash,
}

impl Engine {
    pub fn read(blender: &Path, worker: &Path, ocio: &Path) -> SyncResult<Self> {
        if !ocio.is_file() || ocio.file_name().and_then(|v| v.to_str()) != Some("config.ocio") {
            return Err(invalid("expected path to config.ocio"));
        }
        Ok(Self {
            blender: digest(blender)?,
            worker: digest(worker)?,
            ocio: hash_ocio(
                ocio.canonicalize()?
                    .parent()
                    .ok_or_else(|| invalid("OCIO directory missing"))?,
            )?,
        })
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub seed: u32,
    pub frame: i32,
}

impl Frame {
    fn validate(self) -> SyncResult<()> {
        if !(4..=65536).contains(&self.width)
            || !(4..=65536).contains(&self.height)
            || self.width.saturating_mul(self.height) > 16_777_216
            || !(1..=(1 << 24)).contains(&self.samples)
            || self.seed > i32::MAX as u32
            || !(-1_048_574..=1_048_574).contains(&self.frame)
        {
            return Err(invalid(
                "unsupported frame dimensions, number, seed or sample count",
            ));
        }
        Ok(())
    }

    fn bytes(self) -> usize {
        (self.width * self.height) as usize * 12
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
struct Lease {
    scene: ChunkHash,
    engine: Engine,
    frame: Frame,
    offset: u32,
    length: u32,
}

impl Lease {
    fn validate(self) -> SyncResult<()> {
        self.frame.validate()?;
        if self.length == 0 || self.offset.saturating_add(self.length) > self.frame.samples {
            return Err(invalid("invalid sample subset"));
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct ResultHeader {
    lease: Lease,
    rgb: ChunkHash,
    render_ms: u64,
}

fn verify(expected: Lease, header: &ResultHeader, data: &[u8]) -> SyncResult<()> {
    if header.lease != expected {
        return Err(invalid("stale revision or wrong sample subset"));
    }
    if data.len() != expected.frame.bytes() || header.rgb != ChunkHash::from_bytes(data) {
        return Err(invalid("corrupt RGB payload"));
    }
    if decode(data).any(|v| !v.is_finite()) {
        return Err(invalid("non-finite radiance"));
    }
    Ok(())
}

fn decode(data: &[u8]) -> impl Iterator<Item = f32> + '_ {
    data.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
}

struct Reap<'a>(&'a mut Child);

impl Drop for Reap<'_> {
    fn drop(&mut self) {
        // Child::kill is a no-op after try_wait has collected the status.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn wait_for_render(child: &mut Child, socket: &TcpStream, offset: u32) -> SyncResult<()> {
    let child = Reap(child);
    eprintln!("BURST_CHILD {} {}", child.0.id(), offset);
    let start = Instant::now();
    socket.set_nonblocking(true)?;
    loop {
        if let Some(status) = child.0.try_wait()? {
            socket.set_nonblocking(false)?;
            return if status.success() {
                Ok(())
            } else {
                Err(invalid(format!("Cycles worker exited {status}")))
            };
        }
        if start.elapsed() >= TIMEOUT {
            return Err(invalid("Cycles worker timed out"));
        }
        // No more data is permitted after the last requested chunk.
        match socket.peek(&mut [0]) {
            Ok(0) => return Err(invalid("coordinator disconnected")),
            Ok(_) => return Err(invalid("unexpected bytes after scene transfer")),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                ) => {}
            Err(e) => return Err(e.into()),
        }
        thread::sleep(Duration::from_millis(25));
    }
}

fn scratch(root: &Path) -> SyncResult<PathBuf> {
    // A recycled PID may have left unfinished work. Never reuse or delete it.
    for seq in 0..=u32::MAX {
        let path = root.join(format!("render-{}-{seq}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Err(invalid("exhausted render scratch names"))
}

pub struct Node {
    pub blender: PathBuf,
    pub worker: PathBuf,
    pub ocio: PathBuf,
    pub root: PathBuf,
    pub approved: ChunkHash,
}

impl Node {
    pub fn serve(&self, addr: SocketAddr) -> SyncResult<()> {
        if !addr.ip().is_loopback() {
            return Err(invalid(
                "use a loopback address and trusted port forwarding",
            ));
        }
        let engine = Engine::read(&self.blender, &self.worker, &self.ocio)?;
        let mut store = ChunkStore::open(self.root.join("chunks"))?;
        let listener = TcpListener::bind(addr)?;
        eprintln!("BURST_LISTEN {}", listener.local_addr()?);
        for stream in listener.incoming() {
            let mut socket = match stream {
                Ok(socket) => socket,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::ConnectionAborted
                            | std::io::ErrorKind::ConnectionReset
                            | std::io::ErrorKind::Interrupted
                    ) =>
                {
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            if let Err(err) = bounded(&mut socket, TIMEOUT + Duration::from_secs(30), |s| {
                self.handle(s, &mut store, engine)
            }) {
                eprintln!("burst request failed: {err}");
            }
        }
        Ok(())
    }

    fn handle(&self, s: &mut TcpStream, store: &mut ChunkStore, engine: Engine) -> SyncResult<()> {
        setup(s)?;
        let (lease, scene): (Lease, FileManifest) = get(s)?;
        lease.validate()?;
        if lease.engine != engine
            || lease.scene != self.approved
            || scene.file_hash != self.approved
            || !(1..=MAX_SCENE).contains(&scene.total_bytes)
            || scene
                .chunks
                .iter()
                .any(|c| c.len == 0 || c.len as usize > crate::DEFAULT_MAX_CHUNK)
            || scene.chunks.iter().map(|c| u64::from(c.len)).sum::<u64>() != scene.total_bytes
        {
            return Err(invalid(
                "unapproved scene, engine or OCIO mismatch, or invalid manifest",
            ));
        }
        let mut missing = HashSet::new();
        let mut needed = Vec::new();
        let mut seen = HashSet::new();
        for chunk in &scene.chunks {
            if seen.insert(chunk.hash) && !store.verified(&chunk.hash, chunk.len as usize)? {
                missing.insert(chunk.hash);
                needed.push(chunk);
            }
        }
        put(s, &needed.iter().map(|c| c.hash).collect::<Vec<_>>())?;
        for c in needed {
            let mut bytes = vec![0; c.len as usize];
            s.read_exact(&mut bytes)?;
            store.put(&c.hash, &bytes)?;
        }
        // Never consume a peer-supplied path. Each worker process owns a
        // different scratch directory even when its chunk cache is shared.
        let path = scratch(&self.root)?;
        let result = (|| -> SyncResult<()> {
            let blend = path.join("scene.blend");
            reconstruct_from_store(&scene, &missing, store, &blend)?;
            let start = Instant::now();
            let rgb = path.join("frame.rgb");
            let mut command = Command::new(&self.blender);
            // Experimental environment switches must not vary by node.
            for (name, _) in std::env::vars_os() {
                let key = name.to_string_lossy();
                if key.starts_with("ALBEDO_") || key.starts_with("CYCLES_") {
                    command.env_remove(name);
                }
            }
            let mut child = command
                .args([
                    "--background",
                    "--factory-startup",
                    "--disable-autoexec",
                    "-t",
                    "1",
                ])
                .arg(blend.canonicalize()?)
                .args(["--python-exit-code", "1", "--python"])
                .arg(self.worker.canonicalize()?)
                .arg("--")
                .arg(serde_json::to_string(&lease)?)
                .arg(path.canonicalize()?.join("frame.rgb"))
                .env("OCIO", self.ocio.canonicalize()?)
                .stdin(Stdio::null())
                .spawn()?;
            wait_for_render(&mut child, s, lease.offset)?;
            if Engine::read(&self.blender, &self.worker, &self.ocio)? != engine {
                return Err(invalid("engine, worker or OCIO changed during service"));
            }
            if fs::metadata(&rgb)?.len() != lease.frame.bytes() as u64 {
                return Err(invalid("unexpected RGB length"));
            }
            let header = ResultHeader {
                lease,
                rgb: digest(&rgb)?,
                render_ms: start.elapsed().as_millis() as u64,
            };
            put(s, &header)?;
            std::io::copy(&mut File::open(rgb)?, s)?;
            Ok(())
        })();
        fs::remove_dir_all(path)?;
        result
    }
}

#[derive(Debug, Serialize)]
struct Receipt {
    node: SocketAddr,
    offset: u32,
    length: u32,
    transfer_bytes: u64,
    render_ms: u64,
    total_ms: u64,
    rgb: ChunkHash,
}

struct Source<'a> {
    path: &'a Path,
    index: IndexedFile,
}

impl Source<'_> {
    fn fetch(&self, node: SocketAddr, lease: Lease) -> SyncResult<(Receipt, Vec<u8>)> {
        let start = Instant::now();
        let mut s = TcpStream::connect_timeout(&node, Duration::from_secs(5))?;
        setup(&s)?;
        bounded(&mut s, TIMEOUT + Duration::from_secs(30), |s| {
            put(s, &(lease, &self.index.manifest))?;
            let need: Vec<ChunkHash> = get(s)?;
            let mut sent = HashSet::new();
            let mut file = File::open(self.path)?;
            let mut transfer_bytes = 0;
            for hash in need {
                if !sent.insert(hash) {
                    return Err(invalid("duplicate chunk request"));
                }
                let span = self
                    .index
                    .spans
                    .get(&hash)
                    .ok_or(SyncError::ChunkNotFound(hash))?;
                let mut b = vec![0; span.len as usize];
                file.seek(SeekFrom::Start(span.offset))?;
                file.read_exact(&mut b)?;
                s.write_all(&b)?;
                transfer_bytes += u64::from(span.len);
            }
            let header: ResultHeader = get(s)?;
            let mut data = vec![0; lease.frame.bytes()];
            s.read_exact(&mut data)?;
            verify(lease, &header, &data)?;
            Ok((
                Receipt {
                    node,
                    offset: lease.offset,
                    length: lease.length,
                    transfer_bytes,
                    render_ms: header.render_ms,
                    total_ms: start.elapsed().as_millis() as u64,
                    rgb: header.rgb,
                },
                data,
            ))
        })
    }
}

fn split(scene: ChunkHash, engine: Engine, frame: Frame, n: usize) -> VecDeque<Lease> {
    let mut offset = 0;
    (0..n as u32)
        .map(|i| {
            let length = frame.samples / n as u32 + u32::from(i < frame.samples % n as u32);
            let lease = Lease {
                scene,
                engine,
                frame,
                offset,
                length,
            };
            offset += length;
            lease
        })
        .collect()
}

#[derive(Debug, Serialize)]
pub struct Report {
    scene: ChunkHash,
    engine: Engine,
    frame: Frame,
    ranges: Vec<Receipt>,
    failures: Vec<(SocketAddr, u32, String)>,
    merge_ms: u64,
    total_ms: u64,
    rgb: ChunkHash,
}

/// Split a packed scene once per node, then reassign each failed lease to
/// a surviving peer. A complete, verified response is the only commit point.
/// Output is bottom-up, scene-linear RGB, tightly packed little-endian f32.
pub fn render(
    path: &Path,
    engine: Engine,
    frame: Frame,
    nodes: &[SocketAddr],
    parallel: bool,
    output: &Path,
) -> SyncResult<Report> {
    let started = Instant::now();
    frame.validate()?;
    if nodes.is_empty()
        || nodes.len() > MAX_NODES
        || nodes.len() > frame.samples as usize
        || nodes.iter().any(|a| !a.ip().is_loopback())
        || nodes.iter().collect::<HashSet<_>>().len() != nodes.len()
    {
        return Err(invalid(
            "provide 1..16 distinct loopback nodes, at most one per sample",
        ));
    }
    if output.exists() || !(1..=MAX_SCENE).contains(&fs::metadata(path)?.len()) {
        return Err(invalid("output already exists or scene exceeds 2 GiB"));
    }
    let source = Source {
        path,
        index: FastCdcChunker::with_defaults().index_file(path, "scene.blend")?,
    };
    let scene = source.index.manifest.file_hash;
    let mut todo = split(scene, engine, frame, nodes.len());
    let mut ready = VecDeque::from(nodes.to_vec());
    let mut sum = vec![0f64; frame.bytes() / 4];
    let mut ranges = Vec::new();
    let mut failures = Vec::new();
    let mut merge = Duration::ZERO;
    // Limit unmerged responses to 256 MiB regardless of node count.
    let max_batch = if parallel {
        ((256 << 20) / frame.bytes()).max(1)
    } else {
        1
    };
    while !todo.is_empty() {
        if ready.is_empty() {
            return Err(invalid(format!("all burst nodes failed: {failures:?}")));
        }
        thread::scope(|scope| -> SyncResult<()> {
            let mut batch = Vec::new();
            for _ in 0..max_batch.min(todo.len()).min(ready.len()) {
                let lease = todo.pop_front().expect("nonempty work queue");
                let node = ready.pop_front().expect("nonempty node queue");
                let src = &source;
                batch.push((node, lease, scope.spawn(move || src.fetch(node, lease))));
            }
            for (node, lease, job) in batch {
                match job.join().map_err(|_| invalid("burst task panicked"))? {
                    Err(err) => {
                        failures.push((node, lease.offset, err.to_string()));
                        todo.push_back(lease);
                    }
                    Ok((receipt, pixels)) => {
                        let t = Instant::now();
                        for (dst, v) in sum.iter_mut().zip(decode(&pixels)) {
                            *dst += f64::from(v) * f64::from(lease.length);
                        }
                        merge += t.elapsed();
                        ranges.push(receipt);
                        ready.push_back(node);
                    }
                }
            }
            Ok(())
        })?;
    }
    ranges.sort_by_key(|r| r.offset);
    let mut offset = 0;
    for r in &ranges {
        if r.offset != offset {
            return Err(invalid("duplicate or missing range"));
        }
        offset += r.length;
    }
    if offset != frame.samples || digest(path)? != scene {
        return Err(invalid("incomplete frame or scene changed before commit"));
    }
    let t = Instant::now();
    let temp = output.with_extension(format!("burst-{}.tmp", std::process::id()));
    let mut file = BufWriter::new(File::create_new(&temp)?);
    let mut hash = Xxh3::new();
    let write_result = (|| -> SyncResult<()> {
        let mut bytes = Vec::with_capacity(32768);
        for block in sum.chunks(8192) {
            bytes.clear();
            for v in block {
                bytes.extend_from_slice(&((*v / f64::from(frame.samples)) as f32).to_le_bytes());
            }
            file.write_all(&bytes)?;
            hash.update(&bytes);
        }
        file.flush()?;
        file.get_ref().sync_all()?;
        // Publish the complete film without replacing a concurrent writer.
        fs::hard_link(&temp, output)?;
        Ok(())
    })();
    drop(file);
    let _ = fs::remove_file(&temp);
    write_result?;
    merge += t.elapsed();
    Ok(Report {
        scene,
        engine,
        frame,
        ranges,
        failures,
        merge_ms: merge.as_millis() as u64,
        total_ms: started.elapsed().as_millis() as u64,
        rgb: ChunkHash::from_u128(hash.digest128()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> Engine {
        Engine {
            blender: ChunkHash::from_u128(1),
            worker: ChunkHash::from_u128(2),
            ocio: ChunkHash::from_u128(3),
        }
    }

    fn frame() -> Frame {
        Frame {
            width: 4,
            height: 4,
            samples: 5,
            seed: 10,
            frame: 4,
        }
    }

    #[test]
    fn ranges_are_a_partition_for_even_and_uneven_splits() {
        for samples in 1..=128 {
            for n in 1..=MAX_NODES.min(samples as usize) {
                let f = Frame { samples, ..frame() };
                let mut end = 0;
                for lease in split(ChunkHash::from_u128(3), engine(), f, n) {
                    lease.validate().unwrap();
                    assert_eq!(lease.offset, end);
                    end += lease.length;
                }
                assert_eq!(end, samples);
            }
        }
    }

    #[test]
    fn stale_or_nonfinite_responses_never_commit() {
        let lease = split(ChunkHash::from_u128(4), engine(), frame(), 2)[0];
        let mut b = vec![0; frame().bytes()];
        let mut header = ResultHeader {
            lease,
            rgb: ChunkHash::from_bytes(&b),
            render_ms: 0,
        };
        verify(lease, &header, &b).unwrap();
        header.lease.scene = ChunkHash::from_u128(5);
        assert!(verify(lease, &header, &b).is_err());
        header.lease = lease;
        header.lease.offset += 1;
        assert!(verify(lease, &header, &b).is_err());
        header.lease = lease;
        b[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(verify(lease, &header, &b).is_err());
        header.rgb = ChunkHash::from_bytes(&b);
        assert!(verify(lease, &header, &b).is_err());
    }

    #[test]
    fn lease_deadline_interrupts_a_partial_transfer() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut socket, _) = listener.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client.write_all(&[0, 0]).unwrap();
        let start = Instant::now();
        let result = bounded(&mut socket, Duration::from_millis(50), get::<Lease>);
        assert!(result.is_err());
        assert!(start.elapsed() < Duration::from_secs(4));
    }

    #[cfg(unix)]
    #[test]
    fn coordinator_disconnect_reaps_worker() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (socket, _) = listener.accept().unwrap();
        let mut child = Command::new("/bin/sleep").arg("10").spawn().unwrap();
        drop(client);
        let outcome = wait_for_render(&mut child, &socket, 0);
        assert!(outcome.is_err());
        assert!(!child.wait().unwrap().success());
    }

    #[test]
    fn scratch_collisions_are_preserved_and_invalid_cache_entries_can_be_repaired() {
        let root = scratch(&std::env::temp_dir()).unwrap();
        let orphan = scratch(&root).unwrap();
        let other = scratch(&root).unwrap();
        assert_ne!(other, orphan);
        assert!(orphan.is_dir());
        let mut store = ChunkStore::open(&other).unwrap();
        let hash = store.put_bytes(b"good").unwrap();
        fs::write(store.chunk_path(&hash), b"xxxx").unwrap();
        assert!(!store.verified(&hash, 4).unwrap());
        assert!(store.put(&hash, b"good").unwrap());
        assert!(store.verified(&hash, 4).unwrap());
        assert!(!store.put(&hash, b"good").unwrap());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn truncated_reply_reassigns_exactly_once_and_preserves_signed_weights() {
        // Protocol test, deliberately independent of Blender.
        let root = std::env::temp_dir().join(format!("albedo-burst-test-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let path = root.join("input");
        fs::write(&path, b"test input").unwrap();
        let a = TcpListener::bind("127.0.0.1:0").unwrap();
        let b = TcpListener::bind("127.0.0.1:0").unwrap();
        let nodes = [a.local_addr().unwrap(), b.local_addr().unwrap()];
        let server = |listener: TcpListener, cut: bool| {
            let (mut s, _) = listener.accept().unwrap();
            let (lease, scene): (Lease, FileManifest) = get(&mut s).unwrap();
            put(&mut s, &vec![scene.chunks[0].hash]).unwrap();
            let mut bytes = [0; 10];
            s.read_exact(&mut bytes).unwrap();
            assert_eq!(&bytes, b"test input");
            let v: f32 = if lease.offset == 0 { -2.0 } else { 8.0 };
            let data = v.to_le_bytes().repeat(lease.frame.bytes() / 4);
            put(
                &mut s,
                &ResultHeader {
                    lease,
                    rgb: ChunkHash::from_bytes(&data),
                    render_ms: 0,
                },
            )
            .unwrap();
            let len = if cut { 17 } else { data.len() };
            s.write_all(&data[..len]).unwrap();
        };
        let first = thread::spawn(move || server(a, true));
        let second = thread::spawn(move || {
            server(b.try_clone().unwrap(), false);
            server(b, false);
        });
        let output = root.join("out");
        let receipt = render(&path, engine(), frame(), &nodes, true, &output).unwrap();
        first.join().unwrap();
        second.join().unwrap();
        assert_eq!(receipt.failures.len(), 1);
        assert_eq!(receipt.ranges.len(), 2);
        assert!(receipt.ranges.iter().all(|r| r.node == nodes[1]));
        assert_eq!(
            fs::read(output).unwrap(),
            2.0f32.to_le_bytes().repeat(frame().bytes() / 4)
        );
        fs::remove_dir_all(root).unwrap();
    }
}
