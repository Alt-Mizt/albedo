use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use albedo_sync::chunker::{ChunkerConfig, FastCdcChunker, chunk_file};
use albedo_sync::delta::{DeltaPack, apply_delta, diff_manifests};
use albedo_sync::store::ChunkStore;
use albedo_sync::transport::{
    CommitPayload, HelloPayload, ManifestPayload, PROTOCOL_VERSION, SyncClient, SyncServer,
    WireMessage, read_frame, write_frame,
};
use albedo_sync::{ChunkHash, SyncError};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "albedo_sync_test_{label}_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Deterministic fast PRNG (xorshift64*) for reproducible synthetic binary `.blend`-like payloads.
fn deterministic_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.max(1);
    let mut out = vec![0u8; len];
    let mut i = 0;
    while i < len {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let word = state.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
        let take = (len - i).min(8);
        out[i..i + take].copy_from_slice(&word[..take]);
        i += take;
    }
    out
}

#[test]
fn fastcdc_boundary_stability_under_mid_file_insertion_and_deletion() {
    let chunker = FastCdcChunker::with_defaults();
    let original = deterministic_bytes(4 * 1024 * 1024, 0xCAFE_BABE_1234_5678);

    // Insert 137 bytes near the beginning (offset 50 KiB), shifting every downstream byte offset.
    let insert_at = 50 * 1024;
    let inserted = deterministic_bytes(137, 0x9999_AAAA_BBBB_CCCC);
    let mut with_insertion = Vec::with_capacity(original.len() + inserted.len());
    with_insertion.extend_from_slice(&original[..insert_at]);
    with_insertion.extend_from_slice(&inserted);
    with_insertion.extend_from_slice(&original[insert_at..]);

    let m_orig = chunker.manifest_from_bytes("scene.blend", &original);
    let m_ins = chunker.manifest_from_bytes("scene.blend", &with_insertion);

    let known = m_orig.unique_chunk_hashes();
    let plan_ins = diff_manifests(&m_ins, &known);

    // Fixed 32 KiB chunking would invalidate ~98.8% of the file after a 137-byte shift at 50 KiB.
    // FastCDC must re-synchronize within 1-2 chunks and preserve >96% of downstream chunks.
    let fixed_block = 32 * 1024;
    let fixed_orig: HashSet<ChunkHash> = original
        .chunks(fixed_block)
        .map(ChunkHash::from_bytes)
        .collect();
    let fixed_reused_bytes: u64 = with_insertion
        .chunks(fixed_block)
        .filter(|blk| fixed_orig.contains(&ChunkHash::from_bytes(blk)))
        .map(|blk| blk.len() as u64)
        .sum();
    let fixed_reuse_ratio = fixed_reused_bytes as f64 / with_insertion.len() as f64;

    assert!(
        fixed_reuse_ratio < 0.05,
        "fixed-block reuse should collapse under shift, got {:.4}",
        fixed_reuse_ratio
    );
    assert!(
        plan_ins.reuse_ratio > 0.96,
        "FastCDC reuse ratio after mid-file insertion must exceed 96%, got {:.4} (tx={} / total={})",
        plan_ins.reuse_ratio,
        plan_ins.tx_bytes,
        plan_ins.total_bytes
    );

    // Also verify mid-file deletion stability (delete 513 bytes at 1.2 MiB).
    let delete_at = 1_200_000;
    let mut with_deletion = Vec::with_capacity(original.len() - 513);
    with_deletion.extend_from_slice(&original[..delete_at]);
    with_deletion.extend_from_slice(&original[delete_at + 513..]);
    let m_del = chunker.manifest_from_bytes("scene.blend", &with_deletion);
    let plan_del = diff_manifests(&m_del, &known);
    assert!(
        plan_del.reuse_ratio > 0.96,
        "FastCDC reuse ratio after mid-file deletion must exceed 96%, got {:.4}",
        plan_del.reuse_ratio
    );

    // Verify chunk size invariants and average size near 32 KiB.
    let cfg = chunker.config();
    for (idx, c) in m_orig.chunks.iter().enumerate() {
        let len = c.len as usize;
        assert!(len <= cfg.max_chunk, "chunk {idx} exceeded max_chunk");
        if idx + 1 < m_orig.chunks.len() {
            assert!(
                len >= cfg.min_chunk,
                "non-final chunk {idx} below min_chunk"
            );
        }
    }
    let avg_bytes = original.len() as f64 / m_orig.chunks.len() as f64;
    assert!(
        (20_000.0..=48_000.0).contains(&avg_bytes),
        "expected mean chunk size near 32 KiB, measured {avg_bytes:.1} B"
    );
}

#[test]
fn streaming_chunk_file_matches_in_memory_slice_bit_for_bit() {
    let tmp = TempDir::new("stream_eq");
    let chunker = FastCdcChunker::with_defaults();
    let sizes = [
        0usize, 1, 63, 64, 8191, 8192, 8193, 32_768, 131_072, 131_073, 524_288,
    ];

    for (idx, &size) in sizes.iter().enumerate() {
        let data = deterministic_bytes(size, 0x1111_0000 + idx as u64);
        let path = tmp.path().join(format!("sample_{size}.bin"));
        fs::write(&path, &data).expect("write sample");

        let from_mem = chunker.manifest_from_bytes(format!("sample_{size}.bin"), &data);
        let from_disk = chunk_file(&path).expect("chunk_file");
        assert_eq!(
            from_mem, from_disk,
            "streaming chunk_file diverged from in-memory manifest at size {size}"
        );
    }
}

#[test]
fn large_16mib_blend_like_edit_achieves_over_98_percent_savings_and_bit_exact_reconstruct() {
    let tmp = TempDir::new("16mib_delta");
    let chunker = FastCdcChunker::with_defaults();
    let mut store = ChunkStore::open(tmp.path().join("chunks")).expect("open store");

    // 16 MiB synthetic binary `.blend`-like payload (header + mesh/hair buffers + camera/light block).
    let payload_size = 16 * 1024 * 1024;
    let v1 = deterministic_bytes(payload_size, 0xB1E4_D000_0000_0001);
    let m1 = chunker.manifest_from_bytes("shots/tiger_hero.blend", &v1);

    // Seed remote chunk store with initial version via DeltaPack + apply_delta.
    let empty_remote = HashSet::new();
    let plan1 = diff_manifests(&m1, &empty_remote);
    let pack1 = DeltaPack::from_slice(&v1, &chunker, &plan1).expect("pack v1");
    let wire_pack1 = pack1.to_bytes();
    let decoded_pack1 = DeltaPack::from_bytes(&wire_pack1).expect("decode pack v1");
    assert_eq!(pack1, decoded_pack1);

    let out_path = tmp.path().join("remote_out/shots/tiger_hero.blend");
    let stats1 = apply_delta(&m1, &decoded_pack1, &mut store, &out_path).expect("apply v1");
    assert_eq!(stats1.total_bytes, payload_size as u64);
    assert_eq!(stats1.verified_hash, m1.file_hash);
    assert_eq!(fs::read(&out_path).expect("read v1"), v1);

    // Realistic 4 KiB camera + lighting datablock edit inside the 16 MiB `.blend`.
    let mut v2 = v1.clone();
    let edit_offset = 7 * 1024 * 1024 + 1234;
    let edit_patch = deterministic_bytes(4 * 1024, 0xC4AE_0002);
    v2[edit_offset..edit_offset + edit_patch.len()].copy_from_slice(&edit_patch);

    let m2 = chunker.manifest_from_bytes("shots/tiger_hero.blend", &v2);
    let remote_known = store.list_hashes().expect("list remote hashes");
    let plan2 = diff_manifests(&m2, &remote_known);

    assert!(
        plan2.reuse_ratio > 0.98,
        "16 MiB + 4 KiB edit must exceed 98% savings, got {:.4}% (tx={} B / total={} B)",
        plan2.reuse_ratio * 100.0,
        plan2.tx_bytes,
        plan2.total_bytes
    );

    let pack2 = DeltaPack::from_slice(&v2, &chunker, &plan2).expect("pack v2");
    assert_eq!(pack2.payload_bytes(), plan2.tx_bytes);
    let roundtrip_pack2 =
        DeltaPack::from_bytes(&pack2.to_bytes()).expect("roundtrip binary delta pack");

    let stats2 = apply_delta(&m2, &roundtrip_pack2, &mut store, &out_path).expect("apply v2");
    assert_eq!(stats2.total_bytes, v2.len() as u64);
    assert_eq!(stats2.verified_hash, m2.file_hash);
    assert!(stats2.chunks_from_cache > 400);

    let reconstructed = fs::read(&out_path).expect("read reconstructed v2");
    assert_eq!(reconstructed.len(), v2.len());
    assert_eq!(reconstructed, v2, "reconstructed file must be bit-exact");

    println!(
        "[16MiB + 4KiB edit] total={} B, tx={} B ({} chunks), reused={} B, savings={:.3}%",
        plan2.total_bytes,
        plan2.tx_bytes,
        plan2.missing_chunks.len(),
        plan2.reused_bytes,
        plan2.reuse_ratio * 100.0
    );
}

#[test]
fn intra_file_dedup_and_chunk_store_layout_and_gc() {
    let tmp = TempDir::new("dedup_gc");
    let chunker = FastCdcChunker::with_defaults();
    let mut store = ChunkStore::open(tmp.path().join("store")).expect("open store");

    // 4 MiB sparse zero-filled buffer triggers aggressive intra-file chunk deduplication.
    let sparse = vec![0u8; 4 * 1024 * 1024];
    let manifest = chunker.manifest_from_bytes("sparse.raw", &sparse);
    let plan = diff_manifests(&manifest, &HashSet::new());
    assert!(
        plan.dedup_saved_bytes > 3 * 1024 * 1024,
        "expected >3 MiB intra-file dedup savings on sparse 4 MiB file, got {}",
        plan.dedup_saved_bytes
    );
    assert!(
        plan.tx_bytes <= 256 * 1024,
        "expected <=256 KiB unique chunks, got {}",
        plan.tx_bytes
    );

    let pack = DeltaPack::from_slice(&sparse, &chunker, &plan).expect("pack sparse");
    let out = tmp.path().join("out/sparse.raw");
    let stats = apply_delta(&manifest, &pack, &mut store, &out).expect("apply sparse");
    assert_eq!(stats.verified_hash, manifest.file_hash);
    assert_eq!(fs::read(&out).expect("read sparse"), sparse);

    // Verify exact `<root>/<hex[0..2]>/<hex>.chk` layout.
    let first_hash = manifest.chunks[0].hash;
    let hex = first_hash.to_hex();
    let expected_path = store.root().join(&hex[..2]).join(format!("{hex}.chk"));
    assert!(expected_path.is_file());
    assert_eq!(store.chunk_path(&first_hash), expected_path);

    // Insert an extra chunk, verify dedup & stats, then GC away the extra chunk.
    let extra = b"ephemeral-unreferenced-chunk-payload";
    let extra_hash = store.put_bytes(extra).expect("put extra");
    assert!(!store.put(&extra_hash, extra).expect("dedup put"));

    let before_gc = store.stats().expect("stats before gc");
    assert!(before_gc.chunk_count >= 2);

    let keep = manifest.unique_chunk_hashes();
    let gc = store.gc(&keep).expect("gc");
    assert_eq!(gc.evicted_chunks, 1);
    assert_eq!(gc.freed_bytes, extra.len() as u64);
    assert!(!store.has(&extra_hash));
    assert!(store.has(&first_hash));
}

#[test]
fn tampered_chunk_is_rejected_with_hash_mismatch_in_apply_delta_and_store() {
    let tmp = TempDir::new("tamper");
    let chunker = FastCdcChunker::with_defaults();
    let mut store = ChunkStore::open(tmp.path().join("store")).expect("open store");

    let payload = deterministic_bytes(256 * 1024, 0xDEAD_BEEF);
    let manifest = chunker.manifest_from_bytes("asset.bin", &payload);
    let plan = diff_manifests(&manifest, &HashSet::new());
    let mut pack = DeltaPack::from_slice(&payload, &chunker, &plan).expect("pack");

    // Flip a single bit in the first incoming chunk payload.
    let victim_hash = pack.chunks[0].hash;
    pack.chunks[0].data[17] ^= 0x01;

    let out = tmp.path().join("out/asset.bin");
    let err = apply_delta(&manifest, &pack, &mut store, &out)
        .expect_err("tampered chunk must fail with HashMismatch");
    match err {
        SyncError::HashMismatch {
            expected, actual, ..
        } => {
            assert_eq!(expected, victim_hash);
            assert_ne!(expected, actual);
        }
        other => panic!("expected SyncError::HashMismatch, got {other:?}"),
    }
    assert!(
        !store.has(&victim_hash),
        "tampered chunk must not be committed to ChunkStore"
    );
    assert!(!out.exists(), "target file must not be created on failure");

    // Verify on-disk bit-rot detection on ChunkStore::get.
    let clean = b"clean-chunk-content-for-rot-check";
    let clean_hash = store.put_bytes(clean).expect("put clean");
    let chk_path = store.chunk_path(&clean_hash);
    let mut corrupted = fs::read(&chk_path).expect("read chk");
    corrupted[0] ^= 0x80;
    fs::write(&chk_path, &corrupted).expect("corrupt chk on disk");

    let rot_err = store
        .get(&clean_hash)
        .expect_err("corrupted disk chunk must trigger HashMismatch");
    assert!(matches!(rot_err, SyncError::HashMismatch { .. }));
}

#[tokio::test]
async fn live_loopback_tcp_two_round_sync_and_tamper_rejection() {
    let tmp = TempDir::new("tcp_loopback");
    let store_dir = tmp.path().join("server_store");
    let output_dir = tmp.path().join("server_out");
    let local_file = tmp.path().join("local_hero.blend");

    // 16 MiB initial `.blend` binary.
    let v1 = deterministic_bytes(16 * 1024 * 1024, 0x51C0_0001);
    fs::write(&local_file, &v1).expect("write local v1");

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback listener");
    let addr = listener.local_addr().expect("listener local_addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let srv_store = store_dir.clone();
    let srv_out = output_dir.clone();
    let server_task = tokio::spawn(async move {
        SyncServer::serve_with_shutdown(listener, srv_store, srv_out, shutdown_rx).await
    });

    // Round 1: initial full sync.
    let report1 = SyncClient::sync_file(addr, &local_file, "scenes/hero.blend")
        .await
        .expect("round 1 sync");
    assert_eq!(report1.total_bytes, v1.len() as u64);
    assert_eq!(report1.transferred_bytes, v1.len() as u64);
    assert_eq!(report1.verified_hash, ChunkHash::from_bytes(&v1));

    let remote_file = output_dir.join("scenes/hero.blend");
    assert_eq!(fs::read(&remote_file).expect("read remote v1"), v1);

    // Round 2: realistic 4 KiB edit + 193-byte insertion mid-file -> incremental delta sync.
    let mut v2 = Vec::with_capacity(v1.len() + 193);
    let edit_pos = 5 * 1024 * 1024 + 777;
    v2.extend_from_slice(&v1[..edit_pos]);
    v2.extend_from_slice(&deterministic_bytes(193, 0x51C0_0002));
    v2.extend_from_slice(&v1[edit_pos..]);
    let cam_edit = deterministic_bytes(4 * 1024, 0x51C0_0003);
    v2[edit_pos + 193..edit_pos + 193 + cam_edit.len()].copy_from_slice(&cam_edit);
    fs::write(&local_file, &v2).expect("write local v2");

    let report2 = SyncClient::sync_file(addr, &local_file, "scenes/hero.blend")
        .await
        .expect("round 2 delta sync");
    assert_eq!(report2.total_bytes, v2.len() as u64);
    assert_eq!(report2.verified_hash, ChunkHash::from_bytes(&v2));
    assert!(
        report2.savings_ratio > 0.98,
        "loopback round 2 delta savings must exceed 98%, got {:.3}% (tx={} / total={})",
        report2.savings_ratio * 100.0,
        report2.transferred_bytes,
        report2.total_bytes
    );
    assert_eq!(fs::read(&remote_file).expect("read remote v2"), v2);

    // Round 3: unchanged re-sync -> 0 chunks / 0 payload bytes sent (100% savings).
    let report3 = SyncClient::sync_file(addr, &local_file, "scenes/hero.blend")
        .await
        .expect("round 3 no-op sync");
    assert_eq!(report3.transferred_bytes, 0);
    assert_eq!(report3.chunks_sent, 0);
    assert_eq!(report3.savings_ratio, 1.0);
    assert_eq!(report3.verified_hash, ChunkHash::from_bytes(&v2));

    // Empty 0-byte file edge case over live TCP.
    let empty_file = tmp.path().join("empty.txt");
    fs::write(&empty_file, b"").expect("write empty");
    let empty_report = SyncClient::sync_file(addr, &empty_file, "scenes/empty.txt")
        .await
        .expect("empty sync");
    assert_eq!(empty_report.total_bytes, 0);
    assert_eq!(empty_report.transferred_bytes, 0);
    assert_eq!(empty_report.savings_ratio, 1.0);
    assert_eq!(fs::read(output_dir.join("scenes/empty.txt")).unwrap(), b"");

    // Path traversal rejection on client & server.
    let traversal_err = SyncClient::sync_file(addr, &empty_file, "../escape.blend")
        .await
        .expect_err("path traversal must fail");
    assert!(matches!(traversal_err, SyncError::InvalidRelativePath(_)));

    println!(
        "[TCP Loopback 16MiB] R1: tx={} B ({} chunks) in {} ms | R2 delta: tx={} B ({}/{} chunks), reused={} B, savings={:.3}% in {} ms",
        report1.transferred_bytes,
        report1.chunks_sent,
        report1.elapsed_ms,
        report2.transferred_bytes,
        report2.chunks_sent,
        report2.chunks_total,
        report2.reused_bytes,
        report2.savings_ratio * 100.0,
        report2.elapsed_ms
    );

    // Wire-level tampered chunk rejection test directly against SyncServer::handle_connection.
    let (mut client_stream, server_stream) = tokio::io::duplex(256 * 1024);
    let wire_store = Arc::new(Mutex::new(
        ChunkStore::open(tmp.path().join("wire_store")).expect("wire store"),
    ));
    let wire_out = Arc::new(tmp.path().join("wire_out"));
    let srv_handle = tokio::spawn(SyncServer::handle_connection(
        server_stream,
        Arc::clone(&wire_store),
        Arc::clone(&wire_out),
    ));

    let payload = deterministic_bytes(20 * 1024, 0x7777_8888);
    let chunker = FastCdcChunker::new(ChunkerConfig::default()).expect("chunker");
    let manifest = chunker.manifest_from_bytes("tampered.bin", &payload);

    write_frame(
        &mut client_stream,
        &WireMessage::SyncHello(HelloPayload {
            protocol_version: PROTOCOL_VERSION,
            peer_id: "tamper-client".to_owned(),
        }),
    )
    .await
    .unwrap();
    client_stream.flush().await.unwrap();
    assert!(matches!(
        read_frame(&mut client_stream).await.unwrap(),
        WireMessage::SyncHello(_)
    ));

    write_frame(
        &mut client_stream,
        &WireMessage::SyncManifest(ManifestPayload {
            manifest: manifest.clone(),
        }),
    )
    .await
    .unwrap();
    client_stream.flush().await.unwrap();
    let need = match read_frame(&mut client_stream).await.unwrap() {
        WireMessage::SyncNeedChunks(n) => n,
        other => panic!("expected SyncNeedChunks, got {other:?}"),
    };
    assert!(!need.missing_hashes.is_empty());

    // Send corrupted chunk bytes under the expected hash.
    let mut bad_bytes = payload[..manifest.chunks[0].len as usize].to_vec();
    bad_bytes[0] ^= 0xFF;
    write_frame(
        &mut client_stream,
        &WireMessage::SyncChunkData {
            hash: manifest.chunks[0].hash,
            data: bad_bytes,
        },
    )
    .await
    .unwrap();
    write_frame(
        &mut client_stream,
        &WireMessage::SyncCommit(CommitPayload {
            file_hash: manifest.file_hash,
            total_bytes: manifest.total_bytes,
            chunks_sent: 1,
        }),
    )
    .await
    .unwrap();
    client_stream.flush().await.unwrap();

    let ack = match read_frame(&mut client_stream).await.unwrap() {
        WireMessage::SyncAck(a) => a,
        other => panic!("expected error SyncAck, got {other:?}"),
    };
    assert!(!ack.ok);
    assert!(
        ack.error
            .as_deref()
            .unwrap_or_default()
            .contains("hash mismatch")
    );

    let srv_res = srv_handle.await.expect("join wire server");
    assert!(matches!(srv_res, Err(SyncError::HashMismatch { .. })));

    let _ = shutdown_tx.send(());
    server_task
        .await
        .expect("join tcp server")
        .expect("clean server shutdown");
}

#[tokio::test]
async fn real_panthera_tigris_blend_non_destructive_delta_sync_benchmark() {
    let Some(tiger_env) = std::env::var_os("ALBEDO_TIGER_BLEND") else {
        eprintln!("skipping panthera_tigris.blend benchmark: set ALBEDO_TIGER_BLEND to run");
        return;
    };
    let tiger_path = Path::new(&tiger_env);
    if !tiger_path.is_file() {
        eprintln!(
            "skipping panthera_tigris.blend benchmark: {} not present",
            tiger_path.display()
        );
        return;
    }

    let tmp = TempDir::new("tiger_blend");
    let chunker = FastCdcChunker::with_defaults();

    // Read-only streaming chunk verification directly against the real 489k-hair tiger `.blend`.
    let t0 = Instant::now();
    let manifest_disk = chunker
        .chunk_file_with_path(tiger_path, "exports/panthera_tigris.blend")
        .expect("chunk real tiger blend");
    let chunk_ms = t0.elapsed().as_millis();

    let raw_bytes = fs::read(tiger_path).expect("read tiger blend read-only");
    assert_eq!(manifest_disk.total_bytes, raw_bytes.len() as u64);
    assert_eq!(manifest_disk.file_hash, ChunkHash::from_bytes(&raw_bytes));

    // Work strictly on a temp copy; never touch the original file.
    let work_blend = tmp.path().join("panthera_tigris_work.blend");
    fs::write(&work_blend, &raw_bytes).expect("write temp working copy");

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind tiger listener");
    let addr = listener.local_addr().expect("tiger addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let store_dir = tmp.path().join("tiger_store");
    let out_dir = tmp.path().join("tiger_remote_out");
    let out_dir_srv = out_dir.clone();
    let server_task = tokio::spawn(async move {
        SyncServer::serve_with_shutdown(listener, store_dir, out_dir_srv, shutdown_rx).await
    });

    // Round 1: initial sync of the full ~51.1 MB tiger `.blend`.
    let r1 = SyncClient::sync_file(addr, &work_blend, "exports/panthera_tigris.blend")
        .await
        .expect("tiger round 1 sync");
    assert_eq!(r1.total_bytes, raw_bytes.len() as u64);
    assert_eq!(r1.verified_hash, manifest_disk.file_hash);

    // Simulate a 4 KiB localized camera/lighting edit inside the temp copy of the 51.1 MB file.
    let mut edited = raw_bytes.clone();
    let edit_offset = edited.len() / 2;
    let patch = deterministic_bytes(4 * 1024, 0x716E_E401);
    edited[edit_offset..edit_offset + patch.len()].copy_from_slice(&patch);
    fs::write(&work_blend, &edited).expect("write edited tiger copy");

    // Round 2: incremental delta sync of the edited 51.1 MB tiger `.blend`.
    let r2 = SyncClient::sync_file(addr, &work_blend, "exports/panthera_tigris.blend")
        .await
        .expect("tiger round 2 delta sync");
    let expected_edited_hash = ChunkHash::from_bytes(&edited);
    assert_eq!(r2.verified_hash, expected_edited_hash);
    assert_eq!(r2.total_bytes, edited.len() as u64);
    assert!(
        r2.savings_ratio > 0.99,
        "expected >99% delta savings on 51.1 MB tiger blend after 4 KiB edit, got {:.4}%",
        r2.savings_ratio * 100.0
    );

    let remote_reconstructed = fs::read(out_dir.join("exports/panthera_tigris.blend"))
        .expect("read reconstructed tiger blend");
    assert_eq!(
        remote_reconstructed.len(),
        edited.len(),
        "reconstructed tiger blend length mismatch"
    );
    assert_eq!(
        ChunkHash::from_bytes(&remote_reconstructed),
        expected_edited_hash,
        "reconstructed tiger blend hash mismatch"
    );
    assert_eq!(remote_reconstructed, edited);

    let avg_chunk = raw_bytes.len() as f64 / manifest_disk.chunks.len() as f64;
    println!(
        "[Real panthera_tigris.blend] size={} B ({:.2} MiB), chunks={}, avg_chunk={:.1} B, chunk_time={} ms | R1: tx={} B ({} chunks) in {} ms | R2 (+4KiB edit): tx={} B ({}/{} chunks), reused={} B, savings={:.4}% in {} ms",
        raw_bytes.len(),
        raw_bytes.len() as f64 / (1024.0 * 1024.0),
        manifest_disk.chunks.len(),
        avg_chunk,
        chunk_ms,
        r1.transferred_bytes,
        r1.chunks_sent,
        r1.elapsed_ms,
        r2.transferred_bytes,
        r2.chunks_sent,
        r2.chunks_total,
        r2.reused_bytes,
        r2.savings_ratio * 100.0,
        r2.elapsed_ms
    );

    let _ = shutdown_tx.send(());
    server_task
        .await
        .expect("join tiger server")
        .expect("clean tiger shutdown");
}

#[test]
fn chunk_hash_hex_and_config_validation_and_delta_pack_from_file() {
    let tmp = TempDir::new("edge_cases");

    // ChunkHash hex parsing / Display / serde / big-endian u128 compatibility.
    let h = ChunkHash::from_bytes(b"albedo-sync-hash-test");
    let hex = h.to_hex();
    assert_eq!(hex.len(), 32);
    assert_eq!(hex, format!("{:032x}", h.to_u128()));
    assert_eq!(ChunkHash::from_hex(&hex).unwrap(), h);
    assert_eq!(ChunkHash::from_hex(&hex.to_uppercase()).unwrap(), h);
    assert_eq!(h.shard_prefix(), &hex[..2]);
    assert!(matches!(
        ChunkHash::from_hex("not-a-valid-hash"),
        Err(SyncError::InvalidHash(_))
    ));

    // ChunkerConfig validation rejects invalid invariants.
    assert!(matches!(
        FastCdcChunker::new(ChunkerConfig {
            min_chunk: 16,
            ..ChunkerConfig::default()
        }),
        Err(SyncError::InvalidConfig(_))
    ));
    assert!(matches!(
        FastCdcChunker::new(ChunkerConfig {
            min_chunk: 16 * 1024,
            avg_chunk: 8 * 1024,
            max_chunk: 64 * 1024,
            normalization_level: 2,
        }),
        Err(SyncError::InvalidConfig(_))
    ));

    // DeltaPack::from_file streaming extraction + apply_delta end-to-end.
    let chunker = FastCdcChunker::with_defaults();
    let mut store = ChunkStore::open(tmp.path().join("store")).unwrap();
    let src_path = tmp.path().join("src.blend");
    let data = deterministic_bytes(512 * 1024, 0xFACE_B00C);
    fs::write(&src_path, &data).unwrap();

    let manifest = chunker
        .chunk_file_with_path(&src_path, "src.blend")
        .unwrap();
    let plan = diff_manifests(&manifest, &HashSet::new());
    let pack = DeltaPack::from_file(&src_path, &chunker, &plan).unwrap();
    assert_eq!(pack.payload_bytes(), plan.tx_bytes);

    let out_path = tmp.path().join("rebuilt.blend");
    let stats = apply_delta(&manifest, &pack, &mut store, &out_path).unwrap();
    assert_eq!(stats.verified_hash, manifest.file_hash);
    assert_eq!(fs::read(&out_path).unwrap(), data);
}
