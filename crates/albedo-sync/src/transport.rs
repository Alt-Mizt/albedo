//! Async length-prefixed TCP burst client and server for content-defined delta sync.

use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader, BufWriter};
use tokio::net::{TcpListener, TcpStream, ToSocketAddrs};
use tokio::sync::oneshot;

use crate::chunker::{ChunkerConfig, FastCdcChunker};
use crate::delta::{FileManifest, reconstruct_from_store};
use crate::store::ChunkStore;
use crate::{ChunkHash, SyncError, SyncResult};

/// Wire protocol version negotiated during `SyncHello`.
pub const PROTOCOL_VERSION: u32 = 1;
/// Hard ceiling on a single wire frame payload (16 MiB).
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

const TAG_HELLO: u8 = 0x01;
const TAG_MANIFEST: u8 = 0x02;
const TAG_NEED_CHUNKS: u8 = 0x03;
const TAG_CHUNK_DATA: u8 = 0x04;
const TAG_COMMIT: u8 = 0x05;
const TAG_ACK: u8 = 0x06;

/// Length-prefixed binary/JSON wire protocol messages exchanged between [`SyncClient`] and [`SyncServer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireMessage {
    SyncHello(HelloPayload),
    SyncManifest(ManifestPayload),
    SyncNeedChunks(NeedChunksPayload),
    SyncChunkData { hash: ChunkHash, data: Vec<u8> },
    SyncCommit(CommitPayload),
    SyncAck(AckPayload),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelloPayload {
    pub protocol_version: u32,
    pub peer_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestPayload {
    pub manifest: FileManifest,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeedChunksPayload {
    pub missing_hashes: Vec<ChunkHash>,
    pub cached_chunks: usize,
    pub cached_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitPayload {
    pub file_hash: ChunkHash,
    pub total_bytes: u64,
    pub chunks_sent: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AckPayload {
    pub ok: bool,
    pub verified_hash: Option<ChunkHash>,
    pub total_bytes: u64,
    pub reused_bytes: u64,
    pub chunks_from_pack: usize,
    pub chunks_from_cache: usize,
    pub error: Option<String>,
}

impl AckPayload {
    fn error(message: impl Into<String>) -> Self {
        Self {
            ok: false,
            verified_hash: None,
            total_bytes: 0,
            reused_bytes: 0,
            chunks_from_pack: 0,
            chunks_from_cache: 0,
            error: Some(message.into()),
        }
    }
}

/// Transfer report returned by [`SyncClient::sync_file`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyncTransferReport {
    pub remote_path: String,
    pub total_bytes: u64,
    pub transferred_bytes: u64,
    pub reused_bytes: u64,
    pub savings_ratio: f64,
    pub chunks_total: usize,
    pub chunks_sent: usize,
    pub elapsed_ms: u64,
    pub verified_hash: ChunkHash,
}

/// Write a single framed [`WireMessage`] as `[tag: u8][len: u32 BE][payload]`.
pub async fn write_frame<W>(writer: &mut W, msg: &WireMessage) -> SyncResult<usize>
where
    W: AsyncWrite + Unpin,
{
    match msg {
        WireMessage::SyncChunkData { hash, data } => {
            let payload_len = 16usize
                .checked_add(data.len())
                .ok_or_else(|| SyncError::Protocol("chunk frame size overflow".to_owned()))?;
            if payload_len > MAX_FRAME_BYTES {
                return Err(SyncError::FrameTooLarge {
                    len: payload_len,
                    max: MAX_FRAME_BYTES,
                });
            }
            let mut header = [0u8; 5];
            header[0] = TAG_CHUNK_DATA;
            header[1..5].copy_from_slice(&(payload_len as u32).to_be_bytes());
            writer.write_all(&header).await?;
            writer.write_all(hash.as_bytes()).await?;
            writer.write_all(data).await?;
            Ok(5 + payload_len)
        }
        WireMessage::SyncHello(payload) => write_json_frame(writer, TAG_HELLO, payload).await,
        WireMessage::SyncManifest(payload) => write_json_frame(writer, TAG_MANIFEST, payload).await,
        WireMessage::SyncNeedChunks(payload) => {
            write_json_frame(writer, TAG_NEED_CHUNKS, payload).await
        }
        WireMessage::SyncCommit(payload) => write_json_frame(writer, TAG_COMMIT, payload).await,
        WireMessage::SyncAck(payload) => write_json_frame(writer, TAG_ACK, payload).await,
    }
}

async fn write_json_frame<W, T>(writer: &mut W, tag: u8, payload: &T) -> SyncResult<usize>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    let encoded = serde_json::to_vec(payload)?;
    if encoded.len() > MAX_FRAME_BYTES {
        return Err(SyncError::FrameTooLarge {
            len: encoded.len(),
            max: MAX_FRAME_BYTES,
        });
    }
    let mut header = [0u8; 5];
    header[0] = tag;
    header[1..5].copy_from_slice(&(encoded.len() as u32).to_be_bytes());
    writer.write_all(&header).await?;
    writer.write_all(&encoded).await?;
    Ok(5 + encoded.len())
}

/// Read and decode a single framed [`WireMessage`].
pub async fn read_frame<R>(reader: &mut R) -> SyncResult<WireMessage>
where
    R: AsyncRead + Unpin,
{
    let mut header = [0u8; 5];
    reader.read_exact(&mut header).await?;
    let tag = header[0];
    let len = u32::from_be_bytes(header[1..5].try_into().expect("4 bytes")) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(SyncError::FrameTooLarge {
            len,
            max: MAX_FRAME_BYTES,
        });
    }

    let mut payload = vec![0u8; len];
    if len > 0 {
        reader.read_exact(&mut payload).await?;
    }

    match tag {
        TAG_HELLO => Ok(WireMessage::SyncHello(serde_json::from_slice(&payload)?)),
        TAG_MANIFEST => Ok(WireMessage::SyncManifest(serde_json::from_slice(&payload)?)),
        TAG_NEED_CHUNKS => Ok(WireMessage::SyncNeedChunks(serde_json::from_slice(
            &payload,
        )?)),
        TAG_CHUNK_DATA => {
            if payload.len() < 16 {
                return Err(SyncError::Protocol(
                    "SyncChunkData frame shorter than 16-byte hash".to_owned(),
                ));
            }
            let hash_bytes: [u8; 16] = payload[..16].try_into().expect("16 bytes");
            let data = payload.split_off(16);
            Ok(WireMessage::SyncChunkData {
                hash: ChunkHash::from(hash_bytes),
                data,
            })
        }
        TAG_COMMIT => Ok(WireMessage::SyncCommit(serde_json::from_slice(&payload)?)),
        TAG_ACK => Ok(WireMessage::SyncAck(serde_json::from_slice(&payload)?)),
        other => Err(SyncError::Protocol(format!(
            "unknown wire message tag 0x{other:02x}"
        ))),
    }
}

/// Validate that a remote relative path cannot escape `output_dir`.
pub fn sanitize_relative_path(raw: &str) -> SyncResult<PathBuf> {
    if raw.is_empty() || raw.contains('\0') {
        return Err(SyncError::InvalidRelativePath(raw.to_owned()));
    }
    let candidate = Path::new(raw);
    let mut clean = PathBuf::new();
    for component in candidate.components() {
        match component {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(SyncError::InvalidRelativePath(raw.to_owned()));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(SyncError::InvalidRelativePath(raw.to_owned()));
    }
    Ok(clean)
}

/// Async TCP delta sync server intended to run on a remote GPU worker host.
pub struct SyncServer;

impl SyncServer {
    /// Serve incoming delta sync sessions indefinitely on `listener`.
    pub async fn serve(
        listener: TcpListener,
        store_dir: impl AsRef<Path>,
        output_dir: impl AsRef<Path>,
    ) -> SyncResult<()> {
        let (_tx, rx) = oneshot::channel();
        Self::serve_with_shutdown(listener, store_dir, output_dir, rx).await
    }

    /// Serve incoming delta sync sessions on `listener` until `shutdown` resolves.
    pub async fn serve_with_shutdown(
        listener: TcpListener,
        store_dir: impl AsRef<Path>,
        output_dir: impl AsRef<Path>,
        mut shutdown: oneshot::Receiver<()>,
    ) -> SyncResult<()> {
        let store = Arc::new(Mutex::new(ChunkStore::open(store_dir)?));
        let output_dir = Arc::new(output_dir.as_ref().to_path_buf());
        std::fs::create_dir_all(output_dir.as_ref())?;

        loop {
            tokio::select! {
                _ = &mut shutdown => {
                    return Ok(());
                }
                accepted = listener.accept() => {
                    let (stream, _peer) = accepted?;
                    let _ = stream.set_nodelay(true);
                    let store_cloned = Arc::clone(&store);
                    let out_cloned = Arc::clone(&output_dir);
                    tokio::spawn(async move {
                        let _ = Self::handle_connection(stream, store_cloned, out_cloned).await;
                    });
                }
            }
        }
    }

    /// Handle a single framed delta sync session over an arbitrary async stream.
    pub async fn handle_connection<S>(
        stream: S,
        store: Arc<Mutex<ChunkStore>>,
        output_dir: Arc<PathBuf>,
    ) -> SyncResult<()>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let (read_half, write_half) = tokio::io::split(stream);
        let mut reader = BufReader::with_capacity(256 * 1024, read_half);
        let mut writer = BufWriter::with_capacity(256 * 1024, write_half);

        // 1. Handshake.
        let hello = match read_frame(&mut reader).await? {
            WireMessage::SyncHello(payload) => payload,
            other => {
                let err = format!("expected SyncHello, received {other:?}");
                let _ = send_ack(&mut writer, AckPayload::error(&err)).await;
                return Err(SyncError::Protocol(err));
            }
        };
        if hello.protocol_version != PROTOCOL_VERSION {
            let err = format!(
                "unsupported protocol version {} (server supports {PROTOCOL_VERSION})",
                hello.protocol_version
            );
            let _ = send_ack(&mut writer, AckPayload::error(&err)).await;
            return Err(SyncError::Protocol(err));
        }

        write_frame(
            &mut writer,
            &WireMessage::SyncHello(HelloPayload {
                protocol_version: PROTOCOL_VERSION,
                peer_id: "albedo-sync-server".to_owned(),
            }),
        )
        .await?;
        writer.flush().await?;

        // 2. Receive manifest.
        let manifest = match read_frame(&mut reader).await? {
            WireMessage::SyncManifest(payload) => payload.manifest,
            other => {
                let err = format!("expected SyncManifest, received {other:?}");
                let _ = send_ack(&mut writer, AckPayload::error(&err)).await;
                return Err(SyncError::Protocol(err));
            }
        };

        let rel_path = match sanitize_relative_path(&manifest.path) {
            Ok(path) => path,
            Err(err) => {
                let _ = send_ack(&mut writer, AckPayload::error(err.to_string())).await;
                return Err(err);
            }
        };
        let target_path = output_dir.join(rel_path);

        // 3. Determine missing unique chunks against disk ChunkStore.
        let (missing_hashes, cached_chunks, cached_bytes) = {
            let store_for_scan = Arc::clone(&store);
            let chunks_ref = manifest.chunks.clone();
            tokio::task::spawn_blocking(move || -> SyncResult<(Vec<ChunkHash>, usize, u64)> {
                let guard = store_for_scan
                    .lock()
                    .map_err(|_| SyncError::Protocol("chunk store lock poisoned".to_owned()))?;
                let mut seen = HashSet::with_capacity(chunks_ref.len());
                let mut missing = Vec::new();
                let mut cached_count = 0usize;
                let mut cached_len = 0u64;

                for chunk in &chunks_ref {
                    if !seen.insert(chunk.hash) {
                        continue;
                    }
                    if guard.has(&chunk.hash) {
                        cached_count += 1;
                        cached_len += u64::from(chunk.len);
                    } else {
                        missing.push(chunk.hash);
                    }
                }
                Ok((missing, cached_count, cached_len))
            })
            .await
            .map_err(|err| SyncError::Protocol(format!("scan task failed: {err}")))??
        };

        write_frame(
            &mut writer,
            &WireMessage::SyncNeedChunks(NeedChunksPayload {
                missing_hashes,
                cached_chunks,
                cached_bytes,
            }),
        )
        .await?;
        writer.flush().await?;

        // 4. Stream and verify incoming chunks directly into ChunkStore until SyncCommit.
        let mut newly_received: HashSet<ChunkHash> = HashSet::new();
        let commit = loop {
            match read_frame(&mut reader).await? {
                WireMessage::SyncChunkData { hash, data } => {
                    let actual = ChunkHash::from_bytes(&data);
                    if actual != hash {
                        let mismatch = SyncError::HashMismatch {
                            context: "wire SyncChunkData".to_owned(),
                            expected: hash,
                            actual,
                        };
                        let _ =
                            send_ack(&mut writer, AckPayload::error(mismatch.to_string())).await;
                        return Err(mismatch);
                    }

                    let store_for_put = Arc::clone(&store);
                    let put_res = tokio::task::spawn_blocking(move || -> SyncResult<()> {
                        let mut guard = store_for_put.lock().map_err(|_| {
                            SyncError::Protocol("chunk store lock poisoned".to_owned())
                        })?;
                        guard.put(&hash, &data)?;
                        Ok(())
                    })
                    .await
                    .map_err(|err| SyncError::Protocol(format!("chunk put task failed: {err}")))?;

                    if let Err(err) = put_res {
                        let _ = send_ack(&mut writer, AckPayload::error(err.to_string())).await;
                        return Err(err);
                    }
                    newly_received.insert(hash);
                }
                WireMessage::SyncCommit(payload) => break payload,
                other => {
                    let err = format!("expected SyncChunkData or SyncCommit, received {other:?}");
                    let _ = send_ack(&mut writer, AckPayload::error(&err)).await;
                    return Err(SyncError::Protocol(err));
                }
            }
        };

        if commit.file_hash != manifest.file_hash || commit.total_bytes != manifest.total_bytes {
            let err = SyncError::Protocol(
                "SyncCommit digest/size does not match earlier SyncManifest".to_owned(),
            );
            let _ = send_ack(&mut writer, AckPayload::error(err.to_string())).await;
            return Err(err);
        }

        // 5. Reconstruct target file atomically and verify whole-file XXH3-128 digest.
        let reconstruct_res = tokio::task::spawn_blocking(move || {
            let guard = store
                .lock()
                .map_err(|_| SyncError::Protocol("chunk store lock poisoned".to_owned()))?;
            reconstruct_from_store(&manifest, &newly_received, &guard, &target_path)
        })
        .await
        .map_err(|err| SyncError::Protocol(format!("reconstruct task failed: {err}")))?;

        match reconstruct_res {
            Ok(stats) => {
                send_ack(
                    &mut writer,
                    AckPayload {
                        ok: true,
                        verified_hash: Some(stats.verified_hash),
                        total_bytes: stats.total_bytes,
                        reused_bytes: stats.bytes_from_cache,
                        chunks_from_pack: stats.chunks_from_pack,
                        chunks_from_cache: stats.chunks_from_cache,
                        error: None,
                    },
                )
                .await?;
                Ok(())
            }
            Err(err) => {
                let _ = send_ack(&mut writer, AckPayload::error(err.to_string())).await;
                Err(err)
            }
        }
    }
}

async fn send_ack<W>(writer: &mut W, ack: AckPayload) -> SyncResult<()>
where
    W: AsyncWrite + Unpin,
{
    write_frame(writer, &WireMessage::SyncAck(ack)).await?;
    writer.flush().await?;
    Ok(())
}

/// Async TCP delta sync client for bursting local scene files to a remote GPU worker.
#[derive(Debug, Clone)]
pub struct SyncClient {
    chunker: FastCdcChunker,
}

impl Default for SyncClient {
    fn default() -> Self {
        Self::new()
    }
}

impl SyncClient {
    /// Construct a [`SyncClient`] using the default FastCDC `(8 KiB / 32 KiB / 128 KiB)` chunker.
    pub fn new() -> Self {
        Self {
            chunker: FastCdcChunker::with_defaults(),
        }
    }

    /// Construct a [`SyncClient`] with a custom [`ChunkerConfig`].
    pub fn with_config(config: ChunkerConfig) -> SyncResult<Self> {
        let max_wire_chunk = MAX_FRAME_BYTES.saturating_sub(16);
        if config.max_chunk > max_wire_chunk {
            return Err(SyncError::InvalidConfig(format!(
                "max_chunk ({}) exceeds transport chunk frame limit ({max_wire_chunk} bytes)",
                config.max_chunk
            )));
        }
        Ok(Self {
            chunker: FastCdcChunker::new(config)?,
        })
    }

    /// Sync `local_path` to `remote_rel_path` on a remote [`SyncServer`] at `addr`
    /// using the default FastCDC chunker.
    pub async fn sync_file(
        addr: impl ToSocketAddrs,
        local_path: impl AsRef<Path>,
        remote_rel_path: impl AsRef<str>,
    ) -> SyncResult<SyncTransferReport> {
        Self::new()
            .sync_file_to(addr, local_path, remote_rel_path)
            .await
    }

    /// Sync `local_path` to `remote_rel_path` on a remote [`SyncServer`] at `addr`
    /// using this client's configured [`FastCdcChunker`].
    pub async fn sync_file_to(
        &self,
        addr: impl ToSocketAddrs,
        local_path: impl AsRef<Path>,
        remote_rel_path: impl AsRef<str>,
    ) -> SyncResult<SyncTransferReport> {
        let started = Instant::now();
        let local_path_buf = local_path.as_ref().to_path_buf();
        let remote_rel = remote_rel_path.as_ref().to_owned();
        let _ = sanitize_relative_path(&remote_rel)?;

        let chunker = self.chunker;
        let local_for_index = local_path_buf.clone();
        let rel_for_index = remote_rel.clone();
        let indexed = tokio::task::spawn_blocking(move || {
            chunker.index_file(&local_for_index, rel_for_index)
        })
        .await
        .map_err(|err| SyncError::Protocol(format!("file indexing task failed: {err}")))??;
        let manifest = indexed.manifest;
        let locations = indexed.spans;

        let stream = TcpStream::connect(addr).await?;
        let _ = stream.set_nodelay(true);
        let (read_half, write_half) = tokio::io::split(stream);
        let mut reader = BufReader::with_capacity(256 * 1024, read_half);
        let mut writer = BufWriter::with_capacity(256 * 1024, write_half);

        // 1. Handshake.
        write_frame(
            &mut writer,
            &WireMessage::SyncHello(HelloPayload {
                protocol_version: PROTOCOL_VERSION,
                peer_id: "albedo-sync-client".to_owned(),
            }),
        )
        .await?;
        writer.flush().await?;

        match read_frame(&mut reader).await? {
            WireMessage::SyncHello(server_hello) => {
                if server_hello.protocol_version != PROTOCOL_VERSION {
                    return Err(SyncError::Protocol(format!(
                        "server protocol version {} does not match client version {PROTOCOL_VERSION}",
                        server_hello.protocol_version
                    )));
                }
            }
            WireMessage::SyncAck(ack) if !ack.ok => {
                return Err(SyncError::RemoteError(
                    ack.error.unwrap_or_else(|| "handshake rejected".to_owned()),
                ));
            }
            other => {
                return Err(SyncError::Protocol(format!(
                    "expected server SyncHello, received {other:?}"
                )));
            }
        }

        // 2. Send manifest.
        write_frame(
            &mut writer,
            &WireMessage::SyncManifest(ManifestPayload {
                manifest: manifest.clone(),
            }),
        )
        .await?;
        writer.flush().await?;

        // 3. Receive list of missing unique chunks.
        let need = match read_frame(&mut reader).await? {
            WireMessage::SyncNeedChunks(payload) => payload,
            WireMessage::SyncAck(ack) if !ack.ok => {
                return Err(SyncError::RemoteError(
                    ack.error.unwrap_or_else(|| "manifest rejected".to_owned()),
                ));
            }
            other => {
                return Err(SyncError::Protocol(format!(
                    "expected SyncNeedChunks, received {other:?}"
                )));
            }
        };

        // 4. Stream ONLY the missing unique chunk payloads from disk.
        let mut transferred_bytes = 0u64;
        let mut chunks_sent = 0usize;

        if !need.missing_hashes.is_empty() {
            let mut file = File::open(&local_path_buf)?;
            for hash in need.missing_hashes {
                let span = locations
                    .get(&hash)
                    .copied()
                    .ok_or(SyncError::ChunkNotFound(hash))?;
                let mut buf = vec![0u8; span.len as usize];
                file.seek(SeekFrom::Start(span.offset))?;
                file.read_exact(&mut buf)?;

                write_frame(&mut writer, &WireMessage::SyncChunkData { hash, data: buf }).await?;
                transferred_bytes += u64::from(span.len);
                chunks_sent += 1;
            }
        }

        // 5. Commit and verify final server acknowledgement.
        write_frame(
            &mut writer,
            &WireMessage::SyncCommit(CommitPayload {
                file_hash: manifest.file_hash,
                total_bytes: manifest.total_bytes,
                chunks_sent,
            }),
        )
        .await?;
        writer.flush().await?;

        let ack = match read_frame(&mut reader).await? {
            WireMessage::SyncAck(payload) => payload,
            other => {
                return Err(SyncError::Protocol(format!(
                    "expected SyncAck, received {other:?}"
                )));
            }
        };

        if !ack.ok {
            return Err(SyncError::RemoteError(
                ack.error
                    .unwrap_or_else(|| "remote verification failed".to_owned()),
            ));
        }

        let verified_hash = ack
            .verified_hash
            .ok_or_else(|| SyncError::Protocol("SyncAck missing verified_hash".to_owned()))?;
        if verified_hash != manifest.file_hash {
            return Err(SyncError::HashMismatch {
                context: "server SyncAck".to_owned(),
                expected: manifest.file_hash,
                actual: verified_hash,
            });
        }

        let reused_bytes = manifest.total_bytes.saturating_sub(transferred_bytes);
        let savings_ratio = if manifest.total_bytes == 0 {
            1.0
        } else {
            1.0 - (transferred_bytes as f64 / manifest.total_bytes as f64)
        };

        Ok(SyncTransferReport {
            remote_path: remote_rel,
            total_bytes: manifest.total_bytes,
            transferred_bytes,
            reused_bytes,
            savings_ratio,
            chunks_total: manifest.chunks.len(),
            chunks_sent,
            elapsed_ms: started.elapsed().as_millis() as u64,
            verified_hash,
        })
    }
}
