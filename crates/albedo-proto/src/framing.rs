//! NDJSON stream framing with strict 16 MiB message caps and Unix domain socket RPC client.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use thiserror::Error;

use crate::rpc::{RpcError, RpcId, RpcRequest, RpcResponse};

/// Maximum allowed control-plane NDJSON payload size in bytes (16 MiB).
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Wire protocol and transport errors.
#[derive(Debug, Error)]
pub enum ProtoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("NDJSON frame exceeds limit of {limit} bytes (got at least {actual} bytes)")]
    FrameTooLarge { limit: usize, actual: usize },
    #[error("unexpected end of stream while awaiting JSON-RPC response")]
    UnexpectedEof,
    #[error("invalid UTF-8 in frame: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),
    #[error("protocol violation: {0}")]
    Protocol(String),
    #[error("{0}")]
    Rpc(#[from] RpcError),
}

/// Resolve the default Unix domain socket path for Albedo.
///
/// Precedence:
/// 1. `ALBEDO_SOCKET` environment variable (if non-empty)
/// 2. `$XDG_RUNTIME_DIR/albedo.sock` (if `XDG_RUNTIME_DIR` is non-empty)
/// 3. `/tmp/albedo-<uid>.sock`
pub fn default_socket_path() -> PathBuf {
    if let Ok(path) = std::env::var("ALBEDO_SOCKET")
        && !path.trim().is_empty()
    {
        return PathBuf::from(path);
    }
    if let Ok(runtime_dir) = std::env::var("XDG_RUNTIME_DIR")
        && !runtime_dir.trim().is_empty()
    {
        return PathBuf::from(runtime_dir).join("albedo.sock");
    }
    let uid = current_uid();
    PathBuf::from(format!("/tmp/albedo-{uid}.sock"))
}

fn current_uid() -> u32 {
    // SAFETY: `geteuid` has no preconditions and is thread-safe on Unix.
    unsafe { libc::geteuid() }
}

/// Write a single newline-delimited JSON frame using the default 16 MiB limit.
pub fn write_ndjson<W: Write, T: Serialize>(writer: &mut W, value: &T) -> Result<(), ProtoError> {
    write_ndjson_with_limit(writer, value, MAX_FRAME_BYTES)
}

/// Write a single newline-delimited JSON frame enforcing `max_bytes` on the JSON payload.
pub fn write_ndjson_with_limit<W: Write, T: Serialize>(
    writer: &mut W,
    value: &T,
    max_bytes: usize,
) -> Result<(), ProtoError> {
    let mut payload = serde_json::to_vec(value)?;
    if payload.len() > max_bytes {
        return Err(ProtoError::FrameTooLarge {
            limit: max_bytes,
            actual: payload.len(),
        });
    }
    payload.push(b'\n');
    writer.write_all(&payload)?;
    writer.flush()?;
    Ok(())
}

/// Read a single newline-delimited JSON frame using the default 16 MiB limit.
///
/// Returns `Ok(None)` on clean EOF before any non-whitespace frame bytes arrive.
pub fn read_ndjson<R: BufRead, T: DeserializeOwned>(
    reader: &mut R,
) -> Result<Option<T>, ProtoError> {
    read_ndjson_with_limit(reader, MAX_FRAME_BYTES)
}

/// Read a single newline-delimited JSON frame with an explicit byte limit.
///
/// Reads at most `max_bytes + 2` bytes from `reader` so oversized or unterminated
/// streams cannot exhaust memory.
pub fn read_ndjson_with_limit<R: BufRead, T: DeserializeOwned>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<T>, ProtoError> {
    let mut buf = Vec::new();
    let cap = (max_bytes as u64).saturating_add(2);

    loop {
        buf.clear();
        let n = reader.take(cap).read_until(b'\n', &mut buf)?;
        if n == 0 {
            return Ok(None);
        }

        let ended_with_newline = buf.ends_with(b"\n");
        if ended_with_newline {
            buf.pop();
            if buf.ends_with(b"\r") {
                buf.pop();
            }
        }

        if buf.len() > max_bytes || (!ended_with_newline && n as u64 >= cap) {
            return Err(ProtoError::FrameTooLarge {
                limit: max_bytes,
                actual: buf.len(),
            });
        }

        if buf.iter().all(|b| b.is_ascii_whitespace()) {
            if !ended_with_newline {
                return Ok(None);
            }
            continue;
        }

        let decoded: T = serde_json::from_slice(&buf)?;
        return Ok(Some(decoded));
    }
}

/// Synchronous NDJSON JSON-RPC 2.0 client over a Unix domain socket.
pub struct UnixRpcClient {
    reader: BufReader<UnixStream>,
    next_id: AtomicI64,
}

impl UnixRpcClient {
    /// Connect to a Unix domain socket path.
    pub fn connect(path: impl AsRef<Path>) -> Result<Self, ProtoError> {
        let stream = UnixStream::connect(path)?;
        Ok(Self::from_stream(stream))
    }

    /// Wrap an already-connected `UnixStream`.
    pub fn from_stream(stream: UnixStream) -> Self {
        Self {
            reader: BufReader::new(stream),
            next_id: AtomicI64::new(1),
        }
    }

    /// Configure both read and write timeouts on the underlying socket.
    pub fn set_timeout(&mut self, timeout: Option<Duration>) -> Result<(), ProtoError> {
        let stream = self.reader.get_mut();
        stream.set_read_timeout(timeout)?;
        stream.set_write_timeout(timeout)?;
        Ok(())
    }

    /// Send a raw `RpcRequest` and wait for its matching `RpcResponse`.
    pub fn send_raw(&mut self, request: &RpcRequest) -> Result<RpcResponse, ProtoError> {
        write_ndjson(self.reader.get_mut(), request)?;
        let resp: RpcResponse = read_ndjson(&mut self.reader)?.ok_or(ProtoError::UnexpectedEof)?;
        if let Some(req_id) = &request.id
            && &resp.id != req_id
        {
            return Err(ProtoError::Protocol(format!(
                "response id mismatch: expected {req_id}, got {}",
                resp.id
            )));
        }
        Ok(resp)
    }

    /// Invoke a JSON-RPC method with arbitrary JSON parameters.
    pub fn call(&mut self, method: &str, params: Value) -> Result<Value, ProtoError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = RpcRequest::new(RpcId::Number(id), method, params);
        let resp = self.send_raw(&req)?;
        Ok(resp.into_result()?)
    }

    /// Invoke a JSON-RPC method with strongly typed parameters and response.
    pub fn call_typed<P: Serialize, R: DeserializeOwned>(
        &mut self,
        method: &str,
        params: &P,
    ) -> Result<R, ProtoError> {
        let params_val = serde_json::to_value(params)?;
        let raw = self.call(method, params_val)?;
        Ok(serde_json::from_value(raw)?)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::os::unix::net::UnixStream;
    use std::thread;

    use serde_json::json;

    use super::*;

    #[test]
    fn ndjson_round_trip_multiple_frames() {
        let mut wire = Vec::new();
        let req1 = RpcRequest::new(1, "ping", json!({}));
        let req2 = RpcRequest::new("abc", "scene.inspect", json!({"session": "s1"}));

        write_ndjson(&mut wire, &req1).expect("write 1");
        write_ndjson(&mut wire, &req2).expect("write 2");

        let mut cursor = Cursor::new(wire);
        let got1: Option<RpcRequest> = read_ndjson(&mut cursor).expect("read 1");
        let got2: Option<RpcRequest> = read_ndjson(&mut cursor).expect("read 2");
        let got3: Option<RpcRequest> = read_ndjson(&mut cursor).expect("eof");

        assert_eq!(got1, Some(req1));
        assert_eq!(got2, Some(req2));
        assert_eq!(got3, None);
    }

    #[test]
    fn oversized_frame_rejected_on_write_and_read() {
        let big = RpcRequest::new(1, "scene.apply_ir", json!({"blob": "x".repeat(256)}));
        let mut sink = Vec::new();
        let err = write_ndjson_with_limit(&mut sink, &big, 64).expect_err("must reject write");
        assert!(matches!(err, ProtoError::FrameTooLarge { limit: 64, .. }));

        let mut oversized_wire = Vec::new();
        write_ndjson(&mut oversized_wire, &big).expect("write under default limit");

        let mut cursor = Cursor::new(oversized_wire);
        let read_err: ProtoError =
            read_ndjson_with_limit::<_, RpcRequest>(&mut cursor, 64).expect_err("must reject read");
        assert!(matches!(
            read_err,
            ProtoError::FrameTooLarge { limit: 64, .. }
        ));
    }

    #[test]
    fn oversized_unterminated_frame_rejected_without_reading_all() {
        let junk = vec![b'a'; 1024];
        let mut cursor = Cursor::new(junk);
        let err = read_ndjson_with_limit::<_, Value>(&mut cursor, 128)
            .expect_err("unterminated oversize must error");
        assert!(matches!(err, ProtoError::FrameTooLarge { limit: 128, .. }));
        assert!(cursor.position() <= 130);
    }

    #[test]
    fn unix_socket_pair_client_server_round_trip() {
        let (client_sock, server_sock) = UnixStream::pair().expect("socketpair");

        let server = thread::spawn(move || {
            let mut reader = BufReader::new(server_sock);
            while let Some(req) = read_ndjson::<_, RpcRequest>(&mut reader).expect("read req") {
                let id = req.id.unwrap_or(RpcId::Null);
                let resp = if req.method == "ping" {
                    RpcResponse::ok(id, json!({"ok": true, "echo": req.params}))
                } else {
                    RpcResponse::err(id, RpcError::method_not_found(&req.method))
                };
                write_ndjson(reader.get_mut(), &resp).expect("write resp");
            }
        });

        let mut client = UnixRpcClient::from_stream(client_sock);
        let pong = client
            .call("ping", json!({"session": "s1"}))
            .expect("ping ok");
        assert_eq!(pong["ok"], json!(true));
        assert_eq!(pong["echo"]["session"], json!("s1"));

        let err = client
            .call("nope.method", json!({}))
            .expect_err("unknown method");
        assert!(matches!(
            err,
            ProtoError::Rpc(RpcError { code: -32601, .. })
        ));

        drop(client);
        server.join().expect("server thread");
    }
}
