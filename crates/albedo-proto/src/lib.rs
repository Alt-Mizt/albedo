//! Wire protocol types, NDJSON JSON-RPC 2.0 framing, and zero-copy SHM frames for Albedo.

pub mod framing;
pub mod rpc;
pub mod shm;
pub mod types;

pub use framing::{
    MAX_FRAME_BYTES, ProtoError, UnixRpcClient, default_socket_path, read_ndjson,
    read_ndjson_with_limit, write_ndjson, write_ndjson_with_limit,
};
pub use rpc::{
    ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_INVALID_REQUEST, ERR_LEASE_CONFLICT, ERR_MEMORY_BUDGET,
    ERR_METHOD_NOT_FOUND, ERR_PARSE, ERR_SESSION_NOT_FOUND, ERR_WORKER_ERROR,
    ERR_WORKER_UNAVAILABLE, JSONRPC_VERSION, RpcError, RpcId, RpcRequest, RpcResponse,
};
pub use shm::{
    MAX_SHM_CHANNELS, MAX_SHM_DIMENSION, MAX_SHM_PAYLOAD_BYTES, SHM_DTYPE_F32, SHM_DTYPE_U8,
    SHM_HEADER_SIZE, SHM_MAGIC, ShmDtype, ShmError, ShmFrame, ShmFrameHeader, default_shm_dir,
};
pub use types::*;
