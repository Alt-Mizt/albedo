//! Wire protocol types and NDJSON JSON-RPC 2.0 framing for Albedo.

pub mod framing;
pub mod rpc;
pub mod types;

pub use framing::{
    MAX_FRAME_BYTES, ProtoError, UnixRpcClient, default_socket_path, read_ndjson,
    read_ndjson_with_limit, write_ndjson, write_ndjson_with_limit,
};
pub use rpc::{
    ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_INVALID_REQUEST, ERR_MEMORY_BUDGET, ERR_METHOD_NOT_FOUND,
    ERR_PARSE, ERR_SESSION_NOT_FOUND, ERR_WORKER_ERROR, ERR_WORKER_UNAVAILABLE, JSONRPC_VERSION,
    RpcError, RpcId, RpcRequest, RpcResponse,
};
pub use types::*;
