//! Typed JSON-RPC 2.0 request, response, error, and ID definitions.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// JSON-RPC 2.0 protocol version string.
pub const JSONRPC_VERSION: &str = "2.0";

/// Standard JSON-RPC 2.0 parse error.
pub const ERR_PARSE: i32 = -32700;
/// Standard JSON-RPC 2.0 invalid request error.
pub const ERR_INVALID_REQUEST: i32 = -32600;
/// Standard JSON-RPC 2.0 method not found error.
pub const ERR_METHOD_NOT_FOUND: i32 = -32601;
/// Standard JSON-RPC 2.0 invalid params error.
pub const ERR_INVALID_PARAMS: i32 = -32602;
/// Standard JSON-RPC 2.0 internal error.
pub const ERR_INTERNAL: i32 = -32603;

/// Generic worker execution error.
pub const ERR_WORKER_ERROR: i32 = -32000;
/// Request rejected because physical memory usage crossed the configured budget.
pub const ERR_MEMORY_BUDGET: i32 = -32010;
/// Request rejected due to an active object/session lease conflict held by another agent.
pub const ERR_LEASE_CONFLICT: i32 = -32011;
/// Referenced session does not exist in the worker.
pub const ERR_SESSION_NOT_FOUND: i32 = -32012;
/// Resident worker is unavailable, starting, or crashed mid-request.
pub const ERR_WORKER_UNAVAILABLE: i32 = -32013;

/// JSON-RPC 2.0 request/response identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RpcId {
    Number(i64),
    String(String),
    Null,
}

impl From<i64> for RpcId {
    fn from(value: i64) -> Self {
        Self::Number(value)
    }
}

impl From<u64> for RpcId {
    fn from(value: u64) -> Self {
        Self::Number(value.min(i64::MAX as u64) as i64)
    }
}

impl From<i32> for RpcId {
    fn from(value: i32) -> Self {
        Self::Number(i64::from(value))
    }
}

impl From<String> for RpcId {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for RpcId {
    fn from(value: &str) -> Self {
        Self::String(value.to_owned())
    }
}

impl fmt::Display for RpcId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(n) => write!(f, "{n}"),
            Self::String(s) => f.write_str(s),
            Self::Null => f.write_str("null"),
        }
    }
}

fn default_params() -> Value {
    Value::Object(serde_json::Map::new())
}

/// JSON-RPC 2.0 request (or notification when `id` is `None`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcRequest {
    pub jsonrpc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<RpcId>,
    pub method: String,
    #[serde(default = "default_params")]
    pub params: Value,
}

impl RpcRequest {
    /// Construct a new JSON-RPC 2.0 request with an explicit `id`.
    pub fn new(id: impl Into<RpcId>, method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(id.into()),
            method: method.into(),
            params,
        }
    }

    /// Construct a JSON-RPC 2.0 notification (no `id`, no response expected).
    pub fn notification(method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: None,
            method: method.into(),
            params,
        }
    }

    /// Construct a request by serializing strongly typed parameters.
    pub fn with_typed_params<P: Serialize>(
        id: impl Into<RpcId>,
        method: impl Into<String>,
        params: &P,
    ) -> Result<Self, serde_json::Error> {
        let value = serde_json::to_value(params)?;
        Ok(Self::new(id, method, value))
    }

    /// Return whether this request is a notification (omits `id`).
    pub fn is_notification(&self) -> bool {
        self.id.is_none()
    }

    /// Validate structural JSON-RPC 2.0 invariants.
    pub fn validate(&self) -> Result<(), RpcError> {
        if self.jsonrpc != JSONRPC_VERSION {
            return Err(RpcError::invalid_request(format!(
                "unsupported jsonrpc version: {:?}",
                self.jsonrpc
            )));
        }
        if self.method.trim().is_empty() {
            return Err(RpcError::invalid_request("method must not be empty"));
        }
        Ok(())
    }
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl RpcError {
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }

    pub fn with_data(code: i32, message: impl Into<String>, data: Value) -> Self {
        Self {
            code,
            message: message.into(),
            data: Some(data),
        }
    }

    pub fn parse_error(message: impl Into<String>) -> Self {
        Self::new(ERR_PARSE, message)
    }

    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(ERR_INVALID_REQUEST, message)
    }

    pub fn method_not_found(method: &str) -> Self {
        Self::new(ERR_METHOD_NOT_FOUND, format!("method not found: {method}"))
    }

    pub fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(ERR_INVALID_PARAMS, message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(ERR_INTERNAL, message)
    }

    pub fn memory_budget(message: impl Into<String>, data: Value) -> Self {
        Self::with_data(ERR_MEMORY_BUDGET, message, data)
    }

    pub fn lease_conflict(message: impl Into<String>, data: Value) -> Self {
        Self::with_data(ERR_LEASE_CONFLICT, message, data)
    }

    pub fn worker_unavailable(message: impl Into<String>) -> Self {
        Self::new(ERR_WORKER_UNAVAILABLE, message)
    }

    pub fn session_not_found(session: &str) -> Self {
        Self::new(
            ERR_SESSION_NOT_FOUND,
            format!("session not found: {session}"),
        )
    }
}

impl fmt::Display for RpcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON-RPC error {}: {}", self.code, self.message)
    }
}

impl std::error::Error for RpcError {}

/// JSON-RPC 2.0 response envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcResponse {
    pub jsonrpc: String,
    pub id: RpcId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

impl RpcResponse {
    /// Construct a successful JSON-RPC 2.0 response.
    pub fn ok(id: impl Into<RpcId>, result: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: id.into(),
            result: Some(result),
            error: None,
        }
    }

    /// Construct a successful response from a serializable value.
    pub fn ok_typed<T: Serialize>(
        id: impl Into<RpcId>,
        result: &T,
    ) -> Result<Self, serde_json::Error> {
        Ok(Self::ok(id, serde_json::to_value(result)?))
    }

    /// Construct an error JSON-RPC 2.0 response.
    pub fn err(id: impl Into<RpcId>, error: RpcError) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: id.into(),
            result: None,
            error: Some(error),
        }
    }

    pub fn is_ok(&self) -> bool {
        self.error.is_none() && self.result.is_some()
    }

    pub fn is_err(&self) -> bool {
        self.error.is_some()
    }

    /// Consume the response into a standard `Result<Value, RpcError>`.
    pub fn into_result(self) -> Result<Value, RpcError> {
        if let Some(err) = self.error {
            Err(err)
        } else {
            Ok(self.result.unwrap_or(Value::Null))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn request_round_trip_and_validation() {
        let req = RpcRequest::new(42, "verify", json!({"session": "s1", "ground_z": 0.0}));
        req.validate().expect("valid request");
        let encoded = serde_json::to_string(&req).expect("serialize");
        let decoded: RpcRequest = serde_json::from_str(&encoded).expect("deserialize");
        assert_eq!(decoded, req);
        assert!(!decoded.is_notification());
    }

    #[test]
    fn notification_omits_id() {
        let notif = RpcRequest::notification("notifications/initialized", json!({}));
        let encoded = serde_json::to_string(&notif).expect("serialize");
        assert!(!encoded.contains("\"id\""));
        let decoded: RpcRequest = serde_json::from_str(&encoded).expect("deserialize");
        assert!(decoded.is_notification());
    }

    #[test]
    fn response_ok_and_error_round_trip() {
        let ok = RpcResponse::ok("req-1", json!({"ok": true}));
        let ok_dec: RpcResponse =
            serde_json::from_str(&serde_json::to_string(&ok).expect("ser")).expect("de");
        assert!(ok_dec.is_ok());
        assert_eq!(ok_dec.into_result().expect("res"), json!({"ok": true}));

        let err = RpcResponse::err(
            7,
            RpcError::memory_budget("hard watermark exceeded", json!({"limit_bytes": 100})),
        );
        let err_dec: RpcResponse =
            serde_json::from_str(&serde_json::to_string(&err).expect("ser")).expect("de");
        assert!(err_dec.is_err());
        let e = err_dec.into_result().expect_err("must be error");
        assert_eq!(e.code, ERR_MEMORY_BUDGET);
        assert_eq!(e.data, Some(json!({"limit_bytes": 100})));
    }

    #[test]
    fn invalid_request_rejected() {
        let bad_version = RpcRequest {
            jsonrpc: "1.0".into(),
            id: Some(RpcId::Number(1)),
            method: "ping".into(),
            params: json!({}),
        };
        assert_eq!(
            bad_version.validate().expect_err("bad version").code,
            ERR_INVALID_REQUEST
        );

        let empty_method = RpcRequest::new(1, "   ", json!({}));
        assert_eq!(
            empty_method.validate().expect_err("empty method").code,
            ERR_INVALID_REQUEST
        );
    }
}
