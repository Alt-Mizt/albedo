//! Multi-tenant resident Blender worker supervisor and macOS Unified Memory arbiter.

pub mod daemon;
pub mod discovery;
pub mod lease;
pub mod memory;
pub mod metrics;

use std::path::PathBuf;

use thiserror::Error;

pub use daemon::{
    ArbiterDaemon, DEFAULT_MAX_WORKERS, DaemonConfig, DaemonHandle, MAX_WORKERS_LIMIT,
    WorkerCommand, default_max_workers, install_signal_handlers,
};
pub use discovery::{
    default_store_dir, discover_blender_bin, discover_metalfx_bin, discover_worker_dir,
    resolve_worker_entry,
};
pub use lease::{
    ANONYMOUS_AGENT_ID, LeaseManager, MAX_LEASE_TTL_SECS, extract_caller_agent_id,
    extract_mutation_targets, format_lease_conflict_error,
};
pub use memory::{
    AdmissionDecision, MemoryGuard, MemoryPolicy, estimate_request_extra_bytes, is_heavy_method,
    process_phys_footprint_bytes, system_total_ram_bytes,
};
pub use metrics::LatencyTracker;

/// Errors returned by the Albedo arbiter control plane.
#[derive(Debug, Error)]
pub enum ArbiterError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("protocol error: {0}")]
    Proto(#[from] albedo_proto::ProtoError),
    #[error("store error: {0}")]
    Store(#[from] albedo_store::StoreError),
    #[error("invalid memory policy: {0}")]
    InvalidMemoryPolicy(String),
    #[error("invalid worker pool configuration: {0}")]
    InvalidWorkerPool(String),
    #[error("failed to query process memory for pid {pid}: {message}")]
    MemoryTelemetry { pid: u32, message: String },
    #[error("worker startup failed: {0}")]
    WorkerStartup(String),
    #[error("worker entrypoint not found in {0}")]
    WorkerEntryNotFound(PathBuf),
    #[error("blender binary not found; pass --blender or set ALBEDO_BLENDER")]
    BlenderNotFound,
}
