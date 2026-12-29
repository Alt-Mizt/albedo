//! Multi-tenant resident Blender worker supervisor and Unix-socket JSON-RPC daemon.

mod preemption;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use albedo_proto::{
    ArbiterStatus, DEFAULT_SESSION, ERR_METHOD_NOT_FOUND, LeaseAcquireParams, LeaseListParams,
    LeaseReleaseParams, METHOD_AGENT_OPTIMIZE_UNTIL, METHOD_ALBEDO_STATUS, METHOD_ARBITER_STATUS,
    METHOD_BRANCH_BISECT, METHOD_BRANCH_CHECKOUT, METHOD_BRANCH_DIFF, METHOD_BRANCH_SNAPSHOT,
    METHOD_EXPORT, METHOD_GC, METHOD_HEALTH, METHOD_LEASE_ACQUIRE, METHOD_LEASE_LIST,
    METHOD_LEASE_RELEASE, METHOD_MEMORY_EVICT, METHOD_PING, METHOD_RENDER, METHOD_RENDER_LOOKDEV,
    METHOD_RENDER_RELIGHT_BATCH, METHOD_RENDER_RESIDUAL_EDIT, METHOD_RENDER_ROI,
    METHOD_RENDER_SEQUENCE, METHOD_RENDER_TURBO, METHOD_SCENE_APPLY_IR, METHOD_SCENE_COMPRESS,
    METHOD_SCENE_IMPACT, METHOD_SCENE_INSPECT, METHOD_SCENE_MEMORY_AUDIT, METHOD_SCENE_SKELETON,
    METHOD_SESSION_CLOSE, METHOD_SESSION_OPEN, METHOD_SOLVE_CONSTRAINTS,
    METHOD_SOLVE_DIFFERENTIABLE, METHOD_SOLVE_LIGHTING, METHOD_STORE_COMMITS, METHOD_STORE_DIFF,
    METHOD_STORE_GC, METHOD_VERIFY, MemoryStatus, ProtoError, RpcError, RpcId, RpcRequest,
    RpcResponse, RpcTimingTelemetry, SessionStats, UnixRpcClient, WorkerPoolSummary, read_ndjson,
    write_ndjson,
};
use albedo_store::{AlbedoStore, BlobHash};
use serde_json::{Value, json};

use crate::ArbiterError;
use crate::discovery::{discover_metalfx_bin, discover_metalfx_bin_in_ancestors};
use crate::lease::{
    LeaseManager, extract_caller_agent_id, extract_mutation_targets, format_lease_conflict_error,
};
use crate::memory::{
    AdmissionDecision, MemoryGuard, MemoryPolicy, estimate_request_extra_bytes, is_heavy_method,
};
use crate::metrics::LatencyTracker;

static GLOBAL_SHUTDOWN: AtomicBool = AtomicBool::new(false);
static WORKER_SOCK_SEQ: AtomicU64 = AtomicU64::new(0);

/// Control-plane synthetic session key so status/health/lease RPCs never wait behind session renders.
const CONTROL_SESSION_KEY: &str = "__control__";
/// Maximum consecutive higher-priority dispatches before promoting a waiting lower-priority session.
const MAX_CONSECUTIVE_HIGHER_PRIORITY: usize = 4;
/// Wait-age threshold after which a waiting lower-priority session is promoted to prevent starvation.
const STARVATION_AGE_THRESHOLD: Duration = Duration::from_millis(250);
/// Maximum cached entries in the revision-checked read-only arbiter cache.
const MAX_READ_CACHE_ENTRIES: usize = 256;
/// Maximum allowed frame count in a single `render.sequence` request (matches worker `MAX_SEQUENCE_FRAMES`).
const MAX_SEQUENCE_FRAMES: u64 = 10_000;
/// Host RAM threshold (`<= 12 GiB`) for auto-enabling `CYCLES_ALBEDO_HALF_FLOAT_TEXTURES=1`.
const HALF_FLOAT_TEX_RAM_THRESHOLD_BYTES: u64 = 12 * 1024 * 1024 * 1024;
/// Default bounded worker pool size (safe default for 8 GB Macs).
pub const DEFAULT_MAX_WORKERS: usize = 2;
/// Maximum configurable worker pool size.
pub const MAX_WORKERS_LIMIT: usize = 8;
/// Maximum time to wait for checkpoint export/snapshot RPCs when evicting an idle private worker.
const EVICT_CHECKPOINT_TIMEOUT: Duration = Duration::from_secs(10);
/// Default max worker count for a host RAM size.
pub fn default_max_workers(_total_ram_bytes: u64) -> usize {
    DEFAULT_MAX_WORKERS
}

fn next_worker_socket_path() -> PathBuf {
    let seq = WORKER_SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
    // SAFETY: `geteuid` has no preconditions.
    let uid = unsafe { libc::geteuid() };
    let pid = std::process::id();
    PathBuf::from(format!("/tmp/albedo-worker-{uid}-{pid}-{seq}.sock"))
}

extern "C" fn handle_termination_signal(_sig: libc::c_int) {
    GLOBAL_SHUTDOWN.store(true, Ordering::SeqCst);
}

/// Install async-signal-safe `SIGINT` and `SIGTERM` handlers for graceful daemon shutdown.
pub fn install_signal_handlers() -> Result<(), ArbiterError> {
    GLOBAL_SHUTDOWN.store(false, Ordering::SeqCst);
    // SAFETY: `handle_termination_signal` only stores to an `AtomicBool`, which is async-signal-safe.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handle_termination_signal as *const () as usize;
        sa.sa_flags = 0;
        libc::sigemptyset(&raw mut sa.sa_mask);

        if libc::sigaction(libc::SIGINT, &raw const sa, std::ptr::null_mut()) != 0 {
            return Err(ArbiterError::Io(std::io::Error::last_os_error()));
        }
        if libc::sigaction(libc::SIGTERM, &raw const sa, std::ptr::null_mut()) != 0 {
            return Err(ArbiterError::Io(std::io::Error::last_os_error()));
        }
    }
    Ok(())
}

/// Return whether a registered `SIGINT`/`SIGTERM` signal requested shutdown.
pub fn global_shutdown_requested() -> bool {
    GLOBAL_SHUTDOWN.load(Ordering::SeqCst)
}

/// How the arbiter spawns its single resident worker process.
#[derive(Debug, Clone)]
pub enum WorkerCommand {
    /// Standard headless Blender 5.2 worker launch.
    Blender {
        blender_bin: PathBuf,
        worker_entry: PathBuf,
        worker_dir: Option<PathBuf>,
    },
    /// Custom command launch (primarily for lightweight mock workers in tests).
    Custom { program: PathBuf, args: Vec<String> },
}

/// Configuration for [`ArbiterDaemon`].
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub client_socket: PathBuf,
    pub worker_socket: Option<PathBuf>,
    pub worker_command: WorkerCommand,
    pub store_dir: PathBuf,
    pub memory_policy: MemoryPolicy,
    /// Optional RAM override used by tests to exercise watermarks deterministically.
    pub override_total_ram_bytes: Option<u64>,
    /// Maximum resident worker processes allowed in the bounded pool (`1..=8`).
    pub max_workers: usize,
    pub worker_ready_timeout: Duration,
    pub worker_request_timeout: Duration,
    pub respect_signals: bool,
    pub verbose: bool,
}

impl DaemonConfig {
    pub fn resolved_worker_socket(&self) -> PathBuf {
        if let Some(path) = &self.worker_socket {
            return path.clone();
        }
        next_worker_socket_path()
    }
}

/// Running daemon handle supporting clean programmatic shutdown.
pub struct DaemonHandle {
    client_socket: PathBuf,
    worker_socket: PathBuf,
    stop_flag: Arc<AtomicBool>,
    shared: Arc<SharedState>,
    pool: Arc<WorkerPool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl DaemonHandle {
    pub fn client_socket(&self) -> &Path {
        &self.client_socket
    }

    pub fn worker_socket(&self) -> &Path {
        &self.worker_socket
    }

    pub fn worker_pid(&self) -> Option<u32> {
        self.pool.primary_worker_pid()
    }

    /// Return all active worker PIDs currently supervised by the pool.
    pub fn worker_pids(&self) -> Vec<u32> {
        self.pool.worker_pids()
    }

    /// Block until a shutdown signal (`SIGINT`/`SIGTERM`) or programmatic stop is triggered.
    pub fn wait_until_shutdown(mut self) {
        while !self.stop_flag.load(Ordering::Acquire)
            && !(self.shared.respect_signals && global_shutdown_requested())
        {
            thread::sleep(Duration::from_millis(50));
        }
        self.shutdown();
    }

    /// Gracefully stop the accept loop, reap all resident workers, and remove socket files.
    pub fn shutdown(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);

        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }

        // Wait briefly for in-flight client handlers to finish writing responses.
        let wait_start = Instant::now();
        while self.shared.active_connections.load(Ordering::Acquire) > 0
            && wait_start.elapsed() < Duration::from_secs(2)
        {
            thread::sleep(Duration::from_millis(15));
        }

        // Shut down all active workers in the bounded pool.
        self.pool.shutdown();

        let _ = fs::remove_file(&self.client_socket);
        let _ = fs::remove_file(&self.worker_socket);
    }
}

impl Drop for DaemonHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct SessionMetricsInternal {
    requests: u64,
    total_exec_ms: f64,
    max_wait_ms: f64,
    edit_latency: LatencyTracker,
}

impl Default for SessionMetricsInternal {
    fn default() -> Self {
        Self {
            requests: 0,
            total_exec_ms: 0.0,
            max_wait_ms: 0.0,
            edit_latency: LatencyTracker::default(),
        }
    }
}

struct SharedState {
    fair_gpu: bool,
    ledger: Mutex<preemption::Ledger>,
    jobs: preemption::Jobs,
    daemon_pid: u32,
    worker_pid: AtomicU32,
    worker_restarts: AtomicU64,
    total_requests: AtomicU64,
    active_requests: AtomicUsize,
    active_connections: AtomicUsize,
    rejected_memory_requests: AtomicU64,
    evictions_triggered: AtomicU64,
    read_cache_hits: AtomicU64,
    scheduler_fair_enqueued: AtomicU64,
    coalesced_requests: AtomicU64,
    interrupted_sequences: AtomicU64,
    started_at: Instant,
    socket_path: String,
    respect_signals: bool,
    latency: Mutex<LatencyTracker>,
    queue_wait_latency: Mutex<LatencyTracker>,
    exec_latency: Mutex<LatencyTracker>,
    last_timing: Mutex<RpcTimingTelemetry>,
    session_metrics: Mutex<BTreeMap<String, SessionMetricsInternal>>,
    read_cache: Arc<ReadOnlyCache>,
}

impl SharedState {
    fn elapsed_ms(&self) -> u64 {
        self.started_at.elapsed().as_millis().min(u64::MAX as u128) as u64
    }

    fn record_timing(
        &self,
        session: &str,
        method: &str,
        enqueued_at: Instant,
        dequeued_at: Instant,
        completed_at: Instant,
    ) -> RpcTimingTelemetry {
        let queue_wait_ms = dequeued_at
            .saturating_duration_since(enqueued_at)
            .as_secs_f64()
            * 1000.0;
        let exec_ms = completed_at
            .saturating_duration_since(dequeued_at)
            .as_secs_f64()
            * 1000.0;
        let total_ms = completed_at
            .saturating_duration_since(enqueued_at)
            .as_secs_f64()
            * 1000.0;
        let timing = RpcTimingTelemetry {
            queue_wait_ms,
            exec_ms,
            total_ms,
        };

        if let Ok(mut tracker) = self.latency.lock() {
            tracker.record_ms(total_ms);
        }
        if let Ok(mut tracker) = self.queue_wait_latency.lock() {
            tracker.record_ms(queue_wait_ms);
        }
        if let Ok(mut tracker) = self.exec_latency.lock() {
            tracker.record_ms(exec_ms);
        }

        let is_status_method = matches!(method, METHOD_ARBITER_STATUS | METHOD_ALBEDO_STATUS);
        if let Ok(mut last) = self.last_timing.lock()
            && (!is_status_method || last.total_ms == 0.0)
        {
            *last = timing.clone();
        }

        if session != CONTROL_SESSION_KEY
            && !is_status_method
            && let Ok(mut map) = self.session_metrics.lock()
        {
            let entry = map.entry(session.to_owned()).or_default();
            entry.requests = entry.requests.saturating_add(1);
            entry.total_exec_ms += exec_ms;
            if queue_wait_ms > entry.max_wait_ms {
                entry.max_wait_ms = queue_wait_ms;
            }
            if is_interactive_edit_method(method) {
                entry.edit_latency.record_ms(total_ms);
            }
        }
        timing
    }

    fn snapshot_session_stats(&self) -> (BTreeMap<String, SessionStats>, f64) {
        let Ok(map) = self.session_metrics.lock() else {
            return (BTreeMap::new(), 1.0);
        };
        let mut min_avg = f64::INFINITY;
        let mut max_avg = 0.0_f64;
        let mut positive_sessions = 0usize;

        for m in map.values() {
            if m.requests > 0 {
                let avg = m.total_exec_ms / (m.requests as f64);
                if avg > 0.0 {
                    positive_sessions += 1;
                    if avg < min_avg {
                        min_avg = avg;
                    }
                    if avg > max_avg {
                        max_avg = avg;
                    }
                }
            }
        }

        let global_fairness = if positive_sessions >= 2 && min_avg > 0.0 && min_avg.is_finite() {
            max_avg / min_avg
        } else {
            1.0
        };

        let mut out = BTreeMap::new();
        for (sess, m) in map.iter() {
            let avg_exec_ms = if m.requests > 0 {
                m.total_exec_ms / (m.requests as f64)
            } else {
                0.0
            };
            let fairness_ratio = if avg_exec_ms > 0.0 && min_avg > 0.0 && min_avg.is_finite() {
                avg_exec_ms / min_avg
            } else {
                1.0
            };
            out.insert(
                sess.clone(),
                SessionStats {
                    requests: m.requests,
                    total_exec_ms: m.total_exec_ms,
                    avg_exec_ms,
                    edit_p95_ms: m.edit_latency.snapshot().p95_ms,
                    max_wait_ms: m.max_wait_ms,
                    fairness_ratio,
                },
            );
        }
        (out, global_fairness)
    }
}

fn is_interactive_edit_method(method: &str) -> bool {
    matches!(
        method,
        METHOD_SCENE_APPLY_IR | METHOD_SCENE_SKELETON | METHOD_SCENE_INSPECT | METHOD_VERIFY
    )
}

/// Scheduling priority class assigned to each incoming RPC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PriorityClass {
    /// Control-plane status, health, ping, lease, and store queries.
    Control = 0,
    /// Fast read-only scene queries, edits, verification, snapshots, and session lifecycle.
    Fast = 1,
    /// Interactive lookdev, ROI renders, constraint solves, compression, and export.
    Interactive = 2,
    /// Heavy batch renders and inverse solvers.
    Heavy = 3,
}

fn classify_priority(method: &str) -> PriorityClass {
    match method {
        METHOD_ARBITER_STATUS
        | METHOD_ALBEDO_STATUS
        | METHOD_PING
        | METHOD_HEALTH
        | METHOD_STORE_COMMITS
        | METHOD_STORE_DIFF
        | METHOD_STORE_GC
        | METHOD_LEASE_ACQUIRE
        | METHOD_LEASE_RELEASE
        | METHOD_LEASE_LIST
        | METHOD_GC
        | METHOD_MEMORY_EVICT => PriorityClass::Control,
        METHOD_SCENE_SKELETON
        | METHOD_SCENE_INSPECT
        | METHOD_SCENE_IMPACT
        | METHOD_SCENE_MEMORY_AUDIT
        | METHOD_SCENE_APPLY_IR
        | METHOD_VERIFY
        | METHOD_BRANCH_SNAPSHOT
        | METHOD_BRANCH_CHECKOUT
        | METHOD_BRANCH_DIFF
        | METHOD_SESSION_OPEN
        | METHOD_SESSION_CLOSE
        | "scene.open" => PriorityClass::Fast,
        METHOD_RENDER_LOOKDEV
        | METHOD_RENDER_ROI
        | METHOD_SOLVE_CONSTRAINTS
        | METHOD_SCENE_COMPRESS
        | METHOD_EXPORT
        | METHOD_BRANCH_BISECT => PriorityClass::Interactive,
        METHOD_RENDER
        | METHOD_RENDER_TURBO
        | METHOD_RENDER_SEQUENCE
        | METHOD_RENDER_RELIGHT_BATCH
        | METHOD_RENDER_RESIDUAL_EDIT
        | METHOD_SOLVE_LIGHTING
        | METHOD_SOLVE_DIFFERENTIABLE
        | METHOD_AGENT_OPTIMIZE_UNTIL => PriorityClass::Heavy,
        other if other.starts_with("render.") || other.starts_with("solve.") => {
            PriorityClass::Heavy
        }
        _ => PriorityClass::Fast,
    }
}

fn extract_session_id(params: &Value) -> String {
    params
        .get("session")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_SESSION)
        .to_owned()
}

fn scheduler_session_key(method: &str, params: &Value) -> String {
    if classify_priority(method) == PriorityClass::Control {
        CONTROL_SESSION_KEY.to_owned()
    } else {
        extract_session_id(params)
    }
}

fn is_read_cacheable_method(method: &str) -> bool {
    matches!(
        method,
        METHOD_SCENE_SKELETON
            | METHOD_SCENE_INSPECT
            | METHOD_SCENE_IMPACT
            | METHOD_SCENE_MEMORY_AUDIT
            | METHOD_VERIFY
    )
}

/// Return whether a method is a heavy blocking render/solver job that occupies a worker slot's
/// `heavy_in_flight` counter for busy-worker spillover load-balancing.
fn is_heavy_render_or_solver_method(method: &str) -> bool {
    matches!(
        method,
        METHOD_RENDER
            | METHOD_RENDER_TURBO
            | METHOD_RENDER_SEQUENCE
            | METHOD_RENDER_LOOKDEV
            | METHOD_RENDER_ROI
            | "render.roi"
            | METHOD_RENDER_RELIGHT_BATCH
            | METHOD_RENDER_RESIDUAL_EDIT
            | METHOD_SOLVE_LIGHTING
            | "solve.lighting"
            | METHOD_SOLVE_DIFFERENTIABLE
            | METHOD_AGENT_OPTIMIZE_UNTIL
    )
}

/// RAII guard tracking an actively executing heavy render/solver job on a worker slot.
struct HeavyInFlightGuard {
    counter: Arc<AtomicUsize>,
}

impl HeavyInFlightGuard {
    fn acquire(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self {
            counter: Arc::clone(counter),
        }
    }
}

impl Drop for HeavyInFlightGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MutationScope {
    Session(usize, String),
    Worker(usize),
    AllSessions,
}

fn extract_blend_path_param(params: &Value) -> Option<String> {
    ["blend_path", "blend", "file", "path", "filepath"]
        .iter()
        .find_map(|key| {
            params
                .get(*key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .map(|p| {
                    fs::canonicalize(p)
                        .map(|c| c.display().to_string())
                        .unwrap_or_else(|_| p.to_owned())
                })
        })
}

fn has_blend_path_param(params: &Value) -> bool {
    extract_blend_path_param(params).is_some()
}

fn extract_project_id(params: &Value) -> Option<String> {
    params
        .get("project_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn extract_isolation(params: &Value) -> Option<&'static str> {
    params
        .get("isolation")
        .and_then(Value::as_str)
        .map(str::trim)
        .and_then(|s| {
            if s.eq_ignore_ascii_case("private") {
                Some("private")
            } else if s.eq_ignore_ascii_case("shared") {
                Some("shared")
            } else {
                None
            }
        })
}

fn compute_open_project_key(session: &str, params: &Value) -> Option<String> {
    let isolation = extract_isolation(params);
    let project_id = extract_project_id(params);
    let blend_path = extract_blend_path_param(params);

    if isolation == Some("shared") && project_id.is_none() {
        return None;
    }
    let explicit_private = isolation == Some("private");
    if explicit_private {
        if let Some(pid) = project_id {
            Some(format!("project:{pid}"))
        } else {
            Some(format!("session:{session}"))
        }
    } else if let Some(pid) = project_id {
        Some(format!("project:{pid}"))
    } else {
        blend_path.map(|bp| format!("blend:{bp}"))
    }
}

fn sanitize_checkpoint_session(session: &str) -> String {
    let mut out = String::with_capacity(session.len().min(64));
    let mut modified = false;
    for ch in session.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            if out.len() < 64 {
                out.push(ch);
            } else {
                modified = true;
            }
        } else {
            if out.len() < 64 {
                out.push('_');
            }
            modified = true;
        }
    }
    if out.is_empty() {
        out.push_str("session");
        modified = true;
    }
    if modified {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for byte in session.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        format!("{out}_{:08x}", hash as u32)
    } else {
        out
    }
}

fn classify_mutation_scope(method: &str, params: &Value) -> Option<MutationScope> {
    match method {
        METHOD_ARBITER_STATUS
        | METHOD_ALBEDO_STATUS
        | METHOD_PING
        | METHOD_HEALTH
        | METHOD_STORE_COMMITS
        | METHOD_STORE_DIFF
        | METHOD_STORE_GC
        | METHOD_LEASE_ACQUIRE
        | METHOD_LEASE_RELEASE
        | METHOD_LEASE_LIST
        | METHOD_GC
        | METHOD_MEMORY_EVICT
        | METHOD_SCENE_INSPECT
        | METHOD_SCENE_SKELETON
        | METHOD_SCENE_IMPACT
        | METHOD_SCENE_MEMORY_AUDIT
        | METHOD_VERIFY
        | METHOD_BRANCH_SNAPSHOT
        | METHOD_BRANCH_DIFF
        | METHOD_EXPORT
        | "test.echo" => None,
        METHOD_SESSION_OPEN | "scene.open" => {
            // Loading any `.blend` file can invoke `bpy.ops.wm.open_mainfile`, replacing ALL
            // scenes in that Blender worker even when `reset == false` (whenever the path differs
            // from the currently loaded `.blend`).
            if has_blend_path_param(params) {
                Some(MutationScope::AllSessions)
            } else {
                Some(MutationScope::Session(0, extract_session_id(params)))
            }
        }
        // `scene.compress` mutates shared datablocks (images, meshes, orphan purge) across
        // shallow-copied sessions in the same Blender worker process.
        METHOD_SCENE_COMPRESS => Some(MutationScope::AllSessions),
        METHOD_SESSION_CLOSE
        | METHOD_SCENE_APPLY_IR
        | METHOD_BRANCH_CHECKOUT
        | METHOD_BRANCH_BISECT
        | METHOD_SOLVE_LIGHTING
        | METHOD_SOLVE_CONSTRAINTS
        | METHOD_SOLVE_DIFFERENTIABLE
        | METHOD_AGENT_OPTIMIZE_UNTIL
        | METHOD_RENDER_RESIDUAL_EDIT => {
            Some(MutationScope::Session(0, extract_session_id(params)))
        }
        METHOD_RENDER
        | METHOD_RENDER_ROI
        | "render.roi"
        | METHOD_RENDER_TURBO
        | METHOD_RENDER_SEQUENCE
        | METHOD_RENDER_LOOKDEV
        | METHOD_RENDER_RELIGHT_BATCH => {
            let mutates = params.get("curve_shape").is_some()
                || params.get("mutate").and_then(Value::as_bool) == Some(true);
            if mutates {
                Some(MutationScope::Session(0, extract_session_id(params)))
            } else {
                None
            }
        }
        other if other.starts_with("render.") => {
            let mutates = params.get("curve_shape").is_some()
                || params.get("mutate").and_then(Value::as_bool) == Some(true);
            if mutates {
                Some(MutationScope::Session(0, extract_session_id(params)))
            } else {
                None
            }
        }
        other if other.starts_with("solve.") || other.starts_with("solve_") => {
            Some(MutationScope::Session(0, extract_session_id(params)))
        }
        _ => Some(MutationScope::Session(0, extract_session_id(params))),
    }
}

fn scope_for_worker(scope: MutationScope, worker_id: usize) -> MutationScope {
    match scope {
        MutationScope::AllSessions => MutationScope::Worker(worker_id),
        MutationScope::Session(_, sess) => MutationScope::Session(worker_id, sess),
        MutationScope::Worker(_) => MutationScope::Worker(worker_id),
    }
}

/// Canonicalize a JSON value recursively by sorting object keys deterministically.
fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = map
                .iter()
                .map(|(k, v)| (k.clone(), canonicalize_json(v)))
                .collect();
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

fn canonical_params_key(
    session_id: &str,
    method: &str,
    params: &Value,
    share_inspections: bool,
) -> (u64, String) {
    let mut normalized = canonicalize_json(params);
    if let Value::Object(ref mut map) = normalized {
        map.insert("session".to_owned(), Value::String(session_id.to_owned()));
        map.remove("bypass_cache");
        // Only the built-in scene inspector has this caller-independent contract.
        // Preserve the original RPC and all identity fields for permission checks.
        // Unknown options, custom workers and every mutation keep their own keys.
        if share_inspections
            && method == METHOD_SCENE_INSPECT
            && map.get("agent_id").is_some_and(Value::is_string)
            && map
                .keys()
                .all(|k| matches!(k.as_str(), "session" | "agent_id" | "include_materials"))
        {
            map.remove("agent_id");
        }
    }
    let serialized = serde_json::to_string(&normalized).unwrap_or_else(|_| "{}".to_owned());
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in method.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash ^= 0xff;
    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    for byte in serialized.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (hash, serialized)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ReadCacheKey {
    worker_id: usize,
    session_id: String,
    scene_revision: u64,
    method: String,
    params_hash: u64,
}

#[derive(Debug, Clone)]
struct ReadCacheEntry {
    canonical_params: String,
    response: Value,
}

#[derive(Default)]
struct ReadCacheState {
    revisions: HashMap<(usize, String), u64>,
    worker_revisions: HashMap<usize, u64>,
    global_revision: u64,
    pending_by_session: HashMap<(usize, String), usize>,
    pending_by_worker: HashMap<usize, usize>,
    pending_global: usize,
    entries: HashMap<ReadCacheKey, ReadCacheEntry>,
    order: VecDeque<ReadCacheKey>,
}

/// Thread-safe revision-checked response cache for pure read queries
/// (`scene.skeleton`, `scene.inspect`, `scene.impact`, `scene.memory_audit`, `verify`).
struct ReadOnlyCache {
    inner: Mutex<ReadCacheState>,
    share_inspections: AtomicBool,
}

impl ReadOnlyCache {
    fn new(share_inspections: bool) -> Self {
        Self {
            inner: Mutex::new(ReadCacheState::default()),
            share_inspections: AtomicBool::new(share_inspections),
        }
    }

    fn current_revision_locked(state: &ReadCacheState, worker_id: usize, session_id: &str) -> u64 {
        let sess_rev = state
            .revisions
            .get(&(worker_id, session_id.to_owned()))
            .copied()
            .unwrap_or(0);
        let worker_rev = state.worker_revisions.get(&worker_id).copied().unwrap_or(0);
        sess_rev.max(worker_rev).max(state.global_revision)
    }

    fn current_revision(&self, worker_id: usize, session_id: &str) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        Self::current_revision_locked(&guard, worker_id, session_id)
    }

    /// Lookup a cached response only if no mutating RPC is queued/in-flight for `(worker_id, session_id)`
    /// and the entry matches the current `scene_revision`.
    fn lookup_if_clean(
        &self,
        worker_id: usize,
        session_id: &str,
        method: &str,
        params: &Value,
    ) -> Option<Value> {
        let (params_hash, canonical_params) = canonical_params_key(
            session_id,
            method,
            params,
            self.share_inspections.load(Ordering::Acquire),
        );
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if guard.pending_global > 0
            || guard
                .pending_by_worker
                .get(&worker_id)
                .copied()
                .unwrap_or(0)
                > 0
            || guard
                .pending_by_session
                .get(&(worker_id, session_id.to_owned()))
                .copied()
                .unwrap_or(0)
                > 0
        {
            return None;
        }
        let rev = Self::current_revision_locked(&guard, worker_id, session_id);
        let key = ReadCacheKey {
            worker_id,
            session_id: session_id.to_owned(),
            scene_revision: rev,
            method: method.to_owned(),
            params_hash,
        };
        guard
            .entries
            .get(&key)
            .filter(|e| e.canonical_params == canonical_params)
            .map(|e| e.response.clone())
    }

    /// Lookup at current revision from the serialized dispatcher thread (already ordered after prior mutations).
    fn lookup_at_current_rev(
        &self,
        worker_id: usize,
        session_id: &str,
        method: &str,
        params: &Value,
    ) -> Option<Value> {
        let (params_hash, canonical_params) = canonical_params_key(
            session_id,
            method,
            params,
            self.share_inspections.load(Ordering::Acquire),
        );
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let rev = Self::current_revision_locked(&guard, worker_id, session_id);
        let key = ReadCacheKey {
            worker_id,
            session_id: session_id.to_owned(),
            scene_revision: rev,
            method: method.to_owned(),
            params_hash,
        };
        guard
            .entries
            .get(&key)
            .filter(|e| e.canonical_params == canonical_params)
            .map(|e| e.response.clone())
    }

    /// Insert a response only if `expected_revision` still matches the session's live revision.
    fn insert_if_revision_matches(
        &self,
        worker_id: usize,
        session_id: &str,
        expected_revision: u64,
        method: &str,
        params: &Value,
        response: Value,
    ) {
        let (params_hash, canonical_params) = canonical_params_key(
            session_id,
            method,
            params,
            self.share_inspections.load(Ordering::Acquire),
        );
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let current_rev = Self::current_revision_locked(&guard, worker_id, session_id);
        if current_rev != expected_revision {
            return;
        }
        let key = ReadCacheKey {
            worker_id,
            session_id: session_id.to_owned(),
            scene_revision: expected_revision,
            method: method.to_owned(),
            params_hash,
        };
        if !guard.entries.contains_key(&key) {
            while guard.entries.len() >= MAX_READ_CACHE_ENTRIES {
                let Some(evict_key) = guard.order.pop_front() else {
                    break;
                };
                guard.entries.remove(&evict_key);
            }
            guard.order.push_back(key.clone());
        }
        guard.entries.insert(
            key,
            ReadCacheEntry {
                canonical_params,
                response,
            },
        );
    }

    fn begin_mutation(self: &Arc<Self>, scope: MutationScope) -> MutationGuard {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        match &scope {
            MutationScope::AllSessions => {
                guard.pending_global = guard.pending_global.saturating_add(1);
                guard.entries.clear();
                guard.order.clear();
            }
            MutationScope::Worker(wid) => {
                let count = guard.pending_by_worker.entry(*wid).or_insert(0);
                *count = count.saturating_add(1);
                Self::evict_worker_locked(&mut guard, *wid);
            }
            MutationScope::Session(wid, sess) => {
                let count = guard
                    .pending_by_session
                    .entry((*wid, sess.clone()))
                    .or_insert(0);
                *count = count.saturating_add(1);
                Self::evict_session_locked(&mut guard, *wid, sess);
            }
        }
        MutationGuard {
            cache: Arc::clone(self),
            scope: Some(scope),
        }
    }

    fn invalidate_session(&self, worker_id: usize, session_id: &str) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let next = Self::current_revision_locked(&guard, worker_id, session_id).saturating_add(1);
        guard
            .revisions
            .insert((worker_id, session_id.to_owned()), next);
        Self::evict_session_locked(&mut guard, worker_id, session_id);
    }

    fn invalidate_worker(&self, worker_id: usize) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let next = guard
            .worker_revisions
            .get(&worker_id)
            .copied()
            .unwrap_or(0)
            .max(guard.global_revision)
            .saturating_add(1);
        guard.worker_revisions.insert(worker_id, next);
        for ((wid, _), rev) in guard.revisions.iter_mut() {
            if *wid == worker_id {
                *rev = (*rev).max(next);
            }
        }
        Self::evict_worker_locked(&mut guard, worker_id);
    }

    #[allow(dead_code)]
    fn invalidate_all(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.global_revision = guard.global_revision.saturating_add(1);
        let new_global = guard.global_revision;
        for rev in guard.worker_revisions.values_mut() {
            *rev = (*rev).max(new_global).saturating_add(1);
        }
        for rev in guard.revisions.values_mut() {
            *rev = (*rev).max(new_global).saturating_add(1);
        }
        guard.entries.clear();
        guard.order.clear();
    }

    fn finish_mutation(&self, scope: MutationScope, bump_revision: bool) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        match scope {
            MutationScope::AllSessions => {
                guard.pending_global = guard.pending_global.saturating_sub(1);
                if bump_revision {
                    guard.global_revision = guard.global_revision.saturating_add(1);
                    let new_global = guard.global_revision;
                    for rev in guard.worker_revisions.values_mut() {
                        *rev = (*rev).max(new_global).saturating_add(1);
                    }
                    for rev in guard.revisions.values_mut() {
                        *rev = (*rev).max(new_global).saturating_add(1);
                    }
                }
                guard.entries.clear();
                guard.order.clear();
            }
            MutationScope::Worker(wid) => {
                if let Some(count) = guard.pending_by_worker.get_mut(&wid) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        guard.pending_by_worker.remove(&wid);
                    }
                }
                if bump_revision {
                    let next = guard
                        .worker_revisions
                        .get(&wid)
                        .copied()
                        .unwrap_or(0)
                        .max(guard.global_revision)
                        .saturating_add(1);
                    guard.worker_revisions.insert(wid, next);
                    for ((entry_wid, _), rev) in guard.revisions.iter_mut() {
                        if *entry_wid == wid {
                            *rev = (*rev).max(next);
                        }
                    }
                }
                Self::evict_worker_locked(&mut guard, wid);
            }
            MutationScope::Session(wid, sess) => {
                let map_key = (wid, sess.clone());
                if let Some(count) = guard.pending_by_session.get_mut(&map_key) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        guard.pending_by_session.remove(&map_key);
                    }
                }
                if bump_revision {
                    let next = Self::current_revision_locked(&guard, wid, &sess).saturating_add(1);
                    guard.revisions.insert(map_key, next);
                }
                Self::evict_session_locked(&mut guard, wid, &sess);
            }
        }
    }

    fn evict_worker_locked(state: &mut ReadCacheState, worker_id: usize) {
        state.entries.retain(|k, _| k.worker_id != worker_id);
        state.order.retain(|k| k.worker_id != worker_id);
    }

    fn evict_session_locked(state: &mut ReadCacheState, worker_id: usize, session_id: &str) {
        state
            .entries
            .retain(|k, _| !(k.worker_id == worker_id && k.session_id == session_id));
        state
            .order
            .retain(|k| !(k.worker_id == worker_id && k.session_id == session_id));
    }
}

/// RAII guard tracking an in-flight/queued mutating RPC so cache invalidation and pending counters
/// can never leak even on error, rejection, or shutdown.
struct MutationGuard {
    cache: Arc<ReadOnlyCache>,
    scope: Option<MutationScope>,
}

impl MutationGuard {
    fn complete(mut self, bump_revision: bool) {
        if let Some(scope) = self.scope.take() {
            self.cache.finish_mutation(scope, bump_revision);
        }
    }
}

impl Drop for MutationGuard {
    fn drop(&mut self) {
        if let Some(scope) = self.scope.take() {
            self.cache.finish_mutation(scope, true);
        }
    }
}

/// Pool-wide tracker of memory bytes reserved for currently executing heavy jobs across
/// all workers, preventing concurrent admission checks from oversubscribing unified RAM.
struct MemoryReservationTracker {
    in_flight_reserved_bytes: Mutex<u64>,
}

impl MemoryReservationTracker {
    fn new() -> Self {
        Self {
            in_flight_reserved_bytes: Mutex::new(0),
        }
    }

    fn current_reserved_bytes(&self) -> u64 {
        *self
            .in_flight_reserved_bytes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Atomically evaluate admission against
    /// `current_pool_footprint + in_flight_reserved_bytes + extra_bytes`.
    ///
    /// When admitted (`Allow`, or `AllowWithEvict` when `admit_on_soft` is `true`),
    /// atomically adds `extra_bytes` to `in_flight_reserved_bytes` and returns an RAII
    /// [`MemoryReservationGuard`] that releases the reservation on drop.
    fn try_admit(
        self: &Arc<Self>,
        memory_guard: &MemoryGuard,
        current_pool_footprint: u64,
        extra_bytes: u64,
        admit_on_soft: bool,
    ) -> (AdmissionDecision, u64, Option<MemoryReservationGuard>) {
        let mut reserved = self
            .in_flight_reserved_bytes
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let reserved_before = *reserved;
        let effective_current = current_pool_footprint.saturating_add(reserved_before);
        let decision = memory_guard.check_admission(effective_current, extra_bytes);
        let should_reserve = match decision {
            AdmissionDecision::Allow => true,
            AdmissionDecision::AllowWithEvict { .. } => admit_on_soft,
            AdmissionDecision::Reject { .. } => false,
        };
        if should_reserve {
            *reserved = reserved_before.saturating_add(extra_bytes);
            let guard = MemoryReservationGuard {
                tracker: Arc::clone(self),
                bytes: extra_bytes,
            };
            (decision, reserved_before, Some(guard))
        } else {
            (decision, reserved_before, None)
        }
    }
}

/// RAII guard releasing an admitted job's `extra_bytes` from [`MemoryReservationTracker`]
/// when the dispatched job finishes (whether ok, error, or panic).
struct MemoryReservationGuard {
    tracker: Arc<MemoryReservationTracker>,
    bytes: u64,
}

impl Drop for MemoryReservationGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let mut reserved = self
                .tracker
                .in_flight_reserved_bytes
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            *reserved = reserved.saturating_sub(self.bytes);
            self.bytes = 0;
        }
    }
}

/// Continuation state for an interruptible `render.sequence` executing in frame-step chunks.
struct SequenceContinuation {
    total_frames: u32,
    chunk_frames: u32,
    next_frame: u32,
    checkpoint_token: Option<Value>,
    accumulated_frames: Vec<Value>,
    last_chunk_result: Option<Value>,
    started_at: Instant,
    initial_dequeued_at: Instant,
    cleanup_shm_on_drop: bool,
    _memory_reservation: Option<MemoryReservationGuard>,
}

impl Drop for SequenceContinuation {
    fn drop(&mut self) {
        if self.cleanup_shm_on_drop {
            cleanup_sequence_shm_files(&self.accumulated_frames, None);
        }
    }
}

struct DispatchJob {
    request: RpcRequest,
    reply_tx: Option<mpsc::SyncSender<RpcResponse>>,
    session_key: String,
    priority: PriorityClass,
    /// Original client arrival timestamp (preserved across continuations for telemetry).
    enqueued_at: Instant,
    /// Scheduler-facing enqueue timestamp (reset on sequence continuation requeue so
    /// multi-chunk sequences never starve competing sessions via 250 ms aging promotion).
    sched_enqueued_at: Instant,
    mutation_guard: Option<MutationGuard>,
    sequence_cont: Option<Box<SequenceContinuation>>,
    /// Skip memory admission for internal arbiter maintenance RPCs (e.g. eviction checkpoint export).
    bypass_memory_admission: bool,
    /// Expected `session_gen` for an internal migration cleanup (`session.close` on an old worker
    /// after transactional move). `None` for normal client/maintenance jobs.
    retire_expected_gen: Option<u64>,
    /// Optional channel notified when a transactional `session.open` migration enqueues a
    /// `session.close` retirement job on the previous worker.
    retire_wait_tx: Option<mpsc::SyncSender<mpsc::Receiver<RpcResponse>>>,
}

struct SchedulerState {
    queues: HashMap<String, VecDeque<DispatchJob>>,
    rr_order: VecDeque<String>,
    consecutive_high_priority: usize,
    /// Remaining fast/control dispatches guaranteed after promoting a lower-priority job,
    /// preventing aged heavy renders from starving multiple waiting interactive edits.
    fast_burst_remaining: usize,
    queued_count: usize,
    evicting: bool,
    closed: bool,
}

/// Fair per-session round-robin scheduler with priority boost for fast RPCs, anti-starvation
/// aging/quantum, and same-session `render.lookdev` preview coalescing.
struct FairScheduler {
    state: Mutex<SchedulerState>,
    cv: Condvar,
    shared: Arc<SharedState>,
}

impl FairScheduler {
    fn new(shared: Arc<SharedState>) -> Self {
        Self {
            state: Mutex::new(SchedulerState {
                queues: HashMap::new(),
                rr_order: VecDeque::new(),
                consecutive_high_priority: 0,
                fast_burst_remaining: 0,
                queued_count: 0,
                evicting: false,
                closed: false,
            }),
            cv: Condvar::new(),
            shared,
        }
    }

    fn set_evicting(&self, evicting: bool) {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.evicting = evicting;
    }

    fn queued_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .queued_count
    }

    fn has_other_session_work(&self, session_key: &str) -> bool {
        let guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard
            .queues
            .iter()
            .any(|(k, q)| k != session_key && !q.is_empty())
    }

    /// Enqueue a new RPC job; returns `Err(job)` if the scheduler is closed or evicting.
    ///
    /// Automatically coalesces older queued (not-yet-started) `render.lookdev` preview requests
    /// from the same session when a newer `render.lookdev` arrives, immediately replying with a
    /// clean `superseded: true` status so no caller ever hangs.
    fn enqueue(&self, job: DispatchJob) -> Result<(), Box<DispatchJob>> {
        self.enqueue_inner(job, false)
    }

    /// Enqueue an internal eviction checkpoint/snapshot RPC while the slot is in `SlotState::Evicting`.
    fn enqueue_eviction(&self, job: DispatchJob) -> Result<(), Box<DispatchJob>> {
        self.enqueue_inner(job, true)
    }

    fn enqueue_inner(
        &self,
        job: DispatchJob,
        allow_while_evicting: bool,
    ) -> Result<(), Box<DispatchJob>> {
        let mut superseded_jobs: Vec<DispatchJob> = Vec::new();
        {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if guard.closed || (guard.evicting && !allow_while_evicting) {
                return Err(Box::new(job));
            }

            let session_key = job.session_key.clone();
            let allow_coalesce = job.request.method == METHOD_RENDER_LOOKDEV
                && job.request.params.get("coalesce").and_then(Value::as_bool) != Some(false);

            let is_new_session = !guard.queues.contains_key(&session_key);
            let queue = guard.queues.entry(session_key.clone()).or_default();

            if allow_coalesce {
                // Scan backwards to the most recent mutating op in this session and supersede
                // any older queued `render.lookdev` preview targeting the same scene state.
                let mut remove_indices = Vec::new();
                for (idx, existing) in queue.iter().enumerate().rev() {
                    if existing.mutation_guard.is_some() {
                        break;
                    }
                    let existing_coalesce = existing.request.method == METHOD_RENDER_LOOKDEV
                        && existing
                            .request
                            .params
                            .get("coalesce")
                            .and_then(Value::as_bool)
                            != Some(false);
                    if existing_coalesce {
                        remove_indices.push(idx);
                    }
                }
                for idx in remove_indices {
                    if let Some(old_job) = queue.remove(idx) {
                        superseded_jobs.push(old_job);
                    }
                }
            }

            queue.push_back(job);

            let removed_count = superseded_jobs.len();
            guard.queued_count = guard
                .queued_count
                .saturating_sub(removed_count)
                .saturating_add(1);
            if is_new_session {
                guard.rr_order.push_back(session_key);
            }

            self.shared
                .scheduler_fair_enqueued
                .fetch_add(1, Ordering::AcqRel);
            self.cv.notify_one();
        }

        // Send clean superseded replies outside the scheduler mutex.
        for old_job in superseded_jobs {
            let now = Instant::now();
            self.shared.total_requests.fetch_add(1, Ordering::AcqRel);
            self.shared
                .coalesced_requests
                .fetch_add(1, Ordering::AcqRel);
            let session = extract_session_id(&old_job.request.params);
            let timing = self.shared.record_timing(
                &session,
                &old_job.request.method,
                old_job.enqueued_at,
                now,
                now,
            );
            if let Some(reply_tx) = old_job.reply_tx {
                let id = old_job.request.id.clone().unwrap_or(RpcId::Null);
                let output_path = old_job
                    .request
                    .params
                    .get("output_path")
                    .cloned()
                    .unwrap_or(Value::Null);
                let resp = RpcResponse::ok(
                    id,
                    json!({
                        "ok": true,
                        "superseded": true,
                        "coalesced": true,
                        "session": session,
                        "output_path": output_path,
                        "reason": "superseded by newer render.lookdev request in same session",
                        "queue_wait_ms": timing.queue_wait_ms,
                        "exec_ms": 0.0,
                        "total_ms": timing.total_ms,
                    }),
                );
                let _ = reply_tx.send(resp);
            }
        }

        Ok(())
    }

    /// Re-insert an interruptible sequence continuation at the FRONT of its own session queue
    /// (preserving intra-session causal order) while placing its session at the BACK of `rr_order`
    /// and resetting `sched_enqueued_at` so waiting competing sessions get fair service before
    /// the next chunk.
    fn requeue_continuation(&self, mut job: DispatchJob) -> Result<(), Box<DispatchJob>> {
        job.sched_enqueued_at = Instant::now();
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if guard.closed {
            return Err(Box::new(job));
        }
        let session_key = job.session_key.clone();
        guard.rr_order.retain(|s| s != &session_key);
        let queue = guard.queues.entry(session_key.clone()).or_default();
        queue.push_front(job);
        guard.rr_order.push_back(session_key);
        guard.queued_count = guard.queued_count.saturating_add(1);
        self.cv.notify_one();
        Ok(())
    }

    /// Pop the next fair job for a worker dispatcher, atomically incrementing `in_flight`
    /// (for non-continuation jobs) and acquiring a [`HeavyInFlightGuard`] (for heavy render/solver
    /// jobs) before releasing the scheduler lock so eviction idleness and busy-worker spillover
    /// checks can never observe a transient zero gap.
    fn dequeue_for_worker(
        &self,
        worker_id: usize,
        in_flight: &AtomicUsize,
        heavy_in_flight: &Arc<AtomicUsize>,
    ) -> Option<(
        DispatchJob,
        Option<HeavyInFlightGuard>,
        Option<preemption::Charge>,
    )> {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some((job, charge)) =
                preemption::pop(&mut guard, &self.shared, worker_id, Instant::now())
            {
                if job.sequence_cont.is_none() {
                    in_flight.fetch_add(1, Ordering::AcqRel);
                }
                let heavy_guard = if is_heavy_render_or_solver_method(&job.request.method) {
                    Some(HeavyInFlightGuard::acquire(heavy_in_flight))
                } else {
                    None
                };
                return Some((job, heavy_guard, charge));
            }
            if guard.closed {
                return None;
            }
            // Device ownership may change on a different worker's dispatcher.
            // Sleep indefinitely when idle and only poll with queued work.
            guard = if guard.queued_count > 0 && self.shared.fair_gpu {
                self.cv
                    .wait_timeout(guard, Duration::from_millis(4))
                    .unwrap_or_else(|p| p.into_inner())
                    .0
            } else {
                self.cv.wait(guard).unwrap_or_else(|p| p.into_inner())
            };
        }
    }

    /// Pop the next fair job according to priority class, per-session round-robin, and
    /// anti-starvation aging/quantum. Blocks until work arrives or the scheduler closes.
    #[cfg(test)]
    fn dequeue(&self) -> Option<DispatchJob> {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(job) = Self::pop_next_locked(&mut guard, Instant::now(), None, true) {
                return Some(job);
            }
            if guard.closed {
                return None;
            }
            guard = self.cv.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn pop_next_locked(
        state: &mut SchedulerState,
        now: Instant,
        ledger: Option<&preemption::Ledger>,
        available: bool,
    ) -> Option<DispatchJob> {
        // Prune any empty queues defensively.
        state
            .rr_order
            .retain(|sess| state.queues.get(sess).is_some_and(|q| !q.is_empty()));
        if state.rr_order.is_empty() {
            state.queues.clear();
            state.queued_count = 0;
            return None;
        }

        let mut min_prio = PriorityClass::Heavy;
        let mut max_prio = PriorityClass::Control;
        let mut oldest_aged: Option<(usize, Instant)> = None;

        for (idx, sess) in state.rr_order.iter().enumerate() {
            if let Some(front) = state
                .queues
                .get(sess)
                .and_then(VecDeque::front)
                .filter(|j| preemption::eligible(j, available))
            {
                if front.priority < min_prio {
                    min_prio = front.priority;
                }
                if front.priority > max_prio {
                    max_prio = front.priority;
                }
                if now.saturating_duration_since(front.sched_enqueued_at)
                    >= STARVATION_AGE_THRESHOLD
                {
                    match oldest_aged {
                        None => oldest_aged = Some((idx, front.sched_enqueued_at)),
                        Some((_, best_ts)) if front.sched_enqueued_at < best_ts => {
                            oldest_aged = Some((idx, front.sched_enqueued_at));
                        }
                        _ => {}
                    }
                }
            }
        }

        if min_prio > max_prio {
            return None;
        }
        let has_lower_waiting = min_prio < max_prio;
        let drain_fast_burst = state.fast_burst_remaining > 0 && min_prio <= PriorityClass::Fast;
        let chosen_idx = if !drain_fast_burst
            && has_lower_waiting
            && state.consecutive_high_priority >= MAX_CONSECUTIVE_HIGHER_PRIORITY
        {
            // Starvation-prevention quantum: promote the first waiting lower-priority session,
            // then guarantee a full fast-edit burst before another lower-priority promotion.
            state.consecutive_high_priority = 0;
            state.fast_burst_remaining = MAX_CONSECUTIVE_HIGHER_PRIORITY;
            state
                .rr_order
                .iter()
                .position(|sess| {
                    state
                        .queues
                        .get(sess)
                        .and_then(VecDeque::front)
                        .is_some_and(|j| {
                            j.priority > min_prio && preemption::eligible(j, available)
                        })
                })
                .unwrap_or(0)
        } else if !drain_fast_burst && let Some((aged_idx, _)) = oldest_aged {
            // Aging promotion: serve the longest-waiting aged session, then guarantee a fast-edit
            // burst so multiple waiting interactive edits never sit behind back-to-back aged renders.
            let aged_prio = state
                .rr_order
                .get(aged_idx)
                .and_then(|s| state.queues.get(s))
                .and_then(VecDeque::front)
                .map(|j| j.priority)
                .unwrap_or(min_prio);
            state.consecutive_high_priority = 0;
            if aged_prio > min_prio {
                state.fast_burst_remaining = MAX_CONSECUTIVE_HIGHER_PRIORITY;
            } else {
                state.fast_burst_remaining = 0;
            }
            aged_idx
        } else {
            // Strict priority lane promotion + per-session round-robin within the highest active
            // priority tier so interactive edits stay responsive under heavy multi-client load.
            if has_lower_waiting {
                state.consecutive_high_priority = state.consecutive_high_priority.saturating_add(1);
                if drain_fast_burst {
                    state.fast_burst_remaining = state.fast_burst_remaining.saturating_sub(1);
                }
            } else {
                state.consecutive_high_priority = 0;
                state.fast_burst_remaining = 0;
            }
            state
                .rr_order
                .iter()
                .enumerate()
                .filter_map(|(idx, sess)| {
                    let front = state.queues.get(sess)?.front()?;
                    (front.priority == min_prio && preemption::eligible(front, available))
                        .then(|| (idx, preemption::cost(ledger, front)))
                })
                .min_by_key(|(_, cost)| *cost)?
                .0
        };

        let chosen_session = state.rr_order.remove(chosen_idx)?;
        let queue = state.queues.get_mut(&chosen_session)?;
        let job = queue.pop_front()?;
        state.queued_count = state.queued_count.saturating_sub(1);

        if queue.is_empty() {
            state.queues.remove(&chosen_session);
        } else {
            // Rotate session to the back of the round-robin ring for fairness.
            state.rr_order.push_back(chosen_session);
        }

        Some(job)
    }

    fn close(&self) {
        let mut drained = Vec::new();
        {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.closed = true;
            for (_, mut q) in guard.queues.drain() {
                while let Some(job) = q.pop_front() {
                    drained.push(job);
                }
            }
            guard.rr_order.clear();
            guard.queued_count = 0;
            self.cv.notify_all();
        }

        for job in drained {
            if let Some(reply_tx) = job.reply_tx {
                let id = job.request.id.clone().unwrap_or(RpcId::Null);
                let _ = reply_tx.send(RpcResponse::err(
                    id,
                    RpcError::worker_unavailable("daemon shutting down"),
                ));
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Starting,
    Active,
    Evicting,
}

struct WorkerSlot {
    id: usize,
    is_shared: bool,
    project_key: Option<String>,
    blend_path: Option<String>,
    sessions: BTreeSet<String>,
    state: SlotState,
    worker_pid: Arc<AtomicU32>,
    in_flight: Arc<AtomicUsize>,
    heavy_in_flight: Arc<AtomicUsize>,
    last_used_ms: Arc<AtomicU64>,
    scheduler: Arc<FairScheduler>,
    socket_path: PathBuf,
    thread: Option<JoinHandle<()>>,
}

/// Return whether `slot` belongs to the shared/spillover `.blend` pool for `requested_blend`
/// (never matching isolated `session:` or explicit `project:` private workers).
fn is_blend_pool_slot(slot: &WorkerSlot, requested_blend: &str) -> bool {
    if slot.blend_path.as_deref() != Some(requested_blend) {
        return false;
    }
    match slot.project_key.as_deref() {
        None => true,
        Some(k) => k.starts_with("blend:") || k.starts_with("spill:"),
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BlendPoolScan {
    best_idle: Option<usize>,
    best_busy: Option<usize>,
    has_starting: bool,
    has_evicting: bool,
}

fn scan_blend_pool_slots(
    slots: &BTreeMap<usize, WorkerSlot>,
    requested_blend: &str,
) -> BlendPoolScan {
    type SlotLoadRank = (usize, usize, usize, usize, usize);
    let mut best_idle: Option<(SlotLoadRank, usize)> = None;
    let mut best_busy: Option<(SlotLoadRank, usize)> = None;
    let mut has_starting = false;
    let mut has_evicting = false;

    for slot in slots
        .values()
        .filter(|s| is_blend_pool_slot(s, requested_blend))
    {
        match slot.state {
            SlotState::Active => {
                let heavy = slot.heavy_in_flight.load(Ordering::Acquire);
                let queued = slot.scheduler.queued_len();
                let in_flight = slot.in_flight.load(Ordering::Acquire);
                let rank = (heavy, queued, in_flight, slot.sessions.len(), slot.id);
                if heavy == 0 && queued == 0 {
                    if best_idle.is_none_or(|(best_r, _)| rank < best_r) {
                        best_idle = Some((rank, slot.id));
                    }
                } else if best_busy.is_none_or(|(best_r, _)| rank < best_r) {
                    best_busy = Some((rank, slot.id));
                }
            }
            SlotState::Starting => {
                has_starting = true;
            }
            SlotState::Evicting => {
                has_evicting = true;
            }
        }
    }

    BlendPoolScan {
        best_idle: best_idle.map(|(_, wid)| wid),
        best_busy: best_busy.map(|(_, wid)| wid),
        has_starting,
        has_evicting,
    }
}

#[derive(Debug, Clone)]
struct SuspendedSession {
    session: String,
    project_key: Option<String>,
    isolation: Option<String>,
    blend_path: Option<String>,
    checkpoint_blend_path: String,
    #[allow(dead_code)]
    store_root_hash: Option<String>,
    #[allow(dead_code)]
    worker_commit_id: Option<String>,
}

struct PoolInner {
    slots: BTreeMap<usize, WorkerSlot>,
    session_to_worker: HashMap<String, usize>,
    session_gen: HashMap<String, u64>,
    suspended_sessions: HashMap<String, SuspendedSession>,
    restoring_sessions: HashSet<String>,
    next_slot_id: usize,
    shutting_down: bool,
}

struct RouteTarget {
    worker_id: usize,
    claimed_shared_key: Option<String>,
    strip_blend_path: bool,
}

enum SlotEnqueueError {
    RetryRoute,
    Closed,
}

fn await_session_retire(close_rx: mpsc::Receiver<RpcResponse>, session: &str) {
    match close_rx.recv_timeout(Duration::from_secs(5)) {
        Ok(resp) if resp.is_ok() => {}
        Ok(resp) => {
            let msg = resp
                .error
                .map(|e| e.message)
                .unwrap_or_else(|| "unknown error".to_owned());
            eprintln!(
                "[albedo-arbiter] warning: internal retirement session.close for '{session}' returned error: {msg}"
            );
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            eprintln!(
                "[albedo-arbiter] warning: timed out waiting for internal retirement session.close for '{session}'"
            );
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            eprintln!(
                "[albedo-arbiter] warning: internal retirement session.close channel disconnected for '{session}'"
            );
        }
    }
}

struct WorkerPoolConfig {
    worker_command: WorkerCommand,
    primary_worker_socket: PathBuf,
    store_dir: PathBuf,
    max_workers: usize,
    ready_timeout: Duration,
    request_timeout: Duration,
    verbose: bool,
}

/// RAII guard that removes a reserved `SlotState::Starting` slot on spawn/handshake failure
/// or panic and wakes any threads waiting for capacity or for the same `project_key`.
struct SlotReservationGuard<'a> {
    pool: &'a WorkerPool,
    slot_id: Option<usize>,
}

impl SlotReservationGuard<'_> {
    fn disarm(&mut self) {
        self.slot_id = None;
    }
}

impl Drop for SlotReservationGuard<'_> {
    fn drop(&mut self) {
        if let Some(slot_id) = self.slot_id.take() {
            let removed = {
                let mut inner = self.pool.inner.lock().unwrap_or_else(|p| p.into_inner());
                let slot = inner.slots.remove(&slot_id);
                self.pool.cv.notify_all();
                slot
            };
            if let Some(slot) = removed {
                slot.scheduler.close();
                let _ = fs::remove_file(&slot.socket_path);
            }
        }
    }
}

/// RAII guard clearing `restoring_sessions` and waking sibling waiters when a suspended
/// session restore completes, fails, or unwinds.
struct RestoreSessionGuard<'a> {
    pool: &'a WorkerPool,
    session: String,
}

impl Drop for RestoreSessionGuard<'_> {
    fn drop(&mut self) {
        let mut inner = self.pool.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.restoring_sessions.remove(&self.session);
        self.pool.cv.notify_all();
    }
}

/// Bounded multi-worker supervisor pool (Design A + B Hybrid).
///
/// Worker `0` is always the shared warm worker. When `max_workers > 1`, sessions with
/// `isolation: "private"`, distinct `project_id`, or independent `.blend` files are routed onto
/// private worker processes up to `max_workers`, while sessions sharing the same `project_id`
/// share a warm worker. Under memory pressure (`55%` soft watermark), the coldest idle private
/// worker exports each resident session to a durable checkpoint `.blend` (aborting eviction if
/// any export fails) before terminating.
struct WorkerPool {
    config: WorkerPoolConfig,
    memory_guard: MemoryGuard,
    memory_reservations: Arc<MemoryReservationTracker>,
    store: Arc<Mutex<AlbedoStore>>,
    leases: LeaseManager,
    session_heads: Arc<Mutex<HashMap<String, BlobHash>>>,
    worker_commit_to_store: Arc<Mutex<HashMap<String, BlobHash>>>,
    shared: Arc<SharedState>,
    inner: Mutex<PoolInner>,
    cv: Condvar,
}

impl WorkerPool {
    #[allow(clippy::too_many_arguments)]
    fn start(
        config: WorkerPoolConfig,
        memory_guard: MemoryGuard,
        store: Arc<Mutex<AlbedoStore>>,
        leases: LeaseManager,
        session_heads: Arc<Mutex<HashMap<String, BlobHash>>>,
        worker_commit_to_store: Arc<Mutex<HashMap<String, BlobHash>>>,
        shared: Arc<SharedState>,
    ) -> Result<Arc<Self>, ArbiterError> {
        let pool = Arc::new(Self {
            config,
            memory_guard,
            memory_reservations: Arc::new(MemoryReservationTracker::new()),
            store,
            leases,
            session_heads,
            worker_commit_to_store,
            shared,
            inner: Mutex::new(PoolInner {
                slots: BTreeMap::new(),
                session_to_worker: HashMap::new(),
                session_gen: HashMap::new(),
                suspended_sessions: HashMap::new(),
                restoring_sessions: HashSet::new(),
                next_slot_id: 1,
                shutting_down: false,
            }),
            cv: Condvar::new(),
        });

        let primary_socket = pool.config.primary_worker_socket.clone();
        let worker_pid = Arc::new(AtomicU32::new(0));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let heavy_in_flight = Arc::new(AtomicUsize::new(0));
        let last_used_ms = Arc::new(AtomicU64::new(pool.shared.elapsed_ms()));
        let scheduler = Arc::new(FairScheduler::new(Arc::clone(&pool.shared)));
        {
            let mut inner = pool.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.slots.insert(
                0,
                WorkerSlot {
                    id: 0,
                    is_shared: true,
                    project_key: None,
                    blend_path: None,
                    sessions: BTreeSet::new(),
                    state: SlotState::Starting,
                    worker_pid: Arc::clone(&worker_pid),
                    in_flight: Arc::clone(&in_flight),
                    heavy_in_flight: Arc::clone(&heavy_in_flight),
                    last_used_ms: Arc::clone(&last_used_ms),
                    scheduler: Arc::clone(&scheduler),
                    socket_path: primary_socket.clone(),
                    thread: None,
                },
            );
        }
        {
            let mut reservation = SlotReservationGuard {
                pool: &pool,
                slot_id: Some(0),
            };
            pool.finish_spawn_reserved_slot(
                0,
                primary_socket,
                worker_pid,
                in_flight,
                heavy_in_flight,
                last_used_ms,
                scheduler,
            )?;
            reservation.disarm();
        }
        Ok(pool)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_spawn_reserved_slot(
        self: &Arc<Self>,
        slot_id: usize,
        socket_path: PathBuf,
        worker_pid: Arc<AtomicU32>,
        in_flight: Arc<AtomicUsize>,
        heavy_in_flight: Arc<AtomicUsize>,
        last_used_ms: Arc<AtomicU64>,
        scheduler: Arc<FairScheduler>,
    ) -> Result<(), ArbiterError> {
        let mut supervisor = WorkerSupervisor::new(
            slot_id,
            self.config.worker_command.clone(),
            socket_path.clone(),
            self.config.ready_timeout,
            self.config.request_timeout,
            self.config.verbose,
            self.memory_guard.system_total_ram_bytes(),
            Arc::clone(&self.shared),
            Arc::clone(&worker_pid),
        );
        supervisor.start_initial()?;

        let initial_sessions: BTreeSet<String> =
            supervisor.initial_sessions.iter().cloned().collect();

        let disp_scheduler = Arc::clone(&scheduler);
        let disp_shared = Arc::clone(&self.shared);
        let disp_pool = Arc::clone(self);
        let disp_store = Arc::clone(&self.store);
        let disp_leases = self.leases.clone();
        let disp_heads = Arc::clone(&self.session_heads);
        let disp_commits = Arc::clone(&self.worker_commit_to_store);
        let disp_memory = self.memory_guard.clone();
        let disp_in_flight = Arc::clone(&in_flight);
        let disp_heavy_in_flight = Arc::clone(&heavy_in_flight);
        let disp_last_used = Arc::clone(&last_used_ms);

        let thread = thread::Builder::new()
            .name(format!("albedo-worker-{slot_id}"))
            .spawn(move || {
                let mut dispatcher = WorkerDispatcher::new(
                    slot_id,
                    supervisor,
                    disp_memory,
                    disp_store,
                    disp_leases,
                    disp_heads,
                    disp_commits,
                    disp_shared,
                    disp_scheduler,
                    disp_pool,
                    disp_in_flight,
                    disp_heavy_in_flight,
                    disp_last_used,
                );
                dispatcher.run();
                dispatcher.shutdown();
            })?;

        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.shutting_down || !inner.slots.contains_key(&slot_id) {
            drop(inner);
            scheduler.close();
            let _ = thread.join();
            let _ = fs::remove_file(&socket_path);
            return Err(ArbiterError::WorkerStartup(
                "daemon shutting down during worker startup".into(),
            ));
        }

        for sess in &initial_sessions {
            // Do not hijack a session already owned by another active slot.
            inner
                .session_to_worker
                .entry(sess.clone())
                .or_insert(slot_id);
        }
        let owned_initial: BTreeSet<String> = initial_sessions
            .into_iter()
            .filter(|s| inner.session_to_worker.get(s).copied() == Some(slot_id))
            .collect();
        if let Some(slot) = inner.slots.get_mut(&slot_id) {
            slot.sessions = owned_initial;
            slot.state = SlotState::Active;
            slot.thread = Some(thread);
        }
        self.cv.notify_all();
        Ok(())
    }

    fn max_workers(&self) -> usize {
        self.config.max_workers
    }

    fn primary_worker_pid(&self) -> Option<u32> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(slot) = inner.slots.get(&0) {
            let pid = slot.worker_pid.load(Ordering::Acquire);
            if pid != 0 {
                return Some(pid);
            }
        }
        for slot in inner.slots.values() {
            let pid = slot.worker_pid.load(Ordering::Acquire);
            if pid != 0 {
                return Some(pid);
            }
        }
        None
    }

    fn worker_pids(&self) -> Vec<u32> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .slots
            .values()
            .filter_map(|s| {
                let pid = s.worker_pid.load(Ordering::Acquire);
                if pid > 0 { Some(pid) } else { None }
            })
            .collect()
    }

    fn pool_summary(&self) -> (MemoryStatus, WorkerPoolSummary) {
        let (active_workers, worker_pids) = {
            let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let pids: Vec<u32> = inner
                .slots
                .values()
                .filter_map(|s| {
                    let pid = s.worker_pid.load(Ordering::Acquire);
                    if pid > 0 { Some(pid) } else { None }
                })
                .collect();
            (inner.slots.len(), pids)
        };
        let memory = self
            .memory_guard
            .sample_pool(self.shared.daemon_pid, &worker_pids);
        let summary = WorkerPoolSummary {
            active_workers,
            max_workers: self.config.max_workers,
            total_workers_phys_footprint_bytes: memory.worker_phys_footprint_bytes,
        };
        (memory, summary)
    }

    fn all_sessions(&self) -> Vec<String> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let mut set = BTreeSet::new();
        for slot in inner.slots.values() {
            for s in &slot.sessions {
                set.insert(s.clone());
            }
        }
        set.into_iter().collect()
    }

    fn worker_session_count(&self, worker_id: usize) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .slots
            .get(&worker_id)
            .map(|s| s.sessions.len())
            .unwrap_or(0)
    }

    fn total_queued(&self) -> usize {
        let scheds: Vec<Arc<FairScheduler>> = {
            let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner
                .slots
                .values()
                .map(|s| Arc::clone(&s.scheduler))
                .collect()
        };
        scheds.iter().map(|s| s.queued_len()).sum()
    }

    fn slot_scheduler(&self, worker_id: usize) -> Option<Arc<FairScheduler>> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .slots
            .get(&worker_id)
            .filter(|s| s.state == SlotState::Active)
            .map(|s| Arc::clone(&s.scheduler))
    }

    /// Resolve which worker currently owns `session` (without spawning), defaulting to worker `0`.
    fn lookup_worker_for_session(&self, session: &str) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.session_to_worker.get(session).copied().unwrap_or(0)
    }

    /// Return whether `session` is currently suspended or mid-restore (must bypass read cache).
    fn is_session_suspended(&self, session: &str) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.suspended_sessions.contains_key(session) || inner.restoring_sessions.contains(session)
    }

    /// Wait for any in-flight restore or eviction affecting `session`, then close it immediately
    /// if it is currently suspended (evicted under memory pressure).
    fn try_close_suspended_session(&self, session: &str) -> Result<bool, RpcError> {
        let wait_deadline = Instant::now() + self.config.ready_timeout + Duration::from_secs(5);
        let removed = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if inner.shutting_down {
                    return Err(RpcError::worker_unavailable("daemon shutting down"));
                }
                let restoring = inner.restoring_sessions.contains(session);
                let owner_transitioning = inner
                    .session_to_worker
                    .get(session)
                    .and_then(|wid| inner.slots.get(wid))
                    .is_some_and(|s| matches!(s.state, SlotState::Starting | SlotState::Evicting));
                if restoring || owner_transitioning {
                    let now = Instant::now();
                    if now >= wait_deadline {
                        return Err(RpcError::worker_unavailable(format!(
                            "timed out waiting for session '{session}' to finish transitioning before close"
                        )));
                    }
                    let wait_dur = (wait_deadline - now).min(Duration::from_millis(100));
                    let (guard, _) = self
                        .cv
                        .wait_timeout(inner, wait_dur)
                        .unwrap_or_else(|p| p.into_inner());
                    inner = guard;
                    continue;
                }
                if let Some(susp) = inner.suspended_sessions.remove(session) {
                    let gen_entry = inner.session_gen.entry(session.to_owned()).or_insert(0);
                    *gen_entry = gen_entry.saturating_add(1);
                    break Some(susp);
                }
                break None;
            }
        };
        if let Some(susp) = removed {
            if !susp.checkpoint_blend_path.is_empty() {
                let _ = fs::remove_file(&susp.checkpoint_blend_path);
            }
            self.leases.clear_session(session);
            return Ok(true);
        }
        Ok(false)
    }

    /// Verify right before executing an internal retirement `session.close` on `worker_id`
    /// that `session` is not currently owned by `worker_id` AND its generation still matches
    /// `expected_gen`, preventing an A->B->A bounce from closing a newly reopened session on A.
    fn should_execute_internal_retire(
        &self,
        worker_id: usize,
        session: &str,
        expected_gen: u64,
    ) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.session_to_worker.get(session).copied() == Some(worker_id) {
            return false;
        }
        inner.session_gen.get(session).copied() == Some(expected_gen)
    }

    /// Atomically verify that `worker_id` is `SlotState::Active` and enqueue `job` while holding
    /// `self.inner`, preventing any race with `evict_coldest_idle_private_worker`.
    ///
    /// If the target slot is currently `Evicting` or `Starting`, waits on `self.cv` until the
    /// transition completes (or `deadline` expires) and returns `Err(SlotEnqueueError::RetryRoute)`
    /// so the caller re-routes cleanly (e.g. through suspended-session wake-up).
    fn try_enqueue_active(
        &self,
        worker_id: usize,
        mut job: DispatchJob,
        mutation_scope: Option<MutationScope>,
        deadline: Instant,
    ) -> Result<(), SlotEnqueueError> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.shutting_down {
            return Err(SlotEnqueueError::Closed);
        }
        match inner.slots.get(&worker_id).map(|s| s.state) {
            Some(SlotState::Active) => {
                let slot = inner.slots.get(&worker_id).expect("active slot exists");
                slot.last_used_ms
                    .store(self.shared.elapsed_ms(), Ordering::Release);
                if let Some(scope) = mutation_scope {
                    job.mutation_guard = Some(
                        self.shared
                            .read_cache
                            .begin_mutation(scope_for_worker(scope, worker_id)),
                    );
                }
                let res = slot.scheduler.enqueue(job);
                drop(inner);
                match res {
                    Ok(()) => Ok(()),
                    Err(rejected_job) => {
                        drop(rejected_job);
                        Err(SlotEnqueueError::Closed)
                    }
                }
            }
            Some(SlotState::Evicting | SlotState::Starting) => {
                while !inner.shutting_down
                    && inner.slots.get(&worker_id).is_some_and(|s| {
                        matches!(s.state, SlotState::Evicting | SlotState::Starting)
                    })
                {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let wait_dur = (deadline - now).min(Duration::from_millis(100));
                    let (guard, _) = self
                        .cv
                        .wait_timeout(inner, wait_dur)
                        .unwrap_or_else(|p| p.into_inner());
                    inner = guard;
                }
                if inner.shutting_down {
                    Err(SlotEnqueueError::Closed)
                } else {
                    Err(SlotEnqueueError::RetryRoute)
                }
            }
            None => Err(SlotEnqueueError::RetryRoute),
        }
    }

    /// Atomically commit session ownership to `worker_id` AFTER `session.open` succeeds.
    ///
    /// Bumps the monotonic per-session generation counter in `session_gen`. If `session`
    /// previously belonged to a different active worker `old_wid`, atomically enqueues an
    /// internal retirement `session.close` job tagged with `expected_gen` on `old_wid` while
    /// holding `self.inner` and returns its completion receiver.
    fn commit_session_open(
        &self,
        worker_id: usize,
        session: &str,
        project_key: Option<String>,
        blend_path: Option<String>,
    ) -> Option<mpsc::Receiver<RpcResponse>> {
        let mut prev_worker = None;
        let mut retire_rx = None;
        let mut retire_enqueue_failed_wid = None;
        let removed_susp;
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let gen_entry = inner.session_gen.entry(session.to_owned()).or_insert(0);
            *gen_entry = gen_entry.saturating_add(1);
            let new_gen = *gen_entry;

            removed_susp = inner.suspended_sessions.remove(session);
            if let Some(old_wid) = inner
                .session_to_worker
                .insert(session.to_owned(), worker_id)
                && old_wid != worker_id
            {
                prev_worker = Some(old_wid);
                if let Some(old_slot) = inner.slots.get_mut(&old_wid) {
                    old_slot.sessions.remove(session);
                    if old_slot.state == SlotState::Active {
                        let (close_tx, close_rx) = mpsc::sync_channel(1);
                        let now = Instant::now();
                        let close_req =
                            RpcRequest::new(0, METHOD_SESSION_CLOSE, json!({ "session": session }));
                        let retire_guard = self
                            .shared
                            .read_cache
                            .begin_mutation(MutationScope::Session(old_wid, session.to_owned()));
                        match old_slot.scheduler.enqueue(DispatchJob {
                            request: close_req,
                            reply_tx: Some(close_tx),
                            session_key: CONTROL_SESSION_KEY.to_owned(),
                            priority: PriorityClass::Control,
                            enqueued_at: now,
                            sched_enqueued_at: now,
                            mutation_guard: Some(retire_guard),
                            sequence_cont: None,
                            bypass_memory_admission: true,
                            retire_expected_gen: Some(new_gen),
                            retire_wait_tx: None,
                        }) {
                            Ok(()) => {
                                retire_rx = Some(close_rx);
                            }
                            Err(_) => {
                                retire_enqueue_failed_wid = Some(old_wid);
                            }
                        }
                    }
                }
            }
            if let Some(slot) = inner.slots.get_mut(&worker_id) {
                slot.sessions.insert(session.to_owned());
                if project_key.is_some() && slot.project_key.is_none() {
                    slot.project_key = project_key;
                }
                if blend_path.is_some() {
                    slot.blend_path = blend_path;
                }
            }
        }
        if let Some(old_wid) = retire_enqueue_failed_wid {
            eprintln!(
                "[albedo-arbiter] warning: failed to enqueue internal retirement session.close for '{session}' on worker {old_wid} (scheduler closed or evicting)"
            );
        }
        if let Some(susp) = removed_susp
            && !susp.checkpoint_blend_path.is_empty()
        {
            let _ = fs::remove_file(&susp.checkpoint_blend_path);
        }
        if let Some(old_wid) = prev_worker {
            self.shared.read_cache.invalidate_session(old_wid, session);
            self.shared
                .read_cache
                .invalidate_session(worker_id, session);
        }
        retire_rx
    }

    fn register_session_close(&self, worker_id: usize, session: &str) {
        let removed_susp = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let gen_entry = inner.session_gen.entry(session.to_owned()).or_insert(0);
            *gen_entry = gen_entry.saturating_add(1);
            if inner.session_to_worker.get(session).copied() == Some(worker_id) {
                inner.session_to_worker.remove(session);
            }
            if let Some(slot) = inner.slots.get_mut(&worker_id) {
                slot.sessions.remove(session);
            }
            inner.suspended_sessions.remove(session)
        };
        if let Some(susp) = removed_susp
            && !susp.checkpoint_blend_path.is_empty()
        {
            let _ = fs::remove_file(&susp.checkpoint_blend_path);
        }
    }

    fn register_retired_session_close(&self, worker_id: usize, session: &str) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(slot) = inner.slots.get_mut(&worker_id) {
            slot.sessions.remove(session);
        }
        if inner.session_to_worker.get(session).copied() == Some(worker_id) {
            inner.session_to_worker.remove(session);
        }
    }

    fn release_speculative_shared_claim(&self, expected_key: &str) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(slot) = inner.slots.get_mut(&0)
            && slot.project_key.as_deref() == Some(expected_key)
        {
            let only_default = slot.sessions.is_empty()
                || (slot.sessions.len() == 1 && slot.sessions.contains(DEFAULT_SESSION));
            if only_default
                && slot.scheduler.queued_len() == 0
                && slot.in_flight.load(Ordering::Acquire) == 0
            {
                slot.project_key = None;
                slot.blend_path = None;
            }
        }
    }

    fn sync_worker_sessions(&self, worker_id: usize, sessions: &[String]) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let incoming: BTreeSet<String> = sessions.iter().cloned().collect();
        let Some(existing) = inner.slots.get(&worker_id).map(|s| s.sessions.clone()) else {
            return;
        };
        for removed in existing.difference(&incoming) {
            if inner.session_to_worker.get(removed).copied() == Some(worker_id) {
                inner.session_to_worker.remove(removed);
            }
        }
        let mut accepted = BTreeSet::new();
        for sess in incoming {
            match inner.session_to_worker.get(&sess).copied() {
                Some(owner) if owner != worker_id => {}
                _ => {
                    inner.session_to_worker.insert(sess.clone(), worker_id);
                    accepted.insert(sess);
                }
            }
        }
        if let Some(slot) = inner.slots.get_mut(&worker_id) {
            slot.sessions = accepted;
        }
    }

    /// Route an incoming RPC to the appropriate worker slot, lazily spawning private workers
    /// up to `max_workers` and restoring evicted private sessions from their durable checkpoint
    /// `.blend` files when accessed again.
    fn route_request(
        self: &Arc<Self>,
        method: &str,
        params: &Value,
    ) -> Result<RouteTarget, RpcError> {
        let session = extract_session_id(params);
        let is_open = matches!(method, METHOD_SESSION_OPEN | "scene.open");

        if self.config.max_workers <= 1 {
            return self.shared_slot_target();
        }

        if is_open {
            return self.route_session_open(&session, params, None, false);
        }

        // Wait if the session's active slot is currently mid-eviction/starting or another thread
        // is already restoring this suspended session onto a fresh worker.
        let wait_deadline = Instant::now() + self.config.ready_timeout + Duration::from_secs(5);
        let suspended_to_restore: Option<SuspendedSession> = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if inner.shutting_down {
                    return Err(RpcError::worker_unavailable("daemon shutting down"));
                }
                if inner.restoring_sessions.contains(&session) {
                    let now = Instant::now();
                    if now >= wait_deadline {
                        return Err(RpcError::worker_unavailable(format!(
                            "timed out waiting for suspended session '{session}' to restore"
                        )));
                    }
                    let wait_dur = (wait_deadline - now).min(Duration::from_millis(100));
                    let (guard, _) = self
                        .cv
                        .wait_timeout(inner, wait_dur)
                        .unwrap_or_else(|p| p.into_inner());
                    inner = guard;
                    continue;
                }
                if let Some(&wid) = inner.session_to_worker.get(&session)
                    && let Some(slot) = inner.slots.get(&wid)
                {
                    match slot.state {
                        SlotState::Active => {
                            return Ok(RouteTarget {
                                worker_id: wid,
                                claimed_shared_key: None,
                                strip_blend_path: false,
                            });
                        }
                        SlotState::Starting | SlotState::Evicting => {
                            let now = Instant::now();
                            if now >= wait_deadline {
                                return Err(RpcError::worker_unavailable(format!(
                                    "worker for session '{session}' is busy transitioning; retry shortly"
                                )));
                            }
                            let wait_dur = (wait_deadline - now).min(Duration::from_millis(100));
                            let (guard, _) = self
                                .cv
                                .wait_timeout(inner, wait_dur)
                                .unwrap_or_else(|p| p.into_inner());
                            inner = guard;
                            continue;
                        }
                    }
                }
                if let Some(susp) = inner.suspended_sessions.get(&session).cloned() {
                    inner.restoring_sessions.insert(session.clone());
                    break Some(susp);
                }
                break None;
            }
        };

        if let Some(susp) = suspended_to_restore {
            let _restore_guard = RestoreSessionGuard {
                pool: self,
                session,
            };
            return self.restore_suspended_session(&susp);
        }

        self.shared_slot_target()
    }

    fn restore_suspended_session(
        self: &Arc<Self>,
        susp: &SuspendedSession,
    ) -> Result<RouteTarget, RpcError> {
        if susp.checkpoint_blend_path.is_empty()
            || !Path::new(&susp.checkpoint_blend_path).is_file()
        {
            return Err(RpcError::worker_unavailable(format!(
                "failed to restore suspended session '{}': checkpoint blend file '{}' is missing",
                susp.session, susp.checkpoint_blend_path
            )));
        }

        let mut open_params = json!({
            "session": susp.session,
            "blend_path": susp.checkpoint_blend_path,
            "reset": true,
        });
        if let Some(iso) = &susp.isolation {
            open_params["isolation"] = json!(iso);
        }
        if let Some(pk) = &susp.project_key
            && let Some(proj) = pk.strip_prefix("project:")
        {
            open_params["project_id"] = json!(proj);
        }

        let enqueue_deadline = Instant::now() + self.config.ready_timeout + Duration::from_secs(10);
        let (target, reply_rx, retire_wait_rx) = loop {
            let target = self.route_session_open(
                &susp.session,
                &open_params,
                susp.project_key.as_deref(),
                true,
            )?;
            let reopen_req = RpcRequest::new(0, METHOD_SESSION_OPEN, open_params.clone());
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            let (retire_wait_tx, retire_wait_rx) = mpsc::sync_channel(1);
            let now = Instant::now();
            let job = DispatchJob {
                request: reopen_req,
                reply_tx: Some(reply_tx),
                session_key: susp.session.clone(),
                priority: PriorityClass::Fast,
                enqueued_at: now,
                sched_enqueued_at: now,
                mutation_guard: None,
                sequence_cont: None,
                bypass_memory_admission: false,
                retire_expected_gen: None,
                retire_wait_tx: Some(retire_wait_tx),
            };
            match self.try_enqueue_active(
                target.worker_id,
                job,
                Some(MutationScope::Worker(target.worker_id)),
                enqueue_deadline,
            ) {
                Ok(()) => break (target, reply_rx, retire_wait_rx),
                Err(SlotEnqueueError::RetryRoute) => {
                    if let Some(claimed) = target.claimed_shared_key.as_deref() {
                        self.release_speculative_shared_claim(claimed);
                    }
                    if Instant::now() >= enqueue_deadline {
                        return Err(RpcError::worker_unavailable(format!(
                            "failed to restore suspended session '{}': timed out waiting for worker slot",
                            susp.session
                        )));
                    }
                    continue;
                }
                Err(SlotEnqueueError::Closed) => {
                    if let Some(claimed) = target.claimed_shared_key.as_deref() {
                        self.release_speculative_shared_claim(claimed);
                    }
                    return Err(RpcError::worker_unavailable(format!(
                        "failed to restore suspended session '{}': worker scheduler closed",
                        susp.session
                    )));
                }
            }
        };

        match reply_rx.recv_timeout(self.config.request_timeout) {
            Ok(resp) if resp.is_ok() => {
                if let Ok(close_rx) = retire_wait_rx.try_recv() {
                    await_session_retire(close_rx, &susp.session);
                }
                if !susp.checkpoint_blend_path.is_empty() {
                    let _ = fs::remove_file(&susp.checkpoint_blend_path);
                }
                {
                    let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                    if let Some(slot) = inner.slots.get_mut(&target.worker_id)
                        && slot.blend_path.as_deref() == Some(susp.checkpoint_blend_path.as_str())
                    {
                        slot.blend_path = susp.blend_path.clone();
                    }
                }
                Ok(RouteTarget {
                    worker_id: target.worker_id,
                    claimed_shared_key: None,
                    strip_blend_path: false,
                })
            }
            Ok(resp) => {
                if let Some(claimed) = target.claimed_shared_key.as_deref() {
                    self.release_speculative_shared_claim(claimed);
                }
                let err = resp.error.unwrap_or_else(|| {
                    RpcError::internal("restore session.open returned empty error")
                });
                if err.code == albedo_proto::ERR_MEMORY_BUDGET {
                    return Err(err);
                }
                Err(RpcError::worker_unavailable(format!(
                    "failed to restore suspended session '{}' from checkpoint '{}': {}",
                    susp.session, susp.checkpoint_blend_path, err.message
                )))
            }
            Err(err) => {
                if let Some(claimed) = target.claimed_shared_key.as_deref() {
                    self.release_speculative_shared_claim(claimed);
                }
                Err(RpcError::worker_unavailable(format!(
                    "failed to restore suspended session '{}' from checkpoint '{}': {err}",
                    susp.session, susp.checkpoint_blend_path
                )))
            }
        }
    }

    fn route_session_open(
        self: &Arc<Self>,
        session: &str,
        params: &Value,
        override_project_key: Option<&str>,
        is_internal_restore: bool,
    ) -> Result<RouteTarget, RpcError> {
        let isolation = extract_isolation(params);
        let project_id = extract_project_id(params);
        let blend_path = extract_blend_path_param(params);
        let reset = params.get("reset").and_then(Value::as_bool).unwrap_or(true);

        if !is_internal_restore {
            let wait_deadline = Instant::now() + self.config.ready_timeout + Duration::from_secs(5);
            let suspended_to_restore: Option<SuspendedSession> = {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    if inner.shutting_down {
                        return Err(RpcError::worker_unavailable("daemon shutting down"));
                    }
                    let restoring = inner.restoring_sessions.contains(session);
                    let owner_transitioning = !reset
                        && inner
                            .session_to_worker
                            .get(session)
                            .and_then(|wid| inner.slots.get(wid))
                            .is_some_and(|s| {
                                matches!(s.state, SlotState::Starting | SlotState::Evicting)
                            });
                    if restoring || owner_transitioning {
                        let now = Instant::now();
                        if now >= wait_deadline {
                            return Err(RpcError::worker_unavailable(format!(
                                "timed out waiting for session '{session}' to finish transitioning before open"
                            )));
                        }
                        let wait_dur = (wait_deadline - now).min(Duration::from_millis(100));
                        let (guard, _) = self
                            .cv
                            .wait_timeout(inner, wait_dur)
                            .unwrap_or_else(|p| p.into_inner());
                        inner = guard;
                        continue;
                    }
                    if !reset && let Some(susp) = inner.suspended_sessions.get(session).cloned() {
                        inner.restoring_sessions.insert(session.to_owned());
                        break Some(susp);
                    }
                    break None;
                }
            };

            if let Some(susp) = suspended_to_restore {
                let mut restored = {
                    let _restore_guard = RestoreSessionGuard {
                        pool: self,
                        session: session.to_owned(),
                    };
                    self.restore_suspended_session(&susp)?
                };
                let wants_different_project = project_id.as_deref().is_some_and(|pid| {
                    susp.project_key
                        .as_deref()
                        .and_then(|k| k.strip_prefix("project:"))
                        != Some(pid)
                });
                let wants_different_blend =
                    blend_path.is_some() && susp.blend_path.as_deref() != blend_path.as_deref();
                let wants_shared_migration = isolation == Some("shared")
                    && project_id.is_none()
                    && susp.isolation.as_deref() == Some("private");
                let stays_on_restored =
                    !wants_different_project && !wants_different_blend && !wants_shared_migration;
                if stays_on_restored {
                    if blend_path.is_some() && blend_path == susp.blend_path {
                        restored.strip_blend_path = true;
                    }
                    return Ok(restored);
                }
            } else if !reset && isolation.is_none() && project_id.is_none() && blend_path.is_none()
            {
                let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(&wid) = inner.session_to_worker.get(session)
                    && let Some(slot) = inner.slots.get(&wid)
                    && slot.state == SlotState::Active
                {
                    return Ok(RouteTarget {
                        worker_id: wid,
                        claimed_shared_key: None,
                        strip_blend_path: false,
                    });
                }
            }
        }

        // Busy-worker spillover load-balancing for NEW non-private `.blend` opens (no explicit
        // `project_id`): keep an already-owned session on its active owner (avoiding mid-sequence
        // migration/retirement races), and for newly opened sessions reuse the least-busy warm
        // slot hosting `blend_path` or spill onto a fresh spillover worker when every matching
        // warm slot is busy (`heavy_in_flight > 0` or `queued_len() > 0`), capacity remains
        // (`active_slots < max_workers`), and pool RAM has ample headroom (`< soft - 10%`).
        if !is_internal_restore
            && override_project_key.is_none()
            && isolation != Some("private")
            && project_id.is_none()
            && let Some(ref requested_blend) = blend_path
        {
            let existing_owner = {
                let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                inner
                    .session_to_worker
                    .get(session)
                    .copied()
                    .and_then(|wid| {
                        let slot = inner.slots.get(&wid)?;
                        if slot.state != SlotState::Active {
                            return None;
                        }
                        // If explicit `isolation: "shared"` is requested, never stay on a non-shared slot.
                        if isolation == Some("shared") && !slot.is_shared {
                            return None;
                        }
                        // Keep already-owned blend-pool sessions on their active owner (even on reset=true)
                        // so a same-session reopen never migrates/retires an active render sequence.
                        if is_blend_pool_slot(slot, requested_blend) {
                            Some(wid)
                        } else {
                            None
                        }
                    })
            };
            if let Some(wid) = existing_owner {
                return Ok(RouteTarget {
                    worker_id: wid,
                    claimed_shared_key: None,
                    strip_blend_path: false,
                });
            }
            if isolation != Some("shared")
                && let Some(target) = self.route_blend_with_spillover(requested_blend)?
            {
                return Ok(target);
            }
        }

        // Explicit shared isolation with no project override stays on Worker 0.
        if override_project_key.is_none() && isolation == Some("shared") && project_id.is_none() {
            return self.shared_slot_target();
        }

        let explicit_private = isolation == Some("private");
        let project_key = override_project_key
            .map(str::to_owned)
            .or_else(|| compute_open_project_key(session, params));

        let Some(key) = project_key else {
            return self.shared_slot_target();
        };

        // 1) Reuse any active warm slot (or wait for a concurrently Starting slot) already bound
        //    to this exact project/blend key. Do NOT mutate `session_to_worker` until `session.open`
        //    actually succeeds on the target worker.
        if let Some(target) = self.find_or_wait_slot_by_key(&key, explicit_private)? {
            return Ok(target);
        }

        // 2) For implicit blend/project routing (NOT explicit `isolation: "private"`), allow
        //    Worker 0 to host the first unbound project so a 2-worker 8 GB Mac keeps two
        //    independent `.blend` projects warm simultaneously.
        if !explicit_private
            && let Some(target) = self.try_claim_shared_slot_for_key(&key, blend_path.as_deref())
        {
            return Ok(target);
        }

        // 3) Allocate a new private worker slot (reserving `SlotState::Starting` atomically
        //    before spawning, or evicting coldest idle private worker if full).
        let slot_id = self.allocate_private_slot(key, blend_path, explicit_private)?;
        Ok(RouteTarget {
            worker_id: slot_id,
            claimed_shared_key: None,
            strip_blend_path: false,
        })
    }

    /// Return whether unified pool memory usage (live footprints + active heavy reservations)
    /// stays below `soft_watermark_pct - 10%` (e.g. `< 45%` on an 8 GB Mac), ensuring a spillover
    /// worker spawn will not immediately trigger soft-watermark eviction thrash.
    ///
    /// Must NOT be called while holding `self.inner`.
    fn has_spillover_memory_headroom(&self) -> bool {
        let total_ram = self.memory_guard.system_total_ram_bytes();
        if total_ram == 0 {
            return false;
        }
        let max_spill_pct = (self.memory_guard.policy().soft_watermark_pct - 10.0).max(0.0);
        let (mem_status, _) = self.pool_summary();
        let reserved = self.memory_reservations.current_reserved_bytes();
        let effective_bytes = mem_status
            .total_phys_footprint_bytes
            .saturating_add(reserved);
        let effective_usage_pct = (effective_bytes as f64 / total_ram as f64) * 100.0;
        effective_usage_pct < max_spill_pct
    }

    /// Load-balance a non-private `.blend` `session.open` across warm slots already hosting
    /// `requested_blend`, spilling onto a new spillover worker slot when every matching warm slot
    /// is busy (`heavy_in_flight > 0` or `queued_len() > 0`), `active_slots < max_workers`, and
    /// pool memory has ample headroom (`< soft_watermark_pct - 10%`).
    ///
    /// Returns `Ok(None)` if no existing slot hosts `requested_blend` yet.
    fn route_blend_with_spillover(
        self: &Arc<Self>,
        requested_blend: &str,
    ) -> Result<Option<RouteTarget>, RpcError> {
        let deadline = Instant::now() + self.config.ready_timeout + Duration::from_secs(5);
        loop {
            enum SpillDecision {
                NoMatch,
                Route(usize),
                WaitTransition,
                TrySpill { fallback_worker_id: usize },
            }

            let decision = {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    if inner.shutting_down {
                        return Err(RpcError::worker_unavailable("daemon shutting down"));
                    }

                    let scan = scan_blend_pool_slots(&inner.slots, requested_blend);

                    if let Some(idle_wid) = scan.best_idle {
                        break SpillDecision::Route(idle_wid);
                    }

                    if scan.has_starting {
                        let now = Instant::now();
                        if now < deadline {
                            let wait_dur = (deadline - now).min(Duration::from_millis(100));
                            let (guard, _) = self
                                .cv
                                .wait_timeout(inner, wait_dur)
                                .unwrap_or_else(|p| p.into_inner());
                            inner = guard;
                            continue;
                        }
                        if let Some(busy_wid) = scan.best_busy {
                            break SpillDecision::Route(busy_wid);
                        }
                        return Err(RpcError::worker_unavailable(format!(
                            "timed out waiting for spillover worker for '{requested_blend}'"
                        )));
                    }

                    if let Some(busy_wid) = scan.best_busy {
                        if inner.slots.len() < self.config.max_workers {
                            break SpillDecision::TrySpill {
                                fallback_worker_id: busy_wid,
                            };
                        }
                        let any_evicting =
                            inner.slots.values().any(|s| s.state == SlotState::Evicting);
                        if any_evicting && Instant::now() < deadline {
                            break SpillDecision::WaitTransition;
                        }
                        break SpillDecision::Route(busy_wid);
                    }

                    if scan.has_evicting {
                        let now = Instant::now();
                        if now < deadline {
                            let wait_dur = (deadline - now).min(Duration::from_millis(100));
                            let (guard, _) = self
                                .cv
                                .wait_timeout(inner, wait_dur)
                                .unwrap_or_else(|p| p.into_inner());
                            inner = guard;
                            continue;
                        }
                        break SpillDecision::NoMatch;
                    }

                    break SpillDecision::NoMatch;
                }
            };

            match decision {
                SpillDecision::NoMatch => return Ok(None),
                SpillDecision::Route(worker_id) => {
                    return Ok(Some(RouteTarget {
                        worker_id,
                        claimed_shared_key: None,
                        strip_blend_path: false,
                    }));
                }
                SpillDecision::WaitTransition => {
                    let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                    let _ = self
                        .cv
                        .wait_timeout(inner, Duration::from_millis(50))
                        .unwrap_or_else(|p| p.into_inner());
                    continue;
                }
                SpillDecision::TrySpill { fallback_worker_id } => {
                    // Check memory headroom outside `self.inner` so process footprint syscalls
                    // never hold the pool mutex.
                    if !self.has_spillover_memory_headroom() {
                        return Ok(Some(RouteTarget {
                            worker_id: fallback_worker_id,
                            claimed_shared_key: None,
                            strip_blend_path: false,
                        }));
                    }

                    // Atomically re-verify conditions and reserve the spillover `Starting` slot.
                    enum ReserveOutcome {
                        Spawn {
                            slot_id: usize,
                            socket_path: PathBuf,
                            worker_pid: Arc<AtomicU32>,
                            in_flight: Arc<AtomicUsize>,
                            heavy_in_flight: Arc<AtomicUsize>,
                            last_used_ms: Arc<AtomicU64>,
                            scheduler: Arc<FairScheduler>,
                        },
                        Route(usize),
                        Retry,
                    }

                    let reserve = {
                        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                        if inner.shutting_down {
                            return Err(RpcError::worker_unavailable("daemon shutting down"));
                        }

                        // Re-check whether a matching slot became idle or another thread already
                        // started a spillover worker while we measured memory headroom.
                        let scan = scan_blend_pool_slots(&inner.slots, requested_blend);

                        if let Some(wid) = scan.best_idle {
                            ReserveOutcome::Route(wid)
                        } else if scan.has_starting {
                            ReserveOutcome::Retry
                        } else if inner.slots.len() < self.config.max_workers {
                            let slot_id = inner.next_slot_id;
                            inner.next_slot_id = inner.next_slot_id.saturating_add(1);
                            let spill_key = format!("spill:{requested_blend}:{slot_id}");
                            let socket_path = next_worker_socket_path();
                            let worker_pid = Arc::new(AtomicU32::new(0));
                            let in_flight = Arc::new(AtomicUsize::new(0));
                            let heavy_in_flight = Arc::new(AtomicUsize::new(0));
                            let last_used_ms = Arc::new(AtomicU64::new(self.shared.elapsed_ms()));
                            let scheduler = Arc::new(FairScheduler::new(Arc::clone(&self.shared)));
                            inner.slots.insert(
                                slot_id,
                                WorkerSlot {
                                    id: slot_id,
                                    is_shared: false,
                                    project_key: Some(spill_key),
                                    blend_path: Some(requested_blend.to_owned()),
                                    sessions: BTreeSet::new(),
                                    state: SlotState::Starting,
                                    worker_pid: Arc::clone(&worker_pid),
                                    in_flight: Arc::clone(&in_flight),
                                    heavy_in_flight: Arc::clone(&heavy_in_flight),
                                    last_used_ms: Arc::clone(&last_used_ms),
                                    scheduler: Arc::clone(&scheduler),
                                    socket_path: socket_path.clone(),
                                    thread: None,
                                },
                            );
                            ReserveOutcome::Spawn {
                                slot_id,
                                socket_path,
                                worker_pid,
                                in_flight,
                                heavy_in_flight,
                                last_used_ms,
                                scheduler,
                            }
                        } else if let Some(wid) = scan.best_busy {
                            ReserveOutcome::Route(wid)
                        } else {
                            ReserveOutcome::Retry
                        }
                    };

                    match reserve {
                        ReserveOutcome::Route(worker_id) => {
                            return Ok(Some(RouteTarget {
                                worker_id,
                                claimed_shared_key: None,
                                strip_blend_path: false,
                            }));
                        }
                        ReserveOutcome::Retry => continue,
                        ReserveOutcome::Spawn {
                            slot_id,
                            socket_path,
                            worker_pid,
                            in_flight,
                            heavy_in_flight,
                            last_used_ms,
                            scheduler,
                        } => {
                            let mut reservation = SlotReservationGuard {
                                pool: self,
                                slot_id: Some(slot_id),
                            };
                            match self.finish_spawn_reserved_slot(
                                slot_id,
                                socket_path,
                                worker_pid,
                                in_flight,
                                heavy_in_flight,
                                last_used_ms,
                                scheduler,
                            ) {
                                Ok(()) => {
                                    reservation.disarm();
                                    return Ok(Some(RouteTarget {
                                        worker_id: slot_id,
                                        claimed_shared_key: None,
                                        strip_blend_path: false,
                                    }));
                                }
                                Err(err) => {
                                    drop(reservation);
                                    eprintln!(
                                        "[albedo-arbiter] warning: spillover worker {slot_id} spawn failed for '{requested_blend}' ({err}); falling back to worker {fallback_worker_id}"
                                    );
                                    return Ok(Some(RouteTarget {
                                        worker_id: fallback_worker_id,
                                        claimed_shared_key: None,
                                        strip_blend_path: false,
                                    }));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn find_or_wait_slot_by_key(
        &self,
        key: &str,
        require_private: bool,
    ) -> Result<Option<RouteTarget>, RpcError> {
        let deadline = Instant::now() + self.config.ready_timeout + Duration::from_secs(5);
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if inner.shutting_down {
                return Err(RpcError::worker_unavailable("daemon shutting down"));
            }
            if let Some(slot) = inner.slots.values().find(|s| {
                (!require_private || !s.is_shared) && s.project_key.as_deref() == Some(key)
            }) {
                match slot.state {
                    SlotState::Active => {
                        return Ok(Some(RouteTarget {
                            worker_id: slot.id,
                            claimed_shared_key: None,
                            strip_blend_path: false,
                        }));
                    }
                    SlotState::Starting | SlotState::Evicting => {
                        let now = Instant::now();
                        if now >= deadline {
                            return Err(RpcError::worker_unavailable(format!(
                                "timed out waiting for worker slot for '{key}'"
                            )));
                        }
                        let wait_dur = (deadline - now).min(Duration::from_millis(100));
                        let (guard, _) = self
                            .cv
                            .wait_timeout(inner, wait_dur)
                            .unwrap_or_else(|p| p.into_inner());
                        inner = guard;
                        continue;
                    }
                }
            }
            return Ok(None);
        }
    }

    fn try_claim_shared_slot_for_key(
        &self,
        key: &str,
        blend_path: Option<&str>,
    ) -> Option<RouteTarget> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let slot = inner.slots.get_mut(&0)?;
        if slot.state != SlotState::Active
            || slot.project_key.is_some()
            || slot.blend_path.is_some()
        {
            return None;
        }
        let only_default = slot.sessions.is_empty()
            || (slot.sessions.len() == 1 && slot.sessions.contains(DEFAULT_SESSION));
        if !only_default {
            return None;
        }
        slot.project_key = Some(key.to_owned());
        if let Some(bp) = blend_path {
            slot.blend_path = Some(bp.to_owned());
        }
        Some(RouteTarget {
            worker_id: 0,
            claimed_shared_key: Some(key.to_owned()),
            strip_blend_path: false,
        })
    }

    fn allocate_private_slot(
        self: &Arc<Self>,
        project_key: String,
        blend_path: Option<String>,
        explicit_private: bool,
    ) -> Result<usize, RpcError> {
        let wait_deadline = Instant::now() + self.config.ready_timeout + Duration::from_secs(5);
        loop {
            enum SlotAction {
                Reuse(usize),
                SpawnReserved {
                    slot_id: usize,
                    socket_path: PathBuf,
                    worker_pid: Arc<AtomicU32>,
                    in_flight: Arc<AtomicUsize>,
                    heavy_in_flight: Arc<AtomicUsize>,
                    last_used_ms: Arc<AtomicU64>,
                    scheduler: Arc<FairScheduler>,
                },
                Full {
                    has_evicting: bool,
                    active_workers: usize,
                },
            }

            let action = {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    if inner.shutting_down {
                        return Err(RpcError::worker_unavailable("daemon shutting down"));
                    }
                    // Double-check if another thread raced to spawn or activate the same key.
                    if let Some(existing) = inner.slots.values().find(|s| {
                        (!explicit_private || !s.is_shared)
                            && s.project_key.as_deref() == Some(project_key.as_str())
                    }) {
                        match existing.state {
                            SlotState::Active => {
                                break SlotAction::Reuse(existing.id);
                            }
                            SlotState::Starting | SlotState::Evicting => {
                                let now = Instant::now();
                                if now >= wait_deadline {
                                    return Err(RpcError::worker_unavailable(format!(
                                        "timed out waiting for private worker for '{project_key}'"
                                    )));
                                }
                                let wait_dur =
                                    (wait_deadline - now).min(Duration::from_millis(100));
                                let (guard, _) = self
                                    .cv
                                    .wait_timeout(inner, wait_dur)
                                    .unwrap_or_else(|p| p.into_inner());
                                inner = guard;
                                continue;
                            }
                        }
                    }

                    // Count ALL slots (`Starting`, `Active`, `Evicting`) against `max_workers`
                    // and reserve a `SlotState::Starting` slot atomically BEFORE releasing lock.
                    if inner.slots.len() < self.config.max_workers {
                        let slot_id = inner.next_slot_id;
                        inner.next_slot_id = inner.next_slot_id.saturating_add(1);
                        let socket_path = next_worker_socket_path();
                        let worker_pid = Arc::new(AtomicU32::new(0));
                        let in_flight = Arc::new(AtomicUsize::new(0));
                        let heavy_in_flight = Arc::new(AtomicUsize::new(0));
                        let last_used_ms = Arc::new(AtomicU64::new(self.shared.elapsed_ms()));
                        let scheduler = Arc::new(FairScheduler::new(Arc::clone(&self.shared)));
                        inner.slots.insert(
                            slot_id,
                            WorkerSlot {
                                id: slot_id,
                                is_shared: false,
                                project_key: Some(project_key.clone()),
                                blend_path: blend_path.clone(),
                                sessions: BTreeSet::new(),
                                state: SlotState::Starting,
                                worker_pid: Arc::clone(&worker_pid),
                                in_flight: Arc::clone(&in_flight),
                                heavy_in_flight: Arc::clone(&heavy_in_flight),
                                last_used_ms: Arc::clone(&last_used_ms),
                                scheduler: Arc::clone(&scheduler),
                                socket_path: socket_path.clone(),
                                thread: None,
                            },
                        );
                        break SlotAction::SpawnReserved {
                            slot_id,
                            socket_path,
                            worker_pid,
                            in_flight,
                            heavy_in_flight,
                            last_used_ms,
                            scheduler,
                        };
                    }

                    let has_evicting = inner.slots.values().any(|s| s.state == SlotState::Evicting);
                    break SlotAction::Full {
                        has_evicting,
                        active_workers: inner.slots.len(),
                    };
                }
            };

            match action {
                SlotAction::Reuse(id) => return Ok(id),
                SlotAction::SpawnReserved {
                    slot_id,
                    socket_path,
                    worker_pid,
                    in_flight,
                    heavy_in_flight,
                    last_used_ms,
                    scheduler,
                } => {
                    let mut reservation = SlotReservationGuard {
                        pool: self,
                        slot_id: Some(slot_id),
                    };
                    match self.finish_spawn_reserved_slot(
                        slot_id,
                        socket_path,
                        worker_pid,
                        in_flight,
                        heavy_in_flight,
                        last_used_ms,
                        scheduler,
                    ) {
                        Ok(()) => {
                            reservation.disarm();
                            return Ok(slot_id);
                        }
                        Err(err) => {
                            drop(reservation);
                            return Err(RpcError::worker_unavailable(format!(
                                "failed to spawn private worker {slot_id}: {err}"
                            )));
                        }
                    }
                }
                SlotAction::Full {
                    has_evicting,
                    active_workers,
                } => {
                    // Pool is at `max_workers`: checkpoint and evict the coldest idle private worker.
                    if self.evict_coldest_idle_private_worker(None) {
                        continue;
                    }

                    if has_evicting && Instant::now() < wait_deadline {
                        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                        let still_evicting =
                            inner.slots.values().any(|s| s.state == SlotState::Evicting);
                        if still_evicting {
                            let _ = self
                                .cv
                                .wait_timeout(inner, Duration::from_millis(50))
                                .unwrap_or_else(|p| p.into_inner());
                            continue;
                        }
                    }

                    if !explicit_private {
                        let target = self.shared_slot_target()?;
                        return Ok(target.worker_id);
                    }

                    return Err(RpcError::with_data(
                        albedo_proto::ERR_WORKER_UNAVAILABLE,
                        format!(
                            "worker pool saturated ({active_workers}/{} workers active and busy); cannot allocate private worker for '{project_key}'",
                            self.config.max_workers
                        ),
                        json!({
                            "reason": "worker_pool_saturated",
                            "active_workers": active_workers,
                            "max_workers": self.config.max_workers,
                            "project_key": project_key,
                        }),
                    ));
                }
            }
        }
    }

    fn shared_slot_target(&self) -> Result<RouteTarget, RpcError> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let _slot = inner
            .slots
            .get(&0)
            .ok_or_else(|| RpcError::worker_unavailable("shared worker 0 unavailable"))?;
        Ok(RouteTarget {
            worker_id: 0,
            claimed_shared_key: None,
            strip_blend_path: false,
        })
    }

    /// Export every active session owned by the coldest idle private worker to its own durable
    /// checkpoint `.blend` under `<store_dir>/checkpoints/<worker_id>_<sanitized_session>.blend`,
    /// record best-effort `branch.snapshot` metadata, and evict the worker cleanly.
    ///
    /// If exporting ANY session fails, aborts eviction of that worker without terminating it
    /// and returns `false` rather than silently losing unsaved edits.
    fn evict_coldest_idle_private_worker(&self, exclude_worker_id: Option<usize>) -> bool {
        struct EvictCandidate {
            id: usize,
            project_key: Option<String>,
            blend_path: Option<String>,
            sessions: Vec<String>,
            scheduler: Arc<FairScheduler>,
            socket_path: PathBuf,
        }

        let candidate = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let chosen_id = inner
                .slots
                .values()
                .filter(|s| {
                    !s.is_shared
                        && s.state == SlotState::Active
                        && Some(s.id) != exclude_worker_id
                        && s.scheduler.queued_len() == 0
                        && s.in_flight.load(Ordering::Acquire) == 0
                })
                .min_by_key(|s| {
                    let has_sessions = !s.sessions.is_empty();
                    let last_used = s.last_used_ms.load(Ordering::Acquire);
                    (has_sessions, last_used, s.id)
                })
                .map(|s| s.id);

            let Some(id) = chosen_id else {
                return false;
            };
            let slot = inner.slots.get_mut(&id).expect("chosen slot exists");
            slot.state = SlotState::Evicting;
            slot.scheduler.set_evicting(true);
            EvictCandidate {
                id,
                project_key: slot.project_key.clone(),
                blend_path: slot.blend_path.clone(),
                sessions: slot.sessions.iter().cloned().collect(),
                scheduler: Arc::clone(&slot.scheduler),
                socket_path: slot.socket_path.clone(),
            }
        };

        let candidate_id = candidate.id;
        let abort_eviction = |created_paths: &[PathBuf], reason: &str| -> bool {
            eprintln!(
                "[albedo-arbiter] warning: aborting eviction of worker {candidate_id}: {reason}"
            );
            for path in created_paths {
                let _ = fs::remove_file(path);
            }
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(slot) = inner.slots.get_mut(&candidate_id)
                && slot.state == SlotState::Evicting
            {
                slot.state = SlotState::Active;
                slot.scheduler.set_evicting(false);
            }
            self.cv.notify_all();
            false
        };

        // 1) Export EVERY active session owned by this worker to its own durable checkpoint
        //    `.blend` before terminating the worker. Abort eviction on ANY failure.
        let mut checkpoint_paths: HashMap<String, String> = HashMap::new();
        let mut created_files: Vec<PathBuf> = Vec::new();

        if !candidate.sessions.is_empty() {
            let checkpoints_dir = self.config.store_dir.join("checkpoints");
            if let Err(err) = fs::create_dir_all(&checkpoints_dir) {
                return abort_eviction(
                    &created_files,
                    &format!(
                        "failed to create checkpoint directory '{}': {err}",
                        checkpoints_dir.display()
                    ),
                );
            }

            for sess in &candidate.sessions {
                let sanitized = sanitize_checkpoint_session(sess);
                let checkpoint_path =
                    checkpoints_dir.join(format!("{candidate_id}_{sanitized}.blend"));
                let (tx, rx) = mpsc::sync_channel(1);
                let now = Instant::now();
                let export_req = RpcRequest::new(
                    0,
                    METHOD_EXPORT,
                    json!({
                        "session": sess,
                        "format": "blend",
                        "output_path": checkpoint_path.display().to_string(),
                    }),
                );
                let enqueued = candidate.scheduler.enqueue_eviction(DispatchJob {
                    request: export_req,
                    reply_tx: Some(tx),
                    session_key: CONTROL_SESSION_KEY.to_owned(),
                    priority: PriorityClass::Control,
                    enqueued_at: now,
                    sched_enqueued_at: now,
                    mutation_guard: None,
                    sequence_cont: None,
                    bypass_memory_admission: true,
                    retire_expected_gen: None,
                    retire_wait_tx: None,
                });
                if enqueued.is_err() {
                    return abort_eviction(
                        &created_files,
                        &format!("failed to enqueue checkpoint export for session '{sess}'"),
                    );
                }
                let resp = match rx.recv_timeout(EVICT_CHECKPOINT_TIMEOUT) {
                    Ok(resp) => resp,
                    Err(err) => {
                        return abort_eviction(
                            &created_files,
                            &format!(
                                "checkpoint export timed out or disconnected for session '{sess}': {err}"
                            ),
                        );
                    }
                };
                if let Some(rpc_err) = resp.error {
                    return abort_eviction(
                        &created_files,
                        &format!(
                            "checkpoint export failed for session '{sess}': {}",
                            rpc_err.message
                        ),
                    );
                }
                let saved_path = resp
                    .result
                    .as_ref()
                    .and_then(|v| v.get("output_path"))
                    .and_then(Value::as_str)
                    .map(PathBuf::from)
                    .unwrap_or_else(|| checkpoint_path.clone());
                if !saved_path.is_file() {
                    return abort_eviction(
                        &created_files,
                        &format!(
                            "checkpoint export for session '{sess}' did not write file '{}'",
                            saved_path.display()
                        ),
                    );
                }
                let saved_str = saved_path.display().to_string();
                created_files.push(saved_path);
                checkpoint_paths.insert(sess.clone(), saved_str);
            }
        }

        // 2) Record best-effort branch.snapshot metadata in AlbedoStore for each session.
        let mut snapshots: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
        for sess in &candidate.sessions {
            let (tx, rx) = mpsc::sync_channel(1);
            let now = Instant::now();
            let snap_req = RpcRequest::new(
                0,
                METHOD_BRANCH_SNAPSHOT,
                json!({
                    "session": sess,
                    "label": "arbiter_evict_checkpoint",
                }),
            );
            let enqueued = candidate.scheduler.enqueue_eviction(DispatchJob {
                request: snap_req,
                reply_tx: Some(tx),
                session_key: CONTROL_SESSION_KEY.to_owned(),
                priority: PriorityClass::Control,
                enqueued_at: now,
                sched_enqueued_at: now,
                mutation_guard: None,
                sequence_cont: None,
                bypass_memory_admission: true,
                retire_expected_gen: None,
                retire_wait_tx: None,
            });
            if enqueued.is_ok()
                && let Ok(resp) = rx.recv_timeout(EVICT_CHECKPOINT_TIMEOUT)
                && let Some(val) = resp.result
            {
                let store_hash = val
                    .get("store_root_hash")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let worker_cid = val
                    .get("commit_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                snapshots.insert(sess.clone(), (store_hash, worker_cid));
            }
        }

        // 3) Take the dispatcher thread handle, close scheduler, and join cleanly to reap worker.
        let thread_handle = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner
                .slots
                .get_mut(&candidate_id)
                .and_then(|s| s.thread.take())
        };
        candidate.scheduler.close();
        if let Some(handle) = thread_handle {
            let _ = handle.join();
        }
        let _ = fs::remove_file(&candidate.socket_path);

        // 4) Invalidate read cache and record each suspended session with its OWN
        //    `checkpoint_blend_path` for transparent wake-up.
        self.shared.read_cache.invalidate_worker(candidate_id);
        for sess in &candidate.sessions {
            self.shared
                .read_cache
                .invalidate_session(candidate_id, sess);
        }
        self.shared
            .evictions_triggered
            .fetch_add(1, Ordering::AcqRel);

        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.slots.remove(&candidate_id);
        for sess in candidate.sessions {
            if inner.session_to_worker.get(&sess).copied() == Some(candidate_id) {
                inner.session_to_worker.remove(&sess);
                let (store_root_hash, worker_commit_id) =
                    snapshots.remove(&sess).unwrap_or((None, None));
                let checkpoint_blend_path = checkpoint_paths.remove(&sess).unwrap_or_default();
                let isolation = if candidate
                    .project_key
                    .as_deref()
                    .is_some_and(|k| k.starts_with("session:") || k.starts_with("project:"))
                {
                    Some("private".to_owned())
                } else {
                    None
                };
                inner.suspended_sessions.insert(
                    sess.clone(),
                    SuspendedSession {
                        session: sess,
                        project_key: candidate.project_key.clone(),
                        isolation,
                        blend_path: candidate.blend_path.clone(),
                        checkpoint_blend_path,
                        store_root_hash,
                        worker_commit_id,
                    },
                );
            } else if let Some(unused_cp) = checkpoint_paths.remove(&sess) {
                let _ = fs::remove_file(unused_cp);
            }
        }
        self.cv.notify_all();
        true
    }

    fn shutdown(&self) {
        self.shared.jobs.cancel_all();
        let slots: Vec<WorkerSlot> = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.shutting_down = true;
            let keys: Vec<usize> = inner.slots.keys().copied().collect();
            let mut out = Vec::with_capacity(keys.len());
            for key in keys {
                if let Some(slot) = inner.slots.remove(&key) {
                    out.push(slot);
                }
            }
            inner.session_to_worker.clear();
            inner.session_gen.clear();
            inner.suspended_sessions.clear();
            inner.restoring_sessions.clear();
            self.cv.notify_all();
            out
        };

        for mut slot in slots {
            slot.scheduler.close();
            if let Some(handle) = slot.thread.take() {
                let _ = handle.join();
            }
            let _ = fs::remove_file(&slot.socket_path);
        }
    }
}

#[derive(Clone)]
struct ControlContext {
    pool: Arc<WorkerPool>,
    memory_guard: MemoryGuard,
    store: Arc<Mutex<AlbedoStore>>,
    leases: LeaseManager,
    worker_commit_to_store: Arc<Mutex<HashMap<String, BlobHash>>>,
    shared: Arc<SharedState>,
}

impl ControlContext {
    fn is_control_method(method: &str) -> bool {
        preemption::is_control(method)
            || matches!(
                method,
                METHOD_ARBITER_STATUS
                    | METHOD_ALBEDO_STATUS
                    | METHOD_STORE_COMMITS
                    | METHOD_STORE_DIFF
                    | METHOD_STORE_GC
                    | METHOD_LEASE_ACQUIRE
                    | METHOD_LEASE_RELEASE
                    | METHOD_LEASE_LIST
            )
    }

    fn dispatch(&self, id: RpcId, method: &str, params: &Value) -> RpcResponse {
        match method {
            METHOD_ARBITER_STATUS | METHOD_ALBEDO_STATUS => {
                let skip_health = params
                    .get("skip_worker_health")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.handle_status(id, skip_health)
            }
            albedo_proto::METHOD_ARBITER_CREDITS => {
                let ledger = self.shared.ledger.lock().unwrap_or_else(|p| p.into_inner());
                let mut value = ledger.snapshot();
                value["enabled"] = json!(self.shared.fair_gpu);
                RpcResponse::ok(id, value)
            }
            m if preemption::is_control(m) => match self.shared.jobs.command(m, params) {
                Ok(data) => RpcResponse::ok(id, data),
                Err(err) => RpcResponse::err(id, err),
            },
            METHOD_STORE_COMMITS => self.handle_store_commits(id, params),
            METHOD_STORE_DIFF => self.handle_store_diff(id, params),
            METHOD_STORE_GC => self.handle_store_gc(id),
            METHOD_LEASE_ACQUIRE => self.handle_lease_acquire(id, params),
            METHOD_LEASE_RELEASE => self.handle_lease_release(id, params),
            METHOD_LEASE_LIST => self.handle_lease_list(id, params),
            _ => RpcResponse::err(id, RpcError::method_not_found(method)),
        }
    }

    fn handle_status(&self, id: RpcId, skip_worker_health: bool) -> RpcResponse {
        let worker_health = if skip_worker_health {
            None
        } else if let Some(sched) = self.pool.slot_scheduler(0) {
            let (tx, rx) = mpsc::sync_channel(1);
            let now = Instant::now();
            let health_req = RpcRequest::new(0, METHOD_HEALTH, json!({}));
            if sched
                .enqueue(DispatchJob {
                    request: health_req,
                    reply_tx: Some(tx),
                    session_key: CONTROL_SESSION_KEY.to_owned(),
                    priority: PriorityClass::Control,
                    enqueued_at: now,
                    sched_enqueued_at: now,
                    mutation_guard: None,
                    sequence_cont: None,
                    bypass_memory_admission: false,
                    retire_expected_gen: None,
                    retire_wait_tx: None,
                })
                .is_ok()
            {
                match rx.recv_timeout(Duration::from_secs(30)) {
                    Ok(resp) => resp.into_result().ok().inspect(|val| {
                        if let Some(arr) = val.get("sessions").and_then(Value::as_array) {
                            let sessions: Vec<String> = arr
                                .iter()
                                .filter_map(Value::as_str)
                                .map(str::to_owned)
                                .collect();
                            self.pool.sync_worker_sessions(0, &sessions);
                        }
                    }),
                    Err(_) => None,
                }
            } else {
                None
            }
        } else {
            None
        };

        let worker_pid = self.pool.primary_worker_pid();
        let (memory, worker_pool) = self.pool.pool_summary();
        let latency = self
            .shared
            .latency
            .lock()
            .map(|l| l.snapshot())
            .unwrap_or_default();
        let queue_wait_latency = self
            .shared
            .queue_wait_latency
            .lock()
            .map(|l| l.snapshot())
            .unwrap_or_default();
        let exec_latency = self
            .shared
            .exec_latency
            .lock()
            .map(|l| l.snapshot())
            .unwrap_or_default();
        let last_timing = self
            .shared
            .last_timing
            .lock()
            .map(|t| t.clone())
            .unwrap_or_default();
        let (sessions_stats, fairness_ratio) = self.shared.snapshot_session_stats();
        let store_commits = self
            .store
            .lock()
            .ok()
            .and_then(|s| s.list_commits(None).ok())
            .map(|c| c.len())
            .unwrap_or(0);

        let _ = &self.memory_guard;

        let status = ArbiterStatus {
            ok: worker_pid.is_some() && (skip_worker_health || worker_health.is_some()),
            daemon_pid: self.shared.daemon_pid,
            worker_pid,
            worker_restarts: self.shared.worker_restarts.load(Ordering::Acquire),
            socket_path: self.shared.socket_path.clone(),
            uptime_secs: self.shared.started_at.elapsed().as_secs_f64(),
            total_requests: self.shared.total_requests.load(Ordering::Acquire),
            active_requests: self.shared.active_requests.load(Ordering::Acquire),
            rejected_memory_requests: self.shared.rejected_memory_requests.load(Ordering::Acquire),
            evictions_triggered: self.shared.evictions_triggered.load(Ordering::Acquire),
            active_sessions: self.pool.all_sessions(),
            memory,
            latency,
            queue_wait_p95_ms: queue_wait_latency.p95_ms,
            queue_wait_ms: last_timing.queue_wait_ms,
            exec_ms: last_timing.exec_ms,
            total_ms: last_timing.total_ms,
            queue_wait_latency,
            exec_latency,
            read_cache_hits: self.shared.read_cache_hits.load(Ordering::Acquire),
            scheduler_fair_enqueued: self.shared.scheduler_fair_enqueued.load(Ordering::Acquire),
            coalesced_requests: self.shared.coalesced_requests.load(Ordering::Acquire),
            queued_requests: self.pool.total_queued(),
            interrupted_sequences: self.shared.interrupted_sequences.load(Ordering::Acquire),
            sessions_stats,
            fairness_ratio,
            worker_pool,
            worker_health,
            store_commits,
        };

        match RpcResponse::ok_typed(id.clone(), &status) {
            Ok(resp) => resp,
            Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
        }
    }

    fn handle_store_commits(&self, id: RpcId, params: &Value) -> RpcResponse {
        let session = params.get("session").and_then(Value::as_str);
        let store = self.store.lock().unwrap_or_else(|p| p.into_inner());
        match store.list_commits(session) {
            Ok(commits) => {
                match RpcResponse::ok_typed(id.clone(), &json!({ "commits": commits })) {
                    Ok(resp) => resp,
                    Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
                }
            }
            Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
        }
    }

    fn handle_store_diff(&self, id: RpcId, params: &Value) -> RpcResponse {
        let Some(from_raw) = params.get("from").and_then(Value::as_str) else {
            return RpcResponse::err(id, RpcError::invalid_params("missing string field 'from'"));
        };
        let Some(to_raw) = params.get("to").and_then(Value::as_str) else {
            return RpcResponse::err(id, RpcError::invalid_params("missing string field 'to'"));
        };
        let Some(from_hash) = resolve_store_commit_shared(&self.worker_commit_to_store, from_raw)
        else {
            return RpcResponse::err(
                id,
                RpcError::invalid_params(format!("unknown commit reference: {from_raw}")),
            );
        };
        let Some(to_hash) = resolve_store_commit_shared(&self.worker_commit_to_store, to_raw)
        else {
            return RpcResponse::err(
                id,
                RpcError::invalid_params(format!("unknown commit reference: {to_raw}")),
            );
        };

        let store = self.store.lock().unwrap_or_else(|p| p.into_inner());
        match store.diff_commits(&from_hash, &to_hash) {
            Ok(diff) => match RpcResponse::ok_typed(id.clone(), &diff) {
                Ok(resp) => resp,
                Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
            },
            Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
        }
    }

    fn handle_store_gc(&self, id: RpcId) -> RpcResponse {
        let store = self.store.lock().unwrap_or_else(|p| p.into_inner());
        match store.evict_unreferenced_blobs() {
            Ok(report) => match RpcResponse::ok_typed(id.clone(), &report) {
                Ok(resp) => resp,
                Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
            },
            Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
        }
    }

    fn handle_lease_acquire(&self, id: RpcId, params: &Value) -> RpcResponse {
        let parsed: LeaseAcquireParams = match serde_json::from_value(params.clone()) {
            Ok(p) => p,
            Err(err) => {
                return RpcResponse::err(
                    id,
                    RpcError::invalid_params(format!("invalid lease.acquire params: {err}")),
                );
            }
        };
        let agent_id = parsed.agent_id.trim();
        if agent_id.is_empty() {
            return RpcResponse::err(
                id,
                RpcError::invalid_params("lease.acquire requires a non-empty 'agent_id'"),
            );
        }
        if !parsed.ttl_secs.is_finite() || parsed.ttl_secs <= 0.0 {
            return RpcResponse::err(
                id,
                RpcError::invalid_params("lease.acquire requires a positive finite 'ttl_secs'"),
            );
        }

        match self
            .leases
            .acquire(&parsed.session, agent_id, &parsed.objects, parsed.ttl_secs)
        {
            Ok(res) => match RpcResponse::ok_typed(id.clone(), &res) {
                Ok(resp) => resp,
                Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
            },
            Err(conflicts) => {
                RpcResponse::err(id, format_lease_conflict_error(&parsed.session, &conflicts))
            }
        }
    }

    fn handle_lease_release(&self, id: RpcId, params: &Value) -> RpcResponse {
        let parsed: LeaseReleaseParams = match serde_json::from_value(params.clone()) {
            Ok(p) => p,
            Err(err) => {
                return RpcResponse::err(
                    id,
                    RpcError::invalid_params(format!("invalid lease.release params: {err}")),
                );
            }
        };
        let agent_id = parsed.agent_id.trim();
        if agent_id.is_empty() {
            return RpcResponse::err(
                id,
                RpcError::invalid_params("lease.release requires a non-empty 'agent_id'"),
            );
        }

        let res = self
            .leases
            .release(&parsed.session, agent_id, parsed.objects.as_deref());
        match RpcResponse::ok_typed(id.clone(), &res) {
            Ok(resp) => resp,
            Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
        }
    }

    fn handle_lease_list(&self, id: RpcId, params: &Value) -> RpcResponse {
        let parsed: LeaseListParams = match serde_json::from_value(params.clone()) {
            Ok(p) => p,
            Err(err) => {
                return RpcResponse::err(
                    id,
                    RpcError::invalid_params(format!("invalid lease.list params: {err}")),
                );
            }
        };

        let res = self.leases.list(parsed.session.as_deref());
        match RpcResponse::ok_typed(id.clone(), &res) {
            Ok(resp) => resp,
            Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
        }
    }
}

fn resolve_store_commit_shared(
    worker_commit_to_store: &Mutex<HashMap<String, BlobHash>>,
    raw: &str,
) -> Option<BlobHash> {
    if let Ok(map) = worker_commit_to_store.lock()
        && let Some(mapped) = map.get(raw)
    {
        return Some(mapped.clone());
    }
    BlobHash::from_hex(raw).ok()
}

/// Multi-tenant Albedo control-plane daemon.
pub struct ArbiterDaemon;

impl ArbiterDaemon {
    /// Start the daemon: open `AlbedoStore`, spawn and verify the primary resident worker,
    /// bind the public Unix socket, and launch the bounded multi-worker pool + accept loop.
    pub fn start(config: DaemonConfig) -> Result<DaemonHandle, ArbiterError> {
        Self::start_with_policy(
            config,
            std::env::var("ALBEDO_FAIR_GPU").is_ok_and(|v| v == "1"),
        )
    }

    fn start_with_policy(
        config: DaemonConfig,
        fair_gpu: bool,
    ) -> Result<DaemonHandle, ArbiterError> {
        if config.max_workers == 0 || config.max_workers > MAX_WORKERS_LIMIT {
            return Err(ArbiterError::InvalidWorkerPool(format!(
                "max_workers must be between 1 and {MAX_WORKERS_LIMIT} (got {})",
                config.max_workers
            )));
        }

        let memory_guard = match config.override_total_ram_bytes {
            Some(total_ram) => MemoryGuard::with_total_ram_bytes(config.memory_policy, total_ram)?,
            None => MemoryGuard::new(config.memory_policy)?,
        };

        let store = Arc::new(Mutex::new(AlbedoStore::open(&config.store_dir)?));
        let worker_socket = config.resolved_worker_socket();

        if let Some(parent) = config.client_socket.parent() {
            fs::create_dir_all(parent)?;
        }
        if let Some(parent) = worker_socket.parent() {
            fs::create_dir_all(parent)?;
        }

        // Remove stale client socket file before binding.
        if config.client_socket.exists() {
            if UnixStream::connect(&config.client_socket).is_ok() {
                return Err(ArbiterError::Io(std::io::Error::new(
                    std::io::ErrorKind::AddrInUse,
                    format!(
                        "another Albedo daemon is already listening on {}",
                        config.client_socket.display()
                    ),
                )));
            }
            let _ = fs::remove_file(&config.client_socket);
        }

        let shared = Arc::new(SharedState {
            fair_gpu,
            ledger: Mutex::default(),
            jobs: preemption::Jobs::default(),
            daemon_pid: std::process::id(),
            worker_pid: AtomicU32::new(0),
            worker_restarts: AtomicU64::new(0),
            total_requests: AtomicU64::new(0),
            active_requests: AtomicUsize::new(0),
            active_connections: AtomicUsize::new(0),
            rejected_memory_requests: AtomicU64::new(0),
            evictions_triggered: AtomicU64::new(0),
            read_cache_hits: AtomicU64::new(0),
            scheduler_fair_enqueued: AtomicU64::new(0),
            coalesced_requests: AtomicU64::new(0),
            interrupted_sequences: AtomicU64::new(0),
            started_at: Instant::now(),
            socket_path: config.client_socket.display().to_string(),
            respect_signals: config.respect_signals,
            latency: Mutex::new(LatencyTracker::default()),
            queue_wait_latency: Mutex::new(LatencyTracker::default()),
            exec_latency: Mutex::new(LatencyTracker::default()),
            last_timing: Mutex::new(RpcTimingTelemetry::default()),
            session_metrics: Mutex::new(BTreeMap::new()),
            read_cache: Arc::new(ReadOnlyCache::new(
                fair_gpu && matches!(&config.worker_command, WorkerCommand::Blender { .. }),
            )),
        });

        let leases = LeaseManager::new();
        let session_heads = Arc::new(Mutex::new(HashMap::new()));
        let worker_commit_to_store = Arc::new(Mutex::new(HashMap::new()));

        let pool = WorkerPool::start(
            WorkerPoolConfig {
                worker_command: config.worker_command.clone(),
                primary_worker_socket: worker_socket.clone(),
                store_dir: config.store_dir.clone(),
                max_workers: config.max_workers,
                ready_timeout: config.worker_ready_timeout,
                request_timeout: config.worker_request_timeout,
                verbose: config.verbose,
            },
            memory_guard.clone(),
            Arc::clone(&store),
            leases.clone(),
            Arc::clone(&session_heads),
            Arc::clone(&worker_commit_to_store),
            Arc::clone(&shared),
        )?;

        let control = ControlContext {
            pool: Arc::clone(&pool),
            memory_guard,
            store,
            leases,
            worker_commit_to_store,
            shared: Arc::clone(&shared),
        };

        let listener = UnixListener::bind(&config.client_socket)?;
        listener.set_nonblocking(true)?;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let accept_stop = Arc::clone(&stop_flag);
        let accept_shared = Arc::clone(&shared);
        let accept_thread =
            thread::Builder::new()
                .name("albedo-accept".into())
                .spawn(move || {
                    run_accept_loop(listener, control, accept_stop, accept_shared);
                })?;

        Ok(DaemonHandle {
            client_socket: config.client_socket,
            worker_socket,
            stop_flag,
            shared,
            pool,
            accept_thread: Some(accept_thread),
        })
    }
}

fn run_accept_loop(
    listener: UnixListener,
    control: ControlContext,
    stop_flag: Arc<AtomicBool>,
    shared: Arc<SharedState>,
) {
    let fd = listener.as_raw_fd();
    let mut pollfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };

    while !stop_flag.load(Ordering::Acquire)
        && !(shared.respect_signals && global_shutdown_requested())
    {
        pollfd.revents = 0;
        // SAFETY: `pollfd` points to one valid `libc::pollfd` entry.
        let ready = unsafe { libc::poll(&raw mut pollfd, 1, 50) };
        if ready <= 0 {
            continue;
        }
        if (pollfd.revents & libc::POLLIN) == 0 {
            continue;
        }

        loop {
            match listener.accept() {
                Ok((stream, _addr)) => {
                    let conn_control = control.clone();
                    let conn_stop = Arc::clone(&stop_flag);
                    let conn_shared = Arc::clone(&shared);
                    conn_shared
                        .active_connections
                        .fetch_add(1, Ordering::AcqRel);
                    let _ = thread::Builder::new()
                        .name("albedo-client".into())
                        .spawn(move || {
                            handle_client_connection(
                                stream,
                                conn_control,
                                conn_stop,
                                Arc::clone(&conn_shared),
                            );
                            conn_shared
                                .active_connections
                                .fetch_sub(1, Ordering::AcqRel);
                        });
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
    }
}

fn handle_client_connection(
    stream: UnixStream,
    control: ControlContext,
    stop_flag: Arc<AtomicBool>,
    shared: Arc<SharedState>,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream);

    while !stop_flag.load(Ordering::Acquire)
        && !(shared.respect_signals && global_shutdown_requested())
    {
        match read_ndjson::<_, RpcRequest>(&mut reader) {
            Ok(Some(req)) => {
                if let Err(err) = req.validate().and_then(|()| {
                    // A JSON number would route to "default" here and be
                    // stringified to a different worker session by Python.
                    if !matches!(req.params["session"], Value::Null | Value::String(_)) {
                        return Err(RpcError::invalid_params("session must be a string or null"));
                    }
                    Ok(())
                }) {
                    if let Some(id) = req.id {
                        let resp = RpcResponse::err(id, err);
                        if write_ndjson(reader.get_mut(), &resp).is_err() {
                            break;
                        }
                    }
                    continue;
                }

                let enqueued_at = Instant::now();

                // Fast control-plane path: status, store, and lease RPCs run without blocking
                // behind busy render queues.
                if ControlContext::is_control_method(&req.method) {
                    if req.is_notification() {
                        continue;
                    }
                    let client_id = req.id.clone().unwrap_or(RpcId::Null);
                    shared.total_requests.fetch_add(1, Ordering::AcqRel);
                    let resp = control.dispatch(client_id, &req.method, &req.params);
                    let completed_at = Instant::now();
                    shared.record_timing(
                        CONTROL_SESSION_KEY,
                        &req.method,
                        enqueued_at,
                        enqueued_at,
                        completed_at,
                    );
                    if write_ndjson(reader.get_mut(), &resp).is_err() {
                        break;
                    }
                    continue;
                }

                let mut req = req;
                // The registration stays live until this synchronous RPC completes,
                // including enqueue retries and waiting for the snapshot renderer.
                let _registration = match shared.jobs.register(&mut req) {
                    Ok(registration) => registration,
                    Err(err) => {
                        if let Some(id) = req.id
                            && write_ndjson(reader.get_mut(), &RpcResponse::err(id, err)).is_err()
                        {
                            break;
                        }
                        continue;
                    }
                };

                // Fast-path revision-checked read-only cache bypass (`< 0.5 ms`):
                // serve pure read queries (`scene.skeleton`, `scene.inspect`, `scene.impact`,
                // `scene.memory_audit`, `verify`) directly without waiting on the worker
                // whenever `scene_revision` is current and no mutating RPC is pending.
                let bypass_cache = req
                    .params
                    .get("bypass_cache")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if !req.is_notification() && !bypass_cache && is_read_cacheable_method(&req.method)
                {
                    let session_id = extract_session_id(&req.params);
                    if !control.pool.is_session_suspended(&session_id) {
                        let worker_id = control.pool.lookup_worker_for_session(&session_id);
                        if let Some(cached) = shared.read_cache.lookup_if_clean(
                            worker_id,
                            &session_id,
                            &req.method,
                            &req.params,
                        ) {
                            let completed_at = Instant::now();
                            shared.total_requests.fetch_add(1, Ordering::AcqRel);
                            shared.read_cache_hits.fetch_add(1, Ordering::AcqRel);
                            shared.record_timing(
                                &session_id,
                                &req.method,
                                enqueued_at,
                                enqueued_at,
                                completed_at,
                            );
                            let client_id = req.id.clone().unwrap_or(RpcId::Null);
                            let resp = RpcResponse::ok(client_id, cached);
                            if write_ndjson(reader.get_mut(), &resp).is_err() {
                                break;
                            }
                            continue;
                        }
                    }
                }

                let enqueue_deadline =
                    Instant::now() + control.pool.config.ready_timeout + Duration::from_secs(10);
                let session_key = scheduler_session_key(&req.method, &req.params);
                let priority = classify_priority(&req.method);
                let is_open_method =
                    matches!(req.method.as_str(), METHOD_SESSION_OPEN | "scene.open");
                let is_notification = req.is_notification();
                let client_id = req.id.clone().unwrap_or(RpcId::Null);

                type RetireWaitRx = mpsc::Receiver<mpsc::Receiver<RpcResponse>>;
                let mut pending_reply: Option<(
                    RouteTarget,
                    mpsc::Receiver<RpcResponse>,
                    Option<RetireWaitRx>,
                )> = None;
                let mut break_connection = false;

                loop {
                    // Close suspended (checkpointed & evicted) sessions cleanly without respawning,
                    // waiting first if a restore or eviction is currently in flight.
                    if req.method == METHOD_SESSION_CLOSE {
                        let session_id = extract_session_id(&req.params);
                        match control.pool.try_close_suspended_session(&session_id) {
                            Ok(true) => {
                                let completed_at = Instant::now();
                                shared.total_requests.fetch_add(1, Ordering::AcqRel);
                                shared.record_timing(
                                    &session_id,
                                    &req.method,
                                    enqueued_at,
                                    enqueued_at,
                                    completed_at,
                                );
                                if let Some(cid) = req.id.clone() {
                                    let resp = RpcResponse::ok(
                                        cid,
                                        json!({
                                            "session": session_id,
                                            "closed": true,
                                            "was_suspended": true
                                        }),
                                    );
                                    if write_ndjson(reader.get_mut(), &resp).is_err() {
                                        break_connection = true;
                                    }
                                }
                                break;
                            }
                            Ok(false) => {}
                            Err(err) => {
                                if let Some(cid) = req.id.clone() {
                                    let resp = RpcResponse::err(cid, err);
                                    if write_ndjson(reader.get_mut(), &resp).is_err() {
                                        break_connection = true;
                                    }
                                }
                                break;
                            }
                        }
                    }

                    let route = match control.pool.route_request(&req.method, &req.params) {
                        Ok(r) => r,
                        Err(err) => {
                            if let Some(cid) = req.id.clone() {
                                let resp = RpcResponse::err(cid, err);
                                if write_ndjson(reader.get_mut(), &resp).is_err() {
                                    break_connection = true;
                                }
                            }
                            break;
                        }
                    };

                    let mut dispatch_req = req.clone();
                    if route.strip_blend_path
                        && let Some(obj) = dispatch_req.params.as_object_mut()
                    {
                        for key in ["blend_path", "blend", "file", "path", "filepath"] {
                            obj.remove(key);
                        }
                    }
                    let mutation_scope =
                        classify_mutation_scope(&dispatch_req.method, &dispatch_req.params);

                    if is_notification {
                        let job = DispatchJob {
                            request: dispatch_req,
                            reply_tx: None,
                            session_key: session_key.clone(),
                            priority,
                            enqueued_at,
                            sched_enqueued_at: enqueued_at,
                            mutation_guard: None,
                            sequence_cont: None,
                            bypass_memory_admission: false,
                            retire_expected_gen: None,
                            retire_wait_tx: None,
                        };
                        match control.pool.try_enqueue_active(
                            route.worker_id,
                            job,
                            mutation_scope,
                            enqueue_deadline,
                        ) {
                            Ok(()) => break,
                            Err(SlotEnqueueError::RetryRoute) => {
                                if let Some(claimed_key) = route.claimed_shared_key.as_deref() {
                                    control.pool.release_speculative_shared_claim(claimed_key);
                                }
                                if Instant::now() >= enqueue_deadline {
                                    break;
                                }
                                continue;
                            }
                            Err(SlotEnqueueError::Closed) => {
                                if let Some(claimed_key) = route.claimed_shared_key.as_deref() {
                                    control.pool.release_speculative_shared_claim(claimed_key);
                                }
                                break;
                            }
                        }
                    }

                    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                    let (retire_wait_tx, retire_wait_rx) = if is_open_method {
                        let (tx, rx) = mpsc::sync_channel(1);
                        (Some(tx), Some(rx))
                    } else {
                        (None, None)
                    };
                    let job = DispatchJob {
                        request: dispatch_req,
                        reply_tx: Some(reply_tx),
                        session_key: session_key.clone(),
                        priority,
                        enqueued_at,
                        sched_enqueued_at: enqueued_at,
                        mutation_guard: None,
                        sequence_cont: None,
                        bypass_memory_admission: false,
                        retire_expected_gen: None,
                        retire_wait_tx,
                    };
                    match control.pool.try_enqueue_active(
                        route.worker_id,
                        job,
                        mutation_scope,
                        enqueue_deadline,
                    ) {
                        Ok(()) => {
                            pending_reply = Some((route, reply_rx, retire_wait_rx));
                            break;
                        }
                        Err(SlotEnqueueError::RetryRoute) => {
                            if let Some(claimed_key) = route.claimed_shared_key.as_deref() {
                                control.pool.release_speculative_shared_claim(claimed_key);
                            }
                            if Instant::now() >= enqueue_deadline {
                                let resp = RpcResponse::err(
                                    client_id.clone(),
                                    RpcError::worker_unavailable(
                                        "timed out waiting for worker transition to complete; retry shortly",
                                    ),
                                );
                                if write_ndjson(reader.get_mut(), &resp).is_err() {
                                    break_connection = true;
                                }
                                break;
                            }
                            continue;
                        }
                        Err(SlotEnqueueError::Closed) => {
                            if let Some(claimed_key) = route.claimed_shared_key.as_deref() {
                                control.pool.release_speculative_shared_claim(claimed_key);
                            }
                            let resp = RpcResponse::err(
                                client_id.clone(),
                                RpcError::worker_unavailable("daemon shutting down"),
                            );
                            let _ = write_ndjson(reader.get_mut(), &resp);
                            break_connection = true;
                            break;
                        }
                    }
                }

                if break_connection {
                    break;
                }
                let Some((route, reply_rx, retire_wait_rx)) = pending_reply else {
                    continue;
                };

                match reply_rx.recv() {
                    Ok(mut resp) => {
                        if resp.is_ok() {
                            if let Some(wait_rx) = retire_wait_rx
                                && let Ok(close_rx) = wait_rx.try_recv()
                            {
                                let open_session = extract_session_id(&req.params);
                                await_session_retire(close_rx, &open_session);
                            }
                        } else if let Some(claimed_key) = route.claimed_shared_key.as_deref() {
                            control.pool.release_speculative_shared_claim(claimed_key);
                        }
                        resp.id = client_id;
                        if write_ndjson(reader.get_mut(), &resp).is_err() {
                            break;
                        }
                    }
                    Err(_) => {
                        if let Some(claimed_key) = route.claimed_shared_key.as_deref() {
                            control.pool.release_speculative_shared_claim(claimed_key);
                        }
                        let resp = RpcResponse::err(
                            client_id,
                            RpcError::worker_unavailable("worker dispatcher terminated"),
                        );
                        let _ = write_ndjson(reader.get_mut(), &resp);
                        break;
                    }
                }
            }
            Ok(None) => break,
            Err(ProtoError::Io(err))
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(ProtoError::Json(err)) => {
                let resp = RpcResponse::err(RpcId::Null, RpcError::parse_error(err.to_string()));
                if write_ndjson(reader.get_mut(), &resp).is_err() {
                    break;
                }
            }
            Err(ProtoError::FrameTooLarge { limit, actual }) => {
                let resp = RpcResponse::err(
                    RpcId::Null,
                    RpcError::invalid_request(format!(
                        "frame exceeds maximum {limit} bytes (got {actual})"
                    )),
                );
                let _ = write_ndjson(reader.get_mut(), &resp);
                break;
            }
            Err(_) => break,
        }
    }
}

enum DispatchOutcome {
    Complete(RpcResponse),
    Requeue(DispatchJob),
}

struct WorkerDispatcher {
    worker_id: usize,
    supervisor: WorkerSupervisor,
    memory_guard: MemoryGuard,
    store: Arc<Mutex<AlbedoStore>>,
    leases: LeaseManager,
    session_heads: Arc<Mutex<HashMap<String, BlobHash>>>,
    worker_commit_to_store: Arc<Mutex<HashMap<String, BlobHash>>>,
    shared: Arc<SharedState>,
    scheduler: Arc<FairScheduler>,
    pool: Arc<WorkerPool>,
    in_flight: Arc<AtomicUsize>,
    heavy_in_flight: Arc<AtomicUsize>,
    last_used_ms: Arc<AtomicU64>,
}

impl WorkerDispatcher {
    #[allow(clippy::too_many_arguments)]
    fn new(
        worker_id: usize,
        supervisor: WorkerSupervisor,
        memory_guard: MemoryGuard,
        store: Arc<Mutex<AlbedoStore>>,
        leases: LeaseManager,
        session_heads: Arc<Mutex<HashMap<String, BlobHash>>>,
        worker_commit_to_store: Arc<Mutex<HashMap<String, BlobHash>>>,
        shared: Arc<SharedState>,
        scheduler: Arc<FairScheduler>,
        pool: Arc<WorkerPool>,
        in_flight: Arc<AtomicUsize>,
        heavy_in_flight: Arc<AtomicUsize>,
        last_used_ms: Arc<AtomicU64>,
    ) -> Self {
        Self {
            worker_id,
            supervisor,
            memory_guard,
            store,
            leases,
            session_heads,
            worker_commit_to_store,
            shared,
            scheduler,
            pool,
            in_flight,
            heavy_in_flight,
            last_used_ms,
        }
    }

    fn run(&mut self) {
        while let Some((mut job, _heavy_guard, charge)) = self.scheduler.dequeue_for_worker(
            self.worker_id,
            &self.in_flight,
            &self.heavy_in_flight,
        ) {
            let is_continuation = job.sequence_cont.is_some();
            let is_internal_retire = job.retire_expected_gen.is_some();
            let dequeued_at = job
                .sequence_cont
                .as_ref()
                .map(|c| c.initial_dequeued_at)
                .unwrap_or_else(Instant::now);

            if !is_continuation && !is_internal_retire {
                self.shared.active_requests.fetch_add(1, Ordering::AcqRel);
                self.shared.total_requests.fetch_add(1, Ordering::AcqRel);
            }

            let method = job.request.method.clone();
            let timing_session = if classify_priority(&method) == PriorityClass::Control {
                CONTROL_SESSION_KEY.to_owned()
            } else {
                extract_session_id(&job.request.params)
            };
            let enqueued_at = job.enqueued_at;
            let outcome = if method == METHOD_RENDER && job.request.params["isolate_render"] == true
            {
                match self.start_snapshot_render(&job, dequeued_at, charge) {
                    Ok(()) => {
                        // The new worker owns timing, reply, memory and device
                        // charges. Release the authoring worker immediately.
                        self.last_used_ms
                            .store(self.shared.elapsed_ms(), Ordering::Release);
                        self.in_flight.fetch_sub(1, Ordering::AcqRel);
                        continue;
                    }
                    Err(err) => DispatchOutcome::Complete(RpcResponse::err(
                        job.request.id.clone().unwrap_or(RpcId::Null),
                        err,
                    )),
                }
            } else {
                let outcome = self.dispatch_job(&mut job, dequeued_at);
                drop(charge);
                outcome
            };

            match outcome {
                DispatchOutcome::Requeue(cont_job) => {
                    if let Err(closed_job) = self.scheduler.requeue_continuation(cont_job) {
                        let completed_at = Instant::now();
                        self.last_used_ms
                            .store(self.shared.elapsed_ms(), Ordering::Release);
                        if !is_internal_retire {
                            self.shared.record_timing(
                                &timing_session,
                                &method,
                                enqueued_at,
                                dequeued_at,
                                completed_at,
                            );
                            self.shared.active_requests.fetch_sub(1, Ordering::AcqRel);
                        }
                        self.in_flight.fetch_sub(1, Ordering::AcqRel);
                        if let Some(reply_tx) = closed_job.reply_tx {
                            let id = closed_job.request.id.clone().unwrap_or(RpcId::Null);
                            let _ = reply_tx.send(RpcResponse::err(
                                id,
                                RpcError::worker_unavailable("daemon shutting down"),
                            ));
                        }
                    }
                }
                DispatchOutcome::Complete(resp) => {
                    // Release mutation guard cleanly BEFORE replying so subsequent read-cache
                    // checks see the updated revision immediately.
                    if let Some(guard) = job.mutation_guard.take() {
                        guard.complete(true);
                    }
                    let completed_at = Instant::now();
                    self.last_used_ms
                        .store(self.shared.elapsed_ms(), Ordering::Release);
                    if !is_internal_retire {
                        self.shared.record_timing(
                            &timing_session,
                            &method,
                            enqueued_at,
                            dequeued_at,
                            completed_at,
                        );
                        self.shared.active_requests.fetch_sub(1, Ordering::AcqRel);
                    }
                    self.in_flight.fetch_sub(1, Ordering::AcqRel);

                    if let Some(reply_tx) = job.reply_tx.take() {
                        let retire_err = if is_internal_retire {
                            resp.error.as_ref().map(|e| e.message.clone())
                        } else {
                            None
                        };
                        if reply_tx.send(resp).is_err()
                            && let Some(msg) = retire_err
                        {
                            eprintln!(
                                "[albedo-arbiter] warning: internal retirement session.close for '{}' on worker {} failed after waiter disconnected: {}",
                                timing_session, self.worker_id, msg
                            );
                        }
                    }
                }
            }
        }
    }

    fn shutdown(&mut self) {
        self.supervisor.stop();
    }

    fn dispatch_job(&mut self, job: &mut DispatchJob, dequeued_at: Instant) -> DispatchOutcome {
        let id = job.request.id.clone().unwrap_or(RpcId::Null);

        if job.request.method == METHOD_RENDER_SEQUENCE {
            return self.handle_render_sequence(id, job, dequeued_at);
        }

        let retire_wait_tx = job.retire_wait_tx.take();
        let resp = self.handle_worker_method(
            id,
            &job.request,
            job.bypass_memory_admission,
            job.retire_expected_gen,
            retire_wait_tx,
        );
        DispatchOutcome::Complete(resp)
    }

    fn handle_render_sequence(
        &mut self,
        id: RpcId,
        job: &mut DispatchJob,
        dequeued_at: Instant,
    ) -> DispatchOutcome {
        let session = extract_session_id(&job.request.params);
        let is_first_chunk = job.sequence_cont.is_none();

        let total_frames = match job.sequence_cont.as_ref() {
            Some(c) => c.total_frames,
            None => match parse_requested_sequence_frames(&job.request.params) {
                Ok(n) => n,
                Err(err) => return DispatchOutcome::Complete(RpcResponse::err(id, err)),
            },
        };

        let mut initial_reservation = if is_first_chunk && !job.bypass_memory_admission {
            match self.enforce_memory_admission(&job.request.method, &job.request.params) {
                Ok(guard) => Some(guard),
                Err(err) => return DispatchOutcome::Complete(RpcResponse::err(id, err)),
            }
        } else {
            None
        };

        let explicit_checkpoint = job
            .request
            .params
            .get("checkpoint_frames")
            .and_then(Value::as_u64)
            .map(|n| n as u32);

        let caller_manual_window = is_first_chunk
            && (job
                .request
                .params
                .get("start_frame_idx")
                .or_else(|| job.request.params.get("frame_start"))
                .and_then(Value::as_u64)
                .is_some_and(|s| s > 0)
                || job
                    .request
                    .params
                    .get("max_frames")
                    .is_some_and(|v| !v.is_null()));

        let should_chunk = if let Some(cont) = job.sequence_cont.as_ref() {
            Some(cont.chunk_frames)
        } else if total_frames > 1 && !caller_manual_window {
            match explicit_checkpoint {
                Some(0) => None,
                Some(k) if k < total_frames => Some(k),
                Some(_) => None,
                None if self.scheduler.has_other_session_work(&job.session_key)
                    || self.pool.worker_session_count(self.worker_id) > 1 =>
                {
                    Some(1)
                }
                None => None,
            }
        } else {
            None
        };

        let mut forward_req = job.request.clone();
        let prev_next_frame = job
            .sequence_cont
            .as_ref()
            .map(|c| c.next_frame)
            .unwrap_or(0);

        if let Some(chunk_frames) = should_chunk
            && let Some(obj) = forward_req.params.as_object_mut()
        {
            let eff_chunk = if self.scheduler.has_other_session_work(&job.session_key) {
                chunk_frames.min(1)
            } else {
                chunk_frames
            };
            obj.insert("checkpoint_frames".to_owned(), json!(eff_chunk));
            obj.insert("start_frame_idx".to_owned(), json!(prev_next_frame));
            obj.insert("frame_start".to_owned(), json!(prev_next_frame));
            obj.insert("total_frames".to_owned(), json!(total_frames));
            if let Some(tok) = job
                .sequence_cont
                .as_ref()
                .and_then(|c| c.checkpoint_token.clone())
            {
                obj.insert("checkpoint_token".to_owned(), tok);
            }
        }

        let mut resp = match self.supervisor.forward(&forward_req) {
            Ok(resp) => resp,
            Err(err) => {
                // Dropping `sequence_cont` best-effort unlinks any accumulated intermediate SHM files.
                drop(job.sequence_cont.take());
                self.shared
                    .read_cache
                    .invalidate_session(self.worker_id, &session);
                return DispatchOutcome::Complete(RpcResponse::err(id, err));
            }
        };
        resp.id = id.clone();

        if !resp.is_ok() {
            drop(job.sequence_cont.take());
            self.shared
                .read_cache
                .invalidate_session(self.worker_id, &session);
            return DispatchOutcome::Complete(resp);
        }

        let Some(result_val) = resp.result.as_ref() else {
            if job.sequence_cont.take().is_some() {
                self.shared
                    .read_cache
                    .invalidate_session(self.worker_id, &session);
                return DispatchOutcome::Complete(RpcResponse::err(
                    id,
                    RpcError::internal("sequence continuation chunk returned empty result payload"),
                ));
            }
            return DispatchOutcome::Complete(resp);
        };

        // Check whether the worker returned a checkpointed partial chunk (or stalled).
        if let Some(chunk_frames) = should_chunk {
            match parse_sequence_checkpoint(result_val, total_frames, prev_next_frame) {
                SequenceCheckpointStatus::Continue(next_frame) => {
                    let mut cont = job.sequence_cont.take().unwrap_or_else(|| {
                        Box::new(SequenceContinuation {
                            total_frames,
                            chunk_frames,
                            next_frame: 0,
                            checkpoint_token: None,
                            accumulated_frames: Vec::with_capacity(total_frames as usize),
                            last_chunk_result: None,
                            started_at: dequeued_at,
                            initial_dequeued_at: dequeued_at,
                            cleanup_shm_on_drop: true,
                            _memory_reservation: initial_reservation.take(),
                        })
                    });
                    if let Some(arr) = result_val.get("frames").and_then(Value::as_array) {
                        cont.accumulated_frames.extend(arr.iter().cloned());
                    }
                    cont.next_frame = next_frame;
                    if let Some(tok) = result_val.get("checkpoint_token") {
                        cont.checkpoint_token = Some(tok.clone());
                    }
                    cont.last_chunk_result = Some(result_val.clone());

                    if self.scheduler.has_other_session_work(&job.session_key) {
                        self.shared
                            .interrupted_sequences
                            .fetch_add(1, Ordering::AcqRel);
                    }

                    let cont_job = DispatchJob {
                        request: job.request.clone(),
                        reply_tx: job.reply_tx.take(),
                        session_key: job.session_key.clone(),
                        priority: job.priority,
                        enqueued_at: job.enqueued_at,
                        sched_enqueued_at: Instant::now(),
                        mutation_guard: job.mutation_guard.take(),
                        sequence_cont: Some(cont),
                        bypass_memory_admission: job.bypass_memory_admission,
                        retire_expected_gen: None,
                        retire_wait_tx: None,
                    };
                    return DispatchOutcome::Requeue(cont_job);
                }
                SequenceCheckpointStatus::Stalled(reason) => {
                    cleanup_sequence_shm_files(&[], Some(result_val));
                    drop(job.sequence_cont.take());
                    self.shared
                        .read_cache
                        .invalidate_session(self.worker_id, &session);
                    return DispatchOutcome::Complete(RpcResponse::err(
                        id,
                        RpcError::internal(format!("render.sequence checkpoint aborted: {reason}")),
                    ));
                }
                SequenceCheckpointStatus::Done => {}
            }
        }

        // If this completes a multi-chunk sequence, verify contiguous completion and merge
        // all accumulated chunks into the normalized single-shot `render.sequence` response shape.
        if let Some(mut cont) = job.sequence_cont.take() {
            if let Err(reason) = validate_sequence_completion(
                &mut cont.accumulated_frames,
                result_val,
                total_frames,
                prev_next_frame,
            ) {
                cleanup_sequence_shm_files(&cont.accumulated_frames, Some(result_val));
                drop(cont);
                self.shared
                    .read_cache
                    .invalidate_session(self.worker_id, &session);
                return DispatchOutcome::Complete(RpcResponse::err(
                    id,
                    RpcError::internal(format!("render.sequence merge aborted: {reason}")),
                ));
            }
            cont.cleanup_shm_on_drop = false;
            let accumulated_frames = std::mem::take(&mut cont.accumulated_frames);
            let merged = merge_sequence_results(
                cont.last_chunk_result.as_ref(),
                result_val,
                accumulated_frames,
                total_frames,
                cont.started_at.elapsed().as_secs_f64() * 1000.0,
            );
            resp.result = Some(merged);
        } else if should_chunk.is_some()
            && result_val.get("completed").and_then(Value::as_bool) == Some(true)
            && result_val.get("frames").and_then(Value::as_array).is_some()
        {
            let mut single_frames = Vec::new();
            if let Err(reason) =
                validate_sequence_completion(&mut single_frames, result_val, total_frames, 0)
            {
                cleanup_sequence_shm_files(&single_frames, Some(result_val));
                self.shared
                    .read_cache
                    .invalidate_session(self.worker_id, &session);
                return DispatchOutcome::Complete(RpcResponse::err(
                    id,
                    RpcError::internal(format!("render.sequence chunk aborted: {reason}")),
                ));
            }
        }

        self.post_process_success(&job.request, &mut resp, false, None);
        drop(initial_reservation);
        DispatchOutcome::Complete(resp)
    }

    fn handle_worker_method(
        &mut self,
        id: RpcId,
        req: &RpcRequest,
        bypass_memory_admission: bool,
        retire_expected_gen: Option<u64>,
        retire_wait_tx: Option<mpsc::SyncSender<mpsc::Receiver<RpcResponse>>>,
    ) -> RpcResponse {
        let session = extract_session_id(&req.params);
        let is_internal_retire = retire_expected_gen.is_some();

        // Guard against stale A->B->A retirement closing a session that has since bounced back
        // onto this worker or advanced to a newer generation.
        if let Some(expected_gen) = retire_expected_gen
            && !self
                .pool
                .should_execute_internal_retire(self.worker_id, &session, expected_gen)
        {
            return RpcResponse::ok(
                id,
                json!({
                    "session": session,
                    "closed": false,
                    "skipped": true,
                    "reason": "stale_retirement_generation",
                }),
            );
        }

        let bypass_cache = req
            .params
            .get("bypass_cache")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        // Secondary read-cache hit check on the dispatcher thread (deduplicates concurrent cold misses).
        if !bypass_cache
            && is_read_cacheable_method(&req.method)
            && let Some(cached) = self.shared.read_cache.lookup_at_current_rev(
                self.worker_id,
                &session,
                &req.method,
                &req.params,
            )
        {
            self.shared.read_cache_hits.fetch_add(1, Ordering::AcqRel);
            return RpcResponse::ok(id, cached);
        }

        if let Some((target_objects, require_exclusive)) =
            extract_mutation_targets(&req.method, &req.params)
        {
            let caller = extract_caller_agent_id(&req.params);
            if let Err(conflicts) =
                self.leases
                    .check_mutation(&session, caller, &target_objects, require_exclusive)
            {
                return RpcResponse::err(id, format_lease_conflict_error(&session, &conflicts));
            }
        }

        let mem_reservation = if !bypass_memory_admission && is_heavy_method(&req.method) {
            match self.enforce_memory_admission(&req.method, &req.params) {
                Ok(guard) => Some(guard),
                Err(err) => return RpcResponse::err(id, err),
            }
        } else {
            None
        };

        let rev_before = if is_read_cacheable_method(&req.method) {
            Some(
                self.shared
                    .read_cache
                    .current_revision(self.worker_id, &session),
            )
        } else {
            None
        };

        let mut resp = match self.supervisor.forward(req) {
            Ok(resp) => resp,
            Err(err) => {
                if matches!(
                    classify_mutation_scope(&req.method, &req.params),
                    Some(MutationScope::AllSessions | MutationScope::Worker(_))
                ) {
                    self.shared.read_cache.invalidate_worker(self.worker_id);
                } else if req.method.starts_with("render") {
                    self.shared
                        .read_cache
                        .invalidate_session(self.worker_id, &session);
                }
                return RpcResponse::err(id, err);
            }
        };
        resp.id = id;

        if matches!(
            classify_mutation_scope(&req.method, &req.params),
            Some(MutationScope::AllSessions | MutationScope::Worker(_))
        ) {
            self.shared.read_cache.invalidate_worker(self.worker_id);
        }

        if resp.is_ok() {
            if let (Some(rev), Some(result_val)) = (rev_before, resp.result.as_ref()) {
                self.shared.read_cache.insert_if_revision_matches(
                    self.worker_id,
                    &session,
                    rev,
                    &req.method,
                    &req.params,
                    result_val.clone(),
                );
            }
            self.post_process_success(req, &mut resp, is_internal_retire, retire_wait_tx);
        } else if req.method.starts_with("render") {
            // Defensively invalidate cache if a render errored mid-way before restoring state.
            self.shared
                .read_cache
                .invalidate_session(self.worker_id, &session);
        }
        drop(mem_reservation);
        resp
    }

    fn enforce_memory_admission(
        &mut self,
        method: &str,
        params: &Value,
    ) -> Result<MemoryReservationGuard, RpcError> {
        let extra = estimate_request_extra_bytes(method, params);
        let pool_pids = self.pool.worker_pids();
        let initial_status = self
            .memory_guard
            .sample_pool(self.shared.daemon_pid, &pool_pids);
        let (_decision, _reserved_before, maybe_guard) = self.pool.memory_reservations.try_admit(
            &self.memory_guard,
            initial_status.total_phys_footprint_bytes,
            extra,
            false,
        );
        if let Some(guard) = maybe_guard {
            return Ok(guard);
        }

        // 1) First, checkpoint and evict coldest idle private workers across the pool.
        let mut evicted_private_workers = 0u64;
        let soft_limit = self
            .memory_guard
            .policy()
            .soft_limit_bytes(self.memory_guard.system_total_ram_bytes());
        while self
            .pool
            .evict_coldest_idle_private_worker(Some(self.worker_id))
        {
            evicted_private_workers += 1;
            let after_evict = self
                .memory_guard
                .sample_pool(self.shared.daemon_pid, &self.pool.worker_pids());
            let (_, _, after_guard) = self.pool.memory_reservations.try_admit(
                &self.memory_guard,
                after_evict.total_phys_footprint_bytes,
                extra,
                false,
            );
            if let Some(guard) = after_guard {
                return Ok(guard);
            }
            let current_reserved = self.pool.memory_reservations.current_reserved_bytes();
            if after_evict
                .total_phys_footprint_bytes
                .saturating_add(current_reserved)
                .saturating_add(extra)
                < soft_limit
            {
                break;
            }
        }

        // 2) Re-check unified pool memory (+ in-flight reservations) after any evictions.
        let post_evict_status = self
            .memory_guard
            .sample_pool(self.shared.daemon_pid, &self.pool.worker_pids());
        let (recheck, _, recheck_guard) = self.pool.memory_reservations.try_admit(
            &self.memory_guard,
            post_evict_status.total_phys_footprint_bytes,
            extra,
            false,
        );
        if let Some(guard) = recheck_guard {
            return Ok(guard);
        }

        // 3) Run in-worker GC / blob store eviction when still above soft watermark.
        if matches!(recheck, AdmissionDecision::AllowWithEvict { .. }) {
            if evicted_private_workers == 0 {
                self.shared
                    .evictions_triggered
                    .fetch_add(1, Ordering::AcqRel);
            }
            self.trigger_soft_eviction();
        }

        // 4) Atomically enforce unified 72% hard watermark across daemon + ALL active workers
        //    + helpers + in-flight reserved bytes, reserving `extra` on admit.
        let final_status = self
            .memory_guard
            .sample_pool(self.shared.daemon_pid, &self.pool.worker_pids());
        let (final_decision, reserved_before, final_guard) =
            self.pool.memory_reservations.try_admit(
                &self.memory_guard,
                final_status.total_phys_footprint_bytes,
                extra,
                true,
            );
        if let Some(guard) = final_guard {
            return Ok(guard);
        }

        let (current_bytes, limit_bytes, reason) = match final_decision {
            AdmissionDecision::Reject {
                current_bytes,
                limit_bytes,
                reason,
            } => (current_bytes, limit_bytes, reason),
            _ => (
                final_status
                    .total_phys_footprint_bytes
                    .saturating_add(reserved_before),
                self.memory_guard
                    .policy()
                    .hard_limit_bytes(self.memory_guard.system_total_ram_bytes()),
                "memory admission rejected".to_owned(),
            ),
        };
        self.shared
            .rejected_memory_requests
            .fetch_add(1, Ordering::AcqRel);
        let active_workers = self.pool.worker_pids().len();
        Err(RpcError::memory_budget(
            reason,
            json!({
                "method": method,
                "current_bytes": current_bytes,
                "pool_footprint_bytes": final_status.total_phys_footprint_bytes,
                "in_flight_reserved_bytes": reserved_before,
                "limit_bytes": limit_bytes,
                "estimated_extra_bytes": extra,
                "active_workers": active_workers,
                "max_workers": self.pool.max_workers(),
                "evicted_private_workers": evicted_private_workers,
                "deferred": true,
                "reason": "hard_watermark_exceeded",
                "after_eviction": true
            }),
        ))
    }

    fn trigger_soft_eviction(&mut self) {
        let gc_req = RpcRequest::new(0, METHOD_GC, json!({ "reason": "soft_watermark" }));
        let fallback_needed = match self.supervisor.forward(&gc_req) {
            Ok(resp) => resp
                .error
                .as_ref()
                .is_some_and(|err| err.code == ERR_METHOD_NOT_FOUND),
            Err(_) => false,
        };
        if fallback_needed {
            let evict_req = RpcRequest::new(
                0,
                METHOD_MEMORY_EVICT,
                json!({ "reason": "soft_watermark" }),
            );
            let _ = self.supervisor.forward(&evict_req);
        }
        if let Ok(store) = self.store.lock() {
            let _ = store.evict_unreferenced_blobs();
        }
    }

    fn post_process_success(
        &mut self,
        req: &RpcRequest,
        resp: &mut RpcResponse,
        is_internal_retire: bool,
        retire_wait_tx: Option<mpsc::SyncSender<mpsc::Receiver<RpcResponse>>>,
    ) {
        let Some(result) = resp.result.as_mut() else {
            return;
        };

        match req.method.as_str() {
            METHOD_PING | METHOD_HEALTH => {
                self.sync_sessions_from_value(result);
            }
            METHOD_SESSION_OPEN | "scene.open" => {
                let session = req
                    .params
                    .get("session")
                    .and_then(Value::as_str)
                    .or_else(|| result.get("session").and_then(Value::as_str))
                    .unwrap_or(DEFAULT_SESSION);
                let project_key = compute_open_project_key(session, &req.params);
                let blend_path = extract_blend_path_param(&req.params);
                if let Some(close_rx) =
                    self.pool
                        .commit_session_open(self.worker_id, session, project_key, blend_path)
                    && let Some(wait_tx) = retire_wait_tx
                {
                    let _ = wait_tx.send(close_rx);
                }
            }
            METHOD_SESSION_CLOSE => {
                let session = req
                    .params
                    .get("session")
                    .and_then(Value::as_str)
                    .unwrap_or(DEFAULT_SESSION);
                if is_internal_retire {
                    self.pool
                        .register_retired_session_close(self.worker_id, session);
                } else {
                    self.pool.register_session_close(self.worker_id, session);
                    self.leases.clear_session(session);
                }
            }
            METHOD_BRANCH_SNAPSHOT => {
                let session = req
                    .params
                    .get("session")
                    .and_then(Value::as_str)
                    .unwrap_or(DEFAULT_SESSION)
                    .to_owned();
                let label = req
                    .params
                    .get("label")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let parent = self
                    .session_heads
                    .lock()
                    .ok()
                    .and_then(|h| h.get(&session).cloned());

                let mut blobs = BTreeMap::new();
                if let Some(blob_map) = result.get("blobs").and_then(Value::as_object) {
                    for (k, v) in blob_map {
                        if let Ok(bytes) = serde_json::to_vec(v) {
                            blobs.insert(k.clone(), bytes);
                        }
                    }
                }

                let commit_res = self.store.lock().ok().and_then(|store| {
                    store
                        .commit_branch(&session, &label, parent.as_ref(), result, &blobs)
                        .ok()
                });
                if let Some(commit) = commit_res {
                    if let Ok(mut heads) = self.session_heads.lock() {
                        heads.insert(session, commit.root_hash.clone());
                    }
                    if let Some(worker_cid) = result.get("commit_id").and_then(Value::as_str)
                        && let Ok(mut map) = self.worker_commit_to_store.lock()
                    {
                        map.insert(worker_cid.to_owned(), commit.root_hash.clone());
                    }
                    if let Some(obj) = result.as_object_mut() {
                        obj.insert(
                            "store_root_hash".into(),
                            Value::String(commit.root_hash.as_str().to_owned()),
                        );
                        obj.insert("store_total_bytes".into(), json!(commit.total_bytes));
                    }
                }
            }
            METHOD_BRANCH_DIFF => {
                let from_id = req.params.get("from").and_then(Value::as_str);
                let to_id = req.params.get("to").and_then(Value::as_str);
                if let (Some(from_raw), Some(to_raw)) = (from_id, to_id)
                    && let (Some(from_hash), Some(to_hash)) = (
                        resolve_store_commit_shared(&self.worker_commit_to_store, from_raw),
                        resolve_store_commit_shared(&self.worker_commit_to_store, to_raw),
                    )
                    && let Ok(store) = self.store.lock()
                    && let Ok(diff) = store.diff_commits(&from_hash, &to_hash)
                    && let Ok(diff_val) = serde_json::to_value(diff)
                    && let Some(obj) = result.as_object_mut()
                {
                    obj.insert("store_diff".into(), diff_val);
                }
            }
            _ => {}
        }
    }

    fn sync_sessions_from_value(&mut self, val: &Value) {
        if let Some(arr) = val.get("sessions").and_then(Value::as_array) {
            let sessions: Vec<String> = arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
            self.pool.sync_worker_sessions(self.worker_id, &sessions);
        }
    }
}

struct WorkerSupervisor {
    worker_id: usize,
    command: WorkerCommand,
    worker_socket: PathBuf,
    ready_timeout: Duration,
    request_timeout: Duration,
    verbose: bool,
    system_total_ram_bytes: u64,
    shared: Arc<SharedState>,
    worker_pid: Arc<AtomicU32>,
    child: Option<Child>,
    client: Option<UnixRpcClient>,
    next_worker_req_id: i64,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    initial_sessions: Vec<String>,
}

impl WorkerSupervisor {
    #[allow(clippy::too_many_arguments)]
    fn new(
        worker_id: usize,
        command: WorkerCommand,
        worker_socket: PathBuf,
        ready_timeout: Duration,
        request_timeout: Duration,
        verbose: bool,
        system_total_ram_bytes: u64,
        shared: Arc<SharedState>,
        worker_pid: Arc<AtomicU32>,
    ) -> Self {
        Self {
            worker_id,
            command,
            worker_socket,
            ready_timeout,
            request_timeout,
            verbose,
            system_total_ram_bytes,
            shared,
            worker_pid,
            child: None,
            client: None,
            next_worker_req_id: 1,
            stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(64))),
            initial_sessions: Vec::new(),
        }
    }

    fn store_pid(&self, pid: u32) {
        self.worker_pid.store(pid, Ordering::Release);
        if self.worker_id == 0 {
            self.shared.worker_pid.store(pid, Ordering::Release);
        }
    }

    fn start_initial(&mut self) -> Result<(), ArbiterError> {
        self.spawn_and_connect()
    }

    fn is_child_alive(&mut self) -> bool {
        let Some(child) = self.child.as_mut() else {
            return false;
        };
        match child.try_wait() {
            Ok(None) => true,
            Ok(Some(_)) | Err(_) => {
                self.child = None;
                self.client = None;
                self.store_pid(0);
                false
            }
        }
    }

    fn ensure_alive(&mut self) -> Result<(), RpcError> {
        if self.is_child_alive() && self.client.is_some() {
            return Ok(());
        }
        self.restart_worker()
    }

    fn restart_worker(&mut self) -> Result<(), RpcError> {
        self.stop();
        // A fresh Blender process resets all in-memory scenes on this worker; drop its cached reads.
        self.shared.read_cache.invalidate_worker(self.worker_id);
        self.shared.worker_restarts.fetch_add(1, Ordering::AcqRel);
        self.spawn_and_connect()
            .map_err(|err| RpcError::worker_unavailable(err.to_string()))
    }

    fn spawn_and_connect(&mut self) -> Result<(), ArbiterError> {
        let _ = fs::remove_file(&self.worker_socket);
        if let Ok(mut tail) = self.stderr_tail.lock() {
            tail.clear();
        }

        let mut cmd = match &self.command {
            WorkerCommand::Blender {
                blender_bin,
                worker_entry,
                worker_dir,
            } => {
                let mut c = Command::new(blender_bin);
                c.arg("--background")
                    .arg("--factory-startup")
                    .arg("--python")
                    .arg(worker_entry)
                    .arg("--")
                    .arg("--socket")
                    .arg(&self.worker_socket);

                let mut python_paths = Vec::new();
                if let Some(dir) = worker_dir {
                    python_paths.push(dir.clone());
                }
                if let Some(parent) = worker_entry.parent()
                    && !python_paths.iter().any(|p| p == parent)
                {
                    python_paths.push(parent.to_path_buf());
                }
                if let Ok(existing) = std::env::var("PYTHONPATH")
                    && !existing.is_empty()
                {
                    python_paths.extend(std::env::split_paths(&existing));
                }
                if let Ok(joined) = std::env::join_paths(python_paths) {
                    c.env("PYTHONPATH", joined);
                }
                if let Some(metalfx_bin) = discover_metalfx_bin().or_else(|| {
                    worker_dir
                        .as_deref()
                        .and_then(discover_metalfx_bin_in_ancestors)
                }) {
                    c.env("ALBEDO_METALFX_BIN", metalfx_bin);
                }
                // Auto-enable verified compiled-engine optimizations when unset (user env always
                // overrides; `CYCLES_ALBEDO_*` vars are safely ignored by stock Blender).
                for (key, val) in compute_blender_default_env(self.system_total_ram_bytes, |k| {
                    std::env::var_os(k).is_some()
                }) {
                    c.env(key, val);
                }
                c
            }
            WorkerCommand::Custom { program, args } => {
                let mut c = Command::new(program);
                c.args(args).arg("--socket").arg(&self.worker_socket);
                c
            }
        };

        cmd.stdin(Stdio::null())
            .stdout(if self.verbose {
                Stdio::inherit()
            } else {
                Stdio::null()
            })
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|err| ArbiterError::WorkerStartup(format!("failed to spawn worker: {err}")))?;

        let pid = child.id();
        self.store_pid(pid);

        if let Some(stderr) = child.stderr.take() {
            let tail = Arc::clone(&self.stderr_tail);
            let verbose = self.verbose;
            let _ = thread::Builder::new()
                .name("albedo-worker-stderr".into())
                .spawn(move || {
                    let reader = BufReader::new(stderr);
                    for line in reader.lines().map_while(Result::ok) {
                        if verbose {
                            eprintln!("[albedo-worker] {line}");
                        }
                        if let Ok(mut buf) = tail.lock() {
                            if buf.len() >= 64 {
                                buf.pop_front();
                            }
                            buf.push_back(line);
                        }
                    }
                });
        }

        self.child = Some(child);

        let deadline = Instant::now() + self.ready_timeout;
        let mut last_err = String::from("timed out waiting for worker socket");

        while Instant::now() < deadline {
            if let Some(child) = self.child.as_mut()
                && let Ok(Some(exit_status)) = child.try_wait()
            {
                self.child = None;
                self.store_pid(0);
                return Err(ArbiterError::WorkerStartup(format!(
                    "worker exited prematurely with {exit_status}; stderr:\n{}",
                    self.recent_stderr()
                )));
            }

            if self.worker_socket.exists() {
                match UnixRpcClient::connect(&self.worker_socket) {
                    Ok(mut client) => {
                        let _ = client.set_timeout(Some(Duration::from_secs(5)));
                        match client.call(METHOD_PING, json!({})) {
                            Ok(val) => {
                                if val.get("ok").and_then(Value::as_bool) == Some(true) {
                                    // A custom worker directory may supply a different
                                    // inspection contract. Fail closed for the daemon
                                    // if any worker lacks this explicit capability.
                                    if val["share_scene_inspect"] != true {
                                        self.shared
                                            .read_cache
                                            .share_inspections
                                            .store(false, Ordering::Release);
                                    }
                                    let _ = client.set_timeout(Some(self.request_timeout));
                                    self.initial_sessions = val
                                        .get("sessions")
                                        .and_then(Value::as_array)
                                        .map(|arr| {
                                            arr.iter()
                                                .filter_map(|v| v.as_str().map(str::to_owned))
                                                .collect()
                                        })
                                        .unwrap_or_default();
                                    self.client = Some(client);
                                    return Ok(());
                                }
                                last_err = format!("unexpected ping payload: {val}");
                            }
                            Err(err) => {
                                last_err = err.to_string();
                            }
                        }
                    }
                    Err(err) => {
                        last_err = err.to_string();
                    }
                }
            }

            thread::sleep(Duration::from_millis(25));
        }

        self.stop();
        Err(ArbiterError::WorkerStartup(format!(
            "worker did not become ready within {:?} ({last_err}); stderr:\n{}",
            self.ready_timeout,
            self.recent_stderr()
        )))
    }

    fn forward(&mut self, req: &RpcRequest) -> Result<RpcResponse, RpcError> {
        self.ensure_alive()?;

        let worker_id = self.next_worker_req_id;
        self.next_worker_req_id = self.next_worker_req_id.saturating_add(1);
        let worker_req = RpcRequest::new(worker_id, req.method.clone(), req.params.clone());

        let send_attempt = self
            .client
            .as_mut()
            .ok_or_else(|| RpcError::worker_unavailable("worker client not connected"))?
            .send_raw(&worker_req);

        match send_attempt {
            Ok(resp) => Ok(resp),
            Err(err) if is_transport_failure(&err) => {
                // Worker connection dropped or process crashed. Restart immediately so
                // future requests recover cleanly.
                let should_retry = is_safe_retry_method(&req.method);
                self.restart_worker()?;

                if should_retry {
                    let retry_id = self.next_worker_req_id;
                    self.next_worker_req_id = self.next_worker_req_id.saturating_add(1);
                    let retry_req =
                        RpcRequest::new(retry_id, req.method.clone(), req.params.clone());
                    self.client
                        .as_mut()
                        .ok_or_else(|| RpcError::worker_unavailable("worker unavailable"))?
                        .send_raw(&retry_req)
                        .map_err(|e| RpcError::worker_unavailable(e.to_string()))
                } else {
                    Err(RpcError::worker_unavailable(format!(
                        "resident worker disconnected during '{}' ({err}); worker has been restarted",
                        req.method
                    )))
                }
            }
            Err(ProtoError::Rpc(rpc_err)) => Err(rpc_err),
            Err(err) => Err(RpcError::internal(err.to_string())),
        }
    }

    fn stop(&mut self) {
        self.client = None;
        if let Some(mut child) = self.child.take() {
            let pid = child.id();
            // SAFETY: sending SIGTERM to our own spawned child PID.
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGTERM);
            }
            let deadline = Instant::now() + Duration::from_millis(1500);
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if Instant::now() < deadline => {
                        thread::sleep(Duration::from_millis(20));
                    }
                    _ => {
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                }
            }
        }
        self.store_pid(0);
        let _ = fs::remove_file(&self.worker_socket);
    }

    fn recent_stderr(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|buf| buf.iter().cloned().collect::<Vec<_>>().join("\n"))
            .unwrap_or_default()
    }
}

impl Drop for WorkerSupervisor {
    fn drop(&mut self) {
        self.stop();
    }
}

fn is_transport_failure(err: &ProtoError) -> bool {
    matches!(err, ProtoError::Io(_) | ProtoError::UnexpectedEof)
}

fn is_safe_retry_method(method: &str) -> bool {
    matches!(
        method,
        METHOD_PING | METHOD_HEALTH | METHOD_SCENE_INSPECT | METHOD_SCENE_SKELETON
    )
}

/// Compute default compiled-engine environment variables for a Blender worker process.
///
/// Caller-set environment variables always take precedence. `CYCLES_ALBEDO_HALF_FLOAT_TEXTURES=1`
/// is auto-enabled only on systems with `<= 12 GiB` physical RAM (protecting 8 GB Macs from FP32
/// texture bloat while preserving FP32 textures on 16+ GB machines).
fn compute_blender_default_env<F>(
    total_ram_bytes: u64,
    mut is_env_set: F,
) -> Vec<(&'static str, &'static str)>
where
    F: FnMut(&str) -> bool,
{
    let mut defaults = Vec::with_capacity(5);
    for key in [
        "BLENDER_ALBEDO_HEADLESS",
        "CYCLES_ALBEDO_FAST_SYNC",
        "CYCLES_ALBEDO_METAL_NOCOPY",
        "CYCLES_ALBEDO_GPU_COMPRESSED_TEXTURES",
    ] {
        if !is_env_set(key) {
            defaults.push((key, "1"));
        }
    }
    if total_ram_bytes <= HALF_FLOAT_TEX_RAM_THRESHOLD_BYTES
        && !is_env_set("CYCLES_ALBEDO_HALF_FLOAT_TEXTURES")
    {
        defaults.push(("CYCLES_ALBEDO_HALF_FLOAT_TEXTURES", "1"));
    }
    defaults
}

fn parse_requested_sequence_frames(params: &Value) -> Result<u32, RpcError> {
    let raw = params
        .get("total_frames")
        .filter(|v| !v.is_null())
        .or_else(|| params.get("frames").filter(|v| !v.is_null()))
        .or_else(|| params.get("frame_count").filter(|v| !v.is_null()));
    let Some(val) = raw else {
        return Ok(8);
    };
    let Some(n) = val.as_u64() else {
        return Err(RpcError::invalid_params(format!(
            "render.sequence 'frames' must be an integer between 1 and {MAX_SEQUENCE_FRAMES}, got {val}"
        )));
    };
    if n == 0 || n > MAX_SEQUENCE_FRAMES {
        return Err(RpcError::invalid_params(format!(
            "render.sequence 'frames' must be between 1 and {MAX_SEQUENCE_FRAMES}, got {n}"
        )));
    }
    Ok(n as u32)
}

fn cleanup_sequence_shm_files(frames: &[Value], extra_chunk: Option<&Value>) {
    let mut paths: BTreeSet<&str> = BTreeSet::new();
    for frame in frames {
        if let Some(p) = frame
            .get("shm_path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            paths.insert(p);
        }
    }
    if let Some(chunk) = extra_chunk {
        if let Some(p) = chunk
            .get("shm_path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            paths.insert(p);
        }
        if let Some(arr) = chunk.get("frames").and_then(Value::as_array) {
            for frame in arr {
                if let Some(p) = frame
                    .get("shm_path")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    paths.insert(p);
                }
            }
        }
    }
    for path in paths {
        let _ = fs::remove_file(path);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SequenceCheckpointStatus {
    /// Non-checkpointed single-shot response or final chunk completing the sequence.
    Done,
    /// Valid intermediate checkpoint advancing monotonically to `next_frame` (`prev < next < total`).
    Continue(u32),
    /// Stalled or non-contiguous checkpoint that cannot safely continue.
    Stalled(String),
}

fn parse_sequence_checkpoint(
    val: &Value,
    total_frames: u32,
    prev_next_frame: u32,
) -> SequenceCheckpointStatus {
    let completed = val.get("completed").and_then(Value::as_bool);
    if completed == Some(true) {
        return SequenceCheckpointStatus::Done;
    }
    let is_checkpoint = completed == Some(false)
        || val.get("checkpoint").and_then(Value::as_bool) == Some(true)
        || val.get("partial").and_then(Value::as_bool) == Some(true);
    if !is_checkpoint {
        return SequenceCheckpointStatus::Done;
    }
    if let Some(start_idx) = val.get("start_frame_idx").and_then(Value::as_u64)
        && start_idx != u64::from(prev_next_frame)
    {
        return SequenceCheckpointStatus::Stalled(format!(
            "non-contiguous start_frame_idx {start_idx} (expected {prev_next_frame})"
        ));
    }
    let chunk_len_opt = val
        .get("frames")
        .and_then(Value::as_array)
        .map(|a| a.len() as u32);
    let next_frame = val
        .get("next_frame_idx")
        .or_else(|| val.get("next_frame"))
        .and_then(Value::as_u64)
        .map(|n| n.min(u32::MAX as u64) as u32)
        .unwrap_or_else(|| prev_next_frame.saturating_add(chunk_len_opt.unwrap_or(0)));

    if next_frame <= prev_next_frame {
        return SequenceCheckpointStatus::Stalled(format!(
            "next_frame_idx did not advance monotonically ({prev_next_frame} -> {next_frame})"
        ));
    }
    if next_frame >= total_frames {
        return SequenceCheckpointStatus::Stalled(format!(
            "incomplete checkpoint reported next_frame_idx {next_frame} >= total_frames {total_frames}"
        ));
    }
    if let Some(chunk_len) = chunk_len_opt
        && prev_next_frame.saturating_add(chunk_len) != next_frame
    {
        return SequenceCheckpointStatus::Stalled(format!(
            "non-contiguous chunk length {chunk_len} from frame {prev_next_frame} (reported next_frame_idx {next_frame})"
        ));
    }
    SequenceCheckpointStatus::Continue(next_frame)
}

fn validate_sequence_completion(
    accumulated_frames: &mut Vec<Value>,
    final_chunk: &Value,
    total_frames: u32,
    prev_next_frame: u32,
) -> Result<(), String> {
    if let Some(start_idx) = final_chunk.get("start_frame_idx").and_then(Value::as_u64)
        && start_idx != u64::from(prev_next_frame)
    {
        return Err(format!(
            "final chunk start_frame_idx {start_idx} did not match expected {prev_next_frame}"
        ));
    }
    if let Some(final_next) = final_chunk
        .get("next_frame_idx")
        .or_else(|| final_chunk.get("next_frame"))
        .and_then(Value::as_u64)
    {
        if final_next <= u64::from(prev_next_frame) {
            return Err(format!(
                "final chunk next_frame_idx did not advance monotonically ({prev_next_frame} -> {final_next})"
            ));
        }
        if final_next != u64::from(total_frames) {
            return Err(format!(
                "final chunk next_frame_idx {final_next} did not reach total_frames {total_frames}"
            ));
        }
    }
    if let Some(arr) = final_chunk.get("frames").and_then(Value::as_array) {
        accumulated_frames.extend(arr.iter().cloned());
    }
    if accumulated_frames.len() != total_frames as usize {
        return Err(format!(
            "incomplete sequence merge: collected {} frames, expected {total_frames}",
            accumulated_frames.len()
        ));
    }
    for (expected_idx, frame) in accumulated_frames.iter().enumerate() {
        if let Some(idx) = frame.get("index").and_then(Value::as_u64)
            && idx != expected_idx as u64
        {
            return Err(format!(
                "non-contiguous frame index at position {expected_idx}: got {idx}"
            ));
        }
    }
    Ok(())
}

fn merge_sequence_results(
    prev_meta: Option<&Value>,
    final_chunk: &Value,
    accumulated_frames: Vec<Value>,
    total_frames: u32,
    wall_total_ms: f64,
) -> Value {
    let mut out = final_chunk
        .as_object()
        .cloned()
        .or_else(|| prev_meta.and_then(Value::as_object).cloned())
        .unwrap_or_default();

    // Normalize metadata so merged chunked output matches single-shot `render.sequence` shape.
    out.remove("partial");
    out.remove("checkpoint_token");

    let n_frames = accumulated_frames.len();
    let expected_total = usize::try_from(total_frames).unwrap_or(n_frames);
    let effective_total = expected_total.max(n_frames);
    let sum_frame_ms: f64 = accumulated_frames
        .iter()
        .filter_map(|f| f.get("total_ms").and_then(Value::as_f64))
        .sum();
    let total_ms = if sum_frame_ms > 0.0 {
        sum_frame_ms
    } else {
        wall_total_ms
    };
    let avg_frame_ms = if n_frames > 0 {
        total_ms / (n_frames as f64)
    } else {
        0.0
    };
    let steady_frame_ms = if n_frames > 1 {
        let steady_sum: f64 = accumulated_frames[1..]
            .iter()
            .filter_map(|f| f.get("total_ms").and_then(Value::as_f64))
            .sum();
        if steady_sum > 0.0 {
            steady_sum / ((n_frames - 1) as f64)
        } else {
            avg_frame_ms
        }
    } else {
        avg_frame_ms
    };
    let fps = if steady_frame_ms > 0.0 {
        1000.0 / steady_frame_ms
    } else {
        0.0
    };

    if out.contains_key("shm_direct") {
        let any_shm_direct = accumulated_frames
            .iter()
            .any(|f| f.get("shm_direct").and_then(Value::as_bool) == Some(true));
        out.insert("shm_direct".to_owned(), json!(any_shm_direct));
    }

    out.insert("frames".to_owned(), Value::Array(accumulated_frames));
    out.insert("frame_count".to_owned(), json!(n_frames));
    out.insert("total_frames".to_owned(), json!(effective_total));
    out.insert("start_frame_idx".to_owned(), json!(0));
    out.insert("frames_done".to_owned(), json!(n_frames));
    out.insert("next_frame_idx".to_owned(), json!(n_frames));
    out.insert("next_frame".to_owned(), json!(n_frames));
    out.insert("completed".to_owned(), json!(true));
    out.insert("checkpoint".to_owned(), json!(false));
    out.insert(
        "total_ms".to_owned(),
        json!((total_ms * 1000.0).round() / 1000.0),
    );
    out.insert(
        "avg_frame_ms".to_owned(),
        json!((avg_frame_ms * 1000.0).round() / 1000.0),
    );
    out.insert(
        "steady_frame_ms".to_owned(),
        json!((steady_frame_ms * 1000.0).round() / 1000.0),
    );
    out.insert("fps".to_owned(), json!((fps * 1000.0).round() / 1000.0));
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;
    use std::time::Duration;

    use albedo_proto::{
        ArbiterStatus, ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_LEASE_CONFLICT, ERR_MEMORY_BUDGET,
        UnixRpcClient,
    };
    use serde_json::json;

    use super::*;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    const MOCK_WORKER_PY: &str = r#"
import argparse
import json
import os
import signal
import socket
import sys
import time

running = True

def handle_term(_signum, _frame):
    global running
    running = False

signal.signal(signal.SIGTERM, handle_term)
signal.signal(signal.SIGINT, handle_term)

parser = argparse.ArgumentParser()
parser.add_argument("--socket", required=True)
parser.add_argument("--startup-delay-ms", type=float, default=0.0)
parser.add_argument("--fail-once-marker", default="")
args = parser.parse_args()

if args.fail_once_marker and os.path.exists(args.fail_once_marker):
    try:
        os.unlink(args.fail_once_marker)
    except OSError:
        pass
    sys.stderr.write("mock worker failing startup once on marker\n")
    sys.stderr.flush()
    sys.exit(1)

if args.startup_delay_ms > 0:
    time.sleep(args.startup_delay_ms / 1000.0)

if os.path.exists(args.socket):
    os.unlink(args.socket)

srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(args.socket)
srv.listen(8)
srv.settimeout(0.1)

sessions = {"default"}
session_state = {"default": {"blend_path": None, "edits": []}}
fail_export_sessions = set()
export_delay_ms = {}
evictions = 0
commit_seq = 0
in_flight = 0
inspect_calls = 0
skeleton_calls = 0
impact_calls = 0
memory_audit_calls = 0
verify_calls = 0
lookdev_calls = 0
call_log = []

def dispatch(method, params):
    global evictions, commit_seq, in_flight, inspect_calls, skeleton_calls, impact_calls, memory_audit_calls, verify_calls, lookdev_calls
    in_flight += 1
    assert in_flight == 1, f"concurrent call reached worker: {in_flight}"
    try:
        if method == "ping":
            return {"ok": True, "blender_version": [5, 2, 1], "metalrt": True, "pid": os.getpid(), "sessions": sorted(sessions)}
        if method == "health":
            return {"pid": os.getpid(), "sessions": sorted(sessions), "evictions": evictions}
        if method == "session.open":
            if params.get("mock_fail"):
                return {"error_code": -32000, "error_message": str(params.get("mock_fail_msg") or "mock session.open failure")}
            sess = params.get("session", "default")
            bp = params.get("blend_path")
            if params.get("_snapshot") and params.get("scene_name") != f"albedo_sess_{sess}":
                return {"error_code": -32602, "error_message": "snapshot source scene not pinned"}
            edits = []
            if bp and os.path.isfile(str(bp)):
                try:
                    with open(str(bp), "rb") as f:
                        loaded = json.loads(f.read().decode("utf-8"))
                    if isinstance(loaded, dict) and loaded.get("albedo_mock_checkpoint"):
                        edits = list(loaded.get("edits") or [])
                except Exception:
                    pass
            elif not params.get("reset", True) and sess in session_state:
                edits = list(session_state[sess].get("edits") or [])
            sessions.add(sess)
            session_state[sess] = {"blend_path": bp, "edits": edits}
            return {
                "session": sess,
                "scene_name": f"albedo_sess_{sess}",
                "objects": 1,
                "elapsed_ms": 0.5,
                "worker_pid": os.getpid(),
                "blend_path": bp,
            }
        if method == "session.close":
            sess = params.get("session", "default")
            sessions.discard(sess)
            session_state.pop(sess, None)
            return {"session": sess, "closed": True}
        if method == "memory.evict":
            evictions += 1
            return {"evicted": True, "evictions": evictions}
        if method == "scene.inspect":
            inspect_calls += 1
            sess = params.get("session", "default")
            st = session_state.get(sess, {"blend_path": None, "edits": []})
            return {
                "session": sess,
                "include_materials": params.get("include_materials", True),
                "worker_calls": inspect_calls,
                "worker_pid": os.getpid(),
                "blend_path": st.get("blend_path"),
                "edits": list(st.get("edits") or []),
            }
        if method == "scene.skeleton":
            skeleton_calls += 1
            return {
                "session": params.get("session", "default"),
                "max_objects": params.get("max_objects"),
                "worker_calls": skeleton_calls,
                "worker_pid": os.getpid(),
            }
        if method == "scene.impact":
            impact_calls += 1
            return {
                "session": params.get("session", "default"),
                "object": params.get("object"),
                "material": params.get("material"),
                "dependents": [],
                "worker_calls": impact_calls,
                "worker_pid": os.getpid(),
            }
        if method == "verify":
            verify_calls += 1
            call_log.append(f"verify:{params.get('session', 'default')}")
            return {
                "ok": True,
                "session": params.get("session", "default"),
                "issues": [],
                "worker_calls": verify_calls,
                "worker_pid": os.getpid(),
            }
        if method == "render":
            barrier = params.get("test_barrier")
            if barrier:
                open(barrier + ".ready", "w").close()
                deadline = time.monotonic() + 8
                while not os.path.exists(barrier + ".release"):
                    if time.monotonic() >= deadline:
                        return {"error_code": -32000, "error_message": "render barrier timed out"}
                    time.sleep(0.005)
            sleep_s = float(params.get("delay_ms", params.get("sleep_ms", 10.0))) / 1000.0
            time.sleep(sleep_s)
            call_log.append(f"render:{params.get('session', 'default')}:{params.get('tag', '')}")
            return {"snapshot_edits": list(session_state.get(params.get("session"), {}).get("edits", [])), "output_path": params.get("output_path", "out.png"), "elapsed_ms": sleep_s * 1000.0, "worker_pid": os.getpid(), "tag": params.get("tag")}
        if method == "render.turbo":
            time.sleep(0.01)
            return {"output_path": params.get("output_path", "turbo.png"), "elapsed_ms": 5.0, "mode": params.get("mode", "auto"), "backend": "metalfx_denoised"}
        if method == "render.sequence":
            if params.get("mock_chunked") and params.get("checkpoint_frames"):
                total = int(params.get("total_frames") or params.get("frames") or 4)
                raw_start = params.get("start_frame_idx") if params.get("start_frame_idx") is not None else params.get("frame_start")
                start = int(raw_start or 0)
                chunk = int(params.get("checkpoint_frames") or 1)
                fail_at = params.get("mock_fail_at")
                if fail_at is not None and start >= int(fail_at):
                    return {"error_code": -32000, "error_message": f"mock sequence failure at frame {start}"}
                stall_at = params.get("mock_stall_at")
                if stall_at is not None and start >= int(stall_at):
                    return {
                        "frames": [],
                        "frame_count": 0,
                        "total_frames": total,
                        "start_frame_idx": start,
                        "frames_done": start,
                        "next_frame_idx": start,
                        "next_frame": start,
                        "checkpoint": True,
                        "completed": False,
                        "checkpoint_token": f"tok-stall-{start}",
                    }
                end = min(total, start + chunk)
                frame_sleep_s = float(params.get("frame_sleep_ms", 25.0)) / 1000.0
                shm_dir = params.get("mock_shm_dir")
                chunk_frames = []
                for idx in range(start, end):
                    time.sleep(frame_sleep_s)
                    call_log.append(f"seq_f{idx}:{params.get('session', 'default')}")
                    rec = {
                        "index": idx,
                        "output_path": f"{params.get('output_dir', '/tmp/seq')}/frame_{idx:04d}.png",
                        "total_ms": frame_sleep_s * 1000.0,
                    }
                    if shm_dir:
                        os.makedirs(shm_dir, exist_ok=True)
                        shm_path = os.path.join(shm_dir, f"frame_{idx:04d}.shm")
                        with open(shm_path, "wb") as f:
                            f.write(b"ALBEDO01")
                        rec["shm_path"] = shm_path
                    chunk_frames.append(rec)
                done = end >= total
                return {
                    "frames": chunk_frames,
                    "frame_count": len(chunk_frames),
                    "total_frames": total,
                    "start_frame_idx": start,
                    "frames_done": end,
                    "next_frame_idx": end,
                    "res": params.get("res") or [1280, 960],
                    "internal_res": [640, 480],
                    "warmup_samples": int(params.get("warmup_samples") or 16),
                    "samples": int(params.get("samples") or 4),
                    "mode_used": "metalfx_denoised",
                    "color_pipeline": "fast_agx",
                    "metalrt": True,
                    "checkpoint": not done,
                    "completed": done,
                    "next_frame": end,
                    "checkpoint_token": f"tok-{end}",
                }
            time.sleep(0.01)
            return {"output_dir": params.get("output_dir", "/tmp/seq"), "frames": params.get("frames", 8), "elapsed_ms": 12.0}
        if method == "render.lookdev":
            lookdev_calls += 1
            sleep_s = float(params.get("sleep_ms", 5.0)) / 1000.0
            time.sleep(sleep_s)
            return {
                "output_path": params.get("output_path"),
                "output_dir": params.get("output_dir"),
                "elapsed_ms": sleep_s * 1000.0,
                "lookdev_call": lookdev_calls,
                "tag": params.get("tag"),
            }
        if method == "test.log":
            return {"log": list(call_log)}
        if method == "scene.memory_audit":
            memory_audit_calls += 1
            return {
                "session": params.get("session", "default"),
                "total_bytes": 1024,
                "ok": True,
                "worker_calls": memory_audit_calls,
                "worker_pid": os.getpid(),
            }
        if method == "scene.compress":
            return {"session": params.get("session", "default"), "reclaimed_bytes": 512, "ok": True}
        if method == "solve.differentiable":
            return {"session": params.get("session", "default"), "applied": params.get("apply", True), "ok": True}
        if method == "solve_lighting":
            return {"lights": params.get("lights") or ["Key", "Rim"], "solved_weights": [1.4, 0.4], "solve_ms": 1.0}
        if method == "scene.apply_ir":
            sleep_s = float(params.get("sleep_ms", 0.0)) / 1000.0
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            sess = params.get("session", "default")
            ops = list(params.get("ops") or [])
            st = session_state.setdefault(sess, {"blend_path": None, "edits": []})
            st["edits"].extend(ops)
            return {"applied": len(ops), "session": sess, "worker_pid": os.getpid()}
        if method == "export":
            sess = params.get("session", "default")
            fmt = str(params.get("format", "glb"))
            out_path = str(params.get("output_path", ""))
            delay_ms = export_delay_ms.get(sess, 0.0)
            if delay_ms > 0.0:
                time.sleep(delay_ms / 1000.0)
            if sess in fail_export_sessions:
                return {"error_code": -32000, "error_message": f"mock export failure for {sess}"}
            if not out_path:
                return {"error_code": -32602, "error_message": "export requires output_path"}
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            st = session_state.get(sess, {"blend_path": None, "edits": []})
            payload = json.dumps({
                "albedo_mock_checkpoint": True,
                "session": sess,
                "edits": list(st.get("edits") or []),
                "orig_blend_path": st.get("blend_path"),
            }).encode("utf-8")
            with open(out_path, "wb") as f:
                f.write(payload)
            return {
                "scene_name": f"albedo_sess_{sess}",
                "scene_revision": len(st.get("edits", [])),
                "output_path": os.path.abspath(out_path),
                "format": fmt,
                "bytes": len(payload),
                "elapsed_ms": 0.3,
            }
        if method == "test.fail_export":
            sess = params.get("session", "default")
            if params.get("fail", True):
                fail_export_sessions.add(sess)
            else:
                fail_export_sessions.discard(sess)
            if "delay_ms" in params:
                export_delay_ms[sess] = float(params["delay_ms"])
            return {"ok": True, "session": sess, "fail": sess in fail_export_sessions}
        if method == "solve_constraints":
            return {"object": params.get("object"), "converged": True}
        if method == "agent.optimize_until":
            return {"converged": True, "object": params.get("object")}
        if method == "branch.snapshot":
            commit_seq += 1
            cid = f"c-{commit_seq}"
            call_log.append(f"snapshot:{params.get('session', 'default')}:{params.get('label', '')}")
            return {"commit_id": cid, "label": params.get("label", ""), "state": {"step": commit_seq}, "elapsed_ms": 0.2, "worker_pid": os.getpid()}
        if method == "branch.checkout":
            return {"commit_id": params.get("commit_id"), "restored": True}
        if method == "branch.diff":
            return {"from": params.get("from"), "to": params.get("to"), "mutated": ["Key"]}
        if method == "test.echo":
            time.sleep(0.005)
            return {"worker_pid": os.getpid(), "agent": params.get("agent"), "seq": params.get("seq")}
        if method == "test.crash":
            os._exit(42)
        return {"error_code": -32601, "error_message": f"method not found: {method}"}
    finally:
        in_flight -= 1

while running:
    try:
        conn, _ = srv.accept()
    except socket.timeout:
        continue
    except OSError:
        break
    conn.settimeout(0.1)
    buf = b""
    while running:
        try:
            chunk = conn.recv(65536)
        except socket.timeout:
            continue
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if not line.strip():
                continue
            req = json.loads(line.decode("utf-8"))
            req_id = req.get("id")
            res = dispatch(req["method"], req.get("params") or {})
            if isinstance(res, dict) and "error_code" in res:
                resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": res["error_code"], "message": res["error_message"]}}
            else:
                resp = {"jsonrpc": "2.0", "id": req_id, "result": res}
            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
    conn.close()

srv.close()
if os.path.exists(args.socket):
    os.unlink(args.socket)
"#;

    struct TestEnv {
        dir: PathBuf,
        script_path: PathBuf,
        client_socket: PathBuf,
        worker_socket: PathBuf,
        store_dir: PathBuf,
    }

    impl TestEnv {
        fn new(name: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            // Keep Unix socket paths short (<104 bytes on macOS).
            let dir = PathBuf::from(format!("/tmp/alb-t-{name}-{}-{seq}", std::process::id()));
            fs::create_dir_all(&dir).expect("create test dir");
            let script_path = dir.join("mock_worker.py");
            fs::write(&script_path, MOCK_WORKER_PY).expect("write mock worker");
            let client_socket = dir.join("c.sock");
            let worker_socket = dir.join("w.sock");
            let store_dir = dir.join("store");
            Self {
                dir,
                script_path,
                client_socket,
                worker_socket,
                store_dir,
            }
        }

        fn config(&self) -> DaemonConfig {
            DaemonConfig {
                client_socket: self.client_socket.clone(),
                worker_socket: Some(self.worker_socket.clone()),
                worker_command: WorkerCommand::Custom {
                    program: PathBuf::from("python3"),
                    args: vec![self.script_path.display().to_string()],
                },
                store_dir: self.store_dir.clone(),
                memory_policy: MemoryPolicy::default(),
                override_total_ram_bytes: None,
                max_workers: 1,
                worker_ready_timeout: Duration::from_secs(10),
                worker_request_timeout: Duration::from_secs(10),
                respect_signals: false,
                verbose: false,
            }
        }
    }

    impl Drop for TestEnv {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn concurrent_multi_client_multiplexing_and_branch_store_recording() {
        let env = TestEnv::new("mux");
        let mut handle = ArbiterDaemon::start(env.config()).expect("start daemon");
        let sock = handle.client_socket().to_path_buf();

        // Spawn 6 concurrent clients sharing the single resident worker.
        let mut threads = Vec::new();
        for agent_idx in 0..6usize {
            let sock = sock.clone();
            threads.push(thread::spawn(move || {
                let mut client = UnixRpcClient::connect(&sock).expect("connect");
                client
                    .set_timeout(Some(Duration::from_secs(10)))
                    .expect("timeout");
                let session = format!("agent_{agent_idx}");
                let open = client
                    .call("session.open", json!({"session": session}))
                    .expect("session open");
                assert_eq!(open["session"], json!(session));

                for seq in 0..8usize {
                    let echo = client
                        .call("test.echo", json!({"agent": agent_idx, "seq": seq}))
                        .expect("echo");
                    assert_eq!(echo["agent"], json!(agent_idx));
                    assert_eq!(echo["seq"], json!(seq));
                }
            }));
        }

        for t in threads {
            t.join().expect("client thread finished cleanly");
        }

        let mut client = UnixRpcClient::connect(&sock).expect("connect admin");
        let snap1 = client
            .call(
                "branch.snapshot",
                json!({"session": "agent_0", "label": "v1"}),
            )
            .expect("snap1");
        let snap2 = client
            .call(
                "branch.snapshot",
                json!({"session": "agent_0", "label": "v2"}),
            )
            .expect("snap2");
        assert!(snap1["store_root_hash"].as_str().is_some());
        assert!(snap2["store_root_hash"].as_str().is_some());
        assert_ne!(snap1["store_root_hash"], snap2["store_root_hash"]);

        let diff = client
            .call(
                "branch.diff",
                json!({"session": "agent_0", "from": snap1["commit_id"], "to": snap2["commit_id"]}),
            )
            .expect("diff");
        assert!(diff["store_diff"]["delta_bytes"].as_u64().is_some());

        let status: ArbiterStatus = client
            .call_typed("arbiter.status", &json!({}))
            .expect("arbiter status");
        assert!(status.ok);
        assert!(status.worker_pid.is_some());
        assert!(status.total_requests >= 56);
        assert_eq!(status.store_commits, 2);
        assert!(status.memory.total_phys_footprint_bytes > 0);
        assert!(status.latency.p95_ms >= status.latency.p50_ms);
        assert!(status.active_sessions.contains(&"agent_0".to_owned()));

        let worker_pid = handle.worker_pid().expect("worker pid");
        handle.shutdown();

        assert!(!env.client_socket.exists(), "client socket cleaned up");
        assert!(!env.worker_socket.exists(), "worker socket cleaned up");
        // Verify worker process was cleanly reaped.
        let alive = unsafe { libc::kill(worker_pid as libc::pid_t, 0) } == 0;
        assert!(!alive, "worker process should be reaped after shutdown");
    }

    #[test]
    fn memory_admission_enforces_soft_eviction_and_hard_rejection() {
        // First measure actual baseline footprint of a running daemon + mock worker.
        let probe_env = TestEnv::new("mem1");
        let mut probe_handle = ArbiterDaemon::start(probe_env.config()).expect("start probe");
        let mut probe_client =
            UnixRpcClient::connect(probe_handle.client_socket()).expect("connect probe");
        let probe_status: ArbiterStatus = probe_client
            .call_typed("albedo.status", &json!({}))
            .expect("probe status");
        let measured = probe_status.memory.total_phys_footprint_bytes;
        assert!(measured > 0);
        probe_handle.shutdown();

        // Case 1: Hard watermark rejection (set total RAM ceiling smaller than current footprint).
        let hard_env = TestEnv::new("memh");
        let mut hard_cfg = hard_env.config();
        hard_cfg.override_total_ram_bytes = Some(measured.max(1024));
        hard_cfg.memory_policy = MemoryPolicy::new(55.0, 72.0).expect("policy");
        let mut hard_handle = ArbiterDaemon::start(hard_cfg).expect("start hard");
        let mut client = UnixRpcClient::connect(hard_handle.client_socket()).expect("connect hard");

        let err = client
            .call("render", json!({"output_path": "a.png", "res": [960, 720]}))
            .expect_err("render must be rejected under hard budget");
        assert!(
            matches!(err, ProtoError::Rpc(RpcError { code, .. }) if code == ERR_MEMORY_BUDGET),
            "expected ERR_MEMORY_BUDGET, got {err:?}"
        );

        let light_err = client
            .call("solve_lighting", json!({"res": [512, 384]}))
            .expect_err("solve_lighting must be rejected under hard budget");
        assert!(matches!(
            light_err,
            ProtoError::Rpc(RpcError { code, .. }) if code == ERR_MEMORY_BUDGET
        ));

        let turbo_err = client
            .call(
                "render.turbo",
                json!({"output_path": "turbo.png", "res": [1280, 960], "scale": 0.5}),
            )
            .expect_err("render.turbo must be rejected under hard budget");
        assert!(matches!(
            turbo_err,
            ProtoError::Rpc(RpcError { code, .. }) if code == ERR_MEMORY_BUDGET
        ));

        let seq_err = client
            .call(
                "render.sequence",
                json!({"output_dir": "/tmp/seq", "res": [1280, 960], "frames": 8}),
            )
            .expect_err("render.sequence must be rejected under hard budget");
        assert!(matches!(
            seq_err,
            ProtoError::Rpc(RpcError { code, .. }) if code == ERR_MEMORY_BUDGET
        ));

        let lookdev_err = client
            .call(
                "render.lookdev",
                json!({"output_path": "look.png", "res": [1280, 960]}),
            )
            .expect_err("render.lookdev must be rejected under hard budget");
        assert!(matches!(
            lookdev_err,
            ProtoError::Rpc(RpcError { code, .. }) if code == ERR_MEMORY_BUDGET
        ));

        let diff_err = client
            .call(
                "solve.differentiable",
                json!({"target_image": "ref.png", "parameters": [], "apply": false}),
            )
            .expect_err("solve.differentiable must be rejected under hard budget");
        assert!(matches!(
            diff_err,
            ProtoError::Rpc(RpcError { code, .. }) if code == ERR_MEMORY_BUDGET
        ));

        // Lightweight / diagnostic / memory-reclamation calls must NEVER be blocked by the hard watermark.
        let pong = client.call("ping", json!({})).expect("ping allowed");
        assert_eq!(pong["ok"], json!(true));
        let audit = client
            .call("scene.memory_audit", json!({"session": "default"}))
            .expect("scene.memory_audit allowed under hard budget");
        assert_eq!(audit["ok"], json!(true));
        let compress = client
            .call("scene.compress", json!({"session": "default"}))
            .expect("scene.compress allowed under hard budget");
        assert_eq!(compress["ok"], json!(true));
        let close = client
            .call("session.close", json!({"session": "default"}))
            .expect("session.close allowed");
        assert_eq!(close["closed"], json!(true));

        let status: ArbiterStatus = client
            .call_typed("arbiter.status", &json!({}))
            .expect("status");
        assert_eq!(status.rejected_memory_requests, 6);
        hard_handle.shutdown();

        // Case 2: Soft watermark triggers automatic eviction while still admitting the job.
        let soft_env = TestEnv::new("mems");
        let mut soft_cfg = soft_env.config();
        // Put measured + 32 MiB extra squarely between 55% soft and 72% hard:
        // Choose total_ram so (measured + 32 MiB) is ~63% of total_ram.
        let render_est = 32 * 1024 * 1024u64;
        let projected = measured.saturating_add(render_est);
        let synthetic_total_ram = ((projected as f64) / 0.63) as u64;
        soft_cfg.override_total_ram_bytes = Some(synthetic_total_ram);
        soft_cfg.memory_policy = MemoryPolicy::new(55.0, 72.0).expect("policy");
        let mut soft_handle = ArbiterDaemon::start(soft_cfg).expect("start soft");
        let mut soft_client =
            UnixRpcClient::connect(soft_handle.client_socket()).expect("connect soft");

        let rendered = soft_client
            .call(
                "render",
                json!({"output_path": "soft.png", "res": [320, 240]}),
            )
            .expect("soft watermark should evict and admit render");
        assert_eq!(rendered["output_path"], json!("soft.png"));

        let soft_status: ArbiterStatus = soft_client
            .call_typed("arbiter.status", &json!({}))
            .expect("soft status");
        assert!(
            soft_status.evictions_triggered >= 1,
            "expected eviction count >= 1, got {}",
            soft_status.evictions_triggered
        );
        assert_eq!(
            soft_status
                .worker_health
                .as_ref()
                .and_then(|v| v["evictions"].as_u64()),
            Some(1)
        );
        soft_handle.shutdown();
    }

    #[test]
    fn worker_crash_triggers_automatic_restart() {
        let env = TestEnv::new("crash");
        let mut handle = ArbiterDaemon::start(env.config()).expect("start daemon");
        let mut client = UnixRpcClient::connect(handle.client_socket()).expect("connect");

        let ping1 = client.call("ping", json!({})).expect("ping 1");
        let pid1 = ping1["pid"].as_u64().expect("pid 1");

        // 1) Kill worker externally with SIGKILL while idle.
        unsafe {
            libc::kill(pid1 as libc::pid_t, libc::SIGKILL);
        }
        thread::sleep(Duration::from_millis(100));

        // Next call auto-restarts worker transparently.
        let ping2 = client.call("ping", json!({})).expect("ping after sigkill");
        let pid2 = ping2["pid"].as_u64().expect("pid 2");
        assert_ne!(pid1, pid2, "worker must restart with a new PID");

        // 2) Crash worker mid-request.
        let crash_err = client
            .call("test.crash", json!({}))
            .expect_err("mid-request crash returns error");
        assert!(matches!(
            crash_err,
            ProtoError::Rpc(RpcError {
                code: albedo_proto::ERR_WORKER_UNAVAILABLE,
                ..
            })
        ));

        // Subsequent request succeeds immediately on the freshly restarted worker.
        let ping3 = client
            .call("ping", json!({}))
            .expect("ping after mid-crash");
        let pid3 = ping3["pid"].as_u64().expect("pid 3");
        assert_ne!(pid2, pid3, "worker must have restarted again");

        let status: ArbiterStatus = client
            .call_typed("arbiter.status", &json!({}))
            .expect("status");
        assert!(
            status.worker_restarts >= 2,
            "expected >= 2 restarts, got {}",
            status.worker_restarts
        );

        handle.shutdown();
    }

    #[test]
    fn collaborative_leases_enforce_conflict_renewal_ttl_release_and_session_close() {
        let env = TestEnv::new("lease");
        let mut handle = ArbiterDaemon::start(env.config()).expect("start daemon");
        let sock = handle.client_socket().to_path_buf();

        let mut agent_a = UnixRpcClient::connect(&sock).expect("connect agent_a");
        let mut agent_b = UnixRpcClient::connect(&sock).expect("connect agent_b");

        // Open shared session.
        agent_a
            .call("session.open", json!({"session": "shared"}))
            .expect("open shared");

        // 1) Agent A acquires leases on Hero and Key.
        let acq = agent_a
            .call(
                "lease.acquire",
                json!({
                    "session": "shared",
                    "agent_id": "agent_a",
                    "objects": ["Hero", "Key"],
                    "ttl_secs": 30.0
                }),
            )
            .expect("acquire");
        assert_eq!(acq["ok"], json!(true));
        assert_eq!(acq["acquired"], json!(["Hero", "Key"]));

        // 2) Agent B fails to acquire overlapping lease atomically (-32011) with conflicts data.
        let conflict_err = agent_b
            .call(
                "lease.acquire",
                json!({
                    "session": "shared",
                    "agent_id": "agent_b",
                    "objects": ["Sidekick", "Hero"],
                    "ttl_secs": 30.0
                }),
            )
            .expect_err("must reject overlapping lease");
        match conflict_err {
            ProtoError::Rpc(RpcError {
                code,
                data: Some(data),
                ..
            }) => {
                assert_eq!(code, ERR_LEASE_CONFLICT);
                assert_eq!(code, -32011);
                let conflicts = data["conflicts"].as_array().expect("conflicts array");
                assert_eq!(conflicts.len(), 1);
                assert_eq!(conflicts[0]["object"], json!("Hero"));
                assert_eq!(conflicts[0]["owner"], json!("agent_a"));
            }
            other => panic!("expected ERR_LEASE_CONFLICT with data, got {other:?}"),
        }

        // Verify Sidekick was not partially leased.
        let list = agent_a
            .call("lease.list", json!({"session": "shared"}))
            .expect("list");
        assert_eq!(list["leases"].as_array().expect("leases").len(), 2);

        // 3) Agent B is blocked from mutating Hero/Key or running branch.checkout on shared session.
        for (method, params) in [
            (
                "scene.apply_ir",
                json!({"session": "shared", "agent_id": "agent_b", "ops": [{"op": "set_transform", "object": "Hero"}]}),
            ),
            (
                "scene.apply_ir",
                json!({"session": "shared", "ops": [{"op": "create_primitive", "name": "Hero"}]}),
            ),
            (
                "solve_constraints",
                json!({"session": "shared", "agent_id": "agent_b", "object": "Hero", "targets": [], "params": []}),
            ),
            (
                "solve_lighting",
                json!({"session": "shared", "agent_id": "agent_b", "lights": ["Key", "Rim"]}),
            ),
            (
                "agent.optimize_until",
                json!({"session": "shared", "agent_id": "agent_b", "object": "Sidekick", "params": [{"object": "Hero"}]}),
            ),
            (
                "branch.checkout",
                json!({"session": "shared", "agent_id": "agent_b", "commit_id": "c-1"}),
            ),
            (
                "scene.compress",
                json!({"session": "shared", "agent_id": "agent_b", "max_tex_res": 2048}),
            ),
            (
                "solve.differentiable",
                json!({
                    "session": "shared",
                    "agent_id": "agent_b",
                    "target_image": "ref.png",
                    "parameters": [{"kind": "light_energy", "target": "Key"}]
                }),
            ),
        ] {
            let err = agent_b
                .call(method, params)
                .expect_err(&format!("{method} should be blocked by lease conflict"));
            assert!(
                matches!(err, ProtoError::Rpc(RpcError { code, .. }) if code == ERR_LEASE_CONFLICT),
                "{method} expected ERR_LEASE_CONFLICT (-32011), got {err:?}"
            );
        }

        // Dry-run solve.differentiable (apply=false) is allowed for agent_b even on leased targets.
        let dry_diff = agent_b
            .call(
                "solve.differentiable",
                json!({
                    "session": "shared",
                    "agent_id": "agent_b",
                    "target_image": "ref.png",
                    "apply": false,
                    "parameters": [{"kind": "light_energy", "target": "Key"}]
                }),
            )
            .expect("dry-run solve.differentiable allowed");
        assert_eq!(dry_diff["ok"], json!(true));

        // 4) Agent A (the lease owner) can mutate its leased objects, compress, solve-diff, and checkout cleanly.
        let comp_ok = agent_a
            .call(
                "scene.compress",
                json!({"session": "shared", "agent_id": "agent_a", "max_tex_res": 2048}),
            )
            .expect("owner scene.compress allowed");
        assert_eq!(comp_ok["ok"], json!(true));

        let diff_ok = agent_a
            .call(
                "solve.differentiable",
                json!({
                    "session": "shared",
                    "agent_id": "agent_a",
                    "target_image": "ref.png",
                    "apply": true,
                    "parameters": [{"kind": "light_energy", "target": "Key"}]
                }),
            )
            .expect("owner solve.differentiable allowed");
        assert_eq!(diff_ok["ok"], json!(true));
        let applied = agent_a
            .call(
                "scene.apply_ir",
                json!({"session": "shared", "agent_id": "agent_a", "ops": [{"op": "set_transform", "object": "Hero"}]}),
            )
            .expect("owner apply_ir allowed");
        assert_eq!(applied["applied"], json!(1));

        let opt = agent_a
            .call(
                "agent.optimize_until",
                json!({"session": "shared", "agent_id": "agent_a", "object": "Hero", "params": [{"object": "Key"}]}),
            )
            .expect("owner optimize allowed");
        assert_eq!(opt["converged"], json!(true));

        let chk = agent_a
            .call(
                "branch.checkout",
                json!({"session": "shared", "agent_id": "agent_a", "commit_id": "c-1"}),
            )
            .expect("owner checkout allowed");
        assert_eq!(chk["restored"], json!(true));

        // 5) Agent A renews with short TTL, releases Hero, and waits for Key to expire.
        agent_a
            .call(
                "lease.acquire",
                json!({
                    "session": "shared",
                    "agent_id": "agent_a",
                    "objects": ["Hero", "Key"],
                    "ttl_secs": 0.08
                }),
            )
            .expect("owner renewal");

        let rel = agent_a
            .call(
                "lease.release",
                json!({
                    "session": "shared",
                    "agent_id": "agent_a",
                    "objects": ["Hero"]
                }),
            )
            .expect("release Hero");
        assert_eq!(rel["released"], json!(["Hero"]));

        // Agent B can now immediately mutate Hero, while Key is still leased.
        agent_b
            .call(
                "solve_constraints",
                json!({"session": "shared", "agent_id": "agent_b", "object": "Hero", "targets": [], "params": []}),
            )
            .expect("Hero released -> agent_b allowed");

        // Wait for Key's 80ms TTL to expire.
        thread::sleep(Duration::from_millis(120));
        agent_b
            .call(
                "solve_lighting",
                json!({"session": "shared", "agent_id": "agent_b", "lights": ["Key"]}),
            )
            .expect("Key expired -> agent_b allowed");

        // 6) session.close clears all remaining leases for that session.
        agent_b
            .call(
                "lease.acquire",
                json!({
                    "session": "shared",
                    "agent_id": "agent_b",
                    "objects": ["Floor"],
                    "ttl_secs": 60.0
                }),
            )
            .expect("acquire Floor");
        assert_eq!(
            agent_b
                .call("lease.list", json!({"session": "shared"}))
                .expect("list before close")["leases"]
                .as_array()
                .expect("arr")
                .len(),
            1
        );

        agent_b
            .call("session.close", json!({"session": "shared"}))
            .expect("close shared");
        assert!(
            agent_b
                .call("lease.list", json!({"session": "shared"}))
                .expect("list after close")["leases"]
                .as_array()
                .expect("arr")
                .is_empty()
        );

        handle.shutdown();
    }

    fn make_test_shared() -> Arc<SharedState> {
        Arc::new(SharedState {
            fair_gpu: false,
            ledger: Mutex::default(),
            jobs: preemption::Jobs::default(),
            daemon_pid: std::process::id(),
            worker_pid: AtomicU32::new(0),
            worker_restarts: AtomicU64::new(0),
            total_requests: AtomicU64::new(0),
            active_requests: AtomicUsize::new(0),
            active_connections: AtomicUsize::new(0),
            rejected_memory_requests: AtomicU64::new(0),
            evictions_triggered: AtomicU64::new(0),
            read_cache_hits: AtomicU64::new(0),
            scheduler_fair_enqueued: AtomicU64::new(0),
            coalesced_requests: AtomicU64::new(0),
            interrupted_sequences: AtomicU64::new(0),
            started_at: Instant::now(),
            socket_path: "/tmp/test.sock".into(),
            respect_signals: false,
            latency: Mutex::new(LatencyTracker::default()),
            queue_wait_latency: Mutex::new(LatencyTracker::default()),
            exec_latency: Mutex::new(LatencyTracker::default()),
            last_timing: Mutex::new(RpcTimingTelemetry::default()),
            session_metrics: Mutex::new(BTreeMap::new()),
            read_cache: Arc::new(ReadOnlyCache::new(false)),
        })
    }

    fn make_sched_job(id: i64, method: &str, session: &str, age: Duration) -> DispatchJob {
        let params = json!({"session": session});
        let ts = Instant::now() - age;
        DispatchJob {
            request: RpcRequest::new(id, method, params.clone()),
            reply_tx: None,
            session_key: scheduler_session_key(method, &params),
            priority: classify_priority(method),
            enqueued_at: ts,
            sched_enqueued_at: ts,
            mutation_guard: None,
            sequence_cont: None,
            bypass_memory_admission: false,
            retire_expected_gen: None,
            retire_wait_tx: None,
        }
    }

    #[test]
    fn fair_scheduler_priority_boost_round_robin_and_anti_starvation() {
        let shared = make_test_shared();
        let sched = FairScheduler::new(Arc::clone(&shared));

        // 1) Cross-session priority boost + intra-session causal FIFO:
        //    Session A queues [Heavy render, Fast verify]; Session B queues [Fast verify].
        //    Session B's Fast verify MUST run ahead of Session A's Heavy render,
        //    while Session A's own render STILL runs before Session A's own verify!
        sched
            .enqueue(make_sched_job(1, "render", "sess_a", Duration::ZERO))
            .ok();
        sched
            .enqueue(make_sched_job(2, "verify", "sess_a", Duration::ZERO))
            .ok();
        sched
            .enqueue(make_sched_job(3, "verify", "sess_b", Duration::ZERO))
            .ok();

        let first = sched.dequeue().expect("first");
        let second = sched.dequeue().expect("second");
        let third = sched.dequeue().expect("third");
        assert_eq!(first.request.id, Some(RpcId::Number(3)));
        assert_eq!(second.request.id, Some(RpcId::Number(1)));
        assert_eq!(third.request.id, Some(RpcId::Number(2)));

        // 2) Equal-priority per-session round-robin fairness:
        //    Session A queues 3 Fast jobs, Session B queues 3 Fast jobs -> strict alternation.
        for i in 0..3 {
            sched
                .enqueue(make_sched_job(10 + i, "verify", "sess_a", Duration::ZERO))
                .ok();
        }
        for i in 0..3 {
            sched
                .enqueue(make_sched_job(20 + i, "verify", "sess_b", Duration::ZERO))
                .ok();
        }
        let mut order = Vec::new();
        for _ in 0..6 {
            order.push(sched.dequeue().expect("rr").session_key);
        }
        assert_eq!(
            order,
            vec!["sess_a", "sess_b", "sess_a", "sess_b", "sess_a", "sess_b"]
        );

        // 3) Anti-starvation quantum: Heavy job in sess_heavy is promoted after
        //    MAX_CONSECUTIVE_HIGHER_PRIORITY fast dispatches from competing sessions.
        sched
            .enqueue(make_sched_job(100, "render", "sess_heavy", Duration::ZERO))
            .ok();
        for i in 0..6 {
            sched
                .enqueue(make_sched_job(
                    200 + i,
                    "verify",
                    &format!("fast_{i}"),
                    Duration::ZERO,
                ))
                .ok();
        }
        let mut popped_ids = Vec::new();
        for _ in 0..7 {
            popped_ids.push(sched.dequeue().expect("quantum").request.id);
        }
        let heavy_pos = popped_ids
            .iter()
            .position(|id| *id == Some(RpcId::Number(100)))
            .expect("heavy job popped");
        assert_eq!(
            heavy_pos, MAX_CONSECUTIVE_HIGHER_PRIORITY,
            "heavy job should be promoted after {MAX_CONSECUTIVE_HIGHER_PRIORITY} higher-priority jobs, got pos {heavy_pos}"
        );

        // 4) Aging promotion: an aged Heavy job beats newly arrived Fast jobs immediately.
        sched
            .enqueue(make_sched_job(
                300,
                "render",
                "sess_aged",
                STARVATION_AGE_THRESHOLD + Duration::from_millis(50),
            ))
            .ok();
        sched
            .enqueue(make_sched_job(301, "verify", "sess_fresh", Duration::ZERO))
            .ok();
        let promoted = sched.dequeue().expect("aged");
        assert_eq!(promoted.request.id, Some(RpcId::Number(300)));
        let _ = sched.dequeue().expect("fresh");
        assert_eq!(shared.scheduler_fair_enqueued.load(Ordering::Acquire), 18);

        // 5) Fast-edit burst guarantee: after promoting an aged Heavy job, all waiting Fast edits
        //    (up to MAX_CONSECUTIVE_HIGHER_PRIORITY) drain before another aged Heavy job cuts in.
        sched
            .enqueue(make_sched_job(
                400,
                "render",
                "aged_h0",
                STARVATION_AGE_THRESHOLD + Duration::from_millis(80),
            ))
            .ok();
        sched
            .enqueue(make_sched_job(
                401,
                "render",
                "aged_h1",
                STARVATION_AGE_THRESHOLD + Duration::from_millis(70),
            ))
            .ok();
        for i in 0..4 {
            sched
                .enqueue(make_sched_job(
                    500 + i,
                    "scene.apply_ir",
                    &format!("edit_s{i}"),
                    Duration::ZERO,
                ))
                .ok();
        }
        let mut burst_ids = Vec::new();
        for _ in 0..6 {
            burst_ids.push(sched.dequeue().expect("burst").request.id);
        }
        assert_eq!(burst_ids[0], Some(RpcId::Number(400)));
        assert_eq!(
            &burst_ids[1..5],
            &[
                Some(RpcId::Number(500)),
                Some(RpcId::Number(501)),
                Some(RpcId::Number(502)),
                Some(RpcId::Number(503)),
            ],
            "all 4 waiting edits must drain before second aged heavy job runs; got {burst_ids:?}"
        );
        assert_eq!(burst_ids[5], Some(RpcId::Number(401)));
    }

    #[test]
    fn lookdev_coalescing_supersedes_older_queued_preview_without_hanging() {
        let env = TestEnv::new("coalesce");
        let mut handle = ArbiterDaemon::start(env.config()).expect("start daemon");
        let sock = handle.client_socket().to_path_buf();

        // Occupy the single worker with a 180ms render on session "blocker".
        let blocker_sock = sock.clone();
        let blocker = thread::spawn(move || {
            let mut c = UnixRpcClient::connect(&blocker_sock).expect("connect blocker");
            c.call(
                "render",
                json!({"session": "blocker", "output_path": "b.png", "sleep_ms": 180.0}),
            )
            .expect("blocker render")
        });

        // Give blocker a moment to dequeue onto the worker.
        thread::sleep(Duration::from_millis(25));

        // Enqueue 3 lookdev previews for the SAME session "artist" while worker is busy.
        let mut lookdev_threads = Vec::new();
        for idx in 1..=3usize {
            let s = sock.clone();
            lookdev_threads.push(thread::spawn(move || {
                let mut c = UnixRpcClient::connect(&s).expect("connect lookdev");
                c.set_timeout(Some(Duration::from_secs(5)))
                    .expect("timeout");
                c.call(
                    "render.lookdev",
                    json!({
                        "session": "artist",
                        "output_path": format!("/tmp/look_{idx}.png"),
                        "tag": format!("v{idx}"),
                        "sleep_ms": 10.0
                    }),
                )
                .expect("lookdev reply must never hang")
            }));
            thread::sleep(Duration::from_millis(12));
        }

        let _ = blocker.join().expect("blocker done");
        let mut results = Vec::new();
        for t in lookdev_threads {
            results.push(t.join().expect("lookdev done"));
        }

        // First two previews were coalesced cleanly; final preview actually executed.
        let superseded_count = results
            .iter()
            .filter(|r| r.get("superseded").and_then(Value::as_bool) == Some(true))
            .count();
        let executed_count = results
            .iter()
            .filter(|r| r.get("lookdev_call").is_some())
            .count();
        assert_eq!(
            superseded_count, 2,
            "expected 2 superseded lookdev calls, got results={results:?}"
        );
        assert_eq!(
            executed_count, 1,
            "expected exactly 1 lookdev call to execute, got results={results:?}"
        );
        assert_eq!(results[2]["tag"], json!("v3"));
        assert_eq!(results[0]["coalesced"], json!(true));
        assert_eq!(results[0]["ok"], json!(true));

        let mut admin = UnixRpcClient::connect(&sock).expect("connect admin");
        let status: ArbiterStatus = admin
            .call_typed("albedo.status", &json!({}))
            .expect("status");
        assert!(status.coalesced_requests >= 2);
        assert!(status.scheduler_fair_enqueued >= 4);
        assert!(
            status.queue_wait_p95_ms > 0.0,
            "queue_wait_p95_ms must reflect real wait delay behind blocker, got {}",
            status.queue_wait_p95_ms
        );
        assert!(status.latency.max_ms >= status.exec_latency.p50_ms);

        handle.shutdown();
    }

    #[test]
    fn read_only_cache_bypasses_worker_and_invalidates_on_mutations_and_restart() {
        let env = TestEnv::new("rcache");
        let mut handle = ArbiterDaemon::start(env.config()).expect("start daemon");
        let sock = handle.client_socket().to_path_buf();

        let mut client = UnixRpcClient::connect(&sock).expect("connect");

        // 1) Cold miss populates cache for scene.inspect and scene.skeleton.
        let ins1 = client
            .call(
                "scene.inspect",
                json!({"session": "s1", "include_materials": true}),
            )
            .expect("inspect 1");
        assert_eq!(ins1["worker_calls"], json!(1));

        let skel1 = client
            .call(
                "scene.skeleton",
                json!({"session": "s1", "max_objects": 16}),
            )
            .expect("skeleton 1");
        assert_eq!(skel1["worker_calls"], json!(1));

        // 2) Second call with reordered keys hits cache without touching worker.
        let ins2 = client
            .call(
                "scene.inspect",
                json!({"include_materials": true, "session": "s1"}),
            )
            .expect("inspect 2 cached");
        assert_eq!(ins2["worker_calls"], json!(1));

        let skel2 = client
            .call(
                "scene.skeleton",
                json!({"max_objects": 16, "session": "s1"}),
            )
            .expect("skeleton 2 cached");
        assert_eq!(skel2["worker_calls"], json!(1));

        // 3) Prove complete worker bypass: while another session occupies the worker for 200ms,
        //    s1's cached `scene.skeleton` returns immediately (< 50ms)!
        let busy_sock = sock.clone();
        let busy = thread::spawn(move || {
            let mut c = UnixRpcClient::connect(&busy_sock).expect("connect busy");
            c.call(
                "render",
                json!({"session": "s_busy", "output_path": "busy.png", "sleep_ms": 200.0}),
            )
            .expect("busy render")
        });
        thread::sleep(Duration::from_millis(25));

        let t0 = Instant::now();
        let skel_fast = client
            .call(
                "scene.skeleton",
                json!({"session": "s1", "max_objects": 16}),
            )
            .expect("cached skeleton while worker busy");
        let fast_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(skel_fast["worker_calls"], json!(1));
        assert!(
            fast_ms < 50.0,
            "cached read must bypass busy worker (<50ms), took {fast_ms:.2} ms"
        );
        let _ = busy.join().expect("busy done");

        // 4) Non-mutating render.lookdev keeps read cache hot.
        client
            .call(
                "render.lookdev",
                json!({"session": "s1", "output_path": "preview.png"}),
            )
            .expect("lookdev");
        let ins3 = client
            .call(
                "scene.inspect",
                json!({"session": "s1", "include_materials": true}),
            )
            .expect("inspect still cached after lookdev");
        assert_eq!(ins3["worker_calls"], json!(1));

        // 5) Mutating RPCs invalidate the cache immediately and force a fresh worker call.
        let mutations = [
            (
                "scene.apply_ir",
                json!({"session": "s1", "ops": [{"op": "set_transform", "object": "Cube"}]}),
            ),
            ("session.open", json!({"session": "s1", "reset": true})),
            ("scene.compress", json!({"session": "s1"})),
            (
                "branch.checkout",
                json!({"session": "s1", "commit_id": "c-1"}),
            ),
            ("solve_lighting", json!({"session": "s1"})),
            (
                "solve.differentiable",
                json!({"session": "s1", "target_image": "t.png", "parameters": []}),
            ),
            (
                "agent.optimize_until",
                json!({"session": "s1", "object": "Cube"}),
            ),
            (
                "render",
                json!({"session": "s1", "output_path": "m.png", "curve_shape": "THICK"}),
            ),
        ];

        let mut expected_worker_calls = 1u64;
        for (method, params) in mutations {
            client
                .call(method, params)
                .unwrap_or_else(|e| panic!("mutation {method} failed: {e}"));
            expected_worker_calls += 1;
            let refreshed = client
                .call(
                    "scene.inspect",
                    json!({"session": "s1", "include_materials": true}),
                )
                .expect("inspect after mutation");
            assert_eq!(
                refreshed["worker_calls"],
                json!(expected_worker_calls),
                "mutation '{method}' must invalidate read cache"
            );
        }

        // 6) Worker crash + auto-restart invalidates read cache across all sessions.
        let _ = client.call("test.crash", json!({}));
        let post_crash = client
            .call(
                "scene.inspect",
                json!({"session": "s1", "include_materials": true}),
            )
            .expect("inspect after worker restart");
        // Fresh worker process restarts its counter at 1 with a new worker_pid.
        assert_eq!(post_crash["worker_calls"], json!(1));
        assert_ne!(post_crash["worker_pid"], ins1["worker_pid"]);

        let status: ArbiterStatus = client
            .call_typed("albedo.status", &json!({}))
            .expect("status");
        assert!(
            status.read_cache_hits >= 4,
            "expected >= 4 read cache hits, got {}",
            status.read_cache_hits
        );

        handle.shutdown();
    }

    #[test]
    fn interruptible_sequence_yields_between_chunks_and_merges_single_shot_shape() {
        let env = TestEnv::new("seqint");
        let mut handle = ArbiterDaemon::start(env.config()).expect("start daemon");
        let sock = handle.client_socket().to_path_buf();

        let mut setup = UnixRpcClient::connect(&sock).expect("connect setup");
        setup
            .call("session.open", json!({"session": "seq_agent"}))
            .expect("open seq_agent");
        setup
            .call("session.open", json!({"session": "fast_agent"}))
            .expect("open fast_agent");

        // Launch a 4-frame checkpointed sequence on `seq_agent` (45ms per frame).
        let seq_sock = sock.clone();
        let seq_thread = thread::spawn(move || {
            let mut c = UnixRpcClient::connect(&seq_sock).expect("connect seq");
            c.set_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            c.call(
                "render.sequence",
                json!({
                    "session": "seq_agent",
                    "output_dir": "/tmp/seq_int",
                    "frames": 4,
                    "checkpoint_frames": 1,
                    "mock_chunked": true,
                    "frame_sleep_ms": 45.0
                }),
            )
            .expect("sequence completes with merged result")
        });

        // Wait for frame 0 to start, then fire a fast `verify` from competing `fast_agent`.
        thread::sleep(Duration::from_millis(15));
        let t_verify = Instant::now();
        let verify_res = setup
            .call("verify", json!({"session": "fast_agent"}))
            .expect("fast_agent verify");
        let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(verify_res["ok"], json!(true));

        let seq_res = seq_thread.join().expect("seq done");

        // Verify exact single-shot response shape preserved after merging 4 chunks.
        assert_eq!(seq_res["frame_count"], json!(4));
        let frames = seq_res["frames"].as_array().expect("merged frames array");
        assert_eq!(frames.len(), 4);
        for (i, frame) in frames.iter().enumerate() {
            assert_eq!(frame["index"], json!(i));
        }
        assert!(seq_res["total_ms"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(seq_res["avg_frame_ms"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(seq_res["steady_frame_ms"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(seq_res["fps"].as_f64().unwrap_or(0.0) > 0.0);
        assert_eq!(seq_res["start_frame_idx"], json!(0));
        assert_eq!(seq_res["completed"], json!(true));
        assert_eq!(seq_res["checkpoint"], json!(false));
        assert_eq!(seq_res["total_frames"], json!(4));
        assert_eq!(seq_res["frames_done"], json!(4));
        assert_eq!(seq_res["next_frame_idx"], json!(4));
        assert!(seq_res.get("partial").is_none());

        // Prove `fast_agent` interleaved BEFORE the end of the 4-frame sequence!
        let log_res = setup.call("test.log", json!({})).expect("test.log");
        let log: Vec<&str> = log_res["log"]
            .as_array()
            .expect("log array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let verify_idx = log
            .iter()
            .position(|entry| *entry == "verify:fast_agent")
            .expect("verify logged");
        let last_frame_idx = log
            .iter()
            .position(|entry| *entry == "seq_f3:seq_agent")
            .expect("seq_f3 logged");
        assert!(
            verify_idx < last_frame_idx,
            "fast_agent verify ({verify_ms:.1}ms) must interleave before seq_f3; log={log:?}"
        );

        let status: ArbiterStatus = setup
            .call_typed("albedo.status", &json!({}))
            .expect("status");
        assert!(
            status.interrupted_sequences >= 1,
            "expected interrupted_sequences >= 1, got {}",
            status.interrupted_sequences
        );

        // Also confirm non-checkpointing single-shot workers remain 100% compatible.
        let single_shot = setup
            .call(
                "render.sequence",
                json!({"session": "seq_agent", "output_dir": "/tmp/seq_ss", "frames": 4}),
            )
            .expect("non-checkpointing single-shot sequence");
        assert_eq!(single_shot["frames"], json!(4));

        handle.shutdown();
    }

    #[test]
    fn patched_engine_env_defaults_respect_ram_threshold_and_user_overrides() {
        const GIB: u64 = 1024 * 1024 * 1024;

        // 1) 8 GiB Apple Silicon Mac: enables all 5 defaults including HALF_FLOAT_TEXTURES.
        let env_8gb = compute_blender_default_env(8 * GIB, |_| false);
        assert_eq!(
            env_8gb,
            vec![
                ("BLENDER_ALBEDO_HEADLESS", "1"),
                ("CYCLES_ALBEDO_FAST_SYNC", "1"),
                ("CYCLES_ALBEDO_METAL_NOCOPY", "1"),
                ("CYCLES_ALBEDO_GPU_COMPRESSED_TEXTURES", "1"),
                ("CYCLES_ALBEDO_HALF_FLOAT_TEXTURES", "1"),
            ]
        );

        // 2) Exact 12 GiB boundary: still enables HALF_FLOAT_TEXTURES.
        let env_12gb = compute_blender_default_env(12 * GIB, |_| false);
        assert!(
            env_12gb
                .iter()
                .any(|(k, v)| *k == "CYCLES_ALBEDO_HALF_FLOAT_TEXTURES" && *v == "1")
        );

        // 3) 16+ GiB machine: preserves FP32 textures (does NOT set HALF_FLOAT_TEXTURES).
        let env_16gb = compute_blender_default_env(16 * GIB, |_| false);
        assert_eq!(
            env_16gb,
            vec![
                ("BLENDER_ALBEDO_HEADLESS", "1"),
                ("CYCLES_ALBEDO_FAST_SYNC", "1"),
                ("CYCLES_ALBEDO_METAL_NOCOPY", "1"),
                ("CYCLES_ALBEDO_GPU_COMPRESSED_TEXTURES", "1"),
            ]
        );

        // 4) Explicit caller env vars are NEVER overridden.
        let env_overrides = compute_blender_default_env(8 * GIB, |k| {
            matches!(
                k,
                "CYCLES_ALBEDO_HALF_FLOAT_TEXTURES" | "CYCLES_ALBEDO_METAL_NOCOPY"
            )
        });
        assert_eq!(
            env_overrides,
            vec![
                ("BLENDER_ALBEDO_HEADLESS", "1"),
                ("CYCLES_ALBEDO_FAST_SYNC", "1"),
                ("CYCLES_ALBEDO_GPU_COMPRESSED_TEXTURES", "1"),
            ]
        );
    }

    #[test]
    fn sequence_continuation_does_not_starve_competing_session_after_250ms() {
        // 1) Deterministic FairScheduler check: a requeued sequence continuation whose original
        //    `enqueued_at` is 500ms old MUST NOT beat competing sessions via 250ms aging
        //    promotion, while preserving its original `enqueued_at` for end-to-end telemetry.
        let shared = make_test_shared();
        let sched = FairScheduler::new(Arc::clone(&shared));

        let orig_enqueued = Instant::now() - Duration::from_millis(500);
        let cont_params = json!({"session": "seq_a", "frames": 6});
        let cont_job = DispatchJob {
            request: RpcRequest::new(10, METHOD_RENDER_SEQUENCE, cont_params.clone()),
            reply_tx: None,
            session_key: scheduler_session_key(METHOD_RENDER_SEQUENCE, &cont_params),
            priority: classify_priority(METHOD_RENDER_SEQUENCE),
            enqueued_at: orig_enqueued,
            sched_enqueued_at: orig_enqueued,
            mutation_guard: None,
            sequence_cont: None,
            bypass_memory_admission: false,
            retire_expected_gen: None,
            retire_wait_tx: None,
        };

        // Competing session B queues a Fast verify (10ms old) and competing session C queues
        // an aged Heavy render (300ms old — newer than seq_a's 500ms original enqueued_at,
        // yet older than seq_a's refreshed `sched_enqueued_at`).
        sched
            .enqueue(make_sched_job(
                20,
                "verify",
                "competing_fast",
                Duration::from_millis(10),
            ))
            .ok();
        sched
            .enqueue(make_sched_job(
                30,
                "render",
                "competing_aged_heavy",
                STARVATION_AGE_THRESHOLD + Duration::from_millis(50),
            ))
            .ok();
        assert!(
            sched.requeue_continuation(cont_job).is_ok(),
            "requeue continuation"
        );

        // Aged competing Heavy (300ms) and Fast verify (priority boost) must BOTH run before
        // seq_a's requeued continuation!
        let first = sched.dequeue().expect("first");
        let second = sched.dequeue().expect("second");
        let third = sched.dequeue().expect("third");
        assert_eq!(first.request.id, Some(RpcId::Number(30)));
        assert_eq!(second.request.id, Some(RpcId::Number(20)));
        assert_eq!(third.request.id, Some(RpcId::Number(10)));
        assert_eq!(
            third.enqueued_at, orig_enqueued,
            "original enqueued_at must be preserved for telemetry"
        );
        assert!(
            third.sched_enqueued_at > orig_enqueued,
            "requeued continuation must refresh sched_enqueued_at"
        );

        // 2) Live daemon check: a multi-chunk sequence running > 250ms MUST still yield to a
        //    competing session arriving after the 250ms aging threshold!
        let env = TestEnv::new("seqfair");
        let mut handle = ArbiterDaemon::start(env.config()).expect("start daemon");
        let sock = handle.client_socket().to_path_buf();

        let mut setup = UnixRpcClient::connect(&sock).expect("connect setup");
        setup
            .call("session.open", json!({"session": "seq_long"}))
            .expect("open seq_long");
        setup
            .call("session.open", json!({"session": "competing"}))
            .expect("open competing");

        // 5 frames at 100ms each (~500ms total), checkpointing every frame.
        let seq_sock = sock.clone();
        let seq_thread = thread::spawn(move || {
            let mut c = UnixRpcClient::connect(&seq_sock).expect("connect seq");
            c.set_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            c.call(
                "render.sequence",
                json!({
                    "session": "seq_long",
                    "output_dir": "/tmp/seq_fair",
                    "frames": 5,
                    "checkpoint_frames": 1,
                    "mock_chunked": true,
                    "frame_sleep_ms": 100.0
                }),
            )
            .expect("sequence completes")
        });

        // Wait past the 250ms starvation-aging threshold (while frames 3 and 4 remain) before
        // submitting a competing job on another session.
        thread::sleep(Duration::from_millis(275));
        let competing_res = setup
            .call("verify", json!({"session": "competing"}))
            .expect("competing verify succeeds");
        assert_eq!(competing_res["ok"], json!(true));

        let seq_res = seq_thread.join().expect("seq done");
        assert_eq!(seq_res["frame_count"], json!(5));

        let log_res = setup.call("test.log", json!({})).expect("test.log");
        let log: Vec<&str> = log_res["log"]
            .as_array()
            .expect("log array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let verify_idx = log
            .iter()
            .position(|entry| *entry == "verify:competing")
            .expect("competing verify logged");
        let last_frame_idx = log
            .iter()
            .position(|entry| *entry == "seq_f4:seq_long")
            .expect("seq_f4 logged");
        assert!(
            verify_idx < last_frame_idx,
            "competing session arrived after 250ms must not be starved until seq_f4; log={log:?}"
        );

        handle.shutdown();
    }

    #[test]
    fn cross_session_read_cache_invalidates_on_blend_open_and_scene_compress() {
        // 1) Unit check on `classify_mutation_scope` across all blend-path parameter aliases
        //    (including `reset: false`) and `scene.compress`.
        for key in ["blend_path", "blend", "file", "path", "filepath"] {
            assert_eq!(
                classify_mutation_scope(
                    METHOD_SESSION_OPEN,
                    &json!({"session": "s1", key: "/tmp/scene.blend", "reset": false})
                ),
                Some(MutationScope::AllSessions),
                "session.open with '{key}' and reset=false must invalidate all sessions"
            );
            assert_eq!(
                classify_mutation_scope(
                    "scene.open",
                    &json!({"session": "s1", key: "/tmp/scene.blend", "reset": false})
                ),
                Some(MutationScope::AllSessions),
                "scene.open with '{key}' and reset=false must invalidate all sessions"
            );
        }
        assert_eq!(
            classify_mutation_scope(METHOD_SCENE_COMPRESS, &json!({"session": "s1"})),
            Some(MutationScope::AllSessions),
            "scene.compress mutates shared datablocks and must invalidate all sessions"
        );
        assert_eq!(
            classify_mutation_scope(
                METHOD_SESSION_OPEN,
                &json!({"session": "s1", "reset": false})
            ),
            Some(MutationScope::Session(0, "s1".to_owned())),
            "blank session.open without blend path remains session-scoped"
        );

        // 2) Live daemon end-to-end verification across two sessions (`s1` and `s2`).
        let env = TestEnv::new("xinv");
        let mut handle = ArbiterDaemon::start(env.config()).expect("start daemon");
        let mut client = UnixRpcClient::connect(handle.client_socket()).expect("connect");

        // Populate read caches for BOTH `s1` and `s2`.
        let s1_ins = client
            .call("scene.inspect", json!({"session": "s1"}))
            .expect("s1 inspect 1");
        let s2_ins = client
            .call("scene.inspect", json!({"session": "s2"}))
            .expect("s2 inspect 1");
        let s2_skel = client
            .call("scene.skeleton", json!({"session": "s2"}))
            .expect("s2 skeleton 1");
        assert_eq!(s1_ins["worker_calls"], json!(1));
        assert_eq!(s2_ins["worker_calls"], json!(2));
        assert_eq!(s2_skel["worker_calls"], json!(1));

        // Single-session mutation on `s1` must NOT invalidate `s2`'s cache.
        client
            .call(
                "scene.apply_ir",
                json!({"session": "s1", "ops": [{"op": "set_transform", "object": "Cube"}]}),
            )
            .expect("s1 apply_ir");
        let s2_ins_still_cached = client
            .call("scene.inspect", json!({"session": "s2"}))
            .expect("s2 inspect still cached");
        assert_eq!(s2_ins_still_cached["worker_calls"], json!(2));

        // `session.open` on `s1` with a `.blend` path and `reset: false` MUST invalidate `s2`!
        client
            .call(
                "session.open",
                json!({"session": "s1", "blend_path": "/tmp/other.blend", "reset": false}),
            )
            .expect("s1 blend open");
        let s2_ins_after_blend = client
            .call("scene.inspect", json!({"session": "s2"}))
            .expect("s2 inspect after blend open");
        let s2_skel_after_blend = client
            .call("scene.skeleton", json!({"session": "s2"}))
            .expect("s2 skeleton after blend open");
        assert_eq!(
            s2_ins_after_blend["worker_calls"],
            json!(3),
            "s2 scene.inspect cache must be invalidated by s1 session.open(.blend, reset=false)"
        );
        assert_eq!(
            s2_skel_after_blend["worker_calls"],
            json!(2),
            "s2 scene.skeleton cache must be invalidated by s1 session.open(.blend, reset=false)"
        );

        // Confirm `s2` cache is warm again, then run `scene.compress` on `s1`.
        let s2_warm = client
            .call("scene.inspect", json!({"session": "s2"}))
            .expect("s2 warm inspect");
        assert_eq!(s2_warm["worker_calls"], json!(3));

        client
            .call("scene.compress", json!({"session": "s1"}))
            .expect("s1 scene.compress");
        let s2_ins_after_compress = client
            .call("scene.inspect", json!({"session": "s2"}))
            .expect("s2 inspect after compress");
        let s2_skel_after_compress = client
            .call("scene.skeleton", json!({"session": "s2"}))
            .expect("s2 skeleton after compress");
        assert_eq!(
            s2_ins_after_compress["worker_calls"],
            json!(4),
            "s2 scene.inspect cache must be invalidated by s1 scene.compress"
        );
        assert_eq!(
            s2_skel_after_compress["worker_calls"],
            json!(3),
            "s2 scene.skeleton cache must be invalidated by s1 scene.compress"
        );

        handle.shutdown();
    }

    #[test]
    fn render_sequence_rejects_frames_exceeding_max_cap() {
        assert_eq!(
            parse_requested_sequence_frames(&json!({"frames": 10_000})).expect("10000 valid"),
            10_000
        );
        assert!(parse_requested_sequence_frames(&json!({"frames": 10_001})).is_err());
        assert!(parse_requested_sequence_frames(&json!({"frames": 0})).is_err());

        let env = TestEnv::new("seqcap");
        let mut handle = ArbiterDaemon::start(env.config()).expect("start daemon");
        let mut client = UnixRpcClient::connect(handle.client_socket()).expect("connect");

        let over_cap = client
            .call(
                "render.sequence",
                json!({"session": "default", "output_dir": "/tmp/seq_cap", "frames": 10_001}),
            )
            .expect_err("frames=10001 must be rejected cleanly with INVALID_PARAMS");
        assert!(
            matches!(over_cap, ProtoError::Rpc(RpcError { code, .. }) if code == ERR_INVALID_PARAMS),
            "expected ERR_INVALID_PARAMS (-32602), got {over_cap:?}"
        );

        let zero_err = client
            .call(
                "render.sequence",
                json!({"session": "default", "output_dir": "/tmp/seq_cap", "frames": 0}),
            )
            .expect_err("frames=0 must be rejected with INVALID_PARAMS");
        assert!(
            matches!(zero_err, ProtoError::Rpc(RpcError { code, .. }) if code == ERR_INVALID_PARAMS),
            "expected ERR_INVALID_PARAMS (-32602), got {zero_err:?}"
        );

        handle.shutdown();
    }

    #[test]
    fn sequence_abort_and_stall_cleanup_accumulated_shm_files() {
        let env = TestEnv::new("seqshm");
        let mut handle = ArbiterDaemon::start(env.config()).expect("start daemon");
        let mut client = UnixRpcClient::connect(handle.client_socket()).expect("connect");

        // 1) Mid-sequence failure on chunk 2 after chunks 0 and 1 wrote SHM files ->
        //    both accumulated prior SHM files must be unlinked!
        let fail_shm_dir = env.dir.join("shm_fail");
        let fail_err = client
            .call(
                "render.sequence",
                json!({
                    "session": "default",
                    "output_dir": "/tmp/seq_fail",
                    "frames": 4,
                    "checkpoint_frames": 1,
                    "mock_chunked": true,
                    "frame_sleep_ms": 1.0,
                    "mock_shm_dir": fail_shm_dir.display().to_string(),
                    "mock_fail_at": 2
                }),
            )
            .expect_err("chunk 2 failure must abort sequence");
        assert!(matches!(fail_err, ProtoError::Rpc(_)));
        assert!(
            !fail_shm_dir.join("frame_0000.shm").exists(),
            "chunk 0 SHM file must be unlinked on mid-sequence abort"
        );
        assert!(
            !fail_shm_dir.join("frame_0001.shm").exists(),
            "chunk 1 SHM file must be unlinked on mid-sequence abort"
        );

        // 2) Stalled checkpoint (next_frame_idx fails to advance at frame 1) ->
        //    must abort cleanly with an error AND unlink chunk 0's accumulated SHM file!
        let stall_shm_dir = env.dir.join("shm_stall");
        let stall_err = client
            .call(
                "render.sequence",
                json!({
                    "session": "default",
                    "output_dir": "/tmp/seq_stall",
                    "frames": 4,
                    "checkpoint_frames": 1,
                    "mock_chunked": true,
                    "frame_sleep_ms": 1.0,
                    "mock_shm_dir": stall_shm_dir.display().to_string(),
                    "mock_stall_at": 1
                }),
            )
            .expect_err("stalled checkpoint must abort cleanly");
        assert!(
            matches!(stall_err, ProtoError::Rpc(RpcError { code, .. }) if code == ERR_INTERNAL),
            "expected ERR_INTERNAL on stalled checkpoint, got {stall_err:?}"
        );
        assert!(
            !stall_shm_dir.join("frame_0000.shm").exists(),
            "chunk 0 SHM file must be unlinked on checkpoint stall"
        );

        // 3) Successful multi-chunk sequence preserves its SHM files for the caller!
        let ok_shm_dir = env.dir.join("shm_ok");
        let ok_res = client
            .call(
                "render.sequence",
                json!({
                    "session": "default",
                    "output_dir": "/tmp/seq_ok",
                    "frames": 3,
                    "checkpoint_frames": 1,
                    "mock_chunked": true,
                    "frame_sleep_ms": 1.0,
                    "mock_shm_dir": ok_shm_dir.display().to_string()
                }),
            )
            .expect("successful sequence");
        assert_eq!(ok_res["start_frame_idx"], json!(0));
        assert_eq!(ok_res["completed"], json!(true));
        assert_eq!(ok_res["checkpoint"], json!(false));
        assert_eq!(ok_res["frames_done"], ok_res["total_frames"]);
        assert_eq!(ok_res["total_frames"], json!(3));
        for idx in 0..3 {
            assert!(
                ok_shm_dir.join(format!("frame_{idx:04}.shm")).exists(),
                "successful sequence must preserve frame_{idx:04}.shm for caller"
            );
        }

        handle.shutdown();
    }

    #[test]
    fn bounded_worker_pool_validates_max_workers_bounds() {
        let env0 = TestEnv::new("pool0");
        let mut cfg0 = env0.config();
        cfg0.max_workers = 0;
        assert!(ArbiterDaemon::start(cfg0).is_err());

        let env9 = TestEnv::new("pool9");
        let mut cfg9 = env9.config();
        cfg9.max_workers = MAX_WORKERS_LIMIT + 1;
        assert!(ArbiterDaemon::start(cfg9).is_err());
    }

    #[test]
    fn bounded_worker_pool_isolates_private_projects_and_shares_matching_project_id() {
        let env = TestEnv::new("pooliso");
        let mut cfg = env.config();
        cfg.max_workers = 3;
        let mut handle = ArbiterDaemon::start(cfg).expect("start pool daemon");
        let sock = handle.client_socket().to_path_buf();

        let mut c = UnixRpcClient::connect(&sock).expect("connect");

        // Initial pool starts lazily with only the shared worker (worker 0).
        let init_status: ArbiterStatus = c
            .call_typed("arbiter.status", &json!({"skip_worker_health": true}))
            .expect("init status");
        assert_eq!(init_status.worker_pool.active_workers, 1);
        assert_eq!(init_status.worker_pool.max_workers, 3);

        // 1) Shared session stays on worker 0.
        let s_shared = c
            .call(
                "session.open",
                json!({"session": "shared_a", "isolation": "shared"}),
            )
            .expect("open shared_a");
        let pid0 = s_shared["worker_pid"].as_u64().expect("pid0");

        // 2) Two sessions with the same project_id share ONE warm private worker (worker 1).
        let p_a1 = c
            .call(
                "session.open",
                json!({"session": "alpha_1", "isolation": "private", "project_id": "alpha"}),
            )
            .expect("open alpha_1");
        let pid1 = p_a1["worker_pid"].as_u64().expect("pid1");
        assert_ne!(pid1, pid0, "private project must use a separate worker PID");

        let p_a2 = c
            .call(
                "session.open",
                json!({"session": "alpha_2", "project_id": "alpha"}),
            )
            .expect("open alpha_2");
        assert_eq!(
            p_a2["worker_pid"].as_u64(),
            Some(pid1),
            "sessions sharing project_id must share the warm private worker"
        );

        // 3) Independent private session gets worker 2.
        let p_b = c
            .call(
                "session.open",
                json!({"session": "beta", "isolation": "private"}),
            )
            .expect("open beta");
        let pid2 = p_b["worker_pid"].as_u64().expect("pid2");
        assert_ne!(pid2, pid0);
        assert_ne!(pid2, pid1);

        let full_status: ArbiterStatus = c
            .call_typed("arbiter.status", &json!({"skip_worker_health": true}))
            .expect("full status");
        assert_eq!(full_status.worker_pool.active_workers, 3);
        assert_eq!(full_status.worker_pool.max_workers, 3);
        assert_eq!(
            full_status.worker_pool.total_workers_phys_footprint_bytes,
            full_status.memory.worker_phys_footprint_bytes
        );
        assert!(full_status.worker_pool.total_workers_phys_footprint_bytes > 0);

        // 4) Cross-worker read-cache isolation: opening a .blend file on private worker alpha
        //    must NOT invalidate shared_a's read cache on worker 0.
        let sh_ins1 = c
            .call("scene.inspect", json!({"session": "shared_a"}))
            .expect("shared_a inspect 1");
        assert_eq!(sh_ins1["worker_calls"], json!(1));
        c.call(
            "session.open",
            json!({"session": "alpha_1", "isolation": "private", "project_id": "alpha", "blend_path": "/tmp/alpha.blend"}),
        )
        .expect("alpha_1 blend open");
        let sh_ins2 = c
            .call("scene.inspect", json!({"session": "shared_a"}))
            .expect("shared_a inspect 2 still cached");
        assert_eq!(sh_ins2["worker_calls"], json!(1));

        // 5) Prove true parallel execution across private workers 1 & 2, AND verify saturation
        //    rejection when requesting a 4th explicit private worker while all private workers are busy.
        let s1 = sock.clone();
        let s2 = sock.clone();
        let t_start = Instant::now();
        let t1 = thread::spawn(move || {
            let mut c1 = UnixRpcClient::connect(&s1).expect("c1");
            c1.call(
                "render",
                json!({"session": "alpha_1", "output_path": "a.png", "sleep_ms": 140.0}),
            )
            .expect("alpha render")
        });
        let t2 = thread::spawn(move || {
            let mut c2 = UnixRpcClient::connect(&s2).expect("c2");
            c2.call(
                "render",
                json!({"session": "beta", "output_path": "b.png", "sleep_ms": 140.0}),
            )
            .expect("beta render")
        });

        thread::sleep(Duration::from_millis(30));
        let sat_err = c
            .call(
                "session.open",
                json!({"session": "gamma", "isolation": "private"}),
            )
            .expect_err("4th private worker must fail while workers 1 and 2 are busy");
        match sat_err {
            ProtoError::Rpc(RpcError {
                code,
                data: Some(data),
                ..
            }) => {
                assert_eq!(code, albedo_proto::ERR_WORKER_UNAVAILABLE);
                assert_eq!(data["reason"], json!("worker_pool_saturated"));
                assert_eq!(data["active_workers"], json!(3));
                assert_eq!(data["max_workers"], json!(3));
            }
            other => panic!("expected worker_pool_saturated error, got {other:?}"),
        }

        let _ = t1.join().expect("t1 done");
        let _ = t2.join().expect("t2 done");
        let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        assert!(
            elapsed_ms < 260.0,
            "two 140ms renders on separate private workers should overlap (<260ms), took {elapsed_ms:.1}ms"
        );

        // 6) Once idle, opening gamma checkpoints and evicts the coldest idle private worker.
        let p_g = c
            .call(
                "session.open",
                json!({"session": "gamma", "isolation": "private"}),
            )
            .expect("gamma evicts coldest idle private worker");
        let pid3 = p_g["worker_pid"].as_u64().expect("pid3");
        assert_ne!(pid3, pid0);

        let after_evict: ArbiterStatus = c
            .call_typed("arbiter.status", &json!({"skip_worker_health": true}))
            .expect("after evict status");
        assert_eq!(after_evict.worker_pool.active_workers, 3);
        assert!(after_evict.evictions_triggered >= 1);
        assert!(
            after_evict.store_commits >= 1,
            "evicted private worker must be checkpointed into AlbedoStore before termination"
        );

        handle.shutdown();
    }

    #[test]
    fn unified_pool_memory_budget_evicts_coldest_idle_private_worker_and_rejects_hard_limit() {
        // Measure footprint of a 2-worker pool.
        let probe_env = TestEnv::new("pmem0");
        let mut probe_cfg = probe_env.config();
        probe_cfg.max_workers = 2;
        let mut probe_handle = ArbiterDaemon::start(probe_cfg).expect("start probe");
        let mut probe_client =
            UnixRpcClient::connect(probe_handle.client_socket()).expect("connect probe");
        probe_client
            .call(
                "session.open",
                json!({"session": "priv_cold", "isolation": "private"}),
            )
            .expect("open priv_cold");
        let probe_status: ArbiterStatus = probe_client
            .call_typed("albedo.status", &json!({"skip_worker_health": true}))
            .expect("probe status");
        assert_eq!(probe_status.worker_pool.active_workers, 2);
        let two_worker_bytes = probe_status.memory.total_phys_footprint_bytes;
        probe_handle.shutdown();

        // Set total RAM ceiling so daemon + 2 workers + 32 MiB render sits around ~63% (between 55% soft and 72% hard).
        let soft_env = TestEnv::new("pmems");
        let mut soft_cfg = soft_env.config();
        soft_cfg.max_workers = 2;
        let render_est = 32 * 1024 * 1024u64;
        soft_cfg.override_total_ram_bytes =
            Some(((two_worker_bytes.saturating_add(render_est)) as f64 / 0.63) as u64);
        let mut soft_handle = ArbiterDaemon::start(soft_cfg).expect("start soft pool");
        let mut c = UnixRpcClient::connect(soft_handle.client_socket()).expect("connect soft");

        c.call(
            "session.open",
            json!({"session": "priv_cold", "isolation": "private"}),
        )
        .expect("open priv_cold");
        let before: ArbiterStatus = c
            .call_typed("albedo.status", &json!({"skip_worker_health": true}))
            .expect("before status");
        assert_eq!(before.worker_pool.active_workers, 2);

        // Heavy render on shared worker 0 must checkpoint & evict idle private worker 1.
        c.call(
            "render",
            json!({"session": "default", "output_path": "ok.png", "res": [320, 240]}),
        )
        .expect("render admitted after evicting coldest idle private worker");

        let after: ArbiterStatus = c
            .call_typed("albedo.status", &json!({"skip_worker_health": true}))
            .expect("after status");
        assert_eq!(
            after.worker_pool.active_workers, 1,
            "coldest idle private worker must be evicted on soft watermark"
        );
        assert!(after.evictions_triggered >= 1);
        assert!(after.store_commits >= 1);
        soft_handle.shutdown();

        // Hard watermark test across pool rejects with structured reason fields.
        let hard_env = TestEnv::new("pmemh");
        let mut hard_cfg = hard_env.config();
        hard_cfg.max_workers = 2;
        hard_cfg.override_total_ram_bytes = Some(two_worker_bytes / 2);
        let mut hard_handle = ArbiterDaemon::start(hard_cfg).expect("start hard pool");
        let mut hc = UnixRpcClient::connect(hard_handle.client_socket()).expect("connect hard");
        let hard_err = hc
            .call(
                "render",
                json!({"session": "default", "output_path": "blocked.png", "res": [960, 720]}),
            )
            .expect_err("hard watermark must reject");
        match hard_err {
            ProtoError::Rpc(RpcError {
                code,
                data: Some(data),
                ..
            }) => {
                assert_eq!(code, ERR_MEMORY_BUDGET);
                assert_eq!(data["reason"], json!("hard_watermark_exceeded"));
                assert_eq!(data["deferred"], json!(true));
                assert_eq!(data["max_workers"], json!(2));
                assert_eq!(data["active_workers"], json!(1));
            }
            other => panic!("expected structured ERR_MEMORY_BUDGET, got {other:?}"),
        }
        hard_handle.shutdown();
    }

    #[test]
    fn eight_client_fair_scheduling_keeps_edit_p95_under_100ms_and_reports_fairness_ratio() {
        let env = TestEnv::new("fair8");
        let mut cfg = env.config();
        cfg.max_workers = 1;
        let mut handle = ArbiterDaemon::start(cfg).expect("start fair8 daemon");
        let sock = handle.client_socket().to_path_buf();

        let mut threads = Vec::new();
        // 4 heavy render clients (20ms each) + 4 interactive edit clients (1ms each).
        for idx in 0..4usize {
            let s = sock.clone();
            threads.push(thread::spawn(move || {
                let mut c = UnixRpcClient::connect(&s).expect("connect heavy");
                c.set_timeout(Some(Duration::from_secs(10)))
                    .expect("timeout");
                let sess = format!("heavy_{idx}");
                for i in 0..4usize {
                    c.call(
                        "render",
                        json!({
                            "session": sess,
                            "output_path": format!("h_{idx}_{i}.png"),
                            "sleep_ms": 20.0
                        }),
                    )
                    .expect("heavy render succeeds");
                }
            }));
        }
        for idx in 0..4usize {
            let s = sock.clone();
            threads.push(thread::spawn(move || {
                let mut c = UnixRpcClient::connect(&s).expect("connect edit");
                c.set_timeout(Some(Duration::from_secs(10)))
                    .expect("timeout");
                let sess = format!("edit_{idx}");
                let mut latencies = Vec::new();
                for _ in 0..5usize {
                    let t0 = Instant::now();
                    c.call(
                        "scene.apply_ir",
                        json!({
                            "session": sess,
                            "ops": [{"op": "set_transform", "object": "Cube"}],
                            "sleep_ms": 1.0
                        }),
                    )
                    .expect("interactive edit succeeds");
                    latencies.push(t0.elapsed().as_secs_f64() * 1000.0);
                    thread::sleep(Duration::from_millis(5));
                }
                assert_eq!(latencies.len(), 5);
            }));
        }

        for t in threads {
            t.join().expect("client thread completed cleanly");
        }

        let mut admin = UnixRpcClient::connect(&sock).expect("connect admin");
        let status: ArbiterStatus = admin
            .call_typed("arbiter.status", &json!({}))
            .expect("status");

        assert_eq!(status.sessions_stats.len(), 8);
        assert!(status.fairness_ratio >= 1.0);
        for idx in 0..4usize {
            let h = status
                .sessions_stats
                .get(&format!("heavy_{idx}"))
                .expect("heavy stats");
            assert_eq!(h.requests, 4);
            assert!(h.total_exec_ms > 0.0);
            assert!(h.fairness_ratio >= 1.0);

            let e = status
                .sessions_stats
                .get(&format!("edit_{idx}"))
                .expect("edit stats");
            assert_eq!(e.requests, 5);
            assert!(e.total_exec_ms > 0.0);
            assert!(
                e.edit_p95_ms < 100.0,
                "edit_{idx} p95 latency must stay < 100ms under 8-client load, got {:.2}ms",
                e.edit_p95_ms
            );
            assert!(e.max_wait_ms >= 0.0);
            assert!(e.fairness_ratio >= 1.0);
        }

        handle.shutdown();
    }

    #[test]
    fn eviction_checkpoints_each_session_blend_restores_unsaved_edits_and_aborts_on_export_failure()
    {
        let env = TestEnv::new("evictcp");
        let mut cfg = env.config();
        cfg.max_workers = 2;
        let mut handle = ArbiterDaemon::start(cfg).expect("start daemon");
        let mut c = UnixRpcClient::connect(handle.client_socket()).expect("connect");

        // Open TWO distinct sessions on private worker 1 sharing project_id "alpha",
        // and apply unique unsaved edits to each.
        let open_a1 = c
            .call(
                "session.open",
                json!({"session": "alpha_1", "isolation": "private", "project_id": "alpha"}),
            )
            .expect("open alpha_1");
        let pid1 = open_a1["worker_pid"].as_u64().expect("pid1");
        let open_a2 = c
            .call(
                "session.open",
                json!({"session": "alpha_2", "project_id": "alpha"}),
            )
            .expect("open alpha_2");
        assert_eq!(open_a2["worker_pid"].as_u64(), Some(pid1));

        c.call(
            "scene.apply_ir",
            json!({"session": "alpha_1", "ops": [{"op": "move", "tag": "edit_alpha_1"}]}),
        )
        .expect("apply edit to alpha_1");
        c.call(
            "scene.apply_ir",
            json!({"session": "alpha_2", "ops": [{"op": "move", "tag": "edit_alpha_2"}]}),
        )
        .expect("apply edit to alpha_2");

        // 1) Inject export failure on alpha_2: eviction of worker 1 MUST ABORT without
        //    terminating worker 1 or dropping unsaved edits.
        c.call(
            "test.fail_export",
            json!({"session": "alpha_2", "fail": true}),
        )
        .expect("arm fail_export");

        let abort_err = c
            .call(
                "session.open",
                json!({"session": "beta", "isolation": "private"}),
            )
            .expect_err("beta must fail when worker 1 checkpoint export fails");
        assert!(matches!(
            abort_err,
            ProtoError::Rpc(RpcError {
                code: albedo_proto::ERR_WORKER_UNAVAILABLE,
                ..
            })
        ));

        let checkpoints_dir = env.store_dir.join("checkpoints");
        assert!(
            !checkpoints_dir.join("1_alpha_1.blend").exists(),
            "aborted eviction must clean up partial checkpoint files"
        );
        let a1_after_abort = c
            .call(
                "scene.inspect",
                json!({"session": "alpha_1", "bypass_cache": true}),
            )
            .expect("alpha_1 still live on worker 1 after aborted eviction");
        assert_eq!(a1_after_abort["worker_pid"].as_u64(), Some(pid1));
        assert_eq!(
            a1_after_abort["edits"],
            json!([{"op": "move", "tag": "edit_alpha_1"}])
        );
        let a2_after_abort = c
            .call(
                "scene.inspect",
                json!({"session": "alpha_2", "bypass_cache": true}),
            )
            .expect("alpha_2 still live on worker 1 after aborted eviction");
        assert_eq!(a2_after_abort["worker_pid"].as_u64(), Some(pid1));
        assert_eq!(
            a2_after_abort["edits"],
            json!([{"op": "move", "tag": "edit_alpha_2"}])
        );

        // 2) Clear export failure and open beta: worker 1 exports EACH session to its own
        //    durable `<store_dir>/checkpoints/<worker_id>_<sanitized_session>.blend`.
        c.call(
            "test.fail_export",
            json!({"session": "alpha_2", "fail": false}),
        )
        .expect("disarm fail_export");

        let open_beta = c
            .call(
                "session.open",
                json!({"session": "beta", "isolation": "private"}),
            )
            .expect("beta evicts worker 1 cleanly once checkpoint exports succeed");
        let pid_beta = open_beta["worker_pid"].as_u64().expect("pid_beta");
        assert_ne!(pid_beta, pid1);

        let cp_a1 = checkpoints_dir.join("1_alpha_1.blend");
        let cp_a2 = checkpoints_dir.join("1_alpha_2.blend");
        assert!(cp_a1.is_file(), "alpha_1 checkpoint .blend must exist");
        assert!(cp_a2.is_file(), "alpha_2 checkpoint .blend must exist");

        // 3) Wake up alpha_1 and alpha_2 transparently: each MUST restore from its OWN
        //    checkpoint `.blend` with its own unsaved edits preserved.
        let restored_a1 = c
            .call("scene.inspect", json!({"session": "alpha_1"}))
            .expect("alpha_1 restores transparently from its own checkpoint");
        let pid_restored = restored_a1["worker_pid"].as_u64().expect("pid_restored");
        assert_ne!(pid_restored, pid1);
        assert_eq!(
            restored_a1["edits"],
            json!([{"op": "move", "tag": "edit_alpha_1"}])
        );
        assert!(
            restored_a1["blend_path"]
                .as_str()
                .is_some_and(|p| p.ends_with("1_alpha_1.blend")),
            "alpha_1 must restore from 1_alpha_1.blend, got {:?}",
            restored_a1["blend_path"]
        );
        assert!(
            !cp_a1.exists(),
            "temporary checkpoint 1_alpha_1.blend must be removed after restore"
        );

        let restored_a2 = c
            .call("scene.inspect", json!({"session": "alpha_2"}))
            .expect("alpha_2 restores transparently from its own checkpoint");
        assert_eq!(restored_a2["worker_pid"].as_u64(), Some(pid_restored));
        assert_eq!(
            restored_a2["edits"],
            json!([{"op": "move", "tag": "edit_alpha_2"}])
        );
        assert!(
            restored_a2["blend_path"]
                .as_str()
                .is_some_and(|p| p.ends_with("1_alpha_2.blend")),
            "alpha_2 must restore from 1_alpha_2.blend, got {:?}",
            restored_a2["blend_path"]
        );
        assert!(
            !cp_a2.exists(),
            "temporary checkpoint 1_alpha_2.blend must be removed after restore"
        );

        // 4) If a suspended session's checkpoint file is missing on wake-up, restore MUST fail
        //    clearly instead of silently dispatching on a blank scene.
        let _ = c
            .call("scene.inspect", json!({"session": "beta"}))
            .expect("waking beta suspends alpha worker");
        let mut removed_any = false;
        if let Ok(entries) = fs::read_dir(&checkpoints_dir) {
            for entry in entries.flatten() {
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.ends_with("_alpha_1.blend"))
                {
                    let _ = fs::remove_file(entry.path());
                    removed_any = true;
                }
            }
        }
        assert!(
            removed_any,
            "expected alpha_1 checkpoint file before delete"
        );

        let restore_err = c
            .call("scene.inspect", json!({"session": "alpha_1"}))
            .expect_err("missing checkpoint must fail restore clearly");
        match restore_err {
            ProtoError::Rpc(RpcError { code, message, .. }) => {
                assert_eq!(code, albedo_proto::ERR_WORKER_UNAVAILABLE);
                assert!(
                    message.contains("alpha_1") && message.contains("checkpoint"),
                    "restore failure message should explain missing checkpoint: {message}"
                );
            }
            other => panic!("expected ERR_WORKER_UNAVAILABLE on restore failure, got {other:?}"),
        }

        handle.shutdown();
    }

    #[test]
    fn transactional_session_migration_preserves_ownership_on_failure_and_retires_old_worker() {
        let env = TestEnv::new("txmig");
        let mut cfg = env.config();
        cfg.max_workers = 2;
        let mut handle = ArbiterDaemon::start(cfg).expect("start daemon");
        let mut c = UnixRpcClient::connect(handle.client_socket()).expect("connect");

        // 1) Open session `proj_s` on shared Worker 0 and mutate its scene.
        let open_shared = c
            .call(
                "session.open",
                json!({"session": "proj_s", "isolation": "shared"}),
            )
            .expect("open proj_s on worker 0");
        let pid0 = open_shared["worker_pid"].as_u64().expect("pid0");
        c.call(
            "scene.apply_ir",
            json!({"session": "proj_s", "ops": [{"op": "tag", "project": "project_a"}]}),
        )
        .expect("apply project_a edit");

        // 2) Attempt a failing migration to private worker 1: existing ownership on Worker 0
        //    MUST remain completely untouched.
        let fail_mig = c
            .call(
                "session.open",
                json!({
                    "session": "proj_s",
                    "isolation": "private",
                    "project_id": "proj_b",
                    "mock_fail": true,
                    "mock_fail_msg": "simulated bad blend"
                }),
            )
            .expect_err("failing migration must return RPC error");
        assert!(matches!(fail_mig, ProtoError::Rpc(_)));

        let ins_after_fail = c
            .call(
                "scene.inspect",
                json!({"session": "proj_s", "bypass_cache": true}),
            )
            .expect("proj_s remains owned by Worker 0 after failed migration");
        assert_eq!(ins_after_fail["worker_pid"].as_u64(), Some(pid0));
        assert_eq!(
            ins_after_fail["edits"],
            json!([{"op": "tag", "project": "project_a"}])
        );

        // 3) Succeed migration onto private worker 1: ownership atomically moves AND Worker 0's
        //    stale scene is closed via `session.close` so it can never resurface via health sync.
        let open_priv = c
            .call(
                "session.open",
                json!({
                    "session": "proj_s",
                    "isolation": "private",
                    "project_id": "proj_b"
                }),
            )
            .expect("successful migration to private worker");
        let pid1 = open_priv["worker_pid"].as_u64().expect("pid1");
        assert_ne!(pid1, pid0);

        let ins_migrated = c
            .call(
                "scene.inspect",
                json!({"session": "proj_s", "bypass_cache": true}),
            )
            .expect("proj_s routes to private worker 1");
        assert_eq!(ins_migrated["worker_pid"].as_u64(), Some(pid1));
        assert_eq!(ins_migrated["edits"], json!([]));

        // Trigger full `arbiter.status` (queries Worker 0 `health` + `sync_worker_sessions`).
        let status: ArbiterStatus = c
            .call_typed("arbiter.status", &json!({}))
            .expect("arbiter status");
        let worker0_sessions: Vec<&str> = status
            .worker_health
            .as_ref()
            .and_then(|h| h["sessions"].as_array())
            .expect("worker 0 health sessions")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(
            !worker0_sessions.contains(&"proj_s"),
            "Worker 0 must have retired stale 'proj_s' via session.close; worker0_sessions={worker0_sessions:?}"
        );

        // Confirm `proj_s` is still owned by private worker 1 after health sync.
        let ins_post_sync = c
            .call(
                "scene.inspect",
                json!({"session": "proj_s", "bypass_cache": true}),
            )
            .expect("proj_s still on worker 1 after health sync");
        assert_eq!(ins_post_sync["worker_pid"].as_u64(), Some(pid1));

        handle.shutdown();
    }

    #[test]
    fn concurrent_private_opens_respect_max_workers_dedup_same_project_and_release_failed_slot() {
        // Part A: 4 concurrent distinct private opens with slow startup on `max_workers = 2`
        //         MUST reserve `SlotState::Starting` atomically and never exceed `max_workers`.
        let env_distinct = TestEnv::new("concd");
        let mut cfg_d = env_distinct.config();
        cfg_d.max_workers = 2;
        cfg_d.worker_command = WorkerCommand::Custom {
            program: PathBuf::from("python3"),
            args: vec![
                env_distinct.script_path.display().to_string(),
                "--startup-delay-ms".to_owned(),
                "150".to_owned(),
            ],
        };
        let mut handle_d = ArbiterDaemon::start(cfg_d).expect("start distinct daemon");
        let sock_d = handle_d.client_socket().to_path_buf();

        let barrier_d = Arc::new(std::sync::Barrier::new(4));
        let mut threads_d = Vec::new();
        for idx in 0..4usize {
            let s = sock_d.clone();
            let b = Arc::clone(&barrier_d);
            threads_d.push(thread::spawn(move || {
                let mut client = UnixRpcClient::connect(&s).expect("connect");
                client
                    .set_timeout(Some(Duration::from_secs(10)))
                    .expect("timeout");
                b.wait();
                client.call(
                    "session.open",
                    json!({"session": format!("uniq_{idx}"), "isolation": "private"}),
                )
            }));
        }

        let mut ok_count = 0usize;
        let mut saturated_count = 0usize;
        for t in threads_d {
            match t.join().expect("thread finished") {
                Ok(_) => ok_count += 1,
                Err(ProtoError::Rpc(RpcError {
                    code,
                    data: Some(data),
                    ..
                })) if code == albedo_proto::ERR_WORKER_UNAVAILABLE
                    && data["reason"] == json!("worker_pool_saturated") =>
                {
                    saturated_count += 1;
                }
                Err(other) => panic!("unexpected error on concurrent open: {other:?}"),
            }
        }
        assert_eq!(
            ok_count, 1,
            "only 1 private slot available for max_workers=2"
        );
        assert_eq!(
            saturated_count, 3,
            "other 3 concurrent opens must see pool saturated"
        );
        assert!(
            handle_d.worker_pids().len() <= 2,
            "active worker PIDs must never exceed max_workers=2"
        );
        let mut admin_d = UnixRpcClient::connect(&sock_d).expect("admin");
        let st_d: ArbiterStatus = admin_d
            .call_typed("arbiter.status", &json!({"skip_worker_health": true}))
            .expect("status");
        assert_eq!(st_d.worker_pool.active_workers, 2);
        handle_d.shutdown();

        // Part B: 4 concurrent opens for the SAME `project_id` MUST coalesce onto ONE
        //         starting private worker instead of spawning duplicate workers.
        let env_same = TestEnv::new("concs");
        let mut cfg_s = env_same.config();
        cfg_s.max_workers = 2;
        cfg_s.worker_command = WorkerCommand::Custom {
            program: PathBuf::from("python3"),
            args: vec![
                env_same.script_path.display().to_string(),
                "--startup-delay-ms".to_owned(),
                "150".to_owned(),
            ],
        };
        let mut handle_s = ArbiterDaemon::start(cfg_s).expect("start same-project daemon");
        let sock_s = handle_s.client_socket().to_path_buf();
        let pid0_s = handle_s.worker_pid().expect("worker 0 pid") as u64;

        let barrier_s = Arc::new(std::sync::Barrier::new(4));
        let mut threads_s = Vec::new();
        for idx in 0..4usize {
            let s = sock_s.clone();
            let b = Arc::clone(&barrier_s);
            threads_s.push(thread::spawn(move || {
                let mut client = UnixRpcClient::connect(&s).expect("connect");
                client
                    .set_timeout(Some(Duration::from_secs(10)))
                    .expect("timeout");
                b.wait();
                client
                    .call(
                        "session.open",
                        json!({
                            "session": format!("dup_{idx}"),
                            "isolation": "private",
                            "project_id": "shared_proj"
                        }),
                    )
                    .expect("duplicate concurrent project_id open must succeed")
            }));
        }

        let mut pids = BTreeSet::new();
        for t in threads_s {
            let res = t.join().expect("thread finished");
            let pid = res["worker_pid"].as_u64().expect("worker_pid");
            assert_ne!(pid, pid0_s);
            pids.insert(pid);
        }
        assert_eq!(
            pids.len(),
            1,
            "all 4 concurrent opens for same project_id must share 1 private worker, got {pids:?}"
        );
        let mut admin_s = UnixRpcClient::connect(&sock_s).expect("admin");
        let st_s: ArbiterStatus = admin_s
            .call_typed("arbiter.status", &json!({"skip_worker_health": true}))
            .expect("status");
        assert_eq!(st_s.worker_pool.active_workers, 2);
        handle_s.shutdown();

        // Part C: Failed spawn/handshake MUST release the reserved `SlotState::Starting` slot.
        let env_fail = TestEnv::new("concf");
        let fail_marker = env_fail.dir.join("fail_once.marker");
        let mut cfg_f = env_fail.config();
        cfg_f.max_workers = 2;
        cfg_f.worker_command = WorkerCommand::Custom {
            program: PathBuf::from("python3"),
            args: vec![
                env_fail.script_path.display().to_string(),
                "--fail-once-marker".to_owned(),
                fail_marker.display().to_string(),
            ],
        };
        let mut handle_f = ArbiterDaemon::start(cfg_f).expect("start fail-once daemon");
        let mut cf = UnixRpcClient::connect(handle_f.client_socket()).expect("connect");

        // Arm the marker AFTER Worker 0 is already running so only the private spawn fails once.
        fs::write(&fail_marker, b"fail").expect("write fail marker");
        let spawn_err = cf
            .call(
                "session.open",
                json!({"session": "fail_priv", "isolation": "private"}),
            )
            .expect_err("first private worker spawn must fail");
        assert!(matches!(
            spawn_err,
            ProtoError::Rpc(RpcError {
                code: albedo_proto::ERR_WORKER_UNAVAILABLE,
                ..
            })
        ));

        let st_after_fail: ArbiterStatus = cf
            .call_typed("arbiter.status", &json!({"skip_worker_health": true}))
            .expect("status after failed spawn");
        assert_eq!(
            st_after_fail.worker_pool.active_workers, 1,
            "failed Starting slot must be removed and not leaked"
        );

        // Next private open succeeds into the freed slot.
        let ok_priv = cf
            .call(
                "session.open",
                json!({"session": "ok_priv", "isolation": "private"}),
            )
            .expect("subsequent private open succeeds after slot release");
        assert!(ok_priv["worker_pid"].as_u64().is_some());
        handle_f.shutdown();
    }

    #[test]
    fn parallel_memory_admission_reserves_in_flight_bytes_and_releases_on_drop() {
        const GIB: u64 = 1024 * 1024 * 1024;

        // Part A: Deterministic tracker + RAII Drop verification (normal drop & panic unwind).
        let guard = MemoryGuard::with_total_ram_bytes(MemoryPolicy::default(), 8 * GIB)
            .expect("valid 8 GiB guard");
        let tracker = Arc::new(MemoryReservationTracker::new());
        let base_footprint = 4 * GIB;
        let job_extra = GIB;

        // First job: 4 GiB + 0 + 1 GiB = 5 GiB (< 5.76 GiB hard limit) -> admitted & reserved.
        let (dec1, res1, guard1) = tracker.try_admit(&guard, base_footprint, job_extra, true);
        assert!(matches!(dec1, AdmissionDecision::AllowWithEvict { .. }));
        assert_eq!(res1, 0);
        let guard1 = guard1.expect("first job reserved");
        assert_eq!(tracker.current_reserved_bytes(), job_extra);

        // Second parallel job sees `4 GiB + 1 GiB reserved + 1 GiB extra = 6 GiB >= 5.76 GiB` -> Reject.
        let (dec2, res2, guard2) = tracker.try_admit(&guard, base_footprint, job_extra, true);
        assert!(matches!(dec2, AdmissionDecision::Reject { .. }));
        assert_eq!(res2, job_extra);
        assert!(guard2.is_none());
        assert_eq!(tracker.current_reserved_bytes(), job_extra);

        // Panic while holding guard1 MUST still unwind and release `in_flight_reserved_bytes`.
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _held = guard1;
            panic!("simulated worker panic");
        }));
        assert!(panic_res.is_err());
        assert_eq!(
            tracker.current_reserved_bytes(),
            0,
            "RAII guard must release in_flight_reserved_bytes on panic"
        );

        // After release, the second job is now cleanly admitted and releases on normal drop.
        let (_dec3, res3, guard3) = tracker.try_admit(&guard, base_footprint, job_extra, true);
        assert_eq!(res3, 0);
        assert!(guard3.is_some());
        assert_eq!(tracker.current_reserved_bytes(), job_extra);
        drop(guard3);
        assert_eq!(tracker.current_reserved_bytes(), 0);

        // Part B: End-to-end 2-worker parallel heavy render admission test.
        let probe_env = TestEnv::new("parmp");
        let mut probe_cfg = probe_env.config();
        probe_cfg.max_workers = 2;
        let mut probe_handle = ArbiterDaemon::start(probe_cfg).expect("start probe");
        let mut probe_client =
            UnixRpcClient::connect(probe_handle.client_socket()).expect("connect probe");
        probe_client
            .call(
                "session.open",
                json!({"session": "priv_p", "isolation": "private"}),
            )
            .expect("open priv_p");
        let probe_status: ArbiterStatus = probe_client
            .call_typed("albedo.status", &json!({"skip_worker_health": true}))
            .expect("probe status");
        let two_worker_bytes = probe_status.memory.total_phys_footprint_bytes;
        probe_handle.shutdown();

        let render_params = json!({"res": [1920, 1440]});
        let render_est = estimate_request_extra_bytes(METHOD_RENDER, &render_params);
        // Set total RAM so 1 render sits at ~52% (< 55% soft, < 72% hard) while
        // 2 simultaneous renders cross the 72% hard watermark via `in_flight_reserved_bytes`.
        let synthetic_total_ram =
            (((two_worker_bytes.saturating_add(render_est)) as f64) / 0.52) as u64;

        let env = TestEnv::new("parm");
        let mut cfg = env.config();
        cfg.max_workers = 2;
        cfg.override_total_ram_bytes = Some(synthetic_total_ram);
        let mut handle = ArbiterDaemon::start(cfg).expect("start parallel mem daemon");
        let sock = handle.client_socket().to_path_buf();

        let mut c = UnixRpcClient::connect(&sock).expect("connect");
        c.call(
            "session.open",
            json!({"session": "priv_p", "isolation": "private"}),
        )
        .expect("open priv_p");

        // Occupy Worker 0 with a 220ms 2K render reserving `render_est`.
        let sock_w0 = sock.clone();
        let w0_thread = thread::spawn(move || {
            let mut c0 = UnixRpcClient::connect(&sock_w0).expect("connect w0");
            c0.call(
                "render",
                json!({
                    "session": "default",
                    "output_path": "w0.png",
                    "res": [1920, 1440],
                    "sleep_ms": 220.0
                }),
            )
            .expect("worker 0 render must succeed")
        });

        thread::sleep(Duration::from_millis(45));

        // While Worker 0's render is in flight, a simultaneous 2K render on Worker 1 MUST be
        // rejected because `pool_footprint + in_flight_reserved_bytes + render_est >= 72%`.
        let par_err = c
            .call(
                "render",
                json!({
                    "session": "priv_p",
                    "output_path": "w1.png",
                    "res": [1920, 1440],
                    "sleep_ms": 10.0
                }),
            )
            .expect_err(
                "parallel 2nd heavy render must be rejected to prevent RAM oversubscription",
            );
        match par_err {
            ProtoError::Rpc(RpcError {
                code,
                data: Some(data),
                ..
            }) => {
                assert_eq!(code, ERR_MEMORY_BUDGET);
                assert!(
                    data["in_flight_reserved_bytes"].as_u64().unwrap_or(0) >= render_est,
                    "error payload must reflect Worker 0's in_flight_reserved_bytes, got {data:?}"
                );
            }
            other => panic!("expected ERR_MEMORY_BUDGET with reservation data, got {other:?}"),
        }

        let _ = w0_thread.join().expect("w0 thread finished");

        // Once Worker 0 completes, its RAII guard releases `in_flight_reserved_bytes` and
        // Worker 1's render is immediately admitted.
        let retry_ok = c
            .call(
                "render",
                json!({
                    "session": "priv_p",
                    "output_path": "w1_ok.png",
                    "res": [1920, 1440],
                    "sleep_ms": 10.0
                }),
            )
            .expect("render on worker 1 must succeed once worker 0 releases reservation");
        assert_eq!(retry_ok["output_path"], json!("w1_ok.png"));

        handle.shutdown();
    }

    #[test]
    fn hardening_eviction_enqueue_stale_retire_noreset_and_close_restore() {
        // 1) FairScheduler rejects normal enqueue while evicting, while allowing eviction RPCs.
        let shared = make_test_shared();
        let sched = FairScheduler::new(Arc::clone(&shared));
        sched.set_evicting(true);
        assert!(
            sched
                .enqueue(make_sched_job(1, "scene.apply_ir", "s1", Duration::ZERO))
                .is_err(),
            "normal enqueue must be blocked while scheduler is evicting"
        );
        assert!(
            sched
                .enqueue_eviction(make_sched_job(
                    2,
                    "export",
                    CONTROL_SESSION_KEY,
                    Duration::ZERO
                ))
                .is_ok(),
            "eviction checkpoint export must remain allowed while evicting"
        );
        assert_eq!(
            sched.dequeue().expect("export job").request.method,
            "export"
        );
        sched.set_evicting(false);
        assert!(
            sched
                .enqueue(make_sched_job(3, "scene.apply_ir", "s1", Duration::ZERO))
                .is_ok()
        );

        // 2) Live edit arriving while slot is `Evicting` must wait/restore and never be lost.
        let env = TestEnv::new("hrd1");
        let mut cfg = env.config();
        cfg.max_workers = 2;
        let mut handle = ArbiterDaemon::start(cfg).expect("start daemon");
        let mut c = UnixRpcClient::connect(handle.client_socket()).expect("connect");

        let open_ev = c
            .call(
                "session.open",
                json!({"session": "s_evict", "isolation": "private"}),
            )
            .expect("open s_evict");
        let pid_ev1 = open_ev["worker_pid"].as_u64().expect("pid_ev1");
        c.call(
            "scene.apply_ir",
            json!({"session": "s_evict", "ops": [{"op": "move", "tag": "before_evict"}]}),
        )
        .expect("apply before_evict");
        c.call(
            "test.fail_export",
            json!({"session": "s_evict", "fail": false, "delay_ms": 150.0}),
        )
        .expect("arm slow export");

        let pool_ev = Arc::clone(&handle.pool);
        let evict_thread = thread::spawn(move || pool_ev.evict_coldest_idle_private_worker(None));

        let wait_start = Instant::now();
        while wait_start.elapsed() < Duration::from_secs(2) {
            let is_evicting = handle
                .pool
                .inner
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .slots
                .values()
                .any(|s| !s.is_shared && s.state == SlotState::Evicting);
            if is_evicting {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        let edit_during = c
            .call(
                "scene.apply_ir",
                json!({"session": "s_evict", "ops": [{"op": "move", "tag": "during_evict"}]}),
            )
            .expect("edit during eviction must wait and execute on restored worker");
        assert!(evict_thread.join().expect("eviction finished"));
        assert_ne!(
            edit_during["worker_pid"].as_u64(),
            Some(pid_ev1),
            "edit must not execute on the dying worker after checkpoint export"
        );
        let ins_ev = c
            .call(
                "scene.inspect",
                json!({"session": "s_evict", "bypass_cache": true}),
            )
            .expect("inspect s_evict");
        assert_eq!(
            ins_ev["edits"],
            json!([
                {"op": "move", "tag": "before_evict"},
                {"op": "move", "tag": "during_evict"}
            ])
        );

        // 3) `session.open(reset=false)` on a suspended session must restore its checkpoint
        //    first (preserving unsaved edits) and remove the temporary checkpoint `.blend`.
        assert!(handle.pool.evict_coldest_idle_private_worker(None));
        let cp_dir = env.store_dir.join("checkpoints");
        let cp_before: Vec<PathBuf> = fs::read_dir(&cp_dir)
            .expect("read checkpoints dir")
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with("_s_evict.blend"))
            })
            .collect();
        assert_eq!(
            cp_before.len(),
            1,
            "expected exactly one checkpoint file for suspended s_evict"
        );

        c.call(
            "session.open",
            json!({"session": "s_evict", "reset": false}),
        )
        .expect("session.open(reset=false) restores suspended session");
        assert!(
            !cp_before[0].exists(),
            "temporary checkpoint .blend must be deleted after reset=false restore"
        );
        let ins_noreset = c
            .call(
                "scene.inspect",
                json!({"session": "s_evict", "bypass_cache": true}),
            )
            .expect("inspect s_evict after reset=false");
        assert_eq!(
            ins_noreset["edits"],
            json!([
                {"op": "move", "tag": "before_evict"},
                {"op": "move", "tag": "during_evict"}
            ]),
            "session.open(reset=false) on suspended session must preserve restored edits"
        );

        // 4) Stale retirement A->B->A race: a retirement job carrying an older `expected_gen`
        //    must be skipped on Worker A once `bounce` has bounced back onto Worker A.
        let open_a1 = c
            .call(
                "session.open",
                json!({"session": "bounce", "isolation": "shared"}),
            )
            .expect("open bounce on A (worker 0)");
        let pid_a = open_a1["worker_pid"].as_u64().expect("pid_a");
        let open_b = c
            .call(
                "session.open",
                json!({"session": "bounce", "isolation": "private", "project_id": "pb"}),
            )
            .expect("migrate bounce A->B");
        assert_ne!(open_b["worker_pid"].as_u64(), Some(pid_a));
        let gen_ab = handle
            .pool
            .inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .session_gen
            .get("bounce")
            .copied()
            .expect("bounce session_gen after A->B");

        c.call(
            "session.open",
            json!({"session": "bounce", "isolation": "shared"}),
        )
        .expect("bounce B->A");
        c.call(
            "scene.apply_ir",
            json!({"session": "bounce", "ops": [{"op": "tag", "v": "reopened_on_a"}]}),
        )
        .expect("edit reopened bounce on A");

        assert!(
            !handle
                .pool
                .should_execute_internal_retire(0, "bounce", gen_ab),
            "stale generation from A->B must not retire reopened bounce on A"
        );
        let sched_a = handle.pool.slot_scheduler(0).expect("worker 0 scheduler");
        let (ret_tx, ret_rx) = mpsc::sync_channel(1);
        let now = Instant::now();
        sched_a
            .enqueue(DispatchJob {
                request: RpcRequest::new(0, METHOD_SESSION_CLOSE, json!({"session": "bounce"})),
                reply_tx: Some(ret_tx),
                session_key: CONTROL_SESSION_KEY.to_owned(),
                priority: PriorityClass::Control,
                enqueued_at: now,
                sched_enqueued_at: now,
                mutation_guard: None,
                sequence_cont: None,
                bypass_memory_admission: true,
                retire_expected_gen: Some(gen_ab),
                retire_wait_tx: None,
            })
            .unwrap_or_else(|_| panic!("enqueue stale retirement on A"));
        let ret_resp = ret_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("stale retirement reply");
        assert_eq!(
            ret_resp.result.as_ref().and_then(|v| v.get("skipped")),
            Some(&json!(true))
        );
        let ins_bounce = c
            .call(
                "scene.inspect",
                json!({"session": "bounce", "bypass_cache": true}),
            )
            .expect("bounce remains live on A after skipped stale retirement");
        assert_eq!(ins_bounce["worker_pid"].as_u64(), Some(pid_a));
        assert_eq!(
            ins_bounce["edits"],
            json!([{"op": "tag", "v": "reopened_on_a"}])
        );
        handle.shutdown();

        // 5) `session.close` arriving while `session` is in `restoring_sessions` waits on `cv`
        //    until restoration completes and closes the restored session cleanly (no resurrection).
        let env_cr = TestEnv::new("hrd2");
        let mut cfg_cr = env_cr.config();
        cfg_cr.max_workers = 2;
        cfg_cr.worker_command = WorkerCommand::Custom {
            program: PathBuf::from("python3"),
            args: vec![
                env_cr.script_path.display().to_string(),
                "--startup-delay-ms".to_owned(),
                "150".to_owned(),
            ],
        };
        let mut handle_cr = ArbiterDaemon::start(cfg_cr).expect("start slow-restore daemon");
        let sock_cr = handle_cr.client_socket().to_path_buf();
        let mut c_cr = UnixRpcClient::connect(&sock_cr).expect("connect cr");

        c_cr.call(
            "session.open",
            json!({"session": "s_close", "isolation": "private"}),
        )
        .expect("open s_close");
        c_cr.call(
            "scene.apply_ir",
            json!({"session": "s_close", "ops": [{"op": "tag", "v": "saved"}]}),
        )
        .expect("edit s_close");
        assert!(handle_cr.pool.evict_coldest_idle_private_worker(None));

        let sock_restore = sock_cr.clone();
        let restore_thread = thread::spawn(move || {
            let mut cr = UnixRpcClient::connect(&sock_restore).expect("connect restore");
            cr.set_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            cr.call("scene.inspect", json!({"session": "s_close"}))
        });

        let wait_r = Instant::now();
        while wait_r.elapsed() < Duration::from_secs(2) {
            let restoring = handle_cr
                .pool
                .inner
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .restoring_sessions
                .contains("s_close");
            if restoring {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        let close_res = c_cr
            .call("session.close", json!({"session": "s_close"}))
            .expect("session.close while restoring must wait and close restored session");
        assert_eq!(close_res["closed"], json!(true));
        assert!(
            close_res.get("was_suspended").is_none(),
            "close during restore must wait and close the live restored session, got {close_res:?}"
        );
        let _ = restore_thread.join().expect("restore thread joined");

        let st_cr: ArbiterStatus = c_cr
            .call_typed("arbiter.status", &json!({"skip_worker_health": true}))
            .expect("status after close");
        assert!(
            !st_cr.active_sessions.contains(&"s_close".to_owned()),
            "closed session must not be resurrected by in-flight restore; active={:?}",
            st_cr.active_sessions
        );
        handle_cr.shutdown();
    }

    #[test]
    fn all_five_read_only_methods_hit_cache_during_blocking_render_and_invalidate_on_edit() {
        // 1) Verify classification invariants across pure reads, read-only renders, and mutations.
        for method in [
            METHOD_SCENE_SKELETON,
            METHOD_SCENE_INSPECT,
            METHOD_SCENE_IMPACT,
            METHOD_SCENE_MEMORY_AUDIT,
            METHOD_VERIFY,
        ] {
            assert!(
                is_read_cacheable_method(method),
                "{method} must be cacheable in ReadOnlyCache"
            );
            assert_eq!(
                classify_mutation_scope(method, &json!({"session": "jozi_shared"})),
                None,
                "{method} must never be classified as mutating"
            );
        }
        for render_method in [
            METHOD_RENDER,
            METHOD_RENDER_LOOKDEV,
            METHOD_RENDER_TURBO,
            METHOD_RENDER_ROI,
            "render.roi",
            METHOD_RENDER_SEQUENCE,
            METHOD_RENDER_RELIGHT_BATCH,
        ] {
            assert_eq!(
                classify_mutation_scope(
                    render_method,
                    &json!({"session": "jozi_shared", "engine": "CYCLES", "output_path": "a.png"})
                ),
                None,
                "read-only {render_method} must not increment pending mutation counters"
            );
        }
        for mut_method in [
            METHOD_SCENE_APPLY_IR,
            METHOD_SESSION_OPEN,
            "scene.open",
            METHOD_BRANCH_CHECKOUT,
            METHOD_SCENE_COMPRESS,
            METHOD_SOLVE_CONSTRAINTS,
            "solve.constraints",
            METHOD_SOLVE_DIFFERENTIABLE,
            METHOD_SOLVE_LIGHTING,
            "solve.lighting",
            METHOD_AGENT_OPTIMIZE_UNTIL,
            METHOD_RENDER_RESIDUAL_EDIT,
        ] {
            assert!(
                classify_mutation_scope(mut_method, &json!({"session": "jozi_shared"})).is_some(),
                "mutating {mut_method} must increment pending mutations and invalidate cache"
            );
        }

        // 2) Live daemon test: warm all 5 read-only methods on `jozi_shared`, then start a
        //    blocking 400ms Cycles render on that EXACT session and confirm all 5 return from
        //    `ReadOnlyCache` in < 20ms without waiting on the worker.
        let env = TestEnv::new("ro5");
        let mut handle = ArbiterDaemon::start(env.config()).expect("start daemon");
        let sock = handle.client_socket().to_path_buf();
        let mut client = UnixRpcClient::connect(&sock).expect("connect");

        client
            .call("session.open", json!({"session": "jozi_shared"}))
            .expect("open jozi_shared");

        let read_calls = [
            (
                METHOD_SCENE_SKELETON,
                json!({"session": "jozi_shared", "max_objects": 32}),
            ),
            (
                METHOD_SCENE_INSPECT,
                json!({"session": "jozi_shared", "include_materials": true}),
            ),
            (
                METHOD_SCENE_IMPACT,
                json!({"session": "jozi_shared", "object": "Tower"}),
            ),
            (METHOD_SCENE_MEMORY_AUDIT, json!({"session": "jozi_shared"})),
            (
                METHOD_VERIFY,
                json!({"session": "jozi_shared", "ground_z": 0.0}),
            ),
        ];

        // Cold misses populate ReadOnlyCache.
        for (method, params) in &read_calls {
            let res = client
                .call(method, params.clone())
                .unwrap_or_else(|e| panic!("cold {method} failed: {e}"));
            assert_eq!(res["worker_calls"], json!(1), "cold {method} call count");
        }

        // Launch a 400ms blocking Cycles render on `jozi_shared`.
        let render_sock = sock.clone();
        let render_thread = thread::spawn(move || {
            let mut rc = UnixRpcClient::connect(&render_sock).expect("connect render");
            rc.set_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            rc.call(
                METHOD_RENDER,
                json!({
                    "session": "jozi_shared",
                    "engine": "CYCLES",
                    "output_path": "jozi.png",
                    "delay_ms": 400.0
                }),
            )
            .expect("blocking render succeeds")
        });

        // Wait deterministically until Worker 0 is actively executing the heavy render.
        let wait_heavy = Instant::now();
        while wait_heavy.elapsed() < Duration::from_secs(2) {
            let heavy = handle
                .pool
                .inner
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .slots
                .get(&0)
                .map(|s| s.heavy_in_flight.load(Ordering::Acquire))
                .unwrap_or(0);
            if heavy > 0 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            handle
                .pool
                .inner
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .slots
                .get(&0)
                .map(|s| s.heavy_in_flight.load(Ordering::Acquire)),
            Some(1),
            "Worker 0 must report heavy_in_flight == 1 while render is executing"
        );

        // All 5 pure read queries on `jozi_shared` MUST hit ReadOnlyCache in < 20ms!
        for (method, params) in &read_calls {
            let t0 = Instant::now();
            let cached = client
                .call(method, params.clone())
                .unwrap_or_else(|e| panic!("cached {method} failed: {e}"));
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(
                cached["worker_calls"],
                json!(1),
                "{method} must serve from ReadOnlyCache during in-flight render"
            );
            assert!(
                elapsed_ms < 20.0,
                "{method} cache hit during 400ms render must complete in < 20ms, took {elapsed_ms:.2}ms"
            );
        }

        let _ = render_thread.join().expect("render thread finished");
        assert_eq!(
            handle
                .pool
                .inner
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .slots
                .get(&0)
                .map(|s| s.heavy_in_flight.load(Ordering::Acquire)),
            Some(0),
            "heavy_in_flight RAII guard must release back to 0 on render completion"
        );

        // Mutate `jozi_shared` via `scene.apply_ir` -> all 5 read caches MUST invalidate!
        client
            .call(
                METHOD_SCENE_APPLY_IR,
                json!({
                    "session": "jozi_shared",
                    "ops": [{"op": "set_transform", "object": "Tower"}]
                }),
            )
            .expect("apply_ir succeeds");

        for (method, params) in &read_calls {
            let fresh = client
                .call(method, params.clone())
                .unwrap_or_else(|e| panic!("post-edit {method} failed: {e}"));
            assert_eq!(
                fresh["worker_calls"],
                json!(2),
                "{method} must invalidate immediately after scene.apply_ir"
            );
        }

        handle.shutdown();
    }

    #[test]
    fn fair_inspection_shares_only_identical_reads_on_one_revision() {
        let a = json!({"session":"city","agent_id":"a","include_materials":false});
        let b = json!({"session":"city","agent_id":"b","include_materials":false});
        let answer = json!({"scene_revision":12,"objects":[]});
        for enabled in [false, true] {
            let cache = Arc::new(ReadOnlyCache::new(enabled));
            let read = |params: &Value| {
                cache.lookup_at_current_rev(0, "city", METHOD_SCENE_INSPECT, params)
            };
            cache.insert_if_revision_matches(
                0,
                "city",
                0,
                METHOD_SCENE_INSPECT,
                &a,
                answer.clone(),
            );
            assert_eq!(read(&a), Some(answer.clone()));
            assert_eq!(read(&b), enabled.then(|| answer.clone()));
            assert!(read(&json!({"agent_id":"b","include_materials":true})).is_none());
            assert!(
                cache
                    .lookup_if_clean(1, "city", METHOD_SCENE_INSPECT, &b)
                    .is_none()
            );
            assert!(
                cache
                    .lookup_if_clean(0, "other", METHOD_SCENE_INSPECT, &b)
                    .is_none()
            );

            let mut scoped_a = a.clone();
            let mut scoped_b = b.clone();
            scoped_a["policy"] = json!("private");
            scoped_b["policy"] = json!("private");
            cache.insert_if_revision_matches(
                0,
                "city",
                0,
                METHOD_SCENE_INSPECT,
                &scoped_a,
                answer.clone(),
            );
            assert!(read(&scoped_b).is_none());
            cache.insert_if_revision_matches(0, "city", 0, METHOD_VERIFY, &a, answer.clone());
            assert!(
                cache
                    .lookup_at_current_rev(0, "city", METHOD_VERIFY, &b)
                    .is_none()
            );

            let mutation = cache.begin_mutation(MutationScope::Session(0, "city".to_owned()));
            assert!(read(&a).is_none());
            cache.insert_if_revision_matches(
                0,
                "city",
                0,
                METHOD_SCENE_INSPECT,
                &a,
                answer.clone(),
            );
            // An inspect already ahead of the edit may be shared. New arrivals
            // cannot pass the mutation via the connection-thread cache.
            assert!(
                cache
                    .lookup_if_clean(0, "city", METHOD_SCENE_INSPECT, &b)
                    .is_none()
            );
            mutation.complete(true);
            cache.insert_if_revision_matches(
                0,
                "city",
                0,
                METHOD_SCENE_INSPECT,
                &a,
                answer.clone(),
            );
            assert!(read(&a).is_none());
            assert!(read(&b).is_none());
        }
    }

    #[test]
    fn controls_are_private_scoped_terminal_and_cleaned() {
        use std::os::unix::fs::{FileExt, PermissionsExt};
        let jobs = preemption::Jobs::default();
        let params =
            json!({"session":"city","agent_id":"editor","job_id":"shot","yield_every_samples":2});
        let mut req = RpcRequest::new(1, METHOD_RENDER, params.clone());
        let registration = jobs.register(&mut req).unwrap().unwrap();
        let path = PathBuf::from(req.params["_yield_control"].as_str().unwrap());
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(fs::read(&path).unwrap(), b"R               ");
        assert!(jobs.register(&mut req).is_err());
        assert!(
            jobs.register(&mut RpcRequest::new(2, METHOD_RENDER, params.clone()))
                .is_err()
        );
        assert!(
            jobs.command(
                "render.cancel",
                &json!({"session":"city","agent_id":"stranger","job_id":"shot"})
            )
            .is_err()
        );
        let paused = jobs.command("render.pause", &params).unwrap();
        assert_eq!(paused["state"], "pending");
        assert_eq!(paused["command"], "P");
        fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .write_all_at(b"P00000002", 1)
            .unwrap();
        let progress = jobs.command("render.progress", &params).unwrap();
        assert_eq!(progress["samples_completed"], 2);
        assert_eq!(progress["state"], "paused");
        assert_eq!(
            jobs.command("render.resume", &params).unwrap()["command"],
            "R"
        );
        assert_eq!(
            jobs.command("render.cancel", &params).unwrap()["command"],
            "C"
        );
        assert!(jobs.command("render.resume", &params).is_err());
        drop(registration);
        assert!(!path.exists());
        assert!(jobs.command("render.progress", &params).is_err());
        for invalid in [
            json!(0),
            json!(-1),
            json!(1.5),
            json!(true),
            json!(16_777_217),
        ] {
            let mut req = RpcRequest::new(1, METHOD_RENDER, params.clone());
            req.params["yield_every_samples"] = invalid;
            assert!(jobs.register(&mut req).is_err());
        }
    }

    #[test]
    fn gpu_credits_serialize_workers_without_blocking_edits_and_rotate_sixteen_clients() {
        let mut shared = make_test_shared();
        Arc::get_mut(&mut shared).unwrap().fair_gpu = true;
        let a = FairScheduler::new(shared.clone());
        let b = FairScheduler::new(shared.clone());
        for i in 0..16 {
            let mut job = make_sched_job(i, METHOD_RENDER, &format!("session{i}"), Duration::ZERO);
            job.request.params["agent_id"] = json!(format!("a{i}"));
            a.enqueue(job).ok().unwrap();
        }
        b.enqueue(make_sched_job(20, METHOD_RENDER, "extra", Duration::ZERO))
            .ok()
            .unwrap();
        b.enqueue(make_sched_job(
            21,
            METHOD_SCENE_APPLY_IR,
            "edit",
            Duration::ZERO,
        ))
        .ok()
        .unwrap();
        let pop = |scheduler: &FairScheduler, worker| {
            preemption::pop(
                &mut scheduler.state.lock().unwrap(),
                &shared,
                worker,
                Instant::now(),
            )
        };
        let (_, held) = pop(&a, 0).unwrap();
        assert!(held.is_some());
        let (edit, charge) = pop(&b, 1).unwrap();
        assert!(charge.is_none());
        assert_eq!(edit.request.method, METHOD_SCENE_APPLY_IR);
        assert!(pop(&b, 1).is_none());
        assert!(pop(&a, 0).is_none());
        drop(held);
        assert!(pop(&a, 0).is_none());
        drop(pop(&b, 1).unwrap());
        for _ in 1..16 {
            drop(pop(&a, 0).unwrap());
        }
        let snapshot = shared.ledger.lock().unwrap().snapshot();
        assert!(snapshot["active_client"].is_null());
        for i in 0..16 {
            let credit = &snapshot["clients"][format!("agent:a{i}")];
            assert_eq!(credit["dispatches"], 1);
            assert_eq!(credit["reserved_bytes"], 0);
            assert!(credit["charged_bytes"].as_u64().unwrap() > 0);
        }
        let mut charged = make_sched_job(30, METHOD_RENDER, "first", Duration::ZERO);
        charged.request.params["agent_id"] = json!("a0");
        a.enqueue(charged).ok().unwrap();
        a.enqueue(make_sched_job(31, METHOD_RENDER, "fresh", Duration::ZERO))
            .ok()
            .unwrap();
        assert_eq!(pop(&a, 0).unwrap().0.request.id, Some(RpcId::Number(31)));
    }

    #[test]
    fn snapshot_render_holds_revision_while_same_session_accepts_sixteen_edits() {
        let env = TestEnv::new("snapshot");
        let mut cfg = env.config();
        cfg.max_workers = 2;
        let mut handle = ArbiterDaemon::start_with_policy(cfg, true).unwrap();
        let sock = handle.client_socket().to_path_buf();
        let mut client = UnixRpcClient::connect(&sock).unwrap();
        client.set_timeout(Some(Duration::from_secs(10))).unwrap();
        let open = client
            .call(METHOD_SESSION_OPEN, json!({"session":"city"}))
            .unwrap();
        client
            .call(
                METHOD_SCENE_APPLY_IR,
                json!({"session":"city","ops":[{"name":"base"}]}),
            )
            .unwrap();
        let barrier = env.dir.join("snapshot");
        let gate = barrier.clone();
        let render_socket = sock.clone();
        let render = thread::spawn(move || {
            let mut rc = UnixRpcClient::connect(render_socket).unwrap();
            rc.set_timeout(Some(Duration::from_secs(12))).unwrap();
            rc.call(
                METHOD_RENDER,
                json!({
                    "session":"city","agent_id":"final","job_id":"frame",
                    "yield_every_samples":2,"isolate_render":true,
                    "test_barrier":gate,"output_path":"frame.png"
                }),
            )
            .unwrap()
        });
        wait_for_barrier(&barrier);
        let credits = client.call("arbiter.credits", json!({})).unwrap();
        assert_eq!(credits["active_client"], "agent:final");
        let mut edits = vec![];
        for idx in 0..16 {
            let socket = sock.clone();
            edits.push(thread::spawn(move || {
                let mut ec=UnixRpcClient::connect(socket).unwrap();
                ec.set_timeout(Some(Duration::from_secs(6))).unwrap();
                ec.call(METHOD_SCENE_APPLY_IR,json!({
                    "session":"city","agent_id":format!("editor{idx}"),"ops":[{"name":format!("object{idx}")}]
                })).unwrap()
            }));
        }
        for edit in edits {
            let response = edit.join().unwrap();
            assert_eq!(response["worker_pid"], open["worker_pid"]);
            assert_eq!(response["applied"], 1);
        }
        let inspect = client
            .call(
                METHOD_SCENE_INSPECT,
                json!({"session":"city","bypass_cache":true}),
            )
            .unwrap();
        assert_eq!(inspect["edits"].as_array().unwrap().len(), 17);
        assert!(!render.is_finished());
        fs::write(barrier.with_extension("release"), []).unwrap();
        let result = render.join().unwrap();
        assert_eq!(result["snapshot_edits"], json!([{"name":"base"}]));
        assert_eq!(result["isolate_render"], true);
        assert_ne!(result["worker_pid"], open["worker_pid"]);
        assert_eq!(handle.worker_pids().len(), 1);
        assert_eq!(handle.pool.memory_reservations.current_reserved_bytes(), 0);
        let ledger = client.call("arbiter.credits", json!({})).unwrap();
        assert_eq!(ledger["clients"]["agent:final"]["dispatches"], 1);
        assert!(ledger["active_client"].is_null());
        drop(client);
        handle.shutdown();
    }

    fn wait_for_barrier(barrier: &Path) {
        let ready = barrier.with_extension("ready");
        let deadline = Instant::now() + Duration::from_secs(6);
        while !ready.exists() {
            assert!(Instant::now() < deadline, "worker never reached barrier");
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn busy_worker_blend_open_spills_onto_worker_1_and_respects_idle_and_memory_headroom() {
        // Part A: `--max-workers 2` with ample RAM headroom.
        let env = TestEnv::new("spill");
        let mut cfg = env.config();
        cfg.max_workers = 2;
        let mut handle = ArbiterDaemon::start(cfg).expect("start spillover daemon");
        let sock = handle.client_socket().to_path_buf();
        let mut client = UnixRpcClient::connect(&sock).expect("connect");

        let blend_a = env.dir.join("blend_a.blend");
        fs::write(&blend_a, b"mock-blend-a").expect("write mock blend_a");
        let blend_a_str = blend_a.display().to_string();

        // 1) First open on `blend_a.blend` claims Worker 0 (only 1 worker active).
        let open1 = client
            .call(
                METHOD_SESSION_OPEN,
                json!({"session": "jozi_shared", "blend_path": blend_a_str}),
            )
            .expect("open jozi_shared");
        let pid0 = open1["worker_pid"].as_u64().expect("pid0");

        // 2) Second open on `blend_a.blend` while Worker 0 is IDLE reuses Worker 0 (zero extra worker).
        let open_idle = client
            .call(
                METHOD_SESSION_OPEN,
                json!({"session": "jozi_idle_2", "blend_path": blend_a_str}),
            )
            .expect("open jozi_idle_2 while idle");
        assert_eq!(
            open_idle["worker_pid"].as_u64(),
            Some(pid0),
            "idle Worker 0 must be reused without spawning a spillover worker"
        );
        let st_idle: ArbiterStatus = client
            .call_typed("arbiter.status", &json!({"skip_worker_health": true}))
            .expect("status idle");
        assert_eq!(st_idle.worker_pool.active_workers, 1);

        // Hold Worker 0 until Worker 1 has completed its opens and edit.
        let barrier = env.dir.join("spill");
        let gate = barrier.clone();
        let render_sock = sock.clone();
        let render_thread = thread::spawn(move || {
            let mut rc = UnixRpcClient::connect(&render_sock).expect("connect render");
            rc.set_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            rc.call(
                METHOD_RENDER,
                json!({
                    "session": "jozi_shared",
                    "engine": "CYCLES",
                    "output_path": "jozi_spill.png",
                    "test_barrier": gate
                }),
            )
            .expect("worker 0 blocking render succeeds")
        });
        wait_for_barrier(&barrier);

        let open_spill = client
            .call(
                METHOD_SESSION_OPEN,
                json!({"session": "jozi_branch_2", "blend_path": blend_a_str}),
            )
            .expect("spillover session.open succeeds");
        let pid1 = open_spill["worker_pid"].as_u64().expect("pid1");
        assert_ne!(
            pid1, pid0,
            "busy Worker 0 must spill jozi_branch_2 onto Worker 1"
        );
        // 5) Another concurrent `session.open` (`jozi_cam_4`) and interactive edit on
        //    `jozi_branch_2` while Worker 0 is STILL rendering reuse idle spillover Worker 1!
        let open_cam4 = client
            .call(
                METHOD_SESSION_OPEN,
                json!({"session": "jozi_cam_4", "blend_path": blend_a_str}),
            )
            .expect("jozi_cam_4 reuses warm spillover Worker 1");
        assert_eq!(
            open_cam4["worker_pid"].as_u64(),
            Some(pid1),
            "jozi_cam_4 should route onto idle warm spillover Worker 1"
        );
        let edit_b2 = client
            .call(
                METHOD_SCENE_APPLY_IR,
                json!({
                    "session": "jozi_branch_2",
                    "ops": [{"op": "set_transform", "object": "Tower"}]
                }),
            )
            .expect("edit on spillover worker succeeds in parallel");
        assert_eq!(edit_b2["worker_pid"].as_u64(), Some(pid1));

        let st_spilled: ArbiterStatus = client
            .call_typed("arbiter.status", &json!({"skip_worker_health": true}))
            .expect("status spilled");
        assert_eq!(st_spilled.worker_pool.active_workers, 2);

        assert!(!render_thread.is_finished());
        fs::write(barrier.with_extension("release"), []).expect("release render");
        let render_res = render_thread.join().expect("render thread done");
        assert_eq!(render_res["worker_pid"].as_u64(), Some(pid0));
        handle.shutdown();

        // Part B: Memory headroom gate (`< soft_watermark_pct - 10%`, i.e., `< 45%`):
        // When pool memory usage is already >= 45%, busy Worker 0 must NOT spawn a spillover
        // worker (preventing soft-watermark eviction thrash on 8 GB Macs).
        let probe_env = TestEnv::new("spillm0");
        let mut probe_handle = ArbiterDaemon::start(probe_env.config()).expect("start probe");
        let mut probe_c =
            UnixRpcClient::connect(probe_handle.client_socket()).expect("connect probe");
        let probe_st: ArbiterStatus = probe_c
            .call_typed("arbiter.status", &json!({"skip_worker_health": true}))
            .expect("probe status");
        let single_worker_bytes = probe_st.memory.total_phys_footprint_bytes;
        probe_handle.shutdown();

        let tight_env = TestEnv::new("spillmt");
        let mut tight_cfg = tight_env.config();
        tight_cfg.max_workers = 2;
        // Choose synthetic RAM so baseline + 32 MiB render reservation sits at ~48% (>= 45% gate, < 55% soft).
        let render_est = 32 * 1024 * 1024u64;
        tight_cfg.override_total_ram_bytes =
            Some((((single_worker_bytes.saturating_add(render_est)) as f64) / 0.48) as u64);
        let mut tight_handle = ArbiterDaemon::start(tight_cfg).expect("start tight daemon");
        let tight_sock = tight_handle.client_socket().to_path_buf();
        let mut tc = UnixRpcClient::connect(&tight_sock).expect("connect tight");

        let tight_blend = tight_env.dir.join("blend_tight.blend");
        fs::write(&tight_blend, b"mock-blend-tight").expect("write tight blend");
        let tight_blend_str = tight_blend.display().to_string();

        let t_open1 = tc
            .call(
                METHOD_SESSION_OPEN,
                json!({"session": "tight_1", "blend_path": tight_blend_str}),
            )
            .expect("open tight_1");
        let tight_pid0 = t_open1["worker_pid"].as_u64().expect("tight_pid0");

        let tight_barrier = tight_env.dir.join("tight");
        let gate = tight_barrier.clone();
        let tight_rsock = tight_sock.clone();
        let tight_rthread = thread::spawn(move || {
            let mut rc = UnixRpcClient::connect(&tight_rsock).expect("connect tight render");
            rc.set_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            rc.call(
                METHOD_RENDER,
                json!({
                    "session": "tight_1",
                    "engine": "CYCLES",
                    "res": [320, 240],
                    "output_path": "tight.png",
                    "test_barrier": gate
                }),
            )
            .expect("tight render succeeds")
        });
        wait_for_barrier(&tight_barrier);
        let opener = thread::spawn(move || {
            let mut client = UnixRpcClient::connect(&tight_sock).expect("connect tight open");
            client.set_timeout(Some(Duration::from_secs(10))).unwrap();
            client.call(
                METHOD_SESSION_OPEN,
                json!({"session": "tight_2", "blend_path": tight_blend_str}),
            )
        });
        // Confirm that the open is queued on the busy source worker. A slow
        // process launch cannot falsely satisfy this check.
        let scheduler = tight_handle.pool.slot_scheduler(0).unwrap();
        let deadline = Instant::now() + Duration::from_secs(6);
        while scheduler.queued_len() == 0 && !opener.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        let waiting = scheduler.queued_len();
        fs::write(tight_barrier.with_extension("release"), []).expect("release tight render");
        assert_eq!(waiting, 1);
        let t_open2 = opener.join().unwrap().expect("tight_2 reuses Worker 0");
        assert_eq!(
            t_open2["worker_pid"].as_u64(),
            Some(tight_pid0),
            "pool >= 45% RAM must skip spillover spawn and stay on Worker 0"
        );
        let st_tight: ArbiterStatus = tc
            .call_typed("arbiter.status", &json!({"skip_worker_health": true}))
            .expect("status tight");
        assert_eq!(st_tight.worker_pool.active_workers, 1);

        let _ = tight_rthread.join().expect("tight render joined");
        tight_handle.shutdown();
    }
}
