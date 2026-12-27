//! Multi-tenant resident Blender worker supervisor and Unix-socket JSON-RPC daemon.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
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
    METHOD_RENDER_ROI, METHOD_RENDER_SEQUENCE, METHOD_RENDER_TURBO, METHOD_SCENE_APPLY_IR,
    METHOD_SCENE_COMPRESS, METHOD_SCENE_IMPACT, METHOD_SCENE_INSPECT, METHOD_SCENE_MEMORY_AUDIT,
    METHOD_SCENE_SKELETON, METHOD_SESSION_CLOSE, METHOD_SESSION_OPEN, METHOD_SOLVE_CONSTRAINTS,
    METHOD_SOLVE_DIFFERENTIABLE, METHOD_SOLVE_LIGHTING, METHOD_STORE_COMMITS, METHOD_STORE_DIFF,
    METHOD_STORE_GC, METHOD_VERIFY, ProtoError, RpcError, RpcId, RpcRequest, RpcResponse,
    RpcTimingTelemetry, UnixRpcClient, read_ndjson, write_ndjson,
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
        let seq = WORKER_SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `geteuid` has no preconditions.
        let uid = unsafe { libc::geteuid() };
        let pid = std::process::id();
        PathBuf::from(format!("/tmp/albedo-worker-{uid}-{pid}-{seq}.sock"))
    }
}

/// Running daemon handle supporting clean programmatic shutdown.
pub struct DaemonHandle {
    client_socket: PathBuf,
    worker_socket: PathBuf,
    stop_flag: Arc<AtomicBool>,
    shared: Arc<SharedState>,
    scheduler: Arc<FairScheduler>,
    accept_thread: Option<JoinHandle<()>>,
    worker_thread: Option<JoinHandle<()>>,
}

impl DaemonHandle {
    pub fn client_socket(&self) -> &Path {
        &self.client_socket
    }

    pub fn worker_socket(&self) -> &Path {
        &self.worker_socket
    }

    pub fn worker_pid(&self) -> Option<u32> {
        let pid = self.shared.worker_pid.load(Ordering::Acquire);
        if pid == 0 { None } else { Some(pid) }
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

    /// Gracefully stop the accept loop, reap the resident worker, and remove socket files.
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

        // Close the fair scheduler so the worker dispatcher exits cleanly and reaps the worker.
        self.scheduler.close();
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }

        let _ = fs::remove_file(&self.client_socket);
        let _ = fs::remove_file(&self.worker_socket);
    }
}

impl Drop for DaemonHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct SharedState {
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
    read_cache: Arc<ReadOnlyCache>,
}

impl SharedState {
    fn record_timing(
        &self,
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
        timing
    }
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
    matches!(method, METHOD_SCENE_SKELETON | METHOD_SCENE_INSPECT)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MutationScope {
    Session(String),
    AllSessions,
}

fn has_blend_path_param(params: &Value) -> bool {
    ["blend_path", "blend", "file", "path", "filepath"]
        .iter()
        .any(|key| {
            params
                .get(*key)
                .and_then(Value::as_str)
                .is_some_and(|p| !p.trim().is_empty())
        })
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
            // scenes in Blender even when `reset == false` (whenever the path differs from the
            // currently loaded `.blend`).
            if has_blend_path_param(params) {
                Some(MutationScope::AllSessions)
            } else {
                Some(MutationScope::Session(extract_session_id(params)))
            }
        }
        // `scene.compress` mutates shared datablocks (images, meshes, orphan purge) across
        // shallow-copied sessions in the resident Blender process.
        METHOD_SCENE_COMPRESS => Some(MutationScope::AllSessions),
        METHOD_SESSION_CLOSE
        | METHOD_SCENE_APPLY_IR
        | METHOD_BRANCH_CHECKOUT
        | METHOD_BRANCH_BISECT
        | METHOD_SOLVE_LIGHTING
        | METHOD_SOLVE_CONSTRAINTS
        | METHOD_SOLVE_DIFFERENTIABLE
        | METHOD_AGENT_OPTIMIZE_UNTIL => Some(MutationScope::Session(extract_session_id(params))),
        METHOD_RENDER
        | METHOD_RENDER_ROI
        | METHOD_RENDER_TURBO
        | METHOD_RENDER_SEQUENCE
        | METHOD_RENDER_LOOKDEV => {
            let mutates = params.get("curve_shape").is_some()
                || params.get("engine").is_some()
                || params.get("mutate").and_then(Value::as_bool) == Some(true);
            if mutates {
                Some(MutationScope::Session(extract_session_id(params)))
            } else {
                None
            }
        }
        other if other.starts_with("render.") => {
            let mutates = params.get("curve_shape").is_some()
                || params.get("engine").is_some()
                || params.get("mutate").and_then(Value::as_bool) == Some(true);
            if mutates {
                Some(MutationScope::Session(extract_session_id(params)))
            } else {
                None
            }
        }
        other if other.starts_with("solve.") || other.starts_with("solve_") => {
            Some(MutationScope::Session(extract_session_id(params)))
        }
        _ => Some(MutationScope::Session(extract_session_id(params))),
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

fn canonical_params_key(session_id: &str, method: &str, params: &Value) -> (u64, String) {
    let mut normalized = canonicalize_json(params);
    if let Value::Object(ref mut map) = normalized {
        map.insert("session".to_owned(), Value::String(session_id.to_owned()));
        map.remove("bypass_cache");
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
    revisions: HashMap<String, u64>,
    global_revision: u64,
    pending_by_session: HashMap<String, usize>,
    pending_global: usize,
    entries: HashMap<ReadCacheKey, ReadCacheEntry>,
    order: VecDeque<ReadCacheKey>,
}

/// Thread-safe revision-checked response cache for pure read queries (`scene.skeleton`, `scene.inspect`).
struct ReadOnlyCache {
    inner: Mutex<ReadCacheState>,
}

impl ReadOnlyCache {
    fn new() -> Self {
        Self {
            inner: Mutex::new(ReadCacheState::default()),
        }
    }

    fn current_revision_locked(state: &ReadCacheState, session_id: &str) -> u64 {
        state
            .revisions
            .get(session_id)
            .copied()
            .unwrap_or(state.global_revision)
    }

    fn current_revision(&self, session_id: &str) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        Self::current_revision_locked(&guard, session_id)
    }

    /// Lookup a cached response only if no mutating RPC is queued/in-flight for `session_id`
    /// and the entry matches the current `scene_revision`.
    fn lookup_if_clean(&self, session_id: &str, method: &str, params: &Value) -> Option<Value> {
        let (params_hash, canonical_params) = canonical_params_key(session_id, method, params);
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if guard.pending_global > 0
            || guard
                .pending_by_session
                .get(session_id)
                .copied()
                .unwrap_or(0)
                > 0
        {
            return None;
        }
        let rev = Self::current_revision_locked(&guard, session_id);
        let key = ReadCacheKey {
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
        session_id: &str,
        method: &str,
        params: &Value,
    ) -> Option<Value> {
        let (params_hash, canonical_params) = canonical_params_key(session_id, method, params);
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let rev = Self::current_revision_locked(&guard, session_id);
        let key = ReadCacheKey {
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
        session_id: &str,
        expected_revision: u64,
        method: &str,
        params: &Value,
        response: Value,
    ) {
        let (params_hash, canonical_params) = canonical_params_key(session_id, method, params);
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let current_rev = Self::current_revision_locked(&guard, session_id);
        if current_rev != expected_revision {
            return;
        }
        let key = ReadCacheKey {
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
            MutationScope::Session(sess) => {
                let count = guard.pending_by_session.entry(sess.clone()).or_insert(0);
                *count = count.saturating_add(1);
                Self::evict_session_locked(&mut guard, sess);
            }
        }
        MutationGuard {
            cache: Arc::clone(self),
            scope: Some(scope),
        }
    }

    fn invalidate_session(&self, session_id: &str) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let next = Self::current_revision_locked(&guard, session_id).saturating_add(1);
        guard.revisions.insert(session_id.to_owned(), next);
        Self::evict_session_locked(&mut guard, session_id);
    }

    fn invalidate_all(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.global_revision = guard.global_revision.saturating_add(1);
        let new_global = guard.global_revision;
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
                    for rev in guard.revisions.values_mut() {
                        *rev = (*rev).max(new_global).saturating_add(1);
                    }
                }
                guard.entries.clear();
                guard.order.clear();
            }
            MutationScope::Session(sess) => {
                if let Some(count) = guard.pending_by_session.get_mut(&sess) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        guard.pending_by_session.remove(&sess);
                    }
                }
                if bump_revision {
                    let next = Self::current_revision_locked(&guard, &sess).saturating_add(1);
                    guard.revisions.insert(sess.clone(), next);
                }
                Self::evict_session_locked(&mut guard, &sess);
            }
        }
    }

    fn evict_session_locked(state: &mut ReadCacheState, session_id: &str) {
        state.entries.retain(|k, _| k.session_id != session_id);
        state.order.retain(|k| k.session_id != session_id);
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
}

struct SchedulerState {
    queues: HashMap<String, VecDeque<DispatchJob>>,
    rr_order: VecDeque<String>,
    consecutive_high_priority: usize,
    queued_count: usize,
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
                queued_count: 0,
                closed: false,
            }),
            cv: Condvar::new(),
            shared,
        }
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

    /// Enqueue a new RPC job; returns `Err(job)` if the scheduler is closed.
    ///
    /// Automatically coalesces older queued (not-yet-started) `render.lookdev` preview requests
    /// from the same session when a newer `render.lookdev` arrives, immediately replying with a
    /// clean `superseded: true` status so no caller ever hangs.
    fn enqueue(&self, job: DispatchJob) -> Result<(), Box<DispatchJob>> {
        let mut superseded_jobs: Vec<DispatchJob> = Vec::new();
        {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if guard.closed {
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
            let timing =
                self.shared
                    .record_timing(&old_job.request.method, old_job.enqueued_at, now, now);
            if let Some(reply_tx) = old_job.reply_tx {
                let id = old_job.request.id.clone().unwrap_or(RpcId::Null);
                let session = extract_session_id(&old_job.request.params);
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

    /// Pop the next fair job according to priority class, per-session round-robin, and
    /// anti-starvation aging/quantum. Blocks until work arrives or the scheduler closes.
    fn dequeue(&self) -> Option<DispatchJob> {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(job) = Self::pop_next_locked(&mut guard, Instant::now()) {
                return Some(job);
            }
            if guard.closed {
                return None;
            }
            guard = self.cv.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn pop_next_locked(state: &mut SchedulerState, now: Instant) -> Option<DispatchJob> {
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
            if let Some(front) = state.queues.get(sess).and_then(VecDeque::front) {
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

        let has_lower_waiting = min_prio < max_prio;
        let chosen_idx = if has_lower_waiting
            && state.consecutive_high_priority >= MAX_CONSECUTIVE_HIGHER_PRIORITY
        {
            // Starvation-prevention quantum: promote the first waiting lower-priority session.
            state.consecutive_high_priority = 0;
            state
                .rr_order
                .iter()
                .position(|sess| {
                    state
                        .queues
                        .get(sess)
                        .and_then(VecDeque::front)
                        .is_some_and(|j| j.priority > min_prio)
                })
                .unwrap_or(0)
        } else if let Some((aged_idx, _)) = oldest_aged {
            // Aging promotion: serve the longest-waiting aged session.
            state.consecutive_high_priority = 0;
            aged_idx
        } else {
            // Priority boost + per-session round-robin within the highest active priority tier.
            if has_lower_waiting {
                state.consecutive_high_priority = state.consecutive_high_priority.saturating_add(1);
            } else {
                state.consecutive_high_priority = 0;
            }
            state
                .rr_order
                .iter()
                .position(|sess| {
                    state
                        .queues
                        .get(sess)
                        .and_then(VecDeque::front)
                        .is_some_and(|j| j.priority == min_prio)
                })
                .unwrap_or(0)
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

/// Multi-tenant Albedo control-plane daemon.
pub struct ArbiterDaemon;

impl ArbiterDaemon {
    /// Start the daemon: open `AlbedoStore`, spawn and verify the resident worker,
    /// bind the public Unix socket, and launch the fair per-session dispatcher + accept loop.
    pub fn start(config: DaemonConfig) -> Result<DaemonHandle, ArbiterError> {
        let memory_guard = match config.override_total_ram_bytes {
            Some(total_ram) => MemoryGuard::with_total_ram_bytes(config.memory_policy, total_ram)?,
            None => MemoryGuard::new(config.memory_policy)?,
        };

        let store = AlbedoStore::open(&config.store_dir)?;
        let worker_socket = config.resolved_worker_socket();

        if let Some(parent) = config.client_socket.parent() {
            fs::create_dir_all(parent)?;
        }
        if let Some(parent) = worker_socket.parent() {
            fs::create_dir_all(parent)?;
        }

        // Remove stale client socket file before binding.
        if config.client_socket.exists() {
            // Check whether an active daemon is already listening on this socket.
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
            read_cache: Arc::new(ReadOnlyCache::new()),
        });

        let mut supervisor = WorkerSupervisor::new(
            config.worker_command.clone(),
            worker_socket.clone(),
            config.worker_ready_timeout,
            config.worker_request_timeout,
            config.verbose,
            memory_guard.system_total_ram_bytes(),
            Arc::clone(&shared),
        );

        // Ensure the resident worker boots cleanly and passes `ping` before accepting clients.
        supervisor.start_initial()?;

        let listener = UnixListener::bind(&config.client_socket)?;
        listener.set_nonblocking(true)?;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let scheduler = Arc::new(FairScheduler::new(Arc::clone(&shared)));

        let worker_shared = Arc::clone(&shared);
        let worker_scheduler = Arc::clone(&scheduler);
        let worker_thread = thread::Builder::new()
            .name("albedo-worker-fair".into())
            .spawn(move || {
                let mut dispatcher = WorkerDispatcher::new(
                    supervisor,
                    memory_guard,
                    store,
                    worker_shared,
                    worker_scheduler,
                );
                dispatcher.run();
                dispatcher.shutdown();
            })?;

        let accept_stop = Arc::clone(&stop_flag);
        let accept_shared = Arc::clone(&shared);
        let accept_scheduler = Arc::clone(&scheduler);
        let accept_thread =
            thread::Builder::new()
                .name("albedo-accept".into())
                .spawn(move || {
                    run_accept_loop(listener, accept_scheduler, accept_stop, accept_shared);
                })?;

        Ok(DaemonHandle {
            client_socket: config.client_socket,
            worker_socket,
            stop_flag,
            shared,
            scheduler,
            accept_thread: Some(accept_thread),
            worker_thread: Some(worker_thread),
        })
    }
}

fn run_accept_loop(
    listener: UnixListener,
    scheduler: Arc<FairScheduler>,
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
                    let sched = Arc::clone(&scheduler);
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
                                sched,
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
    scheduler: Arc<FairScheduler>,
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
                if let Err(err) = req.validate() {
                    if let Some(id) = req.id {
                        let resp = RpcResponse::err(id, err);
                        if write_ndjson(reader.get_mut(), &resp).is_err() {
                            break;
                        }
                    }
                    continue;
                }

                let enqueued_at = Instant::now();

                // Fast-path revision-checked read-only cache bypass (`< 0.1 ms`):
                // serve `scene.skeleton` / `scene.inspect` directly without waiting on the worker
                // whenever `scene_revision` is current and no mutating RPC is pending.
                let bypass_cache = req
                    .params
                    .get("bypass_cache")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if !req.is_notification() && !bypass_cache && is_read_cacheable_method(&req.method)
                {
                    let session_id = extract_session_id(&req.params);
                    if let Some(cached) =
                        shared
                            .read_cache
                            .lookup_if_clean(&session_id, &req.method, &req.params)
                    {
                        let completed_at = Instant::now();
                        shared.total_requests.fetch_add(1, Ordering::AcqRel);
                        shared.read_cache_hits.fetch_add(1, Ordering::AcqRel);
                        shared.record_timing(&req.method, enqueued_at, enqueued_at, completed_at);
                        let client_id = req.id.clone().unwrap_or(RpcId::Null);
                        let resp = RpcResponse::ok(client_id, cached);
                        if write_ndjson(reader.get_mut(), &resp).is_err() {
                            break;
                        }
                        continue;
                    }
                }

                let mutation_guard = classify_mutation_scope(&req.method, &req.params)
                    .map(|scope| shared.read_cache.begin_mutation(scope));
                let session_key = scheduler_session_key(&req.method, &req.params);
                let priority = classify_priority(&req.method);

                if req.is_notification() {
                    let _ = scheduler.enqueue(DispatchJob {
                        request: req,
                        reply_tx: None,
                        session_key,
                        priority,
                        enqueued_at,
                        sched_enqueued_at: enqueued_at,
                        mutation_guard,
                        sequence_cont: None,
                    });
                    continue;
                }

                let client_id = req.id.clone().unwrap_or(RpcId::Null);
                let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                if scheduler
                    .enqueue(DispatchJob {
                        request: req,
                        reply_tx: Some(reply_tx),
                        session_key,
                        priority,
                        enqueued_at,
                        sched_enqueued_at: enqueued_at,
                        mutation_guard,
                        sequence_cont: None,
                    })
                    .is_err()
                {
                    let resp = RpcResponse::err(
                        client_id,
                        RpcError::worker_unavailable("daemon shutting down"),
                    );
                    let _ = write_ndjson(reader.get_mut(), &resp);
                    break;
                }

                match reply_rx.recv() {
                    Ok(mut resp) => {
                        resp.id = client_id;
                        if write_ndjson(reader.get_mut(), &resp).is_err() {
                            break;
                        }
                    }
                    Err(_) => {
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
    supervisor: WorkerSupervisor,
    memory_guard: MemoryGuard,
    store: AlbedoStore,
    leases: LeaseManager,
    shared: Arc<SharedState>,
    scheduler: Arc<FairScheduler>,
    active_sessions: BTreeSet<String>,
    session_heads: HashMap<String, BlobHash>,
    worker_commit_to_store: HashMap<String, BlobHash>,
}

impl WorkerDispatcher {
    fn new(
        supervisor: WorkerSupervisor,
        memory_guard: MemoryGuard,
        store: AlbedoStore,
        shared: Arc<SharedState>,
        scheduler: Arc<FairScheduler>,
    ) -> Self {
        let mut active_sessions = BTreeSet::new();
        for session in &supervisor.initial_sessions {
            active_sessions.insert(session.clone());
        }
        Self {
            supervisor,
            memory_guard,
            store,
            leases: LeaseManager::new(),
            shared,
            scheduler,
            active_sessions,
            session_heads: HashMap::new(),
            worker_commit_to_store: HashMap::new(),
        }
    }

    fn run(&mut self) {
        while let Some(mut job) = self.scheduler.dequeue() {
            let is_continuation = job.sequence_cont.is_some();
            let dequeued_at = job
                .sequence_cont
                .as_ref()
                .map(|c| c.initial_dequeued_at)
                .unwrap_or_else(Instant::now);

            if !is_continuation {
                self.shared.active_requests.fetch_add(1, Ordering::AcqRel);
                self.shared.total_requests.fetch_add(1, Ordering::AcqRel);
            }

            let method = job.request.method.clone();
            let enqueued_at = job.enqueued_at;
            let outcome = self.dispatch_job(&mut job, dequeued_at);

            match outcome {
                DispatchOutcome::Requeue(cont_job) => {
                    if let Err(closed_job) = self.scheduler.requeue_continuation(cont_job) {
                        let completed_at = Instant::now();
                        self.shared
                            .record_timing(&method, enqueued_at, dequeued_at, completed_at);
                        self.shared.active_requests.fetch_sub(1, Ordering::AcqRel);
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
                    self.shared
                        .record_timing(&method, enqueued_at, dequeued_at, completed_at);
                    self.shared.active_requests.fetch_sub(1, Ordering::AcqRel);

                    if let Some(reply_tx) = job.reply_tx.take() {
                        let _ = reply_tx.send(resp);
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

        let resp = match job.request.method.as_str() {
            METHOD_ARBITER_STATUS | METHOD_ALBEDO_STATUS => {
                let skip_health = job
                    .request
                    .params
                    .get("skip_worker_health")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.handle_status(id, skip_health)
            }
            METHOD_STORE_COMMITS => self.handle_store_commits(id, &job.request.params),
            METHOD_STORE_DIFF => self.handle_store_diff(id, &job.request.params),
            METHOD_STORE_GC => self.handle_store_gc(id),
            METHOD_LEASE_ACQUIRE => self.handle_lease_acquire(id, &job.request.params),
            METHOD_LEASE_RELEASE => self.handle_lease_release(id, &job.request.params),
            METHOD_LEASE_LIST => self.handle_lease_list(id, &job.request.params),
            _ => self.handle_worker_method(id, &job.request),
        };
        DispatchOutcome::Complete(resp)
    }

    fn handle_status(&mut self, id: RpcId, skip_worker_health: bool) -> RpcResponse {
        let worker_health = if skip_worker_health {
            None
        } else {
            let health_req = RpcRequest::new(0, METHOD_HEALTH, json!({}));
            match self.supervisor.forward(&health_req) {
                Ok(resp) => match resp.into_result() {
                    Ok(val) => {
                        self.sync_sessions_from_value(&val);
                        Some(val)
                    }
                    Err(_) => None,
                },
                Err(_) => None,
            }
        };

        let worker_pid = self.current_worker_pid();
        let memory = self.memory_guard.sample(self.shared.daemon_pid, worker_pid);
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
        let store_commits = self.store.list_commits(None).map(|c| c.len()).unwrap_or(0);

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
            active_sessions: self.active_sessions.iter().cloned().collect(),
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
            queued_requests: self.scheduler.queued_len(),
            interrupted_sequences: self.shared.interrupted_sequences.load(Ordering::Acquire),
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
        match self.store.list_commits(session) {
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

        let Some(from_hash) = self.resolve_store_commit(from_raw) else {
            return RpcResponse::err(
                id,
                RpcError::invalid_params(format!("unknown commit reference: {from_raw}")),
            );
        };
        let Some(to_hash) = self.resolve_store_commit(to_raw) else {
            return RpcResponse::err(
                id,
                RpcError::invalid_params(format!("unknown commit reference: {to_raw}")),
            );
        };

        match self.store.diff_commits(&from_hash, &to_hash) {
            Ok(diff) => match RpcResponse::ok_typed(id.clone(), &diff) {
                Ok(resp) => resp,
                Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
            },
            Err(err) => RpcResponse::err(id, RpcError::internal(err.to_string())),
        }
    }

    fn handle_store_gc(&self, id: RpcId) -> RpcResponse {
        match self.store.evict_unreferenced_blobs() {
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

        if is_first_chunk
            && let Err(err) =
                self.enforce_memory_admission(&job.request.method, &job.request.params)
        {
            return DispatchOutcome::Complete(RpcResponse::err(id, err));
        }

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
                    || self.active_sessions.len() > 1 =>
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
                self.shared.read_cache.invalidate_session(&session);
                return DispatchOutcome::Complete(RpcResponse::err(id, err));
            }
        };
        resp.id = id.clone();

        if !resp.is_ok() {
            drop(job.sequence_cont.take());
            self.shared.read_cache.invalidate_session(&session);
            return DispatchOutcome::Complete(resp);
        }

        let Some(result_val) = resp.result.as_ref() else {
            if job.sequence_cont.take().is_some() {
                self.shared.read_cache.invalidate_session(&session);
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
                    };
                    return DispatchOutcome::Requeue(cont_job);
                }
                SequenceCheckpointStatus::Stalled(reason) => {
                    cleanup_sequence_shm_files(&[], Some(result_val));
                    drop(job.sequence_cont.take());
                    self.shared.read_cache.invalidate_session(&session);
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
                self.shared.read_cache.invalidate_session(&session);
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
                self.shared.read_cache.invalidate_session(&session);
                return DispatchOutcome::Complete(RpcResponse::err(
                    id,
                    RpcError::internal(format!("render.sequence chunk aborted: {reason}")),
                ));
            }
        }

        self.post_process_success(&job.request, &mut resp);
        DispatchOutcome::Complete(resp)
    }

    fn handle_worker_method(&mut self, id: RpcId, req: &RpcRequest) -> RpcResponse {
        let session = extract_session_id(&req.params);
        let bypass_cache = req
            .params
            .get("bypass_cache")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        // Secondary read-cache hit check on the dispatcher thread (deduplicates concurrent cold misses).
        if !bypass_cache
            && is_read_cacheable_method(&req.method)
            && let Some(cached) =
                self.shared
                    .read_cache
                    .lookup_at_current_rev(&session, &req.method, &req.params)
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

        if is_heavy_method(&req.method)
            && let Err(err) = self.enforce_memory_admission(&req.method, &req.params)
        {
            return RpcResponse::err(id, err);
        }

        let rev_before = if is_read_cacheable_method(&req.method) {
            Some(self.shared.read_cache.current_revision(&session))
        } else {
            None
        };

        let mut resp = match self.supervisor.forward(req) {
            Ok(resp) => resp,
            Err(err) => {
                if matches!(
                    classify_mutation_scope(&req.method, &req.params),
                    Some(MutationScope::AllSessions)
                ) {
                    self.shared.read_cache.invalidate_all();
                } else if req.method.starts_with("render") {
                    self.shared.read_cache.invalidate_session(&session);
                }
                return RpcResponse::err(id, err);
            }
        };
        resp.id = id;

        if matches!(
            classify_mutation_scope(&req.method, &req.params),
            Some(MutationScope::AllSessions)
        ) {
            self.shared.read_cache.invalidate_all();
        }

        if resp.is_ok() {
            if let (Some(rev), Some(result_val)) = (rev_before, resp.result.as_ref()) {
                self.shared.read_cache.insert_if_revision_matches(
                    &session,
                    rev,
                    &req.method,
                    &req.params,
                    result_val.clone(),
                );
            }
            self.post_process_success(req, &mut resp);
        } else if req.method.starts_with("render") {
            // Defensively invalidate cache if a render errored mid-way before restoring state.
            self.shared.read_cache.invalidate_session(&session);
        }
        resp
    }

    fn enforce_memory_admission(&mut self, method: &str, params: &Value) -> Result<(), RpcError> {
        let extra = estimate_request_extra_bytes(method, params);
        let worker_pid = self.current_worker_pid();
        let decision =
            self.memory_guard
                .check_admission_for_pids(self.shared.daemon_pid, worker_pid, extra);

        match decision {
            AdmissionDecision::Allow => Ok(()),
            AdmissionDecision::AllowWithEvict { .. } => {
                self.shared
                    .evictions_triggered
                    .fetch_add(1, Ordering::AcqRel);
                self.trigger_soft_eviction();

                // Re-check hard watermark after eviction.
                let after = self.memory_guard.check_admission_for_pids(
                    self.shared.daemon_pid,
                    self.current_worker_pid(),
                    extra,
                );
                if let AdmissionDecision::Reject {
                    current_bytes,
                    limit_bytes,
                    reason,
                } = after
                {
                    self.shared
                        .rejected_memory_requests
                        .fetch_add(1, Ordering::AcqRel);
                    return Err(RpcError::memory_budget(
                        reason,
                        json!({
                            "method": method,
                            "current_bytes": current_bytes,
                            "limit_bytes": limit_bytes,
                            "estimated_extra_bytes": extra,
                            "after_eviction": true
                        }),
                    ));
                }
                Ok(())
            }
            AdmissionDecision::Reject {
                current_bytes,
                limit_bytes,
                reason,
            } => {
                self.shared
                    .rejected_memory_requests
                    .fetch_add(1, Ordering::AcqRel);
                Err(RpcError::memory_budget(
                    reason,
                    json!({
                        "method": method,
                        "current_bytes": current_bytes,
                        "limit_bytes": limit_bytes,
                        "estimated_extra_bytes": extra
                    }),
                ))
            }
        }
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
        let _ = self.store.evict_unreferenced_blobs();
    }

    fn post_process_success(&mut self, req: &RpcRequest, resp: &mut RpcResponse) {
        let Some(result) = resp.result.as_mut() else {
            return;
        };

        match req.method.as_str() {
            METHOD_PING | METHOD_HEALTH => {
                self.sync_sessions_from_value(result);
            }
            METHOD_SESSION_OPEN => {
                let session = req
                    .params
                    .get("session")
                    .and_then(Value::as_str)
                    .or_else(|| result.get("session").and_then(Value::as_str))
                    .unwrap_or(DEFAULT_SESSION);
                self.active_sessions.insert(session.to_owned());
            }
            METHOD_SESSION_CLOSE => {
                let session = req
                    .params
                    .get("session")
                    .and_then(Value::as_str)
                    .unwrap_or(DEFAULT_SESSION);
                self.active_sessions.remove(session);
                self.leases.clear_session(session);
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
                let parent = self.session_heads.get(&session).cloned();

                let mut blobs = BTreeMap::new();
                if let Some(blob_map) = result.get("blobs").and_then(Value::as_object) {
                    for (k, v) in blob_map {
                        if let Ok(bytes) = serde_json::to_vec(v) {
                            blobs.insert(k.clone(), bytes);
                        }
                    }
                }

                if let Ok(commit) =
                    self.store
                        .commit_branch(&session, &label, parent.as_ref(), result, &blobs)
                {
                    self.session_heads.insert(session, commit.root_hash.clone());
                    if let Some(worker_cid) = result.get("commit_id").and_then(Value::as_str) {
                        self.worker_commit_to_store
                            .insert(worker_cid.to_owned(), commit.root_hash.clone());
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
                        self.resolve_store_commit(from_raw),
                        self.resolve_store_commit(to_raw),
                    )
                    && let Ok(diff) = self.store.diff_commits(&from_hash, &to_hash)
                    && let Ok(diff_val) = serde_json::to_value(diff)
                    && let Some(obj) = result.as_object_mut()
                {
                    obj.insert("store_diff".into(), diff_val);
                }
            }
            _ => {}
        }
    }

    fn resolve_store_commit(&self, raw: &str) -> Option<BlobHash> {
        if let Some(mapped) = self.worker_commit_to_store.get(raw) {
            return Some(mapped.clone());
        }
        BlobHash::from_hex(raw).ok()
    }

    fn sync_sessions_from_value(&mut self, val: &Value) {
        if let Some(arr) = val.get("sessions").and_then(Value::as_array) {
            self.active_sessions.clear();
            for item in arr {
                if let Some(s) = item.as_str() {
                    self.active_sessions.insert(s.to_owned());
                }
            }
        }
    }

    fn current_worker_pid(&self) -> Option<u32> {
        let pid = self.shared.worker_pid.load(Ordering::Acquire);
        if pid == 0 { None } else { Some(pid) }
    }
}

struct WorkerSupervisor {
    command: WorkerCommand,
    worker_socket: PathBuf,
    ready_timeout: Duration,
    request_timeout: Duration,
    verbose: bool,
    system_total_ram_bytes: u64,
    shared: Arc<SharedState>,
    child: Option<Child>,
    client: Option<UnixRpcClient>,
    next_worker_req_id: i64,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    initial_sessions: Vec<String>,
}

impl WorkerSupervisor {
    fn new(
        command: WorkerCommand,
        worker_socket: PathBuf,
        ready_timeout: Duration,
        request_timeout: Duration,
        verbose: bool,
        system_total_ram_bytes: u64,
        shared: Arc<SharedState>,
    ) -> Self {
        Self {
            command,
            worker_socket,
            ready_timeout,
            request_timeout,
            verbose,
            system_total_ram_bytes,
            shared,
            child: None,
            client: None,
            next_worker_req_id: 1,
            stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(64))),
            initial_sessions: Vec::new(),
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
                self.shared.worker_pid.store(0, Ordering::Release);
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
        // A fresh Blender process resets all in-memory scenes; drop cached read responses.
        self.shared.read_cache.invalidate_all();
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
        self.shared.worker_pid.store(pid, Ordering::Release);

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
                self.shared.worker_pid.store(0, Ordering::Release);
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
        self.shared.worker_pid.store(0, Ordering::Release);
        let _ = fs::remove_file(&self.worker_socket);
    }

    fn recent_stderr(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|buf| buf.iter().cloned().collect::<Vec<_>>().join("\n"))
            .unwrap_or_default()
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
args = parser.parse_args()

if os.path.exists(args.socket):
    os.unlink(args.socket)

srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(args.socket)
srv.listen(8)
srv.settimeout(0.1)

sessions = {"default"}
evictions = 0
commit_seq = 0
in_flight = 0
inspect_calls = 0
skeleton_calls = 0
lookdev_calls = 0
call_log = []

def dispatch(method, params):
    global evictions, commit_seq, in_flight, inspect_calls, skeleton_calls, lookdev_calls
    in_flight += 1
    assert in_flight == 1, f"concurrent call reached worker: {in_flight}"
    try:
        if method == "ping":
            return {"ok": True, "blender_version": [5, 2, 1], "metalrt": True, "pid": os.getpid(), "sessions": sorted(sessions)}
        if method == "health":
            return {"pid": os.getpid(), "sessions": sorted(sessions), "evictions": evictions}
        if method == "session.open":
            sess = params.get("session", "default")
            sessions.add(sess)
            return {"session": sess, "scene_name": f"albedo_sess_{sess}", "objects": 1, "elapsed_ms": 0.5}
        if method == "session.close":
            sess = params.get("session", "default")
            sessions.discard(sess)
            return {"session": sess, "closed": True}
        if method == "memory.evict":
            evictions += 1
            return {"evicted": True, "evictions": evictions}
        if method == "scene.inspect":
            inspect_calls += 1
            return {
                "session": params.get("session", "default"),
                "include_materials": params.get("include_materials", True),
                "worker_calls": inspect_calls,
                "worker_pid": os.getpid(),
            }
        if method == "scene.skeleton":
            skeleton_calls += 1
            return {
                "session": params.get("session", "default"),
                "max_objects": params.get("max_objects"),
                "worker_calls": skeleton_calls,
                "worker_pid": os.getpid(),
            }
        if method == "verify":
            call_log.append(f"verify:{params.get('session', 'default')}")
            return {"ok": True, "session": params.get("session", "default"), "issues": []}
        if method == "render":
            sleep_s = float(params.get("sleep_ms", 10.0)) / 1000.0
            time.sleep(sleep_s)
            call_log.append(f"render:{params.get('session', 'default')}:{params.get('tag', '')}")
            return {"output_path": params.get("output_path", "out.png"), "elapsed_ms": sleep_s * 1000.0, "worker_pid": os.getpid(), "tag": params.get("tag")}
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
            return {"session": params.get("session", "default"), "total_bytes": 1024, "ok": True}
        if method == "scene.compress":
            return {"session": params.get("session", "default"), "reclaimed_bytes": 512, "ok": True}
        if method == "solve.differentiable":
            return {"session": params.get("session", "default"), "applied": params.get("apply", True), "ok": True}
        if method == "solve_lighting":
            return {"lights": params.get("lights") or ["Key", "Rim"], "solved_weights": [1.4, 0.4], "solve_ms": 1.0}
        if method == "scene.apply_ir":
            return {"applied": len(params.get("ops") or []), "session": params.get("session", "default")}
        if method == "solve_constraints":
            return {"object": params.get("object"), "converged": True}
        if method == "agent.optimize_until":
            return {"converged": True, "object": params.get("object")}
        if method == "branch.snapshot":
            commit_seq += 1
            cid = f"c-{commit_seq}"
            return {"commit_id": cid, "label": params.get("label", ""), "state": {"step": commit_seq}, "elapsed_ms": 0.2}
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
            read_cache: Arc::new(ReadOnlyCache::new()),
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
            Some(MutationScope::Session("s1".to_owned())),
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
}
