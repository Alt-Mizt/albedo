//! Multi-tenant resident Blender worker supervisor and Unix-socket JSON-RPC daemon.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use albedo_proto::{
    ArbiterStatus, DEFAULT_SESSION, ERR_METHOD_NOT_FOUND, LeaseAcquireParams, LeaseListParams,
    LeaseReleaseParams, METHOD_ALBEDO_STATUS, METHOD_ARBITER_STATUS, METHOD_BRANCH_DIFF,
    METHOD_BRANCH_SNAPSHOT, METHOD_GC, METHOD_HEALTH, METHOD_LEASE_ACQUIRE, METHOD_LEASE_LIST,
    METHOD_LEASE_RELEASE, METHOD_MEMORY_EVICT, METHOD_PING, METHOD_SESSION_CLOSE,
    METHOD_SESSION_OPEN, METHOD_STORE_COMMITS, METHOD_STORE_DIFF, METHOD_STORE_GC, ProtoError,
    RpcError, RpcId, RpcRequest, RpcResponse, UnixRpcClient, read_ndjson, write_ndjson,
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
    accept_thread: Option<JoinHandle<()>>,
    worker_thread: Option<JoinHandle<()>>,
    job_tx: Option<mpsc::Sender<DispatchJob>>,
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

        // Drop the FIFO sender so the worker thread exits its recv loop and reaps the worker.
        self.job_tx.take();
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
    started_at: Instant,
    socket_path: String,
    respect_signals: bool,
    latency: Mutex<LatencyTracker>,
}

struct DispatchJob {
    request: RpcRequest,
    reply_tx: Option<mpsc::SyncSender<RpcResponse>>,
}

/// Multi-tenant Albedo control-plane daemon.
pub struct ArbiterDaemon;

impl ArbiterDaemon {
    /// Start the daemon: open `AlbedoStore`, spawn and verify the resident worker,
    /// bind the public Unix socket, and launch the FIFO dispatcher + accept loop.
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
            started_at: Instant::now(),
            socket_path: config.client_socket.display().to_string(),
            respect_signals: config.respect_signals,
            latency: Mutex::new(LatencyTracker::default()),
        });

        let mut supervisor = WorkerSupervisor::new(
            config.worker_command.clone(),
            worker_socket.clone(),
            config.worker_ready_timeout,
            config.worker_request_timeout,
            config.verbose,
            Arc::clone(&shared),
        );

        // Ensure the resident worker boots cleanly and passes `ping` before accepting clients.
        supervisor.start_initial()?;

        let listener = UnixListener::bind(&config.client_socket)?;
        listener.set_nonblocking(true)?;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let (job_tx, job_rx) = mpsc::channel::<DispatchJob>();

        let worker_shared = Arc::clone(&shared);
        let worker_thread = thread::Builder::new()
            .name("albedo-worker-fifo".into())
            .spawn(move || {
                let mut dispatcher =
                    WorkerDispatcher::new(supervisor, memory_guard, store, worker_shared);
                dispatcher.run(job_rx);
                dispatcher.shutdown();
            })?;

        let accept_stop = Arc::clone(&stop_flag);
        let accept_shared = Arc::clone(&shared);
        let accept_tx = job_tx.clone();
        let accept_thread =
            thread::Builder::new()
                .name("albedo-accept".into())
                .spawn(move || {
                    run_accept_loop(listener, accept_tx, accept_stop, accept_shared);
                })?;

        Ok(DaemonHandle {
            client_socket: config.client_socket,
            worker_socket,
            stop_flag,
            shared,
            accept_thread: Some(accept_thread),
            worker_thread: Some(worker_thread),
            job_tx: Some(job_tx),
        })
    }
}

fn run_accept_loop(
    listener: UnixListener,
    job_tx: mpsc::Sender<DispatchJob>,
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
                    let tx = job_tx.clone();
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
                                tx,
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
    job_tx: mpsc::Sender<DispatchJob>,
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

                if req.is_notification() {
                    let _ = job_tx.send(DispatchJob {
                        request: req,
                        reply_tx: None,
                    });
                    continue;
                }

                let client_id = req.id.clone().unwrap_or(RpcId::Null);
                let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                if job_tx
                    .send(DispatchJob {
                        request: req,
                        reply_tx: Some(reply_tx),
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

struct WorkerDispatcher {
    supervisor: WorkerSupervisor,
    memory_guard: MemoryGuard,
    store: AlbedoStore,
    leases: LeaseManager,
    shared: Arc<SharedState>,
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
            active_sessions,
            session_heads: HashMap::new(),
            worker_commit_to_store: HashMap::new(),
        }
    }

    fn run(&mut self, job_rx: mpsc::Receiver<DispatchJob>) {
        while let Ok(job) = job_rx.recv() {
            self.shared.active_requests.fetch_add(1, Ordering::AcqRel);
            self.shared.total_requests.fetch_add(1, Ordering::AcqRel);
            let started = Instant::now();

            let resp = self.dispatch_request(job.request);

            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            if let Ok(mut tracker) = self.shared.latency.lock() {
                tracker.record_ms(elapsed_ms);
            }
            self.shared.active_requests.fetch_sub(1, Ordering::AcqRel);

            if let Some(reply_tx) = job.reply_tx {
                let _ = reply_tx.send(resp);
            }
        }
    }

    fn shutdown(&mut self) {
        self.supervisor.stop();
    }

    fn dispatch_request(&mut self, req: RpcRequest) -> RpcResponse {
        let id = req.id.clone().unwrap_or(RpcId::Null);

        match req.method.as_str() {
            METHOD_ARBITER_STATUS | METHOD_ALBEDO_STATUS => {
                let skip_health = req
                    .params
                    .get("skip_worker_health")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.handle_status(id, skip_health)
            }
            METHOD_STORE_COMMITS => self.handle_store_commits(id, &req.params),
            METHOD_STORE_DIFF => self.handle_store_diff(id, &req.params),
            METHOD_STORE_GC => self.handle_store_gc(id),
            METHOD_LEASE_ACQUIRE => self.handle_lease_acquire(id, &req.params),
            METHOD_LEASE_RELEASE => self.handle_lease_release(id, &req.params),
            METHOD_LEASE_LIST => self.handle_lease_list(id, &req.params),
            _ => self.handle_worker_method(id, req),
        }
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

    fn handle_worker_method(&mut self, id: RpcId, req: RpcRequest) -> RpcResponse {
        if let Some((target_objects, require_exclusive)) =
            extract_mutation_targets(&req.method, &req.params)
        {
            let session = req
                .params
                .get("session")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_SESSION);
            let caller = extract_caller_agent_id(&req.params);
            if let Err(conflicts) =
                self.leases
                    .check_mutation(session, caller, &target_objects, require_exclusive)
            {
                return RpcResponse::err(id, format_lease_conflict_error(session, &conflicts));
            }
        }

        if is_heavy_method(&req.method)
            && let Err(err) = self.enforce_memory_admission(&req.method, &req.params)
        {
            return RpcResponse::err(id, err);
        }

        let mut resp = match self.supervisor.forward(&req) {
            Ok(resp) => resp,
            Err(err) => return RpcResponse::err(id, err),
        };
        resp.id = id;

        if resp.is_ok() {
            self.post_process_success(&req, &mut resp);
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
        shared: Arc<SharedState>,
    ) -> Self {
        Self {
            command,
            worker_socket,
            ready_timeout,
            request_timeout,
            verbose,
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
                // Enable strictly bit-exact (E0) compiled-engine optimizations by default
                // unless the caller explicitly configured them in the environment.
                if std::env::var_os("BLENDER_ALBEDO_HEADLESS").is_none() {
                    c.env("BLENDER_ALBEDO_HEADLESS", "1");
                }
                if std::env::var_os("CYCLES_ALBEDO_FAST_SYNC").is_none() {
                    c.env("CYCLES_ALBEDO_FAST_SYNC", "1");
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
    matches!(method, METHOD_PING | METHOD_HEALTH | "scene.inspect")
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;
    use std::time::Duration;

    use albedo_proto::{ArbiterStatus, ERR_LEASE_CONFLICT, ERR_MEMORY_BUDGET, UnixRpcClient};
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

def dispatch(method, params):
    global evictions, commit_seq, in_flight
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
        if method == "render":
            time.sleep(0.01)
            return {"output_path": params.get("output_path", "out.png"), "elapsed_ms": 10.0, "worker_pid": os.getpid(), "tag": params.get("tag")}
        if method == "render.turbo":
            time.sleep(0.01)
            return {"output_path": params.get("output_path", "turbo.png"), "elapsed_ms": 5.0, "mode": params.get("mode", "auto"), "backend": "metalfx_denoised"}
        if method == "render.sequence":
            time.sleep(0.01)
            return {"output_dir": params.get("output_dir", "/tmp/seq"), "frames": params.get("frames", 8), "elapsed_ms": 12.0}
        if method == "render.lookdev":
            time.sleep(0.005)
            return {"output_path": params.get("output_path"), "output_dir": params.get("output_dir"), "elapsed_ms": 3.0}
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
}
