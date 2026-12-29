//! Cooperative Cycles control and server-owned render snapshots.
//! Keep Blender's mutable scene on its dispatcher. Only the isolated renderer
//! consumes the serialized revision. No client can supply a control filename.

use super::*;
use albedo_proto::{
    ERR_RENDER_CANCELLED, METHOD_ARBITER_CREDITS, METHOD_RENDER_CANCEL, METHOD_RENDER_PAUSE,
    METHOD_RENDER_PROGRESS, METHOD_RENDER_RESUME, RenderControlParams, RenderCredits,
};
use std::fs::{DirBuilder, File, OpenOptions};
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};

static NEXT_JOB: AtomicU64 = AtomicU64::new(0);
const MIB: u64 = 1024 * 1024;
const MAX_ACCOUNTS: usize = 1024;

fn io_error(err: std::io::Error) -> RpcError {
    RpcError::internal(format!("render control: {err}"))
}

struct ControlFile {
    dir: PathBuf,
    file: File,
}

impl ControlFile {
    fn create() -> Result<Self, RpcError> {
        let seq = NEXT_JOB.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("albedo-yield-{}-{seq}", std::process::id()));
        DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .map_err(io_error)?;
        let file = match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(dir.join("control"))
        {
            Ok(f) => f,
            Err(e) => {
                let _ = fs::remove_dir(dir);
                return Err(io_error(e));
            }
        };
        let control = Self { dir, file };
        control
            .file
            .write_all_at(b"R               ", 0)
            .map_err(io_error)?;
        Ok(control)
    }

    // Serialize with the worker's terminal read (flock on a separate file
    // description). Cycles itself writes D without blocking at the last batch.
    fn send_command(&self, cmd: u8) -> Result<[u8; 16], RpcError> {
        self.file.lock().map_err(io_error)?;
        let result = self
            .read()
            .and_then(|before| self.update_command(cmd, before));
        self.file.unlock().map_err(io_error)?;
        result
    }

    fn update_command(&self, cmd: u8, before: [u8; 16]) -> Result<[u8; 16], RpcError> {
        if before[10] == b'D' || (before[0] == b'C' && cmd != b'C') {
            return Err(RpcError::invalid_params(
                "tracing finished or cancellation already requested",
            ));
        }
        self.file.write_all_at(&[cmd], 0).map_err(io_error)?;
        let after = self.read()?;
        if after[10] == b'D' {
            // D raced this command. Roll back before the worker can decide
            // whether to publish the staged file. Preserve any previous C.
            self.file.write_all_at(&before[..1], 0).map_err(io_error)?;
            return Err(RpcError::invalid_params("tracing already finished"));
        }
        Ok(after)
    }

    fn read(&self) -> Result<[u8; 16], RpcError> {
        let mut bytes = [0; 16];
        self.file.read_exact_at(&mut bytes, 0).map_err(io_error)?;
        Ok(bytes)
    }
}

impl Drop for ControlFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.dir.join("scene.blend"));
        let _ = fs::remove_file(self.dir.join("control"));
        let _ = fs::remove_dir(&self.dir);
    }
}

#[derive(Default)]
pub(super) struct Jobs(Mutex<HashMap<RenderControlParams, Arc<ControlFile>>>);

pub(super) struct Registration<'a> {
    jobs: &'a Jobs,
    key: RenderControlParams,
}

impl Drop for Registration<'_> {
    fn drop(&mut self) {
        self.jobs
            .0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&self.key);
    }
}

fn key(params: &Value) -> Result<RenderControlParams, RpcError> {
    let mut key: RenderControlParams = serde_json::from_value(params.clone())
        .map_err(|_| RpcError::invalid_params("expected job_id, session and agent_id strings"))?;
    key.session = extract_session_id(params);
    key.agent_id = extract_caller_agent_id(params).to_owned();
    if key.job_id.trim().is_empty()
        || [&key.job_id, &key.session, &key.agent_id]
            .iter()
            .any(|s| s.len() > 256)
    {
        return Err(RpcError::invalid_params(
            "job_id must be nonempty and identifiers <= 256 bytes",
        ));
    }
    Ok(key)
}

impl Jobs {
    pub(super) fn register(
        &self,
        req: &mut RpcRequest,
    ) -> Result<Option<Registration<'_>>, RpcError> {
        if req.params.get("_yield_control").is_some() || req.params.get("_snapshot").is_some() {
            return Err(RpcError::invalid_params(
                "_yield_control and _snapshot are reserved",
            ));
        }
        if req.method != METHOD_RENDER {
            return Ok(None);
        }
        let isolated = match req.params.get("isolate_render") {
            None | Some(Value::Bool(false)) => false,
            Some(Value::Bool(true)) => true,
            _ => return Err(RpcError::invalid_params("isolate_render must be a boolean")),
        };
        if !isolated && req.params.get("yield_every_samples").is_none() {
            return Ok(None);
        }
        if req.is_notification()
            || !matches!(
                req.params["yield_every_samples"].as_u64(),
                Some(1..=16_777_216)
            )
            || req.params["mutate"].as_bool() == Some(true)
        {
            return Err(RpcError::invalid_params(
                "cooperative render requires a reply, yield_every_samples in 1..=16777216 and no mutations",
            ));
        }
        let key = key(&req.params)?;
        let file = Arc::new(ControlFile::create()?);
        let mut jobs = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if jobs.contains_key(&key) {
            return Err(RpcError::invalid_params(
                "duplicate active job_id for session and agent",
            ));
        }
        req.params["_yield_control"] = json!(file.dir.join("control"));
        jobs.insert(key.clone(), file);
        Ok(Some(Registration { jobs: self, key }))
    }

    fn lookup(&self, params: &Value) -> Result<Arc<ControlFile>, RpcError> {
        let key = key(params)?;
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key)
            .cloned()
            .ok_or_else(|| {
                RpcError::invalid_params("no active render for this session, agent and job")
            })
    }

    pub(super) fn command(&self, method: &str, params: &Value) -> Result<Value, RpcError> {
        let key = key(params)?;
        // Serialize control writes so cancellation is terminal even with racing clients.
        let jobs = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let job = jobs.get(&key).ok_or_else(|| {
            RpcError::invalid_params("no active render for this session, agent and job")
        })?;
        let command = match method {
            METHOD_RENDER_PAUSE => Some(b'P'),
            METHOD_RENDER_RESUME => Some(b'R'),
            METHOD_RENDER_CANCEL => Some(b'C'),
            METHOD_RENDER_PROGRESS => None,
            _ => return Err(RpcError::method_not_found(method)),
        };
        let bytes = match command {
            Some(cmd) => job.send_command(cmd)?,
            None => job.read()?,
        };
        // D means tracing finished. Only the original render response confirms
        // that the file was published. Pending cancellation takes precedence.
        let state = match bytes[1] {
            b'C' => "cancelled",
            _ if bytes[0] == b'C' && bytes[10] == b'D' => "cancelling",
            _ if bytes[10] == b'D' => "done",
            b'P' => "paused",
            b'R' => "running",
            _ => "pending",
        };
        let completed = std::str::from_utf8(&bytes[2..10])
            .ok()
            .and_then(|n| n.parse::<u32>().ok());
        Ok(
            json!({"job_id":key.job_id, "state":state, "command":char::from(bytes[0]), "samples_completed":completed}),
        )
    }

    pub(super) fn cancel_all(&self) {
        for job in self.0.lock().unwrap_or_else(|p| p.into_inner()).values() {
            let _ = job.send_command(b'C');
        }
    }
}

pub(super) fn is_control(method: &str) -> bool {
    matches!(
        method,
        METHOD_RENDER_PAUSE
            | METHOD_RENDER_RESUME
            | METHOD_RENDER_CANCEL
            | METHOD_RENDER_PROGRESS
            | METHOD_ARBITER_CREDITS
    )
}

fn owner(req: &RpcRequest) -> String {
    let agent = extract_caller_agent_id(&req.params);
    let (prefix, id) = if agent == crate::lease::ANONYMOUS_AGENT_ID {
        (
            "session",
            req.params["session"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_SESSION),
        )
    } else {
        ("agent", agent)
    };
    if id.len() > 256 {
        return "other:long_identifier".to_owned();
    }
    format!("{prefix}:{id}")
}

/// Estimated bytes are admission charges. Device timestamps are not exposed by
/// the worker, so debit occupied wall time including CPU, sync and queue setup.
#[derive(Default)]
pub(super) struct Ledger {
    clients: BTreeMap<String, RenderCredits>,
    recent: VecDeque<String>,
    retired: u64,
    active: Option<String>,
    waiters: VecDeque<usize>,
}

impl Ledger {
    fn eligible(&mut self, worker_id: usize, has_work: bool) -> bool {
        if !has_work {
            self.waiters.retain(|&i| i != worker_id);
            return false;
        }
        if !self.waiters.contains(&worker_id) {
            self.waiters.push_back(worker_id);
        }
        self.active.is_none() && self.waiters.front() == Some(&worker_id)
    }

    fn reserve(&mut self, owner: &str, bytes: u64) {
        // One device owner at a time. Only inactive accounts can be retired.
        debug_assert!(self.active.is_none());
        self.recent.retain(|key| key != owner);
        if self.recent.len() >= MAX_ACCOUNTS
            && let Some(old) = self.recent.pop_front()
        {
            self.clients.remove(&old);
            self.retired = self.retired.saturating_add(1);
        }
        self.recent.push_back(owner.to_owned());
        self.active = Some(owner.to_owned());
        self.clients
            .entry(owner.to_owned())
            .or_default()
            .reserved_bytes = bytes;
    }

    pub(super) fn snapshot(&self) -> Value {
        json!({"active_client":self.active, "clients":self.clients, "retired_clients":self.retired,
               "max_clients":MAX_ACCOUNTS, "accounting":"occupied_wall_us_and_estimated_bytes"})
    }

    fn debt(&self, req: &RpcRequest) -> u64 {
        let Some(client) = self.clients.get(&owner(req)) else {
            return 0;
        };
        client.occupied_us / 50_000 + client.charged_bytes / (64 * MIB)
    }
}

pub(super) struct Charge {
    shared: Arc<SharedState>,
    owner: String,
    bytes: u64,
    started: Instant,
}

impl Drop for Charge {
    fn drop(&mut self) {
        let elapsed = self.started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        let mut ledger = self.shared.ledger.lock().unwrap_or_else(|p| p.into_inner());
        let client = ledger.clients.entry(self.owner.clone()).or_default();
        client.occupied_us = client.occupied_us.saturating_add(elapsed);
        client.charged_bytes = client.charged_bytes.saturating_add(self.bytes);
        client.reserved_bytes = 0;
        client.dispatches = client.dispatches.saturating_add(1);
        ledger.active = None;
    }
}

pub(super) fn gpu(req: &RpcRequest) -> bool {
    is_heavy_render_or_solver_method(&req.method)
        // Python coerces arbitrary JSON values to bool. Every non-null,
        // non-false parameter must reserve the device conservatively.
        || (req.method == METHOD_VERIFY
            && !matches!(req.params["radiance_probe"], Value::Null | Value::Bool(false)))
}

// Acquire the device before dispatch. Other workers can still dequeue CPU-only
// session heads. Never skip an earlier mutation in the same session.
pub(super) fn pop(
    state: &mut SchedulerState,
    shared: &Arc<SharedState>,
    worker_id: usize,
    now: Instant,
) -> Option<(DispatchJob, Option<Charge>)> {
    if !shared.fair_gpu {
        return FairScheduler::pop_next_locked(state, now, None, true).map(|job| (job, None));
    }
    let mut ledger = shared.ledger.lock().unwrap_or_else(|p| p.into_inner());
    let has_work = state
        .queues
        .values()
        .any(|q| q.front().is_some_and(|j| gpu(&j.request)));
    let available = ledger.eligible(worker_id, has_work);
    let job = FairScheduler::pop_next_locked(state, now, Some(&ledger), available)?;
    let charge = if gpu(&job.request) {
        let owner = owner(&job.request);
        let bytes = estimate_request_extra_bytes(&job.request.method, &job.request.params);
        ledger.waiters.pop_front();
        ledger.reserve(&owner, bytes);
        Some(Charge {
            owner,
            bytes,
            shared: shared.clone(),
            started: now,
        })
    } else {
        None
    };
    Some((job, charge))
}

pub(super) fn eligible(job: &DispatchJob, available: bool) -> bool {
    available || !gpu(&job.request)
}

pub(super) fn cost(ledger: Option<&Ledger>, job: &DispatchJob) -> u64 {
    if gpu(&job.request)
        && let Some(ledger) = ledger
    {
        ledger.debt(&job.request)
    } else {
        0
    }
}

fn check_cancel(file: &ControlFile) -> Result<(), RpcError> {
    if file.read()?[0] == b'C' {
        return Err(RpcError::new(
            ERR_RENDER_CANCELLED,
            "Render cancelled before dispatch",
        ));
    }
    Ok(())
}

impl WorkerDispatcher {
    pub(super) fn start_snapshot_render(
        &mut self,
        job: &DispatchJob,
        dequeued_at: Instant,
        charge: Option<Charge>,
    ) -> Result<(), RpcError> {
        let charge = charge.ok_or_else(|| {
            RpcError::invalid_params("isolate_render requires ALBEDO_FAIR_GPU=1 on the daemon")
        })?;
        let reply = job
            .reply_tx
            .clone()
            .ok_or_else(|| RpcError::invalid_params("render requires a response"))?;
        let control = self.shared.jobs.lookup(&job.request.params)?;
        check_cancel(&control)?;
        let params = &job.request.params;
        let session = extract_session_id(params);
        let snapshot = control.dir.join("scene.blend");
        let export = RpcRequest::new(
            1,
            METHOD_EXPORT,
            json!({
                "session":session, "format":"blend", "output_path":snapshot, "_snapshot":true
            }),
        );
        let reservation = self.enforce_memory_admission(METHOD_RENDER, params)?;
        if !self.pool.has_spillover_memory_headroom() {
            return Err(RpcError::memory_budget(
                "insufficient headroom for snapshot worker",
                json!({"deferred":true}),
            ));
        }

        let pool = self.pool.clone();
        let socket_path = next_worker_socket_path();
        let pid = Arc::new(AtomicU32::new(0));
        // A Starting slot counts towards the pool limit and footprint, but has
        // no routable project key, sessions or independent dispatch queue.
        let slot_id = {
            let mut inner = pool.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.shutting_down || inner.slots.len() >= pool.config.max_workers {
                return Err(RpcError::worker_unavailable(
                    "isolated render needs a free worker slot",
                ));
            }
            let id = inner.next_slot_id;
            inner.next_slot_id = id.saturating_add(1);
            inner.slots.insert(
                id,
                WorkerSlot {
                    id,
                    is_shared: false,
                    project_key: None,
                    blend_path: None,
                    sessions: BTreeSet::new(),
                    state: SlotState::Starting,
                    worker_pid: pid.clone(),
                    in_flight: Arc::new(AtomicUsize::new(1)),
                    heavy_in_flight: Arc::new(AtomicUsize::new(1)),
                    last_used_ms: Arc::new(AtomicU64::new(self.shared.elapsed_ms())),
                    scheduler: Arc::new(FairScheduler::new(self.shared.clone())),
                    socket_path: socket_path.clone(),
                    thread: None,
                },
            );
            id
        };
        let mut slot_guard = SlotReservationGuard {
            pool: &pool,
            slot_id: Some(slot_id),
        };
        let export_reservation = self.enforce_memory_admission(METHOD_EXPORT, &export.params)?;
        let exported = self.supervisor.forward(&export)?;
        drop(export_reservation);
        if let Some(e) = exported.error {
            return Err(e);
        }
        let metadata = exported
            .result
            .ok_or_else(|| RpcError::internal("snapshot export returned no metadata"))?;
        if metadata["scene_name"].as_str().is_none_or(str::is_empty)
            || !metadata["scene_revision"].is_u64()
        {
            return Err(RpcError::internal(
                "snapshot export missing source scene or revision",
            ));
        }
        let size = fs::metadata(&snapshot).map_err(io_error)?.len();
        if size == 0 || metadata["bytes"].as_u64() != Some(size) {
            return Err(RpcError::internal("snapshot export incomplete"));
        }
        check_cancel(&control)?;
        // Protect the pool during process launch and deserialization, then
        // replace the estimate with the observed worker footprint.
        let observed = pool.pool_summary().0.total_phys_footprint_bytes;
        let startup = pool
            .memory_reservations
            .try_admit(
                &pool.memory_guard,
                observed,
                size.saturating_add(384 * MIB),
                false,
            )
            .2
            .ok_or_else(|| {
                RpcError::memory_budget(
                    "insufficient memory to open snapshot",
                    json!({"deferred":true}),
                )
            })?;

        let request = job.request.clone();
        let enqueued_at = job.enqueued_at;
        let owner = pool.clone();
        let mut inner = pool.inner.lock().unwrap_or_else(|p| p.into_inner());
        let slot = inner
            .slots
            .get_mut(&slot_id)
            .ok_or_else(|| RpcError::worker_unavailable("daemon shutting down"))?;
        let handle = thread::Builder::new()
            .name(format!("albedo-snapshot-{slot_id}"))
            .spawn(move || {
                let slot_guard = SlotReservationGuard {
                    pool: &owner,
                    slot_id: Some(slot_id),
                };
                let mut supervisor = WorkerSupervisor::new(
                    slot_id,
                    owner.config.worker_command.clone(),
                    socket_path,
                    owner.config.ready_timeout,
                    owner.config.request_timeout,
                    owner.config.verbose,
                    owner.memory_guard.system_total_ram_bytes(),
                    owner.shared.clone(),
                    pid,
                );
                let result = (|| -> Result<RpcResponse, RpcError> {
                    check_cancel(&control)?;
                    supervisor
                        .start_initial()
                        .map_err(|e| RpcError::worker_unavailable(e.to_string()))?;
                    check_cancel(&control)?;
                    let client = supervisor.client.as_mut().ok_or_else(|| {
                        RpcError::worker_unavailable("snapshot worker disconnected")
                    })?;
                    // A restarted worker has no snapshot. Never retry a render on an
                    // empty process after a connection loss.
                    client
                        .call(
                            METHOD_SESSION_OPEN,
                            json!({"session":session,"blend_path":snapshot,"reset":true,
                                "_snapshot":true, "scene_name":metadata["scene_name"]}),
                        )
                        .map_err(|err| match err {
                            ProtoError::Rpc(e) => e,
                            other => RpcError::worker_unavailable(other.to_string()),
                        })?;
                    drop(startup);
                    let observed = owner
                        .pool_summary()
                        .0
                        .total_phys_footprint_bytes
                        .saturating_add(owner.memory_reservations.current_reserved_bytes());
                    if matches!(
                        owner.memory_guard.check_admission(observed, 0),
                        AdmissionDecision::Reject { .. }
                    ) {
                        return Err(RpcError::memory_budget(
                            "snapshot worker exceeded hard watermark",
                            json!({"deferred":true,"current_bytes":observed}),
                        ));
                    }
                    check_cancel(&control)?;
                    let mut response = client.send_raw(&request).map_err(|err| match err {
                        ProtoError::Rpc(e) => e,
                        other => RpcError::worker_unavailable(other.to_string()),
                    })?;
                    if let Some(result) = response.result.as_mut() {
                        result["scene_revision"] = metadata["scene_revision"].clone();
                        result["snapshot_bytes"] = json!(size);
                        result["isolate_render"] = json!(true);
                    }
                    Ok(response)
                })();
                drop(supervisor);
                drop(reservation);
                drop(slot_guard);
                drop(charge);
                let shared = &owner.shared;
                shared.record_timing(
                    &session,
                    METHOD_RENDER,
                    enqueued_at,
                    dequeued_at,
                    Instant::now(),
                );
                shared.active_requests.fetch_sub(1, Ordering::AcqRel);
                let response = result
                    .unwrap_or_else(|err| RpcResponse::err(request.id.unwrap_or(RpcId::Null), err));
                let _ = reply.send(response);
            })
            .map_err(io_error)?;
        slot.thread = Some(handle);
        slot_guard.disarm();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_rejects_late_control_and_rolls_back_racing_command() {
        for command in [b'C', b'P', b'R'] {
            let file = ControlFile::create().unwrap();
            file.file.lock().unwrap();
            // Complete tracing between the initial status read and command write.
            let before = file.read().unwrap();
            file.file.write_all_at(b"R00000064D", 1).unwrap();
            assert!(file.update_command(command, before).is_err());
            file.file.unlock().unwrap();
            assert_eq!(&file.read().unwrap()[..11], b"RR00000064D");
            assert!(file.send_command(command).is_err());
            assert_eq!(&file.read().unwrap()[..11], b"RR00000064D");
        }
    }

    #[test]
    fn probe_classification_covers_truthy_non_boolean_input() {
        for probe in [
            json!(true),
            json!(1),
            json!("true"),
            json!([1]),
            json!({"mode":"lit"}),
        ] {
            assert!(gpu(&RpcRequest::new(
                1,
                METHOD_VERIFY,
                json!({"radiance_probe":probe})
            )));
        }
        assert!(!gpu(&RpcRequest::new(1, METHOD_VERIFY, json!({}))));
        assert!(!gpu(&RpcRequest::new(
            1,
            METHOD_VERIFY,
            json!({"radiance_probe":false})
        )));
    }

    #[test]
    fn ledger_bounds_recent_accounts_and_long_names() {
        let mut ledger = Ledger::default();
        for n in 0..MAX_ACCOUNTS {
            ledger.reserve(&format!("agent:{n}"), 1);
            ledger.active = None;
        }
        ledger.reserve("agent:0", 2);
        ledger.active = None;
        ledger.reserve("agent:new", 3);
        assert_eq!(ledger.clients.len(), MAX_ACCOUNTS);
        assert!(ledger.clients.contains_key("agent:0"));
        assert!(!ledger.clients.contains_key("agent:1"));
        assert_eq!(ledger.retired, 1);
        assert_eq!(
            owner(&RpcRequest::new(
                1,
                METHOD_RENDER,
                json!({"agent_id":"x".repeat(257)})
            )),
            "other:long_identifier"
        );
    }
}
