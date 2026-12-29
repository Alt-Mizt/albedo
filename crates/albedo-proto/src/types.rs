//! Strongly typed parameter and response models for Albedo RPC methods.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Canonical worker and control-plane JSON-RPC method names.
pub const METHOD_PING: &str = "ping";
pub const METHOD_HEALTH: &str = "health";
pub const METHOD_SESSION_OPEN: &str = "session.open";
pub const METHOD_SESSION_CLOSE: &str = "session.close";
pub const METHOD_SCENE_INSPECT: &str = "scene.inspect";
pub const METHOD_SCENE_APPLY_IR: &str = "scene.apply_ir";
pub const METHOD_VERIFY: &str = "verify";
pub const METHOD_SOLVE_LIGHTING: &str = "solve_lighting";
pub const METHOD_SOLVE_CONSTRAINTS: &str = "solve_constraints";
pub const METHOD_RENDER: &str = "render";
pub const METHOD_RENDER_CANCEL: &str = "render.cancel";
pub const METHOD_RENDER_PAUSE: &str = "render.pause";
pub const METHOD_RENDER_RESUME: &str = "render.resume";
pub const METHOD_RENDER_PROGRESS: &str = "render.progress";
pub const METHOD_ARBITER_CREDITS: &str = "arbiter.credits";
pub const ERR_RENDER_CANCELLED: i32 = -32800;
pub const METHOD_RENDER_ROI: &str = "render_roi";
pub const METHOD_RENDER_TURBO: &str = "render.turbo";
pub const METHOD_BRANCH_SNAPSHOT: &str = "branch.snapshot";
pub const METHOD_BRANCH_CHECKOUT: &str = "branch.checkout";
pub const METHOD_BRANCH_DIFF: &str = "branch.diff";
pub const METHOD_BRANCH_BISECT: &str = "branch.bisect";
pub const METHOD_EXPORT: &str = "export";
pub const METHOD_LEASE_ACQUIRE: &str = "lease.acquire";
pub const METHOD_LEASE_RELEASE: &str = "lease.release";
pub const METHOD_LEASE_LIST: &str = "lease.list";
pub const METHOD_SCENE_SKELETON: &str = "scene.skeleton";
pub const METHOD_SCENE_IMPACT: &str = "scene.impact";
pub const METHOD_AGENT_OPTIMIZE_UNTIL: &str = "agent.optimize_until";
pub const METHOD_RENDER_SEQUENCE: &str = "render.sequence";
pub const METHOD_RENDER_LOOKDEV: &str = "render.lookdev";
pub const METHOD_SCENE_MEMORY_AUDIT: &str = "scene.memory_audit";
pub const METHOD_SCENE_COMPRESS: &str = "scene.compress";
pub const METHOD_SOLVE_DIFFERENTIABLE: &str = "solve.differentiable";
pub const METHOD_RENDER_RELIGHT_BATCH: &str = "render.relight_batch";
pub const METHOD_RENDER_RESIDUAL_EDIT: &str = "render.residual_edit";

/// Control-plane status and store methods intercepted by the Rust arbiter.
pub const METHOD_ARBITER_STATUS: &str = "arbiter.status";
pub const METHOD_ALBEDO_STATUS: &str = "albedo.status";
pub const METHOD_STORE_COMMITS: &str = "store.commits";
pub const METHOD_STORE_DIFF: &str = "store.diff";
pub const METHOD_STORE_GC: &str = "store.gc";
pub const METHOD_GC: &str = "gc";
pub const METHOD_MEMORY_EVICT: &str = "memory.evict";

/// Default session identifier when omitted.
pub const DEFAULT_SESSION: &str = "default";
/// Default collaborative lease TTL in seconds.
pub const DEFAULT_LEASE_TTL_SECS: f64 = 60.0;
/// Default ASTC block footprint for `scene.compress` KTX2 sidecar generation.
pub const DEFAULT_ASTC_BLOCK_SIZE: &str = "4x4";

/// Memory pressure tier determined by the arbiter watermarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPressure {
    Normal,
    SoftExceeded,
    HardExceeded,
}

/// Real-time physical memory telemetry for the daemon, supervised worker, and active child helpers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryStatus {
    pub daemon_phys_footprint_bytes: u64,
    pub worker_phys_footprint_bytes: u64,
    /// Sum of physical footprints of active child helper processes (e.g. `albedo-metalfx serve`).
    #[serde(default)]
    pub helper_phys_footprint_bytes: u64,
    pub total_phys_footprint_bytes: u64,
    pub system_total_ram_bytes: u64,
    pub usage_pct: f64,
    pub soft_watermark_pct: f64,
    pub hard_watermark_pct: f64,
    pub soft_limit_bytes: u64,
    pub hard_limit_bytes: u64,
    pub pressure: MemoryPressure,
}

/// Request latency summary reported by the arbiter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LatencyStats {
    pub count: u64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
}

/// Per-RPC timing breakdown from enqueue to completion in milliseconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RpcTimingTelemetry {
    pub queue_wait_ms: f64,
    pub exec_ms: f64,
    pub total_ms: f64,
}

/// Per-session service-ratio and interactive edit latency telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SessionStats {
    pub requests: u64,
    pub total_exec_ms: f64,
    pub avg_exec_ms: f64,
    pub edit_p95_ms: f64,
    pub max_wait_ms: f64,
    /// Ratio of this session's average service time to the fastest active session (`>= 1.0`).
    pub fairness_ratio: f64,
}

/// Summary of the bounded multi-worker Blender process pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct WorkerPoolSummary {
    pub active_workers: usize,
    pub max_workers: usize,
    pub total_workers_phys_footprint_bytes: u64,
}

/// Worker process isolation mode requested when opening a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SessionIsolation {
    #[default]
    Shared,
    Private,
}

/// Combined status snapshot returned by `arbiter.status` / `albedo.status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArbiterStatus {
    pub ok: bool,
    pub daemon_pid: u32,
    pub worker_pid: Option<u32>,
    pub worker_restarts: u64,
    pub socket_path: String,
    pub uptime_secs: f64,
    pub total_requests: u64,
    pub active_requests: usize,
    pub rejected_memory_requests: u64,
    pub evictions_triggered: u64,
    pub active_sessions: Vec<String>,
    pub memory: MemoryStatus,
    /// End-to-end (`enqueued_at -> completed_at`) latency percentiles.
    pub latency: LatencyStats,
    /// Rolling p95 queue wait delay (`enqueued_at -> dequeued_at`) in milliseconds.
    #[serde(default)]
    pub queue_wait_p95_ms: f64,
    /// Most recently completed RPC's queue wait delay in milliseconds.
    #[serde(default)]
    pub queue_wait_ms: f64,
    /// Most recently completed RPC's worker execution duration in milliseconds.
    #[serde(default)]
    pub exec_ms: f64,
    /// Most recently completed RPC's end-to-end total duration in milliseconds.
    #[serde(default)]
    pub total_ms: f64,
    /// Rolling queue wait latency distribution (`enqueued_at -> dequeued_at`).
    #[serde(default)]
    pub queue_wait_latency: LatencyStats,
    /// Rolling worker execution latency distribution (`dequeued_at -> completed_at`).
    #[serde(default)]
    pub exec_latency: LatencyStats,
    /// Total read-only arbiter cache hits (`scene.skeleton` / `scene.inspect`) that bypassed Blender.
    #[serde(default)]
    pub read_cache_hits: u64,
    /// Total RPC requests enqueued through the fair per-session scheduler.
    #[serde(default)]
    pub scheduler_fair_enqueued: u64,
    /// Total superseded `render.lookdev` preview requests coalesced before dispatch.
    #[serde(default)]
    pub coalesced_requests: u64,
    /// Current number of requests waiting in the fair scheduler queues.
    #[serde(default)]
    pub queued_requests: usize,
    /// Total times an interruptible `render.sequence` yielded between frame chunks for another session.
    #[serde(default)]
    pub interrupted_sequences: u64,
    /// Per-session request counts, service times, edit p95 latency, max wait, and fairness ratio.
    #[serde(default)]
    pub sessions_stats: BTreeMap<String, SessionStats>,
    /// Slowest-to-fastest average service time ratio across active sessions (`>= 1.0`).
    #[serde(default)]
    pub fairness_ratio: f64,
    /// Summary of the bounded multi-worker pool.
    #[serde(default)]
    pub worker_pool: WorkerPoolSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_health: Option<Value>,
    pub store_commits: usize,
}

/// Parameters for `session.open`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionOpenParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend_path: Option<String>,
    #[serde(default = "default_true")]
    pub reset: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isolation: Option<SessionIsolation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
}

/// Parameters for `session.close`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCloseParams {
    #[serde(default = "default_session_string")]
    pub session: String,
}

/// Parameters for `scene.inspect`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneInspectParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default = "default_true")]
    pub include_materials: bool,
}

/// Parameters for `scene.apply_ir`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneApplyIrParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    pub ops: Vec<Value>,
}

/// Parameters for `scene.skeleton`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneSkeletonParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_objects: Option<usize>,
}

/// Parameters for `scene.impact`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneImpactParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<String>,
}

/// Parameters for `verify`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifyParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checks: Option<Vec<String>>,
    #[serde(default)]
    pub ground_z: f64,
    #[serde(default)]
    pub radiance_probe: bool,
}

/// Parameters for `solve_lighting`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveLightingParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lights: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_exr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_weights: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub res: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_samples: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidates: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region_mask: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_weight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_weight: Option<f64>,
    #[serde(default)]
    pub apply_solution: bool,
}

/// Target geometric metric for `solve_constraints`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstraintTarget {
    pub metric: String,
    pub value: f64,
}

/// Tunable parameter bound for `solve_constraints`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstraintParam {
    pub kind: String,
    pub target: String,
    pub min: f64,
    pub max: f64,
}

/// Parameters for `solve_constraints`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveConstraintsParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    pub object: String,
    pub targets: Vec<ConstraintTarget>,
    pub params: Vec<ConstraintParam>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iters: Option<u32>,
}

/// Parameters for `render`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub res: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u32>,
    pub output_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curve_shape: Option<String>,
    #[serde(default)]
    pub shm_out: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upscale_factor: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inprocess_metalfx: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shm_direct: Option<bool>,
}

/// An opt-in extension that preserves source compatibility for RenderParams.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CooperativeRenderParams {
    #[serde(flatten)]
    pub render: RenderParams,
    pub agent_id: String,
    pub job_id: String,
    pub yield_every_samples: u32,
    #[serde(default)]
    pub isolate_render: bool,
}

/// Identify one live render. Identity fields have the same trust model as leases.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RenderControlParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default)]
    pub agent_id: String,
    pub job_id: String,
}

/// Device occupancy is charged in wall microseconds and estimated allocation bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderCredits {
    pub occupied_us: u64,
    pub charged_bytes: u64,
    pub reserved_bytes: u64,
    pub dispatches: u64,
}

/// Parameters for `render_roi`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderRoiParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    pub object: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub res: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u32>,
    pub output_path: String,
    #[serde(default)]
    pub shm_out: bool,
}

/// Parameters for `render.turbo` (half-res Cycles MetalRT + Apple Silicon MetalFX upscaling).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderTurboParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub res: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jitter_frames: Option<u32>,
    pub output_path: String,
    #[serde(default)]
    pub shm_out: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curve_shape: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_pipeline: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_history: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_history: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upscale_factor: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inprocess_metalfx: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shm_direct: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subframes: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refine_fraction: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refine_samples: Option<u32>,
}

/// Parameters for `render.sequence` (multi-frame temporal MetalFX orbit sequence).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderSequenceParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub res: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbit_deg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_samples: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    pub output_dir: String,
    #[serde(default)]
    pub shm_out: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_pipeline: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curve_shape: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_frames: Option<u32>,
}

/// Parameters for `render.lookdev` (fast EEVEE Next Metal lookdev frame or multi-angle turntable).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderLookdevParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub res: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angles: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_dir: Option<String>,
    #[serde(default)]
    pub shm_out: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raytracing: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hair_lod: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jpeg_quality: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persistent_preview: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inprocess_upscale: Option<bool>,
}

/// Parameters for `render.relight_batch` (forward linear multi-rig relighting batch).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderRelightBatchParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub res: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<u32>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "weights_path"
    )]
    pub weights_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "out_dir")]
    pub output_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_frames: Option<bool>,
}

/// Parameters for `render.residual_edit` (correlated Residual Path Integral edit render).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderResidualEditParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub res: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_samples: Option<u32>,
    #[serde(default)]
    pub ops: Vec<Value>,
    #[serde(alias = "out")]
    pub output_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compare_ref: Option<bool>,
}

/// Parameters for `scene.memory_audit` (scene datablock memory breakdown).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneMemoryAuditParams {
    #[serde(default = "default_session_string")]
    pub session: String,
}

/// Parameters for `scene.compress` (scene memory reclamation via deduplication, downscaling, and purging).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneCompressParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dedup_meshes: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tex_res: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purge_orphans: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curve_shape: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub astc_sidecars: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub astc_block_size: Option<String>,
}

impl SceneCompressParams {
    /// Return the configured ASTC block size, defaulting to `"4x4"`.
    pub fn resolved_astc_block_size(&self) -> &str {
        self.astc_block_size
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_ASTC_BLOCK_SIZE)
    }
}

/// Parameters for `solve.differentiable` (visual inverse rendering parameter solver).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveDifferentiableParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    pub target_image: String,
    pub parameters: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub res: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub apply: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prb_max_mem_mb: Option<u32>,
}

/// Parameters for `branch.snapshot`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchSnapshotParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default)]
    pub label: String,
}

/// Parameters for `branch.checkout`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchCheckoutParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    pub commit_id: String,
}

/// Parameters for `branch.diff`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchDiffParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    pub from: String,
    pub to: String,
}

/// Parameters for `branch.bisect`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchBisectParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    pub commits: Vec<String>,
    pub oracle_code: String,
}

/// Parameters for `export`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    pub format: String,
    pub output_path: String,
}

/// Parameters for `lease.acquire`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeaseAcquireParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    pub agent_id: String,
    pub objects: Vec<String>,
    #[serde(default = "default_lease_ttl_secs")]
    pub ttl_secs: f64,
}

/// Parameters for `lease.release`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeaseReleaseParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    pub agent_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objects: Option<Vec<String>>,
}

/// Parameters for `lease.list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeaseListParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
}

/// Active lease descriptor returned by `lease.list` and conflict reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeaseConflict {
    pub session: String,
    pub object: String,
    pub owner: String,
    pub remaining_secs: f64,
}

/// Active lease entry returned by `lease.list`.
pub type LeaseEntry = LeaseConflict;

/// Result returned by `lease.acquire`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeaseAcquireResult {
    pub ok: bool,
    pub session: String,
    pub agent_id: String,
    pub acquired: Vec<String>,
    pub expires_in_secs: f64,
}

/// Result returned by `lease.release`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeaseReleaseResult {
    pub ok: bool,
    pub session: String,
    pub agent_id: String,
    pub released: Vec<String>,
}

/// Result returned by `lease.list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeaseListResult {
    pub ok: bool,
    pub leases: Vec<LeaseEntry>,
}

/// Parameters for `agent.optimize_until`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeUntilParams {
    #[serde(default = "default_session_string")]
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground_z: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checks: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub targets: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iters: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollback_on_fail: Option<bool>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

fn default_session_string() -> String {
    DEFAULT_SESSION.to_owned()
}

const fn default_lease_ttl_secs() -> f64 {
    DEFAULT_LEASE_TTL_SECS
}

const fn default_true() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_params_round_trip() {
        let verify = VerifyParams {
            session: "s1".into(),
            camera: Some("MainCam".into()),
            checks: Some(vec!["geometry".into(), "grounding".into()]),
            ground_z: -0.25,
            radiance_probe: true,
        };
        let encoded = serde_json::to_string(&verify).expect("serialize");
        let decoded: VerifyParams = serde_json::from_str(&encoded).expect("deserialize");
        assert_eq!(decoded, verify);

        let solve = SolveLightingParams {
            session: "s2".into(),
            agent_id: Some("agent_lit".into()),
            camera: None,
            lights: Some(vec!["Key".into(), "Rim".into()]),
            target_exr: None,
            target_weights: Some(vec![1.4, 0.4]),
            res: Some([512, 384]),
            basis_samples: Some(16),
            candidates: Some(512),
            region_mask: None,
            min_weight: Some(0.0),
            max_weight: Some(5.0),
            apply_solution: true,
        };
        let s_enc = serde_json::to_string(&solve).expect("serialize");
        let s_dec: SolveLightingParams = serde_json::from_str(&s_enc).expect("deserialize");
        assert_eq!(s_dec, solve);

        let lease_acq: LeaseAcquireParams =
            serde_json::from_str(r#"{"agent_id":"agent_a","objects":["Hero","Key"]}"#)
                .expect("deserialize lease acquire defaults");
        assert_eq!(lease_acq.session, DEFAULT_SESSION);
        assert_eq!(lease_acq.ttl_secs, DEFAULT_LEASE_TTL_SECS);
        assert_eq!(lease_acq.objects, vec!["Hero", "Key"]);

        let opt: OptimizeUntilParams = serde_json::from_str(
            r#"{"session":"s3","agent_id":"a1","object":"Hero","max_iters":8,"custom_tol":0.01}"#,
        )
        .expect("deserialize optimize_until");
        assert_eq!(opt.session, "s3");
        assert_eq!(opt.agent_id.as_deref(), Some("a1"));
        assert_eq!(opt.object.as_deref(), Some("Hero"));
        assert_eq!(opt.max_iters, Some(8));
        assert_eq!(opt.extra.get("custom_tol"), Some(&serde_json::json!(0.01)));

        let render: RenderParams =
            serde_json::from_str(r#"{"output_path":"out.png"}"#).expect("render defaults");
        assert!(!render.shm_out);
        let render_shm: RenderParams =
            serde_json::from_str(r#"{"output_path":"out.png","shm_out":true}"#)
                .expect("render shm_out");
        assert!(render_shm.shm_out);
    }

    #[test]
    fn render_turbo_params_round_trip() {
        assert_eq!(METHOD_RENDER_TURBO, "render.turbo");

        let minimal: RenderTurboParams =
            serde_json::from_str(r#"{"output_path":"turbo.png"}"#).expect("turbo defaults");
        assert_eq!(minimal.session, DEFAULT_SESSION);
        assert_eq!(minimal.output_path, "turbo.png");
        assert!(!minimal.shm_out);
        assert!(minimal.camera.is_none());
        assert!(minimal.res.is_none());
        assert!(minimal.samples.is_none());
        assert!(minimal.scale.is_none());
        assert!(minimal.mode.is_none());
        assert!(minimal.jitter_frames.is_none());
        assert!(minimal.curve_shape.is_none());
        assert!(minimal.color_pipeline.is_none());
        assert!(minimal.session_history.is_none());
        assert!(minimal.reset_history.is_none());
        assert!(minimal.subframes.is_none());
        assert!(minimal.refine_fraction.is_none());
        assert!(minimal.refine_samples.is_none());

        let min_json = serde_json::to_value(&minimal).expect("serialize minimal turbo");
        assert!(min_json.get("color_pipeline").is_none());
        assert!(min_json.get("session_history").is_none());
        assert!(min_json.get("reset_history").is_none());
        assert!(min_json.get("subframes").is_none());
        assert!(min_json.get("refine_fraction").is_none());
        assert!(min_json.get("refine_samples").is_none());

        let full = RenderTurboParams {
            session: "studio".into(),
            camera: Some("HeroCam".into()),
            res: Some([1280, 960]),
            samples: Some(16),
            scale: Some(0.5),
            mode: Some("denoised".into()),
            jitter_frames: Some(2),
            output_path: "/tmp/turbo_out.png".into(),
            shm_out: true,
            curve_shape: Some("RIBBONS".into()),
            color_pipeline: Some("fast_agx".into()),
            session_history: Some(true),
            reset_history: Some(false),
            upscale_factor: Some(2.0),
            inprocess_metalfx: Some(true),
            shm_direct: Some(true),
            subframes: Some(4),
            refine_fraction: Some(0.30),
            refine_samples: Some(32),
        };
        let encoded = serde_json::to_string(&full).expect("serialize render turbo");
        let decoded: RenderTurboParams =
            serde_json::from_str(&encoded).expect("deserialize render turbo");
        assert_eq!(decoded, full);
    }

    #[test]
    fn milestone4_rpc_params_round_trip() {
        assert_eq!(METHOD_RENDER_SEQUENCE, "render.sequence");
        assert_eq!(METHOD_RENDER_LOOKDEV, "render.lookdev");
        assert_eq!(METHOD_SCENE_MEMORY_AUDIT, "scene.memory_audit");
        assert_eq!(METHOD_SCENE_COMPRESS, "scene.compress");
        assert_eq!(METHOD_SOLVE_DIFFERENTIABLE, "solve.differentiable");

        // 1) render.sequence
        let seq_min: RenderSequenceParams =
            serde_json::from_str(r#"{"output_dir":"/tmp/seq"}"#).expect("sequence defaults");
        assert_eq!(seq_min.session, DEFAULT_SESSION);
        assert_eq!(seq_min.output_dir, "/tmp/seq");
        assert!(!seq_min.shm_out);
        assert!(seq_min.frames.is_none());
        assert!(seq_min.color_pipeline.is_none());
        assert!(seq_min.checkpoint_frames.is_none());

        let seq_full = RenderSequenceParams {
            session: "orbit".into(),
            camera: Some("OrbitCam".into()),
            res: Some([1280, 960]),
            frames: Some(12),
            orbit_deg: Some(90.0),
            warmup_samples: Some(16),
            samples: Some(4),
            scale: Some(0.5),
            mode: Some("denoised".into()),
            output_dir: "/tmp/orbit_seq".into(),
            shm_out: true,
            color_pipeline: Some("fast_agx".into()),
            curve_shape: Some("RIBBONS".into()),
            checkpoint_frames: Some(1),
        };
        let seq_enc = serde_json::to_string(&seq_full).expect("serialize sequence");
        let seq_dec: RenderSequenceParams =
            serde_json::from_str(&seq_enc).expect("deserialize sequence");
        assert_eq!(seq_dec, seq_full);

        // 2) render.lookdev
        let lookdev_min: RenderLookdevParams =
            serde_json::from_str(r#"{}"#).expect("lookdev defaults");
        assert_eq!(lookdev_min.session, DEFAULT_SESSION);
        assert!(!lookdev_min.shm_out);
        assert!(lookdev_min.output_path.is_none());
        assert!(lookdev_min.output_dir.is_none());
        assert!(lookdev_min.angles.is_none());
        assert!(lookdev_min.raytracing.is_none());
        assert!(lookdev_min.hair_lod.is_none());
        assert!(lookdev_min.format.is_none());
        assert!(lookdev_min.jpeg_quality.is_none());
        assert!(lookdev_min.persistent_preview.is_none());
        assert!(lookdev_min.inprocess_upscale.is_none());

        let lookdev_min_val = serde_json::to_value(&lookdev_min).expect("serialize min lookdev");
        assert!(lookdev_min_val.get("hair_lod").is_none());
        assert!(lookdev_min_val.get("format").is_none());
        assert!(lookdev_min_val.get("jpeg_quality").is_none());
        assert!(lookdev_min_val.get("persistent_preview").is_none());
        assert!(lookdev_min_val.get("inprocess_upscale").is_none());

        let lookdev_full = RenderLookdevParams {
            session: "look".into(),
            camera: Some("MainCam".into()),
            res: Some([1280, 960]),
            samples: Some(8),
            angles: Some(vec![0.0, 60.0, 120.0, 180.0, 240.0, 300.0]),
            scale: Some(1.0),
            output_path: None,
            output_dir: Some("/tmp/lookdev_turn".into()),
            shm_out: true,
            raytracing: Some(false),
            hair_lod: Some("fast".into()),
            format: Some("jpeg".into()),
            jpeg_quality: Some(0.92),
            persistent_preview: Some(true),
            inprocess_upscale: Some(true),
        };
        let lookdev_enc = serde_json::to_string(&lookdev_full).expect("serialize lookdev");
        let lookdev_dec: RenderLookdevParams =
            serde_json::from_str(&lookdev_enc).expect("deserialize lookdev");
        assert_eq!(lookdev_dec, lookdev_full);

        // 3) scene.memory_audit
        let audit_min: SceneMemoryAuditParams =
            serde_json::from_str(r#"{}"#).expect("memory audit defaults");
        assert_eq!(audit_min.session, DEFAULT_SESSION);
        let audit_full = SceneMemoryAuditParams {
            session: "heavy".into(),
        };
        let audit_enc = serde_json::to_string(&audit_full).expect("serialize audit");
        let audit_dec: SceneMemoryAuditParams =
            serde_json::from_str(&audit_enc).expect("deserialize audit");
        assert_eq!(audit_dec, audit_full);

        // 4) scene.compress
        let comp_min: SceneCompressParams =
            serde_json::from_str(r#"{}"#).expect("compress defaults");
        assert_eq!(comp_min.session, DEFAULT_SESSION);
        assert!(comp_min.agent_id.is_none());
        assert!(comp_min.dedup_meshes.is_none());
        assert!(comp_min.max_tex_res.is_none());
        assert!(comp_min.purge_orphans.is_none());
        assert!(comp_min.curve_shape.is_none());
        assert!(comp_min.astc_sidecars.is_none());
        assert!(comp_min.astc_block_size.is_none());
        assert_eq!(comp_min.resolved_astc_block_size(), DEFAULT_ASTC_BLOCK_SIZE);

        let comp_full = SceneCompressParams {
            session: "heavy".into(),
            agent_id: Some("agent_mem".into()),
            dedup_meshes: Some(true),
            max_tex_res: Some(2048),
            purge_orphans: Some(true),
            curve_shape: Some("RIBBONS".into()),
            astc_sidecars: Some(true),
            astc_block_size: Some("4x4".into()),
        };
        let comp_enc = serde_json::to_string(&comp_full).expect("serialize compress");
        let comp_dec: SceneCompressParams =
            serde_json::from_str(&comp_enc).expect("deserialize compress");
        assert_eq!(comp_dec, comp_full);

        // 5) solve.differentiable
        let diff_min: SolveDifferentiableParams = serde_json::from_str(
            r#"{"target_image":"/tmp/ref.png","parameters":[{"kind":"light_energy","target":"Key","min":10,"max":500}]}"#,
        )
        .expect("solve diff minimal");
        assert_eq!(diff_min.session, DEFAULT_SESSION);
        assert_eq!(diff_min.target_image, "/tmp/ref.png");
        assert!(diff_min.parameters.is_array());
        assert!(diff_min.apply.is_none());
        assert!(diff_min.seed.is_none());
        assert!(diff_min.backend.is_none());
        assert!(diff_min.prb_max_mem_mb.is_none());

        let diff_full = SolveDifferentiableParams {
            session: "inv".into(),
            agent_id: Some("agent_diff".into()),
            target_image: "/tmp/ref.png".into(),
            parameters: serde_json::json!([
                {"kind": "light_energy", "target": "Key", "min": 10.0, "max": 500.0},
                {"kind": "material_roughness", "target": "HeroMat", "min": 0.05, "max": 0.95}
            ]),
            max_steps: Some(24),
            res: Some([160, 120]),
            mode: Some("hybrid".into()),
            apply: Some(true),
            camera: Some("HeroCam".into()),
            seed: Some(42),
            backend: Some("prb".into()),
            prb_max_mem_mb: Some(256),
        };
        let diff_enc = serde_json::to_string(&diff_full).expect("serialize solve diff");
        let diff_dec: SolveDifferentiableParams =
            serde_json::from_str(&diff_enc).expect("deserialize solve diff");
        assert_eq!(diff_dec, diff_full);
    }

    #[test]
    fn memory_status_serializes_cleanly() {
        let status = MemoryStatus {
            daemon_phys_footprint_bytes: 10_000_000,
            worker_phys_footprint_bytes: 400_000_000,
            helper_phys_footprint_bytes: 25_000_000,
            total_phys_footprint_bytes: 435_000_000,
            system_total_ram_bytes: 8_589_934_592,
            usage_pct: 5.06,
            soft_watermark_pct: 55.0,
            hard_watermark_pct: 72.0,
            soft_limit_bytes: 4_724_464_025,
            hard_limit_bytes: 6_184_752_906,
            pressure: MemoryPressure::Normal,
        };
        let val = serde_json::to_value(&status).expect("to_value");
        assert_eq!(val["pressure"], "normal");
        assert_eq!(val["helper_phys_footprint_bytes"], 25_000_000);
        let back: MemoryStatus = serde_json::from_value(val).expect("from_value");
        assert_eq!(back, status);

        // Legacy MemoryStatus JSON without helper_phys_footprint_bytes deserializes cleanly.
        let legacy: MemoryStatus = serde_json::from_value(serde_json::json!({
            "daemon_phys_footprint_bytes": 10_000_000,
            "worker_phys_footprint_bytes": 400_000_000,
            "total_phys_footprint_bytes": 410_000_000,
            "system_total_ram_bytes": 8_589_934_592u64,
            "usage_pct": 4.77,
            "soft_watermark_pct": 55.0,
            "hard_watermark_pct": 72.0,
            "soft_limit_bytes": 4_724_464_025u64,
            "hard_limit_bytes": 6_184_752_906u64,
            "pressure": "normal"
        }))
        .expect("legacy memory status deserializes");
        assert_eq!(legacy.helper_phys_footprint_bytes, 0);
    }

    #[test]
    fn wave5_proto_extensions_backwards_compatible() {
        // Legacy RenderParams without Wave 5 optional fields omits them on serialization.
        let legacy_render: RenderParams =
            serde_json::from_str(r#"{"output_path":"frame.png"}"#).expect("legacy render");
        assert!(legacy_render.upscale_factor.is_none());
        assert!(legacy_render.inprocess_metalfx.is_none());
        assert!(legacy_render.shm_direct.is_none());
        let legacy_render_val = serde_json::to_value(&legacy_render).expect("ser legacy render");
        assert!(legacy_render_val.get("upscale_factor").is_none());
        assert!(legacy_render_val.get("inprocess_metalfx").is_none());
        assert!(legacy_render_val.get("shm_direct").is_none());

        // Full Wave 5 RenderParams round-trip.
        let full_render = RenderParams {
            session: "tiger".into(),
            camera: Some("MainCam".into()),
            res: Some([1920, 1440]),
            samples: Some(16),
            output_path: "/tmp/tiger.png".into(),
            engine: Some("CYCLES".into()),
            curve_shape: Some("RIBBONS".into()),
            shm_out: true,
            upscale_factor: Some(2.0),
            inprocess_metalfx: Some(true),
            shm_direct: Some(true),
        };
        let encoded = serde_json::to_string(&full_render).expect("ser full render");
        let decoded: RenderParams = serde_json::from_str(&encoded).expect("de full render");
        assert_eq!(decoded, full_render);

        // Legacy ArbiterStatus without Wave 5 telemetry fields deserializes with 0 defaults.
        let legacy_status: ArbiterStatus = serde_json::from_value(serde_json::json!({
            "ok": true,
            "daemon_pid": 100,
            "worker_pid": 101,
            "worker_restarts": 0,
            "socket_path": "/tmp/albedo.sock",
            "uptime_secs": 12.5,
            "total_requests": 10,
            "active_requests": 0,
            "rejected_memory_requests": 0,
            "evictions_triggered": 0,
            "active_sessions": ["default"],
            "memory": {
                "daemon_phys_footprint_bytes": 1024,
                "worker_phys_footprint_bytes": 2048,
                "total_phys_footprint_bytes": 3072,
                "system_total_ram_bytes": 8_589_934_592u64,
                "usage_pct": 0.01,
                "soft_watermark_pct": 55.0,
                "hard_watermark_pct": 72.0,
                "soft_limit_bytes": 4_724_464_025u64,
                "hard_limit_bytes": 6_184_752_906u64,
                "pressure": "normal"
            },
            "latency": { "count": 10, "p50_ms": 1.0, "p95_ms": 2.0, "max_ms": 3.0 },
            "store_commits": 1
        }))
        .expect("legacy arbiter status");
        assert_eq!(legacy_status.queue_wait_p95_ms, 0.0);
        assert_eq!(legacy_status.read_cache_hits, 0);
        assert_eq!(legacy_status.scheduler_fair_enqueued, 0);
        assert_eq!(legacy_status.coalesced_requests, 0);
        assert_eq!(legacy_status.interrupted_sequences, 0);
        assert!(legacy_status.sessions_stats.is_empty());
        assert_eq!(legacy_status.fairness_ratio, 0.0);
        assert_eq!(legacy_status.worker_pool, WorkerPoolSummary::default());
    }

    #[test]
    fn wave7_proto_extensions_round_trip_and_backwards_compatible() {
        assert_eq!(METHOD_RENDER_RELIGHT_BATCH, "render.relight_batch");
        assert_eq!(METHOD_RENDER_RESIDUAL_EDIT, "render.residual_edit");

        let legacy_open: SessionOpenParams =
            serde_json::from_str(r#"{"session":"s1"}"#).expect("legacy session.open");
        assert!(legacy_open.isolation.is_none());
        assert!(legacy_open.project_id.is_none());
        let legacy_open_val = serde_json::to_value(&legacy_open).expect("ser legacy open");
        assert!(legacy_open_val.get("isolation").is_none());
        assert!(legacy_open_val.get("project_id").is_none());

        let priv_open = SessionOpenParams {
            session: "proj_a".into(),
            blend_path: Some("/tmp/a.blend".into()),
            reset: true,
            isolation: Some(SessionIsolation::Private),
            project_id: Some("alpha".into()),
        };
        let priv_val = serde_json::to_value(&priv_open).expect("ser priv open");
        assert_eq!(priv_val["isolation"], serde_json::json!("private"));
        assert_eq!(priv_val["project_id"], serde_json::json!("alpha"));
        let priv_dec: SessionOpenParams = serde_json::from_value(priv_val).expect("de priv open");
        assert_eq!(priv_dec, priv_open);

        let relight = RenderRelightBatchParams {
            session: "lit".into(),
            camera: Some("MainCam".into()),
            res: Some([1280, 960]),
            samples: Some(8),
            count: Some(1024),
            weights_file: Some("/tmp/weights.json".into()),
            output_dir: Some("/tmp/relight_out".into()),
            export_frames: Some(true),
        };
        let relight_dec: RenderRelightBatchParams =
            serde_json::from_str(&serde_json::to_string(&relight).expect("ser relight"))
                .expect("de relight");
        assert_eq!(relight_dec, relight);

        let relight_alias: RenderRelightBatchParams =
            serde_json::from_str(r#"{"out_dir":"/tmp/out","weights_path":"/tmp/w.json"}"#)
                .expect("relight aliases");
        assert_eq!(relight_alias.output_dir.as_deref(), Some("/tmp/out"));
        assert_eq!(relight_alias.weights_file.as_deref(), Some("/tmp/w.json"));

        let residual = RenderResidualEditParams {
            session: "res_s".into(),
            camera: Some("HeroCam".into()),
            res: Some([960, 720]),
            samples: Some(32),
            base_samples: Some(16),
            ops: vec![serde_json::json!({"op":"set_light","object":"Key","energy":500.0})],
            output_path: "/tmp/residual.png".into(),
            compare_ref: Some(true),
        };
        let residual_dec: RenderResidualEditParams =
            serde_json::from_str(&serde_json::to_string(&residual).expect("ser residual"))
                .expect("de residual");
        assert_eq!(residual_dec, residual);
    }

    #[test]
    fn render_lookdev_hair_lod_round_trip() {
        for mode in ["auto", "fast", "off"] {
            let params = RenderLookdevParams {
                session: "fur_scene".into(),
                camera: Some("HeroCam".into()),
                res: Some([1280, 960]),
                samples: Some(8),
                angles: None,
                scale: Some(1.0),
                output_path: Some("/tmp/lookdev.png".into()),
                output_dir: None,
                shm_out: false,
                raytracing: Some(true),
                hair_lod: Some(mode.into()),
                format: None,
                jpeg_quality: None,
                persistent_preview: None,
                inprocess_upscale: None,
            };
            let json_val = serde_json::to_value(&params).expect("serialize lookdev hair_lod");
            assert_eq!(json_val["hair_lod"], serde_json::json!(mode));
            let decoded: RenderLookdevParams =
                serde_json::from_value(json_val).expect("deserialize lookdev hair_lod");
            assert_eq!(decoded, params);
        }

        let without_hair_lod: RenderLookdevParams =
            serde_json::from_str(r#"{"output_path":"/tmp/lookdev.png"}"#)
                .expect("deserialize lookdev without hair_lod");
        assert!(without_hair_lod.hair_lod.is_none());
        let encoded = serde_json::to_value(&without_hair_lod).expect("serialize without hair_lod");
        assert!(encoded.get("hair_lod").is_none());
    }

    #[test]
    fn wave6_proto_extensions_backwards_compatible() {
        // Legacy RenderTurboParams without Wave 6 fields deserializes cleanly and omits them.
        let legacy_turbo: RenderTurboParams =
            serde_json::from_str(r#"{"output_path":"turbo_legacy.png","scale":0.5}"#)
                .expect("legacy turbo");
        assert!(legacy_turbo.subframes.is_none());
        assert!(legacy_turbo.refine_fraction.is_none());
        assert!(legacy_turbo.refine_samples.is_none());
        let legacy_turbo_val = serde_json::to_value(&legacy_turbo).expect("ser legacy turbo");
        assert!(legacy_turbo_val.get("subframes").is_none());
        assert!(legacy_turbo_val.get("refine_fraction").is_none());
        assert!(legacy_turbo_val.get("refine_samples").is_none());

        // Wave 6 RenderTurboParams round-trips with subframes and selective tile refinement.
        let wave6_turbo = RenderTurboParams {
            session: "tiger".into(),
            camera: Some("MainCam".into()),
            res: Some([1920, 1440]),
            samples: Some(8),
            scale: Some(0.5),
            mode: Some("denoised".into()),
            jitter_frames: Some(1),
            output_path: "/tmp/tiger_w6.png".into(),
            shm_out: false,
            curve_shape: None,
            color_pipeline: Some("fast_agx".into()),
            session_history: Some(true),
            reset_history: Some(false),
            upscale_factor: Some(2.0),
            inprocess_metalfx: Some(true),
            shm_direct: Some(true),
            subframes: Some(4),
            refine_fraction: Some(0.30),
            refine_samples: Some(32),
        };
        let turbo_val = serde_json::to_value(&wave6_turbo).expect("ser wave6 turbo");
        assert_eq!(turbo_val["subframes"], serde_json::json!(4));
        assert_eq!(turbo_val["refine_samples"], serde_json::json!(32));
        let turbo_dec: RenderTurboParams =
            serde_json::from_value(turbo_val).expect("de wave6 turbo");
        assert_eq!(turbo_dec, wave6_turbo);

        // Legacy RenderLookdevParams without Wave 6 fields deserializes cleanly and omits them.
        let legacy_lookdev: RenderLookdevParams =
            serde_json::from_str(r#"{"output_path":"look_legacy.png"}"#).expect("legacy lookdev");
        assert!(legacy_lookdev.format.is_none());
        assert!(legacy_lookdev.jpeg_quality.is_none());
        assert!(legacy_lookdev.persistent_preview.is_none());
        assert!(legacy_lookdev.inprocess_upscale.is_none());
        let legacy_lookdev_val = serde_json::to_value(&legacy_lookdev).expect("ser legacy lookdev");
        assert!(legacy_lookdev_val.get("format").is_none());
        assert!(legacy_lookdev_val.get("jpeg_quality").is_none());
        assert!(legacy_lookdev_val.get("persistent_preview").is_none());
        assert!(legacy_lookdev_val.get("inprocess_upscale").is_none());

        // Wave 6 RenderLookdevParams round-trips across all supported image formats.
        for fmt in ["png", "jpeg", "png_fast"] {
            let lookdev = RenderLookdevParams {
                session: "lookdev_w6".into(),
                camera: Some("HeroCam".into()),
                res: Some([1280, 960]),
                samples: Some(8),
                angles: None,
                scale: Some(0.75),
                output_path: Some("/tmp/look_w6.jpg".into()),
                output_dir: None,
                shm_out: false,
                raytracing: Some(true),
                hair_lod: Some("auto".into()),
                format: Some(fmt.into()),
                jpeg_quality: Some(0.92),
                persistent_preview: Some(true),
                inprocess_upscale: Some(false),
            };
            let look_val = serde_json::to_value(&lookdev).expect("ser wave6 lookdev");
            assert_eq!(look_val["format"], serde_json::json!(fmt));
            assert_eq!(look_val["persistent_preview"], serde_json::json!(true));
            assert_eq!(look_val["inprocess_upscale"], serde_json::json!(false));
            let look_dec: RenderLookdevParams =
                serde_json::from_value(look_val).expect("de wave6 lookdev");
            assert_eq!(look_dec, lookdev);
        }
    }
}
