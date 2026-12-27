//! Strongly typed parameter and response models for Albedo RPC methods.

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

/// Memory pressure tier determined by the arbiter watermarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPressure {
    Normal,
    SoftExceeded,
    HardExceeded,
}

/// Real-time physical memory telemetry for the daemon and supervised worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryStatus {
    pub daemon_phys_footprint_bytes: u64,
    pub worker_phys_footprint_bytes: u64,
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
    pub latency: LatencyStats,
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
        };
        let encoded = serde_json::to_string(&full).expect("serialize render turbo");
        let decoded: RenderTurboParams =
            serde_json::from_str(&encoded).expect("deserialize render turbo");
        assert_eq!(decoded, full);
    }

    #[test]
    fn memory_status_serializes_cleanly() {
        let status = MemoryStatus {
            daemon_phys_footprint_bytes: 10_000_000,
            worker_phys_footprint_bytes: 400_000_000,
            total_phys_footprint_bytes: 410_000_000,
            system_total_ram_bytes: 8_589_934_592,
            usage_pct: 4.77,
            soft_watermark_pct: 55.0,
            hard_watermark_pct: 72.0,
            soft_limit_bytes: 4_724_464_025,
            hard_limit_bytes: 6_184_752_906,
            pressure: MemoryPressure::Normal,
        };
        let val = serde_json::to_value(&status).expect("to_value");
        assert_eq!(val["pressure"], "normal");
        let back: MemoryStatus = serde_json::from_value(val).expect("from_value");
        assert_eq!(back, status);
    }
}
