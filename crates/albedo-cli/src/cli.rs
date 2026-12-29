//! Command-line argument definitions and parsers for the `albedo` binary.

use std::path::PathBuf;

use clap::{ArgGroup, Args, Parser, Subcommand, ValueEnum};

use albedo_arbiter::DEFAULT_MAX_WORKERS;
use albedo_arbiter::memory::{DEFAULT_HARD_WATERMARK_PCT, DEFAULT_SOFT_WATERMARK_PCT};
use albedo_proto::{DEFAULT_LEASE_TTL_SECS, DEFAULT_SESSION, SessionIsolation};

/// Default TCP bind address for `albedo sync serve`.
pub const DEFAULT_SYNC_BIND_ADDR: &str = "127.0.0.1:7447";

/// Albedo — multi-tenant, self-checking agent-native 3D control plane for Blender 5.2.
#[derive(Debug, Parser)]
#[command(name = "albedo", version, about)]
pub struct Cli {
    /// Unix domain socket path for the Albedo daemon.
    #[arg(long, global = true, value_name = "PATH")]
    pub socket: Option<PathBuf>,

    /// Emit compact single-line JSON instead of pretty-printed JSON.
    #[arg(long, global = true)]
    pub compact: bool,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Run the resident Albedo arbiter daemon supervising a bounded pool of Blender 5.2 workers.
    Serve(ServeArgs),
    /// Run a Model Context Protocol (MCP 2024-11-05) stdio JSON-RPC server.
    Mcp(McpArgs),
    /// Query arbiter memory telemetry, latency stats, active sessions, and worker health.
    Status(StatusArgs),
    /// Open or reset a named scene session (optionally loading a .blend file).
    Open(OpenArgs),
    /// Close a named scene session and release its datablocks.
    Close(CloseArgs),
    /// Inspect the compact structured world skeleton of a session.
    Inspect(InspectArgs),
    /// Apply declarative SceneIR mutations directly (`scene.apply_ir`).
    #[command(alias = "apply-ir")]
    Edit(EditArgs),
    /// Return an ultra-compact bounded world skeleton of a session (`scene.skeleton`).
    Skeleton(SkeletonArgs),
    /// Analyze dependency blast radius for a scene object or material (`scene.impact`).
    Impact(ImpactArgs),
    /// Acquire, release, or list shared-scene collaborative object leases (`lease.*`).
    Lease(LeaseArgs),
    /// Run a bounded autonomous verification/constraint optimization loop (`agent.optimize_until`).
    Optimize(OptimizeArgs),
    /// Run the sub-10ms X-Ray verification suite on a session.
    Verify(VerifyArgs),
    /// Run the unbiased two-basis linear light-group inverse lighting solver.
    #[command(name = "solve-light")]
    SolveLight(SolveLightArgs),
    /// Solve visual parameters against a target image via differentiable rendering (`solve.differentiable`).
    #[command(name = "solve-diff")]
    SolveDiff(SolveDiffArgs),
    /// Render a tightly cropped region-of-interest around a target object.
    Roi(RoiArgs),
    /// Render a frame using persistent Cycles MetalRT or EEVEE.
    Render(RenderArgs),
    /// Render a frame via half-res Cycles MetalRT + Apple Silicon MetalFX upscaling (`render.turbo`).
    Turbo(RenderTurboArgs),
    /// Render a multi-frame temporal MetalFX orbit sequence (`render.sequence`).
    Sequence(RenderSequenceArgs),
    /// Render a fast EEVEE Next Metal lookdev frame or multi-angle turntable (`render.lookdev`).
    Lookdev(RenderLookdevArgs),
    /// Run a forward linear multi-rig relighting batch (`render.relight_batch`).
    Relight(RelightArgs),
    /// Render a correlated Residual Path Integral scene edit (`render.residual_edit`).
    Residual(ResidualArgs),
    /// Audit scene datablock memory or reclaim memory via compression (`scene.memory_audit`, `scene.compress`).
    Memory(MemoryArgs),
    /// Scene branch snapshot, checkout, diff, bisect, and store listing commands.
    Branch(BranchArgs),
    /// Content-defined FastCDC + XXH3-128 delta sync server, client push, and local diff commands.
    Sync(SyncArgs),
    /// Export the active session scene to GLB, USDZ, or .blend.
    Export(ExportArgs),
    /// Send a raw JSON-RPC method call directly to the daemon.
    Rpc(RpcArgs),
}

#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Path to the Blender executable (auto-discovered if omitted).
    #[arg(long, value_name = "PATH")]
    pub blender: Option<PathBuf>,

    /// Path to the worker directory or Python entry script (auto-discovered if omitted).
    #[arg(long, value_name = "PATH")]
    pub worker_dir: Option<PathBuf>,

    /// Directory for the content-addressed XXH3-128 branch/blob store.
    #[arg(long, value_name = "PATH")]
    pub store_dir: Option<PathBuf>,

    /// Soft physical memory watermark percentage triggering cache eviction.
    #[arg(long, default_value_t = DEFAULT_SOFT_WATERMARK_PCT)]
    pub soft_mem_pct: f64,

    /// Hard physical memory watermark percentage rejecting heavy new jobs.
    #[arg(long, default_value_t = DEFAULT_HARD_WATERMARK_PCT)]
    pub hard_mem_pct: f64,

    /// Maximum resident worker processes in the bounded pool (`1..=8`, default `2`).
    #[arg(long, default_value_t = DEFAULT_MAX_WORKERS, value_parser = parse_max_workers)]
    pub max_workers: usize,

    /// Forward worker output to stderr for debugging.
    #[arg(long)]
    pub verbose: bool,
}

#[derive(Debug, Args)]
pub struct McpArgs {
    /// Automatically start `albedo serve` in the background if the socket is not listening.
    #[arg(long)]
    pub auto_start: bool,

    /// Optional Blender binary path forwarded when `--auto-start` spawns `albedo serve`.
    #[arg(long, value_name = "PATH")]
    pub blender: Option<PathBuf>,

    /// Optional worker directory path forwarded when `--auto-start` spawns `albedo serve`.
    #[arg(long, value_name = "PATH")]
    pub worker_dir: Option<PathBuf>,

    /// Optional store directory path forwarded when `--auto-start` spawns `albedo serve`.
    #[arg(long, value_name = "PATH")]
    pub store_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct StatusArgs {
    /// Skip calling `health` on the worker and report arbiter telemetry only.
    #[arg(long)]
    pub skip_worker_health: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum IsolationMode {
    #[value(name = "shared")]
    Shared,
    #[value(name = "private")]
    Private,
}

impl IsolationMode {
    pub fn into_proto(self) -> SessionIsolation {
        match self {
            Self::Shared => SessionIsolation::Shared,
            Self::Private => SessionIsolation::Private,
        }
    }
}

#[derive(Debug, Args)]
pub struct OpenArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Optional `.blend` file to load into the session.
    #[arg(long, value_name = "PATH")]
    pub blend: Option<PathBuf>,

    /// Keep existing session state instead of resetting before opening.
    #[arg(long)]
    pub no_reset: bool,

    /// Worker isolation mode (`shared` or `private`).
    #[arg(long, value_enum)]
    pub isolation: Option<IsolationMode>,

    /// Optional project identifier; sessions sharing a `project_id` share a warm worker.
    #[arg(long, alias = "project-id", value_name = "ID")]
    pub project: Option<String>,
}

#[derive(Debug, Args)]
#[command(group(
    ArgGroup::new("edit_ops")
        .required(true)
        .multiple(false)
        .args(["ops", "ops_file"])
))]
pub struct EditArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Optional agent identifier for collaborative lease enforcement.
    #[arg(long, alias = "agent")]
    pub agent_id: Option<String>,

    /// Inline JSON array of SceneIR ops (or `@path/to/ops.json`).
    #[arg(long, value_name = "JSON")]
    pub ops: Option<String>,

    /// Path to a JSON file containing an array of SceneIR ops.
    #[arg(long, value_name = "PATH")]
    pub ops_file: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct RelightArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    #[arg(long)]
    pub camera: Option<String>,

    /// Output resolution (`WxH`).
    #[arg(long, value_parser = parse_resolution)]
    pub res: Option<[u32; 2]>,

    /// Path tracing samples per basis pass.
    #[arg(long)]
    pub samples: Option<u32>,

    /// Number of lighting rigs to evaluate in the linear batch (e.g. `1024`).
    #[arg(long)]
    pub count: Option<u32>,

    /// Optional JSON/binary file specifying per-rig light weights.
    #[arg(long, value_name = "PATH")]
    pub weights_file: Option<PathBuf>,

    /// Optional output directory for relighting outputs/frames.
    #[arg(long, value_name = "DIR")]
    pub out_dir: Option<PathBuf>,

    /// Export rendered batch frames to `--out-dir` (`true` or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub export_frames: Option<bool>,
}

#[derive(Debug, Args)]
pub struct ResidualArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    #[arg(long)]
    pub camera: Option<String>,

    /// Output resolution (`WxH`).
    #[arg(long, value_parser = parse_resolution)]
    pub res: Option<[u32; 2]>,

    /// Correlated residual path integral samples.
    #[arg(long)]
    pub samples: Option<u32>,

    /// Base reference path tracing samples.
    #[arg(long)]
    pub base_samples: Option<u32>,

    /// Inline JSON array of SceneIR edit ops (or `@path/to/ops.json`).
    #[arg(long, value_name = "JSON")]
    pub ops: String,

    /// Output image path.
    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,

    /// Render a fresh reference frame to compare error/speedup (`true` or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub compare_ref: Option<bool>,
}

#[derive(Debug, Args)]
pub struct CloseArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,
}

#[derive(Debug, Args)]
pub struct InspectArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Omit material metadata from the inspection output.
    #[arg(long)]
    pub no_materials: bool,
}

#[derive(Debug, Args)]
pub struct SkeletonArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Maximum number of objects returned in the compact skeleton.
    #[arg(long)]
    pub max_objects: Option<usize>,
}

#[derive(Debug, Args)]
#[command(group(
    ArgGroup::new("impact_target")
        .required(true)
        .multiple(false)
        .args(["object", "material"])
))]
pub struct ImpactArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Object name to analyze downstream dependency impact for.
    #[arg(long)]
    pub object: Option<String>,

    /// Material name to analyze object/shader dependency impact for.
    #[arg(long)]
    pub material: Option<String>,
}

#[derive(Debug, Args)]
pub struct LeaseArgs {
    #[command(subcommand)]
    pub action: LeaseCommand,
}

#[derive(Debug, Subcommand)]
pub enum LeaseCommand {
    /// Atomically acquire or renew exclusive object leases for an agent.
    Acquire {
        #[arg(long, default_value = DEFAULT_SESSION)]
        session: String,
        /// Agent identifier acquiring the leases.
        #[arg(long, alias = "agent")]
        agent_id: String,
        /// Comma-separated object names to lease.
        #[arg(long, value_delimiter = ',', required = true)]
        objects: Vec<String>,
        /// Lease TTL in seconds (default 60).
        #[arg(long, alias = "ttl", default_value_t = DEFAULT_LEASE_TTL_SECS)]
        ttl_secs: f64,
    },
    /// Release specified object leases (or all leases held by the agent in the session).
    Release {
        #[arg(long, default_value = DEFAULT_SESSION)]
        session: String,
        /// Agent identifier releasing its leases.
        #[arg(long, alias = "agent")]
        agent_id: String,
        /// Optional comma-separated subset of object names to release (omit to release all).
        #[arg(long, value_delimiter = ',')]
        objects: Option<Vec<String>>,
    },
    /// List active (non-expired) collaborative object leases.
    List {
        /// Optional session filter (omit to list across all sessions).
        #[arg(long)]
        session: Option<String>,
    },
}

#[derive(Debug, Args)]
pub struct OptimizeArgs {
    /// Target session identifier (overrides `session` inside `--spec-json` if provided).
    #[arg(long)]
    pub session: Option<String>,

    /// JSON specification object string or `@path/to/spec.json` file.
    #[arg(long, value_name = "JSON_OR_@FILE")]
    pub spec_json: String,

    /// Optional agent identifier for collaborative lease enforcement.
    #[arg(long, alias = "agent")]
    pub agent_id: Option<String>,
}

#[derive(Debug, Args)]
pub struct VerifyArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    #[arg(long)]
    pub camera: Option<String>,

    /// Comma-separated subset of checks (geometry,visibility,grounding,framing,materials,radiance).
    #[arg(long, value_delimiter = ',')]
    pub checks: Option<Vec<String>>,

    /// Ground plane Z coordinate in meters for grounding checks.
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pub ground_z: f64,

    /// Enable the 64x64 linear radiance probe.
    #[arg(long)]
    pub radiance_probe: bool,
}

#[derive(Debug, Args)]
pub struct SolveLightArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Optional agent identifier for collaborative lease enforcement.
    #[arg(long, alias = "agent")]
    pub agent_id: Option<String>,

    #[arg(long)]
    pub camera: Option<String>,

    /// Comma-separated subset of light object names to solve for.
    #[arg(long, value_delimiter = ',')]
    pub lights: Option<Vec<String>>,

    /// Target reference EXR file path.
    #[arg(long, value_name = "PATH")]
    pub target_exr: Option<PathBuf>,

    /// Comma-separated synthetic target weights (e.g. `1.4,0.4,0.8`).
    #[arg(
        long,
        value_delimiter = ',',
        value_parser = parse_finite_f64,
        allow_hyphen_values = true
    )]
    pub target_weights: Option<Vec<f64>>,

    /// Basis render resolution (`WxH`, default `512x384`).
    #[arg(long, value_parser = parse_resolution)]
    pub res: Option<[u32; 2]>,

    /// Samples per basis pass (`basis_samples`).
    #[arg(long, default_value_t = 16)]
    pub samples: u32,

    /// Number of candidate lighting rigs scored against the cross-Gram matrix.
    #[arg(long, default_value_t = 512)]
    pub candidates: u32,

    /// Lower weight bound for box-constrained optimization.
    #[arg(long, allow_hyphen_values = true)]
    pub min_weight: Option<f64>,

    /// Upper weight bound for box-constrained optimization.
    #[arg(long, allow_hyphen_values = true)]
    pub max_weight: Option<f64>,

    /// Apply the solved light weights to the live scene.
    #[arg(long)]
    pub apply: bool,
}

#[derive(Debug, Args)]
pub struct RoiArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Target object name to project and crop tightly around.
    #[arg(long)]
    pub object: String,

    /// Output image path.
    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,

    #[arg(long)]
    pub camera: Option<String>,

    /// Padding multiplier around the projected bounding box.
    #[arg(long, default_value_t = 1.8)]
    pub pad: f64,

    /// Full optical resolution (`WxH`, default `1024x768`).
    #[arg(long, value_parser = parse_resolution)]
    pub res: Option<[u32; 2]>,

    /// Render samples for the cropped ROI.
    #[arg(long, default_value_t = 48)]
    pub samples: u32,

    /// Also emit a zero-copy `ALBEDO01` binary shared-memory frame alongside the output file.
    #[arg(long)]
    pub shm_out: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RenderEngine {
    #[value(name = "CYCLES", alias = "cycles")]
    Cycles,
    #[value(name = "BLENDER_EEVEE", alias = "eevee", alias = "blender_eevee")]
    BlenderEevee,
}

impl RenderEngine {
    pub fn as_protocol_str(self) -> &'static str {
        match self {
            Self::Cycles => "CYCLES",
            Self::BlenderEevee => "BLENDER_EEVEE",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CurveShape {
    #[value(name = "RIBBONS", alias = "ribbons")]
    Ribbons,
    #[value(name = "THICK", alias = "thick")]
    Thick,
}

impl CurveShape {
    pub fn as_protocol_str(self) -> &'static str {
        match self {
            Self::Ribbons => "RIBBONS",
            Self::Thick => "THICK",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TurboMode {
    #[value(name = "auto")]
    Auto,
    #[value(name = "denoised")]
    Denoised,
    #[value(name = "spatial")]
    Spatial,
}

impl TurboMode {
    pub fn as_protocol_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Denoised => "denoised",
            Self::Spatial => "spatial",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ColorPipeline {
    #[value(name = "blender_exact", alias = "blender-exact")]
    BlenderExact,
    #[value(name = "fast_agx", alias = "fast-agx")]
    FastAgx,
}

impl ColorPipeline {
    pub fn as_protocol_str(self) -> &'static str {
        match self {
            Self::BlenderExact => "blender_exact",
            Self::FastAgx => "fast_agx",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SolveDiffMode {
    #[value(name = "eevee")]
    Eevee,
    #[value(name = "cycles")]
    Cycles,
    #[value(name = "hybrid")]
    Hybrid,
}

impl SolveDiffMode {
    pub fn as_protocol_str(self) -> &'static str {
        match self {
            Self::Eevee => "eevee",
            Self::Cycles => "cycles",
            Self::Hybrid => "hybrid",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SolveDiffBackend {
    #[value(name = "auto")]
    Auto,
    #[value(name = "prb")]
    Prb,
    #[value(name = "spsa")]
    Spsa,
}

impl SolveDiffBackend {
    pub fn as_protocol_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Prb => "prb",
            Self::Spsa => "spsa",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum HairLod {
    #[value(name = "auto")]
    Auto,
    #[value(name = "fast")]
    Fast,
    #[value(name = "off")]
    Off,
}

impl HairLod {
    pub fn as_protocol_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fast => "fast",
            Self::Off => "off",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LookdevFormat {
    #[value(name = "png")]
    Png,
    #[value(name = "jpeg", alias = "jpg")]
    Jpeg,
    #[value(name = "png_fast", alias = "png-fast")]
    PngFast,
}

impl LookdevFormat {
    pub fn as_protocol_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpeg",
            Self::PngFast => "png_fast",
        }
    }
}

#[derive(Debug, Args)]
pub struct RenderArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Output image path.
    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,

    /// Render resolution (`WxH`, default `960x720`).
    #[arg(long, default_value = "960x720", value_parser = parse_resolution)]
    pub res: [u32; 2],

    /// Path tracing samples.
    #[arg(long, default_value_t = 64)]
    pub samples: u32,

    #[arg(long)]
    pub camera: Option<String>,

    #[arg(long, value_enum)]
    pub engine: Option<RenderEngine>,

    #[arg(long, value_enum)]
    pub curve_shape: Option<CurveShape>,

    /// Also emit a zero-copy `ALBEDO01` binary shared-memory frame alongside the output file.
    #[arg(long)]
    pub shm_out: bool,

    /// Native Cycles MetalFX internal upscale factor (e.g. `2.0` for half-res tracing).
    #[arg(long)]
    pub upscale_factor: Option<f32>,

    /// Enable in-process Cycles MetalFX denoising/upscaling directly on GPU render buffers.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub inprocess_metalfx: Option<bool>,

    /// Export Cycles Combined output directly via `ALBEDO01` shared memory without EXR disk I/O.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub shm_direct: Option<bool>,
}

#[derive(Debug, Args)]
pub struct RenderTurboArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Output image path.
    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,

    /// Target output resolution (`WxH`, default `1280x960`).
    #[arg(long, default_value = "1280x960", value_parser = parse_resolution)]
    pub res: [u32; 2],

    /// Path tracing samples at scaled internal resolution.
    #[arg(long, default_value_t = 16)]
    pub samples: u32,

    /// Internal render scale factor before MetalFX upscaling (default `0.5`).
    #[arg(long, default_value_t = 0.5, value_parser = parse_finite_f64)]
    pub scale: f64,

    /// MetalFX upscaling/denoising mode (`auto`, `denoised`, or `spatial`).
    #[arg(long, value_enum, default_value = "auto")]
    pub mode: TurboMode,

    /// Number of sub-pixel jitter frames for temporal denoised upscaling.
    #[arg(long, default_value_t = 1)]
    pub jitter_frames: u32,

    #[arg(long)]
    pub camera: Option<String>,

    #[arg(long, value_enum)]
    pub curve_shape: Option<CurveShape>,

    /// Color management pipeline (`blender_exact` or `fast_agx`).
    #[arg(long, value_enum)]
    pub color_pipeline: Option<ColorPipeline>,

    /// Retain persistent MetalFX temporal denoiser history across consecutive `turbo` frames (`session_history=true, reset_history=false`).
    #[arg(long)]
    pub keep_history: bool,

    /// Reset persistent MetalFX temporal denoiser history before rendering this frame.
    #[arg(long)]
    pub reset_history: bool,

    /// Also emit a zero-copy `ALBEDO01` binary shared-memory frame alongside the output file.
    #[arg(long)]
    pub shm_out: bool,

    /// Native Cycles MetalFX internal upscale factor (e.g. `2.0`).
    #[arg(long)]
    pub upscale_factor: Option<f32>,

    /// Enable in-process Cycles MetalFX denoising/upscaling directly on GPU render buffers.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub inprocess_metalfx: Option<bool>,

    /// Transfer Cycles Combined output directly via `ALBEDO01` shared memory without EXR disk I/O.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub shm_direct: Option<bool>,

    /// Number of in-session Halton temporal microframes (`1..8`, e.g. `4`).
    #[arg(long)]
    pub subframes: Option<u32>,

    /// Selective native-resolution detail tile fraction (`0.0..1.0`, e.g. `0.30`).
    #[arg(long, value_parser = parse_finite_f32)]
    pub refine_fraction: Option<f32>,

    /// Path tracing samples per selectively refined native-resolution tile (e.g. `32`).
    #[arg(long)]
    pub refine_samples: Option<u32>,
}

#[derive(Debug, Args)]
pub struct RenderSequenceArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Destination directory for rendered sequence frames.
    #[arg(long, value_name = "DIR")]
    pub out_dir: PathBuf,

    /// Target output resolution (`WxH`, default `1280x960`).
    #[arg(long, default_value = "1280x960", value_parser = parse_resolution)]
    pub res: [u32; 2],

    /// Number of frames in the orbit sequence (default `8`).
    #[arg(long, default_value_t = 8)]
    pub frames: u32,

    /// Total camera orbit angle in degrees across the sequence (default `45.0`).
    #[arg(
        long,
        default_value_t = 45.0,
        value_parser = parse_finite_f64,
        allow_hyphen_values = true
    )]
    pub orbit_deg: f64,

    /// Path tracing samples for the initial temporal warmup frame (default `16`).
    #[arg(long, default_value_t = 16)]
    pub warmup_samples: u32,

    /// Path tracing samples per subsequent temporally accumulated frame (default `4`).
    #[arg(long, default_value_t = 4)]
    pub samples: u32,

    /// Internal render scale factor before MetalFX upscaling (default `0.5`).
    #[arg(long, default_value_t = 0.5, value_parser = parse_finite_f64)]
    pub scale: f64,

    /// MetalFX upscaling/denoising mode (`auto`, `denoised`, or `spatial`; default `denoised`).
    #[arg(long, value_enum, default_value = "denoised")]
    pub mode: TurboMode,

    /// Color management pipeline (`blender_exact` or `fast_agx`; default `fast_agx`).
    #[arg(long, value_enum, default_value = "fast_agx")]
    pub color_pipeline: ColorPipeline,

    #[arg(long)]
    pub camera: Option<String>,

    #[arg(long, value_enum)]
    pub curve_shape: Option<CurveShape>,

    /// Also emit zero-copy `ALBEDO01` binary shared-memory frames alongside image files.
    #[arg(long)]
    pub shm_out: bool,

    /// Optional frame chunk size for interruptible multi-agent sequence scheduling (`0` disables chunking).
    #[arg(long)]
    pub checkpoint_frames: Option<u32>,
}

#[derive(Debug, Args)]
#[command(group(
    ArgGroup::new("lookdev_output")
        .required(true)
        .multiple(false)
        .args(["out", "out_dir"])
))]
pub struct RenderLookdevArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Output image path for a single lookdev frame.
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Output directory for multi-angle lookdev turntable renders.
    #[arg(long, value_name = "DIR")]
    pub out_dir: Option<PathBuf>,

    /// Target output resolution (`WxH`, default `1280x960`).
    #[arg(long, default_value = "1280x960", value_parser = parse_resolution)]
    pub res: [u32; 2],

    /// EEVEE Next temporal/MSAA samples (default `8`).
    #[arg(long, default_value_t = 8)]
    pub samples: u32,

    /// Comma-separated turntable yaw angles in degrees (e.g. `0,60,120,180,240,300`).
    #[arg(
        long,
        value_delimiter = ',',
        value_parser = parse_finite_f64,
        allow_hyphen_values = true
    )]
    pub angles: Option<Vec<f64>>,

    /// Internal render scale factor (default `1.0`).
    #[arg(long, default_value_t = 1.0, value_parser = parse_finite_f64)]
    pub scale: f64,

    #[arg(long)]
    pub camera: Option<String>,

    /// Also emit zero-copy `ALBEDO01` binary shared-memory frames alongside image files.
    #[arg(long)]
    pub shm_out: bool,

    /// Disable EEVEE Next screen-space raytracing for maximum lookdev speed.
    #[arg(long)]
    pub no_raytracing: bool,

    /// EEVEE Next hair/curves LOD acceleration mode (`auto`, `fast`, or `off`).
    #[arg(long, value_enum)]
    pub hair_lod: Option<HairLod>,

    /// Output image encoding format (`png`, `jpeg`, or `png_fast`).
    #[arg(long, value_enum)]
    pub format: Option<LookdevFormat>,

    /// JPEG encoding quality (`0.0..1.0`, default `0.92`).
    #[arg(long, value_parser = parse_finite_f32)]
    pub jpeg_quality: Option<f32>,

    /// Reuse persistent EEVEE preview state across consecutive lookdev frames (`true` or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub persistent_preview: Option<bool>,

    /// Upscale scaled lookdev previews in-process via MetalFX (`true` or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub inprocess_upscale: Option<bool>,
}

#[derive(Debug, Args)]
pub struct MemoryArgs {
    #[command(subcommand)]
    pub action: MemoryCommand,
}

#[derive(Debug, Subcommand)]
pub enum MemoryCommand {
    /// Inspect detailed scene datablock memory breakdown (`scene.memory_audit`).
    Audit {
        #[arg(long, default_value = DEFAULT_SESSION)]
        session: String,
    },
    /// Reclaim scene memory via mesh deduplication, texture downscaling, and orphan purging (`scene.compress`).
    Compress {
        #[arg(long, default_value = DEFAULT_SESSION)]
        session: String,
        /// Optional agent identifier for exclusive-session collaborative lease enforcement.
        #[arg(long, alias = "agent")]
        agent_id: Option<String>,
        /// Maximum texture resolution in pixels (larger images are downscaled in place).
        #[arg(long)]
        max_tex_res: Option<u32>,
        /// Disable mesh datablock deduplication.
        #[arg(long)]
        no_dedup_meshes: bool,
        /// Disable purging unreferenced orphan datablocks.
        #[arg(long)]
        no_purge_orphans: bool,
        /// Optional Cycles curve/hair primitive shape override (`RIBBONS` or `THICK`).
        #[arg(long, value_enum)]
        curve_shape: Option<CurveShape>,
        /// Generate GPU-compressed KTX2 ASTC sidecar textures for eligible LDR color maps.
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        astc_sidecars: Option<bool>,
        /// ASTC block size for KTX2 sidecar generation (default `4x4`).
        #[arg(long)]
        astc_block_size: Option<String>,
    },
}

#[derive(Debug, Args)]
pub struct SolveDiffArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    /// Optional agent identifier for collaborative lease enforcement when `--apply` is enabled.
    #[arg(long, alias = "agent")]
    pub agent_id: Option<String>,

    /// Target reference image path to optimize against.
    #[arg(long, value_name = "PATH")]
    pub target_image: PathBuf,

    /// JSON array/spec of tunable scene parameters or `@path/to/params.json` file.
    #[arg(long, value_name = "JSON_OR_@FILE")]
    pub params_json: String,

    /// Maximum optimization steps (default `24`).
    #[arg(long, default_value_t = 24)]
    pub max_steps: u32,

    /// Optimization render resolution (`WxH`, default `160x120`).
    #[arg(long, default_value = "160x120", value_parser = parse_resolution)]
    pub res: [u32; 2],

    /// Differentiable solver render backend (`eevee`, `cycles`, or `hybrid`; default `eevee`).
    #[arg(long, value_enum, default_value = "eevee")]
    pub mode: SolveDiffMode,

    /// Apply the solved parameter values directly to the live scene.
    #[arg(long)]
    pub apply: bool,

    #[arg(long)]
    pub camera: Option<String>,

    /// Optional deterministic RNG seed for gradient estimation.
    #[arg(long)]
    pub seed: Option<u64>,

    /// Gradient estimation backend (`auto`, `prb`, or `spsa`).
    #[arg(long, value_enum)]
    pub backend: Option<SolveDiffBackend>,

    /// Maximum unified memory budget in MiB for bounded wavefront PRB sample chunks.
    #[arg(long)]
    pub prb_max_mem_mb: Option<u32>,
}

#[derive(Debug, Args)]
pub struct BranchArgs {
    #[command(subcommand)]
    pub action: BranchCommand,
}

#[derive(Debug, Subcommand)]
pub enum BranchCommand {
    /// Capture an in-memory snapshot and record a deterministic XXH3-128 commit.
    Snapshot {
        #[arg(long, default_value = DEFAULT_SESSION)]
        session: String,
        #[arg(long, default_value = "")]
        label: String,
    },
    /// Restore a previously snapshotted commit atomically.
    Checkout {
        /// Commit identifier returned by `branch snapshot`.
        commit_id: String,
        #[arg(long, default_value = DEFAULT_SESSION)]
        session: String,
        /// Optional agent identifier for collaborative lease enforcement.
        #[arg(long, alias = "agent")]
        agent_id: Option<String>,
    },
    /// Diff two commits (returns worker scene delta plus XXH3-128 store delta bytes).
    Diff {
        /// Base commit ID or XXH3-128 hash.
        from: String,
        /// Target commit ID or XXH3-128 hash.
        to: String,
        #[arg(long, default_value = DEFAULT_SESSION)]
        session: String,
    },
    /// Binary-search commits against `verify` to pinpoint the first regressing commit.
    Bisect {
        /// Comma-separated ordered commit IDs (oldest to newest).
        #[arg(long, value_delimiter = ',', required = true)]
        commits: Vec<String>,
        /// Verification oracle issue code to bisect against.
        #[arg(long)]
        oracle_code: String,
        #[arg(long, default_value = DEFAULT_SESSION)]
        session: String,
    },
    /// List persisted XXH3-128 commits from the control-plane store.
    List {
        #[arg(long)]
        session: Option<String>,
    },
}

#[derive(Debug, Args)]
pub struct SyncArgs {
    #[command(subcommand)]
    pub action: SyncCommand,
}

#[derive(Debug, Args)]
pub struct BurstEngine {
    /// Blender executable matching every worker.
    #[arg(long)]
    pub blender: PathBuf,
    /// Path to the bundled config.ocio and its self-contained data directory.
    #[arg(long)]
    pub ocio: PathBuf,
    #[arg(long, default_value = "worker/albedo_worker/distributed_worker.py")]
    pub worker: PathBuf,
}

#[derive(Debug, Subcommand)]
pub enum SyncCommand {
    /// Compute a packed scene digest for explicit node approval.
    Fingerprint {
        #[arg(long)]
        file: PathBuf,
    },
    /// Run a trusted loopback CPU Cycles node for one approved packed scene.
    Node {
        #[command(flatten)]
        engine: BurstEngine,
        #[arg(long)]
        bind: std::net::SocketAddr,
        #[arg(long)]
        root: PathBuf,
        /// XXH3-128 scene digest from sync fingerprint.
        #[arg(long)]
        approve: albedo_sync::ChunkHash,
    },
    /// Render disjoint sample ranges and merge to bottom-up linear RGB f32 LE.
    Burst {
        #[command(flatten)]
        engine: BurstEngine,
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Comma-separated loopback addresses or private tunnel endpoints.
        #[arg(long, value_delimiter = ',', required = true)]
        nodes: Vec<std::net::SocketAddr>,
        /// Dispatch independent CPU nodes concurrently.
        #[arg(long)]
        parallel: bool,
        #[arg(long)]
        width: u32,
        #[arg(long)]
        height: u32,
        #[arg(long)]
        samples: u32,
        #[arg(long, default_value_t = 0)]
        seed: u32,
        #[arg(long, default_value_t = 1, allow_hyphen_values = true)]
        frame: i32,
    },
    /// Run a content-defined FastCDC + XXH3-128 delta sync TCP server.
    Serve {
        /// TCP socket address to bind (default `127.0.0.1:7447`).
        #[arg(long, default_value = DEFAULT_SYNC_BIND_ADDR, value_name = "ADDR")]
        bind: String,
        /// Directory for the content-addressed XXH3-128 chunk cache.
        #[arg(long, value_name = "DIR")]
        store_dir: PathBuf,
        /// Destination directory where synced files are atomically reconstructed.
        #[arg(long, value_name = "DIR")]
        out_dir: PathBuf,
    },
    /// Push a local file to a remote `albedo sync serve` endpoint via FastCDC delta sync.
    Push {
        /// Remote sync server address (`host:port`).
        #[arg(long, value_name = "ADDR")]
        addr: String,
        /// Local file path to chunk and transfer.
        #[arg(long, value_name = "LOCAL_PATH")]
        file: PathBuf,
        /// Relative remote destination path (defaults to local file basename).
        #[arg(long, value_name = "REL_PATH")]
        remote_path: Option<String>,
    },
    /// Compute an offline FastCDC + XXH3-128 delta diff between a new file and a base file.
    Diff {
        /// New local file path.
        #[arg(long, value_name = "NEW_PATH")]
        file: PathBuf,
        /// Old base local file path.
        #[arg(long, value_name = "OLD_PATH")]
        base: PathBuf,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ExportFormat {
    Glb,
    Usdz,
    Blend,
}

impl ExportFormat {
    pub fn as_protocol_str(self) -> &'static str {
        match self {
            Self::Glb => "glb",
            Self::Usdz => "usdz",
            Self::Blend => "blend",
        }
    }
}

#[derive(Debug, Args)]
pub struct ExportArgs {
    #[arg(long, default_value = DEFAULT_SESSION)]
    pub session: String,

    #[arg(long, value_enum)]
    pub format: ExportFormat,

    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,
}

#[derive(Debug, Args)]
pub struct RpcArgs {
    /// JSON-RPC method name (e.g. `ping`, `scene.apply_ir`).
    pub method: String,

    /// JSON object string passed as `params`.
    #[arg(long, default_value = "{}")]
    pub params: String,
}

/// Parse `WxH` (or `W,H`) resolution strings into `[width, height]`.
pub fn parse_resolution(raw: &str) -> Result<[u32; 2], String> {
    let sep = if raw.contains('x') {
        'x'
    } else if raw.contains('X') {
        'X'
    } else if raw.contains(',') {
        ','
    } else {
        return Err(format!(
            "invalid resolution '{raw}'; expected WxH (e.g. 960x720)"
        ));
    };

    let mut parts = raw.split(sep);
    let w_str = parts.next().unwrap_or("");
    let h_str = parts.next().unwrap_or("");
    if parts.next().is_some() {
        return Err(format!("invalid resolution '{raw}'; expected WxH"));
    }

    let w: u32 = w_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid width in resolution '{raw}'"))?;
    let h: u32 = h_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid height in resolution '{raw}'"))?;

    if w == 0 || h == 0 {
        return Err(format!("resolution dimensions must be positive: '{raw}'"));
    }
    Ok([w, h])
}

/// Parse a single finite floating-point number for comma-delimited weight flags.
pub fn parse_finite_f64(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    let val: f64 = trimmed
        .parse()
        .map_err(|_| format!("invalid floating-point number '{trimmed}'"))?;
    if !val.is_finite() {
        return Err(format!("non-finite number '{trimmed}'"));
    }
    Ok(val)
}

/// Parse a single finite `f32` value for quality/fraction CLI flags.
pub fn parse_finite_f32(raw: &str) -> Result<f32, String> {
    let trimmed = raw.trim();
    let val: f32 = trimmed
        .parse()
        .map_err(|_| format!("invalid floating-point number '{trimmed}'"))?;
    if !val.is_finite() {
        return Err(format!("non-finite number '{trimmed}'"));
    }
    Ok(val)
}

/// Parse bounded `--max-workers` count in `1..=8`.
pub fn parse_max_workers(raw: &str) -> Result<usize, String> {
    let trimmed = raw.trim();
    let n: usize = trimmed
        .parse()
        .map_err(|_| format!("invalid --max-workers '{trimmed}'; expected integer 1..=8"))?;
    if n == 0 || n > albedo_arbiter::MAX_WORKERS_LIMIT {
        return Err(format!(
            "--max-workers must be between 1 and {} (got {n})",
            albedo_arbiter::MAX_WORKERS_LIMIT
        ));
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_serve_and_global_flags() {
        let cli = Cli::try_parse_from([
            "albedo",
            "serve",
            "--socket",
            "/tmp/custom.sock",
            "--blender",
            "/Applications/Blender.app/Contents/MacOS/Blender",
            "--soft-mem-pct",
            "50",
            "--hard-mem-pct",
            "70",
        ])
        .expect("parse serve");

        assert_eq!(cli.socket, Some(PathBuf::from("/tmp/custom.sock")));
        match cli.command {
            Commands::Serve(args) => {
                assert_eq!(args.soft_mem_pct, 50.0);
                assert_eq!(args.hard_mem_pct, 70.0);
                assert!(args.blender.is_some());
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_solve_light_roi_render_and_branch_args() {
        let cli = Cli::try_parse_from([
            "albedo",
            "--compact",
            "solve-light",
            "--session",
            "tiger",
            "--target-weights",
            "1.4,0.4,0.9",
            "--samples",
            "16",
            "--candidates",
            "512",
            "--apply",
        ])
        .expect("parse solve-light");
        assert!(cli.compact);
        match cli.command {
            Commands::SolveLight(args) => {
                assert_eq!(args.session, "tiger");
                assert_eq!(args.target_weights, Some(vec![1.4, 0.4, 0.9]));
                assert_eq!(args.samples, 16);
                assert_eq!(args.candidates, 512);
                assert!(args.apply);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let roi = Cli::try_parse_from([
            "albedo",
            "roi",
            "--object",
            "EyeLeft",
            "--out",
            "eye.png",
            "--pad",
            "1.8",
            "--samples",
            "48",
        ])
        .expect("parse roi");
        match roi.command {
            Commands::Roi(args) => {
                assert_eq!(args.object, "EyeLeft");
                assert_eq!(args.out, PathBuf::from("eye.png"));
                assert_eq!(args.pad, 1.8);
                assert_eq!(args.samples, 48);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let render = Cli::try_parse_from([
            "albedo",
            "render",
            "--out",
            "frame.png",
            "--res",
            "1280x720",
            "--samples",
            "32",
            "--camera",
            "HeroCam",
        ])
        .expect("parse render");
        match render.command {
            Commands::Render(args) => {
                assert_eq!(args.res, [1280, 720]);
                assert_eq!(args.samples, 32);
                assert_eq!(args.camera.as_deref(), Some("HeroCam"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let bisect = Cli::try_parse_from([
            "albedo",
            "branch",
            "bisect",
            "--commits",
            "c1,c2,c3",
            "--oracle-code",
            "BURIED_OBJECT",
        ])
        .expect("parse branch bisect");
        match bisect.command {
            Commands::Branch(BranchArgs {
                action:
                    BranchCommand::Bisect {
                        commits,
                        oracle_code,
                        ..
                    },
            }) => {
                assert_eq!(commits, vec!["c1", "c2", "c3"]);
                assert_eq!(oracle_code, "BURIED_OBJECT");
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_verify_negative_ground_z_and_export() {
        let verify = Cli::try_parse_from([
            "albedo",
            "verify",
            "--session",
            "s1",
            "--ground-z",
            "-0.5",
            "--radiance-probe",
        ])
        .expect("parse verify");
        match verify.command {
            Commands::Verify(args) => {
                assert_eq!(args.ground_z, -0.5);
                assert!(args.radiance_probe);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let export =
            Cli::try_parse_from(["albedo", "export", "--format", "glb", "--out", "scene.glb"])
                .expect("parse export");
        match export.command {
            Commands::Export(args) => {
                assert_eq!(args.format, ExportFormat::Glb);
                assert_eq!(args.out, PathBuf::from("scene.glb"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let mcp =
            Cli::try_parse_from(["albedo", "mcp", "--socket", "/tmp/mcp.sock", "--auto-start"])
                .expect("parse mcp");
        assert_eq!(mcp.socket, Some(PathBuf::from("/tmp/mcp.sock")));
        match mcp.command {
            Commands::Mcp(args) => assert!(args.auto_start),
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_milestone2_subcommands_and_shm_out_flags() {
        let skel = Cli::try_parse_from([
            "albedo",
            "skeleton",
            "--session",
            "s2",
            "--max-objects",
            "32",
        ])
        .expect("parse skeleton");
        match skel.command {
            Commands::Skeleton(args) => {
                assert_eq!(args.session, "s2");
                assert_eq!(args.max_objects, Some(32));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let imp_obj =
            Cli::try_parse_from(["albedo", "impact", "--session", "s2", "--object", "Head"])
                .expect("parse impact object");
        match imp_obj.command {
            Commands::Impact(args) => {
                assert_eq!(args.session, "s2");
                assert_eq!(args.object.as_deref(), Some("Head"));
                assert!(args.material.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let imp_mat = Cli::try_parse_from(["albedo", "impact", "--material", "FurMat"])
            .expect("parse impact material");
        match imp_mat.command {
            Commands::Impact(args) => {
                assert_eq!(args.material.as_deref(), Some("FurMat"));
                assert!(args.object.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // Impact must reject neither or both of --object / --material.
        assert!(Cli::try_parse_from(["albedo", "impact"]).is_err());
        assert!(
            Cli::try_parse_from([
                "albedo",
                "impact",
                "--object",
                "Head",
                "--material",
                "FurMat",
            ])
            .is_err()
        );

        let acq = Cli::try_parse_from([
            "albedo",
            "lease",
            "acquire",
            "--session",
            "shared",
            "--agent-id",
            "agent_a",
            "--objects",
            "Head,EyeLeft",
            "--ttl-secs",
            "45",
        ])
        .expect("parse lease acquire");
        match acq.command {
            Commands::Lease(LeaseArgs {
                action:
                    LeaseCommand::Acquire {
                        session,
                        agent_id,
                        objects,
                        ttl_secs,
                    },
            }) => {
                assert_eq!(session, "shared");
                assert_eq!(agent_id, "agent_a");
                assert_eq!(objects, vec!["Head", "EyeLeft"]);
                assert_eq!(ttl_secs, 45.0);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let rel = Cli::try_parse_from([
            "albedo",
            "lease",
            "release",
            "--session",
            "shared",
            "--agent-id",
            "agent_a",
        ])
        .expect("parse lease release");
        match rel.command {
            Commands::Lease(LeaseArgs {
                action:
                    LeaseCommand::Release {
                        session,
                        agent_id,
                        objects,
                    },
            }) => {
                assert_eq!(session, "shared");
                assert_eq!(agent_id, "agent_a");
                assert!(objects.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let lst = Cli::try_parse_from(["albedo", "lease", "list", "--session", "shared"])
            .expect("parse lease list");
        match lst.command {
            Commands::Lease(LeaseArgs {
                action: LeaseCommand::List { session },
            }) => assert_eq!(session.as_deref(), Some("shared")),
            other => panic!("unexpected command: {other:?}"),
        }

        let opt = Cli::try_parse_from([
            "albedo",
            "optimize",
            "--session",
            "s1",
            "--spec-json",
            "@spec.json",
            "--agent-id",
            "agent_a",
        ])
        .expect("parse optimize");
        match opt.command {
            Commands::Optimize(args) => {
                assert_eq!(args.session.as_deref(), Some("s1"));
                assert_eq!(args.spec_json, "@spec.json");
                assert_eq!(args.agent_id.as_deref(), Some("agent_a"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let render_shm = Cli::try_parse_from(["albedo", "render", "--out", "f.png", "--shm-out"])
            .expect("parse render shm-out");
        match render_shm.command {
            Commands::Render(args) => assert!(args.shm_out),
            other => panic!("unexpected command: {other:?}"),
        }

        let roi_shm = Cli::try_parse_from([
            "albedo",
            "roi",
            "--object",
            "EyeLeft",
            "--out",
            "eye.png",
            "--shm-out",
        ])
        .expect("parse roi shm-out");
        match roi_shm.command {
            Commands::Roi(args) => assert!(args.shm_out),
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_render_turbo_defaults_and_flags() {
        let turbo_def = Cli::try_parse_from(["albedo", "turbo", "--out", "turbo.png"])
            .expect("parse turbo defaults");
        match turbo_def.command {
            Commands::Turbo(args) => {
                assert_eq!(args.session, DEFAULT_SESSION);
                assert_eq!(args.out, PathBuf::from("turbo.png"));
                assert_eq!(args.res, [1280, 960]);
                assert_eq!(args.samples, 16);
                assert_eq!(args.scale, 0.5);
                assert_eq!(args.mode, TurboMode::Auto);
                assert_eq!(args.jitter_frames, 1);
                assert!(args.camera.is_none());
                assert!(args.curve_shape.is_none());
                assert!(args.color_pipeline.is_none());
                assert!(!args.keep_history);
                assert!(!args.reset_history);
                assert!(!args.shm_out);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let turbo_full = Cli::try_parse_from([
            "albedo",
            "turbo",
            "--session",
            "hero",
            "--out",
            "out.exr",
            "--res",
            "1920x1080",
            "--samples",
            "24",
            "--scale",
            "0.67",
            "--mode",
            "denoised",
            "--jitter-frames",
            "4",
            "--camera",
            "MainCam",
            "--curve-shape",
            "THICK",
            "--color-pipeline",
            "fast_agx",
            "--keep-history",
            "--shm-out",
        ])
        .expect("parse turbo full");
        match turbo_full.command {
            Commands::Turbo(args) => {
                assert_eq!(args.session, "hero");
                assert_eq!(args.out, PathBuf::from("out.exr"));
                assert_eq!(args.res, [1920, 1080]);
                assert_eq!(args.samples, 24);
                assert_eq!(args.scale, 0.67);
                assert_eq!(args.mode, TurboMode::Denoised);
                assert_eq!(args.mode.as_protocol_str(), "denoised");
                assert_eq!(args.jitter_frames, 4);
                assert_eq!(args.camera.as_deref(), Some("MainCam"));
                assert_eq!(args.curve_shape, Some(CurveShape::Thick));
                assert_eq!(args.color_pipeline, Some(ColorPipeline::FastAgx));
                assert!(args.keep_history);
                assert!(!args.reset_history);
                assert!(args.shm_out);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let turbo_reset = Cli::try_parse_from([
            "albedo",
            "turbo",
            "--out",
            "spatial.png",
            "--mode",
            "spatial",
            "--color-pipeline",
            "blender_exact",
            "--reset-history",
        ])
        .expect("parse turbo spatial + reset history");
        match turbo_reset.command {
            Commands::Turbo(args) => {
                assert_eq!(args.mode, TurboMode::Spatial);
                assert_eq!(args.mode.as_protocol_str(), "spatial");
                assert_eq!(args.color_pipeline, Some(ColorPipeline::BlenderExact));
                assert!(!args.keep_history);
                assert!(args.reset_history);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_milestone4_subcommands() {
        // 1) albedo sequence (defaults and full flags)
        let seq_def = Cli::try_parse_from(["albedo", "sequence", "--out-dir", "seq_out"])
            .expect("parse sequence defaults");
        match seq_def.command {
            Commands::Sequence(args) => {
                assert_eq!(args.session, DEFAULT_SESSION);
                assert_eq!(args.out_dir, PathBuf::from("seq_out"));
                assert_eq!(args.res, [1280, 960]);
                assert_eq!(args.frames, 8);
                assert_eq!(args.orbit_deg, 45.0);
                assert_eq!(args.warmup_samples, 16);
                assert_eq!(args.samples, 4);
                assert_eq!(args.scale, 0.5);
                assert_eq!(args.mode, TurboMode::Denoised);
                assert_eq!(args.color_pipeline, ColorPipeline::FastAgx);
                assert!(args.camera.is_none());
                assert!(!args.shm_out);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let seq_full = Cli::try_parse_from([
            "albedo",
            "sequence",
            "--session",
            "orbit",
            "--out-dir",
            "/tmp/seq",
            "--res",
            "1920x1080",
            "--frames",
            "16",
            "--orbit-deg",
            "-90.0",
            "--warmup-samples",
            "32",
            "--samples",
            "6",
            "--scale",
            "0.67",
            "--mode",
            "auto",
            "--color-pipeline",
            "blender_exact",
            "--camera",
            "HeroCam",
            "--shm-out",
        ])
        .expect("parse sequence full");
        match seq_full.command {
            Commands::Sequence(args) => {
                assert_eq!(args.session, "orbit");
                assert_eq!(args.res, [1920, 1080]);
                assert_eq!(args.frames, 16);
                assert_eq!(args.orbit_deg, -90.0);
                assert_eq!(args.warmup_samples, 32);
                assert_eq!(args.samples, 6);
                assert_eq!(args.scale, 0.67);
                assert_eq!(args.mode, TurboMode::Auto);
                assert_eq!(args.color_pipeline, ColorPipeline::BlenderExact);
                assert_eq!(args.camera.as_deref(), Some("HeroCam"));
                assert!(args.shm_out);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // 2) albedo lookdev (single frame, multi-angle turntable, and output-group validation)
        let look_single = Cli::try_parse_from(["albedo", "lookdev", "--out", "look.png"])
            .expect("parse lookdev single");
        match look_single.command {
            Commands::Lookdev(args) => {
                assert_eq!(args.session, DEFAULT_SESSION);
                assert_eq!(args.out, Some(PathBuf::from("look.png")));
                assert!(args.out_dir.is_none());
                assert_eq!(args.res, [1280, 960]);
                assert_eq!(args.samples, 8);
                assert_eq!(args.scale, 1.0);
                assert!(args.angles.is_none());
                assert!(!args.no_raytracing);
                assert!(args.hair_lod.is_none());
                assert!(!args.shm_out);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let look_turn = Cli::try_parse_from([
            "albedo",
            "lookdev",
            "--session",
            "turntable",
            "--out-dir",
            "turns",
            "--angles",
            "0,60,120,180,240,300",
            "--samples",
            "12",
            "--scale",
            "0.75",
            "--camera",
            "MainCam",
            "--no-raytracing",
            "--shm-out",
        ])
        .expect("parse lookdev turntable");
        match look_turn.command {
            Commands::Lookdev(args) => {
                assert_eq!(args.session, "turntable");
                assert!(args.out.is_none());
                assert_eq!(args.out_dir, Some(PathBuf::from("turns")));
                assert_eq!(
                    args.angles,
                    Some(vec![0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
                );
                assert_eq!(args.samples, 12);
                assert_eq!(args.scale, 0.75);
                assert_eq!(args.camera.as_deref(), Some("MainCam"));
                assert!(args.no_raytracing);
                assert!(args.shm_out);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        assert!(Cli::try_parse_from(["albedo", "lookdev"]).is_err());
        assert!(
            Cli::try_parse_from(["albedo", "lookdev", "--out", "a.png", "--out-dir", "dir"])
                .is_err()
        );

        // 3) albedo memory audit & compress
        let audit = Cli::try_parse_from(["albedo", "memory", "audit", "--session", "heavy"])
            .expect("parse memory audit");
        match audit.command {
            Commands::Memory(MemoryArgs {
                action: MemoryCommand::Audit { session },
            }) => assert_eq!(session, "heavy"),
            other => panic!("unexpected command: {other:?}"),
        }

        let compress = Cli::try_parse_from([
            "albedo",
            "memory",
            "compress",
            "--session",
            "heavy",
            "--agent-id",
            "agent_mem",
            "--max-tex-res",
            "2048",
            "--no-dedup-meshes",
            "--no-purge-orphans",
            "--curve-shape",
            "RIBBONS",
        ])
        .expect("parse memory compress");
        match compress.command {
            Commands::Memory(MemoryArgs {
                action:
                    MemoryCommand::Compress {
                        session,
                        agent_id,
                        max_tex_res,
                        no_dedup_meshes,
                        no_purge_orphans,
                        curve_shape,
                        astc_sidecars,
                        astc_block_size,
                    },
            }) => {
                assert_eq!(session, "heavy");
                assert_eq!(agent_id.as_deref(), Some("agent_mem"));
                assert_eq!(max_tex_res, Some(2048));
                assert!(no_dedup_meshes);
                assert!(no_purge_orphans);
                assert_eq!(curve_shape, Some(CurveShape::Ribbons));
                assert!(astc_sidecars.is_none());
                assert!(astc_block_size.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // 4) albedo solve-diff
        let sdiff_def = Cli::try_parse_from([
            "albedo",
            "solve-diff",
            "--target-image",
            "target.png",
            "--params-json",
            "@params.json",
        ])
        .expect("parse solve-diff defaults");
        match sdiff_def.command {
            Commands::SolveDiff(args) => {
                assert_eq!(args.session, DEFAULT_SESSION);
                assert_eq!(args.target_image, PathBuf::from("target.png"));
                assert_eq!(args.params_json, "@params.json");
                assert_eq!(args.max_steps, 24);
                assert_eq!(args.res, [160, 120]);
                assert_eq!(args.mode, SolveDiffMode::Eevee);
                assert!(!args.apply);
                assert!(args.camera.is_none());
                assert!(args.seed.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let sdiff_full = Cli::try_parse_from([
            "albedo",
            "solve-diff",
            "--session",
            "inv",
            "--agent-id",
            "agent_inv",
            "--target-image",
            "ref.exr",
            "--params-json",
            r#"[{"kind":"light_energy","target":"Key"}]"#,
            "--max-steps",
            "40",
            "--res",
            "320x240",
            "--mode",
            "hybrid",
            "--apply",
            "--camera",
            "HeroCam",
            "--seed",
            "7",
        ])
        .expect("parse solve-diff full");
        match sdiff_full.command {
            Commands::SolveDiff(args) => {
                assert_eq!(args.session, "inv");
                assert_eq!(args.agent_id.as_deref(), Some("agent_inv"));
                assert_eq!(args.target_image, PathBuf::from("ref.exr"));
                assert_eq!(args.max_steps, 40);
                assert_eq!(args.res, [320, 240]);
                assert_eq!(args.mode, SolveDiffMode::Hybrid);
                assert_eq!(args.mode.as_protocol_str(), "hybrid");
                assert!(args.apply);
                assert_eq!(args.camera.as_deref(), Some("HeroCam"));
                assert_eq!(args.seed, Some(7));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_sync_subcommands_and_lookdev_hair_lod() {
        // 1) albedo sync serve (default bind and custom bind)
        let serve_def = Cli::try_parse_from([
            "albedo",
            "sync",
            "serve",
            "--store-dir",
            "/tmp/sync_store",
            "--out-dir",
            "/tmp/sync_out",
        ])
        .expect("parse sync serve defaults");
        match serve_def.command {
            Commands::Sync(SyncArgs {
                action:
                    SyncCommand::Serve {
                        bind,
                        store_dir,
                        out_dir,
                    },
            }) => {
                assert_eq!(bind, DEFAULT_SYNC_BIND_ADDR);
                assert_eq!(store_dir, PathBuf::from("/tmp/sync_store"));
                assert_eq!(out_dir, PathBuf::from("/tmp/sync_out"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let serve_custom = Cli::try_parse_from([
            "albedo",
            "sync",
            "serve",
            "--bind",
            "0.0.0.0:9001",
            "--store-dir",
            "store",
            "--out-dir",
            "out",
        ])
        .expect("parse sync serve custom bind");
        match serve_custom.command {
            Commands::Sync(SyncArgs {
                action:
                    SyncCommand::Serve {
                        bind,
                        store_dir,
                        out_dir,
                    },
            }) => {
                assert_eq!(bind, "0.0.0.0:9001");
                assert_eq!(store_dir, PathBuf::from("store"));
                assert_eq!(out_dir, PathBuf::from("out"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // 2) albedo sync push (default remote_path and explicit remote_path)
        let push_def = Cli::try_parse_from([
            "albedo",
            "sync",
            "push",
            "--addr",
            "127.0.0.1:7447",
            "--file",
            "/tmp/hero.blend",
        ])
        .expect("parse sync push default remote path");
        match push_def.command {
            Commands::Sync(SyncArgs {
                action:
                    SyncCommand::Push {
                        addr,
                        file,
                        remote_path,
                    },
            }) => {
                assert_eq!(addr, "127.0.0.1:7447");
                assert_eq!(file, PathBuf::from("/tmp/hero.blend"));
                assert!(remote_path.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let push_full = Cli::try_parse_from([
            "albedo",
            "--compact",
            "sync",
            "push",
            "--addr",
            "10.0.0.4:7447",
            "--file",
            "local/scene.blend",
            "--remote-path",
            "shots/shot01/scene.blend",
        ])
        .expect("parse sync push explicit remote path");
        assert!(push_full.compact);
        match push_full.command {
            Commands::Sync(SyncArgs {
                action:
                    SyncCommand::Push {
                        addr,
                        file,
                        remote_path,
                    },
            }) => {
                assert_eq!(addr, "10.0.0.4:7447");
                assert_eq!(file, PathBuf::from("local/scene.blend"));
                assert_eq!(remote_path.as_deref(), Some("shots/shot01/scene.blend"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // 3) albedo sync diff
        let diff = Cli::try_parse_from([
            "albedo",
            "sync",
            "diff",
            "--file",
            "scene_v2.blend",
            "--base",
            "scene_v1.blend",
        ])
        .expect("parse sync diff");
        match diff.command {
            Commands::Sync(SyncArgs {
                action: SyncCommand::Diff { file, base },
            }) => {
                assert_eq!(file, PathBuf::from("scene_v2.blend"));
                assert_eq!(base, PathBuf::from("scene_v1.blend"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // 4) albedo lookdev --hair-lod <auto|fast|off>
        for (raw, expected) in [
            ("auto", HairLod::Auto),
            ("fast", HairLod::Fast),
            ("off", HairLod::Off),
        ] {
            let look =
                Cli::try_parse_from(["albedo", "lookdev", "--out", "look.png", "--hair-lod", raw])
                    .expect("parse lookdev --hair-lod");
            match look.command {
                Commands::Lookdev(args) => {
                    assert_eq!(args.hair_lod, Some(expected));
                    assert_eq!(expected.as_protocol_str(), raw);
                }
                other => panic!("unexpected command: {other:?}"),
            }
        }

        assert!(
            Cli::try_parse_from([
                "albedo",
                "lookdev",
                "--out",
                "look.png",
                "--hair-lod",
                "invalid",
            ])
            .is_err()
        );
    }

    #[test]
    fn parse_wave5_proto_extension_flags() {
        let render = Cli::try_parse_from([
            "albedo",
            "render",
            "--out",
            "tiger.png",
            "--upscale-factor",
            "2.0",
            "--inprocess-metalfx",
            "--shm-direct",
        ])
        .expect("parse wave5 render flags");
        match render.command {
            Commands::Render(args) => {
                assert_eq!(args.upscale_factor, Some(2.0));
                assert_eq!(args.inprocess_metalfx, Some(true));
                assert_eq!(args.shm_direct, Some(true));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let turbo = Cli::try_parse_from([
            "albedo",
            "turbo",
            "--out",
            "turbo.png",
            "--upscale-factor",
            "2.0",
            "--inprocess-metalfx=false",
            "--shm-direct=true",
        ])
        .expect("parse wave5 turbo flags");
        match turbo.command {
            Commands::Turbo(args) => {
                assert_eq!(args.upscale_factor, Some(2.0));
                assert_eq!(args.inprocess_metalfx, Some(false));
                assert_eq!(args.shm_direct, Some(true));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let seq = Cli::try_parse_from([
            "albedo",
            "sequence",
            "--out-dir",
            "/tmp/seq",
            "--checkpoint-frames",
            "2",
        ])
        .expect("parse wave5 sequence checkpoint-frames");
        match seq.command {
            Commands::Sequence(args) => {
                assert_eq!(args.checkpoint_frames, Some(2));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let comp = Cli::try_parse_from([
            "albedo",
            "memory",
            "compress",
            "--astc-sidecars",
            "--astc-block-size",
            "4x4",
        ])
        .expect("parse wave5 compress astc flags");
        match comp.command {
            Commands::Memory(MemoryArgs {
                action:
                    MemoryCommand::Compress {
                        astc_sidecars,
                        astc_block_size,
                        ..
                    },
            }) => {
                assert_eq!(astc_sidecars, Some(true));
                assert_eq!(astc_block_size.as_deref(), Some("4x4"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let sdiff = Cli::try_parse_from([
            "albedo",
            "solve-diff",
            "--target-image",
            "ref.png",
            "--params-json",
            "[]",
            "--backend",
            "prb",
            "--prb-max-mem-mb",
            "256",
        ])
        .expect("parse wave5 solve-diff prb flags");
        match sdiff.command {
            Commands::SolveDiff(args) => {
                assert_eq!(args.backend, Some(SolveDiffBackend::Prb));
                assert_eq!(args.prb_max_mem_mb, Some(256));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_wave6_turbo_and_lookdev_flags() {
        // Default values keep Wave 6 optional flags unset.
        let turbo_def = Cli::try_parse_from(["albedo", "turbo", "--out", "turbo.png"])
            .expect("parse turbo wave6 defaults");
        match turbo_def.command {
            Commands::Turbo(args) => {
                assert!(args.subframes.is_none());
                assert!(args.refine_fraction.is_none());
                assert!(args.refine_samples.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // Full Wave 6 turbo flags.
        let turbo_w6 = Cli::try_parse_from([
            "albedo",
            "turbo",
            "--out",
            "turbo_w6.png",
            "--subframes",
            "4",
            "--refine-fraction",
            "0.30",
            "--refine-samples",
            "32",
        ])
        .expect("parse turbo wave6 flags");
        match turbo_w6.command {
            Commands::Turbo(args) => {
                assert_eq!(args.subframes, Some(4));
                assert_eq!(args.refine_fraction, Some(0.30));
                assert_eq!(args.refine_samples, Some(32));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // Reject non-finite refine-fraction.
        assert!(
            Cli::try_parse_from([
                "albedo",
                "turbo",
                "--out",
                "turbo.png",
                "--refine-fraction",
                "NaN",
            ])
            .is_err()
        );

        // Default values keep Wave 6 lookdev optional flags unset.
        let look_def = Cli::try_parse_from(["albedo", "lookdev", "--out", "look.png"])
            .expect("parse lookdev wave6 defaults");
        match look_def.command {
            Commands::Lookdev(args) => {
                assert!(args.format.is_none());
                assert!(args.jpeg_quality.is_none());
                assert!(args.persistent_preview.is_none());
                assert!(args.inprocess_upscale.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // All Wave 6 lookdev formats plus space-separated and equals-separated booleans.
        for (raw, expected) in [
            ("png", LookdevFormat::Png),
            ("jpeg", LookdevFormat::Jpeg),
            ("png_fast", LookdevFormat::PngFast),
        ] {
            let look = Cli::try_parse_from([
                "albedo",
                "lookdev",
                "--out",
                "look.img",
                "--format",
                raw,
                "--jpeg-quality",
                "0.92",
                "--persistent-preview",
                "false",
                "--inprocess-upscale",
                "true",
            ])
            .expect("parse lookdev wave6 flags");
            match look.command {
                Commands::Lookdev(args) => {
                    assert_eq!(args.format, Some(expected));
                    assert_eq!(expected.as_protocol_str(), raw);
                    assert_eq!(args.jpeg_quality, Some(0.92));
                    assert_eq!(args.persistent_preview, Some(false));
                    assert_eq!(args.inprocess_upscale, Some(true));
                }
                other => panic!("unexpected command: {other:?}"),
            }
        }

        let look_eq = Cli::try_parse_from([
            "albedo",
            "lookdev",
            "--out",
            "look.jpg",
            "--format",
            "jpeg",
            "--persistent-preview=true",
            "--inprocess-upscale=false",
        ])
        .expect("parse lookdev wave6 equals-style flags");
        match look_eq.command {
            Commands::Lookdev(args) => {
                assert_eq!(args.format, Some(LookdevFormat::Jpeg));
                assert_eq!(args.persistent_preview, Some(true));
                assert_eq!(args.inprocess_upscale, Some(false));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // Reject invalid lookdev format and non-finite jpeg-quality.
        assert!(
            Cli::try_parse_from(["albedo", "lookdev", "--out", "look.png", "--format", "webp"])
                .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "albedo",
                "lookdev",
                "--out",
                "look.jpg",
                "--jpeg-quality",
                "inf",
            ])
            .is_err()
        );
    }

    #[test]
    fn parse_wave7_edit_relight_residual_open_and_serve_flags() {
        // 1) albedo serve --max-workers (default 2, valid 1..=8, rejects 0 and 9)
        let serve_def = Cli::try_parse_from(["albedo", "serve"]).expect("serve default");
        match serve_def.command {
            Commands::Serve(args) => assert_eq!(args.max_workers, DEFAULT_MAX_WORKERS),
            other => panic!("unexpected command: {other:?}"),
        }
        let serve_4 =
            Cli::try_parse_from(["albedo", "serve", "--max-workers", "4"]).expect("serve 4");
        match serve_4.command {
            Commands::Serve(args) => assert_eq!(args.max_workers, 4),
            other => panic!("unexpected command: {other:?}"),
        }
        assert!(Cli::try_parse_from(["albedo", "serve", "--max-workers", "0"]).is_err());
        assert!(Cli::try_parse_from(["albedo", "serve", "--max-workers", "9"]).is_err());

        // 2) albedo open --isolation <shared|private> --project <ID>
        let open_priv = Cli::try_parse_from([
            "albedo",
            "open",
            "--session",
            "s_alpha",
            "--isolation",
            "private",
            "--project",
            "alpha",
        ])
        .expect("open private");
        match open_priv.command {
            Commands::Open(args) => {
                assert_eq!(args.session, "s_alpha");
                assert_eq!(args.isolation, Some(IsolationMode::Private));
                assert_eq!(args.project.as_deref(), Some("alpha"));
            }
            other => panic!("unexpected command: {other:?}"),
        }
        let open_shared =
            Cli::try_parse_from(["albedo", "open", "--isolation", "shared"]).expect("open shared");
        match open_shared.command {
            Commands::Open(args) => {
                assert_eq!(args.isolation, Some(IsolationMode::Shared));
                assert!(args.project.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // 3) albedo edit (and alias apply-ir)
        let edit_inline = Cli::try_parse_from([
            "albedo",
            "edit",
            "--session",
            "s1",
            "--agent-id",
            "agent_x",
            "--ops",
            r#"[{"op":"set_transform","object":"Cube"}]"#,
        ])
        .expect("edit inline");
        match edit_inline.command {
            Commands::Edit(args) => {
                assert_eq!(args.session, "s1");
                assert_eq!(args.agent_id.as_deref(), Some("agent_x"));
                assert!(args.ops.is_some());
                assert!(args.ops_file.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }
        let edit_alias = Cli::try_parse_from(["albedo", "apply-ir", "--ops-file", "ops.json"])
            .expect("apply-ir alias");
        match edit_alias.command {
            Commands::Edit(args) => {
                assert!(args.ops.is_none());
                assert_eq!(args.ops_file, Some(PathBuf::from("ops.json")));
            }
            other => panic!("unexpected command: {other:?}"),
        }
        assert!(Cli::try_parse_from(["albedo", "edit"]).is_err());
        assert!(
            Cli::try_parse_from(["albedo", "edit", "--ops", "[]", "--ops-file", "ops.json"])
                .is_err()
        );

        // 4) albedo relight
        let relight = Cli::try_parse_from([
            "albedo",
            "relight",
            "--session",
            "lit",
            "--camera",
            "MainCam",
            "--res",
            "1280x960",
            "--samples",
            "8",
            "--count",
            "1024",
            "--weights-file",
            "weights.json",
            "--out-dir",
            "relight_out",
            "--export-frames",
        ])
        .expect("parse relight");
        match relight.command {
            Commands::Relight(args) => {
                assert_eq!(args.session, "lit");
                assert_eq!(args.camera.as_deref(), Some("MainCam"));
                assert_eq!(args.res, Some([1280, 960]));
                assert_eq!(args.samples, Some(8));
                assert_eq!(args.count, Some(1024));
                assert_eq!(args.weights_file, Some(PathBuf::from("weights.json")));
                assert_eq!(args.out_dir, Some(PathBuf::from("relight_out")));
                assert_eq!(args.export_frames, Some(true));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // 5) albedo residual
        let residual = Cli::try_parse_from([
            "albedo",
            "residual",
            "--session",
            "res",
            "--camera",
            "HeroCam",
            "--res",
            "960x720",
            "--samples",
            "32",
            "--base-samples",
            "16",
            "--ops",
            r#"[{"op":"set_light","object":"Key"}]"#,
            "--out",
            "residual.png",
            "--compare-ref",
        ])
        .expect("parse residual");
        match residual.command {
            Commands::Residual(args) => {
                assert_eq!(args.session, "res");
                assert_eq!(args.camera.as_deref(), Some("HeroCam"));
                assert_eq!(args.res, Some([960, 720]));
                assert_eq!(args.samples, Some(32));
                assert_eq!(args.base_samples, Some(16));
                assert_eq!(args.out, PathBuf::from("residual.png"));
                assert_eq!(args.compare_ref, Some(true));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
