//! Command-line argument definitions and parsers for the `albedo` binary.

use std::path::PathBuf;

use clap::{ArgGroup, Args, Parser, Subcommand, ValueEnum};

use albedo_arbiter::memory::{DEFAULT_HARD_WATERMARK_PCT, DEFAULT_SOFT_WATERMARK_PCT};
use albedo_proto::{DEFAULT_LEASE_TTL_SECS, DEFAULT_SESSION};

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
    /// Run the resident Albedo arbiter daemon supervising a single Blender 5.2 worker.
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
    /// Render a tightly cropped region-of-interest around a target object.
    Roi(RoiArgs),
    /// Render a frame using persistent Cycles MetalRT or EEVEE.
    Render(RenderArgs),
    /// Render a frame via half-res Cycles MetalRT + Apple Silicon MetalFX upscaling (`render.turbo`).
    Turbo(RenderTurboArgs),
    /// Scene branch snapshot, checkout, diff, bisect, and store listing commands.
    Branch(BranchArgs),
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

    /// Also emit a zero-copy `ALBEDO01` binary shared-memory frame alongside the output file.
    #[arg(long)]
    pub shm_out: bool,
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
                assert!(args.shm_out);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let turbo_spatial = Cli::try_parse_from([
            "albedo",
            "turbo",
            "--out",
            "spatial.png",
            "--mode",
            "spatial",
        ])
        .expect("parse turbo spatial");
        match turbo_spatial.command {
            Commands::Turbo(args) => {
                assert_eq!(args.mode, TurboMode::Spatial);
                assert_eq!(args.mode.as_protocol_str(), "spatial");
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
