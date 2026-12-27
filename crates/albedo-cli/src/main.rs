//! Entrypoint for the `albedo` CLI binary.

mod cli;
mod mcp;

use std::io::{self, BufReader};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use albedo_arbiter::{
    ArbiterDaemon, ArbiterError, DaemonConfig, MemoryPolicy, WorkerCommand, default_store_dir,
    discover_blender_bin, discover_worker_dir, install_signal_handlers, resolve_worker_entry,
};
use albedo_proto::{
    BranchBisectParams, BranchCheckoutParams, BranchDiffParams, BranchSnapshotParams,
    DEFAULT_SESSION, ExportParams, LeaseAcquireParams, LeaseListParams, LeaseReleaseParams,
    METHOD_AGENT_OPTIMIZE_UNTIL, METHOD_ALBEDO_STATUS, METHOD_BRANCH_BISECT,
    METHOD_BRANCH_CHECKOUT, METHOD_BRANCH_DIFF, METHOD_BRANCH_SNAPSHOT, METHOD_EXPORT,
    METHOD_LEASE_ACQUIRE, METHOD_LEASE_LIST, METHOD_LEASE_RELEASE, METHOD_RENDER,
    METHOD_RENDER_LOOKDEV, METHOD_RENDER_ROI, METHOD_RENDER_SEQUENCE, METHOD_RENDER_TURBO,
    METHOD_SCENE_COMPRESS, METHOD_SCENE_IMPACT, METHOD_SCENE_INSPECT, METHOD_SCENE_MEMORY_AUDIT,
    METHOD_SCENE_SKELETON, METHOD_SESSION_CLOSE, METHOD_SESSION_OPEN, METHOD_SOLVE_DIFFERENTIABLE,
    METHOD_SOLVE_LIGHTING, METHOD_STORE_COMMITS, METHOD_VERIFY, OptimizeUntilParams,
    RenderLookdevParams, RenderParams, RenderRoiParams, RenderSequenceParams, RenderTurboParams,
    SceneCompressParams, SceneImpactParams, SceneInspectParams, SceneMemoryAuditParams,
    SceneSkeletonParams, SessionCloseParams, SessionOpenParams, SolveDifferentiableParams,
    SolveLightingParams, UnixRpcClient, VerifyParams, default_socket_path,
};
use clap::Parser;
use serde_json::{Value, json};

use crate::cli::{
    BranchArgs, BranchCommand, Cli, Commands, LeaseArgs, LeaseCommand, McpArgs, MemoryArgs,
    MemoryCommand, ServeArgs,
};
use crate::mcp::{McpDaemonBridge, SocketToolExecutor, serve_mcp_stdio};

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("albedo error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    let socket = cli.socket.unwrap_or_else(default_socket_path);
    let compact = cli.compact;

    match cli.command {
        Commands::Serve(args) => run_serve(socket, args),
        Commands::Mcp(args) => run_mcp(socket, args),
        Commands::Status(args) => {
            let result = call_daemon(
                &socket,
                METHOD_ALBEDO_STATUS,
                json!({ "skip_worker_health": args.skip_worker_health }),
            )?;
            print_json(&result, compact)
        }
        Commands::Open(args) => {
            let params = SessionOpenParams {
                session: args.session,
                blend_path: args.blend.map(|p| absolutize_path(&p)),
                reset: !args.no_reset,
            };
            let result = call_daemon_typed(&socket, METHOD_SESSION_OPEN, &params)?;
            print_json(&result, compact)
        }
        Commands::Close(args) => {
            let params = SessionCloseParams {
                session: args.session,
            };
            let result = call_daemon_typed(&socket, METHOD_SESSION_CLOSE, &params)?;
            print_json(&result, compact)
        }
        Commands::Inspect(args) => {
            let params = SceneInspectParams {
                session: args.session,
                include_materials: !args.no_materials,
            };
            let result = call_daemon_typed(&socket, METHOD_SCENE_INSPECT, &params)?;
            print_json(&result, compact)
        }
        Commands::Skeleton(args) => {
            let params = SceneSkeletonParams {
                session: args.session,
                max_objects: args.max_objects,
            };
            let result = call_daemon_typed(&socket, METHOD_SCENE_SKELETON, &params)?;
            print_json(&result, compact)
        }
        Commands::Impact(args) => {
            let params = SceneImpactParams {
                session: args.session,
                object: args.object,
                material: args.material,
            };
            let result = call_daemon_typed(&socket, METHOD_SCENE_IMPACT, &params)?;
            print_json(&result, compact)
        }
        Commands::Lease(LeaseArgs { action }) => match action {
            LeaseCommand::Acquire {
                session,
                agent_id,
                objects,
                ttl_secs,
            } => {
                let params = LeaseAcquireParams {
                    session,
                    agent_id,
                    objects,
                    ttl_secs,
                };
                let result = call_daemon_typed(&socket, METHOD_LEASE_ACQUIRE, &params)?;
                print_json(&result, compact)
            }
            LeaseCommand::Release {
                session,
                agent_id,
                objects,
            } => {
                let params = LeaseReleaseParams {
                    session,
                    agent_id,
                    objects,
                };
                let result = call_daemon_typed(&socket, METHOD_LEASE_RELEASE, &params)?;
                print_json(&result, compact)
            }
            LeaseCommand::List { session } => {
                let params = LeaseListParams { session };
                let result = call_daemon_typed(&socket, METHOD_LEASE_LIST, &params)?;
                print_json(&result, compact)
            }
        },
        Commands::Optimize(args) => {
            let mut spec_val = load_json_or_at_file(&args.spec_json, "--spec-json")?;
            let Some(map) = spec_val.as_object_mut() else {
                return Err("--spec-json must decode to a JSON object".to_owned());
            };
            if let Some(session) = args.session {
                map.insert("session".into(), Value::String(session));
            } else if !map.contains_key("session") {
                map.insert("session".into(), Value::String(DEFAULT_SESSION.to_owned()));
            }
            if let Some(agent_id) = args.agent_id {
                map.insert("agent_id".into(), Value::String(agent_id));
            }
            let params: OptimizeUntilParams = serde_json::from_value(spec_val)
                .map_err(|err| format!("invalid optimize_until specification: {err}"))?;
            let result = call_daemon_typed(&socket, METHOD_AGENT_OPTIMIZE_UNTIL, &params)?;
            print_json(&result, compact)
        }
        Commands::Verify(args) => {
            let params = VerifyParams {
                session: args.session,
                camera: args.camera,
                checks: args.checks,
                ground_z: args.ground_z,
                radiance_probe: args.radiance_probe,
            };
            let result = call_daemon_typed(&socket, METHOD_VERIFY, &params)?;
            print_json(&result, compact)
        }
        Commands::SolveLight(args) => {
            let params = SolveLightingParams {
                session: args.session,
                agent_id: args.agent_id,
                camera: args.camera,
                lights: args.lights,
                target_exr: args.target_exr.map(|p| absolutize_path(&p)),
                target_weights: args.target_weights,
                res: args.res,
                basis_samples: Some(args.samples),
                candidates: Some(args.candidates),
                region_mask: None,
                min_weight: args.min_weight,
                max_weight: args.max_weight,
                apply_solution: args.apply,
            };
            let result = call_daemon_typed(&socket, METHOD_SOLVE_LIGHTING, &params)?;
            print_json(&result, compact)
        }
        Commands::SolveDiff(args) => {
            let parameters = load_json_or_at_file(&args.params_json, "--params-json")?;
            if !parameters.is_array() && !parameters.is_object() {
                return Err("--params-json must decode to a JSON array or object".to_owned());
            }
            let params = SolveDifferentiableParams {
                session: args.session,
                agent_id: args.agent_id,
                target_image: absolutize_path(&args.target_image),
                parameters,
                max_steps: Some(args.max_steps),
                res: Some(args.res),
                mode: Some(args.mode.as_protocol_str().to_owned()),
                apply: Some(args.apply),
                camera: args.camera,
                seed: args.seed,
            };
            let result = call_daemon_typed(&socket, METHOD_SOLVE_DIFFERENTIABLE, &params)?;
            print_json(&result, compact)
        }
        Commands::Roi(args) => {
            let params = RenderRoiParams {
                session: args.session,
                object: args.object,
                camera: args.camera,
                pad: Some(args.pad),
                res: args.res,
                samples: Some(args.samples),
                output_path: absolutize_path(&args.out),
                shm_out: args.shm_out,
            };
            let result = call_daemon_typed(&socket, METHOD_RENDER_ROI, &params)?;
            print_json(&result, compact)
        }
        Commands::Render(args) => {
            let params = RenderParams {
                session: args.session,
                camera: args.camera,
                res: Some(args.res),
                samples: Some(args.samples),
                output_path: absolutize_path(&args.out),
                engine: args.engine.map(|e| e.as_protocol_str().to_owned()),
                curve_shape: args.curve_shape.map(|c| c.as_protocol_str().to_owned()),
                shm_out: args.shm_out,
            };
            let result = call_daemon_typed(&socket, METHOD_RENDER, &params)?;
            print_json(&result, compact)
        }
        Commands::Turbo(args) => {
            let (session_history, reset_history) =
                resolve_turbo_history_flags(args.keep_history, args.reset_history);
            let params = RenderTurboParams {
                session: args.session,
                camera: args.camera,
                res: Some(args.res),
                samples: Some(args.samples),
                scale: Some(args.scale),
                mode: Some(args.mode.as_protocol_str().to_owned()),
                jitter_frames: Some(args.jitter_frames),
                output_path: absolutize_path(&args.out),
                shm_out: args.shm_out,
                curve_shape: args.curve_shape.map(|c| c.as_protocol_str().to_owned()),
                color_pipeline: args.color_pipeline.map(|c| c.as_protocol_str().to_owned()),
                session_history,
                reset_history,
            };
            let result = call_daemon_typed(&socket, METHOD_RENDER_TURBO, &params)?;
            print_json(&result, compact)
        }
        Commands::Sequence(args) => {
            let params = RenderSequenceParams {
                session: args.session,
                camera: args.camera,
                res: Some(args.res),
                frames: Some(args.frames),
                orbit_deg: Some(args.orbit_deg),
                warmup_samples: Some(args.warmup_samples),
                samples: Some(args.samples),
                scale: Some(args.scale),
                mode: Some(args.mode.as_protocol_str().to_owned()),
                output_dir: absolutize_path(&args.out_dir),
                shm_out: args.shm_out,
                color_pipeline: Some(args.color_pipeline.as_protocol_str().to_owned()),
                curve_shape: args.curve_shape.map(|c| c.as_protocol_str().to_owned()),
            };
            let result = call_daemon_typed(&socket, METHOD_RENDER_SEQUENCE, &params)?;
            print_json(&result, compact)
        }
        Commands::Lookdev(args) => {
            let params = RenderLookdevParams {
                session: args.session,
                camera: args.camera,
                res: Some(args.res),
                samples: Some(args.samples),
                angles: args.angles,
                scale: Some(args.scale),
                output_path: args.out.map(|p| absolutize_path(&p)),
                output_dir: args.out_dir.map(|p| absolutize_path(&p)),
                shm_out: args.shm_out,
                raytracing: Some(!args.no_raytracing),
            };
            let result = call_daemon_typed(&socket, METHOD_RENDER_LOOKDEV, &params)?;
            print_json(&result, compact)
        }
        Commands::Memory(MemoryArgs { action }) => match action {
            MemoryCommand::Audit { session } => {
                let params = SceneMemoryAuditParams { session };
                let result = call_daemon_typed(&socket, METHOD_SCENE_MEMORY_AUDIT, &params)?;
                print_json(&result, compact)
            }
            MemoryCommand::Compress {
                session,
                agent_id,
                max_tex_res,
                no_dedup_meshes,
                no_purge_orphans,
                curve_shape,
            } => {
                let params = SceneCompressParams {
                    session,
                    agent_id,
                    dedup_meshes: Some(!no_dedup_meshes),
                    max_tex_res,
                    purge_orphans: Some(!no_purge_orphans),
                    curve_shape: curve_shape.map(|c| c.as_protocol_str().to_owned()),
                };
                let result = call_daemon_typed(&socket, METHOD_SCENE_COMPRESS, &params)?;
                print_json(&result, compact)
            }
        },
        Commands::Branch(BranchArgs { action }) => match action {
            BranchCommand::Snapshot { session, label } => {
                let params = BranchSnapshotParams { session, label };
                let result = call_daemon_typed(&socket, METHOD_BRANCH_SNAPSHOT, &params)?;
                print_json(&result, compact)
            }
            BranchCommand::Checkout {
                commit_id,
                session,
                agent_id,
            } => {
                let params = BranchCheckoutParams {
                    session,
                    agent_id,
                    commit_id,
                };
                let result = call_daemon_typed(&socket, METHOD_BRANCH_CHECKOUT, &params)?;
                print_json(&result, compact)
            }
            BranchCommand::Diff { from, to, session } => {
                let params = BranchDiffParams { session, from, to };
                let result = call_daemon_typed(&socket, METHOD_BRANCH_DIFF, &params)?;
                print_json(&result, compact)
            }
            BranchCommand::Bisect {
                commits,
                oracle_code,
                session,
            } => {
                let params = BranchBisectParams {
                    session,
                    commits,
                    oracle_code,
                };
                let result = call_daemon_typed(&socket, METHOD_BRANCH_BISECT, &params)?;
                print_json(&result, compact)
            }
            BranchCommand::List { session } => {
                let params = match session {
                    Some(s) => json!({ "session": s }),
                    None => json!({}),
                };
                let result = call_daemon(&socket, METHOD_STORE_COMMITS, params)?;
                print_json(&result, compact)
            }
        },
        Commands::Export(args) => {
            let params = ExportParams {
                session: args.session,
                format: args.format.as_protocol_str().to_owned(),
                output_path: absolutize_path(&args.out),
            };
            let result = call_daemon_typed(&socket, METHOD_EXPORT, &params)?;
            print_json(&result, compact)
        }
        Commands::Rpc(args) => {
            let params: Value = serde_json::from_str(&args.params)
                .map_err(|err| format!("invalid JSON for --params: {err}"))?;
            let result = call_daemon(&socket, &args.method, params)?;
            print_json(&result, compact)
        }
    }
}

fn run_serve(socket: PathBuf, args: ServeArgs) -> Result<(), String> {
    let blender_bin = args
        .blender
        .or_else(discover_blender_bin)
        .ok_or_else(|| ArbiterError::BlenderNotFound.to_string())?;

    let worker_dir = args
        .worker_dir
        .or_else(discover_worker_dir)
        .ok_or_else(|| {
            "worker directory not found; pass --worker-dir or set ALBEDO_WORKER_DIR".to_owned()
        })?;
    let worker_entry = resolve_worker_entry(&worker_dir).map_err(|e| e.to_string())?;
    let store_dir = args.store_dir.unwrap_or_else(default_store_dir);
    let policy =
        MemoryPolicy::new(args.soft_mem_pct, args.hard_mem_pct).map_err(|e| e.to_string())?;

    install_signal_handlers().map_err(|e| format!("failed to install signal handlers: {e}"))?;

    let config = DaemonConfig {
        client_socket: socket.clone(),
        worker_socket: None,
        worker_command: WorkerCommand::Blender {
            blender_bin: blender_bin.clone(),
            worker_entry: worker_entry.clone(),
            worker_dir: if worker_dir.is_dir() {
                Some(worker_dir)
            } else {
                worker_dir.parent().map(Path::to_path_buf)
            },
        },
        store_dir: store_dir.clone(),
        memory_policy: policy,
        override_total_ram_bytes: None,
        worker_ready_timeout: Duration::from_secs(30),
        worker_request_timeout: Duration::from_secs(600),
        respect_signals: true,
        verbose: args.verbose,
    };

    let handle = ArbiterDaemon::start(config).map_err(|e| e.to_string())?;
    eprintln!(
        "albedo daemon ready on {} (worker pid {:?}, blender {}, store {})",
        handle.client_socket().display(),
        handle.worker_pid(),
        blender_bin.display(),
        store_dir.display(),
    );

    handle.wait_until_shutdown();
    eprintln!("albedo daemon shut down cleanly");
    Ok(())
}

fn run_mcp(socket: PathBuf, args: McpArgs) -> Result<(), String> {
    let bridge = McpDaemonBridge {
        socket_path: socket,
        auto_start: args.auto_start,
        blender: args.blender,
        worker_dir: args.worker_dir,
        store_dir: args.store_dir,
    };
    let mut executor = SocketToolExecutor::new(bridge);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    serve_mcp_stdio(&mut reader, &mut writer, &mut executor).map_err(|e| e.to_string())
}

fn call_daemon_typed<P: serde::Serialize>(
    socket: &Path,
    method: &str,
    params: &P,
) -> Result<Value, String> {
    let val = serde_json::to_value(params).map_err(|e| e.to_string())?;
    call_daemon(socket, method, val)
}

fn call_daemon(socket: &Path, method: &str, params: Value) -> Result<Value, String> {
    let mut client = UnixRpcClient::connect(socket).map_err(|err| {
        format!(
            "cannot connect to Albedo daemon at {} ({err}); start it with `albedo serve`",
            socket.display()
        )
    })?;
    client
        .set_timeout(Some(Duration::from_secs(600)))
        .map_err(|e| e.to_string())?;
    client.call(method, params).map_err(|e| e.to_string())
}

fn print_json(value: &Value, compact: bool) -> Result<(), String> {
    let rendered = if compact {
        serde_json::to_string(value)
    } else {
        serde_json::to_string_pretty(value)
    }
    .map_err(|e| e.to_string())?;
    println!("{rendered}");
    Ok(())
}

fn absolutize_path(path: &Path) -> String {
    if path.is_absolute() {
        return path.display().to_string();
    }
    match std::env::current_dir() {
        Ok(cwd) => cwd.join(path).display().to_string(),
        Err(_) => path.display().to_string(),
    }
}

fn resolve_turbo_history_flags(
    keep_history: bool,
    reset_history: bool,
) -> (Option<bool>, Option<bool>) {
    match (keep_history, reset_history) {
        (true, false) => (Some(true), Some(false)),
        (true, true) => (Some(true), Some(true)),
        (false, true) => (None, Some(true)),
        (false, false) => (None, None),
    }
}

fn load_json_or_at_file(raw: &str, flag_name: &str) -> Result<Value, String> {
    if let Some(path) = raw.strip_prefix('@') {
        let content = std::fs::read_to_string(path)
            .map_err(|err| format!("failed to read JSON file '{path}' for {flag_name}: {err}"))?;
        serde_json::from_str(&content)
            .map_err(|err| format!("invalid JSON in file '{path}' for {flag_name}: {err}"))
    } else {
        serde_json::from_str(raw).map_err(|err| format!("invalid JSON for {flag_name}: {err}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_json_or_at_file_supports_inline_and_file_paths() {
        let inline = load_json_or_at_file(r#"{"object":"Cube","max_iters":6}"#, "--spec-json")
            .expect("inline json parses");
        assert_eq!(inline["object"], json!("Cube"));
        assert_eq!(inline["max_iters"], json!(6));

        let inline_arr = load_json_or_at_file(
            r#"[{"kind":"light_energy","target":"Key","min":10,"max":500}]"#,
            "--params-json",
        )
        .expect("inline json array parses");
        assert_eq!(inline_arr[0]["target"], json!("Key"));

        let path =
            std::env::temp_dir().join(format!("albedo-opt-spec-{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"{"session":"s9","object":"Sphere","max_iters":10}"#,
        )
        .expect("write spec file");
        let at_arg = format!("@{}", path.display());
        let from_file = load_json_or_at_file(&at_arg, "--spec-json").expect("@file json parses");
        let _ = std::fs::remove_file(&path);
        assert_eq!(from_file["session"], json!("s9"));
        assert_eq!(from_file["object"], json!("Sphere"));
    }

    #[test]
    fn resolve_turbo_history_flags_maps_combinations() {
        assert_eq!(resolve_turbo_history_flags(false, false), (None, None));
        assert_eq!(
            resolve_turbo_history_flags(true, false),
            (Some(true), Some(false))
        );
        assert_eq!(resolve_turbo_history_flags(false, true), (None, Some(true)));
        assert_eq!(
            resolve_turbo_history_flags(true, true),
            (Some(true), Some(true))
        );
    }
}
