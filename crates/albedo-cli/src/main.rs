//! Entrypoint for the `albedo` CLI binary.

mod cli;
mod mcp;

use std::io::{self, BufReader};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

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
    METHOD_RENDER_LOOKDEV, METHOD_RENDER_RELIGHT_BATCH, METHOD_RENDER_RESIDUAL_EDIT,
    METHOD_RENDER_ROI, METHOD_RENDER_SEQUENCE, METHOD_RENDER_TURBO, METHOD_SCENE_APPLY_IR,
    METHOD_SCENE_COMPRESS, METHOD_SCENE_IMPACT, METHOD_SCENE_INSPECT, METHOD_SCENE_MEMORY_AUDIT,
    METHOD_SCENE_SKELETON, METHOD_SESSION_CLOSE, METHOD_SESSION_OPEN, METHOD_SOLVE_DIFFERENTIABLE,
    METHOD_SOLVE_LIGHTING, METHOD_STORE_COMMITS, METHOD_VERIFY, OptimizeUntilParams,
    RenderLookdevParams, RenderParams, RenderRelightBatchParams, RenderResidualEditParams,
    RenderRoiParams, RenderSequenceParams, RenderTurboParams, SceneApplyIrParams,
    SceneCompressParams, SceneImpactParams, SceneInspectParams, SceneMemoryAuditParams,
    SceneSkeletonParams, SessionCloseParams, SessionOpenParams, SolveDifferentiableParams,
    SolveLightingParams, UnixRpcClient, VerifyParams, default_socket_path,
};
use albedo_sync::burst::{Engine, Frame, Node, render};
use albedo_sync::{ChunkStore, FastCdcChunker, SyncClient, SyncServer, diff_manifests};
use clap::Parser;
use serde_json::{Value, json};

use crate::cli::{
    BranchArgs, BranchCommand, Cli, Commands, LeaseArgs, LeaseCommand, McpArgs, MemoryArgs,
    MemoryCommand, ServeArgs, SyncArgs, SyncCommand,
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
                isolation: args.isolation.map(|m| m.into_proto()),
                project_id: args.project,
            };
            let result = call_daemon_typed(&socket, METHOD_SESSION_OPEN, &params)?;
            print_json(&result, compact)
        }
        Commands::Edit(args) => {
            let ops_val = match (args.ops, args.ops_file) {
                (Some(raw), None) => load_json_or_at_file(&raw, "--ops")?,
                (None, Some(path)) => {
                    let content = std::fs::read_to_string(&path).map_err(|err| {
                        format!("failed to read ops file '{}': {err}", path.display())
                    })?;
                    serde_json::from_str(&content).map_err(|err| {
                        format!("invalid JSON in ops file '{}': {err}", path.display())
                    })?
                }
                _ => return Err("exactly one of --ops or --ops-file must be provided".to_owned()),
            };
            let Some(ops) = ops_val.as_array().cloned() else {
                return Err("SceneIR ops must be a JSON array of operation objects".to_owned());
            };
            let params = SceneApplyIrParams {
                session: args.session,
                agent_id: args.agent_id,
                ops,
            };
            let result = call_daemon_typed(&socket, METHOD_SCENE_APPLY_IR, &params)?;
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
                backend: args.backend.map(|b| b.as_protocol_str().to_owned()),
                prb_max_mem_mb: args.prb_max_mem_mb,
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
                upscale_factor: args.upscale_factor,
                inprocess_metalfx: args.inprocess_metalfx,
                shm_direct: args.shm_direct,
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
                upscale_factor: args.upscale_factor,
                inprocess_metalfx: args.inprocess_metalfx,
                shm_direct: args.shm_direct,
                subframes: args.subframes,
                refine_fraction: args.refine_fraction,
                refine_samples: args.refine_samples,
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
                checkpoint_frames: args.checkpoint_frames,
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
                hair_lod: args.hair_lod.map(|h| h.as_protocol_str().to_owned()),
                format: args.format.map(|f| f.as_protocol_str().to_owned()),
                jpeg_quality: args.jpeg_quality,
                persistent_preview: args.persistent_preview,
                inprocess_upscale: args.inprocess_upscale,
            };
            let result = call_daemon_typed(&socket, METHOD_RENDER_LOOKDEV, &params)?;
            print_json(&result, compact)
        }
        Commands::Relight(args) => {
            let params = RenderRelightBatchParams {
                session: args.session,
                camera: args.camera,
                res: args.res,
                samples: args.samples,
                count: args.count,
                weights_file: args.weights_file.map(|p| absolutize_path(&p)),
                output_dir: args.out_dir.map(|p| absolutize_path(&p)),
                export_frames: args.export_frames,
            };
            let result = call_daemon_typed(&socket, METHOD_RENDER_RELIGHT_BATCH, &params)?;
            print_json(&result, compact)
        }
        Commands::Residual(args) => {
            let ops_val = load_json_or_at_file(&args.ops, "--ops")?;
            let Some(ops) = ops_val.as_array().cloned() else {
                return Err("--ops must decode to a JSON array of SceneIR operations".to_owned());
            };
            let params = RenderResidualEditParams {
                session: args.session,
                camera: args.camera,
                res: args.res,
                samples: args.samples,
                base_samples: args.base_samples,
                ops,
                output_path: absolutize_path(&args.out),
                compare_ref: args.compare_ref,
            };
            let result = call_daemon_typed(&socket, METHOD_RENDER_RESIDUAL_EDIT, &params)?;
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
                astc_sidecars,
                astc_block_size,
            } => {
                let params = SceneCompressParams {
                    session,
                    agent_id,
                    dedup_meshes: Some(!no_dedup_meshes),
                    max_tex_res,
                    purge_orphans: Some(!no_purge_orphans),
                    curve_shape: curve_shape.map(|c| c.as_protocol_str().to_owned()),
                    astc_sidecars,
                    astc_block_size,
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
        Commands::Sync(SyncArgs { action }) => match action {
            SyncCommand::Fingerprint { file } => {
                let scene = albedo_sync::chunk_file(&file).map_err(|e| e.to_string())?;
                print_json(
                    &json!({"scene": scene.file_hash, "bytes": scene.total_bytes}),
                    compact,
                )
            }
            SyncCommand::Node {
                engine,
                bind,
                root,
                approve,
            } => Node {
                blender: engine.blender,
                worker: engine.worker,
                ocio: engine.ocio,
                root,
                approved: approve,
            }
            .serve(bind)
            .map_err(|e| e.to_string()),
            SyncCommand::Burst {
                engine,
                file,
                output,
                nodes,
                parallel,
                width,
                height,
                samples,
                seed,
                frame,
            } => {
                let engine = Engine::read(&engine.blender, &engine.worker, &engine.ocio)
                    .map_err(|e| e.to_string())?;
                let report = render(
                    &file,
                    engine,
                    Frame {
                        width,
                        height,
                        samples,
                        seed,
                        frame,
                    },
                    &nodes,
                    parallel,
                    &output,
                )
                .map_err(|e| e.to_string())?;
                print_json(&json!(report), compact)
            }
            SyncCommand::Serve {
                bind,
                store_dir,
                out_dir,
            } => run_sync_serve(&bind, store_dir, out_dir),
            SyncCommand::Push {
                addr,
                file,
                remote_path,
            } => run_sync_push(&addr, &file, remote_path, compact),
            SyncCommand::Diff { file, base } => run_sync_diff(&file, &base, compact),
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
        max_workers: args.max_workers,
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

fn build_tokio_runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| format!("failed to initialize async runtime: {err}"))
}

fn run_sync_serve(bind: &str, store_dir: PathBuf, out_dir: PathBuf) -> Result<(), String> {
    let rt = build_tokio_runtime()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(bind)
            .await
            .map_err(|err| format!("failed to bind sync listener on '{bind}': {err}"))?;
        let actual_addr = listener
            .local_addr()
            .map_err(|err| format!("failed to query bound listener address: {err}"))?;

        ChunkStore::open(&store_dir).map_err(|err| {
            format!(
                "failed to initialize sync chunk store at '{}': {err}",
                store_dir.display()
            )
        })?;
        std::fs::create_dir_all(&out_dir).map_err(|err| {
            format!(
                "failed to create sync output directory '{}': {err}",
                out_dir.display()
            )
        })?;

        let banner = json!({
            "ok": true,
            "listening": actual_addr.to_string(),
            "store_dir": store_dir.display().to_string(),
            "out_dir": out_dir.display().to_string(),
        });
        let banner_line = serde_json::to_string(&banner).map_err(|e| e.to_string())?;
        eprintln!("{banner_line}");

        SyncServer::serve(listener, &store_dir, &out_dir)
            .await
            .map_err(|err| format!("sync server exited with error: {err}"))
    })
}

fn run_sync_push(
    addr: &str,
    file: &Path,
    remote_path: Option<String>,
    compact: bool,
) -> Result<(), String> {
    let remote_rel = resolve_remote_path(file, remote_path)?;
    let rt = build_tokio_runtime()?;
    let report = rt
        .block_on(SyncClient::sync_file(addr, file, &remote_rel))
        .map_err(|err| format!("sync push failed: {err}"))?;
    let val = serde_json::to_value(&report).map_err(|e| e.to_string())?;
    print_json(&val, compact)
}

fn run_sync_diff(file: &Path, base: &Path, compact: bool) -> Result<(), String> {
    let diff = compute_sync_diff(file, base)?;
    print_json(&diff, compact)
}

fn resolve_remote_path(file: &Path, remote_path: Option<String>) -> Result<String, String> {
    match remote_path {
        Some(path) => Ok(path),
        None => file
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .ok_or_else(|| {
                format!(
                    "cannot derive default --remote-path from '{}'; pass --remote-path explicitly",
                    file.display()
                )
            }),
    }
}

fn compute_sync_diff(file: &Path, base: &Path) -> Result<Value, String> {
    let started = Instant::now();
    let chunker = FastCdcChunker::with_defaults();
    let base_manifest = chunker
        .chunk_file(base)
        .map_err(|err| format!("failed to chunk base file '{}': {err}", base.display()))?;
    let file_manifest = chunker
        .chunk_file(file)
        .map_err(|err| format!("failed to chunk file '{}': {err}", file.display()))?;
    let known_hashes = base_manifest.unique_chunk_hashes();
    let plan = diff_manifests(&file_manifest, &known_hashes);
    let elapsed_ms = started.elapsed().as_millis() as u64;

    Ok(json!({
        "base_bytes": base_manifest.total_bytes,
        "file_bytes": file_manifest.total_bytes,
        "chunks_total": plan.total_chunks,
        "chunks_missing": plan.missing_chunks.len(),
        "transferred_bytes": plan.tx_bytes,
        "reused_bytes": plan.reused_bytes,
        "savings_ratio": plan.reuse_ratio,
        "elapsed_ms": elapsed_ms,
    }))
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

    #[test]
    fn resolve_remote_path_defaults_to_basename_and_honors_override() {
        assert_eq!(
            resolve_remote_path(Path::new("/tmp/assets/hero.blend"), None)
                .expect("default basename"),
            "hero.blend"
        );
        assert_eq!(
            resolve_remote_path(
                Path::new("/tmp/assets/hero.blend"),
                Some("shots/s01/hero.blend".to_owned())
            )
            .expect("explicit override"),
            "shots/s01/hero.blend"
        );
        assert!(resolve_remote_path(Path::new("/"), None).is_err());
    }

    #[test]
    fn compute_sync_diff_reports_exact_savings() {
        let dir =
            std::env::temp_dir().join(format!("albedo-sync-diff-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let base_path = dir.join("base.bin");
        let edited_path = dir.join("edited.bin");

        let mut data = vec![0u8; 512 * 1024];
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        for byte in &mut data {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *byte = (state >> 56) as u8;
        }
        std::fs::write(&base_path, &data).expect("write base");

        let identical = compute_sync_diff(&base_path, &base_path).expect("identical diff");
        assert_eq!(identical["base_bytes"], json!(data.len() as u64));
        assert_eq!(identical["file_bytes"], json!(data.len() as u64));
        assert_eq!(identical["chunks_missing"], json!(0));
        assert_eq!(identical["transferred_bytes"], json!(0));
        assert_eq!(identical["reused_bytes"], json!(data.len() as u64));
        assert_eq!(identical["savings_ratio"], json!(1.0));
        assert!(identical["elapsed_ms"].is_u64());

        // Mutate a small middle window and confirm high FastCDC chunk reuse.
        for b in &mut data[200_000..200_512] {
            *b ^= 0xAA;
        }
        std::fs::write(&edited_path, &data).expect("write edited");

        let delta = compute_sync_diff(&edited_path, &base_path).expect("edited diff");
        let tx = delta["transferred_bytes"].as_u64().expect("tx u64");
        let reused = delta["reused_bytes"].as_u64().expect("reused u64");
        let ratio = delta["savings_ratio"].as_f64().expect("ratio f64");
        assert_eq!(tx + reused, data.len() as u64);
        assert!(tx > 0 && tx < data.len() as u64 / 4, "unexpected tx={tx}");
        assert!(ratio > 0.75, "expected >75% savings, got {ratio}");
        assert!(delta["chunks_total"].as_u64().expect("chunks_total") > 1);
        assert!(delta["chunks_missing"].as_u64().expect("chunks_missing") >= 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
