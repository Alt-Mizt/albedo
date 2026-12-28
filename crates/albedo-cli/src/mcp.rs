//! Model Context Protocol (`2024-11-05`) stdio JSON-RPC 2.0 server for Albedo.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use albedo_proto::{
    METHOD_AGENT_OPTIMIZE_UNTIL, METHOD_ALBEDO_STATUS, METHOD_BRANCH_BISECT,
    METHOD_BRANCH_CHECKOUT, METHOD_BRANCH_DIFF, METHOD_BRANCH_SNAPSHOT, METHOD_EXPORT,
    METHOD_LEASE_ACQUIRE, METHOD_LEASE_LIST, METHOD_LEASE_RELEASE, METHOD_PING, METHOD_RENDER,
    METHOD_RENDER_LOOKDEV, METHOD_RENDER_RELIGHT_BATCH, METHOD_RENDER_RESIDUAL_EDIT,
    METHOD_RENDER_ROI, METHOD_RENDER_SEQUENCE, METHOD_RENDER_TURBO, METHOD_SCENE_APPLY_IR,
    METHOD_SCENE_COMPRESS, METHOD_SCENE_IMPACT, METHOD_SCENE_INSPECT, METHOD_SCENE_MEMORY_AUDIT,
    METHOD_SCENE_SKELETON, METHOD_SESSION_CLOSE, METHOD_SESSION_OPEN, METHOD_SOLVE_CONSTRAINTS,
    METHOD_SOLVE_DIFFERENTIABLE, METHOD_SOLVE_LIGHTING, METHOD_VERIFY, ProtoError, RpcError, RpcId,
    RpcRequest, RpcResponse, UnixRpcClient, read_ndjson, write_ndjson,
};
use serde_json::{Value, json};

/// Supported MCP specification protocol version.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Configuration for connecting an MCP stdio server to the Albedo daemon.
#[derive(Debug, Clone)]
pub struct McpDaemonBridge {
    pub socket_path: PathBuf,
    pub auto_start: bool,
    pub blender: Option<PathBuf>,
    pub worker_dir: Option<PathBuf>,
    pub store_dir: Option<PathBuf>,
}

/// Execution backend invoked when MCP clients call a tool.
pub trait ToolExecutor {
    fn invoke(&mut self, method: &str, params: Value) -> Result<Value, String>;
}

/// Daemon-backed [`ToolExecutor`] communicating over the Albedo Unix domain socket.
pub struct SocketToolExecutor {
    bridge: McpDaemonBridge,
    client: Option<UnixRpcClient>,
}

impl SocketToolExecutor {
    pub fn new(bridge: McpDaemonBridge) -> Self {
        Self {
            bridge,
            client: None,
        }
    }

    fn ensure_connected(&mut self) -> Result<&mut UnixRpcClient, String> {
        if self.client.is_none() {
            match UnixRpcClient::connect(&self.bridge.socket_path) {
                Ok(mut client) => {
                    let _ = client.set_timeout(Some(Duration::from_secs(600)));
                    self.client = Some(client);
                }
                Err(connect_err) => {
                    if !self.bridge.auto_start {
                        return Err(format!(
                            "failed to connect to Albedo daemon at {} ({connect_err}); start it with `albedo serve` or pass `--auto-start`",
                            self.bridge.socket_path.display()
                        ));
                    }
                    spawn_background_daemon(&self.bridge)?;
                    let client =
                        wait_for_daemon_ready(&self.bridge.socket_path, Duration::from_secs(30))?;
                    self.client = Some(client);
                }
            }
        }
        self.client
            .as_mut()
            .ok_or_else(|| "daemon client unavailable".to_owned())
    }
}

impl ToolExecutor for SocketToolExecutor {
    fn invoke(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let client = self.ensure_connected()?;
        match client.call(method, params.clone()) {
            Ok(val) => Ok(val),
            Err(ProtoError::Io(_) | ProtoError::UnexpectedEof) => {
                // Reconnect once in case the daemon was restarted between tool calls.
                self.client = None;
                let client = self.ensure_connected()?;
                client.call(method, params).map_err(|err| err.to_string())
            }
            Err(err) => Err(err.to_string()),
        }
    }
}

fn spawn_background_daemon(bridge: &McpDaemonBridge) -> Result<(), String> {
    let exe = std::env::current_exe()
        .map_err(|err| format!("failed to locate current albedo executable: {err}"))?;
    let mut cmd = Command::new(exe);
    cmd.arg("serve").arg("--socket").arg(&bridge.socket_path);
    if let Some(blender) = &bridge.blender {
        cmd.arg("--blender").arg(blender);
    }
    if let Some(worker_dir) = &bridge.worker_dir {
        cmd.arg("--worker-dir").arg(worker_dir);
    }
    if let Some(store_dir) = &bridge.store_dir {
        cmd.arg("--store-dir").arg(store_dir);
    }
    // Never inherit MCP stdio pipes so the child cannot corrupt JSON-RPC stdout framing.
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    cmd.spawn()
        .map_err(|err| format!("failed to auto-start `albedo serve`: {err}"))?;
    Ok(())
}

fn wait_for_daemon_ready(socket_path: &Path, timeout: Duration) -> Result<UnixRpcClient, String> {
    let deadline = Instant::now() + timeout;
    let mut last_err = String::from("timed out waiting for daemon socket");
    while Instant::now() < deadline {
        if socket_path.exists() {
            match UnixRpcClient::connect(socket_path) {
                Ok(mut client) => {
                    let _ = client.set_timeout(Some(Duration::from_secs(5)));
                    match client.call(METHOD_PING, json!({})) {
                        Ok(_) => {
                            let _ = client.set_timeout(Some(Duration::from_secs(600)));
                            return Ok(client);
                        }
                        Err(err) => last_err = err.to_string(),
                    }
                }
                Err(err) => last_err = err.to_string(),
            }
        }
        thread::sleep(Duration::from_millis(50));
    }
    Err(format!(
        "auto-started daemon at {} did not become ready within {:?}: {last_err}",
        socket_path.display(),
        timeout
    ))
}

/// Run the MCP stdio JSON-RPC loop until EOF on `reader`.
pub fn serve_mcp_stdio<R: BufRead, W: Write, E: ToolExecutor>(
    reader: &mut R,
    writer: &mut W,
    executor: &mut E,
) -> Result<(), ProtoError> {
    loop {
        match read_ndjson::<_, RpcRequest>(reader) {
            Ok(Some(req)) => {
                if let Some(resp) = handle_mcp_request(req, executor) {
                    write_ndjson(writer, &resp)?;
                }
            }
            Ok(None) => return Ok(()),
            Err(ProtoError::Json(err)) => {
                let resp = RpcResponse::err(RpcId::Null, RpcError::parse_error(err.to_string()));
                write_ndjson(writer, &resp)?;
            }
            Err(err) => return Err(err),
        }
    }
}

/// Process a single MCP JSON-RPC request; returns `None` for notifications.
pub fn handle_mcp_request<E: ToolExecutor>(
    req: RpcRequest,
    executor: &mut E,
) -> Option<RpcResponse> {
    if let Err(err) = req.validate() {
        return req.id.map(|id| RpcResponse::err(id, err));
    }

    // Notifications (e.g. `notifications/initialized`, `notifications/cancelled`) emit no reply.
    if req.is_notification() || req.method.starts_with("notifications/") {
        return None;
    }

    let id = req.id.unwrap_or(RpcId::Null);

    let response = match req.method.as_str() {
        "initialize" => RpcResponse::ok(
            id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {
                        "listChanged": false
                    }
                },
                "serverInfo": {
                    "name": "albedo",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }),
        ),
        "ping" => RpcResponse::ok(id, json!({})),
        "tools/list" => RpcResponse::ok(id, json!({ "tools": mcp_tool_definitions() })),
        "tools/call" => handle_tool_call(id, &req.params, executor),
        other => RpcResponse::err(id, RpcError::method_not_found(other)),
    };

    Some(response)
}

fn handle_tool_call<E: ToolExecutor>(id: RpcId, params: &Value, executor: &mut E) -> RpcResponse {
    let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
        return RpcResponse::err(
            id,
            RpcError::invalid_params("missing required field 'name'"),
        );
    };

    let Some(rpc_method) = map_tool_to_rpc_method(tool_name) else {
        return RpcResponse::err(
            id,
            RpcError::invalid_params(format!("unknown Albedo MCP tool: {tool_name}")),
        );
    };

    let arguments = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    if !arguments.is_object() {
        return RpcResponse::err(
            id,
            RpcError::invalid_params("'arguments' must be a JSON object"),
        );
    }

    match executor.invoke(rpc_method, arguments) {
        Ok(result) => {
            let text = serde_json::to_string_pretty(&result).unwrap_or_else(|_| result.to_string());
            RpcResponse::ok(
                id,
                json!({
                    "content": [
                        {
                            "type": "text",
                            "text": text
                        }
                    ],
                    "isError": false
                }),
            )
        }
        Err(err_msg) => RpcResponse::ok(
            id,
            json!({
                "content": [
                    {
                        "type": "text",
                        "text": err_msg
                    }
                ],
                "isError": true
            }),
        ),
    }
}

/// Map an MCP tool name to the corresponding Albedo JSON-RPC method.
pub fn map_tool_to_rpc_method(tool_name: &str) -> Option<&'static str> {
    match tool_name {
        "albedo_status" => Some(METHOD_ALBEDO_STATUS),
        "albedo_session_open" => Some(METHOD_SESSION_OPEN),
        "albedo_session_close" => Some(METHOD_SESSION_CLOSE),
        "albedo_inspect" => Some(METHOD_SCENE_INSPECT),
        "albedo_skeleton" => Some(METHOD_SCENE_SKELETON),
        "albedo_impact" => Some(METHOD_SCENE_IMPACT),
        "albedo_apply_ir" => Some(METHOD_SCENE_APPLY_IR),
        "albedo_verify" => Some(METHOD_VERIFY),
        "albedo_solve_lighting" => Some(METHOD_SOLVE_LIGHTING),
        "albedo_solve_constraints" => Some(METHOD_SOLVE_CONSTRAINTS),
        "albedo_optimize_until" => Some(METHOD_AGENT_OPTIMIZE_UNTIL),
        "albedo_render_roi" => Some(METHOD_RENDER_ROI),
        "albedo_render" => Some(METHOD_RENDER),
        "albedo_render_turbo" => Some(METHOD_RENDER_TURBO),
        "albedo_render_sequence" => Some(METHOD_RENDER_SEQUENCE),
        "albedo_render_lookdev" => Some(METHOD_RENDER_LOOKDEV),
        "albedo_relight_batch" => Some(METHOD_RENDER_RELIGHT_BATCH),
        "albedo_render_residual" => Some(METHOD_RENDER_RESIDUAL_EDIT),
        "albedo_memory_audit" => Some(METHOD_SCENE_MEMORY_AUDIT),
        "albedo_scene_compress" => Some(METHOD_SCENE_COMPRESS),
        "albedo_solve_differentiable" => Some(METHOD_SOLVE_DIFFERENTIABLE),
        "albedo_branch_snapshot" => Some(METHOD_BRANCH_SNAPSHOT),
        "albedo_branch_checkout" => Some(METHOD_BRANCH_CHECKOUT),
        "albedo_branch_diff" => Some(METHOD_BRANCH_DIFF),
        "albedo_branch_bisect" => Some(METHOD_BRANCH_BISECT),
        "albedo_export" => Some(METHOD_EXPORT),
        "albedo_lease_acquire" => Some(METHOD_LEASE_ACQUIRE),
        "albedo_lease_release" => Some(METHOD_LEASE_RELEASE),
        "albedo_lease_list" => Some(METHOD_LEASE_LIST),
        _ => None,
    }
}

/// Return the full typed JSON-Schema catalog of Albedo MCP tools.
pub fn mcp_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "albedo_status",
            "description": "Return live Albedo arbiter Unified Memory telemetry (daemon + worker + child helpers phys_footprint), end-to-end and queue-wait p50/p95 stats, fair scheduler & read-cache counters, active sessions, and resident Blender 5.2 worker health.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "skip_worker_health": { "type": "boolean", "description": "Skip querying worker health and return arbiter telemetry only." }
                }
            }
        }),
        json!({
            "name": "albedo_session_open",
            "description": "Open or reset an isolated scene session inside the resident Blender 5.2 MetalRT worker, optionally loading a .blend file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default", "description": "Isolated session identifier." },
                    "blend_path": { "type": ["string", "null"], "description": "Optional absolute path to a .blend file to load." },
                    "reset": { "type": "boolean", "default": true, "description": "Reset existing session scene before loading." },
                    "isolation": { "type": "string", "enum": ["shared", "private"], "description": "Worker process isolation mode (private routes onto a dedicated Blender worker when pool max_workers > 1)." },
                    "project_id": { "type": ["string", "null"], "description": "Optional project identifier; sessions sharing the same project_id share a warm worker." }
                }
            }
        }),
        json!({
            "name": "albedo_session_close",
            "description": "Close a named scene session and release its scene and orphan datablocks.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default", "description": "Session identifier to close." }
                }
            }
        }),
        json!({
            "name": "albedo_inspect",
            "description": "Return a compact structured world skeleton (objects, world AABBs, dimensions, poly/curve counts, materials, lights, cameras).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "include_materials": { "type": "boolean", "default": true }
                }
            }
        }),
        json!({
            "name": "albedo_skeleton",
            "description": "Return an ultra-compact bounded world skeleton summarizing top objects, bounds, and counts within tight token budgets.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "max_objects": { "type": "integer", "minimum": 1, "description": "Maximum number of scene objects to include in the skeleton." }
                }
            }
        }),
        json!({
            "name": "albedo_impact",
            "description": "Compute the downstream dependency and blast-radius graph for a target scene object or material before mutating it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "object": { "type": ["string", "null"], "description": "Scene object name to inspect impact for." },
                    "material": { "type": ["string", "null"], "description": "Material name to inspect impact for." }
                }
            }
        }),
        json!({
            "name": "albedo_apply_ir",
            "description": "Apply declarative, context-free SceneIR mutations (primitives, transforms, lights, cameras, PBR materials, bulk mesh/fcurve uploads, deletes) with zero bpy.ops overhead.",
            "inputSchema": {
                "type": "object",
                "required": ["ops"],
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "agent_id": { "type": "string", "description": "Caller agent identity for shared-scene lease validation." },
                    "ops": {
                        "type": "array",
                        "description": "Ordered list of SceneIR operation objects.",
                        "items": { "type": "object" }
                    }
                }
            }
        }),
        json!({
            "name": "albedo_verify",
            "description": "Run the sub-10ms X-Ray verification suite catching mesh interpenetrations, buried parts, floating/sunk grounding, framing clipping, shader/glTF lint, and optional radiance probe.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "camera": { "type": ["string", "null"] },
                    "checks": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["geometry", "visibility", "grounding", "framing", "materials", "radiance"]
                        }
                    },
                    "ground_z": { "type": "number", "default": 0.0 },
                    "radiance_probe": { "type": "boolean", "default": false }
                }
            }
        }),
        json!({
            "name": "albedo_solve_lighting",
            "description": "Run the unbiased two-basis linear light-group inverse lighting solver with fixed-emission separation and fast candidate rig scoring.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "agent_id": { "type": "string", "description": "Caller agent identity for shared-scene lease validation." },
                    "camera": { "type": ["string", "null"] },
                    "lights": { "type": ["array", "null"], "items": { "type": "string" } },
                    "target_exr": { "type": ["string", "null"] },
                    "target_weights": { "type": ["array", "null"], "items": { "type": "number" } },
                    "res": { "type": "array", "items": { "type": "integer" }, "minItems": 2, "maxItems": 2 },
                    "basis_samples": { "type": "integer", "default": 16 },
                    "candidates": { "type": "integer", "default": 512 },
                    "region_mask": { "type": ["object", "array", "null"] },
                    "min_weight": { "type": "number", "default": 0.0 },
                    "max_weight": { "type": "number", "default": 5.0 },
                    "apply_solution": { "type": "boolean", "default": false }
                }
            }
        }),
        json!({
            "name": "albedo_solve_constraints",
            "description": "Solve inverse procedural/geometry constraints (height, width, depth, min_z, center_z) via damped Gauss-Newton with automatic rollback.",
            "inputSchema": {
                "type": "object",
                "required": ["object", "targets", "params"],
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "agent_id": { "type": "string", "description": "Caller agent identity for shared-scene lease validation." },
                    "object": { "type": "string" },
                    "targets": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["metric", "value"],
                            "properties": {
                                "metric": { "type": "string", "enum": ["height", "width", "depth", "min_z", "center_z"] },
                                "value": { "type": "number" }
                            }
                        }
                    },
                    "params": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["kind", "target", "min", "max"],
                            "properties": {
                                "kind": { "type": "string", "enum": ["modifier_input", "transform"] },
                                "target": { "type": "string" },
                                "min": { "type": "number" },
                                "max": { "type": "number" }
                            }
                        }
                    },
                    "max_iters": { "type": "integer", "default": 12 }
                }
            }
        }),
        json!({
            "name": "albedo_optimize_until",
            "description": "Run a bounded autonomous optimization loop inside the resident worker until target metrics and verification oracles pass (with rollback safety).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "agent_id": { "type": "string", "description": "Caller agent identity for shared-scene lease validation." },
                    "object": { "type": ["string", "null"] },
                    "camera": { "type": ["string", "null"] },
                    "ground_z": { "type": "number", "default": 0.0 },
                    "checks": { "type": "array", "items": { "type": "string" } },
                    "targets": { "type": "array", "items": { "type": "object" } },
                    "params": { "type": "array", "items": { "type": "object" } },
                    "max_iters": { "type": "integer", "default": 12 },
                    "rollback_on_fail": { "type": "boolean", "default": true }
                }
            }
        }),
        json!({
            "name": "albedo_render_roi",
            "description": "Project a target object into camera NDC and render only the padded cropped region at full optical resolution.",
            "inputSchema": {
                "type": "object",
                "required": ["object", "output_path"],
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "object": { "type": "string" },
                    "camera": { "type": ["string", "null"] },
                    "pad": { "type": "number", "default": 1.8 },
                    "res": { "type": "array", "items": { "type": "integer" }, "minItems": 2, "maxItems": 2 },
                    "samples": { "type": "integer", "default": 48 },
                    "output_path": { "type": "string" },
                    "shm_out": { "type": "boolean", "default": false, "description": "Write an ALBEDO01 zero-copy binary shared-memory frame alongside output_path." }
                }
            }
        }),
        json!({
            "name": "albedo_render",
            "description": "Render a full frame via persistent Cycles MetalRT or EEVEE.",
            "inputSchema": {
                "type": "object",
                "required": ["output_path"],
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "camera": { "type": ["string", "null"] },
                    "res": { "type": "array", "items": { "type": "integer" }, "minItems": 2, "maxItems": 2 },
                    "samples": { "type": "integer", "default": 64 },
                    "output_path": { "type": "string" },
                    "engine": { "type": "string", "enum": ["CYCLES", "BLENDER_EEVEE"] },
                    "curve_shape": { "type": "string", "enum": ["RIBBONS", "THICK"] },
                    "shm_out": { "type": "boolean", "default": false, "description": "Write an ALBEDO01 zero-copy binary shared-memory frame alongside output_path." },
                    "upscale_factor": { "type": ["number", "null"], "minimum": 1.0, "maximum": 4.0, "description": "Native Cycles MetalFX upscale factor (e.g. 2.0 for 0.5x internal tracing upscaled to full output resolution)." },
                    "inprocess_metalfx": { "type": "boolean", "description": "Enable in-process Cycles MetalFX denoising/upscaling directly on GPU render buffers." },
                    "shm_direct": { "type": "boolean", "description": "Export Combined output directly via ALBEDO01 shared memory without EXR disk round-trips." }
                }
            }
        }),
        json!({
            "name": "albedo_render_turbo",
            "description": "Render a frame at scaled internal resolution via persistent Cycles MetalRT and hardware-upscale/denoise on Apple Silicon via MetalFX (MTLFXTemporalDenoisedScaler or MTLFXSpatialScaler HDR).",
            "inputSchema": {
                "type": "object",
                "required": ["output_path"],
                "properties": {
                    "session": { "type": "string", "default": "default", "description": "Isolated session identifier." },
                    "camera": { "type": ["string", "null"], "description": "Optional camera object name (defaults to active scene camera)." },
                    "res": { "type": "array", "items": { "type": "integer", "minimum": 1 }, "minItems": 2, "maxItems": 2, "default": [1280, 960], "description": "Target output resolution [width, height] in pixels." },
                    "samples": { "type": "integer", "minimum": 1, "default": 16, "description": "Cycles MetalRT path tracing samples at scaled internal resolution." },
                    "scale": { "type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0, "default": 0.5, "description": "Internal render scale factor before MetalFX upscaling (default 0.5)." },
                    "mode": { "type": "string", "enum": ["auto", "denoised", "spatial"], "default": "auto", "description": "MetalFX upscaling/denoising mode (auto selects hardware denoised scaler when available, else spatial HDR + OIDN)." },
                    "jitter_frames": { "type": "integer", "minimum": 1, "default": 1, "description": "Number of sub-pixel jitter frames for temporal denoised upscaling." },
                    "output_path": { "type": "string", "description": "Destination output image path." },
                    "shm_out": { "type": "boolean", "default": false, "description": "Write an ALBEDO01 zero-copy binary shared-memory frame alongside output_path." },
                    "curve_shape": { "type": "string", "enum": ["RIBBONS", "THICK"], "description": "Optional Cycles curve/hair primitive shape override." },
                    "color_pipeline": { "type": "string", "enum": ["blender_exact", "fast_agx"], "description": "Color management pipeline (blender_exact uses full Blender OCIO AgX; fast_agx uses native GPU AgX tonemapping)." },
                    "session_history": { "type": "boolean", "description": "Retain persistent MetalFX temporal denoiser history across consecutive turbo frames in the session." },
                    "reset_history": { "type": "boolean", "description": "Reset persistent MetalFX temporal denoiser history before rendering this frame." },
                    "upscale_factor": { "type": ["number", "null"], "minimum": 1.0, "maximum": 4.0, "description": "Native Cycles MetalFX upscale factor (alternative to scale; e.g. 2.0 corresponds to scale 0.5)." },
                    "inprocess_metalfx": { "type": "boolean", "description": "Use in-process Cycles MetalFX denoiser/upscaler directly on GPU buffers instead of external helper subprocess." },
                    "shm_direct": { "type": "boolean", "description": "Transfer Cycles Combined output directly via ALBEDO01 shared memory without EXR round-trips." },
                    "subframes": { "type": ["integer", "null"], "minimum": 1, "maximum": 8, "description": "Number of in-session Halton temporal microframes (1..8, e.g. 4) accumulated before final output." },
                    "refine_fraction": { "type": ["number", "null"], "minimum": 0.0, "maximum": 1.0, "description": "Fraction of output area selectively refined at native resolution via detail tiles (e.g. 0.30)." },
                    "refine_samples": { "type": ["integer", "null"], "minimum": 1, "description": "Cycles path tracing samples per selectively refined native-resolution tile (e.g. 32)." }
                }
            }
        }),
        json!({
            "name": "albedo_render_sequence",
            "description": "Render a multi-frame camera orbit sequence using persistent MetalFX temporal history accumulation on Apple Silicon.",
            "inputSchema": {
                "type": "object",
                "required": ["output_dir"],
                "properties": {
                    "session": { "type": "string", "default": "default", "description": "Isolated session identifier." },
                    "camera": { "type": ["string", "null"], "description": "Optional camera object name (defaults to active scene camera)." },
                    "res": { "type": "array", "items": { "type": "integer", "minimum": 1 }, "minItems": 2, "maxItems": 2, "default": [1280, 960], "description": "Target output resolution [width, height] in pixels." },
                    "frames": { "type": "integer", "minimum": 1, "default": 8, "description": "Number of sequence frames to render." },
                    "orbit_deg": { "type": "number", "default": 45.0, "description": "Total camera orbit angle in degrees across the sequence." },
                    "warmup_samples": { "type": "integer", "minimum": 1, "default": 16, "description": "Cycles path tracing samples for the initial warmup frame." },
                    "samples": { "type": "integer", "minimum": 1, "default": 4, "description": "Cycles path tracing samples per subsequent temporally accumulated frame." },
                    "scale": { "type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0, "default": 0.5, "description": "Internal render scale factor before MetalFX upscaling." },
                    "mode": { "type": "string", "enum": ["auto", "denoised", "spatial"], "default": "denoised", "description": "MetalFX upscaling/denoising mode." },
                    "output_dir": { "type": "string", "description": "Destination directory for rendered sequence frames." },
                    "shm_out": { "type": "boolean", "default": false, "description": "Write ALBEDO01 zero-copy binary shared-memory frames alongside output images." },
                    "color_pipeline": { "type": "string", "enum": ["blender_exact", "fast_agx"], "default": "fast_agx", "description": "Color management pipeline." },
                    "curve_shape": { "type": "string", "enum": ["RIBBONS", "THICK"], "description": "Optional Cycles curve/hair primitive shape override." },
                    "checkpoint_frames": { "type": ["integer", "null"], "minimum": 0, "description": "Optional frame chunk size for interruptible multi-agent sequence scheduling (0 disables chunking; omitted auto-chunks when another session has queued work)." }
                }
            }
        }),
        json!({
            "name": "albedo_render_lookdev",
            "description": "Render a fast EEVEE Next Metal lookdev preview frame or multi-angle turntable for rapid material and silhouette inspection.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default", "description": "Isolated session identifier." },
                    "camera": { "type": ["string", "null"], "description": "Optional camera object name (defaults to active scene camera)." },
                    "res": { "type": "array", "items": { "type": "integer", "minimum": 1 }, "minItems": 2, "maxItems": 2, "default": [1280, 960], "description": "Target output resolution [width, height] in pixels." },
                    "samples": { "type": "integer", "minimum": 1, "default": 8, "description": "EEVEE Next render samples." },
                    "angles": { "type": ["array", "null"], "items": { "type": "number" }, "description": "Optional list of turntable yaw angles in degrees (writes multiple frames into output_dir)." },
                    "scale": { "type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0, "default": 1.0, "description": "Internal render scale factor." },
                    "output_path": { "type": ["string", "null"], "description": "Destination output image path for a single lookdev frame." },
                    "output_dir": { "type": ["string", "null"], "description": "Destination directory for multi-angle lookdev turntable renders." },
                    "shm_out": { "type": "boolean", "default": false, "description": "Write ALBEDO01 zero-copy binary shared-memory frames alongside output images." },
                    "raytracing": { "type": "boolean", "default": true, "description": "Enable EEVEE Next screen-space raytracing." },
                    "hair_lod": { "type": "string", "enum": ["auto", "fast", "off"], "description": "EEVEE Next hair/curves LOD acceleration mode (auto, fast, or off)." },
                    "format": { "type": "string", "enum": ["png", "jpeg", "png_fast"], "default": "png", "description": "Output image encoding format (png, jpeg, or png_fast)." },
                    "jpeg_quality": { "type": ["number", "null"], "minimum": 0.0, "maximum": 1.0, "default": 0.92, "description": "JPEG encoding quality when format is jpeg (0.0..1.0, default 0.92)." },
                    "persistent_preview": { "type": "boolean", "default": true, "description": "Reuse persistent EEVEE preview state across consecutive lookdev frames (default true)." },
                    "inprocess_upscale": { "type": "boolean", "description": "Upscale scaled lookdev previews in-process via MetalFX." }
                }
            }
        }),
        json!({
            "name": "albedo_relight_batch",
            "description": "Evaluate a forward linear multi-rig relighting batch (e.g. 1,024 lighting rigs) against cached light-group basis renders.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default", "description": "Isolated session identifier." },
                    "camera": { "type": ["string", "null"], "description": "Optional camera object name." },
                    "res": { "type": "array", "items": { "type": "integer", "minimum": 1 }, "minItems": 2, "maxItems": 2, "description": "Target output resolution [width, height]." },
                    "samples": { "type": "integer", "minimum": 1, "description": "Cycles path tracing samples per basis pass." },
                    "count": { "type": "integer", "minimum": 1, "description": "Number of lighting rigs to evaluate in the batch." },
                    "weights_file": { "type": ["string", "null"], "description": "Optional path to per-rig light weight definitions." },
                    "output_dir": { "type": ["string", "null"], "description": "Optional output directory for batch results/frames." },
                    "export_frames": { "type": "boolean", "description": "Export rendered batch frames into output_dir." }
                }
            }
        }),
        json!({
            "name": "albedo_render_residual",
            "description": "Render an edited scene via correlated Residual Path Integrals, optionally comparing against a fresh reference render.",
            "inputSchema": {
                "type": "object",
                "required": ["ops", "output_path"],
                "properties": {
                    "session": { "type": "string", "default": "default", "description": "Isolated session identifier." },
                    "camera": { "type": ["string", "null"], "description": "Optional camera object name." },
                    "res": { "type": "array", "items": { "type": "integer", "minimum": 1 }, "minItems": 2, "maxItems": 2, "description": "Target output resolution [width, height]." },
                    "samples": { "type": "integer", "minimum": 1, "description": "Residual path integral samples." },
                    "base_samples": { "type": "integer", "minimum": 1, "description": "Base reference samples." },
                    "ops": { "type": "array", "items": { "type": "object" }, "description": "SceneIR edit operations evaluated by the residual path integral." },
                    "output_path": { "type": "string", "description": "Destination output image path." },
                    "compare_ref": { "type": "boolean", "description": "Also render a fresh reference image to report error/speedup." }
                }
            }
        }),
        json!({
            "name": "albedo_memory_audit",
            "description": "Audit per-datablock memory consumption (meshes, images, curves, materials, orphans) in a session without triggering memory watermark rejection.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default", "description": "Isolated session identifier to audit." }
                }
            }
        }),
        json!({
            "name": "albedo_scene_compress",
            "description": "Reclaim Unified Memory in a session via identical mesh deduplication, texture resolution clamping, ASTC/KTX2 sidecar generation, curve shape tuning, and orphan datablock purging (never blocked by hard memory watermark).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default", "description": "Isolated session identifier to compress." },
                    "agent_id": { "type": "string", "description": "Caller agent identity for exclusive-session lease validation." },
                    "dedup_meshes": { "type": "boolean", "default": true, "description": "Deduplicate identical mesh datablocks across objects." },
                    "max_tex_res": { "type": ["integer", "null"], "minimum": 64, "description": "Optional maximum texture dimension in pixels; larger images are downscaled in place." },
                    "purge_orphans": { "type": "boolean", "default": true, "description": "Purge unreferenced orphan datablocks after compression." },
                    "curve_shape": { "type": "string", "enum": ["RIBBONS", "THICK"], "description": "Optional Cycles curve/hair primitive shape override." },
                    "astc_sidecars": { "type": "boolean", "description": "Generate GPU-compressed KTX2 ASTC sidecar textures for eligible LDR color maps." },
                    "astc_block_size": { "type": "string", "enum": ["4x4", "5x5", "6x6", "8x8"], "default": "4x4", "description": "ASTC block footprint for generated KTX2 sidecar textures (default 4x4)." }
                }
            }
        }),
        json!({
            "name": "albedo_solve_differentiable",
            "description": "Optimize scene lighting, material, or transform parameters against a target reference image via differentiable visual inverse rendering.",
            "inputSchema": {
                "type": "object",
                "required": ["target_image", "parameters"],
                "properties": {
                    "session": { "type": "string", "default": "default", "description": "Isolated session identifier." },
                    "agent_id": { "type": "string", "description": "Caller agent identity for collaborative object lease validation when apply is enabled." },
                    "target_image": { "type": "string", "description": "Path to the target reference image to match." },
                    "parameters": {
                        "type": "array",
                        "description": "List of tunable parameter specs (each identifying target object/material/light, kind, and bounds).",
                        "items": { "type": "object" }
                    },
                    "max_steps": { "type": "integer", "minimum": 1, "default": 24, "description": "Maximum optimization iterations." },
                    "res": { "type": "array", "items": { "type": "integer", "minimum": 1 }, "minItems": 2, "maxItems": 2, "default": [160, 120], "description": "Internal optimization render resolution [width, height]." },
                    "mode": { "type": "string", "enum": ["eevee", "cycles", "hybrid"], "default": "eevee", "description": "Renderer backend mode for gradient evaluation." },
                    "apply": { "type": "boolean", "default": true, "description": "Apply solved parameter values to the live scene (when false, restores initial state after solving)." },
                    "camera": { "type": ["string", "null"], "description": "Optional camera object name." },
                    "seed": { "type": ["integer", "null"], "minimum": 0, "description": "Optional deterministic RNG seed." },
                    "backend": { "type": "string", "enum": ["auto", "prb", "spsa"], "default": "auto", "description": "Gradient estimation backend (auto selects bounded wavefront PRB when supported, else SPSA)." },
                    "prb_max_mem_mb": { "type": ["integer", "null"], "minimum": 16, "description": "Maximum unified memory budget in MiB for bounded wavefront PRB sample chunks." }
                }
            }
        }),
        json!({
            "name": "albedo_branch_snapshot",
            "description": "Capture an in-memory scene state checkpoint and record a deterministic XXH3-128 Merkle commit.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "label": { "type": "string", "default": "" }
                }
            }
        }),
        json!({
            "name": "albedo_branch_checkout",
            "description": "Atomically restore a session to a previously snapshotted commit.",
            "inputSchema": {
                "type": "object",
                "required": ["commit_id"],
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "agent_id": { "type": "string", "description": "Caller agent identity for exclusive-session lease validation." },
                    "commit_id": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "albedo_branch_diff",
            "description": "Return typed object/light/material delta and content-addressed XXH3-128 byte delta between two commits.",
            "inputSchema": {
                "type": "object",
                "required": ["from", "to"],
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "from": { "type": "string" },
                    "to": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "albedo_branch_bisect",
            "description": "Binary-search a sequence of commits against `verify` to identify the exact first commit introducing an oracle failure.",
            "inputSchema": {
                "type": "object",
                "required": ["commits", "oracle_code"],
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "commits": { "type": "array", "items": { "type": "string" } },
                    "oracle_code": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "albedo_export",
            "description": "Export a scene session cleanly to GLB, USDZ, or .blend (with automatic glTF2 vertex-color safety wiring).",
            "inputSchema": {
                "type": "object",
                "required": ["format", "output_path"],
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "format": { "type": "string", "enum": ["glb", "usdz", "blend"] },
                    "output_path": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "albedo_lease_acquire",
            "description": "Atomically acquire or renew exclusive collaborative object leases in a session with automatic TTL expiration.",
            "inputSchema": {
                "type": "object",
                "required": ["agent_id", "objects"],
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "agent_id": { "type": "string", "description": "Unique identifier for the acquiring agent." },
                    "objects": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Scene object names to lock exclusively."
                    },
                    "ttl_secs": { "type": "number", "default": 60.0, "exclusiveMinimum": 0 }
                }
            }
        }),
        json!({
            "name": "albedo_lease_release",
            "description": "Release specified object leases (or all leases owned by agent_id in the session when objects is omitted).",
            "inputSchema": {
                "type": "object",
                "required": ["agent_id"],
                "properties": {
                    "session": { "type": "string", "default": "default" },
                    "agent_id": { "type": "string" },
                    "objects": {
                        "type": ["array", "null"],
                        "items": { "type": "string" }
                    }
                }
            }
        }),
        json!({
            "name": "albedo_lease_list",
            "description": "List all active (non-expired) collaborative object leases across all sessions or a specific session.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": ["string", "null"] }
                }
            }
        }),
    ]
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    struct MockExecutor {
        calls: Vec<(String, Value)>,
    }

    impl MockExecutor {
        fn new() -> Self {
            Self { calls: Vec::new() }
        }
    }

    impl ToolExecutor for MockExecutor {
        fn invoke(&mut self, method: &str, params: Value) -> Result<Value, String> {
            self.calls.push((method.to_owned(), params.clone()));
            Ok(json!({
                "method": method,
                "echo": params,
                "ok": true
            }))
        }
    }

    #[test]
    fn mcp_initialize_notifications_tools_list_and_call_framing() {
        let mut input = Vec::new();
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                1,
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": { "name": "test-client", "version": "1.0" }
                }),
            ),
        )
        .expect("encode init");
        write_ndjson(
            &mut input,
            &RpcRequest::notification("notifications/initialized", json!({})),
        )
        .expect("encode notification");
        write_ndjson(&mut input, &RpcRequest::new(2, "tools/list", json!({})))
            .expect("encode tools/list");
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                3,
                "tools/call",
                json!({
                    "name": "albedo_verify",
                    "arguments": { "session": "s1", "ground_z": 0.0 }
                }),
            ),
        )
        .expect("encode tools/call verify");
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                4,
                "tools/call",
                json!({
                    "name": "albedo_lease_acquire",
                    "arguments": { "session": "s1", "agent_id": "agent_a", "objects": ["Hero"], "ttl_secs": 30.0 }
                }),
            ),
        )
        .expect("encode tools/call lease_acquire");
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                5,
                "tools/call",
                json!({
                    "name": "albedo_skeleton",
                    "arguments": { "session": "s1", "max_objects": 16 }
                }),
            ),
        )
        .expect("encode tools/call skeleton");
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                6,
                "tools/call",
                json!({
                    "name": "albedo_render_turbo",
                    "arguments": {
                        "session": "s1",
                        "output_path": "turbo.png",
                        "res": [1280, 960],
                        "samples": 16,
                        "scale": 0.5,
                        "mode": "auto",
                        "jitter_frames": 1,
                        "color_pipeline": "fast_agx",
                        "session_history": true,
                        "reset_history": false,
                        "shm_out": true,
                        "subframes": 4,
                        "refine_fraction": 0.30,
                        "refine_samples": 32
                    }
                }),
            ),
        )
        .expect("encode tools/call render_turbo");
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                7,
                "tools/call",
                json!({
                    "name": "albedo_render_sequence",
                    "arguments": {
                        "session": "s1",
                        "output_dir": "/tmp/seq",
                        "frames": 8,
                        "orbit_deg": 45.0,
                        "color_pipeline": "fast_agx"
                    }
                }),
            ),
        )
        .expect("encode tools/call render_sequence");
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                8,
                "tools/call",
                json!({
                    "name": "albedo_render_lookdev",
                    "arguments": {
                        "session": "s1",
                        "output_dir": "/tmp/look",
                        "angles": [0.0, 120.0, 240.0],
                        "raytracing": false,
                        "hair_lod": "fast",
                        "format": "jpeg",
                        "jpeg_quality": 0.92,
                        "persistent_preview": true,
                        "inprocess_upscale": true
                    }
                }),
            ),
        )
        .expect("encode tools/call render_lookdev");
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                9,
                "tools/call",
                json!({
                    "name": "albedo_memory_audit",
                    "arguments": { "session": "s1" }
                }),
            ),
        )
        .expect("encode tools/call memory_audit");
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                10,
                "tools/call",
                json!({
                    "name": "albedo_scene_compress",
                    "arguments": {
                        "session": "s1",
                        "agent_id": "agent_a",
                        "max_tex_res": 2048,
                        "dedup_meshes": true,
                        "purge_orphans": true
                    }
                }),
            ),
        )
        .expect("encode tools/call scene_compress");
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                11,
                "tools/call",
                json!({
                    "name": "albedo_solve_differentiable",
                    "arguments": {
                        "session": "s1",
                        "agent_id": "agent_a",
                        "target_image": "/tmp/ref.png",
                        "parameters": [{"kind": "light_energy", "target": "Key", "min": 10, "max": 500}],
                        "max_steps": 24,
                        "mode": "eevee",
                        "apply": true
                    }
                }),
            ),
        )
        .expect("encode tools/call solve_differentiable");
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                12,
                "tools/call",
                json!({
                    "name": "albedo_relight_batch",
                    "arguments": {
                        "session": "s1",
                        "count": 1024,
                        "samples": 8,
                        "output_dir": "/tmp/relight",
                        "export_frames": true
                    }
                }),
            ),
        )
        .expect("encode tools/call relight_batch");
        write_ndjson(
            &mut input,
            &RpcRequest::new(
                13,
                "tools/call",
                json!({
                    "name": "albedo_render_residual",
                    "arguments": {
                        "session": "s1",
                        "samples": 32,
                        "base_samples": 16,
                        "ops": [{"op": "set_light", "object": "Key"}],
                        "output_path": "/tmp/residual.png",
                        "compare_ref": true
                    }
                }),
            ),
        )
        .expect("encode tools/call render_residual");

        let mut reader = Cursor::new(input);
        let mut output = Vec::new();
        let mut exec = MockExecutor::new();

        serve_mcp_stdio(&mut reader, &mut output, &mut exec).expect("serve mcp");

        let mut resp_cursor = Cursor::new(output);
        let r1: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r1")
            .expect("init response");
        let r2: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r2")
            .expect("tools/list response");
        let r3: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r3")
            .expect("tools/call verify response");
        let r4: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r4")
            .expect("tools/call lease_acquire response");
        let r5: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r5")
            .expect("tools/call skeleton response");
        let r6: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r6")
            .expect("tools/call render_turbo response");
        let r7: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r7")
            .expect("tools/call render_sequence response");
        let r8: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r8")
            .expect("tools/call render_lookdev response");
        let r9: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r9")
            .expect("tools/call memory_audit response");
        let r10: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r10")
            .expect("tools/call scene_compress response");
        let r11: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r11")
            .expect("tools/call solve_differentiable response");
        let r12: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r12")
            .expect("tools/call relight_batch response");
        let r13: RpcResponse = read_ndjson(&mut resp_cursor)
            .expect("read r13")
            .expect("tools/call render_residual response");
        let r14: Option<RpcResponse> = read_ndjson(&mut resp_cursor).expect("eof");
        assert!(r14.is_none(), "notification must not emit a response");

        // Validate initialize response.
        assert_eq!(r1.id, RpcId::Number(1));
        let init_res = r1.into_result().expect("init ok");
        assert_eq!(init_res["protocolVersion"], json!(MCP_PROTOCOL_VERSION));
        assert_eq!(init_res["serverInfo"]["name"], json!("albedo"));

        // Validate tools/list exposes all 29 Albedo tools with JSON schemas.
        assert_eq!(r2.id, RpcId::Number(2));
        let tools_res = r2.into_result().expect("tools/list ok");
        let tools = tools_res["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 29);
        let mut tool_names = std::collections::BTreeSet::new();
        for tool in tools {
            let name = tool["name"].as_str().expect("tool name");
            assert!(
                tool_names.insert(name.to_owned()),
                "duplicate MCP tool name: {name}"
            );
            assert!(
                map_tool_to_rpc_method(name).is_some(),
                "tool {name} missing RPC mapping"
            );
            assert_eq!(tool["inputSchema"]["type"], json!("object"));
            if name == "albedo_session_open" {
                let props = tool["inputSchema"]["properties"]
                    .as_object()
                    .expect("session_open props");
                assert_eq!(props["isolation"]["enum"], json!(["shared", "private"]));
                assert!(props.contains_key("project_id"));
            }
            if name == "albedo_render" {
                let props = tool["inputSchema"]["properties"]
                    .as_object()
                    .expect("render props");
                assert!(props.contains_key("upscale_factor"));
                assert!(props.contains_key("inprocess_metalfx"));
                assert!(props.contains_key("shm_direct"));
            }
            if name == "albedo_render_turbo" {
                let props = tool["inputSchema"]["properties"]
                    .as_object()
                    .expect("turbo props");
                assert!(props.contains_key("color_pipeline"));
                assert!(props.contains_key("session_history"));
                assert!(props.contains_key("reset_history"));
                assert!(props.contains_key("upscale_factor"));
                assert!(props.contains_key("inprocess_metalfx"));
                assert!(props.contains_key("shm_direct"));
                let subframes = props.get("subframes").expect("turbo subframes property");
                assert_eq!(subframes["minimum"], json!(1));
                assert_eq!(subframes["maximum"], json!(8));
                assert!(props.contains_key("refine_fraction"));
                assert!(props.contains_key("refine_samples"));
            }
            if name == "albedo_render_sequence" {
                let props = tool["inputSchema"]["properties"]
                    .as_object()
                    .expect("sequence props");
                assert!(props.contains_key("checkpoint_frames"));
            }
            if name == "albedo_scene_compress" {
                let props = tool["inputSchema"]["properties"]
                    .as_object()
                    .expect("compress props");
                assert!(props.contains_key("astc_sidecars"));
                let block = props.get("astc_block_size").expect("astc_block_size");
                assert_eq!(block["default"], json!("4x4"));
            }
            if name == "albedo_solve_differentiable" {
                let props = tool["inputSchema"]["properties"]
                    .as_object()
                    .expect("diff props");
                let backend = props.get("backend").expect("backend prop");
                assert_eq!(backend["enum"], json!(["auto", "prb", "spsa"]));
                assert!(props.contains_key("prb_max_mem_mb"));
            }
            if name == "albedo_render_lookdev" {
                let props = tool["inputSchema"]["properties"]
                    .as_object()
                    .expect("lookdev props");
                let hair_lod = props.get("hair_lod").expect("lookdev hair_lod property");
                assert_eq!(hair_lod["type"], json!("string"));
                assert_eq!(hair_lod["enum"], json!(["auto", "fast", "off"]));
                let format = props.get("format").expect("lookdev format property");
                assert_eq!(format["type"], json!("string"));
                assert_eq!(format["enum"], json!(["png", "jpeg", "png_fast"]));
                let jpeg_quality = props
                    .get("jpeg_quality")
                    .expect("lookdev jpeg_quality property");
                assert_eq!(jpeg_quality["default"], json!(0.92));
                let persistent_preview = props
                    .get("persistent_preview")
                    .expect("lookdev persistent_preview property");
                assert_eq!(persistent_preview["default"], json!(true));
                assert!(props.contains_key("inprocess_upscale"));
            }
        }
        for required_new in [
            "albedo_lease_acquire",
            "albedo_lease_release",
            "albedo_lease_list",
            "albedo_skeleton",
            "albedo_impact",
            "albedo_optimize_until",
            "albedo_render_turbo",
            "albedo_render_sequence",
            "albedo_render_lookdev",
            "albedo_relight_batch",
            "albedo_render_residual",
            "albedo_memory_audit",
            "albedo_scene_compress",
            "albedo_solve_differentiable",
        ] {
            assert!(
                tool_names.contains(required_new),
                "missing expected MCP tool: {required_new}"
            );
        }

        // Validate tools/call forwarded cleanly for existing, M4, and Wave 7 tools.
        for (idx, resp) in [r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13]
            .into_iter()
            .enumerate()
        {
            assert_eq!(resp.id, RpcId::Number((idx + 3) as i64));
            assert_eq!(
                resp.into_result().expect("call ok")["isError"],
                json!(false)
            );
        }
        assert_eq!(exec.calls.len(), 11);
        assert_eq!(exec.calls[0].0, METHOD_VERIFY);
        assert_eq!(exec.calls[0].1["session"], json!("s1"));
        assert_eq!(exec.calls[1].0, METHOD_LEASE_ACQUIRE);
        assert_eq!(exec.calls[1].1["agent_id"], json!("agent_a"));
        assert_eq!(exec.calls[2].0, METHOD_SCENE_SKELETON);
        assert_eq!(exec.calls[2].1["max_objects"], json!(16));
        assert_eq!(exec.calls[3].0, METHOD_RENDER_TURBO);
        assert_eq!(exec.calls[3].1["output_path"], json!("turbo.png"));
        assert_eq!(exec.calls[3].1["scale"], json!(0.5));
        assert_eq!(exec.calls[3].1["color_pipeline"], json!("fast_agx"));
        assert_eq!(exec.calls[3].1["session_history"], json!(true));
        assert_eq!(exec.calls[3].1["reset_history"], json!(false));
        assert_eq!(exec.calls[3].1["shm_out"], json!(true));
        assert_eq!(exec.calls[3].1["subframes"], json!(4));
        assert_eq!(exec.calls[3].1["refine_fraction"], json!(0.30));
        assert_eq!(exec.calls[3].1["refine_samples"], json!(32));
        assert_eq!(exec.calls[4].0, METHOD_RENDER_SEQUENCE);
        assert_eq!(exec.calls[4].1["output_dir"], json!("/tmp/seq"));
        assert_eq!(exec.calls[4].1["frames"], json!(8));
        assert_eq!(exec.calls[5].0, METHOD_RENDER_LOOKDEV);
        assert_eq!(exec.calls[5].1["angles"], json!([0.0, 120.0, 240.0]));
        assert_eq!(exec.calls[5].1["raytracing"], json!(false));
        assert_eq!(exec.calls[5].1["hair_lod"], json!("fast"));
        assert_eq!(exec.calls[5].1["format"], json!("jpeg"));
        assert_eq!(exec.calls[5].1["jpeg_quality"], json!(0.92));
        assert_eq!(exec.calls[5].1["persistent_preview"], json!(true));
        assert_eq!(exec.calls[5].1["inprocess_upscale"], json!(true));
        assert_eq!(exec.calls[6].0, METHOD_SCENE_MEMORY_AUDIT);
        assert_eq!(exec.calls[6].1["session"], json!("s1"));
        assert_eq!(exec.calls[7].0, METHOD_SCENE_COMPRESS);
        assert_eq!(exec.calls[7].1["max_tex_res"], json!(2048));
        assert_eq!(exec.calls[8].0, METHOD_SOLVE_DIFFERENTIABLE);
        assert_eq!(exec.calls[8].1["target_image"], json!("/tmp/ref.png"));
        assert_eq!(exec.calls[8].1["mode"], json!("eevee"));
        assert_eq!(exec.calls[8].1["apply"], json!(true));
        assert_eq!(exec.calls[9].0, METHOD_RENDER_RELIGHT_BATCH);
        assert_eq!(exec.calls[9].1["count"], json!(1024));
        assert_eq!(exec.calls[9].1["export_frames"], json!(true));
        assert_eq!(exec.calls[10].0, METHOD_RENDER_RESIDUAL_EDIT);
        assert_eq!(exec.calls[10].1["output_path"], json!("/tmp/residual.png"));
        assert_eq!(exec.calls[10].1["compare_ref"], json!(true));
    }

    #[test]
    fn mcp_error_handling_for_unknown_tool_unknown_method_and_parse_error() {
        struct FailingExecutor;
        impl ToolExecutor for FailingExecutor {
            fn invoke(&mut self, _method: &str, _params: Value) -> Result<Value, String> {
                Err("JSON-RPC error -32010: memory budget exceeded".into())
            }
        }

        let mut raw_input = Vec::new();
        raw_input.extend_from_slice(b"{not-valid-json\n");
        write_ndjson(
            &mut raw_input,
            &RpcRequest::new(10, "unknown/method", json!({})),
        )
        .expect("enc");
        write_ndjson(
            &mut raw_input,
            &RpcRequest::new(11, "tools/call", json!({"name": "nonexistent_tool"})),
        )
        .expect("enc");
        write_ndjson(
            &mut raw_input,
            &RpcRequest::new(
                12,
                "tools/call",
                json!({"name": "albedo_render", "arguments": {"output_path": "out.png"}}),
            ),
        )
        .expect("enc");

        let mut reader = Cursor::new(raw_input);
        let mut output = Vec::new();
        let mut exec = FailingExecutor;
        serve_mcp_stdio(&mut reader, &mut output, &mut exec).expect("serve");

        let mut resp_cursor = Cursor::new(output);
        let r_parse: RpcResponse = read_ndjson(&mut resp_cursor).expect("read").expect("r");
        assert_eq!(
            r_parse.into_result().expect_err("parse err").code,
            albedo_proto::ERR_PARSE
        );

        let r_method: RpcResponse = read_ndjson(&mut resp_cursor).expect("read").expect("r");
        assert_eq!(
            r_method.into_result().expect_err("method err").code,
            albedo_proto::ERR_METHOD_NOT_FOUND
        );

        let r_tool: RpcResponse = read_ndjson(&mut resp_cursor).expect("read").expect("r");
        assert_eq!(
            r_tool.into_result().expect_err("unknown tool err").code,
            albedo_proto::ERR_INVALID_PARAMS
        );

        let r_fail: RpcResponse = read_ndjson(&mut resp_cursor).expect("read").expect("r");
        let fail_body = r_fail
            .into_result()
            .expect("tool error returns ok envelope");
        assert_eq!(fail_body["isError"], json!(true));
        assert!(
            fail_body["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .contains("-32010")
        );
    }
}
