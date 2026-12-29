# Albedo wire protocol v1

## Transport

The CLI and MCP bridge send JSON-RPC 2.0 over a local Unix domain socket. Choose the socket with `--socket`, then `ALBEDO_SOCKET`, then `$XDG_RUNTIME_DIR/albedo.sock`. The fallback is `/tmp/albedo-<uid>.sock`. Use the same setting for the daemon and each client. Only grant socket access to trusted clients. Worker paths refer to files on the daemon's machine.

Each message is one UTF-8 JSON object followed by LF. The Rust framing limit is 16 MiB per JSON payload. Use an integer or string `id` for calls that require a reply. Omit `id` for notifications. Provide an object in `params`. Send a separate request for each operation.

```json
{"jsonrpc":"2.0","id":1,"method":"scene.skeleton","params":{"session":"studio","max_objects":8}}
```

A response carries the same `id` and either `result` or `error`. An error has a numeric `code`, a `message` and optional `data`. If a connection breaks during a mutation, inspect the current scene before replaying it. Request IDs alone do not suppress duplicate edits.

| Code | Meaning | Suggested response |
|---:|---|---|
| `-32000` | Worker failed to execute the request | Inspect the error and the scene state |
| `-32010` | Memory admission refused work | Check status, close idle sessions or reduce the request |
| `-32011` | Another editor holds a lease | Inspect `error.data.conflicts` and wait for release or expiry |
| `-32012` | Session unavailable | Verify the name and restore from a known revision |
| `-32013` | Worker unavailable | Check health and reconcile state before retrying |

## CLI, MCP and RPC names

The last column lists the fields declared required in `tools/list`. An em dash means the schema has no required fields. Some operations have additional conditions at execution time, such as a scene camera, valid lights or a destination path. See [the MCP implementation](crates/albedo-cli/src/mcp.rs) for the complete input schemas and [the typed protocol](crates/albedo-proto/src/types.rs) for daemon fields.

| CLI after `albedo` | MCP tool | Daemon method | Required by MCP |
|---|---|---|---|
| `status` | `albedo_status` | `albedo.status` | — |
| `open` | `albedo_session_open` | `session.open` | — |
| `close` | `albedo_session_close` | `session.close` | — |
| `inspect` | `albedo_inspect` | `scene.inspect` | — |
| `skeleton` | `albedo_skeleton` | `scene.skeleton` | — |
| `impact` | `albedo_impact` | `scene.impact` | — |
| `edit` | `albedo_apply_ir` | `scene.apply_ir` | `ops` |
| `verify` | `albedo_verify` | `verify` | — |
| `solve-light` | `albedo_solve_lighting` | `solve_lighting` | — |
| `rpc solve_constraints` | `albedo_solve_constraints` | `solve_constraints` | `object`, `targets`, `params` |
| `optimize` | `albedo_optimize_until` | `agent.optimize_until` | — |
| `roi` | `albedo_render_roi` | `render_roi` | `object`, `output_path` |
| `render` | `albedo_render` | `render` | `output_path` |
| `turbo` | `albedo_render_turbo` | `render.turbo` | `output_path` |
| `sequence` | `albedo_render_sequence` | `render.sequence` | `output_dir` |
| `lookdev` | `albedo_render_lookdev` | `render.lookdev` | — |
| `relight` | `albedo_relight_batch` | `render.relight_batch` | — |
| `residual` | `albedo_render_residual` | `render.residual_edit` | `ops`, `output_path` |
| `memory audit` | `albedo_memory_audit` | `scene.memory_audit` | — |
| `memory compress` | `albedo_scene_compress` | `scene.compress` | — |
| `solve-diff` | `albedo_solve_differentiable` | `solve.differentiable` | `target_image`, `parameters` |
| `branch snapshot` | `albedo_branch_snapshot` | `branch.snapshot` | — |
| `branch checkout` | `albedo_branch_checkout` | `branch.checkout` | `commit_id` |
| `branch diff` | `albedo_branch_diff` | `branch.diff` | `from`, `to` |
| `branch bisect` | `albedo_branch_bisect` | `branch.bisect` | `commits`, `oracle_code` |
| `export` | `albedo_export` | `export` | `format`, `output_path` |
| `lease acquire` | `albedo_lease_acquire` | `lease.acquire` | `agent_id`, `objects` |
| `lease release` | `albedo_lease_release` | `lease.release` | `agent_id` |
| `lease list` | `albedo_lease_list` | `lease.list` | — |

MCP stdio uses `initialize`, `notifications/initialized`, `tools/list` and `tools/call` as shown in [the quickstart](README.md#connect-an-mcp-client). A successful tool call returns serialized JSON in `result.content[0].text`. A tool execution failure sets `result.isError` to true. Invalid bridge requests can return a JSON-RPC error directly.

For options outside the typed CLI, use `albedo rpc METHOD --params JSON`. Raw RPC takes absolute paths for predictable file resolution. An example that forces a worker read follows.

```sh
./target/release/albedo rpc scene.inspect --params '{"session":"studio","bypass_cache":true}'
```

## Sessions and concurrent edits

`session` defaults to `default`. Open a blank session with `{"session":"studio"}`. To load a file, use the following parameters.

```json
{"session":"hero","blend_path":"/path/to/hero.blend","reset":true,"isolation":"private","project_id":"film"}
```

- `reset` defaults to true. With `reset:false`, a matching session can reuse its scene. A new session can clone a resident donor for the same file. That donor may contain live changes. Use a reset and an independent process when checking saved files.
- `isolation:"shared"` without a project ID requests a shared worker. `private` with no project ID keys the worker by session. A shared `project_id` groups sessions in one project. The daemon also uses the canonical file path for automatic placement. A process may hold several separate scenes. A full pool or high memory pressure can cause suspension or refusal.
- Opening returns `session`, `scene_name`, `scene_revision`, `objects` and `elapsed_ms`. Treat revisions as opaque change markers. Save any required output before `session.close`, which releases scene state and leases.
- Use `ping` for worker version, MetalRT state, PID and sessions, or `health` for the loaded file, revisions and memory. Use `albedo.status` or `arbiter.status` for pool and queue telemetry. Set `skip_worker_health:true` to query the daemon without waiting for a worker health RPC.
- For timing, separate `queue_wait_latency` from `exec_latency`. The daemon's `latency` includes both. Compare `sessions_stats` and `fairness_ratio` only for comparable jobs. `worker_pool`, `memory`, `read_cache_hits`, `queued_requests` and `worker_restarts` help identify pressure and cache effects.
- The revision-aware cache handles `scene.skeleton`, `scene.inspect`, `scene.impact`, `scene.memory_audit` and `verify`. Request `bypass_cache:true` to measure a fresh read. Use separate connections for concurrent requests. Timing a cached inspection cannot establish edit responsiveness.

### Object leases

```json
{"jsonrpc":"2.0","id":2,"method":"lease.acquire","params":{"session":"studio","agent_id":"lighting","objects":["Key"],"ttl_secs":60}}
```

Acquisition succeeds for all requested names or returns conflicts with `session`, `object`, `owner` and `remaining_secs`. Reacquiring as the same editor renews the lease. Omit `objects` on release to drop all leases held by that editor in the session. Omit `session` on `lease.list` to list active leases across sessions.

Pass the same `agent_id` on guarded calls. The default caller is `anonymous`. The arbiter checks explicit object names, including `object` and `name` inside edit and residual operations. It requires session-wide clearance for `branch.checkout` and `scene.compress`. An object lease cannot cover every material, linked asset or indirect dependency. Coordinate shared material changes separately. Agent IDs provide coordination only.

### Cooperative Cycles rendering

These Wave 9 controls use raw RPC and require a build with the sample-boundary hook. Start the daemon with `ALBEDO_FAIR_GPU=1` for serialized heavy work, per-client credits and snapshot rendering. Set `--max-workers 2` or more for an isolated render. Open the scene once on the shared worker and reserve a spare process slot. Submit the following request on the first connection with a writable output path.

```json
{"jsonrpc":"2.0","id":10,"method":"render","params":{"session":"studio","agent_id":"director","job_id":"final-1","res":[960,720],"samples":96,"engine":"CYCLES","output_path":"/path/to/final.exr","yield_every_samples":2,"isolate_render":true}}
```

Use one enabled view layer, a single view, no time limit, no guiding and a regular output file. Omit shared memory and reconstruction options. `yield_every_samples` is an integer in 1–16,777,216. A smaller value allows more frequent checks. Actual delay depends on sync, sample cost and postprocessing. The daemon reserves `_yield_control` and `_snapshot`. Send a request with an ID and omit `mutate`.

With `isolate_render:true`, the original worker exports the requested scene before continuing with edits. A temporary worker reopens the named scene at that revision. Use a self-contained project with packed assets. The snapshot cannot freeze files referenced by external paths. The result reports `isolate_render`, `snapshot_bytes` and the captured `scene_revision`. Later edits belong to a newer revision. Insufficient memory or no spare slot can refuse the operation. Without isolation, the rendering worker remains busy even while paused.

On a **second connection**, use the same `session`, `agent_id` and `job_id` while the original call is active.

```json
{"jsonrpc":"2.0","id":11,"method":"render.progress","params":{"session":"studio","agent_id":"director","job_id":"final-1"}}
```

- Replace `render.progress` with `render.pause`, `render.resume` or `render.cancel` to request a change. A response echoes the requested command and the last observed state. Wait for `state:"paused"` before measuring resume. `samples_completed` can be null and reflects the latest tile. A pause holds the GPU reservation. Resume promptly, as the native pause has a 60 s timeout.
- Keep all three identifiers within 256 bytes. Use a nonempty job ID unique to the active session and caller. Unknown, duplicate or expired jobs and pause, resume or cancel commands received after tracing ends return `-32602`.
- `state:"done"` (native marker `D`) means tracing finished. Wait for the original successful `render` reply to confirm the worker published the staged file. Accepted cancellation is terminal. The original call reports `-32800` on confirmed cancellation.
- Query `arbiter.credits` with `{}` to see `active_client` and `clients`, keyed by `agent:<id>` or `session:<id>` for an anonymous client. `occupied_us` measures occupied wall time, including setup and synchronization. `charged_bytes` and `reserved_bytes` use admission estimates. The ledger keeps the 1,024 most recently dispatched identities and reports `retired_clients`. Other jobs with identifiers longer than 256 bytes share `other:long_identifier`. Measure GPU time and physical memory separately.

## Inspect, edit and check

`scene.inspect` includes scene records and counts. Set `include_materials:false` for a smaller result. `scene.skeleton` limits the prioritized object list with `max_objects`. `scene.impact` accepts an `object` or `material` and reports static relationships to help scope an edit.

`scene.apply_ir` runs an ordered `ops` array. Each element identifies its operation with `op`. The response includes `applied`, `created`, `modified`, `deleted`, `results` and `scene_revision`. Earlier operations can take effect before a later one fails. Use explicit names and check the resulting scene on errors.

| Operation | Common parameters |
|---|---|
| `create_primitive` | `name`, `mesh` such as `cube`, `sphere`, `plane` or `cylinder`, `size`, `location`, `material` |
| `set_transform` | `object`, `location`, `rotation_euler` in radians, `scale` |
| `set_light` | `object`, `light_type`, `location`, `target`, `energy`, `color`, `size` |
| `set_camera` | `object`, `location`, `target`, `lens`, `fstop`, `active` |
| `set_material_pbr` | `material`, `base_color`, `roughness`, `metallic`, `coat_weight`, `emission_strength` |
| `create_mesh_bulk` | `name`, `verts_flat`, `faces`, `material` |
| `set_fcurve_bulk` | `object`, `data_path`, `index`, `frames`, `values` |
| `delete_object` | `object` |

The worker disables `exec_safe` by default. If explicitly enabled it executes Python with full built-ins. Keep it disabled for shared projects.

`verify` accepts `checks`, `camera`, `ground_z` and optional `backdrop_objects`. Choose `geometry`, `visibility`, `grounding`, `framing` and `materials` for static diagnostics. The `radiance` check also requires `radiance_probe:true` and renders a small image. The response includes `passed`, `summary.errors`, `summary.warnings`, `summary.elapsed_ms`, each check's report and a ranked `issues` list with severities, codes and repair hints.

`scene.memory_audit` estimates scene allocation by asset type. Compare the sum with process telemetry before making capacity claims. `scene.compress` can deduplicate meshes, purge orphans, resize images via `max_tex_res` or request ASTC sidecars via `astc_sidecars` and `astc_block_size`. Keep an original before applying lossy changes.

## Solve and render

- `solve_lighting` needs `target_exr` matching `res` or `target_weights` matching the number of controlled lights. It builds independent light-group passes and cross-products to reduce noise bias, separates fixed emission and solves within `min_weight` and `max_weight`. Use distinct `seed_a` and `seed_b`. Set `apply_solution:true` to change energies. `score_candidates_ms` excludes basis construction.
- `solve_constraints` adjusts bounded transform or modifier parameters against geometry targets. `agent.optimize_until` can combine constraint updates and verification with `max_iters` and `rollback_on_fail`.
- `solve.differentiable` accepts a `target_image`, bounded `parameters`, `max_steps`, `mode` and optional backend. Explicitly set `apply:false` in raw RPC for a dry run. The CLI uses `--apply` to persist a solution.
- `render` defaults to Cycles at `[960,720]` and 64 samples in the worker. Set `engine:"BLENDER_EEVEE"` for EEVEE. Supply `camera`, `res`, `samples`, `output_path` and `curve_shape` as needed. Raw RPC accepts `seed`. Inspect `engine`, `metalrt`, `res`, `samples` and `elapsed_ms` in the response. `render_roi` projects `object` into the camera with `pad` and reports `border_ndc`, `crop_px` and `pixel_fraction`.
- `render.turbo` uses `scale`, `mode` (`auto`, `denoised` or `spatial`), `jitter_frames` and `color_pipeline` (`blender_exact` or `fast_agx`). The external helper comes from `ALBEDO_METALFX_BIN` or `native/albedo-metalfx/bin/albedo-metalfx`. The in-process path requires a compatible Blender build. Inspect `backend_used`, `internal_res`, `cycles_ms` and `metalfx_ms`. `session_history` and `reset_history` control temporal reuse. `subframes` controls the in-process path. `refine_fraction` and `refine_samples` request selective refinement.
- `render.sequence` renders `frames` into `output_dir`. The default orbit uses `orbit_deg`, `warmup_samples` and `samples`. `checkpoint_frames` controls frame chunks. Queue yielding between frames cannot interrupt a sample already running on the GPU.
- `render.lookdev` accepts `output_path` for one view or `angles` and `output_dir` for several. It uses EEVEE. `raytracing`, `hair_lod` (`auto`, `fast`, `off`), `format`, `jpeg_quality` and `persistent_preview` affect preview cost and quality.

### Forward relighting and signed residuals

```json
{"jsonrpc":"2.0","id":3,"method":"render.relight_batch","params":{"session":"studio","res":[640,480],"samples":16,"count":8}}
```

`render.relight_batch` requires a camera and at least one visible light. Supply `weights_file` or generate `count` rigs. Keep the basis valid by holding geometry, the view, materials and light profiles fixed. The default `linear_stats` evaluates frames without saving every image. `export_frames:true` selects `top_k_png`. Raw RPC can also select `export_mode:"all_exr"` or `"all_jpeg"` with an `output_dir`. Check `basis_cache_hit`, `basis_render_ms`, `recombine_ms`, `total_ms`, `peak_working_mb` and `saved_files` before comparing throughput.

```json
{"jsonrpc":"2.0","id":4,"method":"render.residual_edit","params":{"session":"studio","ops":[{"op":"set_transform","object":"Hero","location":[0.25,0,1]}],"base_samples":32,"samples":8,"bg_samples":1,"compare_ref":true,"apply_edit":false,"output_path":"/path/to/moved.exr"}}
```

`render.residual_edit` adds a signed before-and-after difference to a base frame. The worker may use relighting or fall back to a full render. **The default applies the edit.** Set `apply_edit:false` in raw RPC for a trial. Inspect `strategy`, `applied`, `invalidated_history`, `roi_fraction`, `delta_min`, `delta_max` and `neg_clamped_frac`. Request `delta_output_path` for a signed EXR. With `compare_ref:true`, the worker runs an independent reference after the candidate. `speedup` uses `edit_only_ms`, while `cold_speedup` uses `wall_ms`. A high score for one edit cannot establish convergence for other lighting or visibility changes.

### Optional native residual and timeline paths

Use raw RPC with a compatible build. These options are experimental and do not add MCP tools.

**Native residual.** Add `"native_residual":true,"base_samples":64,"bg_samples":4,"seed_base":101` to a residual request. Use `ops:[]` first to capture the original film and a uniformly chosen block of samples. Repeat with matching settings and a supported local edit. A `native_correlated_block` result traces the matching block globally and finishes the remaining samples in the edit rectangle. The host combines signed linear values. Include capture and transfers when comparing repeated edits. Record `block_index` to replay a given block. Vary it when measuring variance.

- For `set_transform`, name an existing scene-private mesh object exactly. Only position, rotation and scale can change.
- For `set_material_pbr`, supply `material` and omit `object`. Use an existing session-owned material with a Principled shader connected directly to the surface output. Only `base_color`, `roughness` and `metallic` can change. All three inputs must be unlinked.
- Camera and light fallbacks require a single operation on a private object with unshared data and `apply_edit:false`. Use the active camera for a cut, or adjust only the energy or color of an existing light.

For paired blocks use a cached, opaque Metal frame up to 4,194,304 pixels, one enabled layer, one view and a fixed sample budget. Disable sample subsets, time limits, layer sample overrides and other integrator experiments. Avoid the sequencer, compositor effects and tiling. The background count must be a positive proper divisor of the base count. Use an undenoised EXR for signed linear output. A local `delta_output_path` requires a matching capture. A camera cut, cache miss or large predicted workload can trigger full tracing. Check `strategy` and `correction_available` before claiming reuse.

**Timeline.** Supply an integer `timeline_start` to `render.sequence` to evaluate keyframes from that Blender frame. This replaces the synthetic orbit. Omit `camera` to follow scene camera switches. Use one view layer, motion blur off, a perspective or orthographic camera and `mode:"denoised"`.

```json
{"jsonrpc":"2.0","id":12,"method":"render.sequence","params":{"session":"city","timeline_start":94,"frames":6,"checkpoint_frames":0,"res":[1280,720],"samples":4,"warmup_samples":16,"mode":"denoised","output_dir":"/path/to/cut"}}
```

Timeline history resets at each resumed chunk. When other sessions are active the scheduler may split a request into single frames. For a contiguous single-worker test set `checkpoint_frames:0` as above, accepting that the sequence occupies the worker until completion.

The worker recognizes `CUT` marker prefixes and the `cut_frames` scene property. Camera jumps and projection changes can invalidate history. The in-process route requests a two-sample native primary edge guide and conservatively resets the whole frame on detected animation. Set `ALBEDO_INPROCESS_METALFX=0` at worker launch to exercise the external helper's reveal mask with Cycles vectors. On the external route, inspect `history_preserved` alongside `reset_reason`. Compare motion, disocclusions and cuts against fresh frames. Requested motion data does not establish trail-free output.

## History and export

`branch.snapshot` returns a `commit_id` and `root_hash` for the in-memory session record. It captures selected transforms, camera and light values, material inputs, modifier inputs and mesh digests. Mesh coordinate copies are limited to 50,000 vertices per mesh. `branch.checkout` restores tracked fields and `branch.diff` compares two records. For `branch.bisect`, supply ordered commits where the specified failure first appears and persists. Intermittent failures invalidate binary search.

Use `export` with `format:"blend"` for a scoped editable file, or `glb` or `usdz` for interchange. Check `bytes` and reopen in a clean Blender process when validating isolation. A worker snapshot alone cannot recover arbitrary topology, linked files or simulation data after a crash.

## Shared frame format

`shm_out:true` asks supported render methods for a mapped frame. Look for `shm_path` and `shm_bytes` on the frame result. `shm_direct:true` requests native transfer on supported builds. Check the returned `shm_direct` flag for fallback. The default per-user directory is `/tmp/albedo-shm-<uid>/` and can be changed with `ALBEDO_SHM_DIR`. Map the file only after the worker publishes it. Release mapped views and remove the frame file after use.

| Byte Offset | Size | Field | Encoding / Validation |
|---:|---:|---|---|
| `0..8` | 8 B | `magic` | Exact ASCII bytes `b"ALBEDO01"` |
| `8..12` | 4 B | `width` | `u32` little-endian (`1..=65536`) |
| `12..16` | 4 B | `height` | `u32` little-endian (`1..=65536`) |
| `16..20` | 4 B | `channels` | `u32` little-endian (`1..=64`, e.g. `4` for RGBA) |
| `20..24` | 4 B | `dtype` | `u32` little-endian. Use `1` for IEEE-754 `f32` (4 B/elem), `2` for `u8` (1 B/elem) |
| `24..32` | 8 B | `byte_len` | `u64` little-endian. The value must equal `width * height * channels * elem_bytes` |
| `32..32+byte_len` | `byte_len` | `payload` | Contiguous row-major little-endian pixel bytes (32-byte header preserves 4-byte `f32` alignment under page-aligned `mmap`) |

Readers MUST validate `magic`, positive dimension bounds, supported `dtype`, exact `byte_len` match against `width * height * channels * elem_bytes`, and exact total file length `32 + byte_len`.

The payload limit is 2 GiB. The format contains no view transform or color space. Match the producing render path before comparing pixel values.
