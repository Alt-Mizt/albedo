# Albedo Wire Protocol (`v1`)

All communication between the Rust control plane (`albedo` daemon / CLI / MCP server) and the resident Blender 5.2 engine worker uses **newline-delimited JSON-RPC 2.0 (NDJSON)** over a local **Unix Domain Socket** (`$XDG_RUNTIME_DIR/albedo.sock` or `/tmp/albedo-<uid>.sock`), paired with **file-backed `mmap` / shared-memory buffers** under `/tmp/albedo-shm-<uid>/` for bulk float32 images and arrays.

## Framing
- One UTF-8 JSON object per line (`\n`-terminated, max 16 MiB control message).
- Request: `{"jsonrpc":"2.0","id":1,"method":"<method>","params":{...}}`
- Response: `{"jsonrpc":"2.0","id":1,"result":{...}}` or `{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"...","data":{...}}}`

## Required Worker Methods (`albedo_worker`)
Every scene-mutating or querying method accepts an optional `"session": "<session_id>"` (default `"default"`). Each session maps to an isolated `bpy.data.scenes["albedo_sess_<id>"]` inside the single persistent Blender MetalRT process, keeping GPU context, OIDN weights, and compiled kernels resident with zero cold boots.

1. **`ping`** -> `{"ok": true, "blender_version": [5, 2, 1], "metalrt": true, "pid": 12345, "sessions": ["default"]}`
2. **`health`** -> `{"pid": 12345, "blender_mem_bytes": ..., "blender_peak_bytes": ..., "sessions": [...], "active_session": "...", "loaded_blend": "..."}`
3. **`session.open`** (`{"session": "s1", "blend_path": "/abs/path.blend" | null, "reset": true}`)
   - Loads a `.blend` or creates a clean empty scene in the named session, enables `MetalRT = ON`, `use_persistent_data = True`, `auto_scrambling_distance = True`.
   - Returns `{"session": "s1", "scene_name": "...", "objects": N, "elapsed_ms": ...}`.
4. **`session.close`** (`{"session": "s1"}`) -> frees session scene + orphan datablocks + returns freed stats.
5. **`scene.inspect`** (`{"session": "s1", "include_materials": true}`)
   - Returns compact structured world skeleton (`<500` tokens typical): objects with `name`, `type`, `world_aabb`, `dims`, `verts`, `polys`, `curves`, `materials`, `lights`, `cameras`, `total_tris`, `total_curves`.
6. **`scene.apply_ir`** (`{"session": "s1", "ops": [...]}`)
   - Declarative, context-free (zero `bpy.ops`!) scene mutations:
     - `create_primitive` (`mesh`: cube/sphere/plane/cylinder + `location`, `rotation`, `scale`, `material`)
     - `set_transform` (`object`, `location`, `rotation_euler`, `scale`)
     - `set_light` (`object`, `energy`, `color`, `size`, `light_type`)
     - `set_camera` (`object`, `location`, `target`, `lens`, `fstop`)
     - `set_material_pbr` (`material`, `base_color`, `roughness`, `metallic`, `coat_weight`, `coat_roughness`, `emission_strength`)
     - `create_mesh_bulk` (`name`, `verts_flat`, `faces`, `material`) — direct `foreach_set` bulk C++ upload
     - `set_fcurve_bulk` (`object`, `data_path`, `index`, `frames`, `values`) — avoids $O(N^2)$ `fcurve.cc` reallocation!
     - `delete_object` (`object`)
     - `exec_safe` (`code`) — optional explicit opt-in escape hatch when needed (disabled by default in strict sandbox mode).
7. **`verify`** (`{"session": "s1", "camera": null, "checks": ["geometry","visibility","grounding","framing","materials","radiance"], "ground_z": 0.0, "radiance_probe": false}`)
   - Runs the sub-10ms X-Ray Verification Suite and returns:
     - `passed`: bool (`errors == 0`)
     - `summary`: `{errors, warnings, elapsed_ms}`
     - `geometry`: interpenetrating mesh pairs (via `BVHTree.overlap`), non-manifold/degenerate counts, sharp dihedral "shelf" discontinuities on smooth-shaded meshes
     - `visibility`: buried/occluded sub-objects (Fibonacci + camera raycasts reporting `occluded_fraction`, `occluder`, `escape_vector`)
     - `grounding`: floating/sunk objects vs `ground_z` with exact `gap_m` & `delta_z`
     - `framing`: active camera projected NDC bounds, `clipped_edges`, `subject_coverage_pct`
     - `materials`: static `InlineShaderNodes` audit — missing/unpacked images, colorspace mismatches (`sRGB` on Normal/Roughness), `Coat` glare traps over dark albedo, disconnected nodes, and glTF2 dropped-vertex-color lint
     - `radiance` (optional 64×64 probe): `p01/p50/p99` linear luminance, `clipped_pct`, `crushed_pct`
     - `issues`: flat ranked list `[{"severity": "error"|"warning", "code": "...", "object": "...", "message": "...", "fix_hint": {...}}]`
8. **`solve_lighting`** (`{"session": "s1", "camera": null, "lights": [...] | null, "target_exr": "...", "target_weights": [...] | null, "res": [512, 384], "basis_samples": 16, "candidates": 512, "region_mask": null, "min_weight": 0.0, "max_weight": 5.0, "apply_solution": false}`)
   - Exact Unbiased Two-Basis Linear Light-Group Inverse Solver:
     - Automatically assigns light groups, disables clamping/adaptive/denoising for exact linearity, separates fixed emission $B_0 = \text{Combined} - \sum B_i$, renders independent basis passes $A$ & $B$ (`seed_a`, `seed_b`), builds unbiased cross-Gram matrix $G_{\text{cross}} = \frac{1}{2}(A^\top W B + B^\top W A)$, solves box-constrained quadratic objective, scores `candidates` rigs in ~1 ms, and optionally applies the optimal energies to the live scene.
     - Returns `{lights, solved_weights, naive_weights, basis_a_s, basis_b_s, solve_ms, score_candidates_ms, candidate_speedup_est, additivity_max_err, condition_number, gram_bytes, weight_l2_err_pct (if target_weights given)}`.
9. **`solve_constraints`** (`{"session": "s1", "object": "...", "targets": [{"metric": "height"|"width"|"depth"|"min_z"|"center_z", "value": 1.0}], "params": [{"kind": "modifier_input"|"transform", "target": "...", "min": 0.1, "max": 5.0}], "max_iters": 12}`)
   - Inverse procedural/geometry constraint solver using finite-difference sparse Jacobian + damped Gauss-Newton with automatic rollback if residual worsens.
10. **`render`** (`{"session": "s1", "camera": null, "res": [960, 720], "samples": 64, "output_path": "...", "engine": "CYCLES"|"BLENDER_EEVEE", "curve_shape": "RIBBONS"|"THICK"}`)
    - Persistent MetalRT Cycles or EEVEE render, returning `{output_path, elapsed_ms, res, samples, metalrt}`.
11. **`render_roi`** (`{"session": "s1", "object": "...", "camera": null, "pad": 1.8, "res": [1024, 768], "samples": 48, "output_path": "..."}`)
    - Projects target object's evaluated vertices into camera NDC, pads by `pad`, renders **only** that `R_BORDER | R_CROP` box at full optical resolution, returning `{output_path, border_ndc, crop_px, pixel_fraction, elapsed_ms}`.
12. **`branch.snapshot`** (`{"session": "s1", "label": "..."}`) -> captures fast in-memory scene state (transforms, lights, cameras, materials, modifier inputs + optional mesh digest) and returns `{commit_id, root_hash, elapsed_ms}`.
13. **`branch.checkout`** (`{"session": "s1", "commit_id": "..."}`) -> restores state atomically in milliseconds.
14. **`branch.diff`** (`{"session": "s1", "from": "...", "to": "..."}`) -> returns exact typed delta of mutated objects/lights/materials.
15. **`branch.bisect`** (`{"session": "s1", "commits": [...], "oracle_code": "..."}`) -> binary-searches commit list against `verify` to identify the exact first commit that introduced an oracle failure!
16. **`export`** (`{"session": "s1", "format": "glb"|"usdz"|"blend", "output_path": "..."}`) -> auto-wires `CoatColor` vertex color attribute safely for glTF2 export, saves cleanly, returns `{output_path, bytes, elapsed_ms}`.
