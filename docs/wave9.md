# Wave 9 experiment guide

Use these procedures to test the candidate against the same-revision controls. Each experiment has a separate activation path and a limited scope. Check the [native patch guide](../patches/blender-5.2/README.md) for the patches in the checkout. Run `cargo build --workspace --release --locked` at the repository root with Rust 1.89 or newer. Use a fresh directory for each run. Set the scene paths to local copies. Keep at least 15 GiB free, including temporary files.

```sh
A="$PWD/target/release/albedo"
B="$HOME/Applications/Albedo-Wave9-Blender.app/Contents/MacOS/Blender"
JOZI=/path/to/jozi_street_shot.blend
PACKED=/path/to/self-contained.blend
RUN="$(mktemp -d)"
export ALBEDO_METALFX_BIN="$PWD/native/albedo-metalfx/bin/albedo-metalfx"
```

Run GPU jobs **one at a time**. Shut down any earlier test daemon first. Separate profiling and Metal validation runs from wall-time measurements. Run each opt-in experiment separately in a fresh process. Clear all experimental flags for default comparisons.

## Rendering controls

| Question | How to test | Scope and evidence |
|---|---|---|
| `0039` Can a render yield without changing the image? | Use [cooperative rendering](../PROTOCOL.md#cooperative-cycles-rendering). Compare one uninterrupted frame with one paused and resumed at the same seed. | Compare linear buffers, time from command to observed pause, and wall cost excluding the deliberate pause. Measure the snapshot export separately. |
| `0040` Can a local edit reuse a base frame? | Use [native residual capture and replay](../PROTOCOL.md#optional-native-residual-and-timeline-paths). Move a reflective subject, then cut the camera. | Include the initial capture. Confirm signed shadow and reflection removal, compare against a fresh render and verify invalidation on the cut. |
| `0041` Does finer material sorting help? | Launch the candidate with `ALBEDO_METAL_LOCALITY=1`. Leave `CYCLES_METAL_SORT_PARTITION_ELEMENTS` unset. | Only eligible local atomic sort queues change. Check logs for an actual partition change. A no-op run cannot establish a win. |
| `0042` Can indirect light guide new samples? | Launch with `CYCLES_ALBEDO_GI_GUIDE=1` on Metal. Start at sample offset zero with fixed samples, both contribution clamps at zero, no light groups, shadow catcher or path replay. | A frame-local guide learns primary diffuse and Oren–Nayar directions in 16×16 pixel tiles using 4×4 bins in sampling space. It keeps a uniform component and traces new paths. Compare independent seeds at equal wall time including training. |
| `0043` Can visible demand stay bounded? | Run the paged city route below with and without Metal. | Distinguish CPU ray traversal, unique decoded bytes, host cache and physical footprint from atlas uploads. |

The prior default compact opaque path can be disabled with `ALBEDO_COMPACT_OPAQUE=0` for diagnosis. Wave 8's optional direct-light reuse (`ALBEDO_RESTIR_TEMPORAL=1`) is separate from indirect guiding. The MetalFX edge guide (`ALBEDO_NATIVE_PRIMARY_EDGE=1`, `ALBEDO_NATIVE_PRIMARY_EDGE_SPP=2`) targets preview quality. Keep those flags out of strict default timings.

## Isolation and responsiveness

With `ALBEDO_FAIR_GPU=1`, headless macOS workers render full EEVEE frames for lookdev at the requested dimensions and sample count so Metal can recycle completed buffers without a window loop, but the output can differ from viewport rendering.

```sh
"$B" -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/test_wave9_isolation.py
python3 tests/bench_16client_trace.py --blender "$B" --city "$JOZI" --out "$RUN/trace" --clients 16 --mode both --seconds 900
```

The isolation test gives eight scenes distinct colors and lenses, then opens each saved file in a fresh process. The workload test starts its own daemon. It runs two 15-minute intervals plus setup and drain. The first uses separate scene sessions, the second a shared city. Set `--clients` to 1, 4, 5 or 8 for lower loads. Keep shortened runs labeled as smoke tests. Require actual edit readback, inspect the latency distribution while the final render is active, and include queue delays, cancellations, restart count, memory, swap and lost edits. In the trace, `fairness_min_over_max_verified` divides the smallest per-client verified count by the largest. A value of one means equal counts. The daemon reports a different ratio based on average service time. A reserved snapshot worker consumes memory even though only one job owns the GPU.

## Pager and revision storage

```sh
python3 tests/bench_streaming_ooc.py --smoke
"$B" -b --factory-startup --python-exit-code 1 -P tests/bench_streaming_ooc.py -- \
  --metal --gib 2 4 8 16 --output "$RUN/pages.json" --proof-dir "$RUN/rays"
python3 worker/albedo_worker/cow_store.py --helper target/release/albedo-checkpoint --benchmark "$JOZI"
"$B" -b --factory-startup --disable-autoexec --python-exit-code 1 \
  -P crates/albedo-store/tests/check_worker.py -- --helper "$PWD/target/release/albedo-checkpoint" --scene "$JOZI"
```

The pager generates unique procedural facades and box geometry. CPU rays request geometry using conservative bounds, including off-camera mirror and shadow rays. The Metal route exercises sparse texture tiles and mip selection. Check the reference images, actual hashed bytes, cache faults and `ri_phys_footprint` across every size. The 2.2 GiB target applies to measured physical footprint. This route does not establish out-of-core rendering for general Cycles meshes or materials.

The checkpoint helper compares eight camera overlays on a shared decoded file against private byte copies. It requires `zstd` for Zstandard-compressed fixtures. This measures resident file pages and overlays, excluding Blender and helper processes. Ordinary `branch.snapshot` still has its own worker-local semantics.

Use `PYTHONPATH=worker` to import the [checkpoint adapter](../worker/albedo_worker/cow_store.py). The following example creates a project-local revision, branches one material and verifies the untouched mesh.

```python
from tempfile import TemporaryDirectory
from albedo_worker.cow_store import Store

with TemporaryDirectory() as root:
    store = Store(root, "target/release/albedo-checkpoint", "film")
    base = store.commit("shot", {"mesh/hero": b"vertices", "material/Paint": b"red"})
    take = store.commit("take", {"material/Paint": b"blue"}, base=base)
    assert store.read("shot").assets["material/Paint"] == b"red"
    assert store.read("take").assets["mesh/hero"] == base.assets["mesh/hero"]
```

Use immutable bytes in pages up to 64 MiB. Pass unchanged revisions issued by the same project for `base` and `share`. Publishing a stale head fails. Keep the store on a trusted local filesystem with atomic rename. A checkpoint of a closed `.blend` preserves file bytes. Pack external dependencies separately.

The private Blender replay test uses real mesh positions, unlinked Principled Base Color values, static float RGBA images and a camera lens override. Use `scene_edit` for mesh, material and texture bindings and `camera/lens_mm` for the lens. The byte strings above illustrate storage only. `restore_private` opens a new file and replaces the current Blender scene, so use it in a disposable worker. Rebind resources after replacing the source file.

## Delta transfer and sample splitting

For file transfer only, start a cache on loopback. Use a second terminal with the same paths to push a file. Stop the cache with Ctrl-C.

```sh
"$A" sync serve --bind 127.0.0.1:7447 --store-dir "$RUN/chunks" --out-dir "$RUN/files"
```

```sh
"$A" sync push --addr 127.0.0.1:7447 --file "$PACKED" --remote-path scene.blend
```

The CPU loopback audit starts its own nodes, renders the complete sample range and split ranges, then interrupts a test worker and checks recovery. Provide a trusted packed scene up to 2 GiB with one view and one view layer. The audit disables compositing and the sequencer. Use `--ocio /path/to/config.ocio` if the configuration is outside the app bundle.

```sh
python3 worker/albedo_worker/distributed_worker.py --check --albedo "$A" \
  --blender "$B" --blend "$PACKED" --out-dir "$RUN/burst"
```

For separate machines, use trusted private forwarding to loopback ports. The transport provides no wire encryption. Run `sync fingerprint` on the packed file and provide its approved scene digest to `sync node`. Match the Blender binary, worker and color configuration. Supply the node addresses to `sync burst`. Inspect `report.json` in the audit directory for exact range coverage, failed leases and linear error. The nodes use fixed Sobol subsets without adaptive sampling or denoising. Merge by sample count before any nonlinear processing. The `.rgb` files contain bottom-up little-endian float32 RGB. A loopback parity result alone cannot establish multi-machine throughput.

## Animated Jozi fixture

```sh
"$B" -b -t 2 --factory-startup --disable-autoexec --python-exit-code 1 \
  -P tests/build_jozi_film_v2.py -- --source "$JOZI" --out "$RUN/film.blend"
"$B" -b -t 2 --factory-startup --disable-autoexec --python-exit-code 1 \
  -P tests/build_jozi_film_v2.py -- --verify --out "$RUN/film.blend"
"$B" -b --factory-startup --disable-autoexec "$RUN/film.blend" --python-exit-code 1 \
  -P native/albedo-metalfx/verify_motion.py -- "$RUN/motion"
"$B" -b --factory-startup --disable-autoexec "$RUN/film.blend" --python-exit-code 1 \
  -P native/albedo-metalfx/verify_motion.py -- "$RUN/external" --external
```

The builder reopens the editable shot and records geometry and camera checks in `film.json`. Inspect the moving-car reveal around frame 7 and the camera cut at frame 97. The motion checks compare the same sample budget with and without history. Also inspect wet reflections, glass, foliage and neon against independent high-sample references. A reset can remove history at the cost of additional noise.

## Image comparisons

Use NumPy arrays with shape `height × width × 3`, floating-point linear RGB and the top row first. Flip bottom-up buffers before scoring. Declare one peak for the whole comparison. Crop coordinates are `x,y,width,height` from the upper left.

```sh
python3 tests/test_eval_lpips.py reference.npy candidate.npy --peak 1.0 \
  --crop 370,197,64,40 --first-seed 101 --seed 202 candidate-202.npy
```

Use distinct measured seeds. Inspect PSNR, signed bias, SSIM, gradient sharpness and the variance of the mean. `proxy_srgb_codes` reports a calibrated RGB and gradient difference in display space. The script returns `lpips:null`. This score cannot satisfy the specification's LPIPS gate.
