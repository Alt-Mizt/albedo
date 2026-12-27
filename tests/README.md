# Live checks

Use a fresh, disposable `albedo serve` worker. The optional tiger load calls
Blender's `open_mainfile`, which replaces the worker's scenes and branch
history, including the default session. Run it last. The test scripts use
only the Python standard library and exit nonzero on failure.

From the repository root, start a dedicated daemon in one terminal.

```sh
albedo serve --socket /tmp/albedo-check-$(id -u).sock
```

In a second terminal, run the checks with normal Python assertions enabled.

```sh
export ALBEDO_SOCKET=/tmp/albedo-check-$(id -u).sock
python3 tests/test_oracles_adversarial.py
python3 tests/bench_multi_agent_m3.py
python3 tests/test_inverse_light_live.py
```

Each script also accepts `--socket PATH`. To include the tiger in the
lighting run, pass `--tiger /absolute/path/to/panthera_tigris.blend`.
Stop the dedicated daemon with Ctrl-C when done.

## Reading the measurements

- The oracle suite starts and finishes the defect checks with a clean
  verification. It checks the exact error codes and the camera's right-edge
  clipping warning. It compares the ROI metadata with the PNG dimensions.
- The studio solver receives only the independently rendered EXR. The tiger
  solver receives target weights for four lights, with the eye catch light
  fixed. Both tests recompute relative L2 error from the returned weights.
  The tiger additionally times real Cycles renders at the basis resolution
  and sample count, including EXR output. It stops when a prefix of the
  512-rig brute-force run already exceeds 50 times the full solver RPC, or
  when all rigs finish. The measured lower bound and the worker's estimate
  are reported separately. This check can take several minutes.
- The M3 benchmark keeps four sessions open through one shared render.
  IPC percentiles cover the edit, verify, snapshot and inspect calls,
  including socket connection time. Wall time includes session setup,
  rendering and teardown. The stock comparison starts four factory Blender
  processes concurrently, performs matching transform rounds with local
  bounds checks and matrix copies, and renders once in one process.
  Use `--blender PATH` to override the stock executable.
- Peak RSS is the largest simultaneous sum sampled by `ps` at roughly
  50 ms intervals. Short spikes may be missed and shared pages may be
  counted more than once. Worker health peaks are lifetime counters.
  The resident process stays running during the stock trial and is
  excluded from the stock RSS sum.
