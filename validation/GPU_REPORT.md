# GPU acceleration report (Phase 7, milestone M7)

Machine: NVIDIA GeForce RTX 5090 (Blackwell, sm_120, 32 GB), driver CUDA 13.5, 32 CPU cores,
JAX 0.12.1 with `jax[cuda13]` (the `gpu` extra). Reproduce with
`uv sync --extra gpu && uv run python validation/bench_gpu.py` (about 25 min; raw output of the
run below is in this file). Warm timings, compilation excluded; D whistle preset (S = 1, H = 6,
N = 14 fingerings, 1024-point resonance search grid, Newton refinement).

## Batched `playing_frequencies_batch`, designs per second

| batch | CPU f64 | CPU f32 | GPU f64 | GPU f32 |
|---|---|---|---|---|
| 1 | 92 | 152 | 88 | 224 |
| 64 | 65 | 118 | 724 | 10137 |
| 1024 | 74 | 132 | 699 | 16959 |
| 8192 | 77 | 139 | 748 | 18953 |

* "CPU" is one process; XLA's CPU backend already spreads one process over ~3-4 cores (measured
  ~370 % CPU). 32 concurrent CPU processes did not help (97 designs/s total, thread
  oversubscription), so ~100 designs/s f64 is the practical CPU ceiling of this model on this
  machine.
* Speedup at batch 8192: **GPU f64 about 10x** (7.7x against the 32-process CPU figure),
  **GPU f32 about 250x** (195x).
* A single design (batch 1) is no faster on the GPU (88 vs 92 designs/s: ~11 ms, latency bound),
  but the single-design impedance sweep used by the GUI is 0.5 ms on the GPU vs 2.4 ms on the
  CPU (1000 frequencies x 14 fingerings, jitted).

## Global search (CMA-ES, whole population as one jitted vmap; `lax.scan` over generations)

Full objective (pitch + regularisers), D whistle, population 1024, 4 generations:

| | evaluations/s | time |
|---|---|---|
| CPU f64 | 76 | 53.8 s |
| GPU f64 | 606 | 6.8 s |
| GPU f32 (`extra["cmaes_precision"] = "float32"`) | 25921 | 0.16 s |

Speedup over CPU: **8.0x in float64, 341x in float32.** (Compilation is extra: 30-70 s once per
process/shape; 4 generations is therefore a worst case for the GPU's fixed overheads, though the
warm figures exclude it.) The default CMA-ES backend (`cmaes_backend` unset = NumPy host loop with one jitted `vmap` call per generation) also runs its population evaluation on the GPU when JAX has one; the scan backend (`"jax"` / `"auto"`) removes the per-generation host round trip. (Not benchmarked separately.)

## Does it meet M7 (>= 50x for global search)?

* **Float32: yes**, 340x (batched evaluation 250x), with a measured pitch error of
  0.0005 cents max, 0.0001 cents mean against float64 (3584 notes of the whistle and the
  clarinet each, 256 perturbed designs; no missed resonances in either precision). This is far
  below any tolerance that matters, so float32 is fine for global *exploration*. The local
  gradient stages still run in float64.
* **Float64 (the project default): no**, only 8-10x. The RTX 5090, like all GeForce cards, runs
  FP64 at 1/64 of the FP32 rate; our workload is complex-valued elementwise arithmetic with
  almost no tensor-core use, so FP64 throughput is the limit. A data-centre GPU (A100/H100,
  1/2 rate FP64) would plausibly reach the target in float64; not tested here.
* Other limits: the resonance search evaluates a 1024-point frequency grid per fingering (this
  dominates the cost; a coarser or adaptive grid would be a further 2-4x); the transfer-matrix
  recursion is a sequential `lax.scan` over bore pieces and holes (small, so parallelism comes
  from designs x fingerings x frequencies only); per-run JIT compilation takes 30-70 s on
  both devices, which dominates short runs.

float32 default is NOT used: `precision="float64"` remains the default everywhere.

## float32 accuracy vs float64 (`playing_frequencies_batch`, cents)

| preset | notes compared | max | mean | NaN f32 / f64 |
|---|---|---|---|---|
| whistle (fipple, minima) | 3584 | 0.00054 | 0.00011 | 0 / 0 |
| clarinet (single reed, maxima) | 3584 | 0.00061 | 0.00013 | 0 / 0 |

Caveats: the designs are modest perturbations of presets; extreme geometries (very long bores,
very small holes, resonances near the grid edges) were not stress-tested, and float32 can in
principle miss a marginal resonance (NaN). Impedance values in float32 (`impedance_batch_designs`)
carry ~1e-6 relative error; sharp, high-Q peaks can shift more than the playing frequencies do.

## Multi-fidelity, synthetic hi-fi (see `docs/hifi.md`)

With the synthetic "hi-fi" (1D model + a spacing-dependent extra hole end correction, tens of
cents): the 1D-optimal whistle has 29 cents RMS (43 max) error under the hi-fi model; after
training the MLP residual surrogate on 50 hi-fi evaluations and re-optimising with the corrected
pitch term the error is 2.1 cents RMS (4 max). Held-out surrogate RMSE is 2.8 cents against a
44 cents RMS residual. This only demonstrates the machinery on a perturbation the features can
express; it says nothing yet about real 3D solver residuals.
