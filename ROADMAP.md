# Resonant — Roadmap

Resonant is a CAD tool for woodwind instruments that works backwards from sound to shape. The
user gives musical goals such as key, range, scale, timbre and ergonomics. The system searches for
an instrument geometry (bore profile, tone holes, mouthpiece interface) whose simulated acoustics
meet those goals. It then exports that geometry as a model you can 3D print.

```
 targets (range, tuning, timbre, ergonomics)
        │
        ▼
 ┌──────────────┐   geometry   ┌────────────────┐   impedance / pitch / spectrum
 │  optimizer   │ ───────────▶ │ forward model  │ ─────────────────────────────┐
 │  (inverse)   │ ◀─────────── │ (acoustics)    │                              │
 └──────────────┘  loss + grad └────────────────┘                              │
        │                                                                      │
        ▼                                                                      ▼
 ┌──────────────┐                                                   ┌──────────────────┐
 │ CAD / export │ ──▶ STL / 3MF / STEP                              │ GUI: plots, 3D,  │
 └──────────────┘                                                   │ audio preview    │
                                                                    └──────────────────┘
```

---

## Guiding principles

1. **Build one thin version end to end first.** Get one simple instrument working from targets to
   a printable STL before adding depth anywhere. A crude pipeline that runs is worth more than a
   perfect solver with nothing downstream.
2. **The forward model is the foundation.** Inverse design can only be as good as the simulation
   underneath it. Validate the model against published data and against real printed instruments.
3. **Make everything differentiable where possible.** Gradient-based optimization over dozens of
   geometric parameters is far faster than black-box search. Use an autodiff framework that also
   runs on GPU, so that "GPU later" means changing the backend, not rewriting the code.
4. **The core is a headless library.** The GUI, CLI and scripts are all clients of the same API,
   and every design can be reproduced from a plain-text project file.
5. **Treat physical measurements as data.** Printed prototypes are measured, and the measurements
   are used to calibrate the model.

---

## Technology choices

Decided: **Qt desktop app** for the GUI, **MIT licence** for the project. The rest was confirmed
in Phase 0 (see the "Decided in Phase 0" notes below the table).

| Concern | Proposal | Rationale |
|---|---|---|
| Core language | Python | Strong scientific ecosystem; fast iteration on physics |
| Numerics / autodiff / GPU | **JAX** | `jit` and `vmap` for batched frequency sweeps, `grad` for optimization, same code on CPU and GPU |
| Optimization | optax / jaxopt, plus SciPy for constrained solves; CMA-ES for global search | Mix of local gradient methods and global multi-start |
| Geometry / CAD | build123d or CadQuery (OpenCascade) | Real B-rep solids, STEP export, booleans for tone holes |
| Mesh export | trimesh / manifold3d | Fast, watertight STL/3MF output |
| GUI | **PySide6 (Qt)** + pyqtgraph + VTK/pyvista 3D view | Decided. Native desktop app, good plotting, embedded 3D viewport |
| Audio preview | sounddevice | Play synthesized tones |
| Project format | TOML/JSON with a versioned schema (pydantic) | Readable, diffable, reproducible |
| Testing | pytest + reference datasets | Regression tests against known instruments |

Decided in Phase 0:

- **Python 3.13** (pinned in `.python-version`; `requires-python = ">=3.12,<3.14"`). 3.14 is not
  yet supported by the whole stack. Packaging with **uv** (src layout, hatchling backend,
  `uv.lock` committed). Extras: `cad` (manifold3d, trimesh, build123d), `gui` (PySide6, pyqtgraph,
  pyvista, pyvistaqt), `audio` (sounddevice; needs system PortAudio). Dev group: pytest, ruff, mypy.
- **JAX** with float64 enabled on `import resonant`; **optax** for gradient optimizers, SciPy
  available for constrained solves.
- **build123d** (OpenCascade) and **manifold3d/trimesh** all install on 3.13; the CAD phase picks
  which to use for what.
- **Ruff** (lint + format) and **mypy** (strict, pydantic plugin) as type checker; GitHub Actions
  CI runs lint, format check, mypy and pytest on CPU.
- **Pydantic v2** models for geometry, targets and projects; project files are TOML or JSON with
  an integer `schema_version` and a migration chain (`resonant.project.MIGRATIONS`).
- **Conventions**: SI units internally (m, Pa, K, rad); `x = 0` at the excitation plane;
  millimetres/degrees only for display. The JAX-facing geometry is the flat pytree
  `resonant.geometry.InstrumentParams` + static `InstrumentSpec`.

Stretch option: a **GPUI** (Rust, GPU-rendered) frontend. It would be faster and more polished,
but it means writing the UI in Rust and calling the Python core through a process boundary
(e.g. a local RPC server) or PyO3 bindings. Because the core is a headless library (principle 4),
we can start with Qt and revisit GPUI after the GUI alpha (M4) without touching the physics code.

---

## Prior art to study and benchmark against

- **OpenWInD** (Inria): open-source Python toolbox for wind-instrument impedance computation and
  inverse bore reconstruction. This is the main reference for validating our forward model.
- **WWIDesigner**: Java tool that optimizes flutes, whistles and Native American flutes. Its scope
  is close to our first instrument, so it is a useful baseline.
- Literature: Keefe (tone hole matrices), Lefebvre & Scavone (refined tone hole models), Levine &
  Schwinger / Silva et al. (radiation impedance), Benade (tone hole lattice cutoff and timbre),
  Chaigne & Kergomard, *Acoustics of Musical Instruments* (general reference), and Fletcher &
  Rossing.

---

## Phase 0 — Foundations

- [x] Decide GUI toolkit (Qt) and licence (MIT)
- [x] Confirm the remaining technology choices above; set up packaging (`pyproject.toml`), linting,
      type checking and CI
- [x] Define the **geometry data model** (`resonant.geometry`, incl. flat JAX params):
  - Bore: piecewise segments (cylinder, cone, spline), radius as a function of axial position
  - Tone holes: axial position, diameter, chimney height, undercut, angle, pad/key or open-finger
  - Mouthpiece/excitation interface: fipple/labium, air-jet embouchure, single reed, double reed
  - Fingering chart: per-note open/closed state for each hole
- [x] Define the **target specification** schema (`resonant.targets`): key/tonic, note list or range, temperament and
      reference pitch, tolerances in cents, timbre descriptors, ergonomic constraints
- [x] Conventions: SI units internally, mm in the UI, plus the physical constants (air temperature
      and humidity, which set sound speed and losses): `resonant.units`, `resonant.physics.air`
- [x] Project file format with versioning (`resonant.project`, TOML/JSON, `schema_version`)

## Phase 1 — Forward acoustic model (1D, frequency domain)

Goal: given a geometry and a fingering, compute input impedance Z(f) accurately and quickly.

- [x] Transfer matrix method (TMM) for cylinders and cones with visco-thermal wall losses
      (Zwikker–Kosten; exact spherical-wave cones, smooth as r0 → r1)
- [x] Tone hole models: open and closed shunt/series impedances (Keefe; Lefebvre & Scavone),
      including the effect of chimney height and undercut (plus matching volume, key pads and
      half-holing)
- [x] Radiation impedance: unflanged and flanged pipe ends, and open holes
- [x] Vectorize over frequencies and fingerings (`vmap`); `jit` the full evaluation
- [x] Extract playing frequencies:
  - Reed instruments: impedance *maxima*, with reed-compliance and embouchure corrections
  - Flutes and fipple instruments: impedance *minima* at the embouchure, with jet end corrections
- [x] **Validation suite**: compare against OpenWInD and published impedance curves for a
      cylinder, a cone, a simple flute and a clarinet. Set accuracy targets (e.g. resonance
      frequencies within 5 cents of the reference model)
- [x] Benchmarks: evaluation time per design, to set the baseline for later GPU work

Status (see `validation/REPORT.md`): with the same sub-models as OpenWInD, every resonance of
the four reference cases is within 1.75 cents of OpenWInD 0.12.4 (target 5 cents); analytic
cylinder/cone resonances agree to < 0.2 cents. The *default* sub-models (Lefebvre & Scavone
2012 corrections, thick-wall hole radiation) deliberately differ from OpenWInD's by up to
~18 cents on fundamentals; which is closer to real instruments needs measurements (Phase 7).
The excitation-side corrections are rough: the fipple window model under-estimates the
window end correction (the D whistle preset is predicted ~28 cents sharp on average), and the
reed area is an assumption; both need calibration. Gradients of playing frequencies are exact
(implicit-function step, checked against finite differences). CPU: ~4 ms per design for
14 fingerings × 2000 frequencies, ~9 ms for 14 playing frequencies with or without gradient.

## Phase 2 — Playability and timbre predictors

Goal: turn "timbre" and "plays well" into quantities we can compute and optimize.

- [x] Harmonicity metrics: how well the higher impedance peaks align with integer multiples of the
      fundamental (this drives response, stability and spectral richness)
- [x] Impedance peak heights and Q factors (relate to ease of playing and dynamic range)
- [x] Tone hole lattice cutoff frequency (Benade), the main lever on brightness
- [x] Register/octave behaviour: second-register tuning and register hole placement
- [x] **Time-domain excitation models** for audio synthesis and spectral prediction:
  - Single reed: nonlinear reed + reflection function / digital waveguide
  - Air jet: jet-drive model for flutes and recorders
  - Use them to predict spectral centroid and harmonic content, and to let the user listen to a design
- [x] Map user-facing timbre controls (e.g. "dark ↔ bright", "pure ↔ reedy", "free ↔ resistant")
      onto these metrics. **Research risk (remains):** `resonant.metrics.timbre` is implemented but its
      mapping and constants are uncalibrated heuristics that need iteration and listening tests.

## Phase 3 — Inverse design (optimization)

Goal: targets in, geometry out.

- [x] Parameterization: bore control points, hole positions, diameters and chimney heights,
      with reparameterization so that constraints are smooth (e.g. ordered hole positions)
      (`resonant.optimize.parameterization`)
- [x] Objective function, as a weighted sum of:
  - [x] Pitch error per fingering, in cents (first and second registers)
  - [x] Harmonicity and timbre metric errors against the targets (`resonant.metrics.timbre_loss`,
        added automatically through `register_term` when a timbre slider is away from neutral;
        the mapping itself is an uncalibrated heuristic, see Phase 2)
  - [x] Regularizers: smooth bore, uniform hole sizes where possible
- [ ] Constraints:
  - [x] Ergonomics: finger reach and spacing, hand size presets, hole diameters that a fingertip covers
  - [ ] Manufacturing: minimum wall thickness, hole-edge web and hole/bore ratio are smooth
        penalties (done); maximum overhang and bed size are left to CAD (segmentation)
- [x] Optimizer stack: multi-start or CMA-ES global search → gradient refinement (L-BFGS/Adam)
- [x] Sensitivity analysis: which parameters most affect tuning; tolerance to print error
      (plus post-print tuning advice: which holes to enlarge, how much to trim the foot)
- [ ] Fingering system design: start with simple open-hole systems; add cross-fingerings,
      half-holing and keyed holes later (open-hole chart generator done; the optimizer designs
      the chart by default (`OptimizerSettings.design_fingerings`): it searches open/closed,
      forked, half-holed and overblown patterns per note and alternates with geometry
      refinement, preferring simple fingerings; keyed holes not designed; a half-hole is a
      fixed 50 % opening, while players shade it to pitch)
- [x] Hand-tuning mode: lock some parameters and re-optimize the rest (`frozen` patterns,
      `resonant optimize --freeze`)

## Phase 4 — CAD generation and manufacturability

- [x] Generate a solid model from the geometry: bore as a revolved profile, outer body with
      configurable wall/style, tone holes as booleans with chimneys and undercuts
- [x] Mouthpiece interfaces (generated fipple head; parametric receiver sockets with approximate, to-be-verified presets):
  - Generated fipple/windway for whistle and recorder types
  - Standard receivers/tenons for commercial clarinet and saxophone mouthpieces and reeds
- [x] Automatic segmentation to fit the printer bed, with joints (tenons, threads, O-ring grooves)
- [x] Print-aware adjustments: orientation advice, hole-shrinkage compensation per material and
      process (FDM vs resin), optional ream/drill-out allowance for post-processing
- [x] Export: STL and 3MF for printing, STEP for further CAD editing, a PDF/SVG dimensioned
      drawing and fingering chart
- [x] Mesh checks: watertight, manifold, minimum feature size

## Phase 5 — GUI

The first GUI ships once Phases 1–4 can design a simple instrument. It grows alongside the later
phases.

- [x] Target editor: instrument type, key, range, temperament, timbre sliders, hand-size preset
- [x] Live plots: Z(f) per fingering, tuning deviation in cents per note, harmonicity
- [x] 3D viewport of the instrument; bore cross-section view
- [x] Optimization runner with progress, a convergence plot and cancel/resume
- [x] Manual editing of any parameter, with the acoustics updating live (needs a fast forward model)
- [x] Compare designs side by side; version history of a project
- [x] Audio preview of synthesized notes
- [x] Export dialog: format, segmentation and print settings
- [x] Four-step workflow (Goals, Design, Listen & compare, Print) replacing the nine equal-weight
      panels: the tuning verdict leads the Design screen, a click on a note inspects its fingering
      and Z(f), the instrument strip checks hand spans, optimizer results open a before/after
      review (Apply, Discard or Save as snapshot), and print checks run as settings change

## Phase 6 — Physical validation loop

> **Software side done; the physical work is not.** The tooling below exists and is tested on
> synthetic data only (`resonant.calibration`, `docs/validation-workflow.md`). Nothing has been
> printed or measured yet: a human still has to print the prototype, record the pitches, build
> the impedance rig and fit real profiles. The material numbers shipped are unmeasured placeholders.

- [ ] Reference prototype: print a designed whistle/recorder and measure its pitches against the
      prediction with a tuner/spectrum analyzer *(software ready: `resonant measure pitch`,
      tuner CSV importers, `resonant calibrate report`; the print and the measurements are
      still to do)*
- [ ] Impedance measurement rig (optional, high value): a simple impedance head or multi-microphone
      method, to compare Z(f) directly *(build guide and CSV import done:
      `docs/impedance-rig.md`; the rig is still to be built)*
- [x] Calibration: fit model corrections (effective wall roughness and losses of printed surfaces,
      end-correction fudge factors) to the measurements *(software: JAX-differentiable
      corrections, least-squares fit with priors and identifiability report; verified on
      synthetic data only, not yet on a real print)*
- [x] Material and process database: PLA, PETG, resin; layer heights; observed losses and shrinkage
      *(software: `calibration/data/materials.toml` + user override; values are unmeasured
      placeholders until someone measures them)*
- [x] Publish validation results with each release *(process and template:
      `validation/releases/TEMPLATE.md`; no results to publish yet)*

## Phase 7 — GPU acceleration and higher-fidelity simulation

- [x] Batched TMM on GPU: evaluate thousands of candidate designs × fingerings × frequencies at
      once, for global search and live GUI updates *(`resonant.acoustics.batch`:
      `playing_frequencies_batch`, `impedance_batch_designs`, chunking, device and precision
      options; optional `gpu` extra = `jax[cuda13]`, works on the RTX 5090 / sm_120 here. Batch
      of 8192 designs: ~750 designs/s in float64 (10x one CPU process), ~19000 in float32
      (250x); see `validation/GPU_REPORT.md`. GUI single-design path unchanged on CPU, and its
      impedance sweep is faster on GPU; `RESONANT_PLATFORM=cpu|gpu` forces a platform)*
- [x] Population-based optimizers running fully on GPU *(jitted CMA-ES and differential
      evolution with `lax.scan` over blocks of generations, `resonant.optimize.jaxpop`; enabled
      with `extra["cmaes_backend"] = "jax"|"auto"`, `"de"` stage; the default NumPy CMA-ES still
      evaluates its population on the default device; optional float32 exploration stage)*
- [~] Higher-fidelity solvers for places where the 1D model breaks down *(framework only:
      `resonant.hifi.HighFidelitySolver` protocol, a synthetic hi-fi test double, and a small
      2D axisymmetric FDTD of a plain tube validated against the 1D open-pipe resonances to
      ~20 cents; NO 3D FEM/BEM/LBM yet. Plan and licences in `docs/hifi.md`)*
- [x] Multi-fidelity optimization: search with the 1D model, correct with sparse solves, and
      optionally train a learned surrogate model on the results *(MLP residual surrogate +
      `register_term`-compatible corrected pitch term; demonstrated only against the synthetic
      hi-fi (29 -> 2 cents RMS), not against any real 3D solver or measurement)*
- [ ] Time-domain aeroacoustics for jet/edge-tone instruments (long-term research; only
      discussed in `docs/hifi.md`)

**M7 status (honest):** the >= 50x global-search target is met in float32 (measured 340x for
CMA-ES, 250x for batched evaluation, pitch error vs float64 0.0005 cents) but NOT in float64
(8-10x) on this consumer GPU because of its 1/64 FP64 rate. float64 stays the default.

## Phase 8 — Instrument families

Rough order, simplest first. Ticked entries are **presets + modelling** (rule-of-thumb
geometry, chart, targets, project factory, `resonant new <family>`; see `docs/families.md`), not
validated instruments:

- [x] **Cylindrical fipple instruments**: tin whistle, simple recorder *(MVP)*
- [x] Transverse flute (simple system, keyless 6-hole)
- [x] Cylindrical single reed (clarinet / chalumeau): the closed-open pipe, register on odd
  harmonics (uncalibrated reed numbers; approximate mouthpiece volume)
- [x] Conical single reed (saxophone family): a toy, ~7 keyed holes
- [x] Conical double reed (oboe-like): experimental, the hardest to model reliably
- [x] Ethnic and experimental forms: ocarina-like vessel flute (separate Helmholtz model,
  `resonant.acoustics.helmholtz`)
- [ ] Folded bores and novel geometries that only 3D printing makes possible: documented only
  (the 1D model treats a bend as straight length); no `Bend` element, no 3D solver
- [ ] Calibrate and validate any family against measured instruments (Phase 6; calibration tooling exists, no measured instrument yet)

---

## Milestones

| Milestone | Definition of done |
|---|---|
| **M0: Skeleton** | Repo, CI, geometry and target schema, project file round-trip. **Done.** |
| **M1: Forward model** | TMM with tone holes and radiation matches OpenWInD reference cases within tolerance |
| **M2: First design** | CLI: "6-hole whistle in D" → optimized geometry → watertight STL. **Done** (`resonant design whistle --key D --out d.toml --stl d.stl`, ~25 s; all 14 notes within ±1 cent of the forward model, which itself is not yet validated against real instruments) |
| **M3: First print** | A printed whistle plays its full scale within ±10 cents of the design |
| **M4: GUI alpha** | Design, inspect, tweak and export the whistle entirely in the GUI |
| **M5: Timbre** | Timbre sliders produce measurably and audibly different printed instruments |
| **M6: Reeds** | Clarinet-type instrument with a commercial mouthpiece, designed and validated |
| **M7: GPU** | Batched GPU evaluation gives ≥50× speedup over CPU for global search *(met in float32 only; ~10× in float64 on an RTX 5090, see `validation/GPU_REPORT.md`)* |
| **M8: Hi-fi** | 3D solver integrated; multi-fidelity design of conical instruments |

---

## Key risks and open questions

- **Model vs reality gap.** Printed bores are rough and porous, and players vary. Mitigation:
  Phase 6 calibration, conservative tolerances, a post-print tuning workflow (e.g. guidance on
  which holes to enlarge).
- **Defining timbre.** "Timbre" has no single physical quantity. Start with proxies we can defend
  (cutoff frequency, harmonicity, spectral centroid) and check them with listening tests.
- **Non-convex optimization.** Many local minima, especially with cross-fingerings. Mitigation:
  multi-start, global search, good initial guesses from rule-of-thumb designs.
- **Excitation modelling.** Reed and jet physics are nonlinear and depend on the player. Keep the
  design objectives mostly passive (based on impedance), and use the excitation models for
  prediction and preview.
- **Scope creep.** Each instrument family is a research project of its own. Finish the whistle
  end to end before expanding.
- **Licensing.** The project is MIT. Check that reference code and datasets we reuse are
  compatible: Qt via PySide6 is LGPL, which is fine for a dynamically linked dependency; GPL code
  (check OpenWInD's and WWIDesigner's licences before copying anything) can be used for
  benchmarking and validation, but must not be copied into the codebase.
