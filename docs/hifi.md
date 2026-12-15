# Higher-fidelity simulation and multi-fidelity design (Phase 7)

The 1D transfer-matrix model (TMM) is fast and differentiable but is a plane-wave model with
lumped corrections. It breaks down for tone-hole interactions at close spacing, large holes
relative to the bore, bends and crooks, and the mouthpiece / fipple. This note says what exists
in the code today and how real 3D solvers would plug in.

## What exists (`resonant.hifi`)

| piece | what it is |
|---|---|
| `HighFidelitySolver` | `typing.Protocol`: `impedance(instrument, fingering, freqs, air)` and `resonance_frequencies(instrument, fingerings, air)`. Any real solver (FEM, BEM, LBM, a subprocess calling a binary) implements these two methods. |
| `SyntheticHiFi` | Test double: the 1D model plus a deliberate, known extra hole-interaction end correction (spacing-dependent chimney lengthening, tens of cents). Cheap, so tests and demos can run the whole multi-fidelity loop. |
| `design_features` | JAX-pure features per (design, fingering): log pitch, open fraction, termination-hole position / radius ratio / chimney, spacings to neighbouring open holes, open-area ratio, register. |
| `ResidualSurrogate` | Small tanh MLP (default 2 x 32) in JAX + optax, trained on the cents residual `1200 log2(f_hifi / f_1d)`. `fit`, `predict` (differentiable), `rmse`, `save`/`load` (`.npz`). No new dependencies. |
| `collect_training_data`, `sample_designs` | Run the solver on perturbed neighbours of a design, form residuals and features. |
| `MultiFidelityCorrection` | `train`, `update` (active learning: refit with new solves), `corrected_playing_frequencies`, `in_domain` (trust-region check), `term()` / `register(name)` (an optimizer term, see below). |
| `tube_response`, `tube_resonances` (`resonant.hifi.fdtd`) | 2D axisymmetric FDTD of a plain, flanged, closed-open tube. Validated against the 1D model in `tests/test_hifi.py` (marked slow). |

### Workflow

```python
from resonant.hifi import SyntheticHiFi, collect_training_data, MultiFidelityCorrection
from resonant.optimize import OptimizerSettings, optimize

solver = SyntheticHiFi()  # replace by a real solver
r1 = optimize(project, OptimizerSettings())  # 1. search with the 1D model
data = collect_training_data(solver, r1.instrument, n_designs=50)  # 2. few hi-fi solves
corr = MultiFidelityCorrection.train(data)  # 3. learn the residual
corr.register("mf_pitch")  # 4. corrected pitch term
r2 = optimize(
    project, OptimizerSettings(weights={"pitch": 0.0, "mf_pitch": 1.0}), instrument=r1.instrument
)  # 5. re-optimise on the corrected model
# 6. re-solve r2 with the hi-fi solver, corr = corr.update(...), repeat if needed
```

`mf_pitch` replaces the built-in `pitch` term (set `pitch` weight to 0) because it computes the
same loss on the *corrected* frequencies. The surrogate is only trustworthy near the sampled
designs; `corr.in_domain(features)` flags extrapolation. In the unit test (synthetic perturbation
of tens of cents) the 1D optimum has a 29 cents RMS error in the "hi-fi" world and the
multi-fidelity optimum 2 cents; the surrogate's held-out RMSE is about 3 cents against a 44 cents
RMS residual. A second correction round did not improve further in a trial (the optimizer left
the sampled region), so keep a trust region in real use.

Caveat: this only shows the machinery works against a perturbation *the features can express*. A
real 3D solver's residual will contain effects the 9 features cannot see, and noise; the
surrogate then limits the error to what the features explain. Extend `design_features` as real
data arrive.

## Plan for real 3D solvers

Aim: input impedance `Z(f)` at the excitation plane (and radiated field) of the full 3D air
column from the CAD mesh (`resonant.cad`), for a handful of fingerings per design.

Candidate open-source tools (licences checked on GitHub / project pages at the time of writing;
re-verify before adopting a dependency, and note that a GPL/AGPL tool is fine as an external
subprocess but not as a linked library of this MIT package):

| tool | method | licence | notes |
|---|---|---|---|
| FEniCSx (dolfinx) | FEM (Helmholtz, frequency domain) | LGPL-3.0 | Python API, PETSc; complex Helmholtz with impedance / radiation BCs; the most flexible; heavy install (conda or docker). |
| scikit-fem | FEM | BSD-3-Clause | Pure Python/NumPy/SciPy, easy to ship; adequate for modest 3D meshes with sparse direct solvers; our first choice for a pip-installable solver. |
| bempp-cl | BEM (Helmholtz) | MIT | Boundary-only meshes (the CAD surface mesh already exists); radiation into free space is exact, no PML. Dense / FMM cost grows with frequency. |
| NGSolve / Netgen | FEM with PML, high order | LGPL-2.1 | Strong for acoustics with perfectly matched layers; own mesher. |
| MFEM (PyMFEM) | FEM | BSD-3-Clause | C++ library with Python wrapper; GPU support. |
| k-Wave (MATLAB) / k-wave-python | pseudospectral time domain | LGPL-3.0 | Time-domain linear acoustics, GPU; k-wave-python wraps C++/CUDA binaries. Grid-based so thin walls and curved tube walls need fine grids. |
| Gmsh | mesher | GPL-2.0-or-later (with linking exception) | Use as an external tool for volume meshing the CAD export. |
| OpenWInD (Inria) | 1D/3D-ish wind instrument acoustics | check licence | Already used as a 1D cross-check in `validation/`; its 1D model is the reference we compare to. |
| Palabos / lattice-Boltzmann codes | LBM | AGPL-3.0 (Palabos; check) | Only as an external subprocess; relevant for flow and aeroacoustics. |

Suggested staging:

1. **Frequency-domain FEM/BEM of the passive air column.** Mesh the bore plus holes with a
   spherical (or PML) radiation region, solve Helmholtz at 50-200 frequencies per fingering,
   extract `Z_in` from the flux at the excitation plane, and find resonances from its peaks.
   Implement as a `HighFidelitySolver` (a `Fem3DSolver` class using scikit-fem or dolfinx). Cost
   target: minutes per fingering; run only on 20-50 designs per project.
2. **Validate** the solver on a plain tube first (the FDTD seed in `resonant.hifi.fdtd`, and the
   analytic flanged-pipe end correction), then on a single hole and on the measured instruments
   of Phase 6 (`docs/validation-workflow.md`), before trusting it as "truth".
3. **Train the surrogate** (`collect_training_data`) and run the multi-fidelity loop above.
   Residual features worth adding with real data: hole spacing and height ratios for all open
   holes, bend radius, mouthpiece geometry parameters, thermal-viscous boundary-layer width.
4. **Other geometry** that the 1D model treats as straight: bends / crooks and folded bores (3D
   printing makes them easy; the 1D model has no `Bend` element), and large keyed pads.

Visco-thermal losses in 3D need either a boundary-layer impedance condition on the walls
(cheap, standard) or a full linearised Navier-Stokes solve (accurate, expensive); start with the
boundary-layer impedance condition.

## Time-domain aeroacoustics (long-term research)

Jet-edge instruments (flute, whistle, recorder) and reeds are driven by a nonlinear, flow-
induced source; the 1D excitation models in `resonant.synth` are lumped. Directions, in
increasing cost: (a) compressible LBM / DNS of the jet and labium in 2D (Palabos or a Taichi/JAX
implementation, which would also run on the GPU); (b) 2D/3D large-eddy simulation coupled to a
linear acoustic domain; (c) identification of reduced jet-drive models (delay, amplification,
saturation) from those simulations to improve the 1D `window` model that currently limits
fipple tuning accuracy. None of this is implemented; the FDTD seed solves only the linear wave
equation in a lossless plain tube.

## FDTD seed notes

`resonant.hifi.fdtd`: staggered pressure/velocity leapfrog on a cylindrical `(z, r)` grid,
1 mm cells, solid body around the tube so the open end is flanged, quadratic sponge layers at
the outer boundaries, lossless. For a 300 mm x 8 mm closed-open tube the first four resonances
come out +20, +10, +9 and +8 cents from the 1D model with flanged radiation (grid dispersion
and imperfect sponge absorption; the first resonance is the least accurate, as the open-end
correction is the largest fraction of it). The run takes about a second on the GPU. The
domain must be large (0.2 m of air beyond the end): with a 0.12 m margin spurious cavity modes
split the peaks.
