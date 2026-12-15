# Resonant

Resonant is a CAD tool for woodwind instruments that works backwards from sound to shape: give it
musical goals (key, range, tuning, timbre, ergonomics) and it searches for a bore, tone holes and
mouthpiece geometry that meet them, then exports a printable model. See [ROADMAP.md](ROADMAP.md).

Status: **M0 skeleton** — data model, targets, project files, CLI. The acoustic model, optimizer,
CAD export and GUI are stubs.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.13 is pinned in `.python-version`
(3.12 also supported).

```sh
uv sync                    # core + dev tools
uv sync --extra cad        # + manifold3d, trimesh, build123d
uv sync --extra gui        # + PySide6, pyqtgraph, pyvista/pyvistaqt
uv sync --extra audio      # + sounddevice (needs the system PortAudio library)
uv sync --extra gpu        # + CUDA 13 JAX (NVIDIA GPU, incl. Blackwell); see validation/GPU_REPORT.md
uv sync --all-extras
```

## Usage

```sh
uv run resonant new whistle --key D -o d_whistle.toml
uv run resonant show d_whistle.toml
```

```python
import resonant  # enables float64 in JAX
from resonant.presets import whistle
from resonant.geometry import to_params, fingering_matrix

inst = whistle("D")  # pydantic model, SI units
params, spec = to_params(inst)  # JAX pytree + static spec
fingerings = fingering_matrix(inst)  # (notes, holes) open fractions
```

## Conventions

* SI units internally (m, s, Pa, K, rad, Hz). Millimetres and degrees only in UI/display.
* `x = 0` is the excitation plane (window / embouchure / mouthpiece joint); `x` grows towards the foot.
* Numerics in JAX with 64-bit floats (set on `import resonant`).
* Project files are TOML or JSON with a `schema_version`; see `resonant.project`.

## Development

```sh
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest -q
```

Licence: MIT. Do not copy code from GPL projects (e.g. OpenWInD, WWIDesigner); use them only as
external comparison references.
