"""Flat, pure-array representation of an instrument: **the JAX interface**.

The pydantic :class:`~resonant.geometry.instrument.Instrument` is convenient for files and UIs
but cannot be traced by JAX. The forward acoustic model, the optimizer and any batched / GPU
code consume an :class:`InstrumentParams` instead: a ``NamedTuple`` of ``jax.Array`` leaves (a
pytree), plus a small hashable :class:`InstrumentSpec` carrying everything that is *not* a
continuous number (names, kinds, fingering patterns). The spec is safe to pass as a static
argument to ``jax.jit``.

Shapes use ``S`` = number of bore frusta, ``H`` = number of tone holes, ``N`` = number of
notes in the fingering chart. All values are SI (m, rad). All arrays are ``float64``.

Bore
    The bore is a chain of ``S`` contiguous conical frusta. Frustum ``i`` spans
    ``bore_x[i] .. bore_x[i+1]`` with radius going linearly from ``bore_r0[i]`` to
    ``bore_r1[i]``. ``bore_x[0] == 0`` (excitation plane) and ``bore_x[-1]`` is the bore length;
    ``bore_x`` is strictly increasing. ``bore_r1[i] != bore_r0[i+1]`` encodes a step. Frustum
    boundaries do **not** generally coincide with hole positions: the acoustic model must split
    frusta at ``hole_x`` itself (use :func:`bore_radius_at` to get the radius there).

Holes
    Sorted by ``hole_x`` (excitation end first), in the same order as the columns of
    :func:`fingering_matrix`. Finger holes have ``hole_pad_height == hole_pad_radius == 0``.

Excitation
    ``excitation`` is a ``dict[str, Array]`` of 0-d arrays, one entry per numeric field of the
    excitation model (e.g. for ``Fipple``: ``window_length``, ``window_width``,
    ``windway_height``, ``windway_width``, ``windway_length``, ``labium_angle``,
    ``head_stub_length``). The dict's key set depends on ``spec.excitation_kind``.

Fingerings
    A fingering is a vector of shape ``(H,)`` of open fractions (1 = open, 0 = closed,
    0.5 = half-holed); the whole chart is ``(N, H)`` from :func:`fingering_matrix`.

Batching
    Several designs with the same ``S``, ``H`` and excitation kind can be stacked with
    ``jax.tree.map(lambda *a: jnp.stack(a), p1, p2, ...)`` and processed with ``jax.vmap``.

Round trips
    ``from_params(*to_params(inst))`` returns an equivalent instrument in which: bore segments
    become one ``Cylinder``/``Cone`` per frustum (splines are therefore approximated by
    chords), and every hole gets explicit ``chimney_height`` / ``undercut_diameter`` and the body
    an explicit ``outer_radius``. ``to_params(*from_params(p, spec))`` reproduces ``p`` exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from resonant.geometry.bore import Bore, Cone, Cylinder, Frustum
from resonant.geometry.excitation import EXCITATION_CLASSES
from resonant.geometry.fingering import Fingering, FingeringChart, parse_pattern
from resonant.geometry.holes import ToneHole
from resonant.geometry.instrument import Body, Instrument


class InstrumentParams(NamedTuple):
    """Continuous instrument parameters as a JAX pytree (see module docstring).

    Attributes:
        bore_x: ``(S+1,)`` frustum boundary positions, m; ``bore_x[0] == 0``.
        bore_r0: ``(S,)`` radius at the upstream end of each frustum, m.
        bore_r1: ``(S,)`` radius at the downstream end of each frustum, m.
        hole_x: ``(H,)`` axial positions of hole centres, m.
        hole_radius: ``(H,)`` hole radius at the outer surface, m.
        hole_inner_radius: ``(H,)`` hole radius at the bore (>= ``hole_radius`` with undercut), m.
        hole_chimney: ``(H,)`` resolved chimney heights, m.
        hole_tilt: ``(H,)`` axial tilt of hole axes, rad.
        hole_azimuth: ``(H,)`` angle around the bore axis, rad (geometric only).
        hole_pad_height: ``(H,)`` open pad height for keyed holes, 0 for finger holes, m.
        hole_pad_radius: ``(H,)`` pad radius for keyed holes, 0 for finger holes, m.
        outer_radius: ``()`` body outer radius, m.
        excitation: ``{field_name: ()}`` numeric excitation parameters (SI).
    """

    bore_x: Array
    bore_r0: Array
    bore_r1: Array
    hole_x: Array
    hole_radius: Array
    hole_inner_radius: Array
    hole_chimney: Array
    hole_tilt: Array
    hole_azimuth: Array
    hole_pad_height: Array
    hole_pad_radius: Array
    outer_radius: Array
    excitation: dict[str, Array]

    @property
    def n_segments(self) -> int:
        return int(self.bore_r0.shape[-1])

    @property
    def n_holes(self) -> int:
        return int(self.hole_x.shape[-1])

    @property
    def bore_length(self) -> Array:
        return self.bore_x[..., -1]


@dataclass(frozen=True)
class InstrumentSpec:
    """Static (non-differentiable, hashable) part of an instrument.

    Attributes:
        excitation_kind: ``"fipple" | "air_jet" | "single_reed" | "double_reed"``.
        sounds_at: ``"minima"`` (flutes/whistles: playing frequencies near input impedance
            minima) or ``"maxima"`` (reeds: near maxima).
        hole_names: name of each hole (``""`` if unnamed), length ``H``.
        hole_kinds: ``"finger"`` or ``"keyed"`` per hole, length ``H``.
        note_names: fingering-chart note names, length ``N``.
        patterns: fingering pattern strings, length ``N``.
        resonances: sounding resonance / register (1 = fundamental) per note, length ``N``.
        name, family: instrument labels.
        wall_thickness, head_length, foot_extension: body fields not in the params, m.
        follow_bore: ``Body.follow_bore`` (the outer radius at a hole is then
            ``max(outer_radius, bore radius + wall_thickness)``).
    """

    excitation_kind: str
    sounds_at: Literal["minima", "maxima"]
    hole_names: tuple[str, ...]
    hole_kinds: tuple[str, ...]
    note_names: tuple[str, ...]
    patterns: tuple[str, ...]
    resonances: tuple[int, ...]
    name: str = "instrument"
    family: str = "whistle"
    wall_thickness: float = 3e-3
    head_length: float = 30e-3
    foot_extension: float = 0.0
    follow_bore: bool = False

    @property
    def n_holes(self) -> int:
        return len(self.hole_kinds)

    @property
    def n_notes(self) -> int:
        return len(self.note_names)


def _arr(x: object) -> Array:
    return jnp.asarray(np.asarray(x, dtype=np.float64))


def frusta_to_arrays(frusta: list[Frustum]) -> tuple[Array, Array, Array]:
    """``(bore_x, bore_r0, bore_r1)`` from a contiguous list of frusta."""
    xs = [frusta[0].x0] + [f.x1 for f in frusta]
    return _arr(xs), _arr([f.r0 for f in frusta]), _arr([f.r1 for f in frusta])


def to_params(
    instrument: Instrument,
    *,
    max_segment_length: float | None = None,
    spline_resolution: int = 16,
) -> tuple[InstrumentParams, InstrumentSpec]:
    """Convert an :class:`Instrument` into ``(InstrumentParams, InstrumentSpec)``.

    Args:
        instrument: the instrument.
        max_segment_length: optional maximum frustum length, m (see :meth:`Bore.to_frusta`).
        spline_resolution: frusta per spline segment.
    """
    frusta = instrument.bore.to_frusta(
        max_length=max_segment_length, spline_resolution=spline_resolution
    )
    bore_x, bore_r0, bore_r1 = frusta_to_arrays(frusta)
    holes = instrument.holes
    exc = instrument.excitation
    params = InstrumentParams(
        bore_x=bore_x,
        bore_r0=bore_r0,
        bore_r1=bore_r1,
        hole_x=_arr([h.position for h in holes]),
        hole_radius=_arr([h.radius for h in holes]),
        hole_inner_radius=_arr([h.inner_radius for h in holes]),
        hole_chimney=_arr(instrument.chimney_heights()),
        hole_tilt=_arr([h.tilt for h in holes]),
        hole_azimuth=_arr([h.azimuth for h in holes]),
        hole_pad_height=_arr([h.pad_height or 0.0 for h in holes]),
        hole_pad_radius=_arr(
            [
                0.0 if h.kind == "finger" else (h.pad_diameter or 1.2 * h.diameter) / 2.0
                for h in holes
            ]
        ),
        outer_radius=_arr(instrument.outer_radius()),
        excitation={k: _arr(v) for k, v in exc.numeric_fields().items()},
    )
    chart = instrument.fingerings.fingerings
    spec = InstrumentSpec(
        excitation_kind=exc.kind,
        sounds_at=exc.sounds_at,
        hole_names=tuple(h.name or "" for h in holes),
        hole_kinds=tuple(h.kind for h in holes),
        note_names=tuple(f.note for f in chart),
        patterns=tuple(f.pattern for f in chart),
        resonances=tuple(f.resonance for f in chart),
        name=instrument.name,
        family=instrument.family,
        wall_thickness=instrument.body.wall_thickness,
        head_length=instrument.body.head_length,
        foot_extension=instrument.body.foot_extension,
        follow_bore=instrument.body.follow_bore,
    )
    return params, spec


def from_params(params: InstrumentParams, spec: InstrumentSpec) -> Instrument:
    """Rebuild a pydantic :class:`Instrument` from flat params (not traceable; uses NumPy)."""
    bx = np.asarray(params.bore_x, dtype=float)
    r0 = np.asarray(params.bore_r0, dtype=float)
    r1 = np.asarray(params.bore_r1, dtype=float)
    segments: list[Cylinder | Cone] = []
    for i in range(len(r0)):
        length = float(bx[i + 1] - bx[i])
        if r0[i] == r1[i]:
            segments.append(Cylinder(length=length, radius=float(r0[i])))
        else:
            segments.append(Cone(length=length, r_in=float(r0[i]), r_out=float(r1[i])))
    holes = []
    for j, kind in enumerate(spec.hole_kinds):
        rad = float(params.hole_radius[j])
        inner = float(params.hole_inner_radius[j])
        keyed = kind == "keyed"
        holes.append(
            ToneHole(
                name=spec.hole_names[j] or None,
                position=float(params.hole_x[j]),
                diameter=2.0 * rad,
                chimney_height=float(params.hole_chimney[j]),
                undercut_diameter=2.0 * inner,
                tilt=float(params.hole_tilt[j]),
                azimuth=float(params.hole_azimuth[j]),
                kind="keyed" if keyed else "finger",
                pad_height=float(params.hole_pad_height[j]) if keyed else None,
                pad_diameter=2.0 * float(params.hole_pad_radius[j]) if keyed else None,
            )
        )
    exc_cls = EXCITATION_CLASSES[spec.excitation_kind]
    excitation = exc_cls(**{k: float(v) for k, v in params.excitation.items()})
    chart = FingeringChart(
        fingerings=[
            Fingering(note=n, pattern=p, resonance=r)
            for n, p, r in zip(spec.note_names, spec.patterns, spec.resonances, strict=True)
        ]
    )
    return Instrument(
        name=spec.name,
        family=spec.family,
        bore=Bore(segments=list(segments)),
        holes=holes,
        excitation=excitation,
        fingerings=chart,
        body=Body(
            outer_radius=float(params.outer_radius),
            wall_thickness=spec.wall_thickness,
            head_length=spec.head_length,
            foot_extension=spec.foot_extension,
            follow_bore=spec.follow_bore,
        ),
    )


def fingering_matrix(instrument_or_spec: Instrument | InstrumentSpec) -> Array:
    """Open fractions for every note of the chart, shape ``(N, H)``, float64."""
    if isinstance(instrument_or_spec, Instrument):
        patterns = [f.pattern for f in instrument_or_spec.fingerings.fingerings]
        n_holes = instrument_or_spec.n_holes
    else:
        patterns = list(instrument_or_spec.patterns)
        n_holes = instrument_or_spec.n_holes
    rows = [parse_pattern(p) for p in patterns]
    return _arr(np.asarray(rows, dtype=np.float64).reshape(len(rows), n_holes))


def bore_radius_at(params: InstrumentParams, x: ArrayLike) -> Array:
    """Bore radius at axial position(s) ``x`` (m), JAX-traceable and differentiable.

    Linear interpolation within the frustum containing ``x``; at a frustum boundary the
    downstream frustum is used. ``x`` outside ``[0, length]`` is clamped to the end frusta
    (extrapolated linearly). Works for a single (unbatched) ``params``; use ``jax.vmap`` for
    batches.
    """
    xa = jnp.asarray(x)
    n = params.bore_r0.shape[0]
    idx = jnp.clip(jnp.searchsorted(params.bore_x, xa, side="right") - 1, 0, n - 1)
    x0 = params.bore_x[idx]
    x1 = params.bore_x[idx + 1]
    t = (xa - x0) / (x1 - x0)
    return params.bore_r0[idx] + t * (params.bore_r1[idx] - params.bore_r0[idx])
