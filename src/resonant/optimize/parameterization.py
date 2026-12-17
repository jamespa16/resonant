"""Map an unconstrained vector ``theta`` to :class:`~resonant.geometry.InstrumentParams`.

The optimizer works on an unconstrained real vector ``theta``. Every bound-type constraint is
built into the map, so any ``theta`` decodes to a valid instrument:

Parameter names (used by ``OptimizerSettings.frozen`` and in reports)
    ``hole:<name>.position``  axial position of the hole centre. Holes stay ordered and inside
        the bore *by construction*: the free holes between two anchors (the head margin, a
        frozen hole, or the foot margin ``L - m_end``) are placed by normalised positive gaps,
        ``x_i = A + (B - A) * cumsum(g)_i / (sum(g) + 1)`` with ``g = softplus(theta)``.
    ``hole:<name>.diameter``  ``d_min + (d_max(x) - d_min) * sigmoid(theta)`` with ``d_min`` the
        ergonomic minimum and ``d_max(x) = min(ergonomic max, local bore diameter)`` (keyed
        holes: bore diameter only).
    ``hole:<name>.chimney``  extra chimney height on top of the wall-derived height
        ``(outer_radius - r_bore(x)) / cos(tilt)``, bounded with a sigmoid. Only free when
        ``settings.optimize_chimneys``. Chimneys are always *recomputed* from the current bore
        and outer radius, so they follow bore changes.
    ``bore.length``  total bore length, ``sigmoid``-bounded to ``[0.7, 1.3] x`` the initial
        length (raised if needed so the foot stays beyond frozen holes). All bore nodes scale
        with ``L / L0``.
    ``bore.radius[k]``  radius *offset* at control point ``k`` (``K`` control points spread
        uniformly over the bore), ``tanh``-bounded to ``± bore_radius_range * r_min``. Offsets
        are linearly interpolated onto the original bore profile, so the initial bore (steps,
        cones, splines discretised into frusta) is reproduced exactly at ``theta0``.
    ``excitation.<field>``  numeric excitation fields, multiplicatively bounded to
        ``x0 * exp(±0.4)``. Only free when ``settings.optimize_excitation``.
    ``bore.flare.*``  bell flare at the foot, only when ``settings.bore_flare``: the radius
        gains ``growth * u**shape`` with ``u = (x - (L - length)) / length`` clipped to
        ``[0, 1]``, on top of the control-point profile. ``bore.flare.length`` is a
        ``sigmoid``-bounded fraction ``[0.03, flare_max_length]`` of ``L``;
        ``bore.flare.growth`` is ``tanh``-bounded to ``[-g_neg, flare_max_growth * r_foot]``
        (0 at ``theta0``: no flare; ``g_neg`` is at most the radius-offset bound and adds
        nothing once the worst-case offset leaves the foot narrower than ``r_min / 2``, so the
        flare never takes the foot below that or below what the offsets alone give);
        ``bore.flare.shape`` is ``sigmoid``-bounded to ``[1.5, 6]`` (1 would be a cone,
        larger is a sharper bell). The tail of the base profile is subdivided into
        :data:`FLARE_NODES` frusta, denser towards the foot, so the flare is resolved.
        The body follows the bell (``Body.follow_bore``): the automatic outer radius is sized
        on the bore without the flare, and around a wider bore the outer surface (and with
        it the chimneys of holes there) is at ``bore radius + wall_thickness``.

Fipple voicing (``settings.voice_fipple``, default on; fipple heads except vessel flutes)
    The head is designed with the bore, inside the rules of :mod:`resonant.geometry.voicing`:

    * ``excitation.window_length`` ``W`` is free, bounded as above (``x0 * exp(±0.4)``);
    * ``excitation.window_width`` is a fraction of the bore diameter at the window,
      ``sigmoid``-bounded to ``WINDOW_TO_BORE`` (so it follows bore changes);
      ``windway_width`` keeps its initial ratio to it;
    * ``excitation.windway_height`` is ``W / q`` with ``q`` ``sigmoid``-bounded to
      ``WINDOW_TO_FLUE``.

    Bounds are widened to include the initial design, so ``theta0`` still decodes to it.
    ``windway_width``, ``windway_length`` and ``labium_angle`` are not free (they do not enter
    the acoustic model); ``head_stub_length`` follows ``optimize_excitation``. Freezing one of
    the three keeps its initial physical value.

Unnamed holes are called ``H1, H2, ...``. Freezing patterns use :func:`fnmatch.fnmatch`, and a
pattern also matches every name it is a dotted / indexed prefix of, so ``"hole:L1"`` freezes all
of L1, ``"bore.radius"`` all radius offsets and ``"hole:*.diameter"`` every diameter. Frozen
quantities keep their initial *physical* value (not just their ``theta`` value), e.g. a frozen
hole position stays put even when the bore length changes.

Usage::

    par = Parameterization(instrument, targets, settings)
    theta0 = par.theta0                      # numpy (n_free,)
    params = par.from_theta(theta0)          # InstrumentParams, jit/grad-able in theta
    inst = par.instrument(theta0)            # pydantic Instrument
    theta = par.to_theta(other_instrument)   # inverse (same hole count / excitation kind)

``Parameterization.layout`` is hashable and ``Parameterization.data`` is a pytree of arrays: the
pure function :func:`decode` ``(theta, data, layout)`` is what the objective jit-compiles, so a
compiled objective is reused for any design with the same layout.
"""

from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass
from fnmatch import fnmatch
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray

from resonant.geometry.bore import Bore, Cone, Cylinder
from resonant.geometry.flat import InstrumentParams, InstrumentSpec, from_params, to_params
from resonant.geometry.instrument import Instrument
from resonant.geometry.voicing import WINDOW_TO_BORE, WINDOW_TO_FLUE
from resonant.optimize.settings import OptimizerSettings
from resonant.targets import Ergonomics, TargetSpec
from resonant.units import mm

__all__ = [
    "FLARE_NODES",
    "Layout",
    "Parameterization",
    "decode",
    "decode_physical",
    "hole_label",
    "name_matches",
]

_EXC_LOG_RANGE = 0.4
#: Fipple fields that are free / fixed under the voicing map (see the module docstring).
_VOICED_FREE = ("window_length", "window_width", "windway_height")
_VOICED_FIXED = ("windway_width", "windway_length", "labium_angle")
_EPS = 1e-9
#: Extra base-profile nodes over the longest possible flare (denser towards the foot).
FLARE_NODES = 24
_FLARE_MIN_LENGTH = 0.03  # fraction of the bore length
_FLARE_SHAPE = (1.5, 6.0)
_FLARE_LENGTH0 = 0.12  # flare length / shape decoded at theta0 (growth 0: no flare)
_FLARE_SHAPE0 = 3.0
_SMOOTH_MAX_T = 2e-5  # m, temperature of the smooth max used for the automatic outer radius


def hole_label(spec: InstrumentSpec, j: int) -> str:
    """Name used for hole ``j`` in parameter names (``H{j+1}`` if unnamed)."""
    return spec.hole_names[j] or f"H{j + 1}"


def name_matches(name: str, pattern: str) -> bool:
    """Whether a freeze ``pattern`` covers the parameter ``name`` (see module docstring)."""
    prefixes = [name[:i] for i, ch in enumerate(name) if ch in ".["]
    return any(fnmatch(p, pattern) for p in (name, *prefixes))


def _softplus_inv(y: NDArray[np.float64]) -> NDArray[np.float64]:
    y = np.maximum(y, 1e-12)
    return np.where(y > 30.0, y, np.log(np.expm1(np.minimum(y, 30.0))))


def _logit(p: NDArray[np.float64] | float) -> NDArray[np.float64]:
    q = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.asarray(np.log(q / (1.0 - q)))


@dataclass(frozen=True)
class Layout:
    """Static (hashable) structure of a parameterization.

    Attributes:
        spec: instrument spec of the decoded params.
        names: names of all entries of the full ``z`` vector.
        free: indices into ``z`` of the optimised entries (``theta``).
        n_holes, n_control: hole and bore control-point counts.
        groups: per position group ``(lower anchor, upper anchor, member holes)``; an anchor is
            ``-1`` (head margin), ``-2`` (foot margin) or a frozen hole index.
        frozen_position, frozen_diameter: per-hole flags (physical values kept).
        exc_keys: excitation field names (order of ``params.excitation``).
        auto_outer: outer radius follows ``smooth-max bore radius + wall`` (else fixed); the
            decoded instrument then gets this value as an explicit ``body.outer_radius``.
        voiced: the fipple head is parameterised by the voicing rules (module docstring).
        voice_free: with ``voiced``, whether ``(window_width, windway_height)`` are free.
        flare: the bore has a bell flare at the foot (``bore.flare.*`` after the excitation).
    """

    spec: InstrumentSpec
    names: tuple[str, ...]
    free: tuple[int, ...]
    n_holes: int
    n_control: int
    groups: tuple[tuple[int, int, tuple[int, ...]], ...]
    frozen_position: tuple[bool, ...]
    frozen_diameter: tuple[bool, ...]
    exc_keys: tuple[str, ...]
    auto_outer: bool
    voiced: bool = False
    voice_free: tuple[bool, bool] = (False, False)
    flare: bool = False

    # z-vector offsets
    @property
    def i_pos(self) -> int:
        return 0

    @property
    def i_diam(self) -> int:
        return self.n_holes

    @property
    def i_chim(self) -> int:
        return 2 * self.n_holes

    @property
    def i_len(self) -> int:
        return 3 * self.n_holes

    @property
    def i_rad(self) -> int:
        return 3 * self.n_holes + 1

    @property
    def i_exc(self) -> int:
        return 3 * self.n_holes + 1 + self.n_control

    @property
    def i_flare(self) -> int:
        """Offset of ``bore.flare.(length, growth, shape)`` (only with ``flare``)."""
        return self.i_exc + len(self.exc_keys)

    @property
    def free_names(self) -> tuple[str, ...]:
        return tuple(self.names[i] for i in self.free)


def _interp_matrix(xq: NDArray[np.float64], xc: NDArray[np.float64]) -> NDArray[np.float64]:
    """Matrix ``W`` with ``W @ v == np.interp(xq, xc, v)`` (linear, clamped)."""
    w = np.zeros((len(xq), len(xc)))
    for i, x in enumerate(xq):
        k = int(np.clip(np.searchsorted(xc, x, side="right") - 1, 0, len(xc) - 2))
        t = float(np.clip((x - xc[k]) / (xc[k + 1] - xc[k]), 0.0, 1.0))
        w[i, k] += 1.0 - t
        w[i, k + 1] += t
    return w


def decode_physical(theta: Array, data: dict[str, Any], layout: Layout) -> dict[str, Any]:
    """``theta`` -> physical design values (SI), JAX-traceable.

    Returns a dict with ``length`` (), ``bore_off`` (K,), ``hole_x`` (H,), ``hole_d`` (H,),
    ``chimney_extra`` (H,), ``excitation`` (dict of ()) and, with ``layout.flare``, ``flare``
    (dict of ``length`` (m), ``growth`` (m) and ``shape``).
    """
    lay = layout
    z = jnp.asarray(data["z0"]).at[jnp.asarray(lay.free, dtype=int)].set(theta)
    h = lay.n_holes
    length = data["len_lo"] + (data["len_hi"] - data["len_lo"]) * jax.nn.sigmoid(z[lay.i_len])
    off = data["off_max"] * jnp.tanh(z[lay.i_rad : lay.i_rad + lay.n_control])
    exc = {
        k: data["exc0"][i] * jnp.exp(_EXC_LOG_RANGE * jnp.tanh(z[lay.i_exc + i]))
        for i, k in enumerate(lay.exc_keys)
    }
    if lay.voiced:
        _voice(exc, z, off, data, lay)
    # Hole positions: frozen holes are anchors, free holes fill the gaps between anchors.
    xs: list[Array] = [jnp.asarray(data["x0"][j]) for j in range(h)]
    head = jnp.asarray(data["x_lo"])
    foot = length - data["m_end"]
    for lo, hi, members in lay.groups:
        a = head if lo == -1 else jnp.asarray(data["x0"][lo])
        b = foot if hi == -2 else jnp.asarray(data["x0"][hi])
        g = jax.nn.softplus(jnp.stack([z[lay.i_pos + j] for j in members]))
        frac = jnp.cumsum(g) / (jnp.sum(g) + 1.0)
        for m, j in enumerate(members):
            xs[j] = a + (b - a) * frac[m]
    hole_x = jnp.stack(xs) if h else jnp.zeros((0,))
    zc = z[lay.i_chim : lay.i_chim + h]
    chim = data["chim_lo"] + (data["chim_hi"] - data["chim_lo"]) * jax.nn.sigmoid(zc)
    out = {
        "length": length,
        "bore_off": off,
        "hole_x": hole_x,
        "hole_z_diam": z[lay.i_diam : lay.i_diam + h],
        "chimney_extra": chim,
        "excitation": exc,
    }
    if lay.flare:
        i = lay.i_flare
        f_lo, f_hi = data["flare_f_lo"], data["flare_f_hi"]
        t = jnp.tanh(z[i + 1])
        p_lo, p_hi = _FLARE_SHAPE
        out["flare"] = {
            "length": (f_lo + (f_hi - f_lo) * jax.nn.sigmoid(z[i])) * length,
            "growth": jnp.where(t >= 0.0, data["flare_g_pos"], data["flare_g_neg"]) * t,
            "shape": p_lo + (p_hi - p_lo) * jax.nn.sigmoid(z[i + 2]),
        }
    return out


def _voice(exc: dict[str, Any], z: Array, off: Array, data: dict[str, Any], lay: Layout) -> None:
    """Fipple voicing map (module docstring): window width and flue height, in place."""
    keys = lay.exc_keys
    free_width, free_height = lay.voice_free
    if free_width:
        r_head = data["base_r0"][0] + jnp.asarray(data["w_nodes"])[0] @ off
        s = jax.nn.sigmoid(z[lay.i_exc + keys.index("window_width")])
        frac = data["b_lo"] + (data["b_hi"] - data["b_lo"]) * s
        exc["window_width"] = frac * 2.0 * r_head
        exc["windway_width"] = exc["window_width"] * data["windway_ratio"]
    if free_height:
        s = jax.nn.sigmoid(z[lay.i_exc + keys.index("windway_height")])
        exc["windway_height"] = exc["window_length"] / (
            data["q_lo"] + (data["q_hi"] - data["q_lo"]) * s
        )


def _bore_arrays(
    length: Array, off: Array, data: dict[str, Any], flare: dict[str, Array] | None = None
) -> tuple[Array, Array, Array]:
    scale = length / data["len0"]
    bore_x = jnp.asarray(data["node_x0"]) * scale
    off_nodes = jnp.asarray(data["w_nodes"]) @ off
    if flare is not None:
        off_nodes = off_nodes + flare_offset(bore_x, length, flare)
    r0 = jnp.asarray(data["base_r0"]) + off_nodes[:-1]
    r1 = jnp.asarray(data["base_r1"]) + off_nodes[1:]
    return bore_x, r0, r1


def flare_offset(x: Array, length: Array, flare: dict[str, Array]) -> Array:
    """Radius added by the bell flare at axial positions ``x`` (see the module docstring)."""
    u = jnp.clip((x - (length - flare["length"])) / flare["length"], 0.0, 1.0)
    inside = u > 0.0
    # u**shape with a safe base: the gradient w.r.t. ``shape`` is finite where u == 0
    return flare["growth"] * jnp.where(inside, jnp.where(inside, u, 1.0) ** flare["shape"], 0.0)


def _radius_at(bore_x: Array, r0: Array, r1: Array, x: Array) -> Array:
    n = r0.shape[0]
    idx = jnp.clip(jnp.searchsorted(bore_x, x, side="right") - 1, 0, n - 1)
    t = (x - bore_x[idx]) / (bore_x[idx + 1] - bore_x[idx])
    return r0[idx] + t * (r1[idx] - r0[idx])


def assemble(
    phys: dict[str, Any], data: dict[str, Any], layout: Layout, *, hole_d: Array | None = None
) -> InstrumentParams:
    """Physical values -> :class:`InstrumentParams` (JAX-traceable).

    ``hole_d`` overrides the diameters (else decoded from ``phys["hole_z_diam"]``), which is how
    the sensitivity analysis differentiates w.r.t. diameters in physical units.
    """
    lay = layout
    flare = phys.get("flare")
    bore_x, r0, r1 = _bore_arrays(phys["length"], phys["bore_off"], data, flare)
    x = phys["hole_x"]
    rb = _radius_at(bore_x, r0, r1, x) if lay.n_holes else jnp.zeros((0,))
    if hole_d is None:
        hole_d = hole_diameters(phys, data, layout, rb)
    rad = 0.5 * hole_d
    if lay.auto_outer:
        # smooth max (exact when all radii tie, e.g. a cylinder) keeps gradients continuous
        bx, b0, b1 = bore_x, r0, r1
        if flare is not None:  # the body is sized without the bell, which it follows
            bx, b0, b1 = _bore_arrays(phys["length"], phys["bore_off"], data)
        r_all = jnp.concatenate([b0, b1])
        w = jnp.ones_like(r_all)
        if lay.spec.follow_bore and lay.n_holes:
            # as Instrument.outer_radius(): only the bore up to the last hole counts
            xl = x[-1]
            r_all = jnp.concatenate([r_all, _radius_at(bx, b0, b1, xl)[None]])
            w = jnp.concatenate([bx[:-1] <= xl, bx[1:] <= xl, jnp.ones(1, bool)]).astype(
                r_all.dtype
            )
        t = _SMOOTH_MAX_T
        smax = t * jax.nn.logsumexp(r_all / t, b=w) - t * jnp.log(jnp.sum(w))
        outer = smax + lay.spec.wall_thickness
    else:
        outer = jnp.asarray(data["outer0"])
    outer_h = jnp.maximum(outer, rb + lay.spec.wall_thickness) if lay.spec.follow_bore else outer
    chim = (outer_h - rb) / jnp.cos(jnp.asarray(data["tilt"])) + phys["chimney_extra"]
    return InstrumentParams(
        bore_x=bore_x,
        bore_r0=r0,
        bore_r1=r1,
        hole_x=x,
        hole_radius=rad,
        hole_inner_radius=rad * jnp.asarray(data["inner_ratio"]),
        hole_chimney=chim,
        hole_tilt=jnp.asarray(data["tilt"]),
        hole_azimuth=jnp.asarray(data["azimuth"]),
        hole_pad_height=jnp.asarray(data["pad_height"]),
        hole_pad_radius=rad * jnp.asarray(data["pad_ratio"]),
        outer_radius=outer,
        excitation=dict(phys["excitation"]),
    )


def hole_diameters(
    phys: dict[str, Any], data: dict[str, Any], layout: Layout, bore_r_at_holes: Array
) -> Array:
    """Bounded hole diameters from ``phys["hole_z_diam"]`` and the local bore radius."""
    if layout.n_holes == 0:
        return jnp.zeros((0,))
    d_lo = jnp.asarray(data["d_lo"])
    d_hi = jnp.minimum(jnp.asarray(data["d_hi_ergo"]), 2.0 * bore_r_at_holes)
    d_hi = jnp.maximum(d_hi, d_lo * 1.01)
    d = d_lo + (d_hi - d_lo) * jax.nn.sigmoid(phys["hole_z_diam"])
    return jnp.where(jnp.asarray(layout.frozen_diameter), jnp.asarray(data["d0"]), d)


def decode(theta: Array, data: dict[str, Any], layout: Layout) -> InstrumentParams:
    """``theta`` -> :class:`InstrumentParams` (pure, jit/grad/vmap-able)."""
    return assemble(decode_physical(theta, data, layout), data, layout)


class Parameterization:
    """Unconstrained parameterization of an instrument (see module docstring).

    Args:
        instrument: initial design; defines the base bore profile, hole count and kinds.
        targets: supplies the ergonomic hole-diameter bounds (defaults when ``None``).
        settings: ``frozen`` patterns, ``optimize_chimneys``, ``optimize_excitation``,
            ``bore_control_points``, ``bore_radius_range``.
    """

    def __init__(
        self,
        instrument: Instrument,
        targets: TargetSpec | None = None,
        settings: OptimizerSettings | None = None,
    ) -> None:
        settings = settings or OptimizerSettings()
        ergo = targets.ergonomics if targets is not None else Ergonomics()
        self.initial = instrument
        params0, spec = to_params(instrument)
        if settings.bore_flare:
            spec = dataclasses.replace(spec, follow_bore=True)
        self.params0 = params0
        h = spec.n_holes
        k = max(2, int(settings.bore_control_points))
        labels = [hole_label(spec, j) for j in range(h)]
        names: list[str] = [f"hole:{n}.position" for n in labels]
        names += [f"hole:{n}.diameter" for n in labels]
        names += [f"hole:{n}.chimney" for n in labels]
        names += ["bore.length"]
        names += [f"bore.radius[{i}]" for i in range(k)]
        exc_keys = tuple(params0.excitation.keys())
        names += [f"excitation.{key}" for key in exc_keys]
        flare = bool(settings.bore_flare)
        if flare:
            names += ["bore.flare.length", "bore.flare.growth", "bore.flare.shape"]

        def frozen(name: str) -> bool:
            return any(name_matches(name, p) for p in settings.frozen)

        voiced = (
            settings.voice_fipple and spec.excitation_kind == "fipple" and spec.family != "ocarina"
        )

        def enabled(name: str) -> bool:
            if name.endswith(".chimney"):
                return settings.optimize_chimneys
            if voiced and name.startswith("excitation."):
                field = name.removeprefix("excitation.")
                if field in _VOICED_FREE:
                    return True
                if field in _VOICED_FIXED:
                    return False
            if name.startswith("excitation."):
                return settings.optimize_excitation
            return True

        free = tuple(i for i, n in enumerate(names) if enabled(n) and not frozen(n))
        free_names = {names[i] for i in free}
        voice_free = (
            voiced and "excitation.window_width" in free_names,
            voiced and "excitation.windway_height" in free_names,
        )
        frozen_pos = tuple(frozen(names[j]) for j in range(h))
        frozen_diam = tuple(frozen(names[h + j]) for j in range(h))

        # ---- static data -------------------------------------------------------------------
        x0 = np.asarray(params0.hole_x, dtype=float)
        len0 = float(params0.bore_x[-1])
        r_all = np.concatenate([np.asarray(params0.bore_r0), np.asarray(params0.bore_r1)])
        r_min, r_max = float(r_all.min()), float(r_all.max())
        d0 = 2.0 * np.asarray(params0.hole_radius, dtype=float)
        ergo_max = ergo.resolved().max_hole_diameter
        d_lo = np.full(h, min(ergo.min_hole_diameter, float(d0.min()) if h else 1.0) * 0.999)
        d_hi_ergo = np.array(
            [ergo_max if kind == "finger" else 10.0 for kind in spec.hole_kinds], dtype=float
        )
        d_hi_ergo = np.maximum(d_hi_ergo, d0 * 1.001) if h else d_hi_ergo
        x_lo = min(0.15 * len0, 0.7 * float(x0[0])) if h else 0.0
        m_end = min(0.5 * (len0 - float(x0[-1])), max(float(d0.max()), mm(4.0))) if h else 0.0
        len_lo, len_hi = 0.7 * len0, 1.3 * len0
        if h and any(frozen_pos):
            last = max(float(x0[j]) for j in range(h) if frozen_pos[j])
            len_lo = max(len_lo, last + m_end + mm(1.0))
            len_hi = max(len_hi, len_lo + mm(10.0))
        # Bore: subdivide the original frusta at the control fractions.
        bx = np.asarray(params0.bore_x, dtype=float)
        br0 = np.asarray(params0.bore_r0, dtype=float)
        br1 = np.asarray(params0.bore_r1, dtype=float)
        ctrl = np.linspace(0.0, len0, k)
        flare_f_hi = float(settings.extra.get("flare_max_length", 0.3))
        if flare and not _FLARE_MIN_LENGTH < flare_f_hi < 1.0:
            raise ValueError(f"flare_max_length must be in ({_FLARE_MIN_LENGTH}, 1)")
        # extra nodes over the flare region, spaced quadratically (denser towards the foot)
        v = np.linspace(0.0, 1.0, FLARE_NODES + 1)[1:-1]
        flare_cuts = len0 * (1.0 - flare_f_hi * v**2) if flare else np.zeros(0)
        cut_x = np.unique(np.concatenate([ctrl, flare_cuts]))
        nodes_x = [bx[0]]
        nr0: list[float] = []
        nr1: list[float] = []
        for i in range(len(br0)):
            cuts = [c for c in cut_x if bx[i] + 1e-9 < c < bx[i + 1] - 1e-9]
            pts = [bx[i], *cuts, bx[i + 1]]
            for a, b in itertools.pairwise(pts):
                ta = (a - bx[i]) / (bx[i + 1] - bx[i])
                tb = (b - bx[i]) / (bx[i + 1] - bx[i])
                nr0.append(br0[i] + ta * (br1[i] - br0[i]))
                nr1.append(br0[i] + tb * (br1[i] - br0[i]))
                nodes_x.append(b)
        node_x0 = np.asarray(nodes_x)
        w_nodes = _interp_matrix(node_x0, ctrl)
        chim_wall = (
            _np_wall(float(params0.outer_radius), _np_radius(bx, br0, br1, x0), spec)
            / np.cos(np.asarray(params0.hole_tilt))
            if h
            else np.zeros(0)
        )
        extra0 = np.asarray(params0.hole_chimney, dtype=float) - chim_wall
        chim_lo = np.maximum(extra0 - mm(1.0), -0.8 * chim_wall)
        chim_hi = extra0 + mm(3.0)
        rad0 = np.asarray(params0.hole_radius, dtype=float)
        data: dict[str, Any] = {
            "x0": x0,
            "d0": d0,
            "len0": len0,
            "len_lo": len_lo,
            "len_hi": len_hi,
            "x_lo": x_lo,
            "m_end": m_end,
            "off_max": float(settings.bore_radius_range) * r_min,
            "node_x0": node_x0,
            "w_nodes": w_nodes,
            "base_r0": np.asarray(nr0),
            "base_r1": np.asarray(nr1),
            "d_lo": d_lo,
            "d_hi_ergo": d_hi_ergo,
            "chim_lo": chim_lo,
            "chim_hi": chim_hi,
            "tilt": np.asarray(params0.hole_tilt, dtype=float),
            "azimuth": np.asarray(params0.hole_azimuth, dtype=float),
            "pad_height": np.asarray(params0.hole_pad_height, dtype=float),
            "inner_ratio": np.asarray(params0.hole_inner_radius) / np.maximum(rad0, _EPS),
            "pad_ratio": np.asarray(params0.hole_pad_radius) / np.maximum(rad0, _EPS),
            "outer0": float(params0.outer_radius),
            "exc0": np.asarray([float(v) for v in params0.excitation.values()]),
            **_voicing_bounds(params0, voiced),
            **_flare_bounds(params0, settings, flare_f_hi, r_min, flare),
            "ctrl_x0": ctrl,
            "r_max0": r_max,
            "z0": np.zeros(len(names)),
        }
        # Position groups between anchors.
        groups: list[tuple[int, int, tuple[int, ...]]] = []
        lo_anchor = -1
        members: list[int] = []
        for j in range(h):
            if frozen_pos[j]:
                if members:
                    groups.append((lo_anchor, j, tuple(members)))
                lo_anchor = j
                members = []
            else:
                members.append(j)
        if members:
            groups.append((lo_anchor, -2, tuple(members)))
        self.layout = Layout(
            spec=spec,
            names=tuple(names),
            free=free,
            n_holes=h,
            n_control=k,
            groups=tuple(groups),
            frozen_position=frozen_pos,
            frozen_diameter=frozen_diam,
            exc_keys=exc_keys,
            auto_outer=instrument.body.outer_radius is None,
            voiced=voiced,
            voice_free=voice_free,
            flare=flare,
        )
        self._np = data
        data["z0"] = self._z_from(instrument, use_base=True)
        self.data: dict[str, Any] = {
            key: (jnp.asarray(v) if isinstance(v, np.ndarray | float) else v)
            for key, v in data.items()
        }

    # ------------------------------------------------------------------ properties
    @property
    def spec(self) -> InstrumentSpec:
        return self.layout.spec

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the free parameters (entries of ``theta``)."""
        return self.layout.free_names

    @property
    def size(self) -> int:
        return len(self.layout.free)

    @property
    def theta0(self) -> NDArray[np.float64]:
        """``theta`` of the initial design (decodes to it exactly, up to rounding)."""
        return np.asarray(self._np["z0"])[list(self.layout.free)].astype(float)

    # ------------------------------------------------------------------ maps
    def from_theta(self, theta: Array | NDArray[np.float64]) -> InstrumentParams:
        """Decode ``theta`` into :class:`InstrumentParams` (traceable)."""
        return decode(jnp.asarray(theta), self.data, self.layout)

    def physical(self, theta: Array | NDArray[np.float64]) -> dict[str, Any]:
        """Decoded physical values (see :func:`decode_physical`) plus ``hole_d``."""
        phys = decode_physical(jnp.asarray(theta), self.data, self.layout)
        p = assemble(phys, self.data, self.layout)
        phys["hole_d"] = 2.0 * p.hole_radius
        return phys

    def instrument(
        self, theta: Array | NDArray[np.float64], *, keep_auto: bool = True
    ) -> Instrument:
        """Decode ``theta`` into a pydantic :class:`Instrument`.

        With ``keep_auto`` chimney heights and undercuts stay automatic (``None``) where they
        were automatic in the initial design and chimneys were not optimised (the body outer
        radius is always written explicitly so the wall-derived chimneys match).
        """
        params = self.from_theta(theta)
        inst = from_params(params, self.spec)
        inst = _merge_cylinders(inst)
        if not keep_auto:
            return inst
        init = self.initial
        free_chim = any(self.layout.names[i].endswith(".chimney") for i in self.layout.free)
        holes = []
        for h_new, h_old in zip(inst.holes, init.holes, strict=True):
            upd: dict[str, Any] = {}
            if h_old.chimney_height is None and not free_chim:
                upd["chimney_height"] = None
            if h_old.undercut_diameter is None:
                upd["undercut_diameter"] = None
            if h_old.kind == "finger":
                upd["pad_height"] = None
                upd["pad_diameter"] = None
            holes.append(h_new.model_copy(update=upd))
        # an explicit outer radius keeps the chimneys consistent with the optimised design
        body = init.body.model_copy(
            update={
                "outer_radius": float(params.outer_radius),
                "follow_bore": self.spec.follow_bore,
            }
        )
        excitation = init.excitation.model_copy(
            update={k: float(v) for k, v in params.excitation.items()}
        )
        return Instrument(
            name=init.name,
            family=init.family,
            bore=inst.bore,
            holes=holes,
            excitation=excitation,
            fingerings=init.fingerings,
            body=body,
        )

    def to_theta(self, instrument: Instrument) -> NDArray[np.float64]:
        """Inverse map: ``theta`` of ``instrument`` (same hole count and excitation kind).

        Values outside the bounds are clipped. The bore is projected onto the control-point
        offsets (exact for the initial design); the bell flare, if any, decodes to none.
        """
        return self._z_from(instrument, use_base=False)[list(self.layout.free)]

    def _z_from(self, instrument: Instrument, *, use_base: bool) -> NDArray[np.float64]:
        lay = self.layout
        d = self._np
        h = lay.n_holes
        if instrument.n_holes != h:
            raise ValueError(f"instrument has {instrument.n_holes} holes, expected {h}")
        params, _ = to_params(instrument)
        z = np.zeros(len(lay.names))
        length = float(params.bore_x[-1])
        frac = (length - d["len_lo"]) / (d["len_hi"] - d["len_lo"])
        z[lay.i_len] = float(_logit(frac))
        if not use_base:
            # radius offsets at the (scaled) control points relative to the base profile
            scale = length / d["len0"]
            ctrl = d["ctrl_x0"] * scale
            r_new = _np_radius(
                np.asarray(params.bore_x),
                np.asarray(params.bore_r0),
                np.asarray(params.bore_r1),
                np.clip(ctrl, 0.0, length),
            )
            base = _np_radius(
                d["node_x0"], d["base_r0"], d["base_r1"], np.clip(d["ctrl_x0"], 0, d["len0"])
            )
            ratio = np.clip((r_new - base) / d["off_max"], -1 + 1e-12, 1 - 1e-12)
            z[lay.i_rad : lay.i_rad + lay.n_control] = np.arctanh(ratio)
        x = np.asarray(params.hole_x, dtype=float)
        foot = length - d["m_end"]
        for lo, hi, members in lay.groups:
            a = d["x_lo"] if lo == -1 else d["x0"][lo]
            b = foot if hi == -2 else d["x0"][hi]
            f = np.clip((x[list(members)] - a) / (b - a), 1e-6, 1 - 1e-6)
            f = np.maximum.accumulate(f)
            gaps = np.diff(np.concatenate([[0.0], f, [1.0]]))
            gaps = np.maximum(gaps, 1e-6)
            g = gaps[:-1] / gaps[-1]
            for m, j in enumerate(members):
                z[lay.i_pos + j] = float(_softplus_inv(np.asarray(g[m])))
        if h:
            rb = _np_radius(
                np.asarray(params.bore_x),
                np.asarray(params.bore_r0),
                np.asarray(params.bore_r1),
                x,
            )
            dd = 2.0 * np.asarray(params.hole_radius)
            d_hi = np.maximum(np.minimum(d["d_hi_ergo"], 2.0 * rb), d["d_lo"] * 1.01)
            z[lay.i_diam : lay.i_diam + h] = _logit((dd - d["d_lo"]) / (d_hi - d["d_lo"]))
            wall = _np_wall(float(params.outer_radius), rb, lay.spec) / np.cos(
                np.asarray(params.hole_tilt)
            )
            extra = np.asarray(params.hole_chimney) - wall
            z[lay.i_chim : lay.i_chim + h] = _logit(
                (extra - d["chim_lo"]) / (d["chim_hi"] - d["chim_lo"])
            )
        exc = np.asarray([float(params.excitation[k]) for k in lay.exc_keys])
        if len(exc):
            ok = (d["exc0"] > 0.0) & (exc > 0.0)
            safe = np.where(ok, exc, 1.0) / np.where(ok, d["exc0"], 1.0)
            ratio = np.clip(np.log(safe) / _EXC_LOG_RANGE, -1 + 1e-12, 1 - 1e-12)
            z[lay.i_exc : lay.i_exc + len(exc)] = np.arctanh(ratio)
        if lay.voiced:
            e = {k: float(v) for k, v in params.excitation.items()}
            if lay.voice_free[0]:
                frac = e["window_width"] / (2.0 * float(params.bore_r0[0]))
                i = lay.i_exc + lay.exc_keys.index("window_width")
                z[i] = float(_logit((frac - d["b_lo"]) / (d["b_hi"] - d["b_lo"])))
            if lay.voice_free[1]:
                q = e["window_length"] / e["windway_height"]
                i = lay.i_exc + lay.exc_keys.index("windway_height")
                z[i] = float(_logit((q - d["q_lo"]) / (d["q_hi"] - d["q_lo"])))
        if lay.flare:
            # no flare (growth 0); a flare already in ``instrument`` is not projected back
            i = lay.i_flare
            f = (_FLARE_LENGTH0 - d["flare_f_lo"]) / (d["flare_f_hi"] - d["flare_f_lo"])
            z[i] = float(_logit(f))
            p_lo, p_hi = _FLARE_SHAPE
            z[i + 2] = float(_logit((_FLARE_SHAPE0 - p_lo) / (p_hi - p_lo)))
        return z


def _voicing_bounds(params0: InstrumentParams, voiced: bool) -> dict[str, float]:
    """Data of the fipple voicing map: rule bounds widened to include the initial design."""
    if not voiced:
        return {}
    e = {k: float(v) for k, v in params0.excitation.items()}
    frac0 = e["window_width"] / (2.0 * float(params0.bore_r0[0]))
    q0 = e["window_length"] / e["windway_height"]
    b_lo, _, b_hi = WINDOW_TO_BORE
    q_lo, _, q_hi = WINDOW_TO_FLUE
    return {
        "b_lo": min(b_lo, frac0 * 0.999),
        "b_hi": max(b_hi, frac0 * 1.001),
        "q_lo": min(q_lo, q0 * 0.999),
        "q_hi": max(q_hi, q0 * 1.001),
        "windway_ratio": e["windway_width"] / e["window_width"],
    }


def _flare_bounds(
    params0: InstrumentParams,
    settings: OptimizerSettings,
    f_hi: float,
    r_min: float,
    flare: bool,
) -> dict[str, float]:
    """Data of the flare map (module docstring)."""
    if not flare:
        return {}
    r_foot = float(params0.bore_r1[-1])
    g_max = float(settings.extra.get("flare_max_growth", 0.5))
    if g_max <= 0.0:
        raise ValueError("flare_max_growth must be positive")
    # The foot is also moved by the radius offsets (down to -range * r_min), so the contraction
    # only gets what is left above a floor of half the narrowest bore radius (never negative).
    # (Offsets alone can pass that floor when the range exceeds 0.5; then the flare adds nothing.)
    range_r = float(settings.bore_radius_range) * r_min
    g_neg = max(0.0, min(range_r, r_foot - range_r - 0.5 * r_min))
    return {
        "flare_f_lo": _FLARE_MIN_LENGTH,
        "flare_f_hi": f_hi,
        "flare_g_pos": g_max * r_foot,
        "flare_g_neg": g_neg,
    }


def _np_wall(outer: float, rb: NDArray[np.float64], spec: InstrumentSpec) -> NDArray[np.float64]:
    """Wall thickness at bore radii ``rb`` (the body may follow a wider bore)."""
    rb = np.asarray(rb, dtype=float)
    if spec.follow_bore:
        return np.maximum(outer, rb + spec.wall_thickness) - rb
    return outer - rb


def _np_radius(
    bx: NDArray[np.float64], r0: NDArray[np.float64], r1: NDArray[np.float64], x: Any
) -> NDArray[np.float64]:
    xa = np.asarray(x, dtype=float)
    n = len(r0)
    idx = np.clip(np.searchsorted(bx, xa, side="right") - 1, 0, n - 1)
    t = (xa - bx[idx]) / (bx[idx + 1] - bx[idx])
    return np.asarray(r0[idx] + t * (r1[idx] - r0[idx]))


def _merge_cylinders(inst: Instrument, tol: float = 1e-9) -> Instrument:
    """Merge consecutive collinear frusta (e.g. an unchanged cylinder split at control points)."""
    segs: list[tuple[float, float, float]] = []  # (length, r_in, r_out)
    for s in inst.bore.segments:
        assert isinstance(s, Cylinder | Cone)
        seg = (s.length, s.r_in, s.r_out)
        if segs:
            pl, pa, pb = segs[-1]
            slope_p = (pb - pa) / pl
            slope_n = (seg[2] - seg[1]) / seg[0]
            if abs(pb - seg[1]) < tol and abs(slope_p - slope_n) < 1e-9:
                segs[-1] = (pl + seg[0], pa, seg[2])
                continue
        segs.append(seg)
    new: list[Cylinder | Cone] = []
    for length, a, b in segs:
        if abs(a - b) < tol:
            new.append(Cylinder(length=length, radius=0.5 * (a + b)))
        else:
            new.append(Cone(length=length, r_in=a, r_out=b))
    return inst.model_copy(update={"bore": Bore(segments=list(new))})
