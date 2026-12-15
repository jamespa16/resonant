"""2D axisymmetric linear-acoustics FDTD of a plain tube (no side holes): a validation seed.

Staggered-grid pressure / velocity scheme (Yee-type, leapfrog in time) in cylindrical
coordinates ``(z, r)`` for the lossless linear wave equation::

    rho dv_z/dt = -dp/dz,   rho dv_r/dt = -dp/dr,
    dp/dt = -rho c^2 (dv_z/dz + (1/r) d(r v_r)/dr)

The tube (rigid walls; the surrounding body is solid, so the open end is *flanged* by the
plane ``z = L``) is closed at ``z = 0`` and open at ``z = L``. It radiates into a half-space of
air that ends in quadratic sponge layers (so the radiation end correction emerges from the
physics instead of from a formula). A pressure pulse at the closed end excites the tube; the
spectrum of the pressure recorded there has its peaks at the input-impedance maxima
``Re``-peaks of the closed-open pipe, directly comparable with
:func:`resonant.acoustics.input_impedance` for a hole-free bore (see the test).

This is deliberately small (about 90 k cells, ~140 k steps, ``lax.scan``; it runs
on the GPU when available). Accuracy is limited by the 1 mm default grid, the staircase-free
cylinder-aligned geometry (good) and the sponge (imperfect absorption, small frequency bias).
It is the seed for the 3D solvers discussed in ``docs/hifi.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray

from resonant.physics.air import AirProperties, air_properties

__all__ = ["TubeFDTDResult", "tube_resonances", "tube_response"]


@dataclass(frozen=True)
class TubeFDTDResult:
    """Pressure time series at the closed end and its spectrum."""

    dt: float
    pressure: NDArray[np.float64]
    freqs: NDArray[np.float64]
    spectrum: NDArray[np.float64]


def tube_response(
    length: float,
    radius: float,
    *,
    air: AirProperties | None = None,
    dx: float = 1e-3,
    duration: float = 0.2,
    outer: float = 0.2,
    sponge: int = 40,
    cfl: float = 0.5,
) -> TubeFDTDResult:
    """Simulate a closed-open tube of ``length`` and ``radius`` (m); see the module docstring.

    Args:
        dx: grid step (the tube radius should be at least ~6 cells).
        duration: simulated time, s (frequency resolution ``1 / duration``).
        outer: extent of the radiation region beyond the tube end and beyond its wall, m.
        sponge: sponge layer thickness in cells.
        cfl: ``c dt / dx`` (stable below ``1/sqrt(2)`` in 2D).
    """
    air = air or air_properties()
    c = float(air.c)
    rho = float(air.rho)
    dt = cfl * dx / c
    lc = round(length / dx)
    jw = round(radius / dx)  # wall sits on the face between cells jw-1 and jw
    nz = lc + round(outer / dx)
    nr = jw + round(outer / dx)
    steps = int(duration / dt)
    # sponge profile (0 in the interior, ramping to ~0.3 / dt... at the outer boundaries)
    iz = np.arange(nz)
    jr = np.arange(nr)
    sz = np.clip((iz - (nz - sponge)) / sponge, 0.0, 1.0) ** 2
    sr = np.clip((jr - (nr - sponge)) / sponge, 0.0, 1.0) ** 2
    sig = 0.15 * np.maximum(sz[:, None], sr[None, :]) / dt * 0.2
    damp_p = jnp.asarray(1.0 / (1.0 + sig * dt))
    rc = (np.arange(nr) + 0.5) * dx
    rf = np.arange(nr + 1) * dx
    # wall mask for v_r on faces (nz, nr+1): the tube wall at face jw for z cells < lc
    vr_mask = np.ones((nz, nr + 1))
    vr_mask[:, 0] = 0.0
    vr_mask[:, nr] = 0.0
    vr_mask[:lc, jw:] = 0.0  # solid body around the tube (flange at z = L)
    vz_mask = np.ones((nz + 1, nr))
    vz_mask[0, :] = 0.0
    vz_mask[nz, :] = 0.0
    vz_mask[: lc + 1, jw:] = 0.0
    vr_mask_j, vz_mask_j = jnp.asarray(vr_mask), jnp.asarray(vz_mask)
    rc_j, rf_j = jnp.asarray(rc), jnp.asarray(rf)
    # damp v similarly in the sponge
    damp_vz = jnp.asarray(1.0 / (1.0 + np.pad(sig, ((0, 1), (0, 0)), mode="edge") * dt))
    damp_vr = jnp.asarray(1.0 / (1.0 + np.pad(sig, ((0, 0), (0, 1)), mode="edge") * dt))
    t0 = 40.0 * dt
    w = 12.0 * dt
    t = np.arange(steps) * dt
    src = jnp.asarray(-(t - t0) / w * np.exp(-(((t - t0) / w) ** 2) / 2.0))  # derivative of Gauss
    k_v = dt / (rho * dx)
    k_p = rho * c * c * dt

    def step(
        carry: tuple[Array, Array, Array], s: Array
    ) -> tuple[tuple[Array, Array, Array], Array]:
        p, vz, vr = carry
        vz = vz.at[1:-1, :].add(-k_v * (p[1:, :] - p[:-1, :]))
        vr = vr.at[:, 1:-1].add(-k_v * (p[:, 1:] - p[:, :-1]))
        vz = vz * vz_mask_j * damp_vz
        vr = vr * vr_mask_j * damp_vr
        div = (vz[1:, :] - vz[:-1, :]) / dx + (
            rf_j[None, 1:] * vr[:, 1:] - rf_j[None, :-1] * vr[:, :-1]
        ) / (rc_j[None, :] * dx)
        p = (p - k_p * div) * damp_p
        p = p.at[0, 0].add(s)
        return (p, vz, vr), p[0, 0]

    @jax.jit
    def run(src: Array) -> Array:
        init = (jnp.zeros((nz, nr)), jnp.zeros((nz + 1, nr)), jnp.zeros((nz, nr + 1)))
        _, rec = jax.lax.scan(step, init, src)
        return rec

    rec = np.asarray(run(src), dtype=float)
    n = 1 << int(np.ceil(np.log2(len(rec) * 4)))
    spec = np.abs(np.fft.rfft(rec * np.hanning(len(rec)), n))  # Hann: no sinc side lobes
    freqs = np.fft.rfftfreq(n, dt)
    return TubeFDTDResult(dt, rec, freqs, spec)


def tube_resonances(
    result: TubeFDTDResult, fmin: float = 100.0, fmax: float = 4000.0, n_max: int = 4
) -> NDArray[np.float64]:
    """Frequencies of the first ``n_max`` spectral peaks in ``[fmin, fmax]`` (parabolic fit)."""
    f, s = result.freqs, result.spectrum
    sel = (f >= fmin) & (f <= fmax)
    idx = np.flatnonzero(sel)
    out: list[float] = []
    for i in idx[1:-1]:
        if s[i] > s[i - 1] and s[i] >= s[i + 1] and s[i] > 0.02 * s[idx].max():
            y0, y1, y2 = np.log(s[i - 1 : i + 2] + 1e-300)
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            out.append(float(f[i] + off * (f[1] - f[0])))
            if len(out) == n_max:
                break
    return np.asarray(out)
