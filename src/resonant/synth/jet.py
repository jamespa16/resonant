"""Air-jet excitation for flutes, whistles and recorders.

Model (Coltman 1976; Verge et al. 1994; Fabre, Hirschberg & Wijnands 1996; Fabre et al. 2012):

* Jet velocity ``U_j = sqrt(2 p_blow / rho)``; convection speed ``c_ph = 0.4 U_j``; delay
  ``tau = W / (0.4 U_j)`` where ``W`` is the flue-exit-to-labium distance (window length).
* The acoustic transverse velocity in the window, ``v = U / S_w`` (``U`` the pipe flow, ``S_w``
  the window area), perturbs the jet at the flue exit. The perturbation is convected and
  amplified (Rayleigh instability, ``exp(alpha W)``, ``alpha = 0.3 / h`` capped at a gain of
  ``exp(4)``): ``eta(t) = h G v(t - tau) / U_j`` at the labium.
* The jet splits on the labium; the resulting drive is a pressure source
  ``p_j = (rho U_j^2 / 2) tanh(eta / h)`` (hyperbolic-tangent deflection), in series with a
  small window radiation resistance ``R_w = rho w_ref^2 / (2 pi c)`` (baffled piston, ``w_ref``
  at 1 kHz).
* Bore: ``p = p_in + p_out`` with ``p_out = r * p_in`` as in :mod:`resonant.synth.reed`, and
  ``p_j - R_w U = p`` at the excitation plane. Solved for ``p_in`` in closed form.

The sign of the feedback and the amplification are set so that the pipe sounds near an impedance
minimum; at higher blowing pressure the delay ``tau`` shrinks and the second register takes over.
The window inertance ``M = rho L_eff / S_w`` (the flue/window end correction, from the same
opening model as :func:`resonant.acoustics.excitation_impedance`) is a series mass in the
excitation loop, ``p_j = p + R_w U + M dU/dt`` (trapezoidal discretisation). Without it the
pipe sounds roughly 150 cents sharp for a whistle, because the real acoustic length of the
window is missing. Jet turbulence noise is not modelled. The output
is the pipe flow ``U`` (DC removed), which is proportional to the sound radiated from an open
end up to a differentiation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from resonant.synth.reflection import ReflectionFunction

__all__ = ["JetParams", "simulate_jet"]


@dataclass(frozen=True)
class JetParams:
    """Jet geometry (SI)."""

    window_length: float = 5.0e-3  # W: flue exit to labium, m
    flue_height: float = 1.2e-3  # h: jet thickness, m
    window_area: float = 4.0e-5  # S_w, m^2
    feedback_sign: float = -1.0
    inertance: float = 0.0  # M: window/mouth inertance rho L_eff / S_w, kg/m^4 (0 = ignore)


def simulate_jet(
    refl: ReflectionFunction,
    jet: JetParams,
    blowing_pressure: float,
    duration: float,
    *,
    rho: float = 1.2,
    c: float = 343.0,
    attack: float = 0.02,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Simulate the pipe flow of a jet-driven pipe, shape ``(round(duration * fs),)``."""
    fs = refl.sample_rate
    n = round(duration * fs)
    r = refl.r
    r0 = float(r[0])
    rk = r[1:][::-1].copy()
    klen = rk.shape[0]
    a = 1.0 + r0
    b = 1.0 - r0
    zc = refl.zc
    rw = rho * (2.0 * np.pi * 1000.0) ** 2 / (2.0 * np.pi * c)
    uj_full = float(np.sqrt(2.0 * blowing_pressure / rho))
    h = jet.flue_height
    gain = float(np.exp(min(0.3 * jet.window_length / h, 4.0)))
    rng = np.random.default_rng(seed)
    noise = 1e-3 * rng.standard_normal(n)
    dt = 1.0 / fs

    pin = np.zeros(n + klen)
    flow = np.zeros(n)
    m_in = jet.inertance
    reff = rw + 2.0 * m_in * fs
    denom = a + reff * b / zc
    u_prev = 0.0
    du_prev = 0.0
    for i in range(n):
        env = min(i * dt / max(attack, dt), 1.0)
        uj = max(uj_full * env, 1e-3)
        tau = jet.window_length / (0.4 * uj)
        d = tau * fs
        j = i - int(np.floor(d))
        frac = d - np.floor(d)
        v = ((1.0 - frac) * flow[j] + frac * flow[j - 1]) / jet.window_area if j >= 1 else 0.0
        eta = jet.feedback_sign * h * gain * v / uj + noise[i] * h
        pj = 0.5 * rho * uj * uj * np.tanh(eta / h)
        hist = float(np.dot(rk, pin[i : i + klen]))
        p_in = (pj - hist * (1.0 - reff / zc) + m_in * (2.0 * fs * u_prev + du_prev)) / denom
        pin[klen + i] = p_in
        flow[i] = (b * p_in - hist) / zc
        du_prev = 2.0 * fs * (flow[i] - u_prev) - du_prev
        u_prev = float(flow[i])
    return flow - float(np.mean(flow[n // 2 :])) if n else flow
