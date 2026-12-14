"""Single-reed excitation: nonlinear reed coupled to a bore through its reflection function.

Model (Schumacher 1981; McIntyre, Schumacher & Woodhouse 1983; Chaigne & Kergomard 2016):

* Bore: ``p = p_in + p_out``, ``Zc U = p_in - p_out`` at the mouthpiece, with
  ``p_out[n] = r[0] p_in[n] + h[n]``, ``h[n] = sum_{k>=1} r[k] p_in[n-k]`` (history).
* Reed opening (``Delta = p_m - p`` is the pressure across the reed, ``p_m`` mouth pressure):
  quasi-static ``h_r = max(0, H0 - Delta / K)`` or dynamic, where the reed displacement ``y``
  (towards closing) obeys ``y'' + 2 zeta w_r y' + w_r^2 y = w_r^2 Delta / K`` and
  ``h_r = max(0, H0 - y)``; ``K`` is the stiffness per unit area, ``H0`` the rest opening
  (beating/closure through the ``max``).
* Flow (Bernoulli): ``U = w h_r sqrt(2 |Delta| / rho) sign(Delta)``.
* Matching ``U`` with the bore, ``U = (b p - 2 h) / (a Zc)`` with ``a = 1 + r[0]``,
  ``b = 1 - r[0]``, gives a scalar equation that is solved in closed form (a quadratic in
  ``sqrt|Delta|``), so no Newton iteration is needed.

The mouthpiece volume (``mouthpiece_volume``) and the flow displaced by the reed motion are
neglected; the reed and the bore do not interact through anything but ``p`` and ``U``.
The output is the mouthpiece pressure ``p`` with its DC component removed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from resonant.synth.reflection import ReflectionFunction

__all__ = ["ReedParams", "simulate_reed"]


@dataclass(frozen=True)
class ReedParams:
    """Reed parameters (SI). Defaults are clarinet-like."""

    tip_opening: float = 1.0e-3  # H0, m
    width: float = 13.0e-3  # w, m
    stiffness: float = 8.0e6  # K, Pa/m
    frequency: float = 2500.0  # reed resonance, Hz
    damping: float = 0.4  # zeta
    dynamic: bool = True  # False -> quasi-static reed

    @property
    def closing_pressure(self) -> float:
        return self.stiffness * self.tip_opening


def simulate_reed(
    refl: ReflectionFunction,
    reed: ReedParams,
    blowing_pressure: float,
    duration: float,
    *,
    rho: float = 1.2,
    attack: float = 0.02,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Simulate the mouthpiece pressure of a reed instrument, shape ``(round(duration * fs),)``.

    ``blowing_pressure`` (Pa) is ramped linearly over ``attack`` seconds; a tiny noise seeds the
    oscillation.
    """
    fs = refl.sample_rate
    n = round(duration * fs)
    r = refl.r
    r0 = float(r[0])
    rk = r[1:][::-1].copy()  # reversed so that dot(rk, window) is the convolution
    klen = rk.shape[0]
    a = 1.0 + r0
    b = 1.0 - r0
    zc = refl.zc
    g = b / (a * zc)
    kflow = reed.width * np.sqrt(2.0 / rho)
    dt = 1.0 / fs
    wr = 2.0 * np.pi * reed.frequency
    zeta = reed.damping
    rng = np.random.default_rng(seed)
    noise = 1e-4 * blowing_pressure * rng.standard_normal(n)
    ramp = np.minimum(np.arange(n) * dt / max(attack, dt), 1.0) * blowing_pressure + noise

    pin = np.zeros(n + klen)  # pin[klen + i] = p_in[i]
    out = np.zeros(n)
    y = 0.0
    v = 0.0
    delta_prev = 0.0
    k_stiff = reed.stiffness
    h0 = reed.tip_opening
    for i in range(n):
        pm = ramp[i]
        if reed.dynamic:
            # semi-implicit Euler for the reed oscillator, driven by the previous Delta
            acc = wr * wr * (delta_prev / k_stiff - y) - 2.0 * zeta * wr * v
            v += dt * acc
            y += dt * v
            hr = h0 - y
        else:
            hr = h0 - delta_prev / k_stiff
        if hr < 0.0:
            hr = 0.0
        hist = float(np.dot(rk, pin[i : i + klen]))
        q = g * pm - 2.0 * hist / (a * zc)
        aq = abs(q)
        kk = kflow * hr
        if aq > 0.0:
            s = 2.0 * aq / (kk + np.sqrt(kk * kk + 4.0 * g * aq))
            delta = s * s if q > 0.0 else -s * s
        else:
            delta = 0.0
        p = pm - delta
        pin[klen + i] = (p - hist) / a
        out[i] = p
        delta_prev = delta
    return out - float(np.mean(out[n // 2 :])) if n else out
