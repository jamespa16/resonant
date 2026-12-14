"""Analytic reference impedance: a lossy cylinder with an unflanged open end.

Used for tests and as the fallback when the full forward model is unavailable.

``Z_in = Zc (Z_L + Zc tanh(Gamma L)) / (Zc + Z_L tanh(Gamma L))`` with the time convention
``exp(+j omega t)``, propagation constant ``Gamma = alpha + j omega / c`` and the unflanged
open-end load ``Z_L = Zc ((k a)^2 / 4 + j k 0.6 a)`` (Levine & Schwinger, low-frequency form;
the imaginary part is the familiar end correction ``0.6 a``). The wall loss is the boundary-layer
approximation ``alpha = 3e-5 sqrt(f) / a`` Np/m (Benade 1968), scaled by ``loss_scale``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

#: Impedance callable: frequencies in Hz, shape ``(F,)`` -> complex impedance ``(F,)``, Pa s/m^3.
ImpedanceFn = Callable[[NDArray[np.float64]], NDArray[np.complex128]]

__all__ = ["ImpedanceFn", "cylinder_impedance_fn"]


def cylinder_impedance_fn(
    length: float,
    radius: float,
    *,
    c: float = 343.0,
    rho: float = 1.204,
    loss_scale: float = 1.0,
    end_correction: bool = True,
) -> ImpedanceFn:
    """Impedance of a cylinder (geometric ``length`` and ``radius``, m), open at the far end."""
    zc = rho * c / (np.pi * radius**2)

    def fn(freqs: NDArray[np.float64]) -> NDArray[np.complex128]:
        f = np.asarray(freqs, dtype=np.float64)
        k = 2.0 * np.pi * f / c
        alpha = loss_scale * 3.0e-5 * np.sqrt(f) / radius
        gamma = alpha + 1j * k
        if end_correction:
            zl = zc * ((k * radius) ** 2 / 4.0 + 1j * k * 0.6 * radius)
        else:
            zl = np.zeros_like(k, dtype=np.complex128)
        t = np.tanh(gamma * length)
        z = zc * (zl + zc * t) / (zc + zl * t)
        return np.asarray(z, dtype=np.complex128)

    return fn
