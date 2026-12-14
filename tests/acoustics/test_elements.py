"""Losses, duct matrices and radiation vs analytic results."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import iv

from resonant.acoustics.ducts import cylinder_matrix, frustum_matrix, frustum_matrix_slope
from resonant.acoustics.losses import (
    bessel_ratio_i1_i0,
    keefe_wave_parameters,
    wave_parameters,
    zk_function,
)
from resonant.acoustics.radiation import (
    SILVA_FLANGED,
    SILVA_UNFLANGED,
    hole_radiation_length,
    pad_length_correction,
    radiation_impedance,
    silva_radiation,
)
from resonant.physics import air_properties

AIR = air_properties()


@pytest.mark.parametrize("mag", [0.3, 2.0, 7.0, 11.9, 12.1, 30.0, 300.0])
def test_bessel_ratio_matches_scipy(mag):
    w = mag * np.exp(0.25j * np.pi)
    exact = iv(1, w) / iv(0, w)
    assert abs(complex(bessel_ratio_i1_i0(w)) - exact) < 1e-7 * abs(exact)


def test_zk_matches_keefe_for_large_rv():
    for f in (200.0, 1000.0, 5000.0):
        om = 2 * np.pi * f
        a = wave_parameters(7.5e-3, om, AIR)
        b = keefe_wave_parameters(7.5e-3, om, AIR)
        # Keefe's coefficients are for gamma = 1.4, Pr = 0.71 at 300 K: agree to ~1e-3.
        assert complex(a.k).real == pytest.approx(complex(b.k).real, rel=1e-4)
        assert complex(a.k).imag == pytest.approx(complex(b.k).imag, rel=2e-2)
        assert complex(a.zc) == pytest.approx(complex(b.zc), rel=1e-3)


def test_losses_physical_signs():
    wp = wave_parameters(3e-3, 2 * np.pi * np.array([50.0, 500.0, 5000.0]), AIR)
    k = np.asarray(wp.k)
    assert np.all(k.imag < 0)  # attenuation
    om = 2 * np.pi * np.array([50.0, 500.0, 5000.0])
    assert np.all(k.real > om / float(AIR.c))  # phase velocity below c
    # Small-radius limit of F: F -> 1 - w^2/8 (isothermal, Poiseuille regime).
    w = 0.05 * np.exp(0.25j * np.pi)
    assert complex(zk_function(w)) == pytest.approx(1 - w**2 / 8, abs=1e-6)


def _lossy_line(radius, length, f, zl):
    """Independent NumPy/SciPy lossy line: Zc, Gamma from Zwikker-Kosten with scipy Bessel."""
    om = 2 * np.pi * f
    rho, c, mu = float(AIR.rho), float(AIR.c), float(AIR.mu)
    gam, pr = float(AIR.gamma), float(AIR.prandtl)
    s = np.pi * radius**2
    wv = radius * np.sqrt(1j * om * rho / mu)
    wt = wv * np.sqrt(pr)

    def fz(w):
        return 2 * iv(1, w) / (w * iv(0, w))

    zv = 1j * om * rho / (s * (1 - fz(wv)))
    yt = 1j * om * s / (rho * c**2) * (1 + (gam - 1) * fz(wt))
    g = np.sqrt(zv * yt)
    zc = np.sqrt(zv / yt)
    th = np.tanh(g * length)
    return zc * (zl + zc * th) / (zc + zl * th)


def test_cylinder_matrix_matches_lossy_line():
    f = np.array([80.0, 440.0, 1234.0, 3000.0])
    zl = 1e3 + 2e5j
    a, b, c, d = cylinder_matrix(4e-3, 0.3, 2 * np.pi * f, AIR)
    z = (np.asarray(a) * zl + np.asarray(b)) / (np.asarray(c) * zl + np.asarray(d))
    np.testing.assert_allclose(z, _lossy_line(4e-3, 0.3, f, zl), rtol=1e-8)


@pytest.mark.parametrize("lossy", [False, True])
@pytest.mark.parametrize(("r1", "r2"), [(5e-3, 5e-3), (5e-3, 9e-3), (9e-3, 4e-3)])
def test_frustum_reciprocity(lossy, r1, r2):
    om = 2 * np.pi * np.array([30.0, 700.0, 6000.0])
    a, b, c, d = frustum_matrix(r1, r2, 0.17, om, AIR, lossy=lossy)
    det = np.asarray(a * d - b * c)
    np.testing.assert_allclose(det, 1.0, atol=1e-10)


def test_frustum_reduces_to_cylinder_and_is_smooth():
    om = 2 * np.pi * np.array([300.0, 2000.0])
    cyl = cylinder_matrix(6e-3, 0.2, om, AIR)
    cone = frustum_matrix(6e-3, 6e-3, 0.2, om, AIR)
    for x, y in zip(cyl, cone, strict=True):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-12, atol=1e-12)
    near = frustum_matrix(6e-3, 6e-3 * (1 + 1e-9), 0.2, om, AIR)
    for x, y in zip(cyl, near, strict=True):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-6)

    # Gradients w.r.t. the output radius are finite at r1 == r2 and match finite differences.
    def g(r2):
        _, b, _, d = frustum_matrix(6e-3, r2, 0.2, 2 * np.pi * 700.0, AIR)
        return jnp.abs(b / d)

    gr = float(jax.grad(g)(6e-3))
    h = 1e-9
    fd = (float(g(6e-3 + h)) - float(g(6e-3 - h))) / (2 * h)
    assert np.isfinite(gr)
    assert gr == pytest.approx(fd, rel=1e-5)


def test_zero_length_piece_is_identity():
    a, b, c, d = frustum_matrix_slope(5e-3, 5e-3, 0.03, 0.0, 2 * np.pi * 500.0, AIR)
    assert complex(a) == pytest.approx(1.0)
    assert complex(d) == pytest.approx(1.0)
    assert abs(complex(b)) < 1e-12
    assert abs(complex(c)) < 1e-20


def test_truncated_cone_resonances_analytic():
    """Lossless cone closed at x1, ideally open (p = 0) at x2: tan kL = -k x1."""
    r1, r2, length = 4e-3, 20e-3, 0.5
    x1 = r1 * length / (r2 - r1)
    c0 = float(AIR.c)

    def d_entry(f):
        _, _, _, d = frustum_matrix(r1, r2, length, 2 * np.pi * f, AIR, lossy=False)
        return float(np.real(d))

    def analytic(f):
        k = 2 * np.pi * f / c0
        return np.sin(k * length) + k * x1 * np.cos(k * length)

    grid = np.linspace(50.0, 2500.0, 2000)
    va = np.array([analytic(f) for f in grid])
    roots = [brentq(analytic, grid[i], grid[i + 1]) for i in np.where(np.diff(np.sign(va)))[0]]
    assert len(roots) >= 3
    for f0 in roots[:4]:
        f_tmm = brentq(d_entry, f0 * 0.99, f0 * 1.01)
        assert abs(1200 * np.log2(f_tmm / f0)) < 1e-6
    # Minima of Z_in = B/D: sin kL = 0 -> f = n c / 2L, independent of the taper.
    _, b, _, _ = frustum_matrix(r1, r2, length, 2 * np.pi * c0 / (2 * length), AIR, lossy=False)
    assert abs(complex(b)) < 1e-6 * float(AIR.rho * c0 / (np.pi * r1 * r2))


def test_silva_low_frequency_limits():
    ka = 1e-3
    zu = complex(silva_radiation(ka, SILVA_UNFLANGED))
    zf = complex(silva_radiation(ka, SILVA_FLANGED))
    assert zu.real == pytest.approx(ka**2 / 4, rel=1e-2)
    assert zu.imag == pytest.approx(0.6133 * ka, rel=1e-3)
    assert zf.real == pytest.approx(ka**2 / 2, rel=1e-2)
    assert zf.imag == pytest.approx(0.8216 * ka, rel=1e-3)
    # High frequency: tends to the characteristic impedance.
    assert complex(silva_radiation(3.5, SILVA_UNFLANGED)).real == pytest.approx(1.0, abs=0.15)
    z = radiation_impedance(5e-3, 2 * np.pi * 1000.0, AIR, "flanged")
    assert complex(z).real > 0


def test_hole_radiation_and_pad_corrections():
    b = 3e-3
    # Thick-flange correction between the unflanged and infinite-flange values.
    t_thin = float(hole_radiation_length(b, b))
    t_thick = float(hole_radiation_length(b, 100 * b))
    assert 0.6133 * b * 0.5 < t_thin < t_thick < 0.8216 * b
    assert float(pad_length_correction(b, 0.0, 0.0)) == 0.0
    near = float(hole_radiation_length(b, 3 * b, pad_height=0.3 * b, pad_radius=1.2 * b))
    far = float(hole_radiation_length(b, 3 * b, pad_height=30 * b, pad_radius=1.2 * b))
    assert near > far
    assert far == pytest.approx(float(hole_radiation_length(b, 3 * b)), rel=1e-2)
