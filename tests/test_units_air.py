from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from resonant import units
from resonant.physics.air import (
    PhysicalConditions,
    air_properties,
    density,
    speed_of_sound,
)


def test_x64_enabled():
    assert jnp.asarray(1.0).dtype == jnp.float64


def test_unit_helpers():
    assert units.mm(6.5) == 0.0065
    assert units.to_mm(0.0065) == pytest.approx(6.5)
    assert units.cm(2.0) == 0.02
    assert units.deg(180.0) == pytest.approx(np.pi)
    assert units.to_deg(np.pi / 2) == pytest.approx(90.0)
    assert units.celsius_to_kelvin(20.0) == pytest.approx(293.15)
    assert units.kelvin_to_celsius(293.15) == pytest.approx(20.0)
    np.testing.assert_allclose(units.mm(np.array([1.0, 2.0])), [0.001, 0.002])
    assert float(units.cents(880.0, 440.0)) == pytest.approx(1200.0)
    assert float(units.cents_to_ratio(700.0)) == pytest.approx(2 ** (7 / 12))


def test_speed_of_sound_reference_values():
    # Dry air at 0 °C, 1 atm: ~331.4 m/s; at 20 °C: ~343.4 m/s (Cramer 1993).
    assert float(speed_of_sound(273.15, 0.0)) == pytest.approx(331.45, abs=0.1)
    assert float(speed_of_sound(293.15, 0.0)) == pytest.approx(343.36, abs=0.1)
    # Humidity raises c.
    assert float(speed_of_sound(293.15, 1.0)) > float(speed_of_sound(293.15, 0.0)) + 0.8


def test_density_reference_values():
    # CIPM: dry air, 20 °C, 101325 Pa -> ~1.2045 kg/m^3; moist air is lighter.
    assert float(density(293.15, 0.0)) == pytest.approx(1.2045, abs=2e-3)
    assert float(density(293.15, 1.0)) < float(density(293.15, 0.0))


def test_air_properties_plausible():
    a = air_properties(293.15, 0.0)
    assert float(a.mu) == pytest.approx(1.81e-5, rel=0.01)
    assert float(a.kappa) == pytest.approx(0.0257, rel=0.02)
    assert float(a.gamma) == pytest.approx(1.400, abs=2e-3)
    assert float(a.cp) == pytest.approx(1005.0, rel=0.01)
    assert float(a.prandtl) == pytest.approx(0.71, abs=0.01)
    assert float(a.rho_c) == pytest.approx(413.6, rel=0.01)
    assert float(a.viscous_length) > 0 and float(a.thermal_length) > 0


def test_air_jax_differentiable_and_vectorised():
    dc_dt = jax.grad(lambda t: air_properties(t).c)(293.15)
    assert float(dc_dt) == pytest.approx(0.6, abs=0.05)  # ~0.6 m/s per K
    temps = jnp.linspace(283.15, 303.15, 5)
    a = air_properties(temps)
    assert a.c.shape == (5,)
    assert bool(jnp.all(jnp.diff(a.c) > 0))
    assert jax.jit(air_properties)(300.0).c.shape == ()


def test_physical_conditions():
    pc = PhysicalConditions(temperature_celsius=25.0)
    assert pc.temperature == pytest.approx(298.15)
    assert float(pc.air().c) == pytest.approx(float(air_properties(298.15, 0.5).c))
    with pytest.raises(ValueError, match="relative_humidity"):
        PhysicalConditions(relative_humidity=1.5)
