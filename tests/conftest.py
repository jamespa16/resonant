from __future__ import annotations

import pytest

import resonant  # noqa: F401  (enables jax x64)
from resonant.geometry import Instrument
from resonant.presets import whistle


@pytest.fixture
def d_whistle() -> Instrument:
    return whistle("D")
