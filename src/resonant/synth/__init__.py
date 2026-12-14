"""Time-domain synthesis for audio preview (Phase 2).

**Interface stub.** Audio playback needs the ``audio`` extra (sounddevice + system PortAudio).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from resonant.geometry.instrument import Instrument
from resonant.physics.air import PhysicalConditions

__all__ = ["DEFAULT_SAMPLE_RATE", "play", "synthesize_note"]

DEFAULT_SAMPLE_RATE = 44_100


def synthesize_note(
    instrument: Instrument,
    note: str,
    conditions: PhysicalConditions | None = None,
    *,
    duration: float = 1.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    blowing_pressure: float | None = None,
) -> NDArray[np.float64]:
    """Synthesize a note (by name from the instrument's fingering chart).

    Returns:
        Mono signal, shape ``(round(duration * sample_rate),)``, float64 in [-1, 1].
    """
    raise NotImplementedError("synthesis not implemented yet (Phase 2)")


def play(signal: NDArray[np.float64], sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
    """Play a mono signal on the default audio device (blocking)."""
    raise NotImplementedError("audio playback not implemented yet (Phase 2)")
