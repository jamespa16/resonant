"""Time-domain synthesis for audio preview (Phase 2).

Pipeline: input impedance -> reflection function (:mod:`.reflection`) -> nonlinear excitation
(:mod:`.reed` for reeds, :mod:`.jet` for fipple/air-jet flutes) -> normalised mono audio.
These are preview/prediction models, not differentiable. Playback needs the ``audio`` extra
(sounddevice + system PortAudio); it is imported lazily.
"""

from __future__ import annotations

import warnings
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from resonant.geometry.instrument import Instrument
from resonant.physics.air import PhysicalConditions
from resonant.synth.analysis import (
    attack_time,
    estimate_f0,
    harmonic_amplitudes,
    odd_even_ratio,
    spectral_centroid,
)
from resonant.synth.analytic import ImpedanceFn, cylinder_impedance_fn
from resonant.synth.jet import JetParams, simulate_jet
from resonant.synth.reed import ReedParams, simulate_reed
from resonant.synth.reflection import ReflectionFunction, reflection_function

__all__ = [
    "DEFAULT_SAMPLE_RATE",
    "AudioUnavailableError",
    "ImpedanceFn",
    "JetParams",
    "ReedParams",
    "ReflectionFunction",
    "attack_time",
    "cylinder_impedance_fn",
    "estimate_f0",
    "harmonic_amplitudes",
    "odd_even_ratio",
    "play",
    "reflection_function",
    "render_wav",
    "simulate_jet",
    "simulate_reed",
    "spectral_centroid",
    "synthesize_note",
]

DEFAULT_SAMPLE_RATE = 44_100


class AudioUnavailableError(OSError):
    """Raised when audio playback is not possible (no sounddevice / PortAudio)."""


def _default_pressure(kind: str, instrument: Instrument) -> float:
    if kind in ("single_reed", "double_reed"):
        exc = instrument.excitation
        return 0.45 * float(exc.reed_stiffness * exc.tip_opening)  # type: ignore[union-attr]
    return 200.0


def _fallback_impedance(
    instrument: Instrument, fingering: NDArray[np.float64], air_c: float, air_rho: float
) -> ImpedanceFn:
    xs = [h.position for h, f in zip(instrument.holes, fingering, strict=True) if f >= 0.5]
    length = xs[0] if xs else instrument.bore.length
    radii = [float(instrument.bore.radius(x)) for x in np.linspace(0.0, length, 9)]
    return cylinder_impedance_fn(length, float(np.mean(radii)), c=air_c, rho=air_rho)


def synthesize_note(
    instrument: Instrument,
    note: str,
    conditions: PhysicalConditions | None = None,
    *,
    duration: float = 1.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    blowing_pressure: float | None = None,
    impedance_fn: ImpedanceFn | None = None,
    seed: int = 0,
    use_inertance: bool = True,
) -> NDArray[np.float64]:
    """Synthesize a note (by name from the instrument's fingering chart).

    The excitation model follows ``instrument.excitation.kind``: reeds use
    :func:`simulate_reed`, fipple and air-jet flutes use :func:`simulate_jet`. Output is
    peak-normalised to 0.9 with a 10 ms fade-in and 30 ms fade-out.

    Args:
        impedance_fn: injectable impedance ``freqs -> Z``. By default
            :func:`resonant.acoustics.input_impedance` is used; if it is not implemented a lossy
            cylinder of the length to the first open hole is used and a warning is issued.
        use_inertance: add the window/mouth inertance (flue end correction) to jet instruments
            (and, for the default impedance, the closed head stub); needed for correct pitch.
        blowing_pressure: Pa (mouth pressure for reeds, flue pressure for jets); model default if
            ``None`` (for jets 200 Pa scaled in proportion to the estimated pitch, ``1 / delay``).

    Returns:
        Mono signal, shape ``(round(duration * sample_rate),)``, float64 in [-1, 1].
    """
    chart = {f.note: f for f in instrument.fingerings.fingerings}
    if note not in chart:
        raise ValueError(f"note {note!r} not in fingering chart ({sorted(chart)})")
    fingering = np.asarray(chart[note].open_fractions(), dtype=np.float64)
    air = (conditions or PhysicalConditions()).air()
    c, rho = float(air.c), float(air.rho)
    r0 = float(instrument.bore.radius(0.0))
    zc = rho * c / (np.pi * r0**2)
    kind = instrument.excitation.kind
    if impedance_fn is None:
        impedance_fn = _acoustics_impedance(instrument, fingering, air, c, rho)
    refl = reflection_function(impedance_fn, zc, float(sample_rate))
    if blowing_pressure is not None:
        p_blow = blowing_pressure
    else:
        p_blow = _default_pressure(kind, instrument)
        if kind not in ("single_reed", "double_reed"):
            # keep the jet in the first register: the flue speed has to rise with the pitch
            f_est = _first_minimum(impedance_fn)
            if f_est is not None:
                p_blow *= float(np.clip(f_est / 600.0, 0.5, 3.0)) ** 0.9
    exc = instrument.excitation
    if kind in ("single_reed", "double_reed"):
        reed = ReedParams(
            tip_opening=exc.tip_opening,  # type: ignore[union-attr]
            width=exc.reed_width,  # type: ignore[union-attr]
            stiffness=exc.reed_stiffness,  # type: ignore[union-attr]
            frequency=exc.reed_frequency,  # type: ignore[union-attr]
            damping=exc.reed_damping,  # type: ignore[union-attr]
        )
        raw = simulate_reed(refl, reed, p_blow, duration, rho=rho, seed=seed)
    else:
        jp = jet_params(instrument)
        if use_inertance:
            jp = replace(jp, inertance=window_inertance(instrument, air))
        raw = simulate_jet(refl, jp, p_blow, duration, rho=rho, c=c, seed=seed)
    return _finish(raw, sample_rate)


def window_inertance(instrument: Instrument, air: object) -> float:
    """Inertance ``rho L_eff / S`` (kg/m^4) of the window / embouchure opening of a jet flute.

    Uses the opening model of :func:`resonant.acoustics.excitation_impedance` (wall depth, inner
    and outer length corrections), so that the synthesized pitch agrees with the forward model.
    """
    import jax.numpy as jnp

    from resonant.acoustics.resonances import _opening_impedance
    from resonant.geometry import to_params

    params, spec = to_params(instrument)
    exc = params.excitation
    r0 = jnp.asarray(instrument.bore.radius(0.0))
    omega = jnp.asarray(2.0 * np.pi * 600.0)
    if spec.excitation_kind == "fipple":
        area = exc["window_length"] * exc["window_width"]
        depth = 0.5 * (params.outer_radius - r0)
        extra = jnp.zeros(())
    elif spec.excitation_kind == "air_jet":
        area = 0.25 * jnp.pi * exc["hole_length"] * exc["hole_width"] * (1.0 - exc["lip_coverage"])
        depth = exc["riser_height"]
        extra = exc["lip_coverage"] * jnp.sqrt(area / jnp.pi)
    else:
        raise ValueError(f"{spec.excitation_kind} is not a jet excitation")
    z = _opening_impedance(area, depth, extra, r0, params.outer_radius, omega, air)  # type: ignore[arg-type]
    return float(jnp.imag(z) / omega)


def _first_minimum(impedance_fn: ImpedanceFn) -> float | None:
    """Frequency of the first upward zero crossing of ``arg Z`` (an impedance minimum), Hz."""
    f = np.geomspace(100.0, 5000.0, 800)
    ph = np.angle(np.asarray(impedance_fn(f), dtype=np.complex128))
    up = np.nonzero((ph[:-1] < 0.0) & (ph[1:] >= 0.0))[0]
    return float(f[up[0]]) if up.size else None


def jet_params(instrument: Instrument) -> JetParams:
    """Jet geometry from a ``Fipple`` or ``AirJet`` excitation."""
    exc = instrument.excitation
    if exc.kind == "fipple":
        return JetParams(
            window_length=exc.window_length,
            flue_height=exc.windway_height,
            window_area=exc.window_length * exc.window_width,
        )
    if exc.kind == "air_jet":
        return JetParams(
            window_length=exc.jet_length,
            flue_height=1.0e-3,
            window_area=exc.hole_length * exc.hole_width,
        )
    raise ValueError(f"{exc.kind} is not a jet excitation")


def _acoustics_impedance(
    instrument: Instrument,
    fingering: NDArray[np.float64],
    air: object,
    c: float,
    rho: float,
) -> ImpedanceFn:
    try:
        import jax.numpy as jnp

        from resonant import acoustics
        from resonant.geometry import to_params

        params, _ = to_params(instrument)
        fing = jnp.asarray(fingering)
        # probe once so that NotImplementedError surfaces here
        acoustics.input_impedance(params, fing, jnp.asarray([100.0]), air)  # type: ignore[arg-type]

        stub = {"fipple": "head_stub_length", "air_jet": "cork_distance"}.get(
            instrument.excitation.kind
        )

        def fn(freqs: NDArray[np.float64]) -> NDArray[np.complex128]:
            f = jnp.asarray(freqs)
            z = acoustics.input_impedance(params, fing, f, air)  # type: ignore[arg-type]
            if stub is not None and float(params.excitation[stub]) > 0.0:
                from resonant.acoustics.resonances import _closed_cylinder_admittance

                r0 = jnp.asarray(instrument.bore.radius(0.0))
                y = _closed_cylinder_admittance(
                    r0,
                    params.excitation[stub],
                    2.0 * jnp.pi * f,
                    air,  # type: ignore[arg-type]
                )
                z = 1.0 / (1.0 / z + y)
            return np.asarray(z, dtype=np.complex128)

        return fn
    except NotImplementedError:
        warnings.warn(
            "resonant.acoustics.input_impedance is not implemented; falling back to an "
            "equivalent lossy cylinder",
            stacklevel=3,
        )
        return _fallback_impedance(instrument, fingering, c, rho)


def _finish(raw: NDArray[np.float64], sample_rate: int) -> NDArray[np.float64]:
    x = np.nan_to_num(np.asarray(raw, dtype=np.float64))
    n = x.size
    peak = float(np.max(np.abs(x))) if n else 0.0
    if peak > 0.0:
        x = x * (0.9 / peak)
    nin = min(int(0.01 * sample_rate), n)
    nout = min(int(0.03 * sample_rate), n)
    if nin:
        x[:nin] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(nin) / nin))
    if nout:
        x[n - nout :] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(1, nout + 1) / nout))
    return np.clip(x, -1.0, 1.0)


def render_wav(signal: NDArray[np.float64], sample_rate: int, path: str | Path) -> Path:
    """Write a mono 16-bit PCM WAV file (stdlib ``wave``)."""
    pcm = (np.clip(np.asarray(signal, dtype=np.float64), -1.0, 1.0) * 32767.0).astype("<i2")
    out = Path(path)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return out


#: Command-line players tried, in order, when sounddevice/PortAudio is unavailable.
#: Each takes a WAV path as its last argument.
SYSTEM_PLAYERS: tuple[tuple[str, ...], ...] = (
    ("pw-play",),  # PipeWire
    ("paplay",),  # PulseAudio
    ("aplay", "-q"),  # ALSA
    ("afplay",),  # macOS
)


def play(signal: NDArray[np.float64], sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
    """Play a mono signal on the default audio device (blocking).

    Uses ``sounddevice`` (PortAudio) when available, otherwise writes a temporary WAV and plays
    it with the first system player found in :data:`SYSTEM_PLAYERS`.

    Raises:
        AudioUnavailableError: no backend could play the signal.
    """
    errors: list[str] = []
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        errors.append(f"sounddevice: {exc}")
    else:
        try:
            sd.play(np.asarray(signal, dtype=np.float32), sample_rate)
            sd.wait()
            return
        except sd.PortAudioError as exc:
            errors.append(f"sounddevice: {exc}")
    if _play_with_system_player(signal, sample_rate, errors):
        return
    raise AudioUnavailableError(
        "no audio backend worked (install the system PortAudio library, e.g. "
        "apt install libportaudio2, or one of pw-play/paplay/aplay). Use --wav to write a "
        "file instead. Details: " + "; ".join(errors)
    )


def _play_with_system_player(
    signal: NDArray[np.float64], sample_rate: int, errors: list[str]
) -> bool:
    import shutil
    import subprocess
    import tempfile

    players = [cmd for cmd in SYSTEM_PLAYERS if shutil.which(cmd[0])]
    if not players:
        errors.append("no system player found")
        return False
    with tempfile.TemporaryDirectory() as tmp:
        path = render_wav(signal, sample_rate, Path(tmp) / "note.wav")
        for cmd in players:
            try:
                subprocess.run([*cmd, str(path)], check=True, capture_output=True, timeout=60)
                return True
            except (subprocess.SubprocessError, OSError) as exc:
                errors.append(f"{cmd[0]}: {exc}")
    return False
