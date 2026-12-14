"""Pitch analysis of a recorded scale: segment into notes, estimate f0, match to expected notes.

Pipeline (:func:`analyze_recording`):

1. :func:`segment_notes`: frame RMS envelope with hysteresis gating (a note starts when the
   envelope exceeds ``threshold_db`` below the loudest frames and ends ``hysteresis_db``
   lower); each gated region is then split wherever the short-time f0 jumps by more than
   ``split_cents`` (legato scales have no energy gaps); short runs are dropped.
2. Per segment, f0 of the steady middle part: YIN (:func:`resonant.synth.estimate_f0`) refined
   by an interpolated spectral peak (a few tenths of a cent on clean tones).
3. :func:`match_notes`: ordered alignment of segments to the expected note sequence by
   dynamic programming on the cents error, allowing missed and spurious segments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile

from resonant.synth.analysis import estimate_f0

__all__ = [
    "NoteMatch",
    "Segment",
    "analyze_recording",
    "match_notes",
    "read_wav",
    "refine_f0",
    "segment_notes",
]


@dataclass(frozen=True)
class Segment:
    """A detected note: time span (s) and its fundamental (Hz)."""

    start: float
    end: float
    f0: float


@dataclass(frozen=True)
class NoteMatch:
    """An expected note matched to a detected segment (``segment`` is ``None`` if missed)."""

    note: str
    target_hz: float
    segment: Segment | None

    @property
    def cents(self) -> float | None:
        if self.segment is None:
            return None
        return 1200.0 * math.log2(self.segment.f0 / self.target_hz)


def read_wav(path: str | Path) -> tuple[NDArray[np.float64], int]:
    """Read a WAV file as mono float64 in [-1, 1]."""
    sr, data = wavfile.read(str(path))
    x = np.asarray(data)
    if x.dtype.kind in "iu":
        info = np.iinfo(x.dtype)
        if x.dtype.kind == "u":
            x = x.astype(np.float64) - (info.max + 1) / 2
            x /= (info.max + 1) / 2
        else:
            x = x.astype(np.float64) / (-float(info.min))
    else:
        x = x.astype(np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x, int(sr)


def refine_f0(x: NDArray[np.float64], sr: float, f_guess: float) -> float:
    """Refine ``f_guess`` with an interpolated peak of the Hann-windowed spectrum."""
    if not math.isfinite(f_guess) or x.size < 64:
        return f_guess
    w = np.hanning(x.size)
    nfft = 1 << math.ceil(math.log2(x.size * 8))
    spec = np.abs(np.fft.rfft((x - x.mean()) * w, nfft))
    df = sr / nfft
    lo = max(int(f_guess * 0.97 / df), 1)
    hi = min(int(f_guess * 1.03 / df) + 1, spec.size - 2)
    if hi <= lo:
        return f_guess
    k = lo + int(np.argmax(spec[lo:hi]))
    a, b, c = np.log(np.maximum(spec[k - 1 : k + 2], 1e-30))
    den = a - 2 * b + c
    shift = 0.5 * (a - c) / den if den != 0 else 0.0
    f = (k + shift) * df
    # Only trust the refinement if it is the fundamental (not a harmonic with more energy).
    return float(f) if abs(f / f_guess - 1.0) < 0.03 else f_guess


def _frame_f0(x: NDArray[np.float64], sr: int, fmin: float, fmax: float) -> float:
    return estimate_f0(x, sr, fmin=fmin, fmax=fmax)


def segment_notes(
    x: NDArray[np.float64],
    sr: int,
    *,
    fmin: float = 100.0,
    fmax: float = 4000.0,
    threshold_db: float = -25.0,
    hysteresis_db: float = 6.0,
    min_duration: float = 0.15,
    split_cents: float = 60.0,
    trim: float = 0.2,
) -> list[Segment]:
    """Detect notes in a recording (see module docstring)."""
    hop = max(int(0.005 * sr), 1)
    win = max(int(0.02 * sr), 2)
    n_frames = max((x.size - win) // hop + 1, 0)
    if n_frames < 3:
        return []
    cs = np.concatenate(([0.0], np.cumsum(x**2)))
    starts = np.arange(n_frames) * hop
    rms = np.sqrt((cs[starts + win] - cs[starts]) / win)
    peak = np.percentile(rms, 98)
    if peak <= 0:
        return []
    db = 20.0 * np.log10(np.maximum(rms, 1e-12) / peak)
    on_th, off_th = threshold_db, threshold_db - hysteresis_db
    regions: list[tuple[int, int]] = []
    active = False
    s0 = 0
    for i, v in enumerate(db):
        if not active and v > on_th:
            active, s0 = True, i
        elif active and v < off_th:
            active = False
            regions.append((s0, i))
    if active:
        regions.append((s0, n_frames))

    # short-time f0 windows: 60 ms, hop 20 ms
    fw, fh = int(0.06 * sr), int(0.02 * sr)
    out: list[Segment] = []
    for r0, r1 in regions:
        a, b = r0 * hop, min(r1 * hop + win, x.size)
        if (b - a) / sr < min_duration:
            continue
        idx = list(range(a, b - fw + 1, fh))
        if not idx:
            continue
        f0s = np.array([_frame_f0(x[i : i + fw], sr, fmin, fmax) for i in idx])
        # split into runs of stable pitch
        runs: list[tuple[int, int]] = []
        run_start: int | None = None
        ref: list[float] = []
        for j, f in enumerate(f0s):
            if not math.isfinite(f):
                if run_start is not None:
                    runs.append((run_start, j))
                run_start, ref = None, []
                continue
            if run_start is None:
                run_start, ref = j, [f]
                continue
            med = float(np.median(ref))
            if abs(1200.0 * math.log2(f / med)) > split_cents:
                runs.append((run_start, j))
                run_start, ref = j, [f]
            else:
                ref.append(f)
        if run_start is not None:
            runs.append((run_start, len(f0s)))
        for j0, j1 in runs:
            t0 = idx[j0]
            t1 = idx[j1 - 1] + fw
            if (t1 - t0) / sr < min_duration:
                continue
            span = t1 - t0
            m0, m1 = t0 + int(trim * span), t1 - int(trim * span)
            mid = x[m0:m1]
            guess = estimate_f0(mid, sr, fmin=fmin, fmax=fmax)
            if not math.isfinite(guess):
                continue
            out.append(Segment(t0 / sr, t1 / sr, refine_f0(mid, sr, guess)))
    return out


def match_notes(
    segments: list[Segment],
    expected: list[tuple[str, float]],
    *,
    skip_cents: float = 400.0,
    max_cents: float = 300.0,
) -> list[NoteMatch]:
    """Ordered alignment of ``segments`` (time order) to ``expected`` ``(note, hz)`` pairs.

    Minimises total ``|cents error|`` with a cost of ``skip_cents`` for every expected note left
    unmatched or segment left unused; pairs further apart than ``max_cents`` never match.
    """
    n, m = len(expected), len(segments)
    cost = np.full((n + 1, m + 1), np.inf)
    back = np.zeros((n + 1, m + 1), dtype=np.int8)
    cost[0, 0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i, j]
            if not np.isfinite(c):
                continue
            if i < n and c + skip_cents < cost[i + 1, j]:
                cost[i + 1, j], back[i + 1, j] = c + skip_cents, 1
            if j < m and c + skip_cents < cost[i, j + 1]:
                cost[i, j + 1], back[i, j + 1] = c + skip_cents, 2
            if i < n and j < m:
                err = abs(1200.0 * math.log2(segments[j].f0 / expected[i][1]))
                if err <= max_cents and c + err < cost[i + 1, j + 1]:
                    cost[i + 1, j + 1], back[i + 1, j + 1] = c + err, 3
    i, j = n, m
    assign: dict[int, Segment] = {}
    while i > 0 or j > 0:
        b = back[i, j]
        if b == 3:
            assign[i - 1] = segments[j - 1]
            i, j = i - 1, j - 1
        elif b == 1:
            i -= 1
        elif b == 2:
            j -= 1
        else:  # unreachable for valid tables
            break
    return [NoteMatch(note, hz, assign.get(k)) for k, (note, hz) in enumerate(expected)]


def analyze_recording(
    path: str | Path,
    expected: list[tuple[str, float]],
    **kwargs: float,
) -> tuple[list[NoteMatch], list[Segment]]:
    """Read ``path``, segment and match to ``expected``; returns ``(matches, all_segments)``."""
    x, sr = read_wav(path)
    hz = [h for _, h in expected]
    kw = dict(kwargs)
    kw.setdefault("fmin", max(0.7 * min(hz), 30.0))
    kw.setdefault("fmax", min(1.4 * max(hz), 0.45 * sr))
    segs = segment_notes(x, sr, **kw)
    return match_notes(segs, expected), segs
