"""Batched evaluation of many designs at once (Phase 7): CPU or GPU, chunked, any precision.

The forward model is a pure function of ``InstrumentParams``, so many designs with the same
shapes (``S`` bore frusta, ``H`` holes, excitation kind) are evaluated by stacking them along a
new leading axis and ``vmap``-ing. This module adds the practical parts:

* :func:`stack_params` / :func:`unstack_params`: list of designs <-> stacked pytree.
* :func:`playing_frequencies_batch` ``(D, ...)`` stacked params -> ``(D, N)`` frequencies.
* :func:`impedance_batch_designs` ``(D, ...)`` stacked params -> ``(D, N, F)`` impedance.
* **Chunking**: the batch is processed in fixed-size chunks (one compilation; the last chunk is
  padded) so peak memory stays bounded; ``chunk_size="auto"`` derives it from ``max_bytes``.
* **Device placement**: ``device`` is a :class:`jax.Device`, a platform name (``"cpu"``,
  ``"gpu"``) or ``None`` (the default device).
* **Precision**: ``precision="float64"`` (default, the accuracy the rest of the code is
  validated at) or ``"float32"``. float32 is faster on GPUs (consumer GPUs have 1/64 FP64
  rate) but loses accuracy; see ``validation/GPU_REPORT.md`` for measured errors in cents.
  Resonance *finding* in float32 can also miss a resonance (NaN) in rare, marginal cases.

Everything here is a wrapper: the numbers are exactly those of
:func:`resonant.acoustics.playing_frequencies` / :func:`~resonant.acoustics.input_impedance`.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray

from resonant.acoustics.model import DEFAULT_MODEL, AcousticModel
from resonant.acoustics.resonances import (
    DEFAULT_GRID,
    DEFAULT_GRID_SIZE,
    _playing_frequencies,
    excitation_impedance,
)
from resonant.acoustics.tmm import input_impedance_batch
from resonant.geometry.flat import InstrumentParams, InstrumentSpec
from resonant.physics.air import AirProperties

__all__ = [
    "default_gpu",
    "impedance_batch_designs",
    "playing_frequencies_batch",
    "resolve_device",
    "stack_params",
    "unstack_params",
]

Precision = Literal["float64", "float32"]
DeviceLike = Any


def default_gpu() -> jax.Device | None:
    """The first GPU device if JAX has one, else ``None``."""
    try:
        gpus = jax.devices("gpu")
    except RuntimeError:
        return None
    return gpus[0] if gpus else None


def resolve_device(device: DeviceLike) -> jax.Device | None:
    """``None`` (default device), a device, ``"cpu"``, ``"gpu"`` or ``"auto"`` (GPU if any)."""
    if device is None or not isinstance(device, str):
        return device
    if device == "auto":
        return default_gpu() or jax.devices("cpu")[0]
    if device == "gpu":
        gpu = default_gpu()
        if gpu is None:
            raise RuntimeError(
                "no GPU visible to JAX (install the 'gpu' extra: uv sync --extra gpu)"
            )
        return gpu
    return jax.devices(device)[0]


def stack_params(designs: Sequence[InstrumentParams]) -> InstrumentParams:
    """Stack designs of identical structure along a new leading axis."""
    if not designs:
        raise ValueError("no designs to stack")
    out: InstrumentParams = jax.tree.map(lambda *a: jnp.stack(a), *designs)
    return out


def unstack_params(stacked: InstrumentParams) -> list[InstrumentParams]:
    """Inverse of :func:`stack_params`."""
    n = int(stacked.hole_x.shape[0])
    return [jax.tree.map(lambda a, i=i: a[i], stacked) for i in range(n)]


def _n_designs(stacked: InstrumentParams) -> int:
    if stacked.hole_x.ndim != 2:
        raise ValueError("expected stacked params with a leading design axis")
    return int(stacked.hole_x.shape[0])


def _bytes_per_design(
    stacked: InstrumentParams, n_rows: int, n_freq: int, itemsize: int, factor: float
) -> float:
    pieces = int(stacked.bore_r0.shape[-1]) + int(stacked.hole_x.shape[-1]) + 1
    # a handful of complex (pieces x N x F) arrays are alive at once (transfer matrices etc.)
    return factor * pieces * n_rows * n_freq * 2 * itemsize


def _pick_chunk(
    chunk_size: int | str | None,
    n: int,
    per_design: float,
    max_bytes: float,
) -> int:
    if chunk_size is None:
        return n
    if chunk_size == "auto":
        return max(1, min(n, int(max_bytes // max(per_design, 1.0))))
    return max(1, min(n, int(chunk_size)))


def _cast_tree(tree: Any, dtype: Any) -> Any:
    return jax.tree.map(
        lambda a: (
            jnp.asarray(a, dtype=dtype) if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else a
        ),
        tree,
    )


def _run_chunked(
    fn: Any,
    stacked: InstrumentParams,
    chunk: int,
    device: jax.Device | None,
    dtype: Any,
) -> NDArray[Any]:
    """Apply a jitted ``fn(chunk_params)`` over fixed-size chunks (last one padded)."""
    n = _n_designs(stacked)
    host = jax.tree.map(np.asarray, stacked)
    outs: list[NDArray[Any]] = []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        part = jax.tree.map(lambda a, s=start, e=stop: a[s:e], host)
        pad = chunk - (stop - start)
        if pad:
            part = jax.tree.map(
                lambda a, p=pad: np.concatenate([a, np.repeat(a[-1:], p, axis=0)]), part
            )
        part = _cast_tree(part, dtype)
        if device is not None:
            part = jax.device_put(part, device)
        res = np.asarray(fn(part))
        outs.append(res[: stop - start])
    return np.concatenate(outs, axis=0)


class _Prec:
    """Context that selects float32 / float64 execution (and the matching dtypes)."""

    def __init__(self, precision: Precision) -> None:
        if precision not in ("float64", "float32"):
            raise ValueError(f"precision must be 'float64' or 'float32', got {precision!r}")
        self.f32 = precision == "float32"
        self.dtype = jnp.float32 if self.f32 else jnp.float64
        self._ctx: Any = None

    def __enter__(self) -> _Prec:
        if self.f32:
            self._ctx = jax.enable_x64(False)
            self._ctx.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._ctx is not None:
            self._ctx.__exit__(*exc)


@partial(jax.jit, static_argnames=("spec", "grid", "grid_size", "model"))
def _pf_vmapped(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Array,
    air: AirProperties,
    resonances: Array,
    grid: tuple[float, float],
    grid_size: int,
    model: AcousticModel,
    hcs: Array,
    exs: Array,
) -> Array:
    out: Array = jax.vmap(
        lambda p: _playing_frequencies(
            p, spec, fingerings, air, resonances, grid, grid_size, model, hcs, exs
        )
    )(params)
    return out


def playing_frequencies_batch(
    stacked_params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Any,
    air: AirProperties,
    *,
    resonances: Any = None,
    grid: tuple[float, float] = DEFAULT_GRID,
    grid_size: int = DEFAULT_GRID_SIZE,
    model: AcousticModel = DEFAULT_MODEL,
    hole_correction_scale: float = 1.0,
    excitation_scale: float = 1.0,
    chunk_size: int | str | None = "auto",
    max_bytes: float = 4e9,
    device: DeviceLike = None,
    precision: Precision = "float64",
) -> NDArray[np.float64]:
    """Playing frequencies of ``D`` stacked designs, ``(D, N)`` Hz (NaN where not found).

    Args:
        stacked_params: :func:`stack_params` of ``D`` designs sharing ``spec``.
        spec: static spec (same for all designs).
        fingerings: ``(N, H)`` open fractions (same for all designs).
        air: air properties (shared).
        resonances: ``(N,)`` resonance index per fingering (default ``spec.resonances``).
        grid, grid_size, model, hole_correction_scale, excitation_scale: as in
            :func:`resonant.acoustics.playing_frequencies`.
        chunk_size: designs per jitted call: an int, ``"auto"`` (memory estimate from
            ``max_bytes``, a rough bound on the live intermediates per call) or ``None``
            (everything in one call).
        device: ``None`` (JAX default device), ``"cpu"``, ``"gpu"``, ``"auto"`` or a device.
        precision: ``"float64"`` (default) or ``"float32"``.

    Returns:
        ``(D, N)`` float64 NumPy array of frequencies in Hz.
    """
    dev = resolve_device(device)
    fing = np.atleast_2d(np.asarray(fingerings, dtype=float))
    res = np.asarray(spec.resonances if resonances is None else resonances, dtype=int)
    n = _n_designs(stacked_params)
    with _Prec(precision) as pr:
        itemsize = 4 if pr.f32 else 8
        per = _bytes_per_design(stacked_params, fing.shape[0], grid_size, itemsize, 30.0)
        chunk = _pick_chunk(chunk_size, n, per, max_bytes)
        consts = (
            _cast_tree(jnp.asarray(fing), pr.dtype),
            _cast_tree(air, pr.dtype),
            jnp.asarray(res, dtype=jnp.int32 if pr.f32 else jnp.int64),
            jnp.asarray(hole_correction_scale, dtype=pr.dtype),
            jnp.asarray(excitation_scale, dtype=pr.dtype),
        )
        if dev is not None:
            consts = jax.device_put(consts, dev)
        fing_j, air_j, res_j, hcs, exs = consts

        def fn(p: InstrumentParams) -> Any:
            return _pf_vmapped(p, spec, fing_j, air_j, res_j, grid, grid_size, model, hcs, exs)

        out = _run_chunked(fn, stacked_params, chunk, dev, pr.dtype)
    return out.astype(np.float64)


@partial(jax.jit, static_argnames=("spec", "model", "excitation"))
def _z_vmapped(
    params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Array,
    freqs: Array,
    air: AirProperties,
    model: AcousticModel,
    excitation: bool,
) -> Array:
    def one(p: InstrumentParams) -> Array:
        if excitation:
            return excitation_impedance(p, spec, fingerings, freqs, air, model=model)
        return input_impedance_batch(p, fingerings, freqs, air, model=model)

    out: Array = jax.vmap(one)(params)
    return out


def impedance_batch_designs(
    stacked_params: InstrumentParams,
    spec: InstrumentSpec,
    fingerings: Any,
    freqs: Any,
    air: AirProperties,
    *,
    model: AcousticModel = DEFAULT_MODEL,
    with_excitation: bool = False,
    chunk_size: int | str | None = "auto",
    max_bytes: float = 4e9,
    device: DeviceLike = None,
    precision: Precision = "float64",
) -> NDArray[np.complex128]:
    """Input impedance of ``D`` stacked designs, ``(D, N, F)`` complex.

    ``with_excitation=True`` returns the load seen by the sound source
    (:func:`~resonant.acoustics.excitation_impedance`) instead of the bore's ``Z_in``. Other
    arguments as in :func:`playing_frequencies_batch`.
    """
    dev = resolve_device(device)
    fing = np.atleast_2d(np.asarray(fingerings, dtype=float))
    f = np.asarray(freqs, dtype=float)
    n = _n_designs(stacked_params)
    with _Prec(precision) as pr:
        itemsize = 4 if pr.f32 else 8
        per = _bytes_per_design(stacked_params, fing.shape[0], f.shape[0], itemsize, 6.0)
        chunk = _pick_chunk(chunk_size, n, per, max_bytes)
        consts = (
            _cast_tree(jnp.asarray(fing), pr.dtype),
            _cast_tree(jnp.asarray(f), pr.dtype),
            _cast_tree(air, pr.dtype),
        )
        if dev is not None:
            consts = jax.device_put(consts, dev)
        fing_j, f_j, air_j = consts

        def fn(p: InstrumentParams) -> Any:
            return _z_vmapped(p, spec, fing_j, f_j, air_j, model, with_excitation)

        out = _run_chunked(fn, stacked_params, chunk, dev, pr.dtype)
    return out.astype(np.complex128)


def estimate_chunk(n_rows: int, n_freq: int, n_pieces: int, max_bytes: float = 4e9) -> int:
    """Designs per chunk that keep ``playing_frequencies``-sized intermediates under a budget."""
    return max(1, int(max_bytes // (30.0 * n_pieces * n_rows * n_freq * 16)))
