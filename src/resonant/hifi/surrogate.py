"""Learned correction of the 1D model: a small MLP mapping design features to cents.

``residual_cents = 1200 log2(f_hifi / f_1d)`` is learned per (design, note) from a handful of
high-fidelity solves. The network is tiny (tanh MLP, tens of weights x hidden units) and written
in JAX so that its prediction is differentiable and ``jit``/``vmap``-safe: it can sit inside the
optimizer objective (:mod:`resonant.hifi.multifidelity`).

:func:`design_features` builds the inputs from flat parameters and is pure JAX too.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array
from numpy.typing import NDArray

from resonant.geometry.flat import InstrumentParams, InstrumentSpec, bore_radius_at

__all__ = ["FEATURE_NAMES", "N_FEATURES", "ResidualSurrogate", "design_features"]

FEATURE_NAMES = (
    "log_f_1d",
    "open_fraction",
    "x_term_over_length",
    "radius_ratio_term",
    "spacing_above",
    "spacing_below",
    "chimney_over_radius",
    "open_area_ratio",
    "resonance_index",
)
N_FEATURES = len(FEATURE_NAMES)
_SPACING_CAP = 20.0


@partial(jax.jit, static_argnames=("spec",))
def design_features(
    params: InstrumentParams, spec: InstrumentSpec, fingerings: Array, f_1d: Array
) -> Array:
    """Feature matrix ``(N, N_FEATURES)`` of one design for each fingering (pure JAX).

    "Termination hole" = the last open hole along the bore, where the air column effectively
    ends. Features (see :data:`FEATURE_NAMES`): log playing frequency of the 1D model, fraction
    of open holes, termination position / bore length, termination hole radius / bore radius,
    spacing to the previous open hole and to the next hole below it (in bore radii, capped,
    divided by the cap), its chimney height / radius, total open hole area / bore area, and the
    sounding resonance index.
    """
    fing = jnp.atleast_2d(fingerings)
    n, h = fing.shape
    op = fing > 0.5
    x = params.hole_x
    r = params.hole_radius
    length = params.bore_x[-1]
    idx = jnp.arange(h)
    term = jnp.max(jnp.where(op, idx[None, :], -1), axis=1)  # (N,), -1: none open
    has = term >= 0
    t = jnp.clip(term, 0, h - 1)
    a_all = bore_radius_at(params, x)
    a_t = a_all[t]
    x_t = x[t]
    prev_idx = jnp.max(jnp.where(op & (idx[None, :] < t[:, None]), idx[None, :], -1), axis=1)
    has_prev = prev_idx >= 0
    x_prev = x[jnp.clip(prev_idx, 0, h - 1)]
    sp_above = jnp.where(has_prev, jnp.minimum((x_t - x_prev) / a_t, _SPACING_CAP), _SPACING_CAP)
    nxt = jnp.clip(t + 1, 0, h - 1)
    has_next = t + 1 < h
    sp_below = jnp.where(has_next, jnp.minimum((x[nxt] - x_t) / a_t, _SPACING_CAP), _SPACING_CAP)
    a0 = bore_radius_at(params, 0.0)
    open_area = jnp.sum(jnp.where(op, r[None, :] ** 2, 0.0), axis=1) / a0**2
    f_safe = jnp.where(jnp.isfinite(f_1d), f_1d, 440.0)
    feats = jnp.stack(
        [
            jnp.log(f_safe / 440.0),
            jnp.mean(op, axis=1).astype(float),
            jnp.where(has, x_t / length, 0.0),
            jnp.where(has, r[t] / a_t, 0.0),
            jnp.where(has, sp_above / _SPACING_CAP, 1.0),
            jnp.where(has, sp_below / _SPACING_CAP, 1.0),
            jnp.where(has, params.hole_chimney[t] / r[t], 0.0),
            open_area,
            jnp.asarray(spec.resonances, dtype=float)[:n] / 3.0
            if len(spec.resonances) == n
            else jnp.zeros(n),
        ],
        axis=1,
    )
    return feats


def _init(key: Array, sizes: list[int]) -> list[dict[str, Array]]:
    layers = []
    for i, (m, k) in enumerate(itertools.pairwise(sizes)):
        key, sub = jax.random.split(key)
        layers.append(
            {"w": jax.random.normal(sub, (m, k)) * np.sqrt(1.0 / m), "b": jnp.zeros(k)}
            if i < len(sizes) - 2
            else {"w": jnp.zeros((m, k)), "b": jnp.zeros(k)}
        )
    return layers


def _forward(layers: list[dict[str, Array]], x: Array) -> Array:
    for lyr in layers[:-1]:
        x = jnp.tanh(x @ lyr["w"] + lyr["b"])
    return (x @ layers[-1]["w"] + layers[-1]["b"])[..., 0]


@dataclass
class ResidualSurrogate:
    """MLP regressor ``features -> cents`` with input / output standardisation.

    Attributes:
        hidden: hidden layer widths.
        layers, x_mean, x_std, y_mean, y_std: fitted state (``None`` until :meth:`fit`).
        history: training loss (standardised MSE) per logged step.
    """

    hidden: tuple[int, ...] = (32, 32)
    layers: list[dict[str, Array]] | None = None
    x_mean: Array | None = None
    x_std: Array | None = None
    y_mean: float = 0.0
    y_std: float = 1.0
    history: list[float] = field(default_factory=list)

    def fit(
        self,
        features: Any,
        cents: Any,
        *,
        steps: int = 3000,
        lr: float = 5e-3,
        weight_decay: float = 1e-5,
        seed: int = 0,
    ) -> ResidualSurrogate:
        """Train on ``(M, F)`` features and ``(M,)`` residuals in cents (non-finite rows dropped)"""
        x = np.asarray(features, dtype=float).reshape(-1, np.shape(features)[-1])
        y = np.asarray(cents, dtype=float).reshape(-1)
        keep = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
        x, y = x[keep], y[keep]
        if len(y) < 4:
            raise ValueError("need at least 4 finite training samples")
        self.x_mean = jnp.asarray(x.mean(0))
        self.x_std = jnp.asarray(np.maximum(x.std(0), 1e-6))
        self.y_mean = float(y.mean())
        self.y_std = float(max(y.std(), 1e-6))
        xs = (jnp.asarray(x) - self.x_mean) / self.x_std
        ys = (jnp.asarray(y) - self.y_mean) / self.y_std
        layers = _init(jax.random.PRNGKey(seed), [x.shape[1], *self.hidden, 1])
        opt = optax.adamw(optax.cosine_decay_schedule(lr, steps), weight_decay=weight_decay)

        def loss(p: list[dict[str, Array]]) -> Array:
            return jnp.mean((_forward(p, xs) - ys) ** 2)

        @jax.jit
        def run(p: list[dict[str, Array]]) -> tuple[list[dict[str, Array]], Array]:
            def body(
                c: tuple[list[dict[str, Array]], Any], _: None
            ) -> tuple[tuple[list[dict[str, Array]], Any], Array]:
                p, s = c
                val, g = jax.value_and_grad(loss)(p)
                u, s = opt.update(g, s, p)
                return (optax.apply_updates(p, u), s), val

            (p, _), vals = jax.lax.scan(body, (p, opt.init(p)), None, length=steps)
            return p, vals

        self.layers, vals = run(layers)
        self.history = [float(v) for v in np.asarray(vals)[:: max(steps // 50, 1)]]
        return self

    def predict(self, features: Array) -> Array:
        """Predicted residual in cents, shape ``features.shape[:-1]`` (JAX-pure, differentiable)."""
        if self.layers is None or self.x_mean is None or self.x_std is None:
            raise RuntimeError("surrogate is not fitted")
        z = (jnp.asarray(features) - self.x_mean) / self.x_std
        return _forward(self.layers, z) * self.y_std + self.y_mean

    def rmse(self, features: Any, cents: Any) -> float:
        """Root-mean-square error in cents over the finite rows."""
        x = np.asarray(features, dtype=float).reshape(-1, np.shape(features)[-1])
        y = np.asarray(cents, dtype=float).reshape(-1)
        ok = np.isfinite(y)
        pred = np.asarray(self.predict(jnp.asarray(x[ok])))
        return float(np.sqrt(np.mean((pred - y[ok]) ** 2)))

    def save(self, path: str | Path) -> None:
        """Save to a ``.npz`` file."""
        if self.layers is None or self.x_mean is None or self.x_std is None:
            raise RuntimeError("surrogate is not fitted")
        arrs: dict[str, NDArray[np.float64]] = {
            "x_mean": np.asarray(self.x_mean),
            "x_std": np.asarray(self.x_std),
            "y": np.array([self.y_mean, self.y_std]),
            "n_layers": np.array([len(self.layers)]),
        }
        for i, lyr in enumerate(self.layers):
            arrs[f"w{i}"] = np.asarray(lyr["w"])
            arrs[f"b{i}"] = np.asarray(lyr["b"])
        np.savez(path, **arrs)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: str | Path) -> ResidualSurrogate:
        """Inverse of :meth:`save`."""
        d = np.load(path)
        n = int(d["n_layers"][0])
        layers = [{"w": jnp.asarray(d[f"w{i}"]), "b": jnp.asarray(d[f"b{i}"])} for i in range(n)]
        s = cls(hidden=tuple(int(lyr["w"].shape[1]) for lyr in layers[:-1]))
        s.layers = layers
        s.x_mean = jnp.asarray(d["x_mean"])
        s.x_std = jnp.asarray(d["x_std"])
        s.y_mean, s.y_std = (float(v) for v in d["y"])
        return s
