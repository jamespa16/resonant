"""Population optimizers written in JAX: whole blocks of generations under ``jit``/``lax.scan``.

With a jittable population objective ``fn(xs: (P, n)) -> (P,)`` (e.g.
:meth:`Objective.batch_fn`), a block of generations is one compiled XLA program that runs on the
default JAX device (the GPU when the ``gpu`` extra is installed): no host round trip per
generation. Two optimizers:

* :func:`cmaes_blocks`: CMA-ES, same algorithm and constants as :class:`~resonant.optimize.
  cmaes.CMAES` (Hansen 2016) but with JAX random numbers (so trajectories differ from the NumPy
  version for the same seed).
* :func:`de_blocks`: differential evolution ``DE/rand/1/bin`` with a greedy selection.

Both are generators yielding ``(best_x, best_f)`` after every *block* of generations, so the
caller can report progress and honour cancellation between blocks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray

__all__ = ["cmaes_blocks", "de_blocks"]

PopFn = Callable[[Array, Any], Array]
"""``fn(xs (P, n), args) -> (P,)``: static (hashable) callable plus a pytree of arrays."""


def _cma_consts(n: int, lam: int) -> dict[str, Any]:
    mu = lam // 2
    w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w = w / w.sum()
    me = 1.0 / float(np.sum(w**2))
    cc = (4 + me / n) / (n + 4 + 2 * me / n)
    cs = (me + 2) / (n + me + 5)
    c1 = 2 / ((n + 1.3) ** 2 + me)
    cmu = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
    damps = 1 + 2 * max(0.0, math.sqrt((me - 1) / (n + 1)) - 1) + cs
    chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    return {
        "mu": mu, "w": jnp.asarray(w), "me": me, "cc": cc, "cs": cs, "c1": c1,
        "cmu": cmu, "damps": damps, "chi": chi,
    }  # fmt: skip


@partial(jax.jit, static_argnames=("fn", "lam", "n_gen", "mu"))
def _cma_block(
    state: dict[str, Array], args: Any, fn: PopFn, lam: int, n_gen: int, mu: int, k: dict[str, Any]
) -> tuple[dict[str, Array], Array]:
    n = state["mean"].shape[0]

    def gen(st: dict[str, Array], _: None) -> tuple[dict[str, Array], Array]:
        key, sub = jax.random.split(st["key"])
        z = jax.random.normal(sub, (lam, n))
        y = z @ (st["B"] * st["D"]).T
        xs = st["mean"] + st["sigma"] * y
        fs = fn(xs, args)
        fs = jnp.where(jnp.isfinite(fs), fs, jnp.inf)
        order = jnp.argsort(fs)
        better = fs[order[0]] < st["best_f"]
        best_f = jnp.where(better, fs[order[0]], st["best_f"])
        best_x = jnp.where(better, xs[order[0]], st["best_x"])
        sel = xs[order[:mu]]
        old = st["mean"]
        mean = k["w"] @ sel
        yw = (mean - old) / st["sigma"]
        inv_sqrt = (st["B"] / st["D"]) @ st["B"].T
        ps = (1 - k["cs"]) * st["ps"] + jnp.sqrt(k["cs"] * (2 - k["cs"]) * k["me"]) * (
            inv_sqrt @ yw
        )
        g = st["gen"] + 1.0
        norm_ps = jnp.linalg.norm(ps)
        hsig = (
            norm_ps / jnp.sqrt(1 - (1 - k["cs"]) ** (2 * g)) / k["chi"] < 1.4 + 2 / (n + 1)
        ).astype(float)
        pc = (1 - k["cc"]) * st["pc"] + hsig * jnp.sqrt(k["cc"] * (2 - k["cc"]) * k["me"]) * yw
        art = (sel - old) / st["sigma"]
        c = (
            (1 - k["c1"] - k["cmu"]) * st["C"]
            + k["c1"] * (jnp.outer(pc, pc) + (1 - hsig) * k["cc"] * (2 - k["cc"]) * st["C"])
            + k["cmu"] * (art.T * k["w"]) @ art
        )
        sigma = st["sigma"] * jnp.exp((k["cs"] / k["damps"]) * (norm_ps / k["chi"] - 1))
        sigma = jnp.clip(sigma, 1e-12, 1e6)
        c = 0.5 * (c + c.T)
        d2, b = jnp.linalg.eigh(c)
        new = {
            "mean": mean, "sigma": sigma, "pc": pc, "ps": ps, "C": c, "B": b,
            "D": jnp.sqrt(jnp.maximum(d2, 1e-20)), "gen": g, "key": key,
            "best_x": best_x, "best_f": best_f,
        }  # fmt: skip
        return new, best_f

    return jax.lax.scan(gen, state, None, length=n_gen)


def cmaes_blocks(
    fn: PopFn,
    args: Any,
    x0: NDArray[np.float64],
    sigma: float,
    *,
    popsize: int | None = None,
    generations: int = 40,
    block: int = 10,
    seed: int = 0,
) -> Iterator[tuple[NDArray[np.float64], float, list[float]]]:
    """Run CMA-ES in jitted blocks; yields ``(best_x, best_f, best_f_per_generation)`` per block.

    Args:
        fn, args: population objective ``fn(xs (P, n), args) -> (P,)``, jittable and hashable (see
            :meth:`Objective.batch_fn`).
        x0: start mean ``(n,)``; sigma: initial step size.
        popsize: ``lambda`` (default ``4 + floor(3 ln n)``); generations: total; block: size of
            one jitted ``lax.scan``; seed: JAX PRNG seed.
    """
    n = len(x0)
    lam = max(int(popsize or 4 + int(3 * math.log(max(n, 1)))), 4)
    k = _cma_consts(n, lam)
    mu = k.pop("mu")
    state = {
        "mean": jnp.asarray(x0, dtype=float), "sigma": jnp.asarray(float(sigma)),
        "pc": jnp.zeros(n), "ps": jnp.zeros(n), "C": jnp.eye(n), "B": jnp.eye(n),
        "D": jnp.ones(n), "gen": jnp.zeros(()), "key": jax.random.PRNGKey(seed),
        "best_x": jnp.asarray(x0, dtype=float), "best_f": jnp.asarray(jnp.inf),
    }  # fmt: skip
    done = 0
    while done < generations:
        nb = min(block, generations - done)
        state, hist = _cma_block(state, args, fn, lam, nb, mu, k)
        done += nb
        yield np.asarray(state["best_x"]), float(state["best_f"]), [float(h) for h in hist]


@partial(jax.jit, static_argnames=("fn", "n_gen"))
def _de_block(
    state: dict[str, Array], args: Any, fn: PopFn, n_gen: int, f_w: float, cr: float
) -> tuple[dict[str, Array], Array]:
    pop_n, n = state["pop"].shape

    def gen(st: dict[str, Array], _: None) -> tuple[dict[str, Array], Array]:
        key, k1, k2, k3 = jax.random.split(st["key"], 4)
        pop, fit = st["pop"], st["fit"]
        # three distinct-ish random partners (cheap: independent permutations)
        a = pop[jax.random.permutation(k1, pop_n)]
        b = pop[jax.random.permutation(k2, pop_n)]
        c = pop[jax.random.permutation(k3, pop_n)]
        mutant = a + f_w * (b - c)
        key, kc, kj = jax.random.split(key, 3)
        cross = jax.random.uniform(kc, (pop_n, n)) < cr
        jrand = jax.random.randint(kj, (pop_n,), 0, n)
        cross = cross | (jnp.arange(n)[None, :] == jrand[:, None])
        trial = jnp.where(cross, mutant, pop)
        ft = fn(trial, args)
        ft = jnp.where(jnp.isfinite(ft), ft, jnp.inf)
        win = ft <= fit
        pop = jnp.where(win[:, None], trial, pop)
        fit = jnp.where(win, ft, fit)
        return {"pop": pop, "fit": fit, "key": key}, jnp.min(fit)

    return jax.lax.scan(gen, state, None, length=n_gen)


def de_blocks(
    fn: PopFn,
    args: Any,
    x0: NDArray[np.float64],
    sigma: float,
    *,
    popsize: int | None = None,
    generations: int = 40,
    block: int = 10,
    seed: int = 0,
    f_weight: float = 0.6,
    crossover: float = 0.9,
) -> Iterator[tuple[NDArray[np.float64], float, list[float]]]:
    """Differential evolution in jitted blocks (same yield contract as :func:`cmaes_blocks`).

    The population starts as ``x0`` plus Gaussian noise of scale ``sigma`` (member 0 is ``x0``).
    """
    n = len(x0)
    pop_n = max(int(popsize or 10 * n), 8)
    key = jax.random.PRNGKey(seed)
    key, sub = jax.random.split(key)
    pop = jnp.asarray(x0, dtype=float) + sigma * jax.random.normal(sub, (pop_n, n))
    pop = pop.at[0].set(jnp.asarray(x0, dtype=float))
    fit = fn(pop, args)
    fit = jnp.where(jnp.isfinite(fit), fit, jnp.inf)
    state = {"pop": pop, "fit": fit, "key": key}
    done = 0
    while done < generations:
        nb = min(block, generations - done)
        state, hist = _de_block(state, args, fn, nb, f_weight, crossover)
        done += nb
        i = int(jnp.argmin(state["fit"]))
        yield np.asarray(state["pop"][i]), float(state["fit"][i]), [float(h) for h in hist]
