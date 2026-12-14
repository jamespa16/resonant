"""A small, self-contained CMA-ES (Hansen 2016, "The CMA Evolution Strategy: A Tutorial").

Ask/tell interface on NumPy arrays; the caller evaluates the whole population at once (the
optimizer does so with ``jax.vmap`` over designs). Full covariance, rank-one + rank-mu updates,
cumulative step-size adaptation. Suitable for the tens of parameters of an instrument design.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

__all__ = ["CMAES"]


class CMAES:
    """Covariance matrix adaptation evolution strategy (minimisation).

    Args:
        x0: initial mean, shape ``(n,)``.
        sigma: initial step size.
        popsize: population size ``lambda`` (default ``4 + floor(3 ln n)``).
        seed: RNG seed.
    """

    def __init__(
        self, x0: NDArray[np.float64], sigma: float, popsize: int | None = None, seed: int = 0
    ) -> None:
        n = len(x0)
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.mean = np.asarray(x0, dtype=float).copy()
        self.sigma = float(sigma)
        lam = popsize or 4 + int(3 * math.log(max(n, 1)))
        self.popsize = max(int(lam), 4)
        mu = self.popsize // 2
        w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.weights = w / w.sum()
        self.mu = mu
        self.mueff = 1.0 / float(np.sum(self.weights**2))
        me = self.mueff
        self.cc = (4 + me / n) / (n + 4 + 2 * me / n)
        self.cs = (me + 2) / (n + me + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + me)
        self.cmu = min(1 - self.c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
        self.damps = 1 + 2 * max(0.0, math.sqrt((me - 1) / (n + 1)) - 1) + self.cs
        self.chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)
        self.B = np.eye(n)
        self.D = np.ones(n)
        self.generation = 0
        self.best_x = self.mean.copy()
        self.best_f = math.inf

    def ask(self) -> NDArray[np.float64]:
        """Sample a population, shape ``(popsize, n)``."""
        z = self.rng.standard_normal((self.popsize, self.n))
        y = z @ (self.B * self.D).T
        return self.mean + self.sigma * y

    def tell(self, xs: NDArray[np.float64], fs: NDArray[np.float64]) -> None:
        """Update the distribution from the evaluated population."""
        fs = np.where(np.isfinite(fs), fs, np.inf)
        order = np.argsort(fs)
        if fs[order[0]] < self.best_f:
            self.best_f = float(fs[order[0]])
            self.best_x = xs[order[0]].copy()
        sel = xs[order[: self.mu]]
        old = self.mean
        self.mean = self.weights @ sel
        yw = (self.mean - old) / self.sigma
        inv_sqrt = self.B @ np.diag(1.0 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (
            inv_sqrt @ yw
        )
        g = self.generation + 1
        norm_ps = float(np.linalg.norm(self.ps))
        hsig = norm_ps / math.sqrt(1 - (1 - self.cs) ** (2 * g)) / self.chi_n < 1.4 + 2 / (
            self.n + 1
        )
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(
            self.cc * (2 - self.cc) * self.mueff
        ) * yw
        art = (sel - old) / self.sigma
        self.C = (
            (1 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
            + self.cmu * (art.T * self.weights) @ art
        )
        self.sigma *= math.exp((self.cs / self.damps) * (norm_ps / self.chi_n - 1))
        self.C = 0.5 * (self.C + self.C.T)
        d2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d2, 1e-20))
        self.generation = g
