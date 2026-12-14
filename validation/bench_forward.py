"""Forward-model benchmarks (CPU unless a CUDA jaxlib is installed).

Run from the repository root::

    uv run python validation/bench_forward.py

Measures, for the D whistle preset (S = 1 frustum, H = 6 holes, N = 14 fingerings):

* jit-compiled input impedance of all fingerings on 2000 frequencies, per design;
* the same, ``vmap``-ped over a batch of perturbed designs (throughput);
* ``playing_frequencies`` (grid scan 1024 points + Newton) per design, its gradient, and a
  vmapped batch;
* a longer bore (S = 40 frusta, H = 10 holes) for scaling.

Times are medians over repeated calls after compilation (``block_until_ready``).
"""

from __future__ import annotations

import os
import platform
import statistics
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import resonant  # noqa: F401
from resonant.acoustics import input_impedance_batch, playing_frequencies
from resonant.geometry import fingering_matrix, to_params
from resonant.physics import air_properties
from resonant.presets import whistle


def timeit(fn: Callable[[], Any], repeat: int = 20) -> tuple[float, float]:
    """(compile+first call seconds, median seconds of subsequent calls)."""
    t0 = time.perf_counter()
    jax.block_until_ready(fn())
    first = time.perf_counter() - t0
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append(time.perf_counter() - t0)
    return first, statistics.median(ts)


def batch_of(p: Any, n: int, seed: int = 0) -> Any:
    rng = np.random.default_rng(seed)
    designs = []
    for _ in range(n):
        dx = jnp.asarray(rng.normal(0.0, 1e-3, p.hole_x.shape))
        dr = jnp.asarray(rng.normal(0.0, 1e-4, p.hole_radius.shape))
        designs.append(
            p._replace(
                hole_x=p.hole_x + dx,
                hole_radius=p.hole_radius + dr,
                hole_inner_radius=p.hole_inner_radius + dr,
            )
        )
    return jax.tree.map(lambda *a: jnp.stack(a), *designs)


def main() -> None:
    air = air_properties()
    inst = whistle("D")
    p, spec = to_params(inst)
    fm = fingering_matrix(spec)
    freqs = jnp.linspace(50.0, 5000.0, 2000)
    print(f"jax {jax.__version__}, backend {jax.default_backend()}, devices {jax.devices()}")
    print(f"CPU: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores")
    print("| benchmark | compile + first call (s) | time per call | per design |")
    print("|---|---|---|---|")

    zfun = jax.jit(input_impedance_batch)
    first, t = timeit(lambda: zfun(p, fm, freqs, air))
    print(
        f"| Z(f): 1 design, 14 fingerings x 2000 freqs | {first:.2f} | {t * 1e3:.2f} ms | "
        f"{t * 1e3:.2f} ms |"
    )
    for nb in (16, 128):
        pb = batch_of(p, nb)
        vfun = jax.jit(jax.vmap(input_impedance_batch, in_axes=(0, None, None, None)))
        first, t = timeit(lambda pb=pb, vfun=vfun: vfun(pb, fm, freqs, air), repeat=5)
        print(
            f"| Z(f): vmap over {nb} designs | {first:.2f} | {t * 1e3:.1f} ms | "
            f"{t / nb * 1e3:.2f} ms ({nb / t:.0f} designs/s) |"
        )

    first, t = timeit(lambda: playing_frequencies(p, spec, fm, air))
    print(f"| playing_frequencies: 14 notes | {first:.2f} | {t * 1e3:.2f} ms | {t * 1e3:.2f} ms |")

    loss = jax.jit(lambda q: jnp.sum(playing_frequencies(q, spec, fm, air)))
    gfun = jax.jit(jax.value_and_grad(lambda q: jnp.sum(playing_frequencies(q, spec, fm, air))))
    _ = loss
    first, t = timeit(lambda: gfun(p))
    print(
        f"| value_and_grad of sum(playing_frequencies) | {first:.2f} | {t * 1e3:.2f} ms | "
        f"{t * 1e3:.2f} ms |"
    )
    nb = 64
    pb = batch_of(p, nb)
    vpf = jax.jit(jax.vmap(lambda q: playing_frequencies(q, spec, fm, air)))
    first, t = timeit(lambda: vpf(pb), repeat=5)
    print(
        f"| playing_frequencies: vmap over {nb} designs | {first:.2f} | {t * 1e3:.1f} ms | "
        f"{t / nb * 1e3:.2f} ms ({nb / t:.0f} designs/s) |"
    )

    # Larger problem: 40 frusta, 10 holes.
    s_big, h_big = 40, 10
    xs = jnp.linspace(0.0, 0.6, s_big + 1)
    r = jnp.linspace(7e-3, 9e-3, s_big + 1)
    hx = jnp.linspace(0.25, 0.55, h_big)
    z = jnp.zeros(h_big)
    pbig = p._replace(
        bore_x=xs,
        bore_r0=r[:-1],
        bore_r1=r[1:],
        hole_x=hx,
        hole_radius=z + 3e-3,
        hole_inner_radius=z + 3e-3,
        hole_chimney=z + 4e-3,
        hole_tilt=z,
        hole_azimuth=z,
        hole_pad_height=z,
        hole_pad_radius=z,
    )
    fbig = jnp.asarray(np.tril(np.ones((14, h_big)))[:, ::-1].copy())
    first, t = timeit(lambda: zfun(pbig, fbig, freqs, air))
    print(
        f"| Z(f): S=40, H=10, 14 fingerings x 2000 freqs | {first:.2f} | {t * 1e3:.2f} ms | "
        f"{t * 1e3:.2f} ms |"
    )


if __name__ == "__main__":
    main()
