"""GPU vs CPU benchmark of batched design evaluation and global search (Phase 7 / M7).

Run from the repository root (needs the ``gpu`` extra for the GPU rows)::

    uv run python validation/bench_gpu.py                 # full benchmark, prints markdown
    uv run python validation/bench_gpu.py --quick         # smaller batches / fewer CPU procs

Each configuration runs in its own subprocess (``JAX_PLATFORMS`` fixed before JAX starts) and
reports warm throughput (designs per second, compilation excluded):

* ``playing_frequencies_batch`` of the D whistle (14 fingerings x 1024-point search grid) at batch
  sizes 1, 64, 1024, 8192 on: CPU float64 (one process; XLA's CPU backend does not spread this
  vmap over cores), GPU float64, GPU float32; and ``N`` concurrent CPU processes (all cores) as
  the strongest CPU baseline;
* global search: jitted CMA-ES (full objective with regularisers, population evaluated as one
  vmap) generations per second at a large population, CPU vs GPU, and the float32-vs-float64
  accuracy in cents (also on the clarinet preset, reed excitation).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any

SIZES = (1, 64, 1024, 8192)


def _designs(n: int) -> Any:
    import numpy as np

    from resonant.acoustics import stack_params
    from resonant.geometry import to_params
    from resonant.hifi import sample_designs
    from resonant.presets import whistle

    p, spec = to_params(whistle())
    rng = np.random.default_rng(0)
    ds = sample_designs(p, min(n, 64), seed=int(rng.integers(1 << 30)))
    reps = -(-n // len(ds))
    ds = (ds * reps)[:n]
    return stack_params(ds), spec


def worker_throughput(args: argparse.Namespace) -> dict[str, Any]:
    import jax
    import numpy as np

    import resonant  # noqa: F401
    from resonant.acoustics import playing_frequencies_batch
    from resonant.geometry import fingering_matrix
    from resonant.physics import air_properties

    air = air_properties()
    out: dict[str, Any] = {"backend": jax.default_backend(), "rows": {}}
    for n in args.sizes:
        st, spec = _designs(n)
        fm = fingering_matrix(spec)

        def run(st: Any = st, spec: Any = spec, fm: Any = fm) -> Any:
            return playing_frequencies_batch(
                st,
                spec,
                fm,
                air,
                precision=args.precision,
                chunk_size="auto",
                max_bytes=args.max_bytes,
            )

        t0 = time.perf_counter()
        run()
        first = time.perf_counter() - t0
        if args.start_at:
            while time.time() < args.start_at:
                time.sleep(0.001)
        reps = max(1, min(5, int(2.0 / max(first / 4, 1e-3)))) if n < 1024 else 1
        t0 = time.perf_counter()
        for _ in range(reps):
            run()
        dt = (time.perf_counter() - t0) / reps
        out["rows"][str(n)] = {"first_s": first, "warm_s": dt, "designs_per_s": n / dt}
        _ = np
    out["t_end"] = time.time()
    return out


def worker_search(args: argparse.Namespace) -> dict[str, Any]:
    import jax

    import resonant  # noqa: F401
    from resonant.optimize import OptimizerSettings, optimize
    from resonant.presets import whistle_project

    proj = whistle_project("D")
    st = OptimizerSettings(
        method="cmaes",
        max_iterations=1,
        extra={
            "cmaes_backend": "jax",
            "cmaes_generations": args.gens,
            "cmaes_popsize": args.pop,
            "cmaes_block": args.gens,
            "cmaes_precision": args.precision,
        },
    )
    t0 = time.perf_counter()
    optimize(proj, st)  # includes compilation
    first = time.perf_counter() - t0
    res = optimize(proj, st)
    dt = res.info["timings"]["cmaes"]
    return {
        "backend": jax.default_backend(),
        "pop": args.pop,
        "gens": args.gens,
        "first_s": first,
        "warm_s": dt,
        "evals_per_s": args.pop * args.gens / dt,
        "best": res.loss,
        "initial": res.info["initial_loss"],
    }


def worker_accuracy(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    import resonant  # noqa: F401
    from resonant.acoustics import playing_frequencies_batch, stack_params
    from resonant.geometry import fingering_matrix, to_params
    from resonant.hifi import sample_designs
    from resonant.physics import air_properties
    from resonant.presets import clarinet, whistle

    air = air_properties()
    out: dict[str, Any] = {}
    for name, inst in (("whistle", whistle()), ("clarinet", clarinet())):
        p, spec = to_params(inst)
        st = stack_params(sample_designs(p, 256, seed=1))
        fm = fingering_matrix(spec)
        a = playing_frequencies_batch(st, spec, fm, air)
        b = playing_frequencies_batch(st, spec, fm, air, precision="float32")
        c = np.abs(1200 * np.log2(b / a))
        out[name] = {
            "n": int(c.size),
            "nan_f32": int(np.isnan(b).sum()),
            "nan_f64": int(np.isnan(a).sum()),
            "max_cents": float(np.nanmax(c)),
            "mean_cents": float(np.nanmean(c)),
        }
    return out


def spawn(mode: str, platform: str | None, *extra: str, env: dict[str, str] | None = None) -> Any:
    e = dict(os.environ)
    if platform:
        e["JAX_PLATFORMS"] = platform
    e.update(env or {})
    cmd = [sys.executable, __file__, "--worker", mode, *extra]
    return subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, text=True)


def collect(p: Any) -> Any:
    out, _ = p.communicate()
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["throughput", "search", "accuracy"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only-search", action="store_true", help="skip the throughput table")
    ap.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    ap.add_argument("--precision", default="float64")
    ap.add_argument("--max-bytes", type=float, default=4e9)
    ap.add_argument("--start-at", type=float, default=0.0)
    ap.add_argument("--pop", type=int, default=1024)
    ap.add_argument("--gens", type=int, default=4)
    args = ap.parse_args()
    if args.worker:
        fn = {
            "throughput": worker_throughput,
            "search": worker_search,
            "accuracy": worker_accuracy,
        }[args.worker]
        print(json.dumps(fn(args)))
        return

    sizes = [1, 64, 1024] if args.quick else list(SIZES)
    sz = [str(s) for s in sizes]
    ncpu = os.cpu_count() or 1
    res: dict[str, Any] = {}
    multi = c1 = 0.0
    nproc = 0
    if not args.only_search:
        for label, plat, prec in (
            ("cpu f64 (1 process)", "cpu", "float64"),
            ("cpu f32 (1 process)", "cpu", "float32"),
            ("gpu f64", None, "float64"),
            ("gpu f32", None, "float32"),
        ):
            mb = "1e9" if plat == "cpu" else "4e9"
            res[label] = collect(
                spawn("throughput", plat, "--precision", prec, "--sizes", *sz, "--max-bytes", mb)
            )
        # all cores: ncpu processes, each handling `per` designs concurrently
        nproc = min(ncpu, 8 if args.quick else 32)
        per = 128
        start = time.time() + 60.0 + 4.0 * nproc
        procs = [
            spawn("throughput", "cpu", "--sizes", str(per), "--start-at", str(start), "--max-bytes", "1e9",
                  env={"XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false", "OMP_NUM_THREADS": "1"})
            for _ in range(nproc)
        ]  # fmt: skip
        outs = [collect(p) for p in procs]
        wall = max(o["t_end"] for o in outs) - start
        multi = nproc * per / wall
        c1 = res["cpu f64 (1 process)"]["rows"][sz[-1]]["designs_per_s"]
    pop = 256 if args.quick else 1024
    gens = 2 if args.quick else 4
    s_cpu = collect(spawn("search", "cpu", "--pop", str(pop), "--gens", str(gens)))
    s_gpu = collect(spawn("search", None, "--pop", str(pop), "--gens", str(gens)))
    s_g32 = collect(
        spawn("search", None, "--pop", str(pop), "--gens", str(gens), "--precision", "float32")
    )
    acc = collect(spawn("accuracy", None))

    if res:
        print("## Batched playing_frequencies (D whistle, 14 notes), designs/s, warm\n")
        print("| batch | " + " | ".join(res) + " |")
        print("|---|" + "---|" * len(res))
        for s in sz:
            row = " | ".join(f"{r['rows'][s]['designs_per_s']:.0f}" for r in res.values())
            print(f"| {s} | {row} |")
        print(f"\n{nproc} concurrent CPU processes (f64): {multi:.0f} designs/s total")
        g64 = res["gpu f64"]["rows"][sz[-1]]["designs_per_s"]
        g32 = res["gpu f32"]["rows"][sz[-1]]["designs_per_s"]
        print(f"\nSpeedup at batch {sz[-1]} vs 1 CPU process (f64): "
              f"GPU f64 {g64 / c1:.1f}x, GPU f32 {g32 / c1:.1f}x")  # fmt: skip
        print(f"Speedup vs {nproc} concurrent CPU processes: "
              f"GPU f64 {g64 / multi:.1f}x, GPU f32 {g32 / multi:.1f}x")  # fmt: skip
    print(f"\n## CMA-ES (jitted, full objective), pop {pop}, {gens} generations, warm\n")
    for k, s in (("cpu f64", s_cpu), ("gpu f64", s_gpu), ("gpu f32", s_g32)):
        print(f"- {k}: {s['evals_per_s']:.0f} evaluations/s ({s['warm_s']:.2f} s, "
              f"first call incl. compile {s['first_s']:.1f} s); loss {s['initial']:.1f} -> {s['best']:.2f}")  # fmt: skip
    print(f"- global-search speedup vs CPU f64: GPU f64 {s_gpu['evals_per_s'] / s_cpu['evals_per_s']:.1f}x, "
          f"GPU f32 {s_g32['evals_per_s'] / s_cpu['evals_per_s']:.1f}x")  # fmt: skip
    print("\n## float32 vs float64 playing frequencies (cents)\n")
    for k, a in acc.items():
        print(f"- {k}: n={a['n']}, max {a['max_cents']:.4g}, mean {a['mean_cents']:.3g}, "
              f"NaN f32/f64: {a['nan_f32']}/{a['nan_f64']}")  # fmt: skip


if __name__ == "__main__":
    main()
