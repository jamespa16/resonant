"""Optimizer stack: global search (multi-start / CMA-ES) then gradient refinement.

Stages are selected by ``settings.method``: ``"auto"`` (the default; see
:func:`resonant.optimize.settings.resolve_method`: float32 CMA-ES on the GPU then L-BFGS when a
GPU is present, L-BFGS alone on CPU) or a ``"+"``-joined list:

* ``"multistart"`` (implied by ``n_starts > 1``): ``n_starts`` short L-BFGS runs from the
  initial ``theta`` and random perturbations of it (``extra["multistart_sigma"]``, 0.5); the best
  one continues.
* ``"cmaes"``: CMA-ES from the current best (``extra["cmaes_sigma"]`` 0.3,
  ``extra["cmaes_generations"]`` 40, ``extra["cmaes_popsize"]``); the population is evaluated
  with ``jax.vmap`` over designs.
* ``"de"``: jitted differential evolution (same budget keys as CMA-ES; ``extra["cmaes_popsize"]``
  default 10 n). With ``extra["cmaes_backend"] = "jax"`` (or ``"auto"``: when JAX's default
  device is a GPU) CMA-ES runs as blocks of ``extra["cmaes_block"]`` (10) generations under
  ``lax.scan``; progress callbacks then fire after each block. ``extra["cmaes_precision"] =
  "float32"`` runs that population stage in single precision (about 20x faster on consumer GPUs
  whose float64 rate is 1/64; the loss is only used for ranking, and the best point is
  re-evaluated in float64 by the local stages that follow).
* ``"lbfgs"`` (default local stage): SciPy L-BFGS-B on the jitted JAX value-and-gradient, with
  Adam (optax) as a fallback when L-BFGS stops abnormally without converging.
* ``"adam"``: Adam only (``extra["adam_lr"]``, 0.02).

Bounds are built into the parameterization; other constraints are smooth penalties of the
objective. Every iteration (L-BFGS iteration, CMA-ES generation, Adam step) appends the current
best loss to the history and calls ``callback(iteration, loss)``; returning ``True`` cancels and
the best design so far is returned (``info["cancelled"] = True``). To resume, pass the saved
``info["theta"]`` as ``initial_theta`` (same project / settings), or optimise the saved project
again (its instrument is the new starting point).
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from resonant.optimize.cmaes import CMAES
from resonant.optimize.objective import Objective
from resonant.optimize.parameterization import Parameterization
from resonant.optimize.result import OptimizationResult
from resonant.optimize.settings import OptimizerSettings, resolve_method

if TYPE_CHECKING:
    from resonant.geometry.fingering import Fingering, FingeringChart
    from resonant.geometry.instrument import Instrument
    from resonant.project import Project

__all__ = ["ProgressCallback", "optimize"]

ProgressCallback = Callable[[int, float], bool | None]
"""``callback(iteration, loss)``; returning ``True`` requests cancellation."""


class _Cancelled(Exception):
    pass


class _Tracker:
    """Best-so-far bookkeeping, history and cancellation."""

    def __init__(self, obj: Objective, callback: ProgressCallback | None) -> None:
        self.obj = obj
        self.callback = callback
        self.best_f = math.inf
        self.best_x: NDArray[np.float64] | None = None
        self.history: list[float] = []
        self.iteration = 0
        self.cancelled = False

    def best(self) -> NDArray[np.float64] | None:
        """Best point so far (a method, so callers re-read it after a stage)."""
        return self.best_x

    def stopped(self) -> bool:
        """Whether the callback cancelled (a method, so callers re-read it after a stage)."""
        return self.cancelled

    def offer(self, x: NDArray[np.float64], f: float) -> None:
        if math.isfinite(f) and f < self.best_f:
            self.best_f = f
            self.best_x = np.array(x, dtype=float)

    def fg(self, x: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        f, g = self.obj.value_and_grad(x)
        self.offer(x, f)
        return f, g

    def step(self, f: float | None = None) -> None:
        self.iteration += 1
        loss = self.best_f if f is None else min(f, self.best_f)
        self.history.append(float(loss))
        if self.callback is not None and self.callback(self.iteration, float(loss)):
            self.cancelled = True
            raise _Cancelled


def _lbfgs(tr: _Tracker, x0: NDArray[np.float64], maxiter: int) -> tuple[bool, str]:
    from scipy.optimize import minimize

    def cb(intermediate_result: Any) -> None:
        tr.step(float(intermediate_result.fun))

    res = minimize(
        tr.fg,
        x0,
        jac=True,
        method="L-BFGS-B",
        callback=cb,
        options={"maxiter": int(maxiter), "maxcor": 20, "ftol": 1e-12, "gtol": 1e-9},
    )
    ok = bool(res.success) or res.status == 1  # converged or iteration limit
    return ok, str(res.message)


def _local(tr: _Tracker, x0: NDArray[np.float64], budget: int, lr: float) -> str:
    """L-BFGS with restarts from the best point after abnormal stops; Adam as the fallback."""
    start_iter = tr.iteration
    x = x0
    message = ""
    stalls = 0
    while tr.iteration - start_iter < budget:
        f_before = tr.best_f
        ok, message = _lbfgs(tr, x, budget - (tr.iteration - start_iter))
        if ok:
            break
        # abnormal line-search stop: restart with fresh curvature memory if it made progress
        x = tr.best_x if tr.best_x is not None else x
        if tr.best_f > f_before - 1e-6 * max(abs(f_before), 1e-12):
            stalls += 1
            if stalls >= 2:
                remaining = budget - (tr.iteration - start_iter)
                if remaining > 0:
                    _adam(tr, x, remaining, lr)
                    message += " (Adam fallback)"
                break
    return message


def _adam(tr: _Tracker, x0: NDArray[np.float64], steps: int, lr: float) -> None:
    import jax.numpy as jnp
    import optax

    opt = optax.adam(lr)
    x = jnp.asarray(x0)
    state = opt.init(x)
    for _ in range(int(steps)):
        f, g = tr.fg(np.asarray(x))
        updates, state = opt.update(jnp.asarray(g), state, x)
        x = optax.apply_updates(x, updates)
        tr.step(f)


def _pop_jax(
    tr: _Tracker,
    x0: NDArray[np.float64],
    settings: OptimizerSettings,
    obj: Objective,
    kind: str,
) -> None:
    """CMA-ES / DE in jitted blocks of generations on the default device."""
    from resonant.optimize.jaxpop import cmaes_blocks, de_blocks

    ex = settings.extra
    run = cmaes_blocks if kind == "cmaes" else de_blocks
    gens = int(ex.get("cmaes_generations", 40))
    fn, args = obj.batch_fn()
    f32 = str(ex.get("cmaes_precision", "float64")) == "float32"
    ctx = jax.enable_x64(False) if f32 else contextlib.nullcontext()
    with ctx:
        if f32:  # explore in float32 (fast on consumer GPUs); later local stages stay float64
            args = jax.tree.map(
                lambda a: (
                    jnp.asarray(a, dtype=jnp.float32)
                    if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating)
                    else a
                ),
                args,
            )
        for best_x, best_f, hist in run(
            fn,
            args,
            x0,
            float(ex.get("cmaes_sigma", 0.3)),
            popsize=ex.get("cmaes_popsize"),
            generations=gens,
            block=int(ex.get("cmaes_block", 10)),
            seed=settings.seed,
        ):
            lam = ex.get("cmaes_popsize") or (
                4 + int(3 * math.log(max(len(x0), 1))) if kind == "cmaes" else 10 * len(x0)
            )
            obj.n_evaluations += len(hist) * int(lam)
            tr.offer(best_x, best_f)
            for h in hist:
                tr.step(h)


def _use_jax_pop(settings: OptimizerSettings) -> bool:
    """``extra["cmaes_backend"]``: ``"numpy"`` (default), ``"jax"`` or ``"auto"`` (jax on GPU)."""
    mode = str(settings.extra.get("cmaes_backend", "numpy"))
    if mode == "auto":
        import jax

        return jax.default_backend() != "cpu"
    return mode == "jax"


def _cmaes(
    tr: _Tracker, x0: NDArray[np.float64], settings: OptimizerSettings, obj: Objective
) -> None:
    ex = settings.extra
    if _use_jax_pop(settings):
        _pop_jax(tr, x0, settings, obj, "cmaes")
        return
    es = CMAES(
        x0,
        float(ex.get("cmaes_sigma", 0.3)),
        popsize=ex.get("cmaes_popsize"),
        seed=settings.seed,
    )
    for _ in range(int(ex.get("cmaes_generations", 40))):
        xs = es.ask()
        fs = obj.batch_value(xs)
        es.tell(xs, fs)
        i = int(np.argmin(fs))
        tr.offer(xs[i], float(fs[i]))
        tr.step()


def optimize(
    project: Project,
    settings: OptimizerSettings | None = None,
    callback: ProgressCallback | None = None,
    *,
    initial_theta: Any = None,
    instrument: Instrument | None = None,
) -> OptimizationResult:
    """Optimise ``project.instrument`` (or a rule-of-thumb initial guess) to meet the targets.

    Args:
        project: targets, conditions, starting geometry (``None``: :func:`initial_design`).
        settings: overrides ``project.optimizer`` when given.
        callback: progress hook ``callback(iteration, loss) -> bool | None``; ``True`` cancels.
        initial_theta: resume from a saved ``info["theta"]`` (also read from
            ``settings.extra["initial_theta"]``); must match the parameterization.
        instrument: starting geometry overriding ``project.instrument``.

    Returns:
        :class:`OptimizationResult` with the best instrument, per-note cents errors, the loss
        history and ``info`` (``timings``, ``n_evaluations``, ``n_iterations``, ``terms``,
        ``theta``, ``theta_names``, ``cancelled``, ``message``, ``max_abs_cents``,
        ``within_tolerance``, ``initial_loss``, ``initial_pitch_errors_cents``).
    """
    from resonant.optimize.initial import initial_design

    t_start = time.perf_counter()
    settings = resolve_method(settings or project.optimizer)
    inst = instrument or project.instrument
    if inst is None:
        inst = initial_design(project.targets, conditions=project.conditions)
    _sync_timbre_term(project)
    design = settings.design_fingerings and inst.n_holes > 0
    start_chart = inst.fingerings
    if design:  # seed: charted fingerings where they exist, a search on this geometry elsewhere
        inst = inst.model_copy(update={"fingerings": _propose_chart(inst, project, settings)})
    par = Parameterization(inst, project.targets, settings)
    # with design on, the chart is data from the start so later charts reuse the compilation
    obj = Objective(project, par, settings, chart=inst.fingerings if design else None)
    theta_init = initial_theta
    if theta_init is None:
        theta_init = settings.extra.get("initial_theta")
    x0 = par.theta0 if theta_init is None else np.asarray(theta_init, dtype=float)
    if x0.shape != (par.size,):
        raise ValueError(f"initial_theta has shape {x0.shape}, expected ({par.size},)")
    t0 = time.perf_counter()
    first = obj.evaluate(x0)  # compiles value+grad
    t_compile = time.perf_counter() - t0
    tr = _Tracker(obj, callback)
    tr.offer(x0, first["loss"])
    stages = [s.strip().lower() for s in settings.method.split("+") if s.strip()]
    if settings.n_starts > 1 and "multistart" not in stages:
        stages.insert(0, "multistart")
    if not any(s in ("lbfgs", "adam") for s in stages):
        stages.append("lbfgs")
    unknown = set(stages) - {"multistart", "cmaes", "de", "lbfgs", "adam"}
    if unknown:
        raise ValueError(f"unknown optimizer stage(s) {sorted(unknown)} in {settings.method!r}")
    timings: dict[str, float] = {"setup": t0 - t_start, "compile": t_compile}
    message = ""
    rng = np.random.default_rng(settings.seed)
    lr = float(settings.extra.get("adam_lr", 0.02))
    try:
        if par.size == 0:
            stages = []
        for stage in stages:
            ts = time.perf_counter()
            start = tr.best_x if tr.best_x is not None else x0
            if stage == "multistart":
                sigma = float(settings.extra.get("multistart_sigma", 0.5))
                budget = max(10, settings.max_iterations // (2 * max(settings.n_starts, 1)))
                for k in range(settings.n_starts):
                    xs = start if k == 0 else start + sigma * rng.standard_normal(par.size)
                    _lbfgs(tr, xs, budget)
            elif stage == "cmaes":
                _cmaes(tr, start, settings, obj)
            elif stage == "de":
                _pop_jax(tr, start, settings, obj, "de")
            elif stage == "lbfgs":
                message = _local(tr, start, settings.max_iterations, lr)
            elif stage == "adam":
                _adam(tr, start, settings.max_iterations, lr)
                message = "adam finished"
            timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - ts
    except _Cancelled:
        message = "cancelled"
    best = tr.best_x if tr.best_x is not None else x0
    chart = inst.fingerings
    rounds: list[dict[str, Any]] = []
    n_eval_extra = 0
    n_eval_base = obj.n_evaluations
    if design and not tr.cancelled and par.size > 0:
        ts = time.perf_counter()
        best, chart, obj, rounds, n_eval_extra = _design_fingerings(
            tr, project, settings, par, obj, best, lr
        )
        timings["fingerings"] = time.perf_counter() - ts
        if tr.stopped():
            message = "cancelled"
    final = obj.evaluate(best)
    names = par.spec.note_names
    cents = {n: float(c) for n, c in zip(names, final["cents"], strict=True)}
    init_cents = {n: float(c) for n, c in zip(names, first["cents"], strict=True)}
    finite = [abs(c) for c in cents.values() if math.isfinite(c)]
    within = all(
        math.isfinite(c) and abs(c) <= project.targets.tolerance(n)
        for n, c in cents.items()
        if n not in obj.untargeted_notes
    )
    timings["total"] = time.perf_counter() - t_start
    info: dict[str, Any] = {
        "method": "+".join(stages),
        "message": message,
        "cancelled": tr.cancelled,
        "timings": timings,
        "n_evaluations": n_eval_base + n_eval_extra,
        "n_iterations": tr.iteration,
        "terms": final["terms"],
        "weights": obj.weights,
        "theta": [float(v) for v in best],
        "theta_names": list(par.names),
        "initial_loss": first["loss"],
        "initial_pitch_errors_cents": init_cents,
        "max_abs_cents": max(finite) if finite else math.nan,
        "within_tolerance": within,
        "untargeted_notes": obj.untargeted_notes,
    }
    if design:
        before = {f.note: (f.pattern, f.resonance) for f in start_chart.fingerings}
        info["fingering_rounds"] = rounds
        info["fingerings_changed"] = [
            f.note for f in chart.fingerings if before.get(f.note) != (f.pattern, f.resonance)
        ]
    return OptimizationResult(
        instrument=par.instrument(best).model_copy(update={"fingerings": chart}),
        loss=final["loss"],
        pitch_errors_cents=cents,
        history=tr.history,
        info=info,
    )


def _propose_chart(
    inst: Instrument, project: Project, settings: OptimizerSettings, *, keep_charted: bool = True
) -> FingeringChart:
    """:func:`design_chart` with the ``extra["fingering_*"]`` options.

    ``keep_charted`` keeps every charted target note as it is (the seed chart only searches for
    notes the chart lacks); otherwise only ``extra["fixed_fingerings"]`` are kept.
    """
    from resonant.optimize.fingerings import design_chart

    ex = settings.extra
    keep = set(ex.get("fixed_fingerings", ()))
    if keep_charted:
        keep |= set(inst.fingerings.note_names)
    max_res = ex.get("fingering_max_resonance")
    return design_chart(
        inst,
        project.targets,
        project.conditions,
        complexity_weight=float(ex.get("fingering_complexity_weight", 1.0)),
        max_resonance=None if max_res is None else int(max_res),
        max_forks=int(ex.get("fingering_max_forks", 2)),
        half_holes=bool(ex.get("fingering_half_holes", True)),
        keep=sorted(keep),
    )


def _fkey(f: Fingering) -> tuple[str, int]:
    return f.pattern.replace("|", "").replace(" ", ""), f.resonance


def _design_fingerings(
    tr: _Tracker,
    project: Project,
    settings: OptimizerSettings,
    par: Parameterization,
    obj: Objective,
    x: NDArray[np.float64],
    lr: float,
) -> tuple[NDArray[np.float64], FingeringChart, Objective, list[dict[str, Any]], int]:
    """Alternate fingering search and local geometry refinement (``design_fingerings``).

    Each round proposes the best chart for the current geometry (:func:`_propose_chart`),
    refines the geometry for it with the local stage, and accepts it when the score
    ``loss + w_pitch * complexity_weight * mean complexity`` drops. It stops at the first
    rejected or already-seen proposal, or on cancellation (keeping the last accepted chart).
    All objectives share ``par``'s layout, so changing the chart does not recompile.

    Returns:
        ``(theta, chart, objective, rounds, evaluations)``: the accepted design, its chart and
        objective, one record per round, and the evaluations spent in the rounds.
    """
    from resonant.optimize.fingerings import chart_complexity

    ex = settings.extra
    cw = float(ex.get("fingering_complexity_weight", 1.0))
    w_pitch = float(obj.weights.get("pitch", 1.0))
    n_rounds = int(ex.get("fingering_rounds", 4))
    budget = int(ex.get("fingering_iterations", max(50, settings.max_iterations // 2)))
    targeted = [n for n in par.spec.note_names if n not in obj.untargeted_notes]

    def penalty(c: FingeringChart) -> float:
        return w_pitch * cw * chart_complexity(c, targeted)

    chart = par.instrument(x).fingerings
    loss = tr.best_f
    seen = {tuple(map(_fkey, chart.fingerings))}
    rounds: list[dict[str, Any]] = []
    n_eval = 0
    for _ in range(n_rounds):
        geom = par.instrument(x).model_copy(update={"fingerings": chart})
        prop = _propose_chart(geom, project, settings, keep_charted=False)
        k = tuple(map(_fkey, prop.fingerings))
        if k in seen:
            break
        seen.add(k)
        new = Objective(project, par, settings, chart=prop)
        tr.obj, tr.best_f, tr.best_x = new, math.inf, None
        try:
            tr.offer(x, new.evaluate(x)["loss"])
            _local(tr, x, budget, lr)
        except _Cancelled:
            pass
        finally:
            n_eval += new.n_evaluations
        bx = tr.best()
        if tr.stopped() or bx is None:
            break
        accepted = tr.best_f + penalty(prop) < loss + penalty(chart)
        rounds.append(
            {
                "changes": [
                    f"{a.note}: {a.pattern} r{a.resonance} -> {b.pattern} r{b.resonance}"
                    for a, b in zip(chart.fingerings, prop.fingerings, strict=True)
                    if _fkey(a) != _fkey(b)
                ],
                "loss": tr.best_f,
                "complexity": chart_complexity(prop, targeted),
                "accepted": accepted,
            }
        )
        if not accepted:
            break
        x, chart, obj, loss = bx, prop, new, tr.best_f
    tr.obj, tr.best_f, tr.best_x = obj, loss, x
    return x, chart, obj, rounds, n_eval


def _sync_timbre_term(project: Project) -> None:
    """Include the timbre objective only when a timbre control is away from neutral.

    ``resonant.metrics`` registers its ``timbre`` term through :func:`register_term`. The
    term is skipped for neutral targets to avoid its extra JIT compile (~25 s).
    """
    from resonant.optimize.objective import unregister_term

    t = project.targets.timbre
    active = t.weight > 0 and any(v != 0.0 for v in (t.brightness, t.reediness, t.resistance))
    if active:
        from resonant.metrics import register_with_optimizer

        register_with_optimizer()
    else:
        unregister_term("timbre")
