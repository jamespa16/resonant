from __future__ import annotations

import os
from pathlib import Path

# The suite runs in parallel under pytest-xdist (``-n auto`` in pyproject.toml). These must be
# set before JAX initialises a backend, so they come before any import of jax/resonant.
_WORKERS = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "0") or 0)
if _WORKERS:
    # Workers run JAX on the CPU: the GPU global search allocates several GB per process, and
    # a dozen workers sharing one card run out of memory (failing, segfaulting or hanging).
    # GPU tests (marker ``gpu``) run serially: ``pytest -m gpu``. Setting RESONANT_PLATFORM
    # yourself overrides this.
    os.environ.setdefault("RESONANT_PLATFORM", "cpu")
    # Split the cores between workers instead of every worker using all of them.
    _threads = str(max(1, (os.cpu_count() or 1) // _WORKERS))
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_var, _threads)
# Allocate GPU memory on demand rather than reserving 75% of the card up front.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import gc  # noqa: E402
from collections.abc import Iterator  # noqa: E402

import jax  # noqa: E402
import pytest  # noqa: E402

import resonant  # noqa: E402, F401  (enables jax x64)
from resonant.acoustics.batch import default_gpu  # noqa: E402
from resonant.geometry import Instrument  # noqa: E402
from resonant.presets import whistle  # noqa: E402

# Persistent XLA compilation cache: later runs (and other workers) reuse compiled kernels
# instead of re-compiling every jitted objective.
jax.config.update(
    "jax_compilation_cache_dir",
    os.environ.get(
        "RESONANT_TEST_JAX_CACHE", str(Path(__file__).parent.parent / ".pytest_cache" / "jax")
    ),
)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.2)


def pytest_xdist_auto_num_workers(config: pytest.Config) -> int | None:
    """Stay in one process for GPU runs (``-m gpu``) and for individually named tests."""
    if "gpu" in (config.option.markexpr or ""):
        return 0
    args = config.args
    if args and all("::" in a for a in args):
        return 0
    return None  # xdist's default: one worker per physical core


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if default_gpu() is not None:
        return
    reason = (
        "GPU test: run serially with `pytest -m gpu`"
        if _WORKERS
        else "no GPU (or RESONANT_PLATFORM=cpu)"
    )
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(autouse=True, scope="module")
def _release_jax_memory() -> Iterator[None]:
    """Free compiled JAX programs after each module.

    A worker otherwise keeps every executable it has compiled for the whole session; with one
    worker per core on a 16 GB machine (a GitHub runner) that runs out of memory. Re-compiles
    in later modules mostly hit the persistent compilation cache configured above.
    """
    yield
    jax.clear_caches()
    gc.collect()


@pytest.fixture
def d_whistle() -> Instrument:
    return whistle("D")
