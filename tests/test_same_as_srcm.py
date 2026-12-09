"""srcm-lite and the author's development code (srcm 1.7.1) give identical hybrid runs for the same seed.
Skipped when srcm is not installed."""
import numpy as np
import pytest

srcm = pytest.importorskip("srcm")
import srcm_lite  # noqa: E402
from systems import CASES  # noqa: E402


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("seed", [0, 7])
def test_identical_hybrid_runs(name, seed):
    build, kw = CASES[name]
    full, fmeta = build(srcm.SRCMModel).run(mode="hybrid", seed=seed, progress=False, **kw)
    lite, lmeta = build(srcm_lite.SRCMModel).run(mode="hybrid", seed=seed, **kw)
    assert np.array_equal(full.ssa, lite.ssa)
    assert np.array_equal(full.pde, lite.pde)
    assert np.array_equal(full.balance, lite.balance)
    assert fmeta["cleanup"]["species"] == lmeta["cleanup"]["species"]


@pytest.mark.parametrize("name", list(CASES))
def test_identical_ensemble_means(name):
    build, kw = CASES[name]
    full, _ = build(srcm.SRCMModel).run(mode="hybrid", repeats=3, output="mean", progress=False, **kw)
    lite, _ = build(srcm_lite.SRCMModel).run(mode="hybrid", repeats=3, output="mean", progress=False, **kw)
    assert np.array_equal(full.ssa, lite.ssa) and np.array_equal(full.pde, lite.pde)
