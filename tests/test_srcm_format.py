"""srcm-lite's results, metadata and files are srcm 1.7.1's: the same containers and shapes,
files each library can read from the other, the same analysis numbers.
Skipped when srcm is not installed."""
import numpy as np
import pytest

srcm = pytest.importorskip("srcm")
from srcm.analysis import tools  # noqa: E402
from srcm.result import ResultsIO as SrcmIO  # noqa: E402

import srcm_lite  # noqa: E402
from srcm_lite import ResultsIO as LiteIO  # noqa: E402
from systems import CASES  # noqa: E402

BUILD, KW = CASES["sis"]
KW = {**KW, "total_time": 1.0}
ARRAYS = ("time", "ssa", "pde", "balance", "final_ssa", "final_pde", "t_final")


def both(mode, output, repeats=2, seed=0):
    full = BUILD(srcm.SRCMModel).run(mode=mode, output=output, repeats=repeats, seed=seed,
                                     progress=False, **KW)
    lite = BUILD(srcm_lite.SRCMModel).run(mode=mode, output=output, repeats=repeats, seed=seed,
                                          progress=False, **KW)
    return full, lite


def same_shape(a, b):
    """Same container name, the same arrays with the same shapes and kinds of number."""
    assert type(a).__name__ == type(b).__name__
    for name in ARRAYS:
        x, y = getattr(a, name, None), getattr(b, name, None)
        assert (x is None) == (y is None), name
        if x is not None and not np.isscalar(x):
            assert x.shape == y.shape, name
            assert x.dtype.kind == y.dtype.kind, (name, x.dtype, y.dtype)
    assert a.domain.to_metadata() == b.domain.to_metadata()
    assert getattr(a, "kind", None) == getattr(b, "kind", None)


@pytest.mark.parametrize("output", ["single", "mean", "trajectories", "final"])
@pytest.mark.parametrize("mode", ["hybrid", "ssa"])
def test_same_containers_and_shapes(mode, output):
    (full, _), (lite, _) = both(mode, output)
    same_shape(full, lite)
    if mode == "hybrid":                 # the hybrid is bit-identical; the SSA records differently
        for name in ARRAYS:
            x = getattr(full, name, None)
            if x is not None:
                assert np.array_equal(x, getattr(lite, name)), name


@pytest.mark.parametrize("mode", ["hybrid", "ssa"])
def test_same_metadata(mode):
    (_, fmeta), (_, lmeta) = both(mode, "mean")
    fmeta.pop("developer")               # srcm's record of its developer options; lite has none
    for key, value in fmeta.items():
        assert lmeta[key] == value, key


@pytest.mark.parametrize("output", ["single", "mean", "trajectories", "final"])
@pytest.mark.parametrize("mode", ["hybrid", "ssa"])
def test_files_are_interchangeable(tmp_path, mode, output):
    (full, fmeta), (lite, lmeta) = both(mode, output)
    SrcmIO.save(full, tmp_path / "srcm.npz", meta=fmeta, verbose=False)
    LiteIO.save(lite, tmp_path / "lite.npz", meta=lmeta, verbose=False)
    with np.load(tmp_path / "srcm.npz", allow_pickle=True) as f, np.load(tmp_path / "lite.npz") as g:
        assert set(f.files) == set(g.files)
        for key in f.files:
            if key not in ("species", "meta_json"):   # species: srcm writes an object array
                assert f[key].shape == g[key].shape and f[key].dtype.kind == g[key].dtype.kind, key
    # each library reads the other's file and gets what the other saved
    for reader, path, original, meta in ((SrcmIO, "lite.npz", lite, lmeta), (LiteIO, "srcm.npz", full, fmeta)):
        back, back_meta = reader.load(tmp_path / path)
        assert type(back).__name__ == type(original).__name__
        assert list(back.species) == list(original.species)
        assert back.domain.to_metadata() == original.domain.to_metadata()
        assert back_meta.get("cleanup") == meta.get("cleanup")
        for name in ARRAYS:              # (a pure SSA run comes back with a zero PDE, in both)
            x = getattr(original, name, None)
            if x is not None:
                assert np.array_equal(getattr(back, name), x), name


def test_pde_model_matches_srcm():
    """Same RK4 and stencil: equal to round-off. srcm records one time fewer
    (arange(0, T, dt)); srcm-lite records the hybrid's times."""
    L, K, T, dt = 20.0, 80, 2.0, 0.01
    x0 = np.linspace(0.0, L, K)
    init = {"S": 40 - 5 * np.exp(-((x0 - 10) ** 2)), "I": 5 * np.exp(-((x0 - 10) ** 2))}

    def fn(S, I, x):  # noqa: E741
        return (-0.05 * S * I + 0.5 * I, 0.05 * S * I - 0.5 * I)
    full, fmeta = srcm.PDEModel(["S", "I"]).diffusion(S=0.1, I=0.1).pde(fn).run(
        L=L, K=K, total_time=T, dt=dt, init=init)
    lite, lmeta = srcm_lite.PDEModel(["S", "I"]).diffusion(S=0.1, I=0.1).pde(fn).run(
        L=L, K=K, total_time=T, dt=dt, init=init)
    n = full.time.shape[0]
    assert type(full).__name__ == type(lite).__name__
    assert lite.domain.to_metadata() == full.domain.to_metadata()
    assert np.array_equal(lite.time[:n], full.time) and lite.time.shape[0] == n + 1
    assert np.allclose(lite.pde[..., :n], full.pde, rtol=1e-12, atol=1e-12)
    for key, value in fmeta.items():
        assert lmeta[key] == value, key


def test_analysis_tools_agree(tmp_path):
    """srcm's load_results / compute_hde_curves on srcm-lite's files give srcm-lite's numbers."""
    paths = {}
    for name, mode, seed in (("srcm", "hybrid", 0), ("ssa", "ssa", 0), ("ssa2", "ssa", 50)):
        res, meta = BUILD(srcm_lite.SRCMModel).run(mode=mode, output="mean", repeats=3, seed=seed,
                                                   progress=False, **KW)
        paths[name] = LiteIO.save(res, tmp_path / f"{name}.npz", meta=meta, verbose=False)
    res, meta = BUILD(srcm_lite.SRCMModel).run(mode="pde", **KW)
    paths["pde"] = LiteIO.save(res, tmp_path / "pde.npz", meta=meta, verbose=False)
    for p in paths.values():
        hs, hl = tools.load_results(p), srcm_lite.load_results(p)
        assert hs.mode == hl.mode and hs.kind == hl.kind
        assert np.array_equal(hs.coarse_mass(), hl.coarse_mass())
    full = tools.compute_hde_curves(**{k: str(p) for k, p in paths.items()})
    lite = srcm_lite.compute_hde_curves(**paths)
    for key in ("floor", "pde", "srcm", "species", "time"):
        assert full[key] == lite[key], key
