"""The result containers, the .npz files, PDEModel and the analysis entry points
(srcm 1.7.1's shapes and layout). Needs no srcm: test_srcm_format.py checks against it."""
import numpy as np
import pytest

from srcm_lite import (
    FinalResult,
    PDEModel,
    PDEResults,
    ResultsIO,
    SimulationResults,
    SRCMModel,
    TrajectoryResults,
    compute_hde_curves,
    load_results,
)
from systems import CASES

BUILD, KW = CASES["fkpp"]
KW = {**KW, "total_time": 1.0}
T = int(np.floor(KW["total_time"] / KW["dt"])) + 1
K, P = KW["K"], KW["pde_multiple"]


def run(mode, output, repeats=1):
    return BUILD(SRCMModel).run(mode=mode, output=output, repeats=repeats, progress=False, **KW)


@pytest.mark.parametrize("mode", ["hybrid", "ssa"])
def test_container_types_and_shapes(mode):
    n_pde = K * P if mode == "hybrid" else K          # pure SSA: pde_multiple = 1
    single, _ = run(mode, "single")
    mean, _ = run(mode, "mean", 3)
    traj, _ = run(mode, "trajectories", 3)
    final, _ = run(mode, "final", 3)
    assert isinstance(single, SimulationResults) and single.kind == "single"
    assert isinstance(mean, SimulationResults) and mean.kind == "mean"
    assert isinstance(traj, TrajectoryResults) and isinstance(final, FinalResult)
    assert single.ssa.shape == mean.ssa.shape == (1, K, T)
    assert traj.ssa.shape == (3, 1, K, T)
    assert final.final_ssa.shape == (3, 1, K) and final.final_pde.shape == (3, 1, n_pde)
    assert final.t_final == pytest.approx(traj.time[-1])
    assert single.domain.pde_multiple == (P if mode == "hybrid" else 1)
    # the final result is the last time of the trajectories (same seeds)
    assert np.array_equal(final.final_ssa, traj.ssa[..., -1])
    if mode == "hybrid":
        assert single.pde.shape == (1, n_pde, T) and traj.pde.shape == (3, 1, n_pde, T)
        assert np.array_equal(final.final_pde, traj.pde[..., -1])
        assert single.balance.shape == single.ssa.shape
    else:
        assert single.pde is None and traj.pde is None and single.balance is None
        assert not final.final_pde.any()
    ssa_, pde_, t_ = final                              # unpacks like srcm's
    assert t_ == final.t_final


def test_meta_has_srcm_keys():
    _, meta = run("hybrid", "single")
    for key in ("model", "mode", "species", "boundary", "diffusion_rates", "reaction_rates",
                "removal", "output", "repeats", "reactions", "domain", "conversion_threshold",
                "conversion_rate", "cleanup"):
        assert key in meta, key
    assert meta["cleanup"]["mode"] == "jacobian" and meta["cleanup"]["species"] == ["U"]
    assert meta["cleanup"]["lambda_max"] == pytest.approx(2.0, rel=1e-6)   # FKPP: growth rate
    assert meta["domain"] == {"length": 40.0, "n_ssa": K, "pde_multiple": P, "boundary": "zero-flux"}
    off = BUILD(SRCMModel).cleanup(enable=False).run(mode="hybrid", progress=False, **KW)[1]
    assert off["cleanup"]["mode"] == "off" and off["cleanup"]["species"] == []
    assert "cleanup" not in run("ssa", "single")[1]


@pytest.mark.parametrize("output", ["single", "mean", "trajectories", "final"])
@pytest.mark.parametrize("mode", ["hybrid", "ssa"])
def test_save_load_round_trip(tmp_path, mode, output):
    res, meta = run(mode, output, 2)
    back, back_meta = ResultsIO.load(ResultsIO.save(res, tmp_path / "r.npz", meta=meta, verbose=False))
    assert type(back) is type(res)
    for name in ("time", "ssa", "pde", "balance", "final_ssa", "final_pde"):
        a, b = getattr(res, name, None), getattr(back, name, None)
        if name == "pde" and a is None:                 # srcm saves a pure SSA with zero PDE
            assert b is None or not b.any()
        elif a is not None:
            assert np.array_equal(a, b), name
    assert back.domain == res.domain and back.species == res.species
    if "cleanup" in meta:
        assert back_meta["cleanup"] == meta["cleanup"]
    assert back_meta["result_kind"] == {"single": "timeseries", "mean": "timeseries",
                                        "trajectories": "trajectories", "final": "final_only"}[output]


def test_npz_layout(tmp_path):
    res, meta = run("hybrid", "single")
    path = ResultsIO.save(res, tmp_path / "r.npz", meta=meta, verbose=False)
    with np.load(path) as f:
        assert set(f.files) == {"format_version", "result_kind", "species", "time", "ssa", "pde",
                                "balance", "domain_length", "n_ssa", "pde_multiple", "boundary",
                                "meta_json"}
        assert str(f["result_kind"]) == "timeseries" and int(f["n_ssa"]) == K


def test_pde_model_matches_the_hybrids_pde_half():
    """PDEModel on K*P cells = SRCMModel(mode="pde") on K compartments of P cells."""
    m = BUILD(SRCMModel)
    lite_pde, _ = m.run(mode="pde", **KW)
    u0 = np.repeat(KW["init_counts"]["U"] / (KW["L"] / K), P).astype(float)
    res, meta = (PDEModel(["U"]).diffusion(U=0.05)
                 .pde(lambda U, x: (2.0 * U - 0.05 * U**2,))
                 .run(L=KW["L"], K=K * P, total_time=KW["total_time"], dt=KW["dt"], init={"U": u0}))
    assert isinstance(res, PDEResults) and res.domain.pde_multiple == 1 and res.domain.K == K * P
    assert res.pde.shape == (1, K * P, T)
    assert np.allclose(res.pde, lite_pde.pde, rtol=1e-12, atol=1e-12)
    assert meta["model"] == "pde" and meta["K"] == K * P


def test_pde_model_passes_the_cell_left_edges():
    seen = {}

    def fn(U, x):
        seen["x"] = x
        return (np.zeros_like(U),)
    PDEModel(["U"]).diffusion(U=0.1).pde(fn).run(L=10.0, K=20, total_time=0.1, dt=0.05,
                                                 init={"U": np.ones(20)})
    assert np.allclose(seen["x"], np.arange(20) * 0.5)


def test_pde_model_conserves_mass_under_diffusion():
    u0 = np.zeros(50)
    u0[20:30] = 4.0
    res, _ = (PDEModel(["U"], boundary="periodic").diffusion(U=0.5)
              .pde(lambda U, x: (np.zeros_like(U),))
              .run(L=10.0, K=50, total_time=2.0, dt=0.01, init={"U": u0}))
    assert np.allclose(res.coarse_mass().sum(axis=1)[0], u0.sum() * 0.2, atol=1e-10)


def test_pde_flag_from_srcm_1_8_is_refused():
    """srcm 1.7.1's pde(fn) has no polynomial flag, and neither has srcm-lite."""
    with pytest.raises(TypeError):
        SRCMModel(["U"]).pde(lambda U, r: (U,), polynomial=True)


def test_load_results_and_hde_curves(tmp_path):
    paths = {}
    for name, mode, seed in (("srcm", "hybrid", 0), ("ssa", "ssa", 0), ("ssa2", "ssa", 100),
                             ("pde", "pde", 0)):
        res, meta = BUILD(SRCMModel).run(mode=mode, output="mean" if mode != "pde" else "single",
                                          repeats=2, seed=seed, progress=False, **KW)
        paths[name] = ResultsIO.save(res, tmp_path / f"{name}.npz", meta=meta, verbose=False)
    h = {k: load_results(p) for k, p in paths.items()}
    assert [h[k].mode for k in ("srcm", "ssa", "pde")] == ["hybrid", "ssa", "pde"]
    assert h["srcm"].coarse_mass().shape == (1, K, T)
    curves = compute_hde_curves(**paths)
    assert np.array(curves["srcm"]).shape == (1, T)
    assert curves["floor"][0][0] == 0.0                # same initial condition
    with pytest.raises(NotImplementedError):
        res, meta = run("hybrid", "final", 2)
        load_results(ResultsIO.save(res, tmp_path / "f.npz", meta=meta, verbose=False))
