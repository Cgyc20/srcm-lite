"""Results checked against things known exactly."""
import numpy as np
import pytest

from srcm_lite import SRCMModel


def test_ssa_decay_mean():
    m = SRCMModel(["A"]).diffusion(A=0.1).rates(k=0.5).reaction({"A": 1}, {}, rate="k")
    X0 = np.full(10, 20)
    res, _ = m.run(mode="ssa", L=10.0, K=10, total_time=2.0, dt=0.5, init_counts={"A": X0},
                   repeats=200, output="mean", progress=False)
    expected = 200 * np.exp(-0.5 * res.time)
    assert np.allclose(res.coarse_mass().sum(axis=1)[0], expected, rtol=0.03)


def test_pde_conserves_mass_under_zero_flux_diffusion():
    m = SRCMModel(["U"]).diffusion(U=0.2).pde(lambda U, r: (np.zeros_like(U),))
    X0 = np.zeros(20, dtype=int)
    X0[3] = 100
    res, _ = m.run(mode="pde", L=20.0, K=20, total_time=5.0, dt=0.05, init_counts={"U": X0})
    assert np.allclose(res.coarse_mass().sum(axis=1)[0], 100.0, atol=1e-9)


def test_production_degradation_steady_state_when_production_is_left_out_of_the_pde():
    m = (SRCMModel(["U"]).diffusion(U=0.08).rates(alpha=4.0, beta=0.15)
         .reaction({}, {"U": 1}, rate="alpha").reaction({"U": 1}, {}, rate="beta")
         .conversion(threshold={"U": [10, 20]}, rate=1.0)
         .pde(lambda U, r: (-r["beta"] * U,)))
    X0 = np.zeros(20, dtype=int)
    res, _ = m.run(mode="hybrid", L=15.0, K=20, total_time=40.0, dt=0.1, init_counts={"U": X0},
                   repeats=6, output="mean", progress=False)
    late = res.coarse_mass().sum(axis=1)[0, -100:].mean()
    assert late == pytest.approx(4.0 * 15.0 / 0.15, rel=0.05)   # alpha L / beta = 400


def test_cfl_warning():
    m = SRCMModel(["U"]).diffusion(U=0.1).pde(lambda U, r: (np.zeros_like(U),))
    with pytest.warns(UserWarning, match="dx"):
        m.run(mode="pde", L=4.0, K=4, total_time=1.0, dt=0.5, init_counts={"U": np.array([20, 0, 0, 0])})


def test_save_and_load(tmp_path):
    from srcm_lite import ResultsIO
    m = (SRCMModel(["U"]).diffusion(U=0.1).conversion(threshold=[5, 10])
         .pde(lambda U, r: (np.zeros_like(U),)))
    res, meta = m.run(mode="hybrid", L=10.0, K=10, total_time=1.0, dt=0.1,
                      init_counts={"U": np.full(10, 8)})
    back, back_meta = ResultsIO.load(ResultsIO.save(res, tmp_path / "run.npz", meta=meta))
    assert np.array_equal(back.ssa, res.ssa) and np.array_equal(back.pde, res.pde)
    assert np.array_equal(back.balance, res.balance)
    assert back_meta["cleanup"] == meta["cleanup"]


def test_animation_writes_a_gif(tmp_path):
    from srcm_lite.animation import animate
    m = (SRCMModel(["U"]).diffusion(U=0.1).conversion(threshold=[5, 10])
         .pde(lambda U, r: (np.zeros_like(U),)))
    kw = dict(L=10.0, K=10, total_time=1.0, dt=0.1, init_counts={"U": np.full(10, 8)})
    hybrid, meta = m.run(mode="hybrid", **kw)
    pde, _ = m.run(mode="pde", **kw)
    out = animate(hybrid, tmp_path / "run.gif", pde=pde, fps=5, meta=meta)
    assert out.exists() and out.stat().st_size > 0


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("dpi", [150, 101])
def test_animation_writes_an_mp4(tmp_path, dpi):
    """libx264 needs even frame sizes; 7 x 4.5 inches at dpi 150 is not (the pad fixes it)."""
    from srcm_lite.animation import animate
    m = (SRCMModel(["U"]).diffusion(U=0.1).conversion(threshold=[5, 10])
         .pde(lambda U, r: (np.zeros_like(U),)))
    kw = dict(L=10.0, K=10, total_time=0.3, dt=0.1, init_counts={"U": np.full(10, 8)})
    hybrid, meta = m.run(mode="hybrid", **kw)
    out = animate(hybrid, tmp_path / "run.mp4", fps=5, dpi=dpi, meta=meta)
    assert out.exists() and out.stat().st_size > 0
