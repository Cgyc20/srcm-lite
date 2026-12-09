"""The method's claims, checked on small hand-built states."""
import numpy as np
import pytest

from srcm_lite._kernels import Uniforms
from srcm_lite.domain import Domain
from srcm_lite.hybrid import HybridEngine
from srcm_lite.pde import reaction_terms


def engine(K=4, P=4, marked=True, theta=(25.0, 35.0)):
    d = Domain(L=float(K), K=K, P=P)  # h = 1, dx = 1/P
    f = reaction_terms(lambda U, r: (np.zeros_like(U),), 1)
    return HybridEngine(d, ["U"], np.array([0.1]), [], {}, f, [theta[0]], [theta[1]], [1.0],
                        np.array([marked]))


def moments(e, X, v):
    """Mass and first moment of particles + continuous mass + balance (particles and balance
    counted at x_k)."""
    d = e.domain
    xk, xj = d.x_compartments, d.x_cells
    mass = X.sum() + v.sum() * d.dx + e.balance.sum()
    mu = (X[0] * xk).sum() + (v[0] * xj).sum() * d.dx + (e.balance[0] * xk).sum()
    return mass, mu


def test_capped_direct_conversion_takes_at_most_one_particle_and_never_goes_negative():
    e = engine()
    v = np.array([[2.0, 0.3, -0.1, 1.0] + [0.0] * 12])
    M = e._capped_removal(v, 0, 0)
    # takes min(1/h, max(v_j, 0)) = 1, 0.3, 0, 1 from the four cells, times dx = 1/4
    assert M == pytest.approx((1 + 0.3 + 0 + 1) / 4)
    assert np.allclose(v[0, :4], [1.0, 0.0, -0.1, 0.0])
    assert 0.0 <= M <= 1.0


@pytest.mark.parametrize("M", [0.3, 0.7, 1.0])
def test_conversion_balance_stays_below_one(M):
    e = engine()
    rng = np.random.default_rng(0)
    made = taken = 0.0
    for _ in range(500):
        made += e._credit_balance(0, 0, M, rng.random())
        taken += M
        assert abs(e.balance[0, 0]) < 1.0
    assert made + e.balance[0, 0] == pytest.approx(taken)  # mass taken = made + balance


def test_split_keeps_mass_and_first_moment_exactly():
    e = engine()
    X = np.zeros((1, 4), dtype=int)
    v = np.zeros((1, 16))
    v[0, 0:4] = 2.0        # compartment 0: Y = 2 >= 1, so it can receive a split
    v[0, 4] = 1.2          # compartment 1: CSM of mass 0.3, centroid left of centre
    Y = e.domain.compartment_mass(v)
    before = moments(e, X, v)
    e._convert_csm(X, v, 0, 1, Y, Uniforms(np.random.default_rng(3)))
    after = moments(e, X, v)
    assert after[0] == pytest.approx(before[0], abs=1e-12)
    assert after[1] == pytest.approx(before[1], abs=1e-12)
    assert np.all(v[0, 4:8] == 0.0)  # the whole profile was removed


def test_closed_system_conserves_particles_plus_continuous_mass_plus_balance():
    from srcm_lite import SRCMModel
    from systems import CASES
    build, kw = CASES["diffusion"]
    res, _ = build(SRCMModel).run(mode="hybrid", seed=4, **kw)
    total = res.ssa.sum(axis=(0, 1)) + (res.coarse_mass() - res.ssa).sum(axis=(0, 1)) + res.balance.sum(axis=(0, 1))
    assert np.allclose(total, total[0], atol=1e-9)
    assert np.abs(res.balance).max() < 1.0


def test_particle_to_continuous_adds_one_particle_centred_on_the_compartment():
    """A particle-to-continuous event adds exactly one particle's worth of mass, centred on x_k."""
    e = engine()
    v = np.zeros((1, 16))
    v[0, e.domain.cells(2)] += e.grid.inv_h
    assert e.domain.compartment_mass(v)[0, 2] == pytest.approx(1.0)
    assert (v[0] * e.domain.x_cells).sum() * e.domain.dx == pytest.approx(e.domain.x_compartments[2])
