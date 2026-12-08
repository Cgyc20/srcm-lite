"""Test systems shared by the verification scripts and the test suite.

Each builder takes the model class (srcm.SRCMModel or srcm_lite.SRCMModel), so the
same system can be built in both libraries; `case(name)` returns
(builder, run keyword arguments)."""
import numpy as np


def diffusion(M):
    return (M(["U"]).diffusion(U=0.1).rates()
            .conversion(threshold={"U": [5, 10]}, rate=1.0)
            .pde(lambda U, r: (np.zeros_like(U),)))


def fkpp(M, boundary="zero-flux"):
    return (M(["U"], boundary=boundary).diffusion(U=0.05).rates(growth=2.0, competition=0.05)
            .reaction({"U": 1}, {"U": 2}, rate="growth")
            .reaction({"U": 2}, {"U": 1}, rate="competition")
            .conversion(threshold={"U": [25, 35]}, rate=5.0)
            .pde(lambda U, r: (r["growth"] * U - r["competition"] * U**2,)))


def production_degradation(M):
    # PDE written as in srcm's systems/production-degradation (production in the PDE too)
    return (M(["U"]).diffusion(U=0.08).rates(alpha=4.0, beta=0.15)
            .reaction({}, {"U": 1}, rate="alpha").reaction({"U": 1}, {}, rate="beta")
            .conversion(threshold={"U": [10, 20]}, rate=1.0)
            .pde(lambda U, r: (r["alpha"] - r["beta"] * U,)))


def sis(M):
    return (M(["S", "I"]).diffusion(S=0.1, I=0.1).rates(beta=0.02, mu=0.5)
            .reaction({"S": 1, "I": 1}, {"I": 2}, rate="beta")
            .reaction({"I": 1}, {"S": 1}, rate="mu")
            .conversion(threshold={"S": [20, 30], "I": [20, 30]}, rate=2.0)
            .pde(lambda S, I, r: (-r["beta"] * S * I + r["mu"] * I,
                                  r["beta"] * S * I - r["mu"] * I)))


def two_species_quadratic(M):
    # 2U -> 3U, 2U -> 2U + V, U -> 0, V -> 0
    return (M(["U", "V"]).diffusion(U=0.05, V=0.2).rates(k1=0.004, k2=0.003, d1=0.15, d2=0.3)
            .reaction({"U": 2}, {"U": 3}, rate="k1")
            .reaction({"U": 2}, {"U": 2, "V": 1}, rate="k2")
            .reaction({"U": 1}, {}, rate="d1")
            .reaction({"V": 1}, {}, rate="d2")
            .conversion(threshold={"U": [15, 25], "V": [15, 25]}, rate=3.0)
            .pde(lambda U, V, r: (r["k1"] * U**2 - r["d1"] * U,
                                  r["k2"] * U**2 - r["d2"] * V)))


def _peak(K, value, where):
    x = np.zeros(K, dtype=int)
    x[where] = value
    return x


CASES = {
    "diffusion": (diffusion, dict(L=25.0, K=40, pde_multiple=4, total_time=20.0, dt=0.1,
                                  init_counts={"U": _peak(40, 200, 20)})),
    "fkpp": (fkpp, dict(L=40.0, K=40, pde_multiple=4, total_time=10.0, dt=0.05,
                        init_counts={"U": _peak(40, 40, slice(0, 4))})),
    "fkpp_periodic": (lambda M: fkpp(M, "periodic"),
                      dict(L=40.0, K=40, pde_multiple=4, total_time=8.0, dt=0.05,
                           init_counts={"U": _peak(40, 40, slice(18, 22))})),
    "production_degradation": (production_degradation,
                               dict(L=30.0, K=40, pde_multiple=4, total_time=20.0, dt=0.1,
                                    init_counts={"U": _peak(40, 40, slice(17, 23))})),
    "sis": (sis, dict(L=20.0, K=20, pde_multiple=4, total_time=8.0, dt=0.05,
                      init_counts={"S": np.full(20, 40), "I": _peak(20, 10, slice(0, 2))})),
    "two_species_quadratic": (two_species_quadratic,
                              dict(L=20.0, K=20, pde_multiple=4, total_time=10.0, dt=0.05,
                                   init_counts={"U": _peak(20, 30, slice(8, 12)),
                                                "V": np.zeros(20, dtype=int)})),
}
