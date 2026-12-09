"""SIS epidemic spreading through a susceptible population: S + I -> 2I, I -> S.

    python examples/sis.py --repeats 20 --out results/sis
"""
import argparse
from pathlib import Path

import numpy as np

from srcm_lite import ResultsIO, SRCMModel
from srcm_lite.plotting import plot_snapshots, plot_total_mass

model = (
    SRCMModel(["S", "I"])
    .diffusion(S=0.1, I=0.1)
    .rates(beta=0.02, mu=0.5)                    # R0 = beta * S / mu = 1.6 at S = 40
    .reaction({"S": 1, "I": 1}, {"I": 2}, rate="beta")
    .reaction({"I": 1}, {"S": 1}, rate="mu")
    .conversion(threshold={"S": [20, 30], "I": [20, 30]}, rate=2.0)
    .pde(lambda S, I, r: (-r["beta"] * S * I + r["mu"] * I, r["beta"] * S * I - r["mu"] * I))
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default="results/sis")
    args = ap.parse_args()
    out = Path(args.out)

    K = 40
    init = {"S": np.full(K, 40), "I": np.zeros(K, dtype=int)}
    init["I"][:2] = 10
    run = dict(L=40.0, K=K, total_time=30.0, dt=0.05, init_counts=init,
               repeats=args.repeats, output="mean")
    hybrid, meta = model.run(mode="hybrid", **run)
    ssa, meta_ssa = model.run(mode="ssa", **run)
    pde, meta_pde = model.run(mode="pde", **run)
    print("marked species:", meta["cleanup"]["species"])
    for name, res, m in [("hybrid", hybrid, meta), ("ssa", ssa, meta_ssa), ("pde", pde, meta_pde)]:
        ResultsIO.save(res, out / f"{name}.npz", meta=m)
    plot_snapshots(hybrid, [0, 10, 20, 30], ssa=ssa, pde=pde, meta=meta).savefig(out / "snapshots.pdf")
    plot_total_mass({"hybrid (SRCM)": hybrid, "pure SSA": ssa, "pure PDE": pde}).savefig(out / "total_mass.pdf")
    print("saved to", out)
