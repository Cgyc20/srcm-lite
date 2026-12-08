"""Pure diffusion from a central peak: the simplest check of conversion.

    python examples/diffusion.py --repeats 50 --out results/diffusion

There are no reactions, so the mean of the hybrid must match the pure SSA and the
PDE (all three solve the heat equation on average), and particles + PDE + balance
is conserved exactly in every run.
"""
import argparse
from pathlib import Path

import numpy as np

from srcm_lite import SRCMModel
from srcm_lite.plotting import plot_snapshots, plot_total_mass

model = (
    SRCMModel(["U"])
    .diffusion(U=0.1)
    .conversion(threshold={"U": [5, 10]}, rate=1.0)
    .pde(lambda U, r: (np.zeros_like(U),))
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--out", default="results/diffusion")
    args = ap.parse_args()
    out = Path(args.out)

    K = 40
    X0 = np.zeros(K, dtype=int)
    X0[K // 2] = 200
    run = dict(L=25.0, K=K, total_time=50.0, dt=0.1, init_counts={"U": X0},
               repeats=args.repeats, output="mean")
    hybrid, _ = model.run(mode="hybrid", **run)
    ssa, _ = model.run(mode="ssa", **run)
    pde, _ = model.run(mode="pde", **run)
    for name, res in [("hybrid", hybrid), ("ssa", ssa), ("pde", pde)]:
        res.save(out / f"{name}.npz")
    plot_snapshots(hybrid, [0, 5, 20, 50], ssa=ssa, pde=pde).savefig(out / "snapshots.pdf")
    plot_total_mass({"hybrid (SRCM)": hybrid, "pure SSA": ssa, "pure PDE": pde}).savefig(out / "total_mass.pdf")
    print("saved to", out)
