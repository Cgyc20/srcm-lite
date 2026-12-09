"""FKPP travelling front: U -> 2U, 2U -> U. Hybrid vs pure SSA vs pure PDE.

    python examples/fkpp.py --repeats 50 --out results/fkpp

Saves the three ensemble means as .npz files, and snapshots, front position and
total-mass figures. The PDE (mean-field) front is too fast; the SSA front is the
truth; the hybrid should follow the SSA. The pulled-front speed of the PDE is
c* = 2 sqrt(r D).
"""
import argparse
from pathlib import Path

import numpy as np

from srcm_lite import ResultsIO, SRCMModel
from srcm_lite.animation import animate
from srcm_lite.plotting import plot_snapshots, plot_total_mass, plot_wavespeed

r, D, k = 2.0, 0.05, 0.05            # growth, diffusion, competition: capacity r/k = 40 per unit length
model = (
    SRCMModel(["U"], boundary="zero-flux")
    .diffusion(U=D)
    .rates(growth=r, competition=k)
    .reaction({"U": 1}, {"U": 2}, rate="growth")
    .reaction({"U": 2}, {"U": 1}, rate="competition")
    .conversion(threshold={"U": [25, 35]}, rate=5.0)   # [Theta_cd, Theta_dc] particles per compartment
    .pde(lambda U, rates: (rates["growth"] * U - rates["competition"] * U**2,))
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default="results/fkpp")
    ap.add_argument("--parallel", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)

    K, L = 60, 60.0                  # h = 1
    X0 = np.zeros(K, dtype=int)
    X0[:5] = 40                      # start at capacity on the left
    run = dict(L=L, K=K, pde_multiple=4, total_time=30.0, dt=0.05, init_counts={"U": X0},
               repeats=args.repeats, output="mean", parallel=args.parallel)

    hybrid, meta = model.run(mode="hybrid", **run)
    ssa, meta_ssa = model.run(mode="ssa", **run)
    pde, meta_pde = model.run(mode="pde", **run)
    for name, res, m in [("hybrid", hybrid, meta), ("ssa", ssa, meta_ssa), ("pde", pde, meta_pde)]:
        ResultsIO.save(res, out / f"{name}.npz", meta=m)
    print("marked species:", meta["cleanup"]["species"], " Lambda:", meta["cleanup"]["lambda_max"])

    runs = {"hybrid (SRCM)": hybrid, "pure SSA": ssa, "pure PDE": pde}
    plot_snapshots(hybrid, [0, 10, 20, 30], ssa=ssa, pde=pde, meta=meta).savefig(out / "snapshots.pdf")
    plot_wavespeed(runs, level=20.0, c_star=2 * np.sqrt(r * D)).savefig(out / "wavespeed.pdf")
    plot_total_mass(runs).savefig(out / "total_mass.pdf")
    animate(hybrid, out / "fkpp.gif", ssa=ssa, pde=pde, step=4, meta=meta)
    print("saved to", out)
