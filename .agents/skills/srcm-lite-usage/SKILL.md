---
name: srcm-lite-usage
description: How to write run scripts with srcm-lite (the 1D SRCM reference implementation) — the SRCMModel API, run modes and outputs, result shapes, figures, and the pitfalls (zero-order terms, time step, thresholds). Load before writing or editing any script that imports srcm_lite.
---

# Using srcm-lite

## Rules

1. **Never put experiment scripts or outputs inside the srcm-lite repo.** Ask where to
   save them, or follow the current project's layout.
2. **Never report a number you did not compute.** Cite the .npz it came from.
3. `pde(fn)`: `fn(U, V, ..., rates)` returns one array per species of **reaction terms
   only**. No Laplacian. **No zero-order (production) terms**: `reaction({}, {"U": 1})`
   already makes particles everywhere; adding `+alpha` to the PDE doubles production.
4. Time step: keep `D * dt / dx**2 <= 0.5` with `dx = L / (K * pde_multiple)`; srcm-lite
   warns above that, and RK4 goes unstable (negative densities) at about 0.69.
5. Thresholds are in **particles per compartment** (not density): `[Theta_cd, Theta_dc]`.
   For a meaningful hybrid region Θ_dc must be below the carrying capacity × h.
6. Second-order rates are macroscopic: write `S + I -> 2I` with rate `beta` and the PDE
   term `beta * S * I`; the library scales propensities by h.
7. `2A -> 0` and `2A -> B` are refused (known issue). `developer(...)` does not exist.

## Template

```python
import numpy as np
from srcm_lite import SRCMModel
from srcm_lite.plotting import plot_snapshots, plot_total_mass, plot_wavespeed

model = (
    SRCMModel(["U"], boundary="zero-flux")          # or "periodic"
    .diffusion(U=0.05)
    .rates(growth=2.0, competition=0.05)
    .reaction({"U": 1}, {"U": 2}, rate="growth")
    .reaction({"U": 2}, {"U": 1}, rate="competition")
    .conversion(threshold={"U": [25, 35]}, rate=5.0)
    .pde(lambda U, r: (r["growth"] * U - r["competition"] * U**2,))
)
X0 = np.zeros(60, dtype=int); X0[:5] = 40
common = dict(L=60.0, K=60, pde_multiple=4, total_time=30.0, dt=0.05,
              init_counts={"U": X0}, repeats=50, output="mean", parallel=True)
hybrid, meta = model.run(mode="hybrid", **common)
ssa, _ = model.run(mode="ssa", **common)
pde, _ = model.run(mode="pde", **common)       # repeats ignored; deterministic
for name, res in [("hybrid", hybrid), ("ssa", ssa), ("pde", pde)]:
    res.save(f"{out_dir}/{name}.npz")
print(meta["cleanup"])                          # species cleaned, lambda_max
plot_snapshots(hybrid, [0, 10, 20, 30], ssa=ssa, pde=pde).savefig(f"{out_dir}/snapshots.pdf")
```

## API

- `run(mode, L, K, pde_multiple=4, total_time, dt, init_counts, init_pde=None,
  repeats=1, output="single", seed=0, parallel=False, n_jobs=-1, progress=True)`
  → `(Results, meta)`. Repeat i uses seed `seed + i`. Progress bars (tqdm) are on by default
  (per time step for a single run, per run for ensembles); `progress=False` silences them.
- `output`: `"single"`, `"mean"`, `"trajectories"` (leading repeats axis), `"final"`
  (trajectories, last time only).
- `Results`: `time (T,)`, `ssa (n_sp, K, T)` (None for pde), `pde (n_sp, K*P, T)` (None
  for ssa), `balance`, `meta`; methods `pde_mass()`, `mass()` (= N_k), `density()`
  (= N_k/h), `total()` `(n_sp, T)`, `save(path)`. `srcm_lite.load(path)`.
  `ResultsIO.save(results=, path=, meta=)` / `ResultsIO.load` match srcm's call shape.
- Analysis: `front_position(field (K,T), level, x)`, `fit_wavespeed(pos, time, L)`,
  `hde(p, q)` on `(n_sp, K, T)` masses.
- Figures (`srcm_lite.plotting`): `plot_snapshots(hybrid, times, ssa=, pde=)`,
  `plot_wavespeed({label: Results}, level, c_star=)`, `plot_total_mass({label: Results})`,
  `plot_hde(hybrid, ssa, ssa_2, pde)`.
- Animation: `from srcm_lite.animation import animate`;
  `animate(hybrid, path, ssa=None, pde=None, fps=20, step=1)` writes `.mp4` (needs ffmpeg)
  or `.gif`, in the same journal style as the figures (framed legend, thresholds, time
  stamp). Use `step` to skip frames for long runs, `dpi` for quality, `title=` for a heading.

## Checks before trusting a run

- Hybrid ensemble mean close to the SSA mean; PDE visibly different where noise matters.
- `res.balance` stays within (-1, 1); total mass sensible for the system.
- For fronts, compare `fit_wavespeed` of hybrid, SSA and PDE (c* = 2√(rD) for FKPP).
