---
name: srcm-lite-usage
description: How to write run scripts with srcm-lite (the 1D implementation of SRCM) — the SRCMModel API, run modes and outputs, result shapes, figures, and the pitfalls (zero-order terms, time step, thresholds). Load before writing or editing any script that imports srcm_lite.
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
7. `2A -> 0` and `2A -> B` are refused (known issue). `developer(...)` does not exist, nor
   `pde(fn, polynomial=...)` (srcm 1.8 only). `cleanup(enable=False)` is the one switch.

## Template

```python
import numpy as np
from srcm_lite import ResultsIO, SRCMModel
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
ssa, meta_ssa = model.run(mode="ssa", **common)
pde, meta_pde = model.run(mode="pde", **common)   # repeats ignored; deterministic
for name, res, m in [("hybrid", hybrid, meta), ("ssa", ssa, meta_ssa), ("pde", pde, meta_pde)]:
    ResultsIO.save(res, f"{out_dir}/{name}.npz", meta=m)
print(meta["cleanup"])                          # species = the marked species, lambda_max = Lambda
plot_snapshots(hybrid, [0, 10, 20, 30], ssa=ssa, pde=pde, meta=meta).savefig(f"{out_dir}/snapshots.pdf")
```

## API

- `run(mode, L, K, pde_multiple=4, total_time, dt, init_counts, init_pde=None,
  repeats=1, output="single", seed=0, parallel=False, n_jobs=-1, progress=True)`
  → `(results, meta)`. Repeat i uses seed `seed + i`. Progress bars (tqdm) are on by default
  (per time step for a single run, per run for ensembles); `progress=False` silences them.
- Results are srcm 1.7.1's containers, with its shapes:
  `output="single"`/`"mean"` → `SimulationResults` (`time (T,)`, `ssa (n_sp, K, T)`,
  `pde (n_sp, K*P, T)` or None, `balance`, `kind`); `"trajectories"` → `TrajectoryResults`
  (leading repeats axis, ssa as float); `"final"` → `FinalResult` (`final_ssa (R, n_sp, K)`,
  `final_pde (R, n_sp, n_pde)`, `t_final`; unpacks as a tuple). `mode="pde"` → `PDEResults`.
  A pure SSA run has `pde=None` and `domain.pde_multiple == 1`. `.coarse_mass()` = N_k
  (particles + continuous mass, shape of ssa). `domain` has srcm's names too (`length`,
  `n_ssa`, `pde_multiple`, `dx`, `pde_x`, `to_metadata()`).
- `ResultsIO.save(results, path, meta=meta)` / `ResultsIO.load(path)` → `(results, meta)`:
  srcm's `.npz` layout, so srcm's `ResultsIO`, `load_results`, `compute_hde_curves`,
  `compute_hde_comparison`, `fit_wavespeed` and plots read srcm-lite's files unchanged.
- `meta`: srcm's keys (`model`, `mode`, `species`, `diffusion_rates`, `reaction_rates`,
  `reactions`, `domain`, `conversion_threshold`, `conversion_rate`, `cleanup`, ...) plus
  `total_time`, `dt`, `seed`, `srcm_lite`. `cleanup`: `mode` ("jacobian" or "off"),
  `species` (marked), `lambda_max`.
- `PDEModel(species, boundary).diffusion(...).pde(fn).run(L=, K=, total_time=, dt=, init=)`:
  srcm's pure PDE model, `fn(U, ..., x)` with x the left cell edges, `K` PDE cells, `init`
  densities `(K,)` per species → `(PDEResults, meta)` on `Domain(L, K, 1)`.
- Analysis: `front_position(field (K,T), level, x)`, `fit_wavespeed(pos, time, L)`,
  `hde(p, q)` on `(n_sp, K, T)` masses; `load_results(path)` (handle with `.coarse_mass()`,
  `.mode`) and `compute_hde_curves(srcm, ssa, ssa2, pde)` as in srcm.
- Figures (`srcm_lite.plotting`): `plot_snapshots(hybrid, times, ssa=, pde=, meta=)` (meta
  draws the thresholds), `plot_wavespeed({label: res}, level, c_star=)`, `plot_total_mass({label: res})`,
  `plot_hde(hybrid, ssa, ssa_2, pde)`.
- Animation: `from srcm_lite.animation import animate`;
  `animate(hybrid, path, ssa=None, pde=None, fps=20, step=1, meta=None)` writes `.mp4` (needs ffmpeg)
  or `.gif`, in the same journal style as the figures (framed legend, thresholds, time
  stamp). Use `step` to skip frames for long runs, `dpi` for quality, `title=` for a heading.

## Checks before trusting a run

- Hybrid ensemble mean close to the SSA mean; PDE visibly different where noise matters.
- `res.balance` stays within (-1, 1); total mass sensible for the system.
- For fronts, compare `fit_wavespeed` of hybrid, SSA and PDE (c* = 2√(rD) for FKPP).
