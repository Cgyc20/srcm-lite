# srcm-lite

A small, readable reference implementation of the **Spatial Regime Conversion Method
(SRCM)** in one dimension: about 1,400 lines of plain NumPy.

SRCM simulates a reaction–diffusion system as particles (a spatial Gillespie SSA)
where numbers are low and as a PDE where they are high, converting mass between
the two regimes. This package implements the method as published:

- **balanced conversion** between particles and PDE mass,
- **no-push** trace clean-up after each PDE step,
- the **Jacobian rule** to pick which species are cleaned up,

and the two references it is compared against: a **pure SSA** and a **pure PDE**.

The full library, [srcm](https://github.com/Cgyc20/srcm-project), adds 2D, numba
speed-ups, developer options, a web app and CLIs. **srcm-lite gives identical runs to
srcm 1.7.1**: with the same seed, every particle count, PDE value and balance is the
same at every time step (see [Verification](#verification)).

## Install

```bash
pip install -e .            # numpy and matplotlib only
pip install -e ".[parallel,test]"   # joblib and tqdm for ensembles, pytest
```

## Use

```python
import numpy as np
from srcm_lite import SRCMModel

model = (
    SRCMModel(["U"], boundary="zero-flux")
    .diffusion(U=0.05)
    .rates(growth=2.0, competition=0.05)
    .reaction({"U": 1}, {"U": 2}, rate="growth")
    .reaction({"U": 2}, {"U": 1}, rate="competition")
    .conversion(threshold={"U": [25, 35]}, rate=5.0)    # [Theta_cd, Theta_dc], gamma
    .pde(lambda U, r: (r["growth"] * U - r["competition"] * U**2,))
)

X0 = np.zeros(60, dtype=int); X0[:5] = 40
hybrid, meta = model.run(mode="hybrid", L=60.0, K=60, total_time=30.0, dt=0.05,
                         init_counts={"U": X0}, repeats=50, output="mean")
ssa, _ = model.run(mode="ssa", L=60.0, K=60, total_time=30.0, dt=0.05,
                   init_counts={"U": X0}, repeats=50, output="mean")
pde, _ = model.run(mode="pde", L=60.0, K=60, total_time=30.0, dt=0.05, init_counts={"U": X0})
hybrid.save("hybrid.npz")
```

- `pde(fn)`: `fn(U, V, ..., rates)` returns the **reaction terms only**; diffusion is
  added by the solver. Leave out zero-order (production) terms: see Known issues.
- `run(mode=...)`: `"hybrid"`, `"ssa"` or `"pde"` (the PDE starts from the same total
  density). `output=`: `"single"`, `"mean"`, `"trajectories"`, `"final"`. Repeat `i` uses
  seed `seed + i`.
- Results: `.time`, `.ssa` (particles, `(species, K, T)`), `.pde` (density on the PDE
  cells, `(species, K*P, T)`), `.balance`, `.mass()`, `.density()`, `.total()`, `.save()`;
  `srcm_lite.load(path)` reads one back.
- Figures: `srcm_lite.plotting` (`plot_snapshots`, `plot_wavespeed`, `plot_total_mass`,
  `plot_hde`). Analysis: `front_position`, `fit_wavespeed`, `hde`.

Runnable examples are in `examples/` (`fkpp.py`, `sis.py`, `diffusion.py`).

## Where the method lives

| File | What it is |
|---|---|
| `hybrid.py` | **The method.** One time step = Gillespie (PDE frozen) → RK4 → trace clean-up. Conversion, balanced decision, no-push. |
| `reactions.py` | How each reaction splits into hybrid channels, and their propensities. |
| `cleanup.py` | The Jacobian rule. |
| `pde.py` | Laplacian, RK4, the pure PDE. |
| `ssa.py` | The pure SSA. |
| `model.py` | `SRCMModel`: the user-facing builder and `run()`. |
| `domain.py`, `results.py`, `analysis.py`, `plotting.py` | Grid, output, comparison tools, figures. |

Read `hybrid.py` first: its module docstring is a one-page summary of the method.

## Verification

```bash
pytest                                  # 37 tests: the method's claims, analytic checks,
                                        # and identical runs to srcm (if it is installed)
python verification/compare_with_srcm.py   # the full comparison against srcm
```

`compare_with_srcm.py` runs six systems (diffusion, FKPP with zero-flux and periodic
walls, production–degradation, SIS, a two-species quadratic system) with several seeds:

- **hybrid**: particles, PDE and balance identical to srcm at every step, and the
  Jacobian rule picks the same species;
- **SSA**: the same sequence of events as srcm (the recorded arrays differ by design,
  see below);
- **PDE**: agrees with srcm's `PDEModel` to 10⁻¹⁶.

## Differences from srcm

- **SSA recording.** srcm-lite records, at each grid time, the state *before* the first
  event after it (the correct Gillespie sample). srcm 1.7.1 records the state just after
  that event: one event early. The event sequence is the same.
- Only the method: `developer(...)`, removal rules other than balanced, and cleanup
  modes other than the Jacobian rule raise an error. 1D only.
- `mode="pde"` replaces `PDEModel`: the pure PDE runs on the hybrid's PDE cells with the
  same `pde(...)` function, so the three modes share one model.
- A warning when `D dt / dx² > 0.5` (RK4 on the diffusion stencil goes unstable at about
  0.69 and produces negative densities; srcm does not check).

## Known issues (in both srcm 1.7.1 and srcm-lite)

- **Zero-order production is counted twice if it is also in the PDE.** A reaction
  `{} -> {"U": 1}` makes particles at rate `alpha·h` in every compartment, including
  PDE-regime ones. If `pde(...)` also contains `+alpha`, production doubles: for
  production–degradation (α = 4, β = 0.15, L = 30) the hybrid settles at ~1590 instead of
  800. Leaving `alpha` out of the PDE gives 797 (SSA: 797). srcm's own
  `systems/production-degradation` and `examples/prod_deg_prob.py` include it.
- **`2A -> products` with no A among the products** (e.g. `2A -> 0`, `2A -> B`) is
  refused: srcm's particle–PDE channel removes two particles there, which can make a
  count negative.
- No-push does not look across a periodic boundary (a trace in the first or last
  compartment leaning outwards is resolved in place).
- At a zero-flux wall the hybrid cancels a jump out of the domain; at the left wall
  it maps the random number the other way round to srcm's other walls (same law). Kept
  for identical runs.

## Citation

Cameron, Smith & Yates (2025), *The Spatial Regime Conversion Method*, Mathematics
13(21), 3406. https://doi.org/10.3390/math13213406 — see `CITATION.cff`.

## AI use

See `AI-STATEMENT.md`.
