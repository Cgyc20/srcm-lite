<div align="center">

# srcm-lite

**Hybrid stochastic–deterministic simulation of reaction–diffusion systems, in a few hundred readable lines.**

The reference implementation of the *Spatial Regime Conversion Method* (SRCM)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-38%20passing-brightgreen)
![Dependencies](https://img.shields.io/badge/deps-numpy%20%C2%B7%20matplotlib%20%C2%B7%20tqdm%20%C2%B7%20joblib-lightgrey)

<img src="docs/images/fkpp_single_run.gif" width="720" alt="One hybrid run of an FKPP front against the PDE">

</div>

---

## Why SRCM?

Where molecules are **scarce**, randomness matters and you need a stochastic simulation (SSA).
Where they are **plentiful**, a PDE is accurate and far cheaper. Many systems
have both at once: an invading front, an epidemic wave, a pattern with sparse tails.

SRCM runs **both on the same domain**, as particles where numbers are low and as a PDE where
they are high, and moves mass between the two as the solution evolves.

| | Pure SSA | Pure PDE | **SRCM (hybrid)** |
|---|---|---|---|
| Noise at low numbers | ✅ exact | ❌ none | ✅ kept where it matters |
| Cost in dense regions | ❌ very high | ✅ low | ✅ low |
| Pulled fronts (e.g. FKPP) | ✅ correct speed | ❌ too fast | 〰️ between, closer to SSA |

<p align="center">
<img src="docs/images/fkpp_snapshots.png" width="100%" alt="FKPP front: hybrid vs pure SSA vs pure PDE">
<br><em>An FKPP invasion front (40-run means). Dark bars: particles in the hybrid; light bars: pure SSA;
dashed line: the hybrid's PDE; solid line: pure PDE. The PDE front runs ahead of the SSA; the hybrid's front sits between them.</em>
</p>

## How it works

Every time step `dt`:

```mermaid
flowchart LR
    A["<b>1. Gillespie</b><br/>(PDE frozen)<br/>jumps · reactions ·<br/>conversions"] --> B["<b>2. RK4</b><br/>one step of<br/>the PDE"]
    B --> C["<b>3. Clean-up</b><br/>resolve sub-particle<br/>traces (no-push)"]
    C -->|next dt| A
```

- **Two thresholds per species**: above Θ<sub>dc</sub> particles become PDE mass; below Θ<sub>cd</sub>
  PDE mass becomes particles (at rate γ).
- **Balanced conversion**: each compartment keeps a running balance, so particles + PDE never
  drift more than one particle from the true total, however many conversions happen.
- **No-push clean-up**: leftover traces of PDE mass (less than one particle) at a front are turned
  into particles without moving their centre of mass, which stops the PDE dragging the front forward.
- **The Jacobian rule** decides which species need the clean-up: those the PDE would grow from a trace.

## Install

```bash
git clone https://github.com/Cgyc20/srcm-lite.git
cd srcm-lite
pip install -e .            # numpy, matplotlib, tqdm, joblib
pip install -e ".[test]"    # + pytest
```

## Quick start

```python
import numpy as np
from srcm_lite import SRCMModel
from srcm_lite.plotting import plot_snapshots
from srcm_lite.animation import animate

model = (
    SRCMModel(["U"], boundary="zero-flux")
    .diffusion(U=0.05)
    .rates(growth=2.0, competition=0.05)
    .reaction({"U": 1}, {"U": 2}, rate="growth")        # U -> 2U
    .reaction({"U": 2}, {"U": 1}, rate="competition")   # 2U -> U
    .conversion(threshold={"U": [25, 35]}, rate=5.0)    # [Θcd, Θdc] particles per compartment, γ
    .pde(lambda U, r: (r["growth"] * U - r["competition"] * U**2,))   # reaction terms only
)

X0 = np.zeros(60, dtype=int); X0[:5] = 40
run = dict(L=60.0, K=60, total_time=30.0, dt=0.05, init_counts={"U": X0},
           repeats=40, output="mean", parallel=True)

hybrid, meta = model.run(mode="hybrid", **run)   # SRCM
ssa, _       = model.run(mode="ssa", **run)      # pure SSA reference
pde, _       = model.run(mode="pde", **run)      # pure PDE reference

plot_snapshots(hybrid, [0, 10, 20, 30], ssa=ssa, pde=pde).savefig("snapshots.pdf")
animate(hybrid, "front.mp4", ssa=ssa, pde=pde)  # or .gif
hybrid.save("hybrid.npz")
```

Progress bars (`tqdm`) are on by default; pass `progress=False` to turn them off.

<details>
<summary><b>API at a glance</b></summary>

| | |
|---|---|
| `SRCMModel(species, boundary)` | `"zero-flux"` or `"periodic"` |
| `.diffusion(U=..)` · `.rates(k=..)` · `.reaction(reactants, products, rate="k")` | the system (reactions up to order 2) |
| `.conversion(threshold=..., rate=γ)` | thresholds per species: a number or `[Θcd, Θdc]` |
| `.pde(fn)` | `fn(U, V, ..., rates)` → reaction terms only; **no diffusion, no zero-order terms** |
| `.cleanup(enable=True)` | the trace clean-up (on by default) |
| `.run(mode, L, K, pde_multiple=4, total_time, dt, init_counts, init_pde=None, repeats=1, output="single", seed=0, parallel=False, progress=True)` | `mode`: `"hybrid"`, `"ssa"`, `"pde"` · `output`: `"single"`, `"mean"`, `"trajectories"`, `"final"` |
| `Results` | `.time`, `.ssa` `(species, K, T)`, `.pde` `(species, K·P, T)`, `.balance`, `.mass()`, `.density()`, `.total()`, `.save()`; `srcm_lite.load(path)` |
| `srcm_lite.plotting` | `plot_snapshots`, `plot_wavespeed`, `plot_total_mass`, `plot_hde` |
| `srcm_lite.animation` | `animate(hybrid, path, ssa=, pde=, fps=, step=)` → `.mp4` (ffmpeg) or `.gif` |
| analysis | `front_position`, `fit_wavespeed`, `hde` |

</details>

<p align="center">
<img src="docs/images/fkpp_front.png" width="560" alt="Front position over time">
<br><em>Front position over time. The PDE front moves at the pulled-front speed c* = 2√(rD); the stochastic
front is slower (here c = 0.530 against 0.670), and the hybrid lies between them (0.587).</em>
</p>

## 🤖 Design experiments with an AI agent

srcm-lite is built to be driven by AI coding agents (Claude Code, Codex, Cursor, …). The
repository ships with the instructions an agent needs:

- **[`AGENTS.md`](AGENTS.md)**: read automatically by most agents. It sets the rules: never invent
  numbers, keep experiments outside the library, check the time step, compare against SSA and PDE.
- **[`.agents/skills/srcm-lite-usage`](.agents/skills/srcm-lite-usage/SKILL.md)**: the API, the
  pitfalls, and a checklist for trusting a run.
- `srcm-lite-architecture` and `srcm-lite-review`: for agents changing the library itself.

Then just describe the science:

> *"Set up an SIS epidemic invading a population of 40 per unit length, R₀ = 1.6. Compare the
> hybrid with pure SSA and the PDE over 50 runs, measure the front speed of the infected, and
> animate it. Put everything in `~/experiments/sis-front/`."*

> *"Sweep the conversion thresholds Θcd ∈ {10, 20, 30} for the FKPP example and plot how the
> hybrid's front speed and run time change."*

A good agent will pick parameters with you, check the time step, write a script, run it, and report
numbers only from the saved `.npz` files. **You stay responsible for the science**: read the
script, and check the hybrid against the SSA before believing a result.

## Examples

```bash
python examples/fkpp.py --repeats 50 --out results/fkpp     # travelling front + wave speed + GIF
python examples/sis.py --repeats 20 --out results/sis       # two-species epidemic
python examples/diffusion.py --repeats 50 --out results/diffusion   # the simplest check
```

## What's inside

```
src/srcm_lite/
  hybrid.py      ← THE METHOD: one time step, conversion, balanced decision, no-push
  reactions.py   how each reaction splits into particle/PDE channels
  cleanup.py     the Jacobian rule
  pde.py         Laplacian, RK4, pure PDE
  ssa.py         pure SSA
  model.py       SRCMModel and run()
  domain.py · results.py · analysis.py · plotting.py · animation.py
```

**Start with `hybrid.py`.** Its first docstring is a one-page summary of the method.

## Verification

```bash
pytest                                     # 38 tests
```

The tests check the method's claims on hand-built states (conservation of particles + PDE +
balance, no-push keeps the centre of mass, capped removal never goes negative), results known
exactly (decay, diffusion, production–degradation steady state), and the Jacobian rule on
standard systems.

srcm-lite was cut down from the author's larger SRCM code base (srcm 1.7.1), and **gives
bit-identical runs to it** for the same random seed: every particle count, PDE value and balance at
every step, for six test systems (diffusion, FKPP with both boundary types,
production–degradation, SIS, a two-species quadratic system). The comparison script is in
[`verification/`](verification/) (it needs that code base, which is not public yet).

## Good to know

- **Leave zero-order (production) terms out of `pde(...)`.** `reaction({}, {"U": 1})` already
  creates particles everywhere, and they reach the PDE by conversion. Adding `+α` to the PDE
  counts production twice.
- **Time step:** keep `D·dt/dx² ≤ 0.5` with `dx = L / (K·pde_multiple)`. srcm-lite warns above
  that; RK4 becomes unstable (negative densities) at about 0.69.
- **Thresholds are particle counts per compartment**, not densities.
- `2A → ∅` and `2A → B` are not supported yet.
- 1D only.

## Project status

srcm-lite is the version for researchers to use: small, tested, and readable. I am also developing
a much larger SRCM project (2D, numba-accelerated solvers, a web front end, analysis tooling
and more). It is a work in progress and a bit of a hobby project, so it is not open yet.

## Citation

If you use srcm-lite, please cite the method paper:

> Cameron, C. G., Smith, C. A. & Yates, C. A. (2025). *The Spatial Regime Conversion Method.*
> Mathematics, 13(21), 3406. https://doi.org/10.3390/math13213406

and the software (see [`CITATION.cff`](CITATION.cff)). How AI tools were used to build it:
[`AI-STATEMENT.md`](AI-STATEMENT.md).

MIT licence.
