# srcm-lite — Spatial Regime Conversion Method

[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)](https://www.python.org/)
[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fmath13213406-blue.svg)](https://doi.org/10.3390/math13213406)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **A hybrid stochastic–deterministic solver for spatial reaction–diffusion systems in 1D.**
> An exact stochastic particle simulation (SSA) and a deterministic PDE run side by side on
> the same domain, and mass moves between them according to the local density. Where numbers
> are low, the noise that sets front speeds and extinction risk is kept; where they are high,
> the cheap PDE does the work. srcm-lite is the 1D implementation of the method with its current
> settings: balanced conversion, the no-push trace clean-up and the Jacobian rule. It is compact
> (about 1,800 lines of Python), numba-accelerated, tested, and written to be read.

**Author:** Charlie Cameron ([ORCID 0009-0003-1252-1989](https://orcid.org/0009-0003-1252-1989))
**Paper:** Cameron, C. G., Smith, C. A., & Yates, C. A. (2025). *The Spatial Regime Conversion Method.* Mathematics, 13(21), 3406. [https://doi.org/10.3390/math13213406](https://doi.org/10.3390/math13213406)

![SRCM schematic: two conversion thresholds](docs/images/srcm-schematic.png)

Each compartment holds mass in two forms: discrete particles (blue) and a continuous PDE profile
(green). Their sum is the combined mass (dashed). Above the upper threshold, particles convert
to the PDE; below the lower threshold, the PDE converts to particles. Between the two (yellow)
nothing converts, so a compartment near a threshold does not flip back and forth.

---

## Install

Requires Python ≥ 3.10.

```bash
git clone https://github.com/Cgyc20/srcm-lite.git
cd srcm-lite
pip install -e .            # numpy, numba, matplotlib, tqdm, joblib
pip install -e ".[test]"    # adds pytest
```

## Quick start

A Fisher–KPP front, $U \to 2U$, $2U \to U$, run three ways: the hybrid, the pure SSA, and the pure PDE.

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
    .conversion(threshold={"U": [25, 35]}, rate=5.0)    # [Θ_cd, Θ_dc] in particles, γ
    .pde(lambda U, r: (r["growth"] * U - r["competition"] * U**2,))   # reaction terms only
)

X0 = np.zeros(60, dtype=int)
X0[:5] = 40                                             # particles per compartment
run = dict(L=60.0, K=60, total_time=30.0, dt=0.05, init_counts={"U": X0},
           repeats=40, output="mean", parallel=True)

hybrid, meta = model.run(mode="hybrid", **run)
ssa, _ = model.run(mode="ssa", **run)
pde, _ = model.run(mode="pde", **run)

plot_snapshots(hybrid, [0, 10, 20, 30], ssa=ssa, pde=pde).savefig("snapshots.pdf")
animate(hybrid, "front.mp4", ssa=ssa, pde=pde)          # or .gif
hybrid.save("hybrid.npz")
```

![FKPP front: hybrid, pure SSA and pure PDE](docs/images/fkpp_snapshots.png)

*Means of 40 runs. Dark bars: the hybrid's particles; light bars: pure SSA; outline: the hybrid's
total; dashed line: the hybrid's PDE; solid line: pure PDE. The PDE front runs ahead of the SSA;
the hybrid's front lies between the two (fitted speeds 0.587 hybrid, 0.530 SSA, 0.670 PDE).*

Progress bars show what is running (`SRCM (hybrid)`, `SSA`, `PDE`); `progress=False` turns them off.
The first run in a new environment takes a few seconds longer while numba compiles the inner loops;
the compiled code is cached for later runs.

## How it works

The domain $[0, L]$ is split into $K$ compartments of width $h = L/K$, and each compartment into
$P$ PDE cells of width $\Delta x = h/P$. For each species, compartment $k$ holds $X_k$ particles,
and the PDE holds a density $v_j$ on cell $j$. The PDE mass and the combined mass in compartment
$k$ are

$$
Y_k = \Delta x \sum_{j \in B_k} v_j, \qquad N_k = X_k + Y_k ,
$$

where $B_k$ is the set of $P$ cells in compartment $k$.

Each time step $\Delta t$ has three parts.

**1. Gillespie step, PDE held fixed.** Events fire with these propensities:

| Event | Propensity | Effect |
|---|---|---|
| Particle jumps left or right | $D/h^2$ each, per particle | $X_k \to X_k - 1$, $X_{k\pm1} \to X_{k\pm1} + 1$ |
| Particle to PDE | $\gamma X_k$ if $N_k > \Theta_{dc}$ | $X_k \to X_k - 1$, $v_j \to v_j + 1/h$ for $j \in B_k$ |
| PDE to particle | $\gamma Y_k$ if $N_k < \Theta_{cd}$ | capped removal and balanced conversion (below) |
| Reactions | mass-action, split into channels (below) | as the reaction says |

A reaction with at least one particle among its reactants fires stochastically. Reactions among
PDE mass alone are in the PDE. For example, $2A \to \ldots$ at rate $r$ splits into a
particle–particle channel at rate $r X_A (X_A - 1)/h$ and a particle–PDE channel at rate
$2 r X_A Y_A / h$; $A + B \to \ldots$ splits into three channels with rates $r X_A X_B / h$,
$r X_A Y_B / h$ and $r Y_A X_B / h$.

**2. One RK4 step of the PDE**

$$
\partial_t v = D\, \partial_{xx} v + f(v),
$$

with the three-point stencil for $\partial_{xx}$. You supply only the reaction terms $f$.

**3. Trace clean-up.** A *trace* is a compartment with $N_k < \Theta_{cd}$ and $0 < Y_k < 1$:
less than one particle's worth of PDE mass in a particle region, typically just ahead of a
front. Left alone, the PDE grows these traces and drags the front forward at the mean-field
speed. Each trace is resolved after the PDE step (see the no-push rule below).

### Conversion: capped removal and balanced conversion

When PDE mass converts to a particle in compartment $k$, each cell gives up at most one
particle's worth of density, and never goes negative:

$$
\delta_j = \min\!\left(\tfrac{1}{h},\, \max(v_j, 0)\right), \qquad
v_j \to v_j - \delta_j, \qquad M = \Delta x \sum_{j \in B_k} \delta_j \in [0, 1].
$$

Whether a particle is made is decided by **balanced conversion**. Each compartment keeps a
balance $b_k$ (PDE mass taken minus particles made). With $a = b_k + M$,

$$
C = \begin{cases} 1 & a \ge 1, \\ 0 & a \le 0, \\ 1 \text{ with probability } a & \text{otherwise,} \end{cases}
\qquad X_k \to X_k + C, \qquad b_k \to a - C .
$$

Particles + PDE + balance is then conserved exactly, and $|b_k| < 1$: a single run never
drifts more than one particle per compartment from the true mass.

### Trace clean-up: the no-push rule

A particle has no position within its compartment; it counts as sitting at the centre $x_k$.
If a trace's centre of mass sits at $x_k - \beta h$ (leaning towards a neighbour that holds at
least one particle's worth of PDE mass, $0 \le \beta \le 1/2$), the trace is resolved by

- removing all of its mass $Y_k$,
- making a particle by balanced conversion of $Y_k (1 - \beta)$,
- handing the remaining $Y_k \beta$ back to that neighbour's PDE cells.

This keeps both the mass and the centre of mass (exactly, counting the balance), so resolving
traces does not push the front forward. A trace with no such neighbour is converted in place
as above.

### Which species are cleaned: the Jacobian rule

Only species whose traces the PDE would grow are cleaned. From each compartment's initial state,
set a group $Z$ of species to zero, keep the others at their levels $u^*$, and linearise the
reaction terms about $u_Z = 0$:

$$
\frac{dw}{dt} = J_{ZZ}(u^*)\, w .
$$

If $J_{ZZ}$ has an eigenvalue with positive real part, the species in its eigenspace are cleaned.
So FKPP growth is cleaned, an SIS epidemic with $R_0 > 1$ is cleaned and one with $R_0 < 1$ is not,
and pure diffusion or decay never is.

## API

| | |
|---|---|
| `SRCMModel(species, boundary)` | `"zero-flux"` or `"periodic"` |
| `.diffusion(U=D)`, `.rates(k=...)`, `.reaction(reactants, products, rate="k")` | the reaction network (orders 0–2) |
| `.conversion(threshold=..., rate=γ)` | per species, one threshold or `[Θ_cd, Θ_dc]`, in particles per compartment |
| `.pde(fn)` | `fn(U, V, ..., rates)` returns the reaction terms $f$, one array per species |
| `.cleanup(enable=True)` | the trace clean-up (on by default) |
| `.run(mode, L, K, pde_multiple=4, total_time, dt, init_counts, init_pde=None, repeats=1, output="single", seed=0, parallel=False, progress=True)` | `mode`: `"hybrid"`, `"ssa"`, `"pde"`; `output`: `"single"`, `"mean"`, `"trajectories"`, `"final"`; repeat $i$ uses seed `seed + i` |
| `Results` | `.time`, `.ssa` (species, K, T), `.pde` (species, K·P, T), `.balance`, `.mass()`, `.density()`, `.total()`, `.save(path)`; `srcm_lite.load(path)` |
| `srcm_lite.plotting` | `plot_snapshots`, `plot_wavespeed`, `plot_total_mass`, `plot_hde` |
| `srcm_lite.animation` | `animate(hybrid, path, ssa=None, pde=None, fps=20, step=1)`: `.mp4` (needs ffmpeg) or `.gif` |
| `srcm_lite` | `front_position`, `fit_wavespeed`, `hde` |

## Using an AI agent

The repository is set up for AI coding agents such as Claude Code, Codex or Cursor.
[`AGENTS.md`](AGENTS.md), which most agents read automatically, sets the rules: agree the
parameters with you first, check the time step, never report a number that was not computed,
keep experiments outside the library, and always compare the hybrid with the pure SSA and PDE.
The skill files in [`.agents/skills/`](.agents/skills/) give the API and its pitfalls.

You can then describe the experiment in words, for example:

> Set up an SIS epidemic invading a susceptible population of 40 per unit length with
> $R_0 = 1.6$. Compare the hybrid with the pure SSA and the PDE over 50 runs, measure the speed
> of the infection front, and save an animation to `~/experiments/sis-front/`.

Read the script the agent writes, and check its results against the SSA before relying on them.

## Examples

```bash
python examples/fkpp.py --repeats 50 --out results/fkpp            # front, wave speed, GIF
python examples/sis.py --repeats 20 --out results/sis              # two-species epidemic
python examples/diffusion.py --repeats 50 --out results/diffusion  # the simplest check
```

## Code

```
src/srcm_lite/
  hybrid.py      the method: the time step, conversion, balanced conversion, no-push
  reactions.py   how each reaction splits into particle and PDE channels
  cleanup.py     the Jacobian rule
  pde.py         Laplacian, RK4, the pure PDE
  ssa.py         the pure SSA
  _kernels.py    the compiled (numba) inner loops: the Gillespie steps, conversion, propensities
  model.py       SRCMModel and run()
  domain.py, results.py, analysis.py, plotting.py, animation.py
```

Start with `hybrid.py`; its docstring summarises the method on one page. The event loops in
`_kernels.py` are written as plain loops over arrays; set `NUMBA_DISABLE_JIT=1` to run them as
ordinary Python and step through them in a debugger.

## Performance

The Gillespie loops of both the hybrid and the pure SSA are compiled with numba. Random numbers
are drawn in blocks from numpy's generator, which gives exactly the same sequence as drawing them
one at a time, so compiling changes the speed and nothing else. Single runs of an FKPP front
(K = 100 compartments, T = 25), against the author's development code (srcm v1.7.1, also numba):

| Population per compartment | Mode | srcm v1.7.1 | srcm-lite |
|---|---|---|---|
| 200 | hybrid | 0.36 s | 0.14 s |
| 1000 | hybrid | 0.92 s | 0.18 s |
| 200 | pure SSA | 1.80 s | 0.10 s |
| 1000 | pure SSA | 9.98 s | 0.58 s |

At 1000 particles per compartment the hybrid is about three times faster than the pure SSA here;
the gap grows with the population, since the bulk of the population is handled by the PDE.
Ensembles run in parallel across cores with `parallel=True`.

## Verification

`pytest` runs 38 tests: the method's claims on hand-built states (conservation of particles +
PDE + balance, no-push keeps the centre of mass, the capped removal never goes negative),
results known exactly (decay, diffusion, the production–degradation steady state), and the
Jacobian rule on standard systems.

The results in the paper were produced with the author's development code (srcm v1.7.1).
srcm-lite gives **bit-identical runs** to it for the same random seed: every particle count,
PDE value and balance at every step, for six test systems. The comparison is in
[`verification/`](verification/).

## Limitations

- **1D only.**
- **Leave zero-order (production) terms out of `pde(...)`.** A reaction `{} -> {"U": 1}` already
  makes particles everywhere, and they reach the PDE by conversion; adding the production term to
  the PDE counts it twice.
- **Explicit (RK4) time stepping.** Keep $D\,\Delta t / \Delta x^2 \le 1/2$; RK4 becomes unstable
  (negative densities) at about $0.69$. srcm-lite warns above $1/2$.
- **Thresholds are particle counts per compartment**, not densities.
- Reactions of **order ≤ 2**; $2A \to \varnothing$ and $2A \to B$ are not supported yet.
- **The hybrid is not always faster than the SSA.** At low populations little mass converts,
  and the PDE and bookkeeping cost more than they save. Time both on your system.

## Beyond 1D

srcm-lite is the 1D model with the method's current settings, and is the code to use and cite.
I also work on a much larger SRCM project with many more capabilities: 2D domains,
numba-accelerated solvers, a web front end for running and comparing simulations without code,
accuracy and analysis tools, and earlier and experimental conversion rules for comparison. It is
more of a hobby project and is not public, but if you are interested, please get in touch:
[cgyc20@bath.ac.uk](mailto:cgyc20@bath.ac.uk).

## Citing SRCM

If you use srcm-lite in academic work, please cite the method paper:

> Cameron, C. G., Smith, C. A., & Yates, C. A. (2025).
> *The Spatial Regime Conversion Method.* Mathematics, 13(21), 3406.
> https://doi.org/10.3390/math13213406

and the software ([`CITATION.cff`](CITATION.cff)). How AI tools were used: [`AI-STATEMENT.md`](AI-STATEMENT.md).

## License

MIT.
