# srcm-lite — Spatial Regime Conversion Method

[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)](https://www.python.org/)
[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fmath13213406-blue.svg)](https://doi.org/10.3390/math13213406)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **A hybrid stochastic–deterministic solver for spatial reaction–diffusion systems in 1D.**
> An exact stochastic particle simulation (SSA) and a deterministic PDE run side by side on
> the same domain, and mass moves between them according to the local density. Where numbers
> are low, the noise that sets front speeds and extinction risk is kept; where they are high,
> the cheap PDE does the work. srcm-lite is a polished, lightweight version of the author's main
> SRCM research code. It has the current method in full (the Jacobian rule for selecting
> species, the clean-up sweep with first-moment-preserving splits, and the conversion balance),
> with pure SSA and pure PDE references, figures and animations. It is compact (about 1,800 lines of Python), numba-accelerated, tested, and
> written to be read.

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
from srcm_lite import ResultsIO, SRCMModel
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

plot_snapshots(hybrid, [0, 10, 20, 30], ssa=ssa, pde=pde, meta=meta).savefig("snapshots.pdf")
animate(hybrid, "front.mp4", ssa=ssa, pde=pde, meta=meta)   # or .gif
ResultsIO.save(hybrid, "hybrid.npz", meta=meta)
```

![FKPP front: hybrid, pure SSA and pure PDE](docs/images/fkpp_snapshots.png)

*Means of 40 runs. Dark bars: the hybrid's particles; light bars: pure SSA; outline: the hybrid's
total; dashed line: the hybrid's PDE; solid line: pure PDE. The PDE front runs ahead of the SSA;
the hybrid's front lies between the two (fitted speeds 0.587 hybrid, 0.530 SSA, 0.670 PDE).*

Progress bars show what is running (`SRCM (hybrid)`, `SSA`, `PDE`); `progress=False` turns them off.
The first run in a new environment takes a few seconds longer while numba compiles the inner loops;
the compiled code is cached for later runs.

## How it works

The domain $[0, L]$ is split into $K$ compartments of width $h = L/K$, and each compartment
into $P$ fine cells of width $\Delta x = h/P$ (the set $B_k$). Every species has both
descriptions in every compartment: a particle count $X_k$ and a continuous profile $v_j$ on the
cells. The continuous mass of compartment $k$, in particles, and its combined mass are

$$
Y_k = \sum_{j \in B_k} v_j\, \Delta x, \qquad N_k = X_k + Y_k .
$$

### Reactions and ordinary conversion

Particles jump to each neighbouring compartment at rate $D/h^2$. The PDE kinetics act on the
continuous fields; the SSA advances particle reactions and encounters between a particle and
continuous mass. For example, $A + B \to \ldots$ at rate $\kappa$ gives channels with propensities
$\kappa X_A X_B / h$, $\kappa X_A Y_B / h$ and $\kappa Y_A X_B / h$, and $2A \to \ldots$ gives
$\kappa X_A (X_A - 1)/h$ and $2\kappa X_A Y_A / h$. A product of a species that took part as
continuous mass returns to its continuous field; other products become particles.

Each species has two thresholds $\Theta_{cd} < \Theta_{dc}$, in particles per compartment, and
ordinary conversion runs at rate $\gamma$:

| Event | Propensity | Effect |
|---|---|---|
| Particle-to-continuous | $\gamma X_k$ while $N_k > \Theta_{dc}$ | one particle removed; density $1/h$ added to every cell of $B_k$ |
| Continuous-to-particle | $\gamma Y_k$ while $N_k < \Theta_{cd}$ | capped direct conversion, then the conversion balance (below) |

Between the thresholds neither direction is active. Capped direct conversion takes from each cell
what it holds, up to one particle's worth of density, so no cell goes negative:

$$
\delta_j = \min\!\left(\tfrac{1}{h},\, v_j\right), \qquad
v_j \leftarrow v_j - \delta_j \quad (j \in B_k), \qquad
\rho_k = \sum_{j \in B_k} \delta_j\, \Delta x \le 1 .
$$

### Three rules for a general reaction network

**Which species to clean up: the Jacobian rule.** Diffusion carries continuous mass ahead of the
particles, and the PDE kinetics can grow it there. When $0 < Y_k < 1$ the continuous component is
*continuous sub-particle mass* (CSM). To decide which species need treating, take each
compartment's initial state $\mathbf u_0$ with a set $\mathcal Z$ of species made absent (the
*candidate backgrounds*), and linearise the reaction terms about the absent species:

$$
J_{ij}(\mathbf u_0) = \left.\frac{\partial f^{(i)}}{\partial u^{(j)}}\right|_{\mathbf u = \mathbf u_0},
\quad i, j \in \mathcal Z, \qquad
\Lambda(\mathbf u_0) = \max_{\lambda \in \sigma(\mathbf J(\mathbf u_0))} \mathrm{Re}\,\lambda .
$$

If $\Lambda(\mathbf u_0) > 0$, the absent species in the growing eigenspace are *marked*. So the
Fisher–KPP species is marked, the infected in an SIS wave with $R_0 > 1$ is marked, and pure
diffusion or decay never is. Immediately after each PDE step, a *clean-up sweep* converts the CSM
of every marked species in every compartment with $0 < Y_k < 1$ and $N_k < \Theta_{cd}$.

**Where to put the converted mass: the split.** Particles are counted at the compartment centre
$x_k$, so converting mass whose centroid $\eta_k$ is off-centre shifts it by up to $h/2$; at the
leading edge of a front this pushes mass forward. If the profile leans towards a neighbour
$\ell = k \pm 1$ holding $Y_\ell \ge 1$, the sweep removes the whole profile and splits it between
$x_k$ and $x_\ell$ so that mass and first moment are both kept:

$$
\zeta_k = Y_k \frac{|\eta_k - x_k|}{h}, \qquad p_k = Y_k - \zeta_k, \qquad p_k x_k + \zeta_k x_\ell = Y_k \eta_k .
$$

$\zeta_k$ is added to the continuous field of $\ell$ and $p_k$ is credited for conversion in $k$.
Otherwise the sweep applies capped direct conversion.

**How many particles to emit: the conversion balance.** With $\rho_k$ the mass credited for
conversion ($\rho_k$ above, or $p_k$ for a split), each compartment keeps a balance $b_k$, initially
zero. With $\tilde b = b_k + \rho_k$ and $U \sim \mathrm{Unif}(0, 1)$,

$$
C = \begin{cases} 1, & \tilde b \ge 1, \\ \mathbf 1\{U < \tilde b\}, & 0 < \tilde b < 1, \\ 0, & \tilde b \le 0, \end{cases}
\qquad X_k \leftarrow X_k + C, \qquad b_k \leftarrow \tilde b - C .
$$

The balance stays in $(-1, 1)$, and particles + continuous mass + balances is conserved exactly.
Independent stochastic rounding (one particle with probability $\rho_k$) would instead let the
mass error of a run grow without bound.

### One time step

1. **Stochastic interval**, continuous profiles frozen: jumps, reactions and ordinary conversion.
2. **One PDE step** (RK4, three-point Laplacian):
   $\partial_t v = D\,\partial_{xx} v + f(v)$. You supply only the reaction terms $f$.
3. **Clean-up sweep** over the CSM of the marked species: a split where a neighbour qualifies,
   capped direct conversion otherwise, then the conversion balance.

## API

| | |
|---|---|
| `SRCMModel(species, boundary)` | `"zero-flux"` or `"periodic"` |
| `.diffusion(U=D)`, `.rates(k=...)`, `.reaction(reactants, products, rate="k")` | the reaction network (orders 0–2) |
| `.conversion(threshold=..., rate=γ)` | per species, one threshold or `[Θ_cd, Θ_dc]`, in particles per compartment |
| `.pde(fn)` | `fn(U, V, ..., rates)` returns the reaction terms $f$, one array per species |
| `.cleanup(enable=True)` | the clean-up sweep for the marked species (on by default) |
| `.run(mode, L, K, pde_multiple=4, total_time, dt, init_counts, init_pde=None, repeats=1, output="single", seed=0, parallel=False, progress=True)` | `mode`: `"hybrid"`, `"ssa"`, `"pde"`; `output`: `"single"`, `"mean"`, `"trajectories"`, `"final"`; repeat $i$ uses seed `seed + i` |
| results | srcm 1.7.1's containers: `SimulationResults` (`"single"`/`"mean"`: `.time`, `.ssa` (species, K, T), `.pde` (species, K·P, T), `.balance`), `TrajectoryResults` (a leading repeats axis), `FinalResult` (`.final_ssa`, `.final_pde`, `.t_final`), `PDEResults`; `.coarse_mass()` = particles + continuous mass per compartment. A pure SSA run has `pde=None` and `pde_multiple=1` |
| `ResultsIO.save(results, path, meta=meta)`, `ResultsIO.load(path)` | srcm's `.npz` layout: files are interchangeable with srcm 1.7.1 |
| `PDEModel(species, boundary).diffusion(...).pde(fn).run(L, K, total_time, dt, init)` | srcm's pure PDE model: `fn(U, ..., x)`, `K` PDE cells, `init` densities; same RK4 and stencil as the hybrid |
| meta | srcm's keys; `meta["cleanup"]["species"]` are the marked species, `["lambda_max"]` is Λ |
| `srcm_lite.plotting` | `plot_snapshots`, `plot_wavespeed`, `plot_total_mass`, `plot_hde` |
| `srcm_lite.animation` | `animate(hybrid, path, ssa=None, pde=None, fps=20, step=1)`: `.mp4` (needs ffmpeg) or `.gif` |
| `srcm_lite` | `front_position`, `fit_wavespeed`, `hde`; srcm's `load_results` (a handle with `.coarse_mass()`) and `compute_hde_curves(srcm, ssa, ssa2, pde)` for saved runs. srcm's other analysis tools and figures read srcm-lite's files unchanged |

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
  hybrid.py      the method: the time step, ordinary conversion, the clean-up sweep and split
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

The stochastic loops of both the hybrid and the pure SSA are compiled with numba. Random numbers
are drawn in blocks from numpy's generator, which gives exactly the same sequence as drawing them
one at a time, so compiling changes the speed and nothing else.

The hybrid saves time by handling dense regions with the PDE, so its advantage over the pure SSA
grows with the population. Mean time per run for a Fisher–KPP front (K = 100 compartments,
T = 25, thresholds at 60% and 80% of the carrying capacity, 3 runs each):

| Carrying capacity (particles per compartment) | Pure SSA | SRCM | Speed-up |
|---|---|---|---|
| 50 | 0.04 s | 0.07 s | 0.6× |
| 200 | 0.16 s | 0.07 s | 2.2× |
| 1000 | 0.83 s | 0.13 s | 6.5× |
| 5000 | 4.59 s | 0.44 s | 10.4× |

At small populations little mass converts, and the PDE step and bookkeeping cost more than they
save, so the pure SSA can be faster. Ensembles run in parallel across cores with `parallel=True`.

## Verification

`pytest` runs 75 tests (the 38 that compare with srcm 1.7.1 are skipped when it is not
installed): the method's claims on hand-built states (conservation of particles + continuous
mass + balance, the split keeps mass and first moment, capped direct conversion never goes
negative), results known exactly (decay, diffusion, the production–degradation steady state), and the
Jacobian rule on standard systems; and the results, metadata and `.npz` files against srcm
1.7.1's (the same containers and shapes, files each reads from the other, the same HDE curves).

The results in the paper were produced with the main SRCM project (srcm v1.7.1).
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

## The main SRCM project

srcm-lite is a polished, lightweight version of the author's main SRCM project. It contains
all of the current research: the method as published, in 1D, with everything needed to run,
compare and analyse simulations.

The main project is a working research code base. It is where the method is developed and
tested, so it also carries a lot that most users do not need: earlier and experimental
conversion rules, development tooling, and work in progress. It also offers capabilities
beyond srcm-lite, including:

- **2D** domains;
- a **web front end** for setting up, running, animating and comparing simulations without code;
- further **analysis tools**, such as accuracy (HDE) comparisons and run management.

It is not public, but if you are interested in any of this, please get in touch:
[cgyc20@bath.ac.uk](mailto:cgyc20@bath.ac.uk).

## Citing SRCM

If you use srcm-lite in academic work, please cite the method paper:

> Cameron, C. G., Smith, C. A., & Yates, C. A. (2025).
> *The Spatial Regime Conversion Method.* Mathematics, 13(21), 3406.
> https://doi.org/10.3390/math13213406

and the software ([`CITATION.cff`](CITATION.cff)). How AI tools were used: [`AI-STATEMENT.md`](AI-STATEMENT.md).

## License

MIT.
