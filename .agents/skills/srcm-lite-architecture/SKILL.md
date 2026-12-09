---
name: srcm-lite-architecture
description: Developer map of srcm-lite, the 1D implementation of the Spatial Regime Conversion Method — what each file does, the conservation contracts, and the rule that srcm-lite must stay bit-identical to the author's development code (srcm 1.7.1). Load before changing anything in srcm-lite/src/.
---

# srcm-lite architecture

srcm-lite is the published implementation of SRCM in 1D, with the method's current
settings: ~1,800 lines of Python, with the event loops compiled by numba (`_kernels.py`). The author's larger development code (`srcm-project`,
package `srcm`, not public) is where 2D, the web front end and experimental rules live.
**srcm-lite is meant to be read and explained**: the compiled loops are plain array loops that
mirror the method step by step, and `NUMBA_DISABLE_JIT=1` runs them as Python.

## Method in one paragraph (names as in the paper, draft 12)

Each species has particles X_k per compartment (width h = L/K) and a continuous profile v_j
on P fine cells per compartment (dx = h/P). Y_k = continuous mass in k, N_k = X_k + Y_k.
Every dt: (1) a stochastic interval with the profiles frozen: jumps (rate D/h² each way),
ordinary conversion (particle-to-continuous at rate γX_k while N_k > Θ_dc;
continuous-to-particle at rate γY_k while N_k < Θ_cd, by capped direct conversion and then
the conversion balance), reaction channels; (2) one RK4 step of the PDE; (3) the clean-up
sweep over continuous sub-particle mass (CSM: 0 < Y_k < 1, N_k < Θ_cd) of the species marked
by the Jacobian rule: a first-moment-preserving split to a neighbour with Y ≥ 1, otherwise
capped direct conversion.

Vocabulary to use (and not to use): CSM, not "trace"; the split, not "no-push"; the conversion
balance, not "balanced conversion"; capped direct conversion (mass removed ρ_k); marked species
(the set M), not "cleaned"; candidate backgrounds, absent species Z, J(u_0), Λ(u_0).

## Files

| File | Responsibility |
|---|---|
| `hybrid.py` | `HybridEngine`: `run` (the time step), `_stochastic_interval` (calls the kernel), `_capped_removal`, `_credit_balance`, `_clean_up_sweep`, `_convert_csm` (the split). **The method.** |
| `_kernels.py` | numba loops: `stochastic_interval`, `refresh_compartment`/`refresh_all`, `capped_removal`, `credit_balance`, `ssa_run`; the records `Grid`, `SpeciesParams`, `ChannelTable`, `SSASpecies`, `ReactionTable`; `Uniforms`, `range_sum`. |
| `reactions.py` | `Reaction`, `Channel`, `channels_for`: split each reaction into hybrid channels (kinds `zero_order`, `first_order`, `same_two_particles`, `same_mixed`, `two_particles`, `particle_continuous`, `continuous_particle`), what they change, propensities. |
| `cleanup.py` | Jacobian rule (`growing_species`, `restricted_jacobian`). |
| `pde.py` | Laplacian stencil, RK4, user-RHS wrapper, pure PDE run, `PDEModel` (srcm's pure PDE builder), the time-step check. |
| `ssa.py` | Pure SSA reference (`SSAEngine`). |
| `model.py` | `SRCMModel` builder + `run()` (modes hybrid/ssa/pde; outputs single/mean/trajectories/final), srcm's run metadata. |
| `domain.py` | `Domain` (L, K, P, boundary), with srcm's names as aliases. |
| `results.py` | srcm 1.7.1's containers (`SimulationResults`, `TrajectoryResults`, `FinalResult`, `PDEResults`) and `ResultsIO` in srcm's `.npz` layout. |
| `analysis.py`, `plotting.py`, `animation.py` | front/wavespeed, HDE, srcm's `load_results`/`compute_hde_curves`; paper figures; mp4/gif animation. |
| `verification/` | `systems.py` (shared test systems), `compare_with_srcm.py`. |

Propensity vector layout (must match srcm exactly): blocks of K,
`[jumps s | continuous-to-particle s | particle-to-continuous s | channels r]`. Channel order =
reaction order, then particle+particle, particle+continuous (, continuous+particle) within a
reaction.

## Contracts

1. **Bit-identical to srcm 1.7.1 (the main project's version used for the paper).** Same seed ⇒
   same particles, continuous profiles and balances at every step. This is the main evidence of
   correctness. It depends on: the RNG draw order (r1, r2, then one uniform for a jump or a
   continuous-to-particle event; the split draws only as in `_convert_csm`), the propensity
   layout, and the exact float arithmetic of the PDE, capped direct conversion, the balance and
   the split.
2. **Conservation.** Particles + continuous mass + balances is conserved exactly by conversion
   and the split (closed systems: to round-off). |b_k| < 1.
3. **Never negative.** Capped direct conversion takes min(1/h, max(v_j, 0)) per cell; channels
   that take continuous mass fire only where every cell holds ≥ 1/h.
4. **PDE RHS = reaction terms only**, and no zero-order terms (they make particles).
5. **The method's current settings only.** No developer options; refuse them with a clear error.
6. **srcm 1.7.1's outputs.** run() returns srcm's containers with its shapes and dtypes, meta has
   srcm's keys, and `ResultsIO` writes srcm's `.npz` layout (`tests/test_srcm_format.py`).

## Where things go

- A change to the method → discuss first; it must land in srcm and srcm-lite together
  and keep `pytest` (including `test_same_as_srcm.py`) green.
- New analysis or a new figure → `analysis.py` / `plotting.py`, taking the result containers.
- New example → `examples/`, runnable as `python examples/<name>.py --out ...`.
- Never add 2D, a CLI or a web app here: those belong in srcm.
- Any sum inside the kernels must use `range_sum`/`pairwise_sum` (numpy's order), and random
  numbers must come from `Uniforms`, or runs stop being bit-identical.
