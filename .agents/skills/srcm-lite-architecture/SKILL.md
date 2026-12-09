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

## Method in one paragraph

Each species is particles X_k per compartment (width h = L/K) and a PDE density v_j on
P cells per compartment (dx = h/P). Y_k = PDE mass in k, N_k = X_k + Y_k. Every dt:
(1) Gillespie with the PDE frozen: jumps (rate D/h² each way), particle→PDE where
N_k > Θ_dc (rate γX_k), PDE→particle where N_k < Θ_cd (rate γY_k; capped removal then
balanced conversion), hybrid reaction channels; (2) one RK4 step of the PDE;
(3) no-push resolution of traces (0 < Y_k < 1, N_k < Θ_cd) for the species the
Jacobian rule picked from the initial state.

## Files

| File | Responsibility |
|---|---|
| `hybrid.py` | `HybridEngine`: the run loop, Gillespie interval, `_refresh` (propensities of one compartment), `_jump`, `_capped_removal`, `_balanced`, `_clean_up_traces`, `_no_push`. **The method.** |
| `reactions.py` | `Reaction`, `Channel`, `channels_for`: split each reaction into hybrid channels (DD/DC/CD), state changes, propensities. |
| `cleanup.py` | Jacobian rule (`growing_species`). |
| `pde.py` | Laplacian stencil, RK4, user-RHS wrapper, pure PDE run. |
| `ssa.py` | Pure SSA reference (`SSAEngine`). |
| `model.py` | `SRCMModel` builder + `run()` (modes hybrid/ssa/pde; outputs single/mean/trajectories/final). |
| `domain.py` | `Domain` (L, K, P, boundary). |
| `results.py` | `Results`, `load`, `ResultsIO` (srcm-compatible call shape). |
| `analysis.py`, `plotting.py`, `animation.py` | front/wavespeed, HDE; paper figures; mp4/gif animation. |
| `verification/` | `systems.py` (shared test systems), `compare_with_srcm.py`. |

Propensity vector layout (both must match srcm exactly): blocks of K,
`[jumps s | PDE→particle s | particle→PDE s | channels r]`. Channel order = reaction
order, then DD, DC(, CD) within a reaction.

## Contracts

1. **Bit-identical to srcm 1.7.1 (the version it was built from; later srcm versions are not the reference).** Same seed ⇒ same particles, PDE, balance at every
   step. This is the main evidence of correctness. It depends on: the RNG draw order
   (r1, r2, then one uniform for a jump or a PDE→particle event; no-push draws only as
   in `_no_push`), the propensity layout, and the exact float arithmetic of the PDE,
   capped removal, balance and no-push. Any edit that changes these must be made in
   srcm too, or it breaks the comparison.
2. **Conservation.** Particles + PDE mass + balance is conserved exactly by
   conversions and no-push (closed systems: to round-off). |balance| < 1.
3. **Never negative.** Capped removal takes min(1/h, max(v_j, 0)) per cell; channels
   that take PDE mass fire only where every cell holds ≥ 1/h.
4. **PDE RHS = reaction terms only**, and no zero-order terms (they make particles).
5. **The method's current settings only.** No developer options; refuse them with a clear error.

## Where things go

- A change to the method → discuss first; it must land in srcm and srcm-lite together
  and keep `pytest` (including `test_same_as_srcm.py`) green.
- New analysis or a new figure → `analysis.py` / `plotting.py`, taking `Results`.
- New example → `examples/`, runnable as `python examples/<name>.py --out ...`.
- Never add 2D, a CLI or a web app here: those belong in srcm.
- Any sum inside the kernels must use `range_sum`/`pairwise_sum` (numpy's order), and random
  numbers must come from `Uniforms`, or runs stop being bit-identical.
