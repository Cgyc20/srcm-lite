# AGENTS.md — instructions for AI coding agents using srcm-lite

srcm-lite is the 1D implementation of the Spatial Regime Conversion Method (SRCM):
a hybrid of a spatial Gillespie SSA (particles, where numbers are low) and a PDE (where they
are high), with the Jacobian rule for selecting species, the clean-up sweep over continuous
sub-particle mass (CSM) with first-moment-preserving splits, and the conversion balance.
Reference: Cameron, Smith & Yates (2025), Mathematics 13(21) 3406.

## Skills

- Writing or running experiments → read `.agents/skills/srcm-lite-usage/SKILL.md` first.
- Changing the library → `.agents/skills/srcm-lite-architecture/SKILL.md`, then
  `.agents/skills/srcm-lite-review/SKILL.md` before committing.

## Rules

1. **Experiments live outside this repository.** Ask the user where to put scripts and
   outputs (or follow their project's layout). Never write them into `src/`, `tests/` or
   `examples/` unless asked to add an example.
2. **Never report a number you did not compute.** Every number comes from a saved `.npz`
   (or a printed result of a script you ran); say which file.
3. **Agree the parameters with the user before long runs**: species, reactions and rates,
   D, L, K, pde_multiple, dt, total_time, thresholds, γ, initial condition, repeats.
4. **Check the time step**: `D*dt/dx**2 <= 0.5` with `dx = L/(K*pde_multiple)`.
5. **`pde(fn)` holds reaction terms only**: no Laplacian, and no zero-order (production)
   terms, which the particle reactions already provide.
6. **Always compare** a hybrid result with `mode="ssa"` (the truth) and `mode="pde"` (the
   mean field) on the same model before drawing conclusions. Use `repeats` ≥ 20 for means.
7. Start with a short smoke run (small `total_time`, `repeats=2`) before the full run.
8. After library changes: `ruff check src tests && pytest`.

## Typical session

1. Write the model with `SRCMModel` (see the usage skill's template).
2. Smoke run, then the full hybrid / SSA / PDE runs; `save()` each result.
3. Figures with `srcm_lite.plotting`, animation with `srcm_lite.animation.animate`.
4. Report: what was run, where the files are, the key numbers with their source, and any
   warnings (time step, a balance near ±1, hybrid far from SSA).
