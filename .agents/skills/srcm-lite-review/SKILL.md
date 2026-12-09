---
name: srcm-lite-review
description: Review checklist for any change to srcm-lite — identical-to-srcm check, conservation, readability, and the test gate. Load before committing a change to srcm-lite or reviewing one.
---

# srcm-lite change review

State pass / fail / not applicable for each item, with file:line evidence for failures.

## 1. Still identical to srcm

- [ ] `python verification/compare_with_srcm.py` prints ALL PASS (needs srcm installed).
- [ ] No change to the RNG draw order, the propensity layout, or the arithmetic of
      `_capped_removal`, `_credit_balance`, `_convert_csm`, `laplacian`, `rk4_step` — unless the
      same change is made in srcm in the same piece of work.

## 2. The method's invariants

- [ ] Particles + continuous mass + balances conserved (`test_closed_system_conserves...`).
- [ ] No cell or count can go negative.
- [ ] The split keeps mass and first moment exactly with the balance counted
      (`test_split_keeps_mass_and_first_moment_exactly`).
- [ ] A new behaviour comes with a new test; no tolerance was loosened to pass.

## 3. Readability (the point of this package)

- [ ] Each function does one thing and its docstring says what, in the paper's notation.
- [ ] No speed tricks that hide the maths: kernels stay plain loops that mirror the method;
      sums use `range_sum`, random numbers come from `Uniforms`.
- [ ] A reviewer of the paper could follow `hybrid.py` top to bottom.
- [ ] README "Differences from srcm" and "Known issues" are still true.

## 4. Gate

```bash
ruff check src tests verification
pytest
```

Both green before committing. Update `AI-STATEMENT.md` if how the code was produced or
reviewed changed.
