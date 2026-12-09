# Verification against srcm

`compare_with_srcm.py` checks srcm-lite against the author's development code (srcm 1.7.1) (install both in
one environment, e.g. `pip install -e ../srcm-project -e .`). `systems.py` holds the six
test systems, written once and built in either library. The same comparison runs in
`pytest` (`tests/test_same_as_srcm.py`), and is skipped when srcm is not installed.
`tests/test_srcm_format.py` checks the outputs against srcm's: the same result containers,
shapes and dtypes for every mode and output, the same metadata, `.npz` files each library
reads from the other, and the same `load_results` / `compute_hde_curves` numbers.

Run on 9 December 2026 (srcm-lite 0.1.0 with srcm's outputs, against srcm 1.7.1 from its
git tag): `compare_with_srcm.py` ALL PASS; `pytest` 75 passed.

Last run (8 December 2026, srcm-lite 0.1.0): all checks pass against srcm 1.7.1; an extra
FKPP run (L = 100, K = 100, T = 25, 8 seeds) was identical in all 8, and 120 further runs
(20 seeds for each of the six systems) were all identical. With srcm-lite's compiled
loops, the pure SSA also matches the same loop run as plain Python exactly.
