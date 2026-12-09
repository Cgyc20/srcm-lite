# Verification against srcm

`compare_with_srcm.py` checks srcm-lite against the author's development code (srcm 1.7.1) (install both in
one environment, e.g. `pip install -e ../srcm-project -e .`). `systems.py` holds the six
test systems, written once and built in either library. The same comparison runs in
`pytest` (`tests/test_same_as_srcm.py`), and is skipped when srcm is not installed.

Last run (8 December 2026, srcm-lite 0.1.0): all checks pass against srcm 1.7.1; an extra
FKPP run (L = 100, K = 100, T = 25, 8 seeds) was identical in all 8; srcm-lite took
0.46 s per run against 0.11 s for srcm (numba).
