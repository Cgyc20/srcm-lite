# Statement on AI use in srcm-lite

srcm-lite was produced with the help of a generative AI coding assistant (Claude,
Anthropic; December 2026), by cutting the full srcm library down to the 1D method.

The method itself (balanced conversion, the capped removal, no-push trace clean-up and
the Jacobian rule), its theory and every experiment are the author's.

Correctness does not rest on the assistant. srcm-lite is checked against the full srcm
library, which it reproduces bit for bit for the same seed (`verification/`), and
against results known exactly (`tests/`). The author has read the method files
(`hybrid.py`, `reactions.py`, `cleanup.py`, `pde.py`, `ssa.py`) line by line.

<!-- Keep the last sentence true: edit it to say what you have reviewed, and when. -->
