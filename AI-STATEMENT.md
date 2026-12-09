# Statement on the use of AI

The Spatial Regime Conversion Method and its implementation here are the author's own work.
That covers the method itself, its theory and mathematics (the conversion thresholds, the capped
removal and balanced conversion, the no-push trace clean-up and the Jacobian rule), the design
of the software and its interface, the choice of test systems, and every experiment and result.

Generative AI coding assistants (Claude, Anthropic) were used to support the software
engineering in specific areas:

- code quality: refactoring, readability, consistent naming and style;
- testing: test scaffolding and the consistency checks in `verification/`;
- documentation: docstrings, the README and the examples;
- figures: plotting and animation code;
- packaging and project configuration.

The author directed and reviewed this work and takes full responsibility for the code.

Correctness does not rest on the AI tools. It rests on the test suite, which checks the
method's conservation properties and results known exactly, and on the comparison with the
author's development code (srcm v1.7.1, used for the results in the paper), which srcm-lite
reproduces bit for bit for identical random seeds.
