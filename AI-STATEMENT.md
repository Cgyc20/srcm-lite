# Statement on the use of AI

srcm-lite is the author's work. It is the 1D implementation of the Spatial Regime Conversion
Method, which the author developed during his PhD at the University of Bath with his
supervisors, Prof. Kit Yates and Dr. Cameron Smith.

The author is responsible for:

- **the method**: its theory and mathematics, including the two conversion thresholds, the
  capped direct conversion, the conversion balance, the clean-up sweep over continuous
  sub-particle mass with its first-moment-preserving split, and the Jacobian rule;
- **the code it comes from**: the research scripts written at the start of the PhD and the
  development code base (srcm) built from them, which produced the results in the paper;
- **the design of srcm-lite**: what it contains, its interface (`SRCMModel` and its three
  modes), which version of the method it implements (srcm v1.7.1), and the requirement that
  it reproduce the development code exactly;
- **the science**: the test systems, their parameters, every experiment and result, and the
  style of the figures and animations;
- **review**: the author directed all of the work below, reviewed it, and takes full
  responsibility for the code.

Generative AI coding assistants (Claude, Anthropic) were used as a tool under the author's
direction, to help write and refine parts of the software:

- code quality: refactoring, readability, consistent naming and style;
- performance: compiling the event loops with numba;
- testing: test scaffolding and the consistency checks in `verification/`;
- documentation: docstrings, the README and the examples;
- plotting and animation code, packaging and project configuration.

Correctness does not rest on the AI tools. It rests on the test suite, which checks the
method's conservation properties and results known exactly, and on the comparison with the
author's development code (srcm v1.7.1), which srcm-lite reproduces bit for bit for
identical random seeds.
