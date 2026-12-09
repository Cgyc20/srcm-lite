"""Pure SSA: the reference the hybrid is compared against.

The standard spatial Gillespie algorithm on the same K compartments: particles
jump left or right at rate D/h^2 each, and each reaction fires in each
compartment at its mass-action propensity

    0 -> ...      rate * h
    A -> ...      rate * X_A
    2A -> ...     rate * X_A (X_A - 1) / h
    A + B -> ...  rate * X_A X_B / h

The state is recorded on the grid t = 0, dt, 2dt, ...: the value at a grid time
is the state just before the first event after it.

Zero-flux walls (as in the development code's SSA): in the two end compartments the
jump propensity is halved and both directions point inwards, so a particle there
leaves at rate D/h^2, towards the interior.
"""
from __future__ import annotations

from typing import List

import numpy as np
from tqdm.auto import tqdm

from . import _kernels as kern
from .domain import Domain
from .reactions import Reaction

_KINDS = {"zero": kern.RX_ZERO, "first": kern.RX_FIRST, "same": kern.RX_SAME, "pair": kern.RX_PAIR}


class SSAEngine:
    def __init__(self, domain: Domain, species: List[str], D: np.ndarray,
                 reactions: List[Reaction], rates: dict):
        self.d = domain
        self.n = len(species)
        index = {s: i for i, s in enumerate(species)}
        K = domain.K
        self.jump = np.asarray(D, dtype=float) * (1.0 / domain.h ** 2)   # per direction
        self.jump_total = self.jump + self.jump
        self.scale = np.ones(K)
        if domain.boundary == "zero-flux":
            self.scale[0] = self.scale[K - 1] = 0.5
        # reactions as arrays (kind, rate, reactant species) and a stoichiometry matrix
        m = len(reactions)
        self.rx_kind = np.zeros(m, dtype=np.int64)
        self.rx_rate = np.zeros(m)
        self.rx_a = np.full(m, -1, dtype=np.int64)
        self.rx_b = np.full(m, -1, dtype=np.int64)
        self.stoich = np.zeros((self.n, m), dtype=np.int64)
        for j, rx in enumerate(reactions):
            idx = [index[s] for s in rx.reactants]
            kind = {0: "zero", 1: "first", 2: "pair" if len(idx) == 2 else "same"}.get(rx.order)
            if kind is None:
                raise NotImplementedError("reactions of order 3 or more are not supported")
            self.rx_kind[j] = _KINDS[kind]
            self.rx_rate[j] = float(rates[rx.rate])
            if idx:
                self.rx_a[j] = idx[0]
            if len(idx) == 2:
                self.rx_b[j] = idx[1]
            for s, c in rx.reactants.items():
                self.stoich[index[s], j] -= c
            for s, c in rx.products.items():
                self.stoich[index[s], j] += c

    def run(self, X0: np.ndarray, total_time: float, dt: float, seed: int, progress: bool = False):
        """Returns time (T,) and X (n_species, K, T). The Gillespie loop runs compiled
        (kern.ssa_run); the progress bar advances as recorded times are reached."""
        u = kern.Uniforms(np.random.default_rng(seed))
        d, K = self.d, self.d.K
        X = np.asarray(X0).astype(np.int64).copy()
        n_steps = int(np.floor(total_time / dt)) + 1
        time = np.arange(n_steps, dtype=float) * dt
        X_out = np.zeros(X.shape + (n_steps,), dtype=np.int64)
        X_out[..., 0] = X

        prop = np.zeros((self.n + len(self.rx_kind)) * K)
        for k in range(K):
            kern.ssa_refresh(k, X, prop, K, d.h, self.scale, self.jump_total, self.rx_kind,
                             self.rx_rate, self.rx_a, self.rx_b)
        bar = tqdm(total=n_steps - 1, desc="SSA", unit="step", disable=not progress)
        t, recorded, finished = 0.0, 0, False
        while not finished:
            before = recorded
            t, u.pos, recorded, finished = kern.ssa_run(
                t, total_time, dt, X, X_out, recorded, prop, u.u, u.pos, K, d.h,
                d.boundary == "periodic", self.scale, self.jump, self.jump_total,
                self.rx_kind, self.rx_rate, self.rx_a, self.rx_b, self.stoich)
            bar.update(recorded - before)
            if not finished:
                u.refill()
        bar.close()
        return time, X_out
