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

from .domain import Domain
from .reactions import Reaction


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
        # reactions as (kind, rate, reactant indices) and a stoichiometry matrix
        self.reactions = []
        self.stoich = np.zeros((self.n, len(reactions)), dtype=int)
        for j, rx in enumerate(reactions):
            idx = [index[s] for s in rx.reactants]
            kind = {0: "zero", 1: "first", 2: "pair" if len(idx) == 2 else "same"}.get(rx.order)
            if kind is None:
                raise NotImplementedError("reactions of order 3 or more are not supported")
            self.reactions.append((kind, float(rates[rx.rate]), idx))
            for s, c in rx.reactants.items():
                self.stoich[index[s], j] -= c
            for s, c in rx.products.items():
                self.stoich[index[s], j] += c

    def _neighbour(self, k: int, left: bool) -> int:
        K = self.d.K
        if self.d.boundary == "periodic":
            return (k - 1) % K if left else (k + 1) % K
        if k == 0:
            return 1          # reflect inwards
        if k == K - 1:
            return K - 2      # reflect inwards
        return k - 1 if left else k + 1

    def _refresh(self, X, k: int) -> None:
        """Recompute every propensity in compartment k."""
        n, K, a, h = self.n, self.d.K, self.a, self.d.h
        inv_h = 1.0 / h
        for s in range(n):
            a[s * K + k] = self.scale[k] * self.jump_total[s] * float(X[s, k])
        for j, (kind, rate, idx) in enumerate(self.reactions):
            if kind == "zero":
                val = rate * h
            elif kind == "first":
                val = rate * float(X[idx[0], k])
            elif kind == "same":
                m = float(X[idx[0], k])
                val = rate * m * (m - 1.0) * inv_h
            else:
                val = rate * float(X[idx[0], k]) * float(X[idx[1], k]) * inv_h
            a[(n + j) * K + k] = val

    def run(self, X0: np.ndarray, total_time: float, dt: float, seed: int, progress: bool = False):
        """Returns time (T,) and X (n_species, K, T)."""
        rng = np.random.default_rng(seed)
        n, K = self.n, self.d.K
        X = np.asarray(X0).astype(int).copy()
        n_steps = int(np.floor(total_time / dt)) + 1
        time = np.arange(n_steps, dtype=float) * dt
        X_out = np.zeros(X.shape + (n_steps,), dtype=int)
        X_out[..., 0] = X
        recorded = 0  # last grid index written

        self.a = np.zeros((n + len(self.reactions)) * K)
        for k in range(K):
            self._refresh(X, k)

        bar = tqdm(total=n_steps - 1, desc="SSA", unit="step", disable=not progress)
        t = 0.0
        while t < total_time:
            a0 = float(self.a.sum())
            if a0 <= 0.0:
                break  # nothing can happen any more
            r1, r2, r3 = rng.random(3)
            t_next = t + (1.0 / a0) * np.log(1.0 / r1)
            # grid times passed before this event see the state before it
            last = min(int(t_next / dt), n_steps - 1)
            if last > recorded:
                X_out[..., recorded + 1:last + 1] = X[..., None]
                bar.update(last - recorded)
                recorded = last
            t = t_next

            idx = int(np.searchsorted(np.cumsum(self.a), r2 * a0))
            idx = min(idx, len(self.a) - 1)
            block, k = divmod(idx, K)
            if block < n:                       # a particle jumps
                s = block
                if X[s, k] <= 0:
                    continue
                target = self._neighbour(k, left=r3 * self.jump_total[s] < self.jump[s])
                X[s, k] -= 1
                X[s, target] += 1
                self._refresh(X, k)
                self._refresh(X, target)
            else:                               # a reaction
                X[:, k] += self.stoich[:, block - n]
                self._refresh(X, k)

        X_out[..., recorded + 1:] = X[..., None]  # nothing happened after the last event
        bar.update(n_steps - 1 - recorded)
        bar.close()
        return time, X_out
