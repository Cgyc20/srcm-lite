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

from . import _kernels as kernels
from .domain import Domain
from .reactions import Reaction

_REACTION_KINDS = {"zero_order": kernels.REACTION_ZERO_ORDER, "first_order": kernels.REACTION_FIRST_ORDER,
                   "same_pair": kernels.REACTION_SAME_PAIR, "pair": kernels.REACTION_PAIR}


class SSAEngine:
    """Runs the pure SSA for one model on one domain. Built by SRCMModel.run()."""

    def __init__(self, domain: Domain, species: List[str], D: np.ndarray,
                 reactions: List[Reaction], rates: dict):
        self.domain = domain
        self.n_species = len(species)
        index = {name: i for i, name in enumerate(species)}
        K = domain.K

        jump = np.asarray(D, dtype=float) * (1.0 / domain.h ** 2)   # D/h^2, one direction
        wall_scale = np.ones(K)
        if domain.boundary == "zero-flux":
            wall_scale[0] = wall_scale[K - 1] = 0.5                 # see the module docstring
        self.params = kernels.SSASpecies(jump=jump, jump_total=jump + jump, wall_scale=wall_scale)

        # the reactions as arrays: kind, rate, the reactant species, and the stoichiometry
        # matrix (net change of each species, one column per reaction)
        n_reactions = len(reactions)
        kind = np.zeros(n_reactions, dtype=np.int64)
        rate = np.zeros(n_reactions)
        reactant_a = np.full(n_reactions, -1, dtype=np.int64)
        reactant_b = np.full(n_reactions, -1, dtype=np.int64)
        stoichiometry = np.zeros((self.n_species, n_reactions), dtype=np.int64)
        for r, rx in enumerate(reactions):
            reactant_species = [index[name] for name in rx.reactants]
            if rx.order == 0:
                kind_name = "zero_order"
            elif rx.order == 1:
                kind_name = "first_order"
            elif rx.order == 2:
                kind_name = "pair" if len(reactant_species) == 2 else "same_pair"
            else:
                raise NotImplementedError("reactions of order 3 or more are not supported")
            kind[r] = _REACTION_KINDS[kind_name]
            rate[r] = float(rates[rx.rate])
            if reactant_species:
                reactant_a[r] = reactant_species[0]
            if len(reactant_species) == 2:
                reactant_b[r] = reactant_species[1]
            for name, count in rx.reactants.items():
                stoichiometry[index[name], r] -= count
            for name, count in rx.products.items():
                stoichiometry[index[name], r] += count
        self.reactions = kernels.ReactionTable(kind=kind, rate=rate, reactant_a=reactant_a,
                                               reactant_b=reactant_b, stoichiometry=stoichiometry)

    def run(self, X0: np.ndarray, total_time: float, dt: float, seed: int, progress: bool = False):
        """Run one realisation. X0: particles, shape (n_species, K).
        Returns time (T,) and X (n_species, K, T), recorded at t = 0, dt, 2dt, ...

        The event loop runs compiled (kernels.ssa_run); it only comes back here to have its
        random numbers refilled, and the progress bar advances as recorded times are passed."""
        random = kernels.Uniforms(np.random.default_rng(seed))
        domain, K = self.domain, self.domain.K
        X = np.asarray(X0).astype(np.int64).copy()
        n_steps = int(np.floor(total_time / dt)) + 1
        time = np.arange(n_steps, dtype=float) * dt
        X_out = np.zeros(X.shape + (n_steps,), dtype=np.int64)
        X_out[..., 0] = X

        propensities = np.zeros((self.n_species + len(self.reactions.kind)) * K)
        kernels.ssa_refresh_all(X, propensities, K, domain.h, self.params, self.reactions)

        bar = tqdm(total=n_steps - 1, desc="SSA", unit="step", disable=not progress)
        t, last_recorded, finished = 0.0, 0, False
        while not finished:
            before = last_recorded
            t, random.next, last_recorded, finished = kernels.ssa_run(
                t, total_time, dt, X, X_out, last_recorded, propensities,
                random.values, random.next, K, domain.h, domain.boundary == "periodic",
                self.params, self.reactions)
            bar.update(last_recorded - before)
            if not finished:
                random.refill()
        bar.close()
        return time, X_out
