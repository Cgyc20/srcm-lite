"""The Jacobian rule: which species are marked for the clean-up sweep.

The PDE can amplify continuous sub-particle mass (0 < Y_k < 1) beyond the last particle
and drag a front forward. For each species we ask: would the reaction kinetics grow a
small introduction of it?

Candidate backgrounds (the set E) are built from the initial concentrations: each
compartment's initial state with every nonempty set Z of species made absent, the present
species (P) held at their reference values u_0. Linearising the reaction terms about the
absent species gives

    dw/dt = J(u_0) w,     J_ij(u_0) = d f^(i) / d u^(j) at u_0,   i, j in Z,

the reaction Jacobian restricted to the absent species, with largest linear growth rate
Lambda(u_0) = max Re(spectrum of J(u_0)). If Lambda(u_0) > 0, the absent species in the
growing eigenspace are marked (the set M). The rule is applied once, from the initial
condition.

It counts loss against growth (SIS with R0 < 1 is not marked), sees growth over several
reactions (A -> B -> 2A is marked) and ignores growth that needs two absent particles
(2U -> 3U is not marked). Only the user's PDE terms are used; see also "dynamical
autocatalysis" (Unterberger & Nghe 2022, arXiv:2109.01130).
"""
from __future__ import annotations

from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REL_STEP = 1e-4       # finite-difference step, relative to the largest concentration
_REL_TOL = 1e-8        # Lambda counts as growth only above this (relative to the size of J)
_EIGVEC_TOL = 1e-9     # a species is in an eigenvector if its weight is above this (relative)


def restricted_jacobian(f: Callable, rates: Dict[str, float], u0: np.ndarray,
                        Z: Sequence[int]) -> np.ndarray:
    """J(u0) = d f_Z / d u_Z at u0, for the absent species Z (u0[Z] = 0).

    One-sided differences (a concentration cannot go below zero), improved by Richardson
    extrapolation: the difference quotient D(eps) = J + c eps + O(eps^2), so
    2 D(eps/2) - D(eps) = J + O(eps^2)."""
    step = _REL_STEP * max(1.0, float(np.max(np.abs(u0))))
    nz = len(Z)

    def difference_quotient(eps: float) -> np.ndarray:
        # f is evaluated once on a batch of states, one per column: column 0 is u0 itself,
        # column 1 + b is u0 with species Z[b] raised by eps.
        states = np.zeros((len(u0), nz + 1))
        for column in range(nz + 1):
            states[:, column] = u0
        for b in range(nz):
            states[Z[b], 1 + b] += eps
        F = np.asarray(f(states, rates), dtype=float)
        # entry (a, b): how f of species Z[a] changes when species Z[b] is raised
        quotient = np.zeros((nz, nz))
        for a in range(nz):
            for b in range(nz):
                quotient[a, b] = (F[Z[a], 1 + b] - F[Z[a], 0]) / eps
        return quotient

    return 2.0 * difference_quotient(step / 2.0) - difference_quotient(step)


def growing_species(f: Callable, rates: Dict[str, float], species: Sequence[str],
                    states: np.ndarray) -> Tuple[List[str], Dict[str, Any]]:
    """The marked species, given the initial states, shape (n_species, n_states): one
    column per compartment. Returns (the marked species in declaration order,
    {"Lambda": the largest Lambda over all candidate backgrounds})."""
    n = len(species)
    marked = set()
    largest_Lambda: Optional[float] = None
    for u0 in candidate_backgrounds(np.asarray(states, dtype=float)):
        Z = [i for i in range(n) if u0[i] == 0.0]          # the absent species
        J = restricted_jacobian(f, rates, u0, Z)
        eigenvalues, eigenvectors = np.linalg.eig(J)
        Lambda = float(np.max(eigenvalues.real))
        tolerance = _REL_TOL * max(1.0, float(np.max(np.abs(J))))
        if Lambda > tolerance:
            # Every eigenvector of every growing eigenvalue counts, so a repeated eigenvalue
            # marks its whole eigenspace (two identical species are both marked).
            for col in range(len(eigenvalues)):
                if eigenvalues[col].real <= tolerance:
                    continue
                weights = np.abs(eigenvectors[:, col])
                for a in range(len(Z)):
                    if weights[a] > _EIGVEC_TOL * np.max(weights):
                        marked.add(species[Z[a]])
        if largest_Lambda is None or Lambda > largest_Lambda:
            largest_Lambda = Lambda
    return [name for name in species if name in marked], {"Lambda": largest_Lambda}


def candidate_backgrounds(start_states: np.ndarray) -> List[np.ndarray]:
    """The candidate backgrounds (the set E): every distinct state made from an initial
    state (a column of start_states) by setting a nonempty set Z of species to zero.

    combinations(range(n), size) lists every set of `size` species: for n = 3 and size 2,
    (0, 1), (0, 2), (1, 2). Running size from 1 to n covers every nonempty set."""
    n, n_states = start_states.shape
    seen = set()
    backgrounds = []
    for column in range(n_states):
        u = start_states[:, column]
        for size in range(1, n + 1):
            for Z in combinations(range(n), size):
                background = u.copy()
                for i in Z:
                    background[i] = 0.0
                key = tuple(background.tolist())     # compartments often share a state
                if key not in seen:
                    seen.add(key)
                    backgrounds.append(background)
    return backgrounds
