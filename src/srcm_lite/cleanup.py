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

_REL_STEP = 1e-4  # relative finite-difference step
_REL_TOL = 1e-8   # Lambda counts as growth only above this (relative to |J|)


def restricted_jacobian(f: Callable, rates: Dict[str, float], u0: np.ndarray, Z: Sequence[int]) -> np.ndarray:
    """J(u0) = d f_Z / d u_Z at u0, for the absent species Z (u0[Z] = 0): one-sided differences
    (concentrations cannot go negative) with Richardson extrapolation."""
    step = _REL_STEP * max(1.0, float(np.max(np.abs(u0))))
    nz = len(Z)

    def one_sided(eps: float) -> np.ndarray:
        # column 0 is u0; column 1 + j perturbs species Z[j]
        C = np.repeat(u0[:, None], nz + 1, axis=1)
        for j, z in enumerate(Z):
            C[z, 1 + j] += eps
        F = np.asarray(f(C, rates), dtype=float)
        return (F[np.ix_(Z, range(1, nz + 1))] - F[Z, 0][:, None]) / eps

    # D(eps) = J + c eps + O(eps^2), so 2 D(eps/2) - D(eps) = J + O(eps^2)
    return 2.0 * one_sided(step / 2.0) - one_sided(step)


def growing_species(
    f: Callable, rates: Dict[str, float], species: Sequence[str], states: np.ndarray
) -> Tuple[List[str], Dict[str, Any]]:
    """The marked species, given initial states of shape (n_species, n_states).
    Returns (species in declaration order, {"Lambda": the largest Lambda over the candidates})."""
    n = len(species)
    marked: set = set()
    lam_best: Optional[float] = None
    for u0 in _with_species_removed(np.unique(np.asarray(states, dtype=float), axis=1)):
        Z = [i for i in range(n) if u0[i] == 0.0]
        J = restricted_jacobian(f, rates, u0, Z)
        eigvals, eigvecs = np.linalg.eig(J)
        lam = float(eigvals.real.max())
        tol = _REL_TOL * max(1.0, float(np.max(np.abs(J))))
        if lam > tol:
            # every eigenvector of every growing eigenvalue counts
            in_growing = np.zeros(len(Z), dtype=bool)
            for col in np.flatnonzero(eigvals.real > tol):
                w = np.abs(eigvecs[:, col])
                in_growing |= w > 1e-9 * w.max()
            marked.update(species[Z[j]] for j in range(len(Z)) if in_growing[j])
        lam_best = lam if lam_best is None else max(lam_best, lam)
    return [sp for sp in species if sp in marked], {"Lambda": lam_best}


def _with_species_removed(start_states: np.ndarray) -> List[np.ndarray]:
    """The candidate backgrounds: every distinct state made from an initial state by making a
    nonempty set of species absent."""
    n = start_states.shape[0]
    seen, out = set(), []
    for u in start_states.T:
        for size in range(1, n + 1):
            for Z in combinations(range(n), size):
                # Combinations from itertools - Basically makes all possibly combinations of subsets of with total max value (n-1) and of size, size
                # So for example, n = 4, size = 2 then Z would be (0,1),(0,2),(0,3),(1,2), (1,3),(2,3), so n choose size. 
                w = u.copy() # Copy the initial condition start state.
                w[list(Z)] = 0.0 #Set the combinations to be zero.\
                key = tuple(w.tolist()) 
                if key not in seen:
                    seen.add(key)
                    out.append(w)
    return out
