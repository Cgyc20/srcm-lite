"""The Jacobian rule: which species get their traces cleaned up.

The PDE can grow a sub-particle trace of mass (0 < Y_k < 1) into a false front.
For each species we ask: would the PDE grow a tiny amount of it?

Take a start state, set a set Z of species to zero (the dilute species), keep the
others at their start levels u*, and linearise the PDE reaction terms about
u_Z = 0:   dw/dt = M w,  M = J_ZZ(u*).  If lambda_max(M) > 0 the dilute species in
the growing eigenspace are cleaned. Every start state (one per compartment of the
initial condition) is tried with every nonempty Z.

This is "dynamical autocatalysis" (Unterberger & Nghe 2022, arXiv:2109.01130):
it counts loss against growth (SIS with R0 < 1 is not cleaned), sees growth over
several reactions (A -> B -> 2A is cleaned) and ignores growth that needs two
dilute particles (2U -> 3U is not cleaned). Only the user's PDE terms are used.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REL_STEP = 1e-4  # relative finite-difference step
_REL_TOL = 1e-8   # lambda_max counts as growth only above this (relative to |M|)


def dilute_jacobian(f: Callable, rates: Dict[str, float], u0: np.ndarray, Z: Sequence[int]) -> np.ndarray:
    """M = d f_Z / d u_Z at u0 (where u0[Z] = 0): one-sided differences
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

    # D(eps) = M + c eps + O(eps^2), so 2 D(eps/2) - D(eps) = M + O(eps^2)
    return 2.0 * one_sided(step / 2.0) - one_sided(step)


def growing_species(
    f: Callable, rates: Dict[str, float], species: Sequence[str], states: np.ndarray
) -> Tuple[List[str], Dict[str, Any]]:
    """Species to clean, given start states of shape (n_species, n_states).
    Returns (species list in declaration order, {"lambda_max": largest lambda_max})."""
    n = len(species)
    clean: set = set()
    lam_best: Optional[float] = None
    for u0 in _with_species_removed(np.unique(np.asarray(states, dtype=float), axis=1)):
        Z = [i for i in range(n) if u0[i] == 0.0]
        M = dilute_jacobian(f, rates, u0, Z)
        eigvals, eigvecs = np.linalg.eig(M)
        lam = float(eigvals.real.max())
        tol = _REL_TOL * max(1.0, float(np.max(np.abs(M))))
        if lam > tol:
            # every eigenvector of every growing eigenvalue counts
            in_growing = np.zeros(len(Z), dtype=bool)
            for col in np.flatnonzero(eigvals.real > tol):
                w = np.abs(eigvecs[:, col])
                in_growing |= w > 1e-9 * w.max()
            clean.update(species[Z[j]] for j in range(len(Z)) if in_growing[j])
        lam_best = lam if lam_best is None else max(lam_best, lam)
    return [sp for sp in species if sp in clean], {"lambda_max": lam_best}


def _with_species_removed(start_states: np.ndarray) -> List[np.ndarray]:
    """Every distinct state made from a start state by zeroing a nonempty subset of species."""
    n = start_states.shape[0]
    seen, out = set(), []
    for u in start_states.T:
        for size in range(1, n + 1):
            for Z in combinations(range(n), size):
                w = u.copy()
                w[list(Z)] = 0.0
                key = tuple(w.tolist())
                if key not in seen:
                    seen.add(key)
                    out.append(w)
    return out
