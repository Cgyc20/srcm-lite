"""The 1D domain.

The interval [0, L] is split into K compartments of width h = L/K (where
particles live), and each compartment into P PDE cells of width dx = h/P
(where the PDE lives). Compartment k covers PDE cells k*P, ..., k*P + P - 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Domain:
    L: float                      # domain length
    K: int                        # number of compartments
    P: int = 4                    # PDE cells per compartment
    boundary: str = "zero-flux"   # "zero-flux" or "periodic"

    def __post_init__(self) -> None:
        if self.L <= 0:
            raise ValueError("L must be > 0")
        if self.K < 2:
            raise ValueError("K must be at least 2")
        if self.P < 1:
            raise ValueError("pde_multiple must be at least 1")
        if self.boundary not in ("zero-flux", "periodic"):
            raise ValueError("boundary must be 'zero-flux' or 'periodic'")

    @property
    def h(self) -> float:
        """Compartment width."""
        return self.L / self.K

    @property
    def n_pde(self) -> int:
        """Number of PDE cells."""
        return self.K * self.P

    @property
    def dx(self) -> float:
        """PDE cell width."""
        return self.L / self.n_pde

    def cells(self, k: int) -> slice:
        """The PDE cells of compartment k."""
        return slice(k * self.P, (k + 1) * self.P)

    def compartment_mass(self, v: np.ndarray) -> np.ndarray:
        """PDE mass in each compartment, Y_k = sum of v over its cells times dx.
        v has shape (n_species, n_pde); the result (n_species, K)."""
        return v.reshape(v.shape[0], self.K, self.P).sum(axis=2) * self.dx

    @property
    def x_compartments(self) -> np.ndarray:
        """Compartment centres."""
        return (np.arange(self.K) + 0.5) * self.h

    @property
    def x_cells(self) -> np.ndarray:
        """PDE cell centres."""
        return (np.arange(self.n_pde) + 0.5) * self.dx

    def to_dict(self) -> dict:
        return {"L": float(self.L), "K": int(self.K), "P": int(self.P), "boundary": self.boundary}
