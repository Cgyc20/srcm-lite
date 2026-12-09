"""The 1D domain.

The interval [0, L] is split into K compartments of width h = L/K, where particle counts
are kept, and each compartment into P fine cells of width dx = h/P, where the continuous
profile (the PDE) lives. Compartment k covers fine cells k*P, ..., k*P + P - 1 (the set B_k).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Domain:
    L: float                      # domain length
    K: int                        # number of compartments
    P: int = 4                    # fine cells per compartment (pde_multiple)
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
        """Number of fine cells, K * P."""
        return self.K * self.P

    @property
    def dx(self) -> float:
        """Fine-cell width, dx = h / P."""
        return self.L / self.n_pde

    def cells(self, k: int) -> slice:
        """The fine cells of compartment k (the set B_k)."""
        return slice(k * self.P, (k + 1) * self.P)

    def compartment_mass(self, v: np.ndarray) -> np.ndarray:
        """Continuous mass of each compartment, Y_k = (sum of v over its cells) * dx.
        v has shape (n_species, n_pde); the result (n_species, K).

        The reshape views v as (n_species, K, P), one row of P cells per compartment, and
        sums each row: the same as v[i, self.cells(k)].sum() for every i and k, without a
        Python loop (this runs every time step)."""
        return v.reshape(v.shape[0], self.K, self.P).sum(axis=2) * self.dx

    @property
    def x_compartments(self) -> np.ndarray:
        """Compartment centres."""
        return (np.arange(self.K) + 0.5) * self.h

    @property
    def x_cells(self) -> np.ndarray:
        """Fine-cell centres."""
        return (np.arange(self.n_pde) + 0.5) * self.dx

    # ------------------------------------------------------------------
    # srcm's names for the same things, so results read exactly like srcm's
    # ------------------------------------------------------------------
    @property
    def length(self) -> float:
        """srcm's name for L."""
        return self.L

    @property
    def n_ssa(self) -> int:
        """srcm's name for K."""
        return self.K

    @property
    def pde_multiple(self) -> int:
        """srcm's name for P."""
        return self.P

    @property
    def inv_h(self) -> float:
        """1/h: one particle's worth of density."""
        return 1.0 / self.h

    @property
    def starts(self) -> np.ndarray:
        """First fine cell of each compartment."""
        return np.arange(self.K, dtype=int) * self.P

    @property
    def ends(self) -> np.ndarray:
        """One past the last fine cell of each compartment."""
        return self.starts + self.P

    @property
    def ssa_x(self) -> np.ndarray:
        """Left edges of the compartments (srcm's convention)."""
        return np.linspace(0.0, self.L - self.h, self.K)

    @property
    def pde_x(self) -> np.ndarray:
        """srcm's PDE coordinates: n_pde points evenly spaced from 0 to L inclusive (not the
        cell centres, which are x_cells). Kept as srcm has it, so plots match."""
        return np.linspace(0.0, self.L, self.n_pde)

    def to_metadata(self) -> dict:
        """The domain as srcm writes it into run metadata."""
        return {"length": float(self.L), "n_ssa": int(self.K), "pde_multiple": int(self.P),
                "boundary": str(self.boundary)}
