"""The deterministic part: the Laplacian, the right-hand side, RK4, and PDEModel
(a pure PDE run, the mean-field reference).

The user writes only the reaction terms f(u); diffusion D u_xx is added here
with the three-point finite-difference stencil on the PDE cells. The hybrid's PDE
half and PDEModel use the same functions.

    results, meta = (PDEModel(["U"]).diffusion(U=1.0)
                     .pde(lambda U, x: (U * (1 - U),))
                     .run(L=100.0, K=400, total_time=20.0, dt=0.01, init={"U": u0}))

PDEModel follows srcm's PDEModel: fn receives the fields and then x (the left edges of the
K cells, as in srcm) instead of the rates, K is the number of PDE cells, and the result is
a PDEResults on Domain(L, K, 1).
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List

import numpy as np
from tqdm.auto import tqdm

from . import __version__
from .domain import Domain
from .results import PDEResults


def laplacian(C: np.ndarray, boundary: str) -> np.ndarray:
    """Three-point Laplacian (without D/dx^2) of each row of C, shape (n_species, n):
    for every cell j,  lap_j = C_{j-1} - 2 C_j + C_{j+1}.

    Zero-flux: the end cells only exchange with their one neighbour,
        lap_0 = C_1 - C_0,   lap_{n-1} = C_{n-2} - C_{n-1}.
    Periodic: the ends wrap around (cell 0's left neighbour is cell n-1).

    Written with array slices rather than a loop over j, because it is evaluated four
    times per time step on every cell."""
    if boundary == "periodic":
        left = np.roll(C, 1, axis=1)       # left[:, j] = C[:, j-1], wrapping around
        right = np.roll(C, -1, axis=1)     # right[:, j] = C[:, j+1], wrapping around
        return left - 2.0 * C + right
    lap = -2.0 * C.copy()
    lap[:, 1:-1] += C[:, :-2] + C[:, 2:]   # interior cells: C_{j-1} + C_{j+1}
    lap[:, 0] = -C[:, 0] + C[:, 1]
    lap[:, -1] = C[:, -2] - C[:, -1]
    return lap


def rk4_step(y: np.ndarray, dt: float, rhs: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """One classical fourth-order Runge-Kutta step of y' = rhs(y)."""
    k1 = rhs(y)
    k2 = rhs(y + 0.5 * dt * k1)
    k3 = rhs(y + 0.5 * dt * k2)
    k4 = rhs(y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def reaction_terms(user_fn: Callable, n_species: int) -> Callable[[np.ndarray, Any], np.ndarray]:
    """Wrap the user's pde(...) function, fn(U, V, ..., rates) -> (fU, fV, ...),
    into f(C, rates) -> array of shape C.shape. (PDEModel passes x in place of rates.)"""

    def f(C: np.ndarray, rates: Any) -> np.ndarray:
        fields = [C[i] for i in range(n_species)]         # U, V, ...: one row per species
        out = user_fn(*fields, rates)
        if isinstance(out, np.ndarray):
            arr = out.astype(float, copy=False)
        else:
            out = tuple(out)
            if len(out) != n_species:
                raise ValueError(f"pde(...) returned {len(out)} terms, expected {n_species}")
            arr = np.array(out, dtype=float)
        if arr.shape != C.shape:
            raise ValueError(f"pde(...) returned shape {arr.shape}, expected {C.shape}")
        return arr

    return f


def make_rhs(f, rates, D: np.ndarray, dx: float, boundary: str):
    """The full right-hand side, for each species i:
        du_i/dt = D_i / dx^2 * Laplacian(u_i) + f_i(u)."""
    diffusion_rate = np.asarray(D, dtype=float) / (dx * dx)   # D_i / dx^2, one per species

    def rhs(C: np.ndarray) -> np.ndarray:
        lap = laplacian(C, boundary)
        reaction = np.asarray(f(C, rates))
        out = np.empty(C.shape)
        for i in range(C.shape[0]):
            out[i] = diffusion_rate[i] * lap[i] + reaction[i]
        return out

    return rhs


def run_pde(rhs, v0: np.ndarray, n_steps: int, dt: float, progress: bool = False) -> np.ndarray:
    """Pure PDE run: v0 of shape (n_species, n_pde); returns (n_species, n_pde, n_steps)."""
    out = np.zeros(v0.shape + (n_steps,))
    v = v0.astype(float).copy()
    out[..., 0] = v
    for n in tqdm(range(n_steps - 1), desc="PDE", unit="step", disable=not progress):
        v = rk4_step(v, dt, rhs)
        out[..., n + 1] = v
    return out


def check_time_step(D: np.ndarray, dx: float, dt: float) -> None:
    """RK4 on the diffusion stencil is stable for D dt / dx^2 up to about 0.69;
    beyond about 0.5 it is already inaccurate."""
    ratio = float(np.max(D)) * dt / dx ** 2
    if ratio > 0.5:
        warnings.warn(
            f"D*dt/dx^2 = {ratio:.2f} > 0.5: the PDE step may be inaccurate, and above "
            f"about 0.69 it is unstable (negative densities). Use dt <= {0.5 * dx**2 / np.max(D):.3g}.",
            stacklevel=3,
        )


class PDEModel:
    """A pure PDE run (srcm's PDEModel, 1D)."""

    def __init__(self, species: List[str], boundary: str = "zero-flux") -> None:
        if not species or len(set(species)) != len(species):
            raise ValueError("species must be a non-empty list of distinct names")
        if boundary not in ("zero-flux", "periodic"):
            raise ValueError("boundary must be 'zero-flux' or 'periodic'")
        self.species, self.boundary = list(species), boundary
        self._D: Dict[str, float] = {}
        self._fn: Callable | None = None

    def diffusion(self, **D: float) -> "PDEModel":
        if set(D) != set(self.species):
            raise ValueError(f"give one diffusion coefficient per species: {self.species}")
        if any(float(x) < 0 for x in D.values()):
            raise ValueError("diffusion coefficients must be >= 0")
        self._D = {s: float(D[s]) for s in self.species}
        return self

    def pde(self, fn: Callable) -> "PDEModel":
        """fn(U, V, ..., x) -> (fU, fV, ...): the reaction terms only."""
        self._fn = fn
        return self

    def run(self, *, L: float, K: int, total_time: float, dt: float,
            init: Dict[str, np.ndarray], progress: bool = False):
        """K PDE cells of width L/K; init gives the density on them, (K,) per species.
        Recorded at t = 0, dt, ..., the same times as a hybrid or SSA run. Returns (results, meta)."""
        if not self._D or self._fn is None:
            raise ValueError("call diffusion(...) and pde(...) before run()")
        if int(K) != K or K <= 2:
            raise ValueError("K must be an integer > 2")
        if total_time <= 0 or dt <= 0:
            raise ValueError("total_time and dt must be > 0")
        if set(init) != set(self.species):
            raise ValueError(f"init needs exactly the species {self.species}")
        d = Domain(float(L), int(K), 1, self.boundary)
        v0 = np.array([np.asarray(init[s], dtype=float) for s in self.species])
        if v0.shape != (len(self.species), d.K):
            raise ValueError(f"each initial condition must have shape ({d.K},)")
        D = np.array([self._D[s] for s in self.species])
        check_time_step(D, d.dx, dt)
        x = np.linspace(0.0, d.L - d.dx, d.K)          # srcm passes the left cell edges
        rhs = make_rhs(reaction_terms(self._fn, len(self.species)), x, D, d.dx, d.boundary)
        n_steps = int(np.floor(total_time / dt)) + 1
        v = run_pde(rhs, v0, n_steps, dt, progress=progress)
        results = PDEResults(np.arange(n_steps) * dt, v, d, list(self.species))
        meta = {"model": "pde", "species": list(self.species), "boundary": self.boundary,
                "L": float(L), "K": int(K), "dx": d.dx, "dt": float(dt),
                "total_time": float(total_time), "diffusion": dict(self._D),
                "srcm_lite": __version__}
        return results, meta
