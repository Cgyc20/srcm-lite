"""The deterministic part: the Laplacian, the right-hand side, and RK4.

The user writes only the reaction terms f(u); diffusion D u_xx is added here
with the three-point finite-difference stencil on the PDE cells.
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
from tqdm.auto import tqdm


def laplacian(C: np.ndarray, boundary: str) -> np.ndarray:
    """Three-point Laplacian (without D/dx^2) of each row of C, shape (n_species, n).

    Zero-flux: the end cells only exchange with their one neighbour.
    Periodic: the ends wrap around.
    """
    if boundary == "periodic":
        return np.roll(C, 1, axis=1) - 2.0 * C + np.roll(C, -1, axis=1)
    lap = -2.0 * C.copy()
    lap[:, 1:-1] += C[:, :-2] + C[:, 2:]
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


def reaction_terms(user_fn: Callable, n_species: int) -> Callable[[np.ndarray, Dict[str, float]], np.ndarray]:
    """Wrap the user's pde(...) function, fn(U, V, ..., rates) -> (fU, fV, ...),
    into f(C, rates) -> array of shape C.shape."""

    def f(C: np.ndarray, rates: Dict[str, float]) -> np.ndarray:
        out = user_fn(*[C[i] for i in range(n_species)], rates)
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
    """The full right-hand side du/dt = D/dx^2 * Laplacian(u) + f(u)."""
    D_over_dx2 = np.asarray(D, dtype=float).reshape(-1, 1) / np.array([dx]).reshape(1, -1) ** 2

    def rhs(C: np.ndarray) -> np.ndarray:
        return D_over_dx2 * laplacian(C, boundary) + np.asarray(f(C, rates))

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
