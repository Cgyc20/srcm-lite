"""The Spatial Regime Conversion Method (SRCM) in 1D.

Each species is held as particles X_k in compartment k (the discrete regime) and
as a PDE density v_j on the PDE cells (the continuous regime). Y_k is the PDE mass
in compartment k and N_k = X_k + Y_k its total.

One time step, from t to t + dt:

  1. Gillespie, with the PDE frozen: particle jumps, conversions between the
     regimes, and the hybrid reaction channels (see reactions.py);
  2. one RK4 step of the PDE;
  3. trace clean-up: a trace (0 < Y_k < 1 in a compartment with N_k < Theta_cd,
     for a species the Jacobian rule picks) is resolved by the no-push rule.

Conversions, in compartment k:
  particle -> PDE  at rate gamma X_k where N_k > Theta_dc: one particle becomes
                   1/h of density on each of the compartment's P cells;
  PDE -> particle  at rate gamma Y_k where N_k < Theta_cd: the capped removal
                   takes M <= 1 particles' worth of PDE mass, and balanced
                   conversion decides whether a particle is made.

Balanced conversion keeps a balance b_k per compartment: PDE mass taken minus
particles made. With a = b_k + M it makes a particle for certain if a >= 1, never
if a <= 0, and with probability a otherwise; then b_k = a - C. So particles + PDE
+ balance is conserved exactly, and |b_k| < 1.

Notation follows the conversion-theory note; the full library (srcm) cites its
labels next to each function.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
from tqdm.auto import tqdm

from .domain import Domain
from .pde import make_rhs, rk4_step
from .reactions import PARTICLE, Channel


class HybridEngine:
    def __init__(
        self,
        domain: Domain,
        species: List[str],
        D: np.ndarray,                    # diffusion coefficient per species
        channels: List[Channel],
        rates: Dict[str, float],
        pde_terms: Callable,              # f(C, rates), reaction terms only
        theta_cd: np.ndarray,             # per species
        theta_dc: np.ndarray,             # per species
        gamma: np.ndarray,                # conversion rate per species
        cleaned: np.ndarray,              # per species, bool: resolve its traces?
    ):
        self.d = domain
        self.species = list(species)
        self.n = len(species)
        self.channels = channels
        self.rates = rates
        self.theta_cd = np.asarray(theta_cd, dtype=float)
        self.theta_dc = np.asarray(theta_dc, dtype=float)
        self.gamma = np.asarray(gamma, dtype=float)
        self.cleaned = np.asarray(cleaned, dtype=bool)
        self.rhs = make_rhs(pde_terms, rates, D, domain.dx, domain.boundary)

        # A particle jumps left or right, each at rate D/h^2.
        self.jump = np.asarray(D, dtype=float) * (1.0 / domain.h ** 2)
        self.jump_total = self.jump + self.jump
        self.inv_h = 1.0 / domain.h   # one particle's worth of density
        self.balance = np.zeros((self.n, domain.K))

    # ------------------------------------------------------------------
    # The run: Gillespie, then RK4, then clean-up, every dt
    # ------------------------------------------------------------------
    def run(self, X0: np.ndarray, v0: np.ndarray, total_time: float, dt: float, seed: int,
            progress: bool = False):
        """X0: (n_species, K) particles; v0: (n_species, n_pde) density.
        Returns time (T,), X (n_species, K, T), v (n_species, n_pde, T), balance (n_species, K, T)."""
        rng = np.random.default_rng(seed)
        X = np.asarray(X0).astype(int).copy()
        v = np.asarray(v0, dtype=float).copy()
        self.balance = np.zeros((self.n, self.d.K))

        n_steps = int(np.floor(total_time / dt)) + 1
        time = np.arange(n_steps, dtype=float) * dt
        X_out = np.zeros(X.shape + (n_steps,), dtype=int)
        v_out = np.zeros(v.shape + (n_steps,))
        b_out = np.zeros(X.shape + (n_steps,))
        X_out[..., 0], v_out[..., 0] = X, v

        for n in tqdm(range(n_steps - 1), desc="SRCM (hybrid)", unit="step", disable=not progress):
            self._gillespie(X, v, time[n], time[n + 1], rng)    # 1. PDE frozen
            v = rk4_step(v, dt, self.rhs)                       # 2. PDE step
            self._clean_up_traces(X, v, rng)                     # 3. traces
            X_out[..., n + 1], v_out[..., n + 1], b_out[..., n + 1] = X, v, self.balance
        return time, X_out, v_out, b_out

    # ------------------------------------------------------------------
    # 1. Gillespie on [t, t_end) with the PDE frozen
    # ------------------------------------------------------------------
    # Propensities sit in one vector, in blocks of K (one entry per compartment):
    #   [ jumps of species 0..n-1 | PDE->particle 0..n-1 | particle->PDE 0..n-1 | channels ]
    # After an event only the compartments it touched are refreshed.

    def _gillespie(self, X, v, t, t_end, rng) -> None:
        n, K = self.n, self.d.K
        self.a = np.zeros((3 * n + len(self.channels)) * K)
        self.Y = self.d.compartment_mass(v)
        for k in range(K):
            self._refresh(X, v, k)

        while t < t_end:
            a0 = float(self.a.sum())
            if a0 <= 0.0:
                return
            r1, r2 = rng.random(), rng.random()
            tau = (1.0 / a0) * np.log(1.0 / r1)
            if t + tau >= t_end:
                return  # the next event falls after t_end
            t += tau
            idx = int(np.searchsorted(np.cumsum(self.a), r2 * a0))
            idx = min(idx, len(self.a) - 1)  # guard against round-off at the very end
            block, k = divmod(idx, K)

            if block < n:                                   # a particle jumps
                touched = self._jump(X, block, k, rng.random())
            elif block < 2 * n:                             # PDE -> particle
                s, u = block - n, rng.random()
                M = self._capped_removal(v, s, k)
                X[s, k] += self._balanced(s, k, M, u)
                touched = [k]
            elif block < 3 * n:                             # particle -> PDE
                s = block - 2 * n
                X[s, k] -= 1
                v[s, self.d.cells(k)] += self.inv_h
                touched = [k]
            else:                                           # a reaction channel
                for regime, s, amount in self.channels[block - 3 * n].change:
                    if regime == PARTICLE:
                        X[s, k] += amount
                    else:
                        v[s, self.d.cells(k)] += amount * self.inv_h
                touched = [k]
            for j in touched:
                self._refresh(X, v, j)

    def _jump(self, X, s: int, k: int, u: float) -> List[int]:
        """Particle of species s in compartment k jumps left (u < 1/2) or right.

        Zero-flux walls: a jump out of the domain is cancelled. At the left wall
        the full library sends a *left* attempt into compartment 1 and cancels a
        right attempt; that has the same law as a reflecting wall (each happens
        with probability 1/2) and we keep it so both codes give identical runs.
        """
        K = self.d.K
        if X[s, k] <= 0:
            return []
        left = u * self.jump_total[s] < self.jump[s]
        if self.d.boundary == "periodic":
            target = (k - 1) % K if left else (k + 1) % K
        elif k == 0:
            target = 1 if left else -1
        elif k == K - 1:
            target = K - 2 if left else -1
        else:
            target = k - 1 if left else k + 1
        if target < 0:
            return []
        X[s, k] -= 1
        X[s, target] += 1
        return [k, target]

    def _refresh(self, X, v, k: int) -> None:
        """Recompute every propensity in compartment k."""
        n, K, a = self.n, self.d.K, self.a
        cells = v[:, self.d.cells(k)]
        self.Y[:, k] = cells.sum(axis=1) * self.d.dx
        Y = self.Y
        for s in range(n):
            N = float(X[s, k]) + Y[s, k]
            a[s * K + k] = self.jump_total[s] * float(X[s, k])
            a[(n + s) * K + k] = self.gamma[s] * max(Y[s, k], 0.0) if N < self.theta_cd[s] else 0.0
            a[(2 * n + s) * K + k] = self.gamma[s] * float(X[s, k]) if N > self.theta_dc[s] else 0.0
        for r, ch in enumerate(self.channels):
            c = ch.consumes
            # a channel that takes PDE mass needs a whole particle's worth in every cell
            allowed = c < 0 or (bool(np.all(cells[c] >= self.inv_h)) and Y[c, k] >= 0.0)
            val = ch.propensity(X, Y, k, self.rates, self.d.h) if allowed else 0.0
            a[(3 * n + r) * K + k] = val if val > 0.0 else 0.0

    # ------------------------------------------------------------------
    # Conversion: the capped removal and balanced conversion
    # ------------------------------------------------------------------
    def _capped_removal(self, v, s: int, k: int) -> float:
        """Take min(1/h, max(v_j, 0)) from each PDE cell of compartment k; return the
        mass taken, M in [0, 1]. No cell goes negative."""
        B = self.d.cells(k)
        delta = np.minimum(self.inv_h, np.maximum(v[s, B], 0.0))
        v[s, B] -= delta
        return float(delta.sum() * self.d.dx)

    def _balanced(self, s: int, k: int, M: float, u: float) -> int:
        """Balanced conversion: particles to make (0 or 1) for PDE mass M just taken."""
        a = float(self.balance[s, k]) + M
        C = 1 if a >= 1.0 else (0 if a <= 0.0 else int(u < a))
        self.balance[s, k] = a - C
        return C

    # ------------------------------------------------------------------
    # 3. Trace clean-up (no-push)
    # ------------------------------------------------------------------
    def _clean_up_traces(self, X, v, rng) -> None:
        """Resolve every trace: 0 < Y_k < 1 where N_k < Theta_cd, cleaned species only.
        Traces and Y are found once, before any is resolved (resolving one never
        creates or changes another)."""
        if not self.cleaned.any():
            return
        Y = self.d.compartment_mass(v)
        N = X.astype(float, copy=False) + Y
        trace = self.cleaned[:, None] & (N < self.theta_cd[:, None]) & (Y > 0.0) & (Y < 1.0)
        for s in range(self.n):
            for k in range(self.d.K):
                if trace[s, k]:
                    self._no_push(X, v, s, k, Y, rng)

    def _no_push(self, X, v, s: int, k: int, Y, rng) -> None:
        """Resolve the trace of species s in compartment k without moving its centre
        of mass (on average).

        A particle counts as sitting at the compartment centre x_k, so turning a
        trace that leans off-centre into a particle would push its mass by up to h/2.
        Let the trace's centre of mass be beta*h from x_k.

        Case A (it leans towards a neighbour with Y >= 1): remove all of the trace's
        mass Y_k; make a particle with balanced conversion of Y_k (1 - beta); hand
        Y_k beta back to that neighbour's PDE cells. Mass and centre of mass are
        kept on average (exactly, counting the balance).
        Cases B and C (no lean, or no PDE neighbour on that side): an ordinary
        PDE -> particle conversion in compartment k.
        """
        d, P = self.d, self.d.P
        B = d.cells(k)
        v_trace = np.maximum(v[s, B], 0.0)
        mass_per_cell = v_trace * d.dx
        Y_k = float(mass_per_cell.sum())
        if Y_k <= 0.0:
            return
        xbar = float(mass_per_cell @ ((np.arange(P) + 0.5) / P)) / Y_k  # in units of h; x_k = 1/2
        neighbour = -1
        if xbar < 0.5 and k > 0 and Y[s, k - 1] >= 1.0:
            neighbour, beta = k - 1, 0.5 - xbar
        elif xbar > 0.5 and k < d.K - 1 and Y[s, k + 1] >= 1.0:
            neighbour, beta = k + 1, xbar - 0.5

        if neighbour < 0:                          # Cases B and C
            M = self._capped_removal(v, s, k)
            u = float(rng.random()) if M > 0.0 else 1.0
            X[s, k] += self._balanced(s, k, M, u)
            return

        p = 1.0 - beta                             # Case A
        v[s, B] -= v_trace
        u = float(rng.random())
        X[s, k] += self._balanced(s, k, Y_k * p, u)
        handed_back = Y_k * (1.0 - p)              # = Y_k beta
        v[s, d.cells(neighbour)] += handed_back / (P * d.dx)
