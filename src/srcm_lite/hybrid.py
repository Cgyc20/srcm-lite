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

Notation follows the conversion-theory note.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
from tqdm.auto import tqdm

from . import _kernels as kern
from .domain import Domain
from .pde import make_rhs, rk4_step
from .reactions import PARTICLE, Channel

_FORMS = {"zero": kern.ZERO, "first": kern.FIRST, "DD_same": kern.DD_SAME, "DC_same": kern.DC_SAME,
          "DD": kern.DD, "DC": kern.DC, "CD": kern.CD}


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

        # The channels as plain arrays, for the compiled Gillespie loop.
        m = len(channels)
        width = max([len(ch.change) for ch in channels] + [1])
        self.ch_form = np.array([_FORMS[ch.form] for ch in channels], dtype=np.int64)
        self.ch_rate = np.array([float(rates[ch.rate]) for ch in channels], dtype=float)
        self.ch_a = np.array([ch.a for ch in channels], dtype=np.int64)
        self.ch_b = np.array([ch.b for ch in channels], dtype=np.int64)
        self.ch_consumes = np.array([ch.consumes for ch in channels], dtype=np.int64)
        self.ch_count = np.array([len(ch.change) for ch in channels], dtype=np.int64)
        self.ch_regime = np.zeros((m, width), dtype=np.int64)   # 0 particles, 1 PDE
        self.ch_species = np.zeros((m, width), dtype=np.int64)
        self.ch_amount = np.zeros((m, width), dtype=np.int64)
        for r, ch in enumerate(channels):
            for e, (regime, sp, amount) in enumerate(ch.change):
                self.ch_regime[r, e] = 0 if regime == PARTICLE else 1
                self.ch_species[r, e] = sp
                self.ch_amount[r, e] = amount

    # ------------------------------------------------------------------
    # The run: Gillespie, then RK4, then clean-up, every dt
    # ------------------------------------------------------------------
    def run(self, X0: np.ndarray, v0: np.ndarray, total_time: float, dt: float, seed: int,
            progress: bool = False):
        """X0: (n_species, K) particles; v0: (n_species, n_pde) density.
        Returns time (T,), X (n_species, K, T), v (n_species, n_pde, T), balance (n_species, K, T)."""
        u = kern.Uniforms(np.random.default_rng(seed))
        X = np.asarray(X0).astype(np.int64).copy()
        v = np.asarray(v0, dtype=float).copy()
        self.balance = np.zeros((self.n, self.d.K))

        n_steps = int(np.floor(total_time / dt)) + 1
        time = np.arange(n_steps, dtype=float) * dt
        X_out = np.zeros(X.shape + (n_steps,), dtype=np.int64)
        v_out = np.zeros(v.shape + (n_steps,))
        b_out = np.zeros(X.shape + (n_steps,))
        X_out[..., 0], v_out[..., 0] = X, v

        for n in tqdm(range(n_steps - 1), desc="SRCM (hybrid)", unit="step", disable=not progress):
            self._gillespie(X, v, time[n], time[n + 1], u)      # 1. PDE frozen
            v = rk4_step(v, dt, self.rhs)                       # 2. PDE step
            self._clean_up_traces(X, v, u)                       # 3. traces
            X_out[..., n + 1], v_out[..., n + 1], b_out[..., n + 1] = X, v, self.balance
        return time, X_out, v_out, b_out

    # ------------------------------------------------------------------
    # 1. Gillespie on [t, t_end) with the PDE frozen
    # ------------------------------------------------------------------
    # Propensities sit in one vector, in blocks of K (one entry per compartment):
    #   [ jumps of species 0..n-1 | PDE->particle 0..n-1 | particle->PDE 0..n-1 | channels ]
    # Every event is drawn and applied in the compiled loop kern.gillespie_interval;
    # after an event only the compartments it touched are refreshed (kern.refresh).

    def _gillespie(self, X, v, t, t_end, u: kern.Uniforms) -> None:
        d = self.d
        self.prop = np.zeros((3 * self.n + len(self.channels)) * d.K)
        self.Y = np.zeros((self.n, d.K))
        for k in range(d.K):
            kern.refresh(k, X, v, self.Y, self.prop, d.K, d.P, d.dx, d.h, self.jump_total,
                         self.gamma, self.theta_cd, self.theta_dc, self.ch_form, self.ch_rate,
                         self.ch_a, self.ch_b, self.ch_consumes)
        finished = False
        while not finished:
            t, u.pos, finished = kern.gillespie_interval(
                t, t_end, X, v, self.Y, self.prop, self.balance, u.u, u.pos, d.K, d.P, d.dx,
                d.h, d.boundary == "periodic", self.jump, self.jump_total, self.gamma,
                self.theta_cd, self.theta_dc, self.ch_form, self.ch_rate, self.ch_a, self.ch_b,
                self.ch_consumes, self.ch_regime, self.ch_species, self.ch_amount, self.ch_count)
            if not finished:
                u.refill()

    # ------------------------------------------------------------------
    # Conversion: the capped removal and balanced conversion (see _kernels.py)
    # ------------------------------------------------------------------
    def _capped_removal(self, v, s: int, k: int) -> float:
        """Take min(1/h, max(v_j, 0)) from each PDE cell of compartment k; return the mass
        taken, M in [0, 1]. No cell goes negative."""
        return kern.capped_removal(v, s, k, self.d.P, self.inv_h, self.d.dx)

    def _balanced(self, s: int, k: int, M: float, u: float) -> int:
        """Balanced conversion: particles to make (0 or 1) for PDE mass M just taken."""
        return kern.balanced(self.balance, s, k, M, u)

    # ------------------------------------------------------------------
    # 3. Trace clean-up (no-push)
    # ------------------------------------------------------------------
    def _clean_up_traces(self, X, v, u: kern.Uniforms) -> None:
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
                    self._no_push(X, v, s, k, Y, u)

    def _no_push(self, X, v, s: int, k: int, Y, u: kern.Uniforms) -> None:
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
            r = u.take() if M > 0.0 else 1.0
            X[s, k] += self._balanced(s, k, M, r)
            return

        p = 1.0 - beta                             # Case A
        v[s, B] -= v_trace
        X[s, k] += self._balanced(s, k, Y_k * p, u.take())
        handed_back = Y_k * (1.0 - p)              # = Y_k beta
        v[s, d.cells(neighbour)] += handed_back / (P * d.dx)
