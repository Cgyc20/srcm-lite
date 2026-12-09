"""The Spatial Regime Conversion Method (SRCM) in 1D.

Every species has both descriptions in every compartment k: a particle count X_k and
a continuous profile v_j on the P fine cells j of the compartment (the set B_k). The
continuous mass of the compartment, in particles, and its combined mass are

    Y_k = sum_{j in B_k} v_j dx,        N_k = X_k + Y_k .

One time step, from t to t + dt (Algorithm 1 of the paper):

  1. a stochastic interval with the continuous profiles frozen: particle jumps,
     reactions and ordinary conversion (see reactions.py for the reaction channels);
  2. one RK4 step of the PDE;
  3. the clean-up sweep over continuous sub-particle mass (CSM): every pair (species,
     compartment) with the species marked by the Jacobian rule, 0 < Y_k < 1 and
     N_k < Theta_cd is converted, by a split when a neighbour qualifies and by capped
     direct conversion otherwise.

Ordinary conversion, in compartment k (thresholds Theta_cd < Theta_dc, rate gamma):
  particle-to-continuous  at rate gamma X_k while N_k > Theta_dc: one particle is
                          removed and every cell of B_k gains density 1/h;
  continuous-to-particle  at rate gamma Y_k while N_k < Theta_cd: capped direct
                          conversion removes rho_k <= 1 (eq. removal of the paper), and
                          the conversion balance decides how many particles to emit.

The conversion balance b_k is the mass credited for conversion minus the particles
emitted. With b~ = b_k + rho_k, one particle is emitted for certain if b~ >= 1, none if
b~ <= 0, and one with probability b~ otherwise; then b_k = b~ - C (eq. balanced). So
particles + continuous mass + balances is conserved exactly, and |b_k| < 1.

Names and symbols follow the paper (draft 12).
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
        marked: np.ndarray,               # per species, bool: marked by the Jacobian rule?
    ):
        self.d = domain
        self.species = list(species)
        self.n = len(species)
        self.channels = channels
        self.rates = rates
        self.theta_cd = np.asarray(theta_cd, dtype=float)
        self.theta_dc = np.asarray(theta_dc, dtype=float)
        self.gamma = np.asarray(gamma, dtype=float)
        self.marked = np.asarray(marked, dtype=bool)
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
            self._clean_up_sweep(X, v, u)                        # 3. clean-up sweep
            X_out[..., n + 1], v_out[..., n + 1], b_out[..., n + 1] = X, v, self.balance
        return time, X_out, v_out, b_out

    # ------------------------------------------------------------------
    # 1. Gillespie on [t, t_end) with the PDE frozen
    # ------------------------------------------------------------------
    # Propensities sit in one vector, in blocks of K (one entry per compartment):
    #   [ jumps 0..n-1 | continuous-to-particle 0..n-1 | particle-to-continuous 0..n-1 | channels ]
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
    # Conversion: capped direct conversion and the conversion balance (see _kernels.py)
    # ------------------------------------------------------------------
    def _capped_removal(self, v, s: int, k: int) -> float:
        """Capped direct conversion (eq. removal): take delta_j = min(1/h, v_j) from each
        cell of compartment k; return the mass removed, rho_k <= 1. No cell goes negative."""
        return kern.capped_removal(v, s, k, self.d.P, self.inv_h, self.d.dx)

    def _balanced(self, s: int, k: int, rho: float, u: float) -> int:
        """Credit rho to the conversion balance and emit C in {0, 1} particles (eq. balanced)."""
        return kern.balanced(self.balance, s, k, rho, u)

    # ------------------------------------------------------------------
    # 3. The clean-up sweep over continuous sub-particle mass
    # ------------------------------------------------------------------
    def _clean_up_sweep(self, X, v, u: kern.Uniforms) -> None:
        """After the PDE step, convert the continuous sub-particle mass (CSM) of every pair
        (i, k) with i marked, 0 < Y_k < 1 and N_k < Theta_cd (eq. cleanup). The pairs and
        the masses Y are taken once, at the start of the sweep; converting one pair never
        makes another eligible or changes it."""
        if not self.marked.any():
            return
        Y = self.d.compartment_mass(v)
        N = X.astype(float, copy=False) + Y
        eligible = self.marked[:, None] & (N < self.theta_cd[:, None]) & (Y > 0.0) & (Y < 1.0)
        for s in range(self.n):
            for k in range(self.d.K):
                if eligible[s, k]:
                    self._convert_csm(X, v, s, k, Y, u)

    def _convert_csm(self, X, v, s: int, k: int, Y, u: kern.Uniforms) -> None:
        """Convert the CSM of species s in compartment k, preserving its first moment.

        Particles are counted at the compartment centre x_k, so converting mass whose
        centroid eta_k is off-centre would shift it by up to h/2. Let s_k be the side
        eta_k lies on and l = k + s_k the neighbour on that side.

        Split (eq. lever), if l is in the domain and Y_l >= 1 at the start of the sweep:
        remove the whole profile Y_k, hand zeta_k = Y_k |eta_k - x_k| / h back to the
        continuous field of l (spread uniformly), and credit p_k = Y_k - zeta_k for
        conversion in k. Mass and first moment are kept exactly, counting the balance.
        Otherwise (centred profile, neighbour outside the domain or with Y_l < 1):
        capped direct conversion in k, as for ordinary conversion.
        """
        d, P = self.d, self.d.P
        B = d.cells(k)
        profile = np.maximum(v[s, B], 0.0)
        mass_per_cell = profile * d.dx
        Y_k = float(mass_per_cell.sum())
        if Y_k <= 0.0:
            return
        eta = float(mass_per_cell @ ((np.arange(P) + 0.5) / P)) / Y_k  # centroid, units of h; x_k = 1/2
        neighbour = -1
        if eta < 0.5 and k > 0 and Y[s, k - 1] >= 1.0:
            neighbour, offset = k - 1, 0.5 - eta          # offset = |eta_k - x_k| / h
        elif eta > 0.5 and k < d.K - 1 and Y[s, k + 1] >= 1.0:
            neighbour, offset = k + 1, eta - 0.5

        if neighbour < 0:                                 # capped direct conversion
            rho = self._capped_removal(v, s, k)
            r = u.take() if rho > 0.0 else 1.0
            X[s, k] += self._balanced(s, k, rho, r)
            return

        # The split. p_k and zeta_k are computed as Y_k (1 - offset) and Y_k (1 - (1 - offset)),
        # the same floating-point operations as srcm 1.7.1, so runs stay bit-identical.
        keep = 1.0 - offset
        v[s, B] -= profile
        X[s, k] += self._balanced(s, k, Y_k * keep, u.take())     # credit p_k
        zeta = Y_k * (1.0 - keep)                                  # zeta_k
        v[s, d.cells(neighbour)] += zeta / (P * d.dx)
