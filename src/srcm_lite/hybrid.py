"""The Spatial Regime Conversion Method (SRCM) in 1D: the hybrid engine.

Every species has both descriptions in every compartment k: a particle count X_k and a
continuous profile v_j on the P fine cells j of the compartment (the set B_k). The
continuous mass of the compartment, in particles, and its combined mass are

    Y_k = sum_{j in B_k} v_j dx,        N_k = X_k + Y_k .

One time step, from t to t + dt (Algorithm 1 of the paper):

  1. a stochastic interval with the continuous profiles frozen: particle jumps, reactions
     and ordinary conversion (see reactions.py for the reaction channels);
  2. one RK4 step of the PDE;
  3. the clean-up sweep over continuous sub-particle mass (CSM): every (species,
     compartment) pair with the species marked by the Jacobian rule, 0 < Y_k < 1 and
     N_k < Theta_cd is converted, by a split when a neighbour qualifies and by capped
     direct conversion otherwise.

Ordinary conversion, in compartment k (thresholds Theta_cd < Theta_dc, rate gamma):
  particle-to-continuous  at rate gamma X_k while N_k > Theta_dc: one particle is removed
                          and every cell of B_k gains density 1/h;
  continuous-to-particle  at rate gamma Y_k while N_k < Theta_cd: capped direct conversion
                          removes rho_k <= 1 (eq. removal of the paper), and the conversion
                          balance decides how many particles to emit.

The conversion balance b_k is the mass credited for conversion minus the particles
emitted. With b~ = b_k + rho_k, one particle is emitted for certain if b~ >= 1, none if
b~ <= 0, and one with probability b~ otherwise; then b_k = b~ - C (eq. balanced). So
particles + continuous mass + balances is conserved exactly, and |b_k| < 1.

The event loop of step 1 runs compiled, in _kernels.py; steps 2 and 3 are here.
Names and symbols follow the paper (draft 12): i is a species, k a compartment, j a cell.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
from tqdm.auto import tqdm

from . import _kernels as kernels
from .domain import Domain
from .pde import make_rhs, rk4_step
from .reactions import PARTICLE, Channel

# reactions.py names each kind of channel; the compiled loop uses these numbers for them
_CHANNEL_KINDS = {
    "zero_order": kernels.ZERO_ORDER,
    "first_order": kernels.FIRST_ORDER,
    "same_two_particles": kernels.SAME_TWO_PARTICLES,
    "same_mixed": kernels.SAME_MIXED,
    "two_particles": kernels.TWO_PARTICLES,
    "particle_continuous": kernels.PARTICLE_CONTINUOUS,
    "continuous_particle": kernels.CONTINUOUS_PARTICLE,
}


class HybridEngine:
    """Runs the hybrid for one model on one domain. Built by SRCMModel.run()."""

    def __init__(
        self,
        domain: Domain,
        species: List[str],
        D: np.ndarray,              # diffusion coefficient per species
        channels: List[Channel],    # the hybrid reaction channels (reactions.channels_for)
        rates: Dict[str, float],    # rate constants by name
        pde_terms: Callable,        # f(C, rates): the PDE reaction terms only, no diffusion
        theta_cd: np.ndarray,       # lower conversion threshold per species
        theta_dc: np.ndarray,       # upper conversion threshold per species
        gamma: np.ndarray,          # conversion rate per species
        marked: np.ndarray,         # per species: marked by the Jacobian rule for clean-up?
    ):
        self.domain = domain
        self.species = list(species)
        self.n_species = len(species)
        self.n_channels = len(channels)
        self.theta_cd = np.asarray(theta_cd, dtype=float)
        self.marked = np.asarray(marked, dtype=bool)
        self.rhs = make_rhs(pde_terms, rates, D, domain.dx, domain.boundary)
        self.balance = np.zeros((self.n_species, domain.K))   # b[i, k], reset by run()

        # Everything the compiled loop needs, as named records of plain numbers and arrays.
        self.grid = kernels.Grid(K=domain.K, P=domain.P, dx=domain.dx, h=domain.h,
                                 inv_h=1.0 / domain.h, periodic=domain.boundary == "periodic")
        jump = np.asarray(D, dtype=float) * (1.0 / domain.h ** 2)   # D/h^2, one direction
        self.params = kernels.SpeciesParams(
            jump=jump, jump_total=jump + jump, gamma=np.asarray(gamma, dtype=float),
            theta_cd=self.theta_cd, theta_dc=np.asarray(theta_dc, dtype=float))
        self.channel_table = self._channel_table(channels, rates)

    @staticmethod
    def _channel_table(channels: List[Channel], rates: Dict[str, float]) -> kernels.ChannelTable:
        """The channels as arrays, one row per channel (see kernels.ChannelTable)."""
        n_channels = len(channels)
        width = 1                                    # the most changes made by one channel
        for channel in channels:
            width = max(width, len(channel.change))
        regime = np.zeros((n_channels, width), dtype=np.int64)
        species = np.zeros((n_channels, width), dtype=np.int64)
        amount = np.zeros((n_channels, width), dtype=np.int64)
        for r, channel in enumerate(channels):
            for entry, (where, i, how_many) in enumerate(channel.change):
                regime[r, entry] = 0 if where == PARTICLE else 1
                species[r, entry] = i
                amount[r, entry] = how_many
        return kernels.ChannelTable(
            kind=np.array([_CHANNEL_KINDS[channel.kind] for channel in channels], dtype=np.int64),
            rate=np.array([float(rates[channel.rate]) for channel in channels], dtype=float),
            reactant_a=np.array([channel.a for channel in channels], dtype=np.int64),
            reactant_b=np.array([channel.b for channel in channels], dtype=np.int64),
            takes_continuous=np.array([channel.takes_continuous for channel in channels],
                                      dtype=np.int64),
            n_changes=np.array([len(channel.change) for channel in channels], dtype=np.int64),
            change_regime=regime, change_species=species, change_amount=amount)

    # ------------------------------------------------------------------
    # The run: stochastic interval, PDE step, clean-up sweep, every dt
    # ------------------------------------------------------------------
    def run(self, X0: np.ndarray, v0: np.ndarray, total_time: float, dt: float, seed: int,
            progress: bool = False):
        """Run one realisation.

        X0: particles, shape (n_species, K); v0: continuous density, shape (n_species, K*P).
        Returns time (T,), X (n_species, K, T), v (n_species, K*P, T) and the balances
        (n_species, K, T), recorded at t = 0, dt, 2dt, ..."""
        random = kernels.Uniforms(np.random.default_rng(seed))
        X = np.asarray(X0).astype(np.int64).copy()
        v = np.asarray(v0, dtype=float).copy()
        self.balance = np.zeros((self.n_species, self.domain.K))

        n_steps = int(np.floor(total_time / dt)) + 1
        time = np.arange(n_steps, dtype=float) * dt
        X_out = np.zeros(X.shape + (n_steps,), dtype=np.int64)
        v_out = np.zeros(v.shape + (n_steps,))
        balance_out = np.zeros(X.shape + (n_steps,))
        X_out[..., 0], v_out[..., 0] = X, v

        for step in tqdm(range(n_steps - 1), desc="SRCM (hybrid)", unit="step", disable=not progress):
            self._stochastic_interval(X, v, time[step], time[step + 1], random)   # 1.
            v = rk4_step(v, dt, self.rhs)                                          # 2.
            self._clean_up_sweep(X, v, random)                                     # 3.
            X_out[..., step + 1] = X
            v_out[..., step + 1] = v
            balance_out[..., step + 1] = self.balance
        return time, X_out, v_out, balance_out

    # ------------------------------------------------------------------
    # 1. The stochastic interval [t, t_end), continuous profiles frozen
    # ------------------------------------------------------------------
    def _stochastic_interval(self, X, v, t, t_end, random: kernels.Uniforms) -> None:
        """Compute every propensity once, then let the compiled loop fire events until
        t_end. It only comes back early to have its random numbers refilled."""
        self.propensities = np.zeros((3 * self.n_species + self.n_channels) * self.domain.K)
        self.Y = np.zeros((self.n_species, self.domain.K))
        kernels.refresh_all(X, v, self.Y, self.propensities, self.grid, self.params,
                            self.channel_table)
        finished = False
        while not finished:
            t, random.next, finished = kernels.stochastic_interval(
                t, t_end, X, v, self.Y, self.propensities, self.balance,
                random.values, random.next, self.grid, self.params, self.channel_table)
            if not finished:
                random.refill()

    # ------------------------------------------------------------------
    # Conversion (the arithmetic is in _kernels.py)
    # ------------------------------------------------------------------
    def _capped_removal(self, v, i: int, k: int) -> float:
        """Capped direct conversion (eq. removal): take min(1/h, v_j) from each fine cell of
        compartment k; returns the mass removed, rho_k <= 1. No cell goes negative."""
        return kernels.capped_removal(v, i, k, self.grid)

    def _credit_balance(self, i: int, k: int, rho: float, r: float) -> int:
        """Credit rho to the conversion balance of (i, k) and return the particles to emit,
        0 or 1 (eq. balanced). r is a uniform random number."""
        return kernels.credit_balance(self.balance, i, k, rho, r)

    # ------------------------------------------------------------------
    # 3. The clean-up sweep over continuous sub-particle mass
    # ------------------------------------------------------------------
    def _clean_up_sweep(self, X, v, random: kernels.Uniforms) -> None:
        """After the PDE step, convert the continuous sub-particle mass (CSM) of every pair
        (i, k) with species i marked, 0 < Y_k < 1 and N_k < Theta_cd (eq. cleanup).

        The eligible pairs and the masses Y are found once, at the start of the sweep.
        Converting one pair never makes another pair eligible or changes it."""
        if not self.marked.any():
            return
        Y = self.domain.compartment_mass(v)
        for i in range(self.n_species):
            if not self.marked[i]:
                continue
            for k in range(self.domain.K):
                N = float(X[i, k]) + Y[i, k]
                if 0.0 < Y[i, k] < 1.0 and N < self.theta_cd[i]:
                    self._convert_csm(X, v, i, k, Y, random)

    def _convert_csm(self, X, v, i: int, k: int, Y, random: kernels.Uniforms) -> None:
        """Convert the CSM of species i in compartment k, keeping its first moment.

        Particles are counted at the compartment centre x_k. Converting continuous mass
        whose centroid eta_k is off-centre would therefore move it by up to h/2, and at the
        leading edge of a front it would push mass forward. Let l be the neighbour on the
        side the centroid leans towards.

        Split (eq. lever), if l is in the domain and had Y_l >= 1 at the start of the sweep:
        remove the whole profile Y_k, give zeta_k = Y_k |eta_k - x_k| / h back to the
        continuous field of l (spread evenly), and credit p_k = Y_k - zeta_k for conversion
        in k. Mass and first moment are both kept exactly, counting the balance.

        Otherwise (centred profile, neighbour outside the domain or with Y_l < 1): capped
        direct conversion in k, as for ordinary conversion.
        """
        domain, P = self.domain, self.domain.P
        cells = domain.cells(k)
        profile = np.maximum(v[i, cells], 0.0)            # negative densities are left alone
        mass_per_cell = profile * domain.dx
        Y_k = float(mass_per_cell.sum())
        if Y_k <= 0.0:
            return

        # centroid of the profile, in units of h from the left edge of compartment k
        # (so the compartment centre x_k is at 1/2): eta = sum_j m_j c_j / Y_k, with m_j the
        # mass in cell j and c_j its centre. (np.dot, not a loop: srcm 1.7.1 sums it this
        # way, and the last digit decides which side the profile leans to.)
        cell_centres = (np.arange(P) + 0.5) / P
        eta = float(np.dot(mass_per_cell, cell_centres)) / Y_k
        neighbour = -1
        if eta < 0.5 and k > 0 and Y[i, k - 1] >= 1.0:
            neighbour, offset = k - 1, 0.5 - eta          # offset = |eta_k - x_k| / h
        elif eta > 0.5 and k < domain.K - 1 and Y[i, k + 1] >= 1.0:
            neighbour, offset = k + 1, eta - 0.5

        if neighbour < 0:                                 # capped direct conversion
            rho = self._capped_removal(v, i, k)
            r = random.take() if rho > 0.0 else 1.0       # no random number is used if rho = 0
            X[i, k] += self._credit_balance(i, k, rho, r)
            return

        # The split. p_k and zeta_k are computed as Y_k (1 - offset) and Y_k (1 - (1 - offset)):
        # the same floating-point operations as srcm 1.7.1, so runs stay bit-identical.
        kept_fraction = 1.0 - offset
        v[i, cells] -= profile                            # remove the whole profile
        p_k = Y_k * kept_fraction
        X[i, k] += self._credit_balance(i, k, p_k, random.take())
        zeta_k = Y_k * (1.0 - kept_fraction)
        v[i, domain.cells(neighbour)] += zeta_k / (P * domain.dx)   # spread evenly over l
