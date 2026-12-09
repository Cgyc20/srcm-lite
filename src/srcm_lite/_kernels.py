"""The compiled (numba) inner loops of the hybrid and of the pure SSA.

These functions carry out exactly the steps described in hybrid.py and ssa.py, written as
plain loops over arrays so that numba can compile them. Everything they need is passed in
as arrays, or as small named records of arrays (Grid, SpeciesParams, ChannelTable, ...)
built once by the engines.

Notation (as in the paper):
    i   species index            k   compartment index        j   fine-cell index
    X[i, k]   particles of species i in compartment k
    v[i, j]   continuous density of species i on fine cell j
    Y[i, k]   continuous mass in compartment k (in particles),  N = X + Y the combined mass
    Compartment k covers the fine cells k*P, ..., k*P + P - 1.

Two details keep the runs bit-identical to the uncompiled method and to srcm 1.7.1:

- Random numbers come from a numpy Generator in blocks (`Uniforms`). Drawing a block gives
  exactly the same sequence as drawing one number at a time.
- Every sum uses numpy's own summation order (`range_sum`). The order of floating-point
  additions changes the last digit of a sum, and a threshold test can depend on it.

Set the environment variable NUMBA_DISABLE_JIT=1 to run all of this as ordinary Python,
for example to step through it in a debugger. The results are the same, only slower.
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np
from numba import njit

# ======================================================================
# Records passed to the compiled loops
# ======================================================================

# The grid: K compartments of width h, each made of P fine cells of width dx.
# inv_h = 1/h is one particle's worth of density. periodic: True for a periodic domain,
# False for zero-flux walls.
Grid = namedtuple("Grid", ["K", "P", "dx", "h", "inv_h", "periodic"])

# Per-species parameters of the hybrid, each an array of length n_species:
#   jump        rate of a jump in one direction, D / h^2
#   jump_total  rate of a jump in either direction, 2 D / h^2
#   gamma       conversion rate
#   theta_cd    lower threshold (continuous-to-particle below it)
#   theta_dc    upper threshold (particle-to-continuous above it)
SpeciesParams = namedtuple("SpeciesParams", ["jump", "jump_total", "gamma", "theta_cd", "theta_dc"])

# The hybrid reaction channels (see reactions.py), one row per channel:
#   kind             which propensity formula (the constants below)
#   rate             the rate constant
#   reactant_a/_b    the species the formula reads (-1 if unused)
#   takes_continuous the species whose continuous mass the channel removes, or -1
#   n_changes        how many entries of the change table the channel uses
#   change_regime    [channel, entry]: 0 changes a particle count, 1 a continuous field
#   change_species   [channel, entry]: which species
#   change_amount    [channel, entry]: by how many particles (or particles' worth)
ChannelTable = namedtuple("ChannelTable", [
    "kind", "rate", "reactant_a", "reactant_b", "takes_continuous",
    "n_changes", "change_regime", "change_species", "change_amount",
])

# The kinds of hybrid channel and their propensities in compartment k (r the rate):
ZERO_ORDER = 0           # 0 -> ...                       r h
FIRST_ORDER = 1          # A -> ...                       r X_A
SAME_TWO_PARTICLES = 2   # 2A, particle + particle        r X_A (X_A - 1) / h
SAME_MIXED = 3           # 2A, particle + continuous      2 r X_A Y_A / h
TWO_PARTICLES = 4        # A + B, particle + particle     r X_A X_B / h
PARTICLE_CONTINUOUS = 5  # A particle + B continuous      r X_A Y_B / h
CONTINUOUS_PARTICLE = 6  # A continuous + B particle      r Y_A X_B / h

# The pure SSA: per-species parameters and the reactions.
#   wall_scale[k]  1, or 1/2 in the end compartments with zero-flux walls (see ssa.py)
SSASpecies = namedtuple("SSASpecies", ["jump", "jump_total", "wall_scale"])
ReactionTable = namedtuple("ReactionTable", ["kind", "rate", "reactant_a", "reactant_b", "stoichiometry"])
REACTION_ZERO_ORDER = 0      # r h
REACTION_FIRST_ORDER = 1     # r X_A
REACTION_SAME_PAIR = 2       # 2A: r X_A (X_A - 1) / h
REACTION_PAIR = 3            # A + B: r X_A X_B / h


# ======================================================================
# Random numbers and sums
# ======================================================================

class Uniforms:
    """Uniform random numbers in [0, 1) from one numpy Generator, handed out in order.

    The compiled loops read them from `values`, starting at index `next`, and report back
    how far they got. When the block runs low the engine calls `refill`, which keeps the
    unused numbers and appends a fresh block, so no number is skipped or repeated."""

    def __init__(self, rng: np.random.Generator, block: int = 8192):
        self.rng, self.block = rng, block
        self.values = rng.random(block)
        self.next = 0

    def refill(self) -> None:
        self.values = np.concatenate([self.values[self.next:], self.rng.random(self.block)])
        self.next = 0

    def take(self) -> float:
        """The next number, for use from Python."""
        if self.next >= self.values.shape[0]:
            self.refill()
        x = float(self.values[self.next])
        self.next += 1
        return x


@njit(cache=True)
def _block_sum(x, start, n):
    """numpy's sum of x[start:start+n] for n <= 128: eight running sums, then the rest."""
    if n < 8:
        total = 0.0
        for idx in range(start, start + n):
            total += x[idx]
        return total
    r0, r1, r2, r3 = x[start], x[start + 1], x[start + 2], x[start + 3]
    r4, r5, r6, r7 = x[start + 4], x[start + 5], x[start + 6], x[start + 7]
    idx = 8
    while idx < n - (n % 8):
        r0 += x[start + idx]
        r1 += x[start + idx + 1]
        r2 += x[start + idx + 2]
        r3 += x[start + idx + 3]
        r4 += x[start + idx + 4]
        r5 += x[start + idx + 5]
        r6 += x[start + idx + 6]
        r7 += x[start + idx + 7]
        idx += 8
    total = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while idx < n:
        total += x[start + idx]
        idx += 1
    return total


@njit(cache=True)
def range_sum(x, start, n):
    """sum(x[start:start+n]) in exactly numpy's order (pairwise summation).

    Ranges of up to 128 numbers are summed directly. Longer ranges are split in two at a
    multiple of 8 and the two halves added, recursively. The recursion is written with an
    explicit stack, because numba miscompiled the recursive version."""
    if n <= 128:
        return _block_sum(x, start, n)
    stack_start = np.empty(64, dtype=np.int64)   # ranges still to do
    stack_len = np.empty(64, dtype=np.int64)
    stack_stage = np.zeros(64, dtype=np.int64)   # 0: left half next, 1: right half, 2: add
    sums = np.empty(64)                          # sums of finished ranges
    top, n_sums = 0, 0
    stack_start[0], stack_len[0], stack_stage[0] = start, n, 0
    while top >= 0:
        a, m = stack_start[top], stack_len[top]
        if m <= 128:
            sums[n_sums] = _block_sum(x, a, m)
            n_sums += 1
            top -= 1
            continue
        half = m // 2
        half -= half % 8
        if stack_stage[top] == 0:                # sum the left half first
            stack_stage[top] = 1
            top += 1
            stack_start[top], stack_len[top], stack_stage[top] = a, half, 0
        elif stack_stage[top] == 1:              # then the right half
            stack_stage[top] = 2
            top += 1
            stack_start[top], stack_len[top], stack_stage[top] = a + half, m - half, 0
        else:                                    # then add the two
            sums[n_sums - 2] = sums[n_sums - 2] + sums[n_sums - 1]
            n_sums -= 1
            top -= 1
    return sums[0]


@njit(cache=True)
def pairwise_sum(x):
    """sum(x) in exactly numpy's order."""
    return range_sum(x, 0, x.shape[0])


@njit(cache=True)
def choose_event(propensities, total, r):
    """The Gillespie choice: the first index e with
    propensities[0] + ... + propensities[e] >= r * total."""
    target = r * total
    running = 0.0
    for e in range(propensities.shape[0]):
        running += propensities[e]
        if running >= target:
            return e
    return propensities.shape[0] - 1  # only reached through round-off at the very end


# ======================================================================
# Hybrid: conversion
# ======================================================================

@njit(cache=True)
def capped_removal(v, i, k, grid):
    """Capped direct conversion (eq. removal of the paper): take
    delta_j = min(1/h, max(v_j, 0)) from each fine cell j of compartment k, so no cell goes
    negative and none gives more than one particle's worth. Returns the mass removed,
    rho_k = sum_j delta_j dx, which is at most one particle."""
    removed = np.empty(grid.P)
    for c in range(grid.P):
        j = k * grid.P + c
        density = v[i, j]
        if density < 0.0:
            density = 0.0
        removed[c] = grid.inv_h if grid.inv_h < density else density
        v[i, j] -= removed[c]
    return range_sum(removed, 0, grid.P) * grid.dx


@njit(cache=True)
def credit_balance(balance, i, k, rho, r):
    """The conversion balance (eq. balanced of the paper). Credit the mass rho to the
    balance b of (species i, compartment k), then emit C particles:
        b~ = b + rho;  C = 1 if b~ >= 1,  0 if b~ <= 0,  else 1 with probability b~;
        new balance b = b~ - C.
    r is a uniform random number. Returns C (0 or 1)."""
    credited = balance[i, k] + rho
    if credited >= 1.0:
        C = 1
    elif credited <= 0.0:
        C = 0
    else:
        C = 1 if r < credited else 0
    balance[i, k] = credited - C
    return C


# ======================================================================
# Hybrid: propensities
# ======================================================================

@njit(cache=True)
def channel_propensity(kind, rate, a, b, X, Y, k, h):
    """Propensity of one reaction channel in compartment k (see the kinds above)."""
    inv_h = 1.0 / h
    if kind == ZERO_ORDER:
        return rate * h
    if kind == FIRST_ORDER:
        return rate * float(X[a, k])
    if kind == SAME_TWO_PARTICLES:
        n_a = float(X[a, k])
        return rate * n_a * (n_a - 1.0) * inv_h
    if kind == SAME_MIXED:
        return 2.0 * rate * float(X[a, k]) * Y[a, k] * inv_h
    if kind == TWO_PARTICLES:
        return rate * float(X[a, k]) * float(X[b, k]) * inv_h
    if kind == PARTICLE_CONTINUOUS:
        return rate * float(X[a, k]) * Y[b, k] * inv_h
    return rate * Y[a, k] * float(X[b, k]) * inv_h  # CONTINUOUS_PARTICLE


@njit(cache=True)
def refresh_compartment(k, X, v, Y, propensities, grid, species, channels):
    """Recompute Y and every propensity in compartment k.

    All propensities sit in one vector, in blocks of K (entry k of a block is compartment k):
        block i              jumps of species i                 2 D/h^2 * X
        block n + i          continuous-to-particle of species i  gamma Y, while N < theta_cd
        block 2n + i         particle-to-continuous of species i  gamma X, while N > theta_dc
        block 3n + r         reaction channel r
    """
    n = X.shape[0]
    K = grid.K
    for i in range(n):
        # continuous mass of compartment k: the sum over its P fine cells, times dx
        Y[i, k] = range_sum(v[i], k * grid.P, grid.P) * grid.dx
        N = float(X[i, k]) + Y[i, k]
        propensities[i * K + k] = species.jump_total[i] * float(X[i, k])
        if N < species.theta_cd[i]:
            propensities[(n + i) * K + k] = species.gamma[i] * max(Y[i, k], 0.0)
        else:
            propensities[(n + i) * K + k] = 0.0
        if N > species.theta_dc[i]:
            propensities[(2 * n + i) * K + k] = species.gamma[i] * float(X[i, k])
        else:
            propensities[(2 * n + i) * K + k] = 0.0
    for r in range(channels.kind.shape[0]):
        # A channel that removes continuous mass may fire only where every fine cell of the
        # compartment holds at least one particle's worth of density, 1/h.
        allowed = True
        taken = channels.takes_continuous[r]
        if taken >= 0:
            for c in range(grid.P):
                if v[taken, k * grid.P + c] < grid.inv_h:
                    allowed = False
            if Y[taken, k] < 0.0:
                allowed = False
        if allowed:
            value = channel_propensity(channels.kind[r], channels.rate[r], channels.reactant_a[r],
                                       channels.reactant_b[r], X, Y, k, grid.h)
        else:
            value = 0.0
        propensities[(3 * n + r) * K + k] = value if value > 0.0 else 0.0


@njit(cache=True)
def refresh_all(X, v, Y, propensities, grid, species, channels):
    """Recompute Y and every propensity, compartment by compartment (at the start of each
    stochastic interval, after the PDE step and the clean-up sweep have changed the state)."""
    for k in range(grid.K):
        refresh_compartment(k, X, v, Y, propensities, grid, species, channels)


@njit(cache=True)
def jump_target(k, go_left, grid):
    """Where a particle in compartment k lands, or -1 if the jump is cancelled.

    Zero-flux walls cancel a jump out of the domain. At the left wall srcm 1.7.1 sends a
    left attempt into compartment 1 and cancels a right attempt; each happens with
    probability 1/2, the same law as a reflecting wall, and we keep it so the two codes
    give identical runs."""
    K = grid.K
    if grid.periodic:
        return (k - 1) % K if go_left else (k + 1) % K
    if k == 0:
        return 1 if go_left else -1
    if k == K - 1:
        return K - 2 if go_left else -1
    return k - 1 if go_left else k + 1


# ======================================================================
# Hybrid: the stochastic interval
# ======================================================================

@njit(cache=True)
def stochastic_interval(t, t_end, X, v, Y, propensities, balance, random, next_random,
                        grid, species, channels):
    """Fire events on [t, t_end) with the continuous profiles frozen (step 1 of the time step).

    Uses the random numbers random[next_random:], at most three per event. Returns
    (t, next_random, finished); finished is False if the numbers ran out, in which case the
    caller refills them and calls again, and the run continues exactly where it stopped."""
    n = X.shape[0]
    K = grid.K
    while t < t_end:
        if next_random + 3 > random.shape[0]:
            return t, next_random, False

        # --- the Gillespie step: when does the next event happen, and which is it? ---
        total = pairwise_sum(propensities)
        if total <= 0.0:
            return t, next_random, True          # nothing can happen
        r_wait, r_choose = random[next_random], random[next_random + 1]
        next_random += 2
        tau = (1.0 / total) * np.log(1.0 / r_wait)
        if t + tau >= t_end:
            return t, next_random, True          # the next event would fall after t_end
        t += tau
        event = choose_event(propensities, total, r_choose)
        block = event // K                       # which block of propensities (see above)
        k = event % K                            # which compartment

        # --- carry it out ---
        if block < n:                            # a particle of species i jumps
            i = block
            r_direction = random[next_random]
            next_random += 1
            if X[i, k] <= 0:
                continue
            go_left = r_direction * species.jump_total[i] < species.jump[i]
            target = jump_target(k, go_left, grid)
            if target < 0:
                continue                         # cancelled at a wall
            X[i, k] -= 1
            X[i, target] += 1
            refresh_compartment(target, X, v, Y, propensities, grid, species, channels)

        elif block < 2 * n:                      # continuous-to-particle conversion
            i = block - n
            r_emit = random[next_random]
            next_random += 1
            rho = capped_removal(v, i, k, grid)
            X[i, k] += credit_balance(balance, i, k, rho, r_emit)

        elif block < 3 * n:                      # particle-to-continuous conversion
            i = block - 2 * n
            X[i, k] -= 1
            for c in range(grid.P):              # one particle's worth, spread evenly
                v[i, k * grid.P + c] += grid.inv_h

        else:                                    # reaction channel r
            r = block - 3 * n
            for e in range(channels.n_changes[r]):
                i = channels.change_species[r, e]
                amount = channels.change_amount[r, e]
                if channels.change_regime[r, e] == 0:
                    X[i, k] += amount
                else:
                    for c in range(grid.P):
                        v[i, k * grid.P + c] += amount * grid.inv_h

        refresh_compartment(k, X, v, Y, propensities, grid, species, channels)
    return t, next_random, True


# ======================================================================
# Pure SSA
# ======================================================================

@njit(cache=True)
def ssa_refresh_compartment(k, X, propensities, K, h, species, reactions):
    """Recompute every propensity of the pure SSA in compartment k, laid out in blocks of K:
    block i: jumps of species i; block n + r: reaction r."""
    n = X.shape[0]
    inv_h = 1.0 / h
    for i in range(n):
        propensities[i * K + k] = species.wall_scale[k] * species.jump_total[i] * float(X[i, k])
    for r in range(reactions.kind.shape[0]):
        kind, rate = reactions.kind[r], reactions.rate[r]
        if kind == REACTION_ZERO_ORDER:
            value = rate * h
        elif kind == REACTION_FIRST_ORDER:
            value = rate * float(X[reactions.reactant_a[r], k])
        elif kind == REACTION_SAME_PAIR:
            n_a = float(X[reactions.reactant_a[r], k])
            value = rate * n_a * (n_a - 1.0) * inv_h
        else:
            value = (rate * float(X[reactions.reactant_a[r], k])
                     * float(X[reactions.reactant_b[r], k]) * inv_h)
        propensities[(n + r) * K + k] = value


@njit(cache=True)
def ssa_refresh_all(X, propensities, K, h, species, reactions):
    """Recompute every propensity of the pure SSA, compartment by compartment."""
    for k in range(K):
        ssa_refresh_compartment(k, X, propensities, K, h, species, reactions)


@njit(cache=True)
def ssa_run(t, total_time, dt, X, X_out, last_recorded, propensities, random, next_random,
            K, h, periodic, species, reactions):
    """Run the pure SSA until total_time, recording the state on the grid t = 0, dt, 2dt, ...
    into X_out. The value at a grid time is the state just before the first event after it.

    Returns (t, next_random, last_recorded, finished); finished is False if the random
    numbers ran out (the caller refills them and calls again)."""
    n = X.shape[0]
    n_steps = X_out.shape[2]
    while t < total_time:
        if next_random + 3 > random.shape[0]:
            return t, next_random, last_recorded, False
        total = pairwise_sum(propensities)
        if total <= 0.0:
            break                                # nothing can happen any more
        r_wait, r_choose, r_direction = random[next_random], random[next_random + 1], random[next_random + 2]
        next_random += 3
        t_next = t + (1.0 / total) * np.log(1.0 / r_wait)
        # grid times passed before this event see the state before it
        last_passed = min(int(t_next / dt), n_steps - 1)
        while last_recorded < last_passed:
            last_recorded += 1
            X_out[:, :, last_recorded] = X
        t = t_next

        event = choose_event(propensities, total, r_choose)
        block = event // K                       # which block of propensities (see above)
        k = event % K                            # which compartment
        if block < n:                            # a particle of species i jumps
            i = block
            if X[i, k] <= 0:
                continue
            go_left = r_direction * species.jump_total[i] < species.jump[i]
            if periodic:
                target = (k - 1) % K if go_left else (k + 1) % K
            elif k == 0:
                target = 1                       # zero-flux: reflect inwards
            elif k == K - 1:
                target = K - 2                   # zero-flux: reflect inwards
            else:
                target = k - 1 if go_left else k + 1
            X[i, k] -= 1
            X[i, target] += 1
            ssa_refresh_compartment(k, X, propensities, K, h, species, reactions)
            ssa_refresh_compartment(target, X, propensities, K, h, species, reactions)
        else:                                    # reaction r
            r = block - n
            for i in range(n):
                X[i, k] += reactions.stoichiometry[i, r]
            ssa_refresh_compartment(k, X, propensities, K, h, species, reactions)
    while last_recorded < n_steps - 1:           # nothing happened after the last event
        last_recorded += 1
        X_out[:, :, last_recorded] = X
    return t, next_random, last_recorded, True
