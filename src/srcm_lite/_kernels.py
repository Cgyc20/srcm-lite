"""Compiled (numba) inner loops for the hybrid and the pure SSA.

These are the same steps as described in hybrid.py and ssa.py, written as plain loops
over arrays so numba can compile them. Two details keep runs bit-identical to the
uncompiled method and to the development code:

- random numbers come from a numpy Generator in blocks (`Uniforms`): drawing a block
  gives exactly the same sequence as drawing one number at a time;
- every sum uses numpy's own summation order (`pairwise_sum`), because the order of
  floating-point additions changes the last digit, and a threshold test can turn on it.

Set the environment variable NUMBA_DISABLE_JIT=1 to run everything as ordinary Python
(slow, but every line can be stepped through in a debugger).
"""
from __future__ import annotations

import numpy as np
from numba import njit

# ----------------------------------------------------------------------
# Random numbers and sums
# ----------------------------------------------------------------------


class Uniforms:
    """Uniform random numbers from one numpy Generator, handed out in order."""

    def __init__(self, rng: np.random.Generator, block: int = 8192):
        self.rng, self.block = rng, block
        self.u = rng.random(block)
        self.pos = 0

    def refill(self) -> None:
        """Keep the unused numbers and append a fresh block."""
        self.u = np.concatenate([self.u[self.pos:], self.rng.random(self.block)])
        self.pos = 0

    def take(self) -> float:
        if self.pos >= self.u.shape[0]:
            self.refill()
        x = float(self.u[self.pos])
        self.pos += 1
        return x


@njit(cache=True)
def _block_sum(x, start, n):
    """numpy's sum of x[start:start+n] for n <= 128: eight running sums, then the rest."""
    if n < 8:
        res = 0.0
        for i in range(start, start + n):
            res += x[i]
        return res
    r0, r1, r2, r3 = x[start], x[start + 1], x[start + 2], x[start + 3]
    r4, r5, r6, r7 = x[start + 4], x[start + 5], x[start + 6], x[start + 7]
    i = 8
    while i < n - (n % 8):
        r0 += x[start + i]
        r1 += x[start + i + 1]
        r2 += x[start + i + 2]
        r3 += x[start + i + 3]
        r4 += x[start + i + 4]
        r5 += x[start + i + 5]
        r6 += x[start + i + 6]
        r7 += x[start + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += x[start + i]
        i += 1
    return res


@njit(cache=True)
def range_sum(x, start, n):
    """sum(x[start:start+n]) in exactly numpy's order (pairwise summation): blocks of up
    to 128 are summed directly, longer ranges are split in two (at a multiple of 8) and
    the halves added. The splitting is done with an explicit stack instead of recursion."""
    if n <= 128:
        return _block_sum(x, start, n)
    st = np.empty(64, dtype=np.int64)       # pending ranges: start, length, stage
    ln = np.empty(64, dtype=np.int64)
    stage = np.zeros(64, dtype=np.int64)
    vals = np.empty(64)                     # sums of finished ranges
    top, nv = 0, 0
    st[0], ln[0], stage[0] = start, n, 0
    while top >= 0:
        a, m = st[top], ln[top]
        if m <= 128:
            vals[nv] = _block_sum(x, a, m)
            nv += 1
            top -= 1
            continue
        half = m // 2
        half -= half % 8
        if stage[top] == 0:                 # sum the left part first
            stage[top] = 1
            top += 1
            st[top], ln[top], stage[top] = a, half, 0
        elif stage[top] == 1:               # then the right part
            stage[top] = 2
            top += 1
            st[top], ln[top], stage[top] = a + half, m - half, 0
        else:                               # then add them
            vals[nv - 2] = vals[nv - 2] + vals[nv - 1]
            nv -= 1
            top -= 1
    return vals[0]


@njit(cache=True)
def pairwise_sum(x):
    """sum(x) in exactly numpy's order."""
    return range_sum(x, 0, x.shape[0])


@njit(cache=True)
def pick_event(a, a0, r):
    """The first index i with a[0] + ... + a[i] >= r * a0 (the Gillespie choice)."""
    target = r * a0
    s = 0.0
    for i in range(a.shape[0]):
        s += a[i]
        if s >= target:
            return i
    return a.shape[0] - 1  # round-off at the very end


# ----------------------------------------------------------------------
# Hybrid: conversion
# ----------------------------------------------------------------------


@njit(cache=True)
def capped_removal(v, s, k, P, inv_h, dx):
    """Capped direct conversion (eq. removal): take delta_j = min(1/h, v_j) from each cell
    of compartment k; return the mass removed, rho_k <= 1. No cell goes negative."""
    delta = np.empty(P)
    for i in range(P):
        x = v[s, k * P + i]
        if x < 0.0:
            x = 0.0
        delta[i] = inv_h if inv_h < x else x
        v[s, k * P + i] -= delta[i]
    return range_sum(delta, 0, P) * dx


@njit(cache=True)
def balanced(balance, s, k, rho, u):
    """The conversion balance (eq. balanced): credit rho, emit C in {0, 1} particles."""
    a = balance[s, k] + rho
    if a >= 1.0:
        C = 1
    elif a <= 0.0:
        C = 0
    else:
        C = 1 if u < a else 0
    balance[s, k] = a - C
    return C


# ----------------------------------------------------------------------
# Hybrid: propensities
# ----------------------------------------------------------------------
# Channel forms (see reactions.py)
ZERO, FIRST, DD_SAME, DC_SAME, DD, DC, CD = 0, 1, 2, 3, 4, 5, 6


@njit(cache=True)
def channel_propensity(form, rate, a, b, X, Y, k, h):
    inv_h = 1.0 / h
    if form == ZERO:
        return rate * h
    if form == FIRST:
        return rate * float(X[a, k])
    if form == DD_SAME:
        m = float(X[a, k])
        return rate * m * (m - 1.0) * inv_h
    if form == DC_SAME:
        return 2.0 * rate * float(X[a, k]) * Y[a, k] * inv_h
    if form == DD:
        return rate * float(X[a, k]) * float(X[b, k]) * inv_h
    if form == DC:
        return rate * float(X[a, k]) * Y[b, k] * inv_h
    return rate * Y[a, k] * float(X[b, k]) * inv_h  # CD


@njit(cache=True)
def refresh(k, X, v, Y, prop, K, P, dx, h, jump_total, gamma, theta_cd, theta_dc,
            ch_form, ch_rate, ch_a, ch_b, ch_consumes):
    """Recompute every propensity in compartment k. Layout, in blocks of K:
    [jumps | continuous-to-particle | particle-to-continuous | reaction channels]."""
    n = X.shape[0]
    inv_h = 1.0 / h
    for s in range(n):
        Y[s, k] = range_sum(v[s], k * P, P) * dx
        N = float(X[s, k]) + Y[s, k]
        prop[s * K + k] = jump_total[s] * float(X[s, k])
        prop[(n + s) * K + k] = gamma[s] * max(Y[s, k], 0.0) if N < theta_cd[s] else 0.0
        prop[(2 * n + s) * K + k] = gamma[s] * float(X[s, k]) if N > theta_dc[s] else 0.0
    for r in range(ch_form.shape[0]):
        c = ch_consumes[r]
        allowed = True
        if c >= 0:  # a channel that takes PDE mass needs 1/h in every cell
            for i in range(P):
                if v[c, k * P + i] < inv_h:
                    allowed = False
            if Y[c, k] < 0.0:
                allowed = False
        val = channel_propensity(ch_form[r], ch_rate[r], ch_a[r], ch_b[r], X, Y, k, h) if allowed else 0.0
        prop[(3 * n + r) * K + k] = val if val > 0.0 else 0.0


# ----------------------------------------------------------------------
# Hybrid: the Gillespie interval
# ----------------------------------------------------------------------


@njit(cache=True)
def gillespie_interval(t, t_end, X, v, Y, prop, balance, u, pos, K, P, dx, h, periodic,
                       jump, jump_total, gamma, theta_cd, theta_dc,
                       ch_form, ch_rate, ch_a, ch_b, ch_consumes, ch_regime, ch_species,
                       ch_amount, ch_count):
    """Fire events on [t, t_end) with the PDE frozen. Uses the uniforms u[pos:].
    Returns (t, pos, finished); finished is False if u ran out (refill and call again)."""
    n = X.shape[0]
    inv_h = 1.0 / h
    while t < t_end:
        if pos + 3 > u.shape[0]:
            return t, pos, False
        a0 = pairwise_sum(prop)
        if a0 <= 0.0:
            return t, pos, True
        r1, r2 = u[pos], u[pos + 1]
        pos += 2
        tau = (1.0 / a0) * np.log(1.0 / r1)
        if t + tau >= t_end:
            return t, pos, True  # the next event falls after t_end
        t += tau
        block, k = divmod(pick_event(prop, a0, r2), K)

        if block < n:                                    # a particle jumps
            s = block
            r3 = u[pos]
            pos += 1
            if X[s, k] <= 0:
                continue
            left = r3 * jump_total[s] < jump[s]
            # Zero-flux walls: a jump out of the domain is cancelled. At the left wall a
            # left attempt goes into compartment 1 and a right attempt is cancelled (the
            # same law as a reflecting wall; kept for identical runs with srcm).
            if periodic:
                target = (k - 1) % K if left else (k + 1) % K
            elif k == 0:
                target = 1 if left else -1
            elif k == K - 1:
                target = K - 2 if left else -1
            else:
                target = k - 1 if left else k + 1
            if target < 0:
                continue
            X[s, k] -= 1
            X[s, target] += 1
            refresh(target, X, v, Y, prop, K, P, dx, h, jump_total, gamma, theta_cd, theta_dc,
                    ch_form, ch_rate, ch_a, ch_b, ch_consumes)
        elif block < 2 * n:                              # continuous-to-particle
            s = block - n
            r3 = u[pos]
            pos += 1
            rho = capped_removal(v, s, k, P, inv_h, dx)
            X[s, k] += balanced(balance, s, k, rho, r3)
        elif block < 3 * n:                              # particle-to-continuous
            s = block - 2 * n
            X[s, k] -= 1
            for i in range(P):
                v[s, k * P + i] += inv_h
        else:                                            # a reaction channel
            r = block - 3 * n
            for e in range(ch_count[r]):
                s = ch_species[r, e]
                if ch_regime[r, e] == 0:
                    X[s, k] += ch_amount[r, e]
                else:
                    for i in range(P):
                        v[s, k * P + i] += ch_amount[r, e] * inv_h
        refresh(k, X, v, Y, prop, K, P, dx, h, jump_total, gamma, theta_cd, theta_dc,
                ch_form, ch_rate, ch_a, ch_b, ch_consumes)
    return t, pos, True


# ----------------------------------------------------------------------
# Pure SSA
# ----------------------------------------------------------------------
RX_ZERO, RX_FIRST, RX_SAME, RX_PAIR = 0, 1, 2, 3


@njit(cache=True)
def ssa_refresh(k, X, prop, K, h, scale, jump_total, rx_kind, rx_rate, rx_a, rx_b):
    """Recompute every propensity in compartment k: [jumps of each species | reactions]."""
    n = X.shape[0]
    inv_h = 1.0 / h
    for s in range(n):
        prop[s * K + k] = scale[k] * jump_total[s] * float(X[s, k])
    for j in range(rx_kind.shape[0]):
        kind, rate = rx_kind[j], rx_rate[j]
        if kind == RX_ZERO:
            val = rate * h
        elif kind == RX_FIRST:
            val = rate * float(X[rx_a[j], k])
        elif kind == RX_SAME:
            m = float(X[rx_a[j], k])
            val = rate * m * (m - 1.0) * inv_h
        else:
            val = rate * float(X[rx_a[j], k]) * float(X[rx_b[j], k]) * inv_h
        prop[(n + j) * K + k] = val


@njit(cache=True)
def ssa_run(t, total_time, dt, X, X_out, recorded, prop, u, pos, K, h, periodic, scale,
            jump, jump_total, rx_kind, rx_rate, rx_a, rx_b, stoich):
    """Fire events until total_time, recording the state on the grid t = 0, dt, ...: the
    value at a grid time is the state just before the first event after it.
    Returns (t, pos, recorded, finished); finished is False if u ran out."""
    n = X.shape[0]
    n_steps = X_out.shape[2]
    while t < total_time:
        if pos + 3 > u.shape[0]:
            return t, pos, recorded, False
        a0 = pairwise_sum(prop)
        if a0 <= 0.0:
            break  # nothing can happen any more
        r1, r2, r3 = u[pos], u[pos + 1], u[pos + 2]
        pos += 3
        t_next = t + (1.0 / a0) * np.log(1.0 / r1)
        last = min(int(t_next / dt), n_steps - 1)
        while recorded < last:  # grid times passed before this event
            recorded += 1
            X_out[:, :, recorded] = X
        t = t_next
        block, k = divmod(pick_event(prop, a0, r2), K)
        if block < n:                                    # a particle jumps
            s = block
            if X[s, k] <= 0:
                continue
            left = r3 * jump_total[s] < jump[s]
            if periodic:
                target = (k - 1) % K if left else (k + 1) % K
            elif k == 0:
                target = 1          # reflect inwards
            elif k == K - 1:
                target = K - 2      # reflect inwards
            else:
                target = k - 1 if left else k + 1
            X[s, k] -= 1
            X[s, target] += 1
            ssa_refresh(k, X, prop, K, h, scale, jump_total, rx_kind, rx_rate, rx_a, rx_b)
            ssa_refresh(target, X, prop, K, h, scale, jump_total, rx_kind, rx_rate, rx_a, rx_b)
        else:                                            # a reaction
            j = block - n
            for s in range(n):
                X[s, k] += stoich[s, j]
            ssa_refresh(k, X, prop, K, h, scale, jump_total, rx_kind, rx_rate, rx_a, rx_b)
    while recorded < n_steps - 1:  # nothing happened after the last event
        recorded += 1
        X_out[:, :, recorded] = X
    return t, pos, recorded, True
