"""Reactions, and how each one splits into hybrid reaction channels.

A reaction (e.g. U -> 2U, or S + I -> 2I) can involve particles (X, the discrete
description) and continuous mass (Y, the continuous description). Reactions among
continuous mass alone are handled by the PDE. Every reaction with at least one particle
among its reactants becomes one or more *channels*, fired by the Gillespie algorithm in
each compartment. With rate constant r and compartment width h:

    reaction       channel                         kind                   propensity
    0 -> ...       makes particles                 zero_order             r h
    A -> ...       a particle reacts               first_order            r X_A
    2A -> ...      particle + particle             same_two_particles     r X_A (X_A - 1) / h
                   particle + continuous           same_mixed             2 r X_A Y_A / h
    A + B -> ...   particle + particle             two_particles          r X_A X_B / h
                   particle A + continuous B       particle_continuous    r X_A Y_B / h
                   continuous A + particle B       continuous_particle    r Y_A X_B / h

Where the products go: a product of a species that took part as continuous mass returns
to its continuous field; every other product becomes a particle. A channel that removes
continuous mass may only fire where every fine cell of the compartment holds at least one
particle's worth of density, 1/h.

Zero-order reactions make particles only, so the PDE must NOT also contain the production
term, or production is counted twice (see README, Limitations).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

PARTICLE, CONTINUOUS = "particle", "continuous"   # the two descriptions a change can act on


@dataclass(frozen=True)
class Reaction:
    """A reaction as the user writes it, e.g. Reaction({"U": 1}, {"U": 2}, "growth")."""
    reactants: Dict[str, int]
    products: Dict[str, int]
    rate: str  # the name of its rate constant in model.rates(...)

    @property
    def order(self) -> int:
        return sum(self.reactants.values())


@dataclass(frozen=True)
class Channel:
    """One hybrid reaction channel, acting inside a single compartment.

    kind    which propensity formula applies (the table in the module docstring)
    rate    the name of the rate constant
    a, b    the species (as indices) the formula reads; -1 if unused
    change  what the channel does when it fires: (description, species, amount) entries.
            PARTICLE adds `amount` particles; CONTINUOUS adds `amount` particles' worth of
            continuous mass, spread evenly over the compartment's fine cells.
    """

    label: str
    kind: str
    rate: str
    a: int = -1
    b: int = -1
    change: Tuple[Tuple[str, int, int], ...] = field(default_factory=tuple)

    @property
    def takes_continuous(self) -> int:
        """The species whose continuous mass this channel removes, or -1 if none (if two
        were, the lower index; no channel removes two)."""
        taken = -1
        for where, i, amount in self.change:
            if where == CONTINUOUS and amount < 0 and (taken < 0 or i < taken):
                taken = i
        return taken

    def propensity(self, X, Y, k: int, rates: Dict[str, float], h: float) -> float:
        """Propensity in compartment k. X: particles (n_species, K); Y: continuous mass
        (n_species, K). (The compiled loop has its own copy of these formulas.)"""
        r = rates[self.rate]
        inv_h = 1.0 / h
        a, b = self.a, self.b
        if self.kind == "zero_order":
            return r * h
        if self.kind == "first_order":
            return r * float(X[a, k])
        if self.kind == "same_two_particles":
            n_a = float(X[a, k])
            return r * n_a * (n_a - 1.0) * inv_h
        if self.kind == "same_mixed":
            return 2.0 * r * float(X[a, k]) * Y[a, k] * inv_h
        if self.kind == "two_particles":
            return r * float(X[a, k]) * float(X[b, k]) * inv_h
        if self.kind == "particle_continuous":
            return r * float(X[a, k]) * Y[b, k] * inv_h
        if self.kind == "continuous_particle":
            return r * Y[a, k] * float(X[b, k]) * inv_h
        raise ValueError(f"unknown channel kind {self.kind!r}")


def _add(change: Dict[Tuple[str, int], int], where: str, i: int, amount: int) -> None:
    """Add `amount` of species i in description `where` to a change being built."""
    change[(where, i)] = change.get((where, i), 0) + amount


def _as_tuple(change: Dict[Tuple[str, int], int], drop_zero_continuous: bool = False):
    """A change as a tuple of (description, species, amount); optionally dropping
    continuous entries that cancel to zero."""
    return tuple(
        (where, i, amount)
        for (where, i), amount in change.items()
        if not (drop_zero_continuous and where == CONTINUOUS and amount == 0)
    )


def channels_for(rx: Reaction, index: Dict[str, int]) -> List[Channel]:
    """The hybrid channels of one reaction, in a fixed order. `index` maps species names
    to their indices."""
    products = {index[name]: n for name, n in rx.products.items()}

    if rx.order == 0:                                     # 0 -> products
        change: Dict[Tuple[str, int], int] = {}
        for i, n in products.items():
            _add(change, PARTICLE, i, n)                  # products are made as particles
        return [Channel(f"{rx.rate}_zero", "zero_order", rx.rate, change=_as_tuple(change))]

    if rx.order == 1:                                     # A -> products
        (name,) = rx.reactants
        a = index[name]
        change = {(PARTICLE, a): -1}                      # the reacting particle is used up
        for i, n in products.items():
            _add(change, PARTICLE, i, n)
        return [Channel(f"{rx.rate}_D", "first_order", rx.rate, a=a, change=_as_tuple(change))]

    if rx.order != 2:
        raise NotImplementedError("reactions of order 3 or more are not supported")

    if len(rx.reactants) == 1:                            # 2A -> products
        (name,) = rx.reactants
        a = index[name]
        # particle + particle: both particles are used up, products are particles
        two_particles = {(PARTICLE, a): -2}
        for i, n in products.items():
            _add(two_particles, PARTICLE, i, n)
        # particle + continuous: the continuous A is kept, and the particle count of A
        # changes by the net stoichiometry (+1 for 2A -> 3A, -1 for 2A -> A)
        net = products.get(a, 0) - 2
        if net < -1:
            raise NotImplementedError(
                f"{rx.reactants} -> {rx.products}: a reaction 2A -> products with no A among "
                "the products is not supported (known issue carried over from srcm 1.7.1, "
                "see README)"
            )
        mixed = {(PARTICLE, a): net}
        for i, n in products.items():
            if i != a:
                _add(mixed, PARTICLE, i, n)
        return [
            Channel(f"{rx.rate}_DD", "same_two_particles", rx.rate, a=a, change=_as_tuple(two_particles)),
            Channel(f"{rx.rate}_DC", "same_mixed", rx.rate, a=a, change=_as_tuple(mixed)),
        ]

    # A + B -> products (A is the reactant written first)
    name_a, name_b = rx.reactants
    a, b = index[name_a], index[name_b]
    two_particles = {(PARTICLE, a): -1, (PARTICLE, b): -1}
    for i, n in products.items():
        _add(two_particles, PARTICLE, i, n)

    def mixed(where_a: str, where_b: str):
        """A taken from `where_a`, B from `where_b`; a product of A or B returns to the
        description its reactant came from, other products become particles."""
        change = {(where_a, a): -1, (where_b, b): -1}
        came_from = {a: where_a, b: where_b}
        for i, n in products.items():
            _add(change, came_from.get(i, PARTICLE), i, n)
        return _as_tuple(change, drop_zero_continuous=True)

    return [
        Channel(f"{rx.rate}_DD", "two_particles", rx.rate, a=a, b=b, change=_as_tuple(two_particles)),
        Channel(f"{rx.rate}_DC", "particle_continuous", rx.rate, a=a, b=b, change=mixed(PARTICLE, CONTINUOUS)),
        Channel(f"{rx.rate}_CD", "continuous_particle", rx.rate, a=a, b=b, change=mixed(CONTINUOUS, PARTICLE)),
    ]
