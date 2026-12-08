"""Reactions, and how each one splits into hybrid channels.

A macroscopic reaction (e.g. U -> 2U, or S + I -> 2I) acts on particles (X, the
discrete regime) and on PDE mass (Y, the continuous regime). Reactions among PDE
mass alone are in the user's PDE. Every reaction that involves at least one
particle becomes one or more *channels*, fired by the Gillespie algorithm in each
compartment:

    order 0:  0 -> ...          rate * h                      (makes particles)
    order 1:  A -> ...          rate * X_A
    2A -> ... :  A_p + A_p      rate * X_A (X_A - 1) / h
                 A_p + A_c      2 * rate * X_A * Y_A / h
    A + B -> ...: A_p + B_p     rate * X_A * X_B / h
                  A_p + B_c     rate * X_A * Y_B / h
                  A_c + B_p     rate * Y_A * X_B / h

(_p a particle, _c PDE mass.) A product goes back to the regime its reactant
came from (a product of species B in the channel A_p + B_c goes to the PDE);
products of other species become particles.

Zero-order reactions make particles only. So the PDE must NOT also contain the
production term, or production is counted twice (see README, "Known issues").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

PARTICLE, PDE = "X", "Y"


@dataclass(frozen=True)
class Reaction:
    reactants: Dict[str, int]
    products: Dict[str, int]
    rate: str  # name of the rate constant in model.rates(...)

    @property
    def order(self) -> int:
        return sum(self.reactants.values())


@dataclass(frozen=True)
class Channel:
    """One hybrid channel, acting inside a single compartment.

    form : which propensity formula (see the module docstring)
    a, b : species indices the formula reads
    change : (regime, species, amount) entries; regime PARTICLE adds `amount`
             particles, PDE adds `amount` particles' worth of PDE mass
    consumes : species whose PDE mass the channel removes (-1 if none); such a
               channel may only fire where every PDE cell of the compartment
               holds a whole particle's worth, v_j >= 1/h
    """

    label: str
    form: str
    rate: str
    a: int = -1
    b: int = -1
    change: Tuple[Tuple[str, int, int], ...] = field(default_factory=tuple)

    @property
    def consumes(self) -> int:
        taken = sorted(sp for regime, sp, amount in self.change if regime == PDE and amount < 0)
        return taken[0] if taken else -1

    def propensity(self, X, Y, k: int, rates: Dict[str, float], h: float) -> float:
        """Propensity in compartment k. X: particles (n_species, K); Y: PDE mass (n_species, K)."""
        r = rates[self.rate]
        inv_h = 1.0 / h
        a, b = self.a, self.b
        if self.form == "zero":
            return r * h
        if self.form == "first":
            return r * float(X[a, k])
        if self.form == "DD_same":
            n = float(X[a, k])
            return r * n * (n - 1.0) * inv_h
        if self.form == "DC_same":
            return 2.0 * r * float(X[a, k]) * Y[a, k] * inv_h
        if self.form == "DD":
            return r * float(X[a, k]) * float(X[b, k]) * inv_h
        if self.form == "DC":
            return r * float(X[a, k]) * Y[b, k] * inv_h
        if self.form == "CD":
            return r * Y[a, k] * float(X[b, k]) * inv_h
        raise ValueError(f"unknown channel form {self.form!r}")


def _add(change: Dict[Tuple[str, int], int], regime: str, sp: int, amount: int) -> None:
    change[(regime, sp)] = change.get((regime, sp), 0) + amount


def _as_tuple(change: Dict[Tuple[str, int], int], drop_zero_pde: bool = False) -> Tuple[Tuple[str, int, int], ...]:
    return tuple(
        (regime, sp, amount)
        for (regime, sp), amount in change.items()
        if not (drop_zero_pde and regime == PDE and amount == 0)
    )


def channels_for(rx: Reaction, index: Dict[str, int]) -> List[Channel]:
    """The hybrid channels of one reaction, in a fixed order."""
    products = {index[s]: n for s, n in rx.products.items()}

    if rx.order == 0:
        change: Dict[Tuple[str, int], int] = {}
        for sp, n in products.items():
            _add(change, PARTICLE, sp, n)
        return [Channel(f"{rx.rate}_zero", "zero", rx.rate, change=_as_tuple(change))]

    if rx.order == 1:
        (name,) = rx.reactants
        a = index[name]
        change = {(PARTICLE, a): -1}
        for sp, n in products.items():
            _add(change, PARTICLE, sp, n)
        return [Channel(f"{rx.rate}_D", "first", rx.rate, a=a, change=_as_tuple(change))]

    if rx.order != 2:
        raise NotImplementedError("reactions of order 3 or more are not supported")

    if len(rx.reactants) == 1:  # 2A -> products
        (name,) = rx.reactants
        a = index[name]
        dd = {(PARTICLE, a): -2}
        for sp, n in products.items():
            _add(dd, PARTICLE, sp, n)
        # A_p + A_c: the PDE copy of A is kept, and the particle count of A
        # changes by the net stoichiometry (e.g. +1 for 2A -> 3A, -1 for 2A -> A).
        net = products.get(a, 0) - 2
        if net < -1:
            raise NotImplementedError(
                f"{rx.reactants} -> {rx.products}: a reaction 2A -> products with no A among "
                "the products is not supported (known issue carried over from srcm 1.7.1, "
                "see README)"
            )
        dc = {(PARTICLE, a): net}
        for sp, n in products.items():
            if sp != a:
                _add(dc, PARTICLE, sp, n)
        return [
            Channel(f"{rx.rate}_DD", "DD_same", rx.rate, a=a, change=_as_tuple(dd)),
            Channel(f"{rx.rate}_DC", "DC_same", rx.rate, a=a, change=_as_tuple(dc)),
        ]

    # A + B -> products (A is the first reactant written)
    name_a, name_b = rx.reactants
    a, b = index[name_a], index[name_b]
    dd = {(PARTICLE, a): -1, (PARTICLE, b): -1}
    for sp, n in products.items():
        _add(dd, PARTICLE, sp, n)

    def mixed(regime_a: str, regime_b: str) -> Tuple[Tuple[str, int, int], ...]:
        change = {(regime_a, a): -1, (regime_b, b): -1}
        regime_of = {a: regime_a, b: regime_b}
        for sp, n in products.items():
            _add(change, regime_of.get(sp, PARTICLE), sp, n)
        return _as_tuple(change, drop_zero_pde=True)

    return [
        Channel(f"{rx.rate}_DD", "DD", rx.rate, a=a, b=b, change=_as_tuple(dd)),
        Channel(f"{rx.rate}_DC", "DC", rx.rate, a=a, b=b, change=mixed(PARTICLE, PDE)),
        Channel(f"{rx.rate}_CD", "CD", rx.rate, a=a, b=b, change=mixed(PDE, PARTICLE)),
    ]
