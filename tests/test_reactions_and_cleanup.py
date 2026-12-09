"""How reactions split into hybrid channels, and which species the Jacobian rule cleans."""
import numpy as np
import pytest

from srcm_lite import SRCMModel
from srcm_lite.cleanup import growing_species
from srcm_lite.pde import reaction_terms
from srcm_lite.reactions import CONTINUOUS, PARTICLE, Reaction, channels_for

IDX = {"A": 0, "B": 1}


def changes(rx):
    return [(ch.kind, set(ch.change), ch.takes_continuous) for ch in channels_for(rx, IDX)]


def test_first_order():
    assert changes(Reaction({"A": 1}, {"A": 2}, "r")) == [("first_order", {(PARTICLE, 0, 1)}, -1)]


def test_two_A_to_A():
    assert changes(Reaction({"A": 2}, {"A": 1}, "r")) == [
        ("same_two_particles", {(PARTICLE, 0, -1)}, -1),
        ("same_mixed", {(PARTICLE, 0, -1)}, -1),   # the continuous A is kept
    ]


def test_A_plus_B_to_2B_puts_each_product_back_in_its_regime():
    assert changes(Reaction({"A": 1, "B": 1}, {"B": 2}, "r")) == [
        ("two_particles", {(PARTICLE, 0, -1), (PARTICLE, 1, 1)}, -1),
        ("particle_continuous", {(PARTICLE, 0, -1), (CONTINUOUS, 1, 1)}, -1),
        ("continuous_particle", {(CONTINUOUS, 0, -1), (PARTICLE, 1, 1)}, 0),   # takes continuous A
    ]


def test_two_A_to_B_is_refused():
    with pytest.raises(NotImplementedError):
        channels_for(Reaction({"A": 2}, {"B": 1}, "r"), IDX)


def test_propensities():
    X = np.array([[3], [2]])
    Y = np.array([[0.5], [4.0]])
    h, rates = 2.0, {"r": 1.5}
    p = [ch.propensity(X, Y, 0, rates, h) for ch in channels_for(Reaction({"A": 1, "B": 1}, {}, "r"), IDX)]
    assert p == pytest.approx([1.5 * 3 * 2 / h, 1.5 * 3 * 4.0 / h, 1.5 * 0.5 * 2 / h])
    p = [ch.propensity(X, Y, 0, rates, h) for ch in channels_for(Reaction({"A": 2}, {"A": 1}, "r"), IDX)]
    assert p == pytest.approx([1.5 * 3 * 2 / h, 2 * 1.5 * 3 * 0.5 / h])


def marked(species, fn, rates, start):
    f = reaction_terms(fn, len(species))
    return growing_species(f, rates, species, np.array(start, dtype=float).reshape(len(species), -1))[0]


def test_jacobian_rule():
    fkpp = lambda U, r: (2.0 * U - 0.05 * U**2,)  # noqa: E731
    assert marked(["U"], fkpp, {}, [[10.0]]) == ["U"]
    quadratic = lambda U, r: (0.01 * U**2 - 0.1 * U,)  # noqa: E731
    assert marked(["U"], quadratic, {}, [[10.0]]) == []           # 2U -> 3U needs two absent particles
    sis = lambda S, I, r: (-r["b"] * S * I + I, r["b"] * S * I - I)  # noqa: E731
    assert marked(["S", "I"], sis, {"b": 0.05}, [[40.0], [1.0]]) == ["I"]   # R0 = 2
    assert marked(["S", "I"], sis, {"b": 0.01}, [[40.0], [1.0]]) == []      # R0 = 0.4


def test_developer_options_are_refused():
    with pytest.raises(NotImplementedError):
        SRCMModel(["U"]).developer(removal="prob")
    with pytest.raises(TypeError):
        SRCMModel(["U"]).conversion(threshold=5, removal="prob")
