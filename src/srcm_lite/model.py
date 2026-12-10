"""SRCMModel: describe a reaction-diffusion system once, then run it as the hybrid
(SRCM), as a pure SSA, or as a pure PDE.

    model = (
        SRCMModel(["U"], boundary="zero-flux")
        .diffusion(U=0.05)
        .rates(growth=2.0, competition=0.05)
        .reaction({"U": 1}, {"U": 2}, rate="growth")
        .reaction({"U": 2}, {"U": 1}, rate="competition")
        .conversion(threshold={"U": [25, 35]}, rate=5.0)          # [Theta_cd, Theta_dc]
        .pde(lambda U, r: (r["growth"] * U - r["competition"] * U**2,))
    )
    results, meta = model.run(mode="hybrid", L=50.0, K=100, total_time=20.0, dt=0.01,
                              init_counts={"U": X0}, repeats=50, output="mean")

pde(fn): fn(U, V, ..., rates) returns the reaction terms only, one array per
species; diffusion is added by the solver. Do not include zero-order (production)
terms: production makes particles, and they reach the PDE by conversion.

run() returns srcm 1.7.1's containers and metadata (see results.py): a SimulationResults
for output "single" or "mean", a TrajectoryResults for "trajectories", a FinalResult for
"final"; mode="pde" gives a PDEResults on the same fine cells.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
from tqdm.auto import tqdm

from . import __version__
from .cleanup import growing_species
from .domain import Domain
from .hybrid import HybridEngine
from .pde import check_time_step, make_rhs, reaction_terms, run_pde
from .reactions import Reaction, channels_for
from .results import FinalResult, PDEResults, SimulationResults, TrajectoryResults
from .ssa import SSAEngine

_METHOD_ONLY = (
    "srcm-lite runs the method with its current settings (the conversion balance, the "
    "clean-up sweep with first-moment splits, the Jacobian rule); earlier and experimental "
    "rules are not included."
)


@dataclass
class SRCMModel:
    species: List[str]
    boundary: str = "zero-flux"
    _D: Optional[Dict[str, float]] = None
    _rates: Dict[str, float] = field(default_factory=dict)
    _reactions: List[Reaction] = field(default_factory=list)
    _labels: List[Optional[str]] = field(default_factory=list)
    _threshold: Any = None
    _gamma: Any = None
    _pde_fn: Any = None
    _cleanup: bool = True

    def __post_init__(self) -> None:
        if not self.species or len(set(self.species)) != len(self.species):
            raise ValueError("species must be a non-empty list of distinct names")
        if self.boundary not in ("zero-flux", "periodic"):
            raise ValueError("boundary must be 'zero-flux' or 'periodic'")

    # ------------------------------------------------------------------
    # describing the system
    # ------------------------------------------------------------------
    def diffusion(self, **D: float) -> "SRCMModel":
        if set(D) != set(self.species):
            raise ValueError(f"give one diffusion coefficient per species: {self.species}")
        if any(float(x) < 0 for x in D.values()):
            raise ValueError("diffusion coefficients must be >= 0")
        self._D = {s: float(D[s]) for s in self.species}
        return self

    def rates(self, **rates: float) -> "SRCMModel":
        self._rates.update({k: float(x) for k, x in rates.items()})
        return self

    def reaction(self, reactants: Dict[str, int], products: Dict[str, int], *, rate: str,
                 label: Optional[str] = None) -> "SRCMModel":
        for s in list(reactants) + list(products):
            if s not in self.species:
                raise ValueError(f"unknown species {s!r}")
        self._reactions.append(Reaction(dict(reactants), dict(products), str(rate)))
        self._labels.append(label)
        return self

    def conversion(self, *, threshold: Any, rate: Any = 1.0, **other: Any) -> "SRCMModel":
        """threshold: per species, a number (Theta_cd = Theta_dc) or [Theta_cd, Theta_dc],
        e.g. {"U": [25, 35]}; or one number / one pair for every species.
        rate: the conversion rate gamma, one number or one per species."""
        if other:
            raise TypeError(f"conversion() got {sorted(other)}. {_METHOD_ONLY}")
        self._threshold, self._gamma = threshold, rate
        return self

    def pde(self, fn) -> "SRCMModel":
        self._pde_fn = fn
        return self

    def cleanup(self, *, enable: bool = True, **other: Any) -> "SRCMModel":
        """The clean-up sweep over continuous sub-particle mass, for the species marked by the
        Jacobian rule: on (default) or off."""
        if other:
            raise TypeError(f"cleanup() got {sorted(other)}. {_METHOD_ONLY}")
        self._cleanup = bool(enable)
        return self

    # ------------------------------------------------------------------
    # running
    # ------------------------------------------------------------------
    def run(self, *, mode: str = "hybrid", L: float, K: int, pde_multiple: int = 4,
            total_time: float, dt: float, init_counts: Union[np.ndarray, Dict[str, np.ndarray]],
            init_pde: Union[None, np.ndarray, Dict[str, np.ndarray]] = None,
            repeats: int = 1, output: str = "single", seed: int = 0,
            parallel: bool = False, n_jobs: int = -1, progress: bool = True):
        """Run the model. Returns (results, meta).

        mode    "hybrid" (SRCM), "ssa" (pure SSA, recorded with pde_multiple = 1 and
                pde = None) or "pde" (pure PDE on the same PDE cells, starting from the
                same total density; always one PDEResults)
        output  "single" (one run, seed), "mean" (mean of `repeats` runs, seeds
                seed, seed+1, ...), "trajectories" (all of them), "final" (all of them,
                last time only)
        init_counts  particles per compartment, (K,) per species
        init_pde     PDE density per PDE cell, (K*pde_multiple,) per species (hybrid/pde)
        parallel     run the repeats in parallel (joblib), n_jobs workers (-1: all cores)
        progress     show progress bars
        """
        if mode not in ("hybrid", "ssa", "pde"):
            raise ValueError("mode must be 'hybrid', 'ssa' or 'pde'")
        if output not in ("single", "mean", "trajectories", "final"):
            raise ValueError("output must be 'single', 'mean', 'trajectories' or 'final'")
        if total_time <= 0 or dt <= 0:
            raise ValueError("total_time and dt must be > 0")
        if output != "single" and repeats < 1:
            raise ValueError("repeats must be >= 1")
        if self._D is None:
            raise ValueError("call diffusion(...) before run()")

        # a pure SSA run is recorded with pde_multiple = 1, as srcm does
        P = 1 if mode == "ssa" else int(pde_multiple)
        domain = Domain(float(L), int(K), P, self.boundary)
        species = list(self.species)
        n = len(species)
        D = np.array([self._D[name] for name in species])
        X0 = self._per_species_array(init_counts, domain.K, int, "init_counts")
        if init_pde is None or mode == "ssa":
            v0 = np.zeros((n, domain.n_pde))
        else:
            v0 = self._per_species_array(init_pde, domain.n_pde, float, "init_pde")

        if output == "single":
            meta = self._metadata(mode, domain, output, repeats=1)
        else:
            meta = self._metadata(mode, domain, output, repeats=int(repeats))
        meta["total_time"] = float(total_time)
        meta["dt"] = float(dt)
        meta["seed"] = int(seed)
        meta["srcm_lite"] = __version__

        if mode == "pde":
            return self._run_pde(domain, D, X0, v0, total_time, dt, progress), meta

        # run_one(seed) runs one realisation and returns (time, X, v, balance);
        # v and balance are None for the pure SSA
        if mode == "ssa":
            engine = SSAEngine(domain, species, D, self._reactions, self._rates)

            def run_one(run_seed, show_progress=False):
                time, X = engine.run(X0, total_time, dt, run_seed, progress=show_progress)
                return time, X, None, None
        else:
            if self._pde_fn is None:
                raise ValueError("call pde(...) before a hybrid run")
            reaction_fn = reaction_terms(self._pde_fn, n)
            check_time_step(D, domain.dx, dt)
            engine = self._hybrid_engine(domain, D, reaction_fn, X0, v0, meta)

            def run_one(run_seed, show_progress=False):
                return engine.run(X0, v0, total_time, dt, run_seed, progress=show_progress)

        if output == "single":
            time, X, v, balance = run_one(int(seed), show_progress=progress)
            return SimulationResults(time, X, v, domain, species, "single", balance), meta

        seeds = [int(seed) + r for r in range(repeats)]          # repeat r uses seed + r
        description = {"hybrid": "SRCM (hybrid)", "ssa": "SSA"}[mode] + f", {repeats} runs"
        if parallel:
            description += " in parallel"
        if output == "final":
            def run_one_final(run_seed, show_progress=False):
                """Only the last recorded time of the run, to save memory."""
                time, X, v, balance = run_one(run_seed, show_progress)
                return (time[-1], X[:, :, -1], None if v is None else v[:, :, -1], None)
            runs = _each_run(run_one_final, seeds, parallel, n_jobs, progress, description)
        else:
            runs = _each_run(run_one, seeds, parallel, n_jobs, progress, description)
        is_ssa = mode == "ssa"

        if output == "mean":
            # A running sum, in seed order, as the runs arrive: only one run is held at a time
            # (keeping them all ran a 1000-run SI ensemble out of memory). Summing in seed order
            # gives exactly srcm's numbers, serial or parallel.
            X_sum = v_sum = balance_sum = None
            for time, X_r, v_r, balance_r in runs:
                if X_sum is None:
                    X_sum = X_r.astype(float)
                    v_sum = None if is_ssa else v_r.astype(float)
                    balance_sum = None if is_ssa else balance_r.astype(float)
                else:
                    X_sum += X_r
                    if not is_ssa:
                        v_sum += v_r
                        balance_sum += balance_r
            X = X_sum / repeats
            v = None if is_ssa else v_sum / repeats
            balance = None if is_ssa else balance_sum / repeats
            return SimulationResults(time, X, v, domain, species, "mean", balance), meta

        runs = list(runs)                                        # final and trajectories keep every run
        time = runs[0][0]
        X_runs = [run[1] for run in runs]
        v_runs = [run[2] for run in runs]                        # None for the pure SSA
        balance_runs = [run[3] for run in runs]                  # None for the pure SSA

        if output == "final":
            final_X = np.stack(X_runs)                             # (R, n_species, K)
            if is_ssa:
                final_v = np.zeros((repeats, n, domain.n_pde))     # srcm stores a zero PDE
            else:
                final_v = np.stack(v_runs)                         # (R, n_species, n_pde)
            return FinalResult(final_X, final_v, float(time), domain, species), meta

        # trajectories: every run kept, with a leading axis over the runs
        X = np.stack(X_runs).astype(float)                         # float, as srcm stores it
        v = None if is_ssa else np.stack(v_runs)
        balance = None if is_ssa else np.stack(balance_runs)
        return TrajectoryResults(time, X, v, domain, species, balance), meta

    def _run_pde(self, domain: Domain, D, X0, v0, total_time: float, dt: float,
                 progress: bool) -> PDEResults:
        """The pure PDE on the hybrid's fine cells, from the same initial total density:
        the particles of each compartment are spread evenly over its P cells."""
        if self._pde_fn is None:
            raise ValueError("call pde(...) before a PDE run")
        check_time_step(D, domain.dx, dt)
        v_start = v0.copy()
        for i in range(len(self.species)):
            for k in range(domain.K):
                v_start[i, domain.cells(k)] += X0[i, k] / domain.h
        reaction_fn = reaction_terms(self._pde_fn, len(self.species))
        rhs = make_rhs(reaction_fn, self._rates, D, domain.dx, domain.boundary)
        n_steps = int(np.floor(total_time / dt)) + 1
        v = run_pde(rhs, v_start, n_steps, dt, progress=progress)
        return PDEResults(np.arange(n_steps) * dt, v, domain, list(self.species))

    def _metadata(self, mode: str, domain: Domain, output: str, repeats: int) -> Dict[str, Any]:
        """The run metadata, with srcm 1.7.1's keys (the hybrid adds "cleanup")."""
        reactions = []
        for reaction, label in zip(self._reactions, self._labels):
            reactions.append({"reactants": dict(reaction.reactants),
                              "products": dict(reaction.products),
                              "rate_name": reaction.rate, "label": label})
        meta: Dict[str, Any] = {
            "model": "SRCMModel",
            "mode": mode,
            "species": list(self.species),
            "boundary": self.boundary,
            "diffusion_rates": dict(self._D),
            "reaction_rates": dict(self._rates),
            "removal": "balanced",                 # srcm's name for the conversion balance
            "output": output,
            "repeats": repeats,
            "reactions": reactions,
            "domain": domain.to_metadata(),
        }
        if self._threshold is not None:
            meta["conversion_threshold"] = self._threshold
        if self._gamma is not None:
            meta["conversion_rate"] = self._gamma
        return meta

    # ------------------------------------------------------------------
    def _hybrid_engine(self, domain: Domain, D, reaction_fn, X0, v0, meta) -> HybridEngine:
        """Check the hybrid's settings, apply the Jacobian rule (recording it in meta) and
        build the engine."""
        if self._threshold is None:
            raise ValueError("call conversion(...) before a hybrid run")
        theta_cd, theta_dc = threshold_pairs(self._threshold, self.species)
        gamma = self._per_species_values(self._gamma, "rate")
        for i, name in enumerate(self.species):
            if theta_dc[i] < theta_cd[i]:
                raise ValueError(f"need Theta_cd <= Theta_dc, but {name} has "
                                 f"[{theta_cd[i]:g}, {theta_dc[i]:g}]")
        index = {name: i for i, name in enumerate(self.species)}
        channels = []
        for reaction in self._reactions:
            channels.extend(channels_for(reaction, index))
        missing = sorted({channel.rate for channel in channels if channel.rate not in self._rates})
        if missing:
            raise ValueError(f"no value given in rates(...) for {missing}")

        # The Jacobian rule, from the initial total density in each compartment. Recorded
        # under srcm's keys: "species" are the marked species, "lambda_max" is Lambda.
        marked: List[str] = []
        if self._cleanup:
            start_density = (X0.astype(float) + domain.compartment_mass(v0)) / domain.h
            marked, info = growing_species(reaction_fn, dict(self._rates), self.species,
                                           start_density)
            Lambda = info["Lambda"]
            cleanup = {"mode": "jacobian", "engine_mode": "always" if marked else "off",
                       "species": marked, "lambda_max": Lambda, "switch": False,
                       "gamma": None, "Da": None, "treatment": None}
            if marked:
                # srcm also records the slowest conversion among the marked species and
                # the Damkohler number Da = Lambda / gamma (informational here)
                slowest_gamma = min(float(gamma[index[name]]) for name in marked)
                cleanup["gamma"] = slowest_gamma
                cleanup["Da"] = Lambda / slowest_gamma if slowest_gamma > 0 else float("inf")
                cleanup["treatment"] = "convert"
        else:
            cleanup = {"mode": "off", "engine_mode": "off", "species": [], "lambda_max": None}
        cleanup["resolve"] = "nopush"              # srcm's name for the first-moment split
        cleanup["rate"] = None
        meta["cleanup"] = cleanup

        is_marked = np.array([name in marked for name in self.species])
        return HybridEngine(domain, self.species, D, channels, dict(self._rates), reaction_fn,
                            theta_cd, theta_dc, gamma, is_marked)

    def _per_species_values(self, value: Any, name: str) -> np.ndarray:
        """One number per species, from one number for all, a list, or a dict by species."""
        if isinstance(value, dict):
            return np.array([float(value[species]) for species in self.species])
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) != len(self.species):
                raise ValueError(f"{name} must have one value per species")
            return np.array([float(x) for x in value])
        return np.full(len(self.species), float(value))

    def _per_species_array(self, values, length: int, dtype, name: str) -> np.ndarray:
        """An (n_species, length) array from an array or a dict {species: array}."""
        if isinstance(values, dict):
            if set(values) != set(self.species):
                raise ValueError(f"{name} needs exactly the species {self.species}")
            values = [values[species] for species in self.species]
        array = np.asarray(values, dtype=dtype)
        if array.shape != (len(self.species), length):
            raise ValueError(f"{name} must have shape ({length},) per species, got {array.shape}")
        return array


def threshold_pairs(threshold: Any, species: List[str]):
    """The thresholds (Theta_cd, Theta_dc) as two arrays, one entry per species, from any
    form conversion(threshold=...) accepts (also stored as meta["conversion_threshold"]):

        {"U": [25, 35], "V": 10}   per species: a pair, or one number for both
        10                         one number, for both thresholds of every species
        [25, 35]                   a list of two numbers: one pair for every species
        [10, [5, 8], 30]           any other list: one entry (number or pair) per species"""
    def as_pair(value):
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) != 2:
                raise ValueError("each threshold pair must be [Theta_cd, Theta_dc]")
            return float(value[0]), float(value[1])
        return float(value), float(value)

    n = len(species)
    if isinstance(threshold, dict):
        if set(threshold) != set(species):
            raise ValueError(f"give a threshold for every species: {species}")
        pairs = [as_pair(threshold[name]) for name in species]
    elif isinstance(threshold, (int, float)):
        pairs = [as_pair(threshold)] * n
    elif (isinstance(threshold, (list, tuple)) and len(threshold) == 2
          and isinstance(threshold[0], (int, float)) and isinstance(threshold[1], (int, float))):
        pairs = [as_pair(threshold)] * n
    elif isinstance(threshold, (list, tuple)) and len(threshold) == n:
        pairs = [as_pair(value) for value in threshold]
    else:
        raise ValueError("threshold must be a number, a [Theta_cd, Theta_dc] pair, "
                         "or a dict per species")
    theta_cd = np.array([pair[0] for pair in pairs])
    theta_dc = np.array([pair[1] for pair in pairs])
    return theta_cd, theta_dc


def _each_run(run_one, seeds: List[int], parallel: bool, n_jobs: int, progress: bool,
              description: str):
    """Yield run_one(seed) for every seed, in seed order, with a progress bar over the runs.
    A generator, so a caller that averages never holds more than one run."""
    bar = tqdm(total=len(seeds), desc=description, unit="run", disable=not progress)
    if parallel:
        from joblib import Parallel, delayed
        jobs = [delayed(run_one)(seed) for seed in seeds]
        for result in Parallel(n_jobs=n_jobs, return_as="generator")(jobs):
            bar.update()
            yield result
    else:
        for seed in seeds:
            result = run_one(seed)
            bar.update()
            yield result
    bar.close()
