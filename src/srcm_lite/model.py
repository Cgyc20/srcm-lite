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
            parallel: bool = False, n_jobs: int = -1, progress: bool = True, **ignored: Any):
        """Run the model. Returns (results, meta).

        mode    "hybrid" (SRCM), "ssa" (pure SSA, recorded with pde_multiple = 1 and
                pde = None) or "pde" (pure PDE on the same PDE cells, starting from the
                same total density; always one PDEResults)
        output  "single" (one run, seed), "mean" (mean of `repeats` runs, seeds
                seed, seed+1, ...), "trajectories" (all of them), "final" (all of them,
                last time only)
        init_counts  particles per compartment, (K,) per species
        init_pde     PDE density per PDE cell, (K*pde_multiple,) per species (hybrid/pde)
        """
        if mode not in ("hybrid", "ssa", "pde"):
            raise ValueError("mode must be 'hybrid', 'ssa' or 'pde'")
        if output not in ("single", "mean", "trajectories", "final"):
            raise ValueError("output must be 'single', 'mean', 'trajectories' or 'final'")
        if total_time <= 0 or dt <= 0:
            raise ValueError("total_time and dt must be > 0")
        if self._D is None:
            raise ValueError("call diffusion(...) before run()")
        # a pure SSA run is recorded with pde_multiple = 1, as srcm does
        d = Domain(float(L), int(K), 1 if mode == "ssa" else int(pde_multiple), self.boundary)
        n = len(self.species)
        D = np.array([self._D[s] for s in self.species])
        X0 = self._field(init_counts, (d.K,), int, "init_counts")
        v0 = (np.zeros((n, d.n_pde)) if init_pde is None or mode == "ssa"
              else self._field(init_pde, (d.n_pde,), float, "init_pde"))
        meta = self._metadata(mode, d, output, 1 if output == "single" else int(repeats))
        meta.update({"total_time": float(total_time), "dt": float(dt), "seed": int(seed),
                     "srcm_lite": __version__})

        if mode == "ssa":
            engine = SSAEngine(d, self.species, D, self._reactions, self._rates)

            def one(sd, bar=False):
                time, X = engine.run(X0, total_time, dt, sd, progress=bar)
                return time, X, None, None
        else:
            if self._pde_fn is None:
                raise ValueError("call pde(...) before a hybrid or PDE run")
            f = reaction_terms(self._pde_fn, n)
            check_time_step(D, d.dx, dt)
            if mode == "pde":
                # the same initial total density, all of it in the PDE
                v_start = v0 + np.repeat(X0 / d.h, d.P, axis=1)
                rhs = make_rhs(f, self._rates, D, d.dx, d.boundary)
                n_steps = int(np.floor(total_time / dt)) + 1
                v = run_pde(rhs, v_start, n_steps, dt, progress=progress)
                return PDEResults(np.arange(n_steps) * dt, v, d, list(self.species)), meta
            engine = self._hybrid_engine(d, D, f, X0, v0, meta)

            def one(sd, bar=False):
                return engine.run(X0, v0, total_time, dt, sd, progress=bar)

        species = list(self.species)
        if output == "single":
            time, X, v, b = one(int(seed), bar=progress)
            return SimulationResults(time, X, v, d, species, "single", b), meta

        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        label = {"hybrid": "SRCM (hybrid)", "ssa": "SSA"}[mode]
        if output == "final":
            def keep(sd, bar=False):          # keep only the last time of each run
                return tuple(None if a is None else a[..., -1] for a in one(sd, bar))
        else:
            keep = one
        runs = _run_many(keep, [int(seed) + r for r in range(repeats)], parallel, n_jobs, progress,
                         f"{label}, {repeats} runs" + (" in parallel" if parallel else ""))
        time = runs[0][0]
        if output == "mean":
            # summed in seed order, so a serial and a parallel run give the same numbers
            sums = [None if runs[0][i] is None else runs[0][i].astype(float) for i in (1, 2, 3)]
            for run in runs[1:]:
                for i in range(3):
                    if sums[i] is not None:
                        sums[i] += run[i + 1]
            X, v, b = [None if s is None else s / repeats for s in sums]
            return SimulationResults(time, X, v, d, species, "mean", b), meta
        X, v, b = [None if runs[0][i] is None else np.stack([r[i] for r in runs]) for i in (1, 2, 3)]
        if output == "final":
            if v is None:                     # pure SSA: srcm stores a zero PDE
                v = np.zeros((repeats, n, d.n_pde))
            return FinalResult(X, v, float(time), d, species), meta
        return TrajectoryResults(time, X.astype(float), v, d, species, b), meta   # float, as srcm

    def _metadata(self, mode: str, d: Domain, output: str, repeats: int) -> Dict[str, Any]:
        """The run metadata, with srcm 1.7.1's keys (the hybrid adds "cleanup")."""
        meta: Dict[str, Any] = {
            "model": "SRCMModel", "mode": mode, "species": list(self.species),
            "boundary": self.boundary, "diffusion_rates": dict(self._D),
            "reaction_rates": dict(self._rates), "removal": "balanced",
            "output": output, "repeats": repeats,
            "reactions": [{"reactants": dict(r.reactants), "products": dict(r.products),
                           "rate_name": r.rate, "label": lab}
                          for r, lab in zip(self._reactions, self._labels)],
            "domain": d.to_metadata(),
        }
        if self._threshold is not None:
            meta["conversion_threshold"] = self._threshold
        if self._gamma is not None:
            meta["conversion_rate"] = self._gamma
        return meta

    # ------------------------------------------------------------------
    def _hybrid_engine(self, d: Domain, D, f, X0, v0, meta) -> HybridEngine:
        if self._threshold is None:
            raise ValueError("call conversion(...) before a hybrid run")
        theta_cd, theta_dc = self._thresholds()
        gamma = self._per_species(self._gamma, "rate")
        if np.any(theta_dc < theta_cd):
            raise ValueError("need Theta_cd <= Theta_dc for every species")
        index = {s: i for i, s in enumerate(self.species)}
        channels = [ch for rx in self._reactions for ch in channels_for(rx, index)]
        missing = sorted({ch.rate for ch in channels} - set(self._rates))
        if missing:
            raise ValueError(f"no value given in rates(...) for {missing}")

        # Jacobian rule, from the initial total density in each compartment
        marked: List[str] = []
        if self._cleanup:
            start = (X0.astype(float) + d.compartment_mass(v0)) / d.h
            marked, info = growing_species(f, dict(self._rates), self.species, start)
            Lam = info["Lambda"]
            # recorded under srcm's keys: species = the marked species, lambda_max = Lambda
            cleanup = {"mode": "jacobian", "engine_mode": "always" if marked else "off",
                       "species": marked, "lambda_max": Lam, "switch": False,
                       "gamma": None, "Da": None, "treatment": None}
            if marked:
                g = min(float(gamma[self.species.index(s)]) for s in marked)
                cleanup.update(gamma=g, Da=Lam / g if g > 0 else float("inf"), treatment="convert")
        else:
            cleanup = {"mode": "off", "engine_mode": "off", "species": [], "lambda_max": None}
        meta["cleanup"] = {**cleanup, "resolve": "nopush", "rate": None}
        return HybridEngine(d, self.species, D, channels, dict(self._rates), f, theta_cd, theta_dc,
                            gamma, np.array([s in marked for s in self.species]))

    def _thresholds(self):
        return threshold_pairs(self._threshold, self.species)

    def _per_species(self, x: Any, name: str) -> np.ndarray:
        if isinstance(x, dict):
            return np.array([float(x[s]) for s in self.species])
        if isinstance(x, (list, tuple, np.ndarray)):
            if len(x) != len(self.species):
                raise ValueError(f"{name} must have one value per species")
            return np.array([float(v) for v in x])
        return np.full(len(self.species), float(x))

    def _field(self, values, shape, dtype, name) -> np.ndarray:
        n = len(self.species)
        if isinstance(values, dict):
            if set(values) != set(self.species):
                raise ValueError(f"{name} needs exactly the species {self.species}")
            values = [values[s] for s in self.species]
        arr = np.asarray(values, dtype=dtype)
        if arr.shape != (n,) + shape:
            raise ValueError(f"{name} must have shape {shape} per species, got {arr.shape}")
        return arr


def threshold_pairs(thr: Any, species: List[str]):
    """(Theta_cd, Theta_dc) arrays, one entry per species, from a threshold as given to
    conversion(threshold=...) (also stored as meta["conversion_threshold"])."""
    n = len(species)
    if isinstance(thr, dict):
        if set(thr) != set(species):
            raise ValueError(f"give a threshold for every species: {species}")
        pairs = [thr[s] if isinstance(thr[s], (list, tuple, np.ndarray)) else (thr[s], thr[s])
                 for s in species]
    elif isinstance(thr, (list, tuple)) and len(thr) == 2 and all(
            isinstance(t, (int, float)) for t in thr):
        pairs = [thr] * n              # one [Theta_cd, Theta_dc] pair for every species
    elif isinstance(thr, (list, tuple)) and len(thr) == n:
        pairs = [(t, t) for t in thr]  # one threshold per species
    elif isinstance(thr, (int, float)):
        pairs = [(thr, thr)] * n
    else:
        raise ValueError("threshold must be a number, a [Theta_cd, Theta_dc] pair, or a dict per species")
    if any(len(p) != 2 for p in pairs):
        raise ValueError("each threshold pair must be [Theta_cd, Theta_dc]")
    return (np.array([float(p[0]) for p in pairs]), np.array([float(p[1]) for p in pairs]))


def _run_many(one, seeds, parallel: bool, n_jobs: int, progress: bool, desc: str):
    """Run one(seed) for every seed, in order, with a progress bar over the runs."""
    bar = tqdm(total=len(seeds), desc=desc, unit="run", disable=not progress)
    if parallel:
        from joblib import Parallel, delayed
        out = []
        for res in Parallel(n_jobs=n_jobs, return_as="generator")(delayed(one)(s) for s in seeds):
            out.append(res)
            bar.update()
    else:
        out = []
        for s in seeds:
            out.append(one(s))
            bar.update()
    bar.close()
    return out
