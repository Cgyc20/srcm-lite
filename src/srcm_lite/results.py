"""Results of a run, and saving/loading them as .npz files.

The containers, their shapes and the file layout are those of srcm 1.7.1, so a file
written by srcm-lite loads in srcm (srcm.result.ResultsIO, srcm.analysis.tools) and the
other way round.

    SimulationResults   one run (kind "single") or an ensemble mean (kind "mean")
                        ssa (n_species, K, T), pde (n_species, n_pde, T) or None
    TrajectoryResults   every run of an ensemble
                        ssa (R, n_species, K, T), pde (R, n_species, n_pde, T) or None
    FinalResult         every run of an ensemble at the last time only
                        final_ssa (R, n_species, K), final_pde (R, n_species, n_pde), t_final
    PDEResults          a pure PDE run, pde (n_species, n_pde, T)

ssa is particles per compartment, pde the continuous density per fine cell, balance the
conversion balance (hybrid only, same shape as ssa). A pure SSA run has pde = None and
pde_multiple = 1.

The .npz file holds: format_version, result_kind ("timeseries", "trajectories",
"final_only" or "pde"), species, the arrays, the domain as domain_length, n_ssa,
pde_multiple and boundary, and the metadata as JSON in meta_json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .domain import Domain


def coarsen_pde(pde: np.ndarray, K: int, P: int, dx: float) -> np.ndarray:
    """Continuous mass per compartment from a density on the fine cells: for compartment k,
    Y_k = (v_{kP} + v_{kP+1} + ... + v_{kP+P-1}) dx, at every time.

    pde has shape (n_species, K*P, T), or (R, n_species, K*P, T) for an ensemble; the result
    has the same shape with K in place of K*P. (In pde[..., j, :], the "..." stands for
    whichever leading axes there are.)"""
    pde = np.asarray(pde, dtype=float)
    shape = list(pde.shape)
    shape[-2] = K
    Y = np.zeros(shape)
    for k in range(K):
        total = pde[..., k * P, :].copy()
        for c in range(1, P):                  # the cells of compartment k, in order
            total += pde[..., k * P + c, :]
        Y[..., k, :] = total * dx
    return Y


def combined_mass(ssa: Optional[np.ndarray], pde: Optional[np.ndarray], domain: Domain) -> np.ndarray:
    """N_k = X_k + Y_k, particles plus continuous mass per compartment (the shape of ssa).
    Either part may be None: a pure SSA run has no pde, a pure PDE run no ssa."""
    if pde is None:
        return np.asarray(ssa, dtype=float)
    Y = coarsen_pde(pde, domain.K, domain.P, domain.dx)
    if ssa is None:
        return Y
    return np.asarray(ssa, dtype=float) + Y


@dataclass(frozen=True)
class SimulationResults:
    time: np.ndarray
    ssa: np.ndarray
    pde: Optional[np.ndarray]
    domain: Domain
    species: List[str]
    kind: str = "single"                 # "single" or "mean"
    balance: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.ssa.ndim != 3:
            raise ValueError(f"ssa must be (n_species, K, T), got shape {self.ssa.shape}")
        if self.pde is not None and self.pde.ndim != 3:
            raise ValueError(f"pde must be (n_species, n_pde, T) or None, got {self.pde.shape}")
        if self.balance is not None and self.balance.shape != self.ssa.shape:
            raise ValueError("balance must have the shape of ssa")
        if self.kind not in ("single", "mean"):
            raise ValueError("kind must be 'single' or 'mean'")

    @property
    def n_species(self) -> int:
        return int(self.ssa.shape[0])

    @property
    def K(self) -> int:
        return int(self.ssa.shape[1])

    @property
    def n_steps(self) -> int:
        return int(self.time.shape[0])

    def coarse_mass(self) -> np.ndarray:
        """Particles + continuous mass per compartment, (n_species, K, T)."""
        return combined_mass(self.ssa, self.pde, self.domain)


@dataclass(frozen=True)
class TrajectoryResults:
    time: np.ndarray
    ssa: np.ndarray
    pde: Optional[np.ndarray]
    domain: Domain
    species: List[str]
    balance: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.ssa.ndim != 4:
            raise ValueError(f"ssa must be (R, n_species, K, T), got shape {self.ssa.shape}")
        if self.pde is not None and self.pde.ndim != 4:
            raise ValueError(f"pde must be (R, n_species, n_pde, T) or None, got {self.pde.shape}")
        if self.balance is not None and self.balance.shape != self.ssa.shape:
            raise ValueError("balance must have the shape of ssa")

    @property
    def repeats(self) -> int:
        return int(self.ssa.shape[0])

    @property
    def n_species(self) -> int:
        return int(self.ssa.shape[1])

    @property
    def K(self) -> int:
        return int(self.ssa.shape[2])

    @property
    def n_steps(self) -> int:
        return int(self.time.shape[0])

    def coarse_mass(self) -> np.ndarray:
        """Particles + continuous mass per compartment, (R, n_species, K, T)."""
        return combined_mass(self.ssa, self.pde, self.domain)


@dataclass(frozen=True)
class PDEResults:
    time: np.ndarray
    pde: np.ndarray
    domain: Domain
    species: List[str]

    def __post_init__(self) -> None:
        if self.pde.ndim != 3:
            raise ValueError(f"pde must be (n_species, n_pde, T), got shape {self.pde.shape}")

    @property
    def n_species(self) -> int:
        return int(self.pde.shape[0])

    @property
    def n_pde(self) -> int:
        return int(self.pde.shape[1])

    @property
    def n_steps(self) -> int:
        return int(self.time.shape[0])

    @property
    def x(self) -> np.ndarray:
        return self.domain.pde_x

    def coarse_mass(self) -> np.ndarray:
        """Mass per compartment of its domain (K cells of P), (n_species, K, T)."""
        return combined_mass(None, self.pde, self.domain)


@dataclass(frozen=True)
class FinalResult:
    final_ssa: np.ndarray
    final_pde: np.ndarray
    t_final: float
    domain: Domain
    species: List[str]

    def __post_init__(self) -> None:
        if self.final_ssa.ndim != 3 or self.final_pde.ndim != 3:
            raise ValueError("final_ssa and final_pde must be (R, n_species, K) and (R, n_species, n_pde)")

    @property
    def repeats(self) -> int:
        return int(self.final_ssa.shape[0])

    @property
    def n_species(self) -> int:
        return int(self.final_ssa.shape[1])

    @property
    def K(self) -> int:
        return int(self.final_ssa.shape[2])

    @property
    def n_pde(self) -> int:
        return int(self.final_pde.shape[2])

    def __iter__(self):
        """Unpacks as (final_ssa, final_pde, t_final), as in srcm."""
        yield self.final_ssa
        yield self.final_pde
        yield self.t_final


AnyResult = Union[SimulationResults, TrajectoryResults, PDEResults, FinalResult]


class ResultsIO:
    """Save and load results in srcm's .npz layout."""

    @staticmethod
    def save(results: AnyResult, path: Union[str, Path], meta: Optional[dict] = None,
             verbose: bool = True) -> Path:
        """Write results (and the run's meta) to path, in srcm's layout."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(meta or {})
        domain = results.domain

        # the arrays, and the result_kind that tells a reader which container they make
        arrays: Dict[str, np.ndarray] = {}
        if isinstance(results, FinalResult):
            kind = "final_only"
            meta.setdefault("mode", "hybrid")
            arrays["final_ssa"] = results.final_ssa
            arrays["final_pde"] = results.final_pde
            arrays["t_final"] = np.array(float(results.t_final))
        elif isinstance(results, PDEResults):
            kind = "pde"
            meta.setdefault("mode", "pde")
            arrays["time"] = results.time
            arrays["pde"] = results.pde
        else:
            if isinstance(results, SimulationResults):
                kind = "timeseries"
                meta.setdefault("results_kind", results.kind)     # "single" or "mean"
            else:
                kind = "trajectories"
            meta.setdefault("mode", "ssa" if results.pde is None else "hybrid")
            arrays["time"] = results.time
            arrays["ssa"] = results.ssa
            if results.pde is not None:
                arrays["pde"] = results.pde
            else:
                # srcm stores a pure SSA run with a zero PDE on its K cells
                pde_shape = list(results.ssa.shape)
                pde_shape[-2] = domain.n_pde
                arrays["pde"] = np.zeros(pde_shape)
            if results.balance is not None:
                arrays["balance"] = results.balance

        meta.setdefault("species", list(results.species))
        meta.setdefault("domain", domain.to_metadata())
        meta.setdefault("result_kind", kind)

        contents = {
            "format_version": np.array(1),
            "result_kind": np.array(kind),
            "species": np.array(list(results.species)),
        }
        contents.update(arrays)
        contents["domain_length"] = np.array(float(domain.L))
        contents["n_ssa"] = np.array(int(domain.K))
        contents["pde_multiple"] = np.array(int(domain.P))
        contents["boundary"] = np.array(str(domain.boundary))
        contents["meta_json"] = np.array(json.dumps(_json_safe(meta)))
        np.savez_compressed(path, **contents)
        if verbose:
            print(f"Saved results to {path}")
        return path

    @staticmethod
    def load(path: Union[str, Path]) -> Tuple[AnyResult, Dict[str, Any]]:
        """Returns (results, meta). Reads files written by srcm-lite or by srcm."""
        # srcm writes species as an object array, which needs allow_pickle to read
        with np.load(path, allow_pickle=True) as data:
            if "meta_json" in data.files:
                meta = json.loads(str(data["meta_json"]))
            else:
                meta = {}
            if "result_kind" in data.files:
                kind = str(data["result_kind"])
            else:
                kind = "timeseries"
            domain = Domain(float(data["domain_length"]), int(data["n_ssa"]),
                            int(data["pde_multiple"]), str(data["boundary"]))
            species = [str(name) for name in data["species"].tolist()]

            def optional(key):
                """The array saved under key, or None if there is none."""
                return np.asarray(data[key]) if key in data.files else None

            if kind == "final_only":
                results = FinalResult(optional("final_ssa"), optional("final_pde"),
                                      float(data["t_final"]), domain, species)
            elif kind == "pde":
                meta.setdefault("result_kind", "pde")
                results = PDEResults(optional("time"), optional("pde"), domain, species)
            elif kind == "trajectories":
                results = TrajectoryResults(optional("time"), optional("ssa"), optional("pde"),
                                            domain, species, optional("balance"))
            elif kind == "timeseries":
                results = SimulationResults(optional("time"), optional("ssa"), optional("pde"),
                                            domain, species, str(meta.get("results_kind", "single")),
                                            optional("balance"))
            else:
                raise ValueError(f"unknown result_kind {kind!r} in {path}")

        # srcm's loader adds this summary of the conversion settings
        previous = meta.get("conversion")
        if not isinstance(previous, dict):
            previous = {}
        meta["conversion"] = {"DC_threshold": previous.get("DC_threshold"),
                              "CD_threshold": previous.get("CD_threshold"),
                              "rate": previous.get("rate")}
        if meta["conversion"]["rate"] is None:
            meta["conversion"]["rate"] = meta.get("conversion_rate")
        return results, meta


def _json_safe(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return x
