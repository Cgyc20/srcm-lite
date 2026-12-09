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
    """Continuous mass per compartment from a density on the fine cells:
    (..., K*P, T) -> (..., K, T), summing the P cells of each compartment times dx."""
    pde = np.asarray(pde, dtype=float)
    lead, T = pde.shape[:-2], pde.shape[-1]
    return pde.reshape(lead + (K, P, T)).sum(axis=-2) * dx


class _CoarseMass:
    """coarse_mass(): particles + continuous mass per compartment, shaped like ssa."""

    def coarse_mass(self) -> np.ndarray:
        d = self.domain
        X = 0.0 if getattr(self, "ssa", None) is None else np.asarray(self.ssa, dtype=float)
        if self.pde is None:
            return X
        return X + coarsen_pde(self.pde, d.K, d.P, d.dx)


@dataclass(frozen=True)
class SimulationResults(_CoarseMass):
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


@dataclass(frozen=True)
class TrajectoryResults(_CoarseMass):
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


@dataclass(frozen=True)
class PDEResults(_CoarseMass):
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
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(meta or {})
        d = results.domain
        if isinstance(results, FinalResult):
            kind = "final_only"
            meta.setdefault("mode", "hybrid")
            arrays = {"final_ssa": results.final_ssa, "final_pde": results.final_pde,
                      "t_final": np.array(float(results.t_final))}
        elif isinstance(results, PDEResults):
            kind = "pde"
            meta.setdefault("mode", "pde")
            arrays = {"time": results.time, "pde": results.pde}
        else:
            kind = "timeseries" if isinstance(results, SimulationResults) else "trajectories"
            meta.setdefault("mode", "ssa" if results.pde is None else "hybrid")
            if isinstance(results, SimulationResults):
                meta.setdefault("results_kind", results.kind)
            # srcm stores a pure SSA run with a zero PDE array
            pde = (results.pde if results.pde is not None
                   else np.zeros(results.ssa.shape[:-2] + (d.n_pde, results.ssa.shape[-1])))
            arrays = {"time": results.time, "ssa": results.ssa, "pde": pde}
            if results.balance is not None:
                arrays["balance"] = results.balance
        meta.setdefault("species", list(results.species))
        meta.setdefault("domain", d.to_metadata())
        meta.setdefault("result_kind", kind)
        np.savez_compressed(
            path,
            format_version=np.array(1),
            result_kind=np.array(kind),
            species=np.array(list(results.species)),
            **{k: np.asarray(v) for k, v in arrays.items()},
            domain_length=float(d.L), n_ssa=int(d.K), pde_multiple=int(d.P), boundary=str(d.boundary),
            meta_json=json.dumps(_json_safe(meta)),
        )
        if verbose:
            print(f"Saved results to {path}")
        return path

    @staticmethod
    def load(path: Union[str, Path]) -> Tuple[AnyResult, Dict[str, Any]]:
        """Returns (results, meta). Reads files written by srcm-lite or by srcm."""
        # srcm writes species as an object array, which needs allow_pickle to read
        with np.load(path, allow_pickle=True) as data:
            meta = json.loads(str(data["meta_json"])) if "meta_json" in data.files else {}
            kind = str(data["result_kind"]) if "result_kind" in data.files else "timeseries"
            domain = Domain(float(data["domain_length"]), int(data["n_ssa"]), int(data["pde_multiple"]),
                            str(data["boundary"]))
            species = [str(s) for s in data["species"].tolist()]
            get = lambda k: np.asarray(data[k]) if k in data.files else None  # noqa: E731
            if kind == "final_only":
                res = FinalResult(get("final_ssa"), get("final_pde"), float(data["t_final"]),
                                  domain, species)
            elif kind == "pde":
                meta.setdefault("result_kind", "pde")
                res = PDEResults(get("time"), get("pde"), domain, species)
            elif kind == "trajectories":
                res = TrajectoryResults(get("time"), get("ssa"), get("pde"), domain, species,
                                        get("balance"))
            elif kind == "timeseries":
                res = SimulationResults(get("time"), get("ssa"), get("pde"), domain, species,
                                        str(meta.get("results_kind", "single")), get("balance"))
            else:
                raise ValueError(f"unknown result_kind {kind!r} in {path}")
        # srcm's loader adds this summary of the conversion settings
        old = meta.get("conversion") if isinstance(meta.get("conversion"), dict) else {}
        meta["conversion"] = {"DC_threshold": old.get("DC_threshold"),
                              "CD_threshold": old.get("CD_threshold"),
                              "rate": old.get("rate")}
        if meta["conversion"]["rate"] is None:
            meta["conversion"]["rate"] = meta.get("conversion_rate")
        return res, meta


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
