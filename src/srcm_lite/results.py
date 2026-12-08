"""Results of a run, and saving/loading them as .npz files.

Shapes (T = number of recorded times):
    single or mean run:  X (n_species, K, T),     v (n_species, n_pde, T)
    trajectories:        X (R, n_species, K, T),  v (R, n_species, n_pde, T)
X is particles per compartment (None for a pure PDE run), v is the PDE density
(None for a pure SSA run), balance the balanced-conversion balance (hybrid only).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .domain import Domain


@dataclass(frozen=True)
class Results:
    time: np.ndarray
    ssa: Optional[np.ndarray]
    pde: Optional[np.ndarray]
    domain: Domain
    species: List[str]
    mode: str                         # "hybrid", "ssa" or "pde"
    kind: str = "single"              # "single", "mean" or "trajectories"
    balance: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_species(self) -> int:
        return len(self.species)

    def pde_mass(self) -> np.ndarray:
        """PDE mass per compartment, same shape as ssa (zeros for a pure SSA run)."""
        if self.pde is None:
            return np.zeros(self.ssa.shape)
        d = self.domain
        v = np.moveaxis(self.pde, -1, 0)                      # time first
        Y = v.reshape(v.shape[:-1] + (d.K, d.P)).sum(axis=-1) * d.dx
        return np.moveaxis(Y, 0, -1)

    def mass(self) -> np.ndarray:
        """Total mass per compartment, N_k = X_k + Y_k (shape of ssa)."""
        X = 0.0 if self.ssa is None else self.ssa.astype(float)
        return X + self.pde_mass()

    def density(self) -> np.ndarray:
        """Total mass per compartment divided by h."""
        return self.mass() / self.domain.h

    def total(self) -> np.ndarray:
        """Total mass of each species over the domain, (n_species, T) (or (R, n_species, T))."""
        return self.mass().sum(axis=-2)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"time": self.time}
        for name in ("ssa", "pde", "balance"):
            arr = getattr(self, name)
            if arr is not None:
                arrays[name] = arr
        info = {"domain": self.domain.to_dict(), "species": self.species, "mode": self.mode,
                "kind": self.kind, "meta": _json_safe(self.meta)}
        np.savez_compressed(path, info=np.array(json.dumps(info)), **arrays)
        return path


def load(path: str | Path) -> Results:
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data["info"]))
        get = lambda k: data[k] if k in data.files else None  # noqa: E731
        return Results(time=data["time"], ssa=get("ssa"), pde=get("pde"),
                       domain=Domain(**info["domain"]), species=info["species"],
                       mode=info["mode"], kind=info["kind"], balance=get("balance"),
                       meta=info["meta"])


class ResultsIO:
    """Same call shape as srcm's ResultsIO, so run scripts work with both."""

    @staticmethod
    def save(results: Results, path: str | Path, meta: Optional[dict] = None) -> Path:
        if meta is not None:
            results = Results(**{**results.__dict__, "meta": meta})
        return results.save(path)

    @staticmethod
    def load(path: str | Path) -> Tuple[Results, Dict[str, Any]]:
        res = load(path)
        return res, res.meta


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
