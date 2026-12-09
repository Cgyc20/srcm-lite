"""Comparing runs: front position and wave speed, the histogram distance error, and
srcm's load_results / compute_hde_curves for saved runs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from .domain import Domain
from .results import PDEResults, ResultsIO, SimulationResults, coarsen_pde


def front_position(field: np.ndarray, level: float, x: np.ndarray) -> np.ndarray:
    """Right-most point where field (K, T) crosses `level`, at each time, interpolated
    linearly between the last cell above and the next. NaN where nothing reaches it."""
    K, T = field.shape
    pos = np.full(T, np.nan)
    for t in range(T):
        above = np.where(field[:, t] >= level)[0]
        if above.size:
            k = above[-1]
            if k + 1 < K and field[k, t] != field[k + 1, t]:
                f0, f1 = field[k, t], field[k + 1, t]
                pos[t] = x[k] + (f0 - level) / (f0 - f1) * (x[k + 1] - x[k])
            else:
                pos[t] = x[k]
    return pos


def fit_wavespeed(pos: np.ndarray, time: np.ndarray, L: float, lo: float = 0.2, hi: float = 0.8) -> float:
    """Slope of a straight-line fit to the front position while it is between lo*L and
    hi*L (away from the start and the far wall). NaN with fewer than two points."""
    inside = (pos > lo * L) & (pos < hi * L)
    if inside.sum() < 2:
        return float("nan")
    return float(np.polyfit(time[inside], pos[inside], 1)[0])


def normalise(mass: np.ndarray) -> np.ndarray:
    """Turn (n_species, K, T) masses into a histogram over the K compartments at each time."""
    total = mass.sum(axis=1, keepdims=True)
    return mass / np.where(total == 0, 1.0, total)


def hde(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Histogram distance error between two (n_species, K, T) masses: half the L1
    distance of the normalised histograms, (n_species, T)."""
    return 0.5 * np.abs(normalise(p) - normalise(q)).sum(axis=1)


# ----------------------------------------------------------------------
# srcm's analysis entry points (srcm.analysis.tools), for the files ResultsIO writes
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class ResultHandle:
    """A loaded result as srcm's analysis tools see it: ssa (n_species, K, T) or None,
    pde (n_species, n_pde, T) or None, and mode "hybrid", "ssa" or "pde"."""
    time: np.ndarray
    ssa: Optional[np.ndarray]
    pde: Optional[np.ndarray]
    domain: Domain
    species: List[str]
    mode: str
    kind: str = "single"
    npz_path: Optional[Path] = None
    meta: Optional[Dict[str, Any]] = None

    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def K(self) -> int:
        return self.domain.K

    @property
    def n_steps(self) -> int:
        return int(self.time.shape[0])

    def coarse_mass(self) -> np.ndarray:
        """Particles + continuous mass per compartment, (n_species, K, T)."""
        d = self.domain
        if self.pde is None:
            return np.asarray(self.ssa, dtype=float)
        Y = coarsen_pde(self.pde, d.K, d.P, d.dx)
        return Y if self.ssa is None else np.asarray(self.ssa, dtype=float) + Y


def load_results(path: Union[str, Path, ResultHandle]) -> ResultHandle:
    """Load a .npz written by ResultsIO (srcm-lite or srcm). Single runs, means and pure
    PDE runs only, as in srcm; trajectories and final-only files raise."""
    if isinstance(path, ResultHandle):
        return path
    res, meta = ResultsIO.load(path)
    if isinstance(res, PDEResults):
        return ResultHandle(np.asarray(res.time), None, np.asarray(res.pde), res.domain,
                            list(res.species), "pde", "single", Path(path), meta)
    if not isinstance(res, SimulationResults):
        raise NotImplementedError(
            f"{type(res).__name__} files are not supported by the analysis tools (as in srcm): "
            "use output='mean', or read the arrays with ResultsIO.load().")
    pde = res.pde
    if pde is not None and pde.size > 0 and not np.any(pde):
        pde = None                       # a pure SSA run is saved with a zero PDE
    mode = "hybrid" if pde is not None else "ssa"
    return ResultHandle(np.asarray(res.time), np.asarray(res.ssa), pde, res.domain,
                        list(res.species), mode, res.kind, Path(path), meta)


def _mass_on_grid(h: ResultHandle, K: int) -> np.ndarray:
    """Mass per compartment on K compartments. A pure PDE run on a finer grid (K*m cells)
    is summed down to K compartments."""
    if h.K == K:
        return h.coarse_mass()
    if h.mode == "pde" and h.pde.shape[1] % K == 0:
        return coarsen_pde(h.pde, K, h.pde.shape[1] // K, h.domain.dx)
    raise ValueError(f"result grid (K={h.K}, mode={h.mode}) does not match K={K}")


def compute_hde_curves(srcm, ssa, ssa2, pde) -> Dict[str, Any]:
    """srcm's three HDE curves against the SSA `ssa`, per species and time (as lists):
    floor = second SSA vs SSA, pde = PDE vs SSA, srcm = hybrid vs SSA. Each argument is
    a .npz path or a ResultHandle; everything is put on the SSA's compartments."""
    h = {name: load_results(x) for name, x in
         (("srcm", srcm), ("ssa", ssa), ("ssa2", ssa2), ("pde", pde))}
    K = h["ssa"].K
    for name in ("srcm", "ssa2"):
        if h[name].K != K:
            raise ValueError(f"{name} (K={h[name].K}) is not on the SSA's grid (K={K})")
    if len({x.n_species for x in h.values()}) != 1:
        raise ValueError("all four results must have the same species")
    mass = {name: _mass_on_grid(x, K) for name, x in h.items()}
    T = min(m.shape[-1] for m in mass.values())
    n = {name: normalise(m[..., :T]) for name, m in mass.items()}

    def dist(p, q):  # srcm's hde of two normalised histograms
        return 0.5 * np.abs(p - q).sum(axis=1)

    return {
        "floor": dist(n["ssa2"], n["ssa"]).tolist(),
        "pde": dist(n["pde"], n["ssa"]).tolist(),
        "srcm": dist(n["srcm"], n["ssa"]).tolist(),
        "species": h["ssa"].species,
        "time": h["ssa"].time[:T].tolist(),
    }
