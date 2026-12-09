"""Comparing runs: front position and wave speed, the histogram distance error, and
srcm's load_results / compute_hde_curves for saved runs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from .domain import Domain
from .results import PDEResults, ResultsIO, SimulationResults, coarsen_pde, combined_mass


def front_position(field: np.ndarray, level: float, x: np.ndarray) -> np.ndarray:
    """Right-most point where field (K, T) crosses `level`, at each time, interpolated
    linearly between the last cell above and the next. NaN where nothing reaches it."""
    K, T = field.shape
    position = np.full(T, np.nan)
    for t in range(T):
        last_above = -1                          # the right-most cell with field >= level
        for k in range(K):
            if field[k, t] >= level:
                last_above = k
        if last_above < 0:
            continue
        k = last_above
        if k + 1 < K and field[k, t] != field[k + 1, t]:
            f0, f1 = field[k, t], field[k + 1, t]
            position[t] = x[k] + (f0 - level) / (f0 - f1) * (x[k + 1] - x[k])
        else:
            position[t] = x[k]
    return position


def fit_wavespeed(position: np.ndarray, time: np.ndarray, L: float, lo: float = 0.2,
                  hi: float = 0.8) -> float:
    """Slope of a straight-line fit to the front position while it is between lo*L and
    hi*L (away from the start and the far wall). NaN with fewer than two points."""
    fit_times, fit_positions = [], []
    for t, x in zip(time, position):
        if lo * L < x < hi * L:
            fit_times.append(t)
            fit_positions.append(x)
    if len(fit_times) < 2:
        return float("nan")
    slope, intercept = np.polyfit(fit_times, fit_positions, 1)
    return float(slope)


def normalise(mass: np.ndarray) -> np.ndarray:
    """Turn (n_species, K, T) masses into a histogram over the K compartments at each time:
    each compartment's share of the total (a total of 0 is left as 0)."""
    n_species, K, T = mass.shape
    total = np.zeros((n_species, T))
    for k in range(K):
        total += mass[:, k, :]
    total[total == 0] = 1.0                      # nothing there: avoid 0/0
    shares = np.zeros((n_species, K, T))
    for k in range(K):
        shares[:, k, :] = mass[:, k, :] / total
    return shares


def histogram_distance(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Half the L1 distance between two (n_species, K, T) histograms, (n_species, T)."""
    n_species, K, T = p.shape
    distance = np.zeros((n_species, T))
    for k in range(K):
        distance += np.abs(p[:, k, :] - q[:, k, :])
    return 0.5 * distance


def hde(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Histogram distance error between two (n_species, K, T) masses: half the L1
    distance of the normalised histograms, (n_species, T)."""
    return histogram_distance(normalise(p), normalise(q))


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
        return combined_mass(self.ssa, self.pde, self.domain)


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
        pde = None                       # a pure SSA run is saved with an all-zero PDE
    if pde is None:
        mode = "ssa"
    else:
        mode = "hybrid"
    return ResultHandle(np.asarray(res.time), np.asarray(res.ssa), pde, res.domain,
                        list(res.species), mode, res.kind, Path(path), meta)


def _mass_on_grid(handle: ResultHandle, K: int) -> np.ndarray:
    """Mass per compartment on K compartments. A pure PDE run on a finer grid (K*m cells)
    is summed down to K compartments of m cells."""
    if handle.K == K:
        return handle.coarse_mass()
    n_cells = handle.pde.shape[1] if handle.pde is not None else 0
    if handle.mode == "pde" and n_cells % K == 0:
        return coarsen_pde(handle.pde, K, n_cells // K, handle.domain.dx)
    raise ValueError(f"result grid (K={handle.K}, mode={handle.mode}) does not match K={K}")


def compute_hde_curves(srcm, ssa, ssa2, pde) -> Dict[str, Any]:
    """srcm's three HDE curves against the SSA `ssa`, per species and time (as lists):
    floor = a second SSA ensemble vs the SSA (the noise floor), pde = PDE vs SSA,
    srcm = hybrid vs SSA. Each argument is a .npz path or a ResultHandle. Everything is
    put on the SSA's compartments and cut to the shortest run."""
    handles = {"srcm": load_results(srcm), "ssa": load_results(ssa),
               "ssa2": load_results(ssa2), "pde": load_results(pde)}
    K = handles["ssa"].K
    n_species = handles["ssa"].n_species
    for name, handle in handles.items():
        if name != "pde" and handle.K != K:
            raise ValueError(f"{name} (K={handle.K}) is not on the SSA's grid (K={K})")
        if handle.n_species != n_species:
            raise ValueError("all four results must have the same species")

    mass = {name: _mass_on_grid(handle, K) for name, handle in handles.items()}
    T = min(m.shape[-1] for m in mass.values())
    histogram = {name: normalise(m[:, :, :T]) for name, m in mass.items()}
    reference = histogram["ssa"]
    return {
        "floor": histogram_distance(histogram["ssa2"], reference).tolist(),
        "pde": histogram_distance(histogram["pde"], reference).tolist(),
        "srcm": histogram_distance(histogram["srcm"], reference).tolist(),
        "species": handles["ssa"].species,
        "time": handles["ssa"].time[:T].tolist(),
    }
