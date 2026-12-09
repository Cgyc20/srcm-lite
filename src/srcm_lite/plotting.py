"""Paper-style figures: hybrid vs pure SSA vs pure PDE.

Every function takes results from SRCMModel.run (single runs or ensemble means; a pure
PDE run may be a PDEResults) and returns a matplotlib Figure; save it with
fig.savefig("name.pdf"). Pass the run's meta to draw the conversion thresholds.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .analysis import fit_wavespeed, front_position, hde
from .model import threshold_pairs

PAPER_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}
# per species: hybrid particles, pure SSA, PDE lines
SPECIES_COLOURS = [
    {"hs": "navy", "ps": "lightskyblue", "pde": "tab:blue"},
    {"hs": "darkorange", "ps": "peachpuff", "pde": "tab:orange"},
    {"hs": "seagreen", "ps": "palegreen", "pde": "tab:green"},
    {"hs": "purple", "ps": "plum", "pde": "tab:purple"},
]
OUTLINE = "#111111"
THRESHOLD_COLOUR = "#e6194B"
TIME_BOX = dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="0.75", linewidth=0.6, alpha=0.85)
LEGEND_STYLE = dict(fontsize=8.5, framealpha=0.9, edgecolor="0.8", handlelength=1.6,
                    handletextpad=0.5, borderpad=0.4, labelspacing=0.35, loc="upper right")


def style_axis(ax, L: float, y_max: float) -> None:
    """Journal axis style: inward ticks on all sides, thin spines."""
    import matplotlib.ticker as ticker
    ax.set_xlim(0, L)
    ax.set_ylim(0, y_max)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
    ax.tick_params(direction="in", top=True, right=True, length=3.5, width=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def thresholds_of(meta: Optional[dict], species: str):
    """[Theta_cd, Theta_dc] of one species from a hybrid run's meta ([] if not known)."""
    if not meta or meta.get("conversion_threshold") is None:
        return []
    cd, dc = threshold_pairs(meta["conversion_threshold"], meta["species"])
    i = meta["species"].index(species)
    return [float(cd[i]), float(dc[i])]


def threshold_lines(ax, h: float, thresholds: Sequence[float]):
    """The conversion thresholds [Theta_cd, Theta_dc] (in particles per compartment) as
    horizontal lines at the matching densities: Theta_cd dotted, Theta_dc dashed."""
    if not thresholds:
        return []
    theta_cd, theta_dc = sorted(thresholds)
    return [
        ax.axhline(theta_cd / h, color=THRESHOLD_COLOUR, ls=":", lw=1.2, zorder=1,
                   label=rf"$\Theta_{{cd}}$ = {theta_cd:g} particles"),
        ax.axhline(theta_dc / h, color=THRESHOLD_COLOUR, ls="--", lw=1.2, zorder=1,
                   label=rf"$\Theta_{{dc}}$ = {theta_dc:g} particles"),
    ]


def nearest_frame(res: Any, t: float) -> int:
    """The index of the recorded time closest to t."""
    return int(np.argmin(np.abs(res.time - t)))


def plot_snapshots(hybrid, times: Sequence[float], ssa=None, pde=None,
                   meta: Optional[dict] = None):
    """One row per species, one column per time. Bars: hybrid particles (dark), pure SSA
    (light); outline: hybrid total; dashed line: hybrid PDE; solid line: pure PDE.
    All as densities (per unit length). meta: the hybrid's, to draw its thresholds."""
    plt.rcParams.update(PAPER_STYLE)
    domain = hybrid.domain
    h = domain.h
    left_edges = np.arange(domain.K) * h               # bars start at each compartment's left edge
    n = hybrid.n_species
    total_density = hybrid.coarse_mass() / h
    fig, axes = plt.subplots(n, len(times), figsize=(4.4 * len(times), 3.8 * n),
                             sharey="row", squeeze=False)
    for s, name in enumerate(hybrid.species):
        colours = SPECIES_COLOURS[s % 4]
        heights = [total_density[s].max(), hybrid.pde[s].max()]
        if ssa is not None:
            heights.append(ssa.ssa[s].max() / h)
        if pde is not None:
            heights.append(pde.pde[s].max())
        y_max = 1.08 * max(heights)
        for col, t in enumerate(times):
            ax = axes[s][col]
            frame = nearest_frame(hybrid, t)
            if ssa is not None:
                ax.bar(left_edges, ssa.ssa[s, :, nearest_frame(ssa, t)] / h, width=h,
                       align="edge", color=colours["ps"], alpha=0.45, edgecolor="none",
                       zorder=2, label="Pure SSA")
            ax.bar(left_edges, hybrid.ssa[s, :, frame] / h, width=h, align="edge",
                   color=colours["hs"], alpha=0.65, edgecolor="none", zorder=2,
                   label="Hybrid: SSA regime")
            ax.bar(left_edges, total_density[s, :, frame], width=h, align="edge",
                   facecolor="none", edgecolor=OUTLINE, linewidth=1.1, zorder=4,
                   label="Hybrid total")
            ax.plot(domain.x_cells, hybrid.pde[s, :, frame], color=colours["pde"], ls="--",
                    zorder=3, label="Hybrid: PDE regime")
            if pde is not None:
                ax.plot(pde.domain.x_cells, pde.pde[s, :, nearest_frame(pde, t)],
                        color=colours["pde"], zorder=3, label="Pure PDE")
            threshold_lines(ax, h, thresholds_of(meta, name))
            ax.text(0.03, 0.96, f"$t = {hybrid.time[frame]:.3g}$", transform=ax.transAxes,
                    va="top", fontsize=10.5, bbox=TIME_BOX, zorder=6)
            style_axis(ax, domain.L, y_max or 1.0)
            if s == n - 1:
                ax.set_xlabel("$x$")
            if col == 0:
                ax.set_ylabel(f"Density of {name}")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    return fig


def plot_total_mass(runs: Dict[str, Any]):
    """Total mass of each species over time, one line per run."""
    plt.rcParams.update(PAPER_STYLE)
    first = next(iter(runs.values()))
    fig, axes = plt.subplots(1, first.n_species, figsize=(5 * first.n_species, 3.8), squeeze=False)
    for label, res in runs.items():
        mass = res.coarse_mass()                        # (n_species, K, T)
        for s, name in enumerate(res.species):
            total = mass[s].sum(axis=0)                 # summed over the compartments: (T,)
            axes[0][s].plot(res.time, total, label=label)
            axes[0][s].set_title(name)
            axes[0][s].set_xlabel("$t$")
    axes[0][0].set_ylabel("total mass")
    axes[0][0].legend()
    fig.tight_layout()
    return fig


def plot_wavespeed(runs: Dict[str, Any], level: float, c_star: Optional[float] = None,
                   species: int = 0):
    """Front position over time for each run (total density crossing `level`), with
    the fitted speed in the legend and, if given, the line x = c* t."""
    plt.rcParams.update(PAPER_STYLE)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    L = None
    for label, res in runs.items():
        L = res.domain.L
        pos = front_position(res.coarse_mass()[species] / res.domain.h, level,
                             res.domain.x_compartments)
        c = fit_wavespeed(pos, res.time, L)
        ax.plot(res.time, pos, label=f"{label} ($c = {c:.3f}$)")
    if c_star is not None:
        ax.axline((0, 0), slope=c_star, ls=":", color="grey", label=f"$c^* = {c_star:.3f}$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("front position")
    ax.set_ylim(0, L)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_hde(hybrid, ssa, ssa_2, pde):
    """The three HDE curves against the SSA, per species: SSA vs a second SSA
    ensemble (the noise floor), PDE vs SSA, hybrid vs SSA."""
    plt.rcParams.update(PAPER_STYLE)
    ref = ssa.coarse_mass()
    curves = {"SSA vs SSA (floor)": hde(ssa_2.coarse_mass(), ref),
              "PDE vs SSA": hde(pde.coarse_mass(), ref),
              "hybrid vs SSA": hde(hybrid.coarse_mass(), ref)}
    fig, axes = plt.subplots(1, hybrid.n_species, figsize=(5.5 * hybrid.n_species, 4), squeeze=False)
    for s, name in enumerate(hybrid.species):
        for label, err in curves.items():
            axes[0][s].plot(ssa.time, err[s], ls="--" if label.startswith("hybrid") else "-", label=label)
        axes[0][s].set_title(name)
        axes[0][s].set_xlabel("$t$")
    axes[0][0].set_ylabel("HDE")
    axes[0][0].legend()
    fig.tight_layout()
    return fig
