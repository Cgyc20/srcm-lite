"""Paper-style figures: hybrid vs pure SSA vs pure PDE.

Every function takes Results objects (single runs or ensemble means) and returns
a matplotlib Figure; save it with fig.savefig("name.pdf").
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .analysis import fit_wavespeed, front_position, hde
from .results import Results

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


def threshold_lines(ax, res: Results, species: str):
    """The conversion thresholds Theta_cd, Theta_dc as horizontal lines (in density)."""
    lines = []
    for i, th in enumerate(sorted(res.meta.get("thresholds", {}).get(species, []))):
        name = ["cd", "dc"][i % 2]
        lines.append(ax.axhline(th / res.domain.h, color=THRESHOLD_COLOUR, ls=[":", "--"][i % 2],
                                lw=1.2, zorder=1, label=rf"$\Theta_{{{name}}}$ = {th:g} particles"))
    return lines


def _frame(res: Results, t: float) -> int:
    return int(np.argmin(np.abs(res.time - t)))


def plot_snapshots(hybrid: Results, times: Sequence[float], ssa: Optional[Results] = None,
                   pde: Optional[Results] = None, show_thresholds: bool = True):
    """One row per species, one column per time. Bars: hybrid particles (dark), pure SSA
    (light); outline: hybrid total; dashed line: hybrid PDE; solid line: pure PDE.
    All as densities (per unit length)."""
    plt.rcParams.update(PAPER_STYLE)
    d = hybrid.domain
    xs = np.arange(d.K) * d.h
    n = hybrid.n_species
    total = hybrid.density()
    fig, axes = plt.subplots(n, len(times), figsize=(4.4 * len(times), 3.8 * n),
                             sharey="row", squeeze=False)
    for s, name in enumerate(hybrid.species):
        c = SPECIES_COLOURS[s % 4]
        y_max = 1.08 * max(total[s].max(), hybrid.pde[s].max(),
                           ssa.ssa[s].max() / d.h if ssa is not None else 0.0,
                           pde.pde[s].max() if pde is not None else 0.0)
        for col, t in enumerate(times):
            ax, i = axes[s][col], _frame(hybrid, t)
            if ssa is not None:
                ax.bar(xs, ssa.ssa[s, :, _frame(ssa, t)] / d.h, width=d.h, align="edge",
                       color=c["ps"], alpha=0.45, edgecolor="none", zorder=2, label="Pure SSA")
            ax.bar(xs, hybrid.ssa[s, :, i] / d.h, width=d.h, align="edge", color=c["hs"],
                   alpha=0.65, edgecolor="none", zorder=2, label="Hybrid: SSA regime")
            ax.bar(xs, total[s, :, i], width=d.h, align="edge", facecolor="none",
                   edgecolor=OUTLINE, linewidth=1.1, zorder=4, label="Hybrid total")
            ax.plot(d.x_cells, hybrid.pde[s, :, i], color=c["pde"], ls="--", zorder=3,
                    label="Hybrid: PDE regime")
            if pde is not None:
                ax.plot(pde.domain.x_cells, pde.pde[s, :, _frame(pde, t)], color=c["pde"],
                        zorder=3, label="Pure PDE")
            if show_thresholds:
                threshold_lines(ax, hybrid, name)
            ax.text(0.03, 0.96, f"$t = {hybrid.time[i]:.3g}$", transform=ax.transAxes, va="top",
                    fontsize=10.5, bbox=TIME_BOX, zorder=6)
            style_axis(ax, d.L, y_max or 1.0)
            if s == n - 1:
                ax.set_xlabel("$x$")
            if col == 0:
                ax.set_ylabel(f"Density of {name}")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    return fig


def plot_total_mass(runs: Dict[str, Results]):
    """Total mass of each species over time, one line per run."""
    plt.rcParams.update(PAPER_STYLE)
    first = next(iter(runs.values()))
    fig, axes = plt.subplots(1, first.n_species, figsize=(5 * first.n_species, 3.8), squeeze=False)
    for label, res in runs.items():
        for s, name in enumerate(res.species):
            axes[0][s].plot(res.time, res.total()[s], label=label)
            axes[0][s].set_title(name)
            axes[0][s].set_xlabel("$t$")
    axes[0][0].set_ylabel("total mass")
    axes[0][0].legend()
    fig.tight_layout()
    return fig


def plot_wavespeed(runs: Dict[str, Results], level: float, c_star: Optional[float] = None,
                   species: int = 0):
    """Front position over time for each run (total density crossing `level`), with
    the fitted speed in the legend and, if given, the line x = c* t."""
    plt.rcParams.update(PAPER_STYLE)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    L = None
    for label, res in runs.items():
        L = res.domain.L
        pos = front_position(res.density()[species], level, res.domain.x_compartments)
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


def plot_hde(hybrid: Results, ssa: Results, ssa_2: Results, pde: Results):
    """The three HDE curves against the SSA, per species: SSA vs a second SSA
    ensemble (the noise floor), PDE vs SSA, hybrid vs SSA."""
    plt.rcParams.update(PAPER_STYLE)
    ref = ssa.mass()
    curves = {"SSA vs SSA (floor)": hde(ssa_2.mass(), ref), "PDE vs SSA": hde(pde.mass(), ref),
              "hybrid vs SSA": hde(hybrid.mass(), ref)}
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
