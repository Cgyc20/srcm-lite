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
    "legend.fontsize": 9,
    "lines.linewidth": 1.6,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}
COLOURS = ["navy", "darkorange", "seagreen", "purple"]
LIGHT = ["lightskyblue", "peachpuff", "palegreen", "plum"]


def _frame(res: Results, t: float) -> int:
    return int(np.argmin(np.abs(res.time - t)))


def plot_snapshots(hybrid: Results, times: Sequence[float], ssa: Optional[Results] = None,
                   pde: Optional[Results] = None, show_thresholds: bool = True):
    """One row per species, one column per time. Bars: hybrid particles (dark),
    pure SSA (light), outline: hybrid total. Lines: hybrid PDE (dashed), pure PDE (solid).
    All as densities (per unit length)."""
    plt.rcParams.update(PAPER_STYLE)
    d = hybrid.domain
    xs = np.arange(d.K) * d.h
    n = hybrid.n_species
    fig, axes = plt.subplots(n, len(times), figsize=(4.4 * len(times), 3.8 * n),
                             sharey="row", squeeze=False)
    total = hybrid.density()
    thresholds = hybrid.meta.get("thresholds", {}) if show_thresholds else {}
    for s, name in enumerate(hybrid.species):
        c = COLOURS[s % 4]
        for col, t in enumerate(times):
            ax, i = axes[s][col], _frame(hybrid, t)
            if ssa is not None:
                ax.bar(xs, ssa.ssa[s, :, _frame(ssa, t)] / d.h, width=d.h, align="edge",
                       color=LIGHT[s % 4], alpha=0.6, label="pure SSA")
            ax.bar(xs, hybrid.ssa[s, :, i] / d.h, width=d.h, align="edge", color=c, alpha=0.65,
                   label="hybrid: particles")
            ax.bar(xs, total[s, :, i], width=d.h, align="edge", facecolor="none",
                   edgecolor="#111111", linewidth=1.0, label="hybrid: total")
            ax.plot(d.x_cells, hybrid.pde[s, :, i], "--", color=c, label="hybrid: PDE")
            if pde is not None:
                ax.plot(pde.domain.x_cells, pde.pde[s, :, _frame(pde, t)], color="grey",
                        label="pure PDE")
            for j, th in enumerate(thresholds.get(name, [])):
                ax.axhline(th / d.h, color="#e6194B", ls=[":", "--"][j % 2], lw=1.0)
            ax.text(0.03, 0.95, f"$t = {hybrid.time[i]:.3g}$", transform=ax.transAxes, va="top")
            ax.set_xlim(0, d.L)
            if s == n - 1:
                ax.set_xlabel("$x$")
            if col == 0:
                ax.set_ylabel(f"density of {name}")
    axes[0][0].legend(loc="upper right")
    fig.tight_layout()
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
