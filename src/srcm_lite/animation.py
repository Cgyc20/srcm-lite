"""Animate a run: hybrid vs pure SSA vs pure PDE, one panel per species.

    from srcm_lite.animation import animate
    animate(hybrid, "fkpp.mp4", ssa=ssa, pde=pde, meta=meta)

Same journal style as the paper figures (srcm_lite.plotting): serif type, inward
ticks, framed legend, labelled thresholds, a boxed time stamp, fixed axes. Writes
.mp4 (needs ffmpeg) or .gif (always works, uses Pillow).
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

from .plotting import (
    LEGEND_STYLE,
    OUTLINE,
    PAPER_STYLE,
    SPECIES_COLOURS,
    TIME_BOX,
    style_axis,
    threshold_lines,
    thresholds_of,
)


def _nearest(res, t: float) -> int:
    return int(np.argmin(np.abs(res.time - t)))


def animate(hybrid, path: str | Path, ssa=None, pde=None, fps: int = 20, step: int = 1,
            dpi: int = 150, title: Optional[str] = None, meta: Optional[dict] = None) -> Path:
    """Save an animation of `hybrid` (a single run or an ensemble mean) to `path`,
    optionally with the pure SSA and pure PDE alongside. `step` keeps every step-th
    recorded time; meta (the hybrid's) draws the thresholds. Returns the path written."""
    path = Path(path)
    if path.suffix not in (".mp4", ".gif"):
        raise ValueError("path must end in .mp4 or .gif")
    if path.suffix == ".mp4" and shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed: save as .gif instead, or install ffmpeg")
    plt.rcParams.update(PAPER_STYLE)
    d, n = hybrid.domain, hybrid.n_species
    xs = np.arange(d.K) * d.h
    total = hybrid.coarse_mass() / d.h

    fig, axes = plt.subplots(1, n, figsize=(7.0 * n, 4.5), squeeze=False)
    axes = axes[0]
    if title:
        fig.suptitle(title, fontsize=13)

    panels = []
    for s, name in enumerate(hybrid.species):
        ax, c = axes[s], SPECIES_COLOURS[s % 4]
        thresholds = [th / d.h for th in thresholds_of(meta, name)]
        y_max = 1.08 * max(total[s].max(), hybrid.pde[s].max(), *thresholds,
                           ssa.ssa[s].max() / d.h if ssa is not None else 0.0,
                           pde.pde[s].max() if pde is not None else 0.0)
        p = {}
        p["particles"] = ax.bar(xs, hybrid.ssa[s, :, 0] / d.h, width=d.h, align="edge",
                                color=c["hs"], alpha=0.65, edgecolor="none", zorder=2,
                                label="Hybrid: SSA regime")
        if ssa is not None:
            p["ssa"] = ax.bar(xs, ssa.ssa[s, :, 0] / d.h, width=d.h, align="edge", color=c["ps"],
                              alpha=0.45, edgecolor="none", zorder=2, label="Pure SSA")
        p["total"] = ax.bar(xs, total[s, :, 0], width=d.h, align="edge", facecolor="none",
                            edgecolor=OUTLINE, linewidth=1.1, zorder=4, label="Hybrid total")
        (p["pde"],) = ax.plot(d.x_cells, hybrid.pde[s, :, 0], color=c["pde"], lw=1.8, ls="--",
                              zorder=3, label="Hybrid: PDE regime")
        if pde is not None:
            (p["pure_pde"],) = ax.plot(pde.domain.x_cells, pde.pde[s, :, 0], color=c["pde"],
                                       lw=1.8, zorder=3, label="Pure PDE")
        threshold_lines(ax, d.h, thresholds_of(meta, name))
        ax.set_title(f"Species {name}")
        ax.set_xlabel("$x$")
        ax.set_ylabel("Density")
        ax.legend(**LEGEND_STYLE)
        style_axis(ax, d.L, y_max or 1.0)
        p["clock"] = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top", ha="left",
                             fontsize=10.5, bbox=TIME_BOX, zorder=6)
        panels.append(p)
    fig.tight_layout()

    def draw(i: int):
        t = hybrid.time[i]
        for s, p in enumerate(panels):
            for bar, h in zip(p["particles"], hybrid.ssa[s, :, i] / d.h):
                bar.set_height(h)
            for bar, h in zip(p["total"], total[s, :, i]):
                bar.set_height(h)
            if ssa is not None:
                for bar, h in zip(p["ssa"], ssa.ssa[s, :, _nearest(ssa, t)] / d.h):
                    bar.set_height(h)
            p["pde"].set_ydata(hybrid.pde[s, :, i])
            if pde is not None:
                p["pure_pde"].set_ydata(pde.pde[s, :, _nearest(pde, t)])
            p["clock"].set_text(f"$t = {t:.3g}$")
        return []

    frames = range(0, len(hybrid.time), max(1, int(step)))
    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    writer = FFMpegWriter(fps=fps, bitrate=2400) if path.suffix == ".mp4" else PillowWriter(fps=fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=writer, dpi=dpi)
    plt.close(fig)
    return path
