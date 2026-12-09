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
    nearest_frame,
    style_axis,
    threshold_lines,
    thresholds_of,
)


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
    domain, n = hybrid.domain, hybrid.n_species
    h = domain.h
    left_edges = np.arange(domain.K) * h               # bars start at each compartment's left edge
    total_density = hybrid.coarse_mass() / h

    fig, axes = plt.subplots(1, n, figsize=(7.0 * n, 4.5), squeeze=False)
    axes = axes[0]
    if title:
        fig.suptitle(title, fontsize=13)

    # Draw the first frame; keep each species' bars and lines (its "panel") to update later.
    panels = []
    for s, name in enumerate(hybrid.species):
        ax, colours = axes[s], SPECIES_COLOURS[s % 4]
        thresholds = thresholds_of(meta, name)
        heights = [total_density[s].max(), hybrid.pde[s].max()]
        heights += [theta / h for theta in thresholds]
        if ssa is not None:
            heights.append(ssa.ssa[s].max() / h)
        if pde is not None:
            heights.append(pde.pde[s].max())
        y_max = 1.08 * max(heights)

        panel = {}
        panel["particles"] = ax.bar(left_edges, hybrid.ssa[s, :, 0] / h, width=h, align="edge",
                                    color=colours["hs"], alpha=0.65, edgecolor="none",
                                    zorder=2, label="Hybrid: SSA regime")
        if ssa is not None:
            panel["ssa"] = ax.bar(left_edges, ssa.ssa[s, :, 0] / h, width=h, align="edge",
                                  color=colours["ps"], alpha=0.45, edgecolor="none", zorder=2,
                                  label="Pure SSA")
        panel["total"] = ax.bar(left_edges, total_density[s, :, 0], width=h, align="edge",
                                facecolor="none", edgecolor=OUTLINE, linewidth=1.1, zorder=4,
                                label="Hybrid total")
        # ax.plot returns a list of lines; there is one
        panel["pde"] = ax.plot(domain.x_cells, hybrid.pde[s, :, 0], color=colours["pde"],
                               lw=1.8, ls="--", zorder=3, label="Hybrid: PDE regime")[0]
        if pde is not None:
            panel["pure_pde"] = ax.plot(pde.domain.x_cells, pde.pde[s, :, 0],
                                        color=colours["pde"], lw=1.8, zorder=3,
                                        label="Pure PDE")[0]
        threshold_lines(ax, h, thresholds)
        ax.set_title(f"Species {name}")
        ax.set_xlabel("$x$")
        ax.set_ylabel("Density")
        ax.legend(**LEGEND_STYLE)
        style_axis(ax, domain.L, y_max or 1.0)
        panel["clock"] = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top", ha="left",
                                 fontsize=10.5, bbox=TIME_BOX, zorder=6)
        panels.append(panel)
    fig.tight_layout()

    def draw(frame: int):
        """Move every bar and line to recorded time number `frame`."""
        t = hybrid.time[frame]
        for s, panel in enumerate(panels):
            for bar, height in zip(panel["particles"], hybrid.ssa[s, :, frame] / h):
                bar.set_height(height)
            for bar, height in zip(panel["total"], total_density[s, :, frame]):
                bar.set_height(height)
            if ssa is not None:
                ssa_frame = nearest_frame(ssa, t)
                for bar, height in zip(panel["ssa"], ssa.ssa[s, :, ssa_frame] / h):
                    bar.set_height(height)
            panel["pde"].set_ydata(hybrid.pde[s, :, frame])
            if pde is not None:
                panel["pure_pde"].set_ydata(pde.pde[s, :, nearest_frame(pde, t)])
            panel["clock"].set_text(f"$t = {t:.3g}$")
        return []

    frames = range(0, len(hybrid.time), max(1, int(step)))
    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    if path.suffix == ".mp4":
        # the H.264 encoder needs an even width and height; pad the frame by a pixel if not
        writer = FFMpegWriter(fps=fps, bitrate=2400,
                              extra_args=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
    else:
        writer = PillowWriter(fps=fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=writer, dpi=dpi)
    plt.close(fig)
    return path
