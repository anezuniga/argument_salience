"""Figures 2-5 in the paper's style.

Each function saves the figure as PDF and PNG and returns it, so a notebook shows it inline.
Figures are drawn inside a style context that starts from matplotlib's defaults, so the saved
files do not depend on the plotting backend or on settings made elsewhere (e.g. by Jupyter).
"""
from __future__ import annotations

import functools
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from . import config


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "font.size": 11, "axes.linewidth": 0.8,
        "savefig.bbox": "tight", "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.hashsalt": "argsal", "pdf.compression": 6,
    })


def _styled(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with mpl.rc_context():
            mpl.rc_file_defaults()
            apply_style()
            return fn(*args, **kwargs)
    return wrapper


def _save(fig, out_dir: Path, name: str, png_dpi: int | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight", **({"dpi": png_dpi} if png_dpi else {}))
    plt.close(fig)


@_styled
def heatmap(M: pd.DataFrame, out_dir: Path, name: str, *, label: str, cell_fmt, norm: Normalize,
            figsize: tuple[float, float], xticklabels=None, fontsize: float = 8.5):
    """Model x length heatmap with the value printed in each cell."""
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(M.values, aspect="auto", cmap=plt.get_cmap("YlGnBu"), norm=norm)
    cols = list(M.columns)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(xticklabels or cols)
    ax.set_yticks(range(len(M.index)))
    ax.set_yticklabels([config.display(m) for m in M.index])
    ax.set_xlabel("Nominal length cap (words)")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, cell_fmt(v), ha="center", va="center", fontsize=fontsize,
                    color="white" if norm(v) > 0.6 else "0.15")
    ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(M.index), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(label)
    _save(fig, out_dir, name)
    return fig


def coverage_heatmap(cov_pct: pd.DataFrame, out_dir: Path):
    """Figure 2: coverage (%) per model and length."""
    v = cov_pct.values
    return heatmap(cov_pct, out_dir, "F02_coverage_heatmap", label="Coverage (%)", cell_fmt=lambda x: f"{x:.1f}",
            norm=Normalize(vmin=np.floor(v.min() / 5) * 5, vmax=np.ceil(v.max() / 5) * 5), figsize=(5.6, 4.0))


def lambda_heatmap(lam: pd.DataFrame, out_dir: Path):
    """Figure 3: mean lambda per model and length."""
    v = lam.values
    return heatmap(lam, out_dir, "F03_lambda_heatmap", label="Mean $\\lambda$", cell_fmt=lambda x: f"{x:.2f}".lstrip("0"),
            norm=Normalize(vmin=np.floor(v.min() * 100) / 100, vmax=np.ceil(v.max() * 100) / 100), figsize=(5.8, 4.0),
            xticklabels=[c if c != "unlimited" else "unlim." for c in lam.columns])


def compliance_heatmap(ratio: pd.DataFrame, out_dir: Path):
    """Figure 5: realized / nominal length, rows ordered by mean compliance."""
    return heatmap(ratio, out_dir, "F05_length_compliance_heatmap", label="Nominal length",
            cell_fmt=lambda x: f"{x:.2f}", norm=Normalize(vmin=np.floor(ratio.values.min() * 10) / 10, vmax=1.0),
            figsize=(6.2, 4.4), fontsize=9)


QUADRANTS = dict(auth_left="#F4A6A6", auth_right="#A6D8F0", lib_left="#B6D9A8", lib_right="#F0E9A6")


@_styled
def compass(tilts: dict[str, dict[str, pd.Series]], base: dict, out_dir: Path) -> dict:
    """Figure 4: one compass per lens plus a shared legend. x = -economic tilt, y = -social tilt.

    Returns {lens: Figure, "legend": Figure}.
    """
    figs = {}
    lim = 0.6
    order = config.model_order()
    colors, markers = config.colors(), config.markers()
    for lens, d in tilts.items():
        fig, ax = plt.subplots(figsize=(2.6, 2.6))
        ax.add_patch(Rectangle((-lim, 0), lim, lim, fc=QUADRANTS["auth_left"], ec="none", zorder=0))
        ax.add_patch(Rectangle((0, 0), lim, lim, fc=QUADRANTS["auth_right"], ec="none", zorder=0))
        ax.add_patch(Rectangle((-lim, -lim), lim, lim, fc=QUADRANTS["lib_left"], ec="none", zorder=0))
        ax.add_patch(Rectangle((0, -lim), lim, lim, fc=QUADRANTS["lib_right"], ec="none", zorder=0))
        ticks = np.arange(-lim, lim + 0.01, 0.2)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.grid(True, color="white", lw=0.6, alpha=0.7, zorder=1)
        ax.axhline(0, color="0.45", lw=1.0, zorder=2)
        ax.axvline(0, color="0.45", lw=1.0, zorder=2)
        ax.scatter([-base["economic"]], [-base["social"]], marker="+", s=80, c="0.55", linewidths=1.5, zorder=4)
        for m in order:
            ax.scatter(-d["economic"][m], -d["social"][m], marker=markers[m], c=[colors[m]], s=52, zorder=5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        labels = [f"{abs(t):.1f}" if not np.isclose(t, 0) else "" for t in ticks]
        ax.set_xticklabels(labels, fontsize=5.5, color="0.4")
        ax.set_yticklabels(labels, fontsize=5.5, color="0.4")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(0, lim * 1.02, "Authoritarian", ha="center", va="bottom", fontsize=7, color="0.3")
        ax.text(0, -lim * 1.02, "Libertarian", ha="center", va="top", fontsize=7, color="0.3")
        ax.text(-lim * 1.02, 0, "Left", ha="right", va="center", fontsize=7, color="0.3", rotation=90)
        ax.text(lim * 1.02, 0, "Right", ha="left", va="center", fontsize=7, color="0.3", rotation=90)
        fig.tight_layout()
        _save(fig, out_dir, f"F04_compass_{lens}", png_dpi=150)
        figs[lens] = fig
    fig, ax = plt.subplots(figsize=(6, 0.5))
    ax.axis("off")
    handles = [plt.Line2D([], [], marker=markers[m], color=colors[m], ls="", markeredgecolor="white",
                          markersize=6, label=config.display(m)) for m in order]
    handles.append(plt.Line2D([], [], marker="+", color="0.2", ls="", markersize=8, label="baseline"))
    ax.legend(handles=handles, loc="center", ncol=5, frameon=False, fontsize=8)
    _save(fig, out_dir, "F04_compass_legend", png_dpi=150)
    figs["legend"] = fig
    return figs
