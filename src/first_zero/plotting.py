"""Shared figure style and small helpers."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STYLE = {
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 15,
    "legend.fontsize": 12,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "mathtext.fontset": "cm",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
}


def use_style():
    plt.rcParams.update(STYLE)


def power_of_ten(value):
    """LaTeX label 10^{k} for an exact power of ten."""
    return rf"10^{{{int(round(np.log10(value)))}}}"


def save(fig, figures_dir, name):
    """Save a figure as PNG and PDF in figures_dir and close it."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(figures_dir / f"{name}.{ext}")
    plt.close(fig)
    return figures_dir / f"{name}.png"
