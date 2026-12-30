"""Paths and cached data shared by the figure scripts."""

import argparse
from pathlib import Path

import numpy as np

from first_zero import config
from first_zero.experiments import cached, run_grids

REPO = Path(__file__).resolve().parents[1]
FIGURES = REPO / "figures"
RESULTS = REPO / "results"


def scaling_data(rerun=False, workers=None):
    """Samples N for every seed, (eps, delta) pair and path of Table 1 (Figs. 1 and 2).

    Arrays have shape (seed, eps, delta, path). Cached in results/scaling.npz.
    """
    def compute():
        jobs = [dict(eps_grid=config.EPS_GRID, delta_grid=config.DELTA_GRID,
                     n_paths=config.PATHS_SCALING, seed=seed) for seed in config.SEEDS]
        runs = run_grids(jobs, workers=workers)
        out = {key: np.stack([run[key] for run in runs]) for key in runs[0]}
        out["seeds"] = np.array(config.SEEDS)
        return out

    return cached(RESULTS / "scaling.npz", compute, rerun=rerun)


def parse_args(description):
    """Command line options shared by every figure script."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--rerun", action="store_true",
                        help="recompute the simulations instead of loading results/*.npz")
    parser.add_argument("--workers", type=int, default=None,
                        help="number of processes for the simulations (default: number of CPUs)")
    return parser.parse_args()
