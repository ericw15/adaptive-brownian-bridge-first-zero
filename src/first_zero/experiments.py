"""Experiment drivers shared by the figure scripts."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

from .algorithm import first_hit
from .config import A, B_END, T


def run_grid(eps_grid, delta_grid, n_paths, seed, a=A, b=B_END, T=T, alpha=0.0, beta=0.0):
    """Run the adaptive search n_paths times for every (eps, delta) pair.

    One generator is seeded with `seed` and used for the whole grid, in the order
    eps (outer), delta, path (inner). This is the order used for the report, so the
    same seed reproduces its numbers.

    Returns a dict of arrays of shape (len(eps_grid), len(delta_grid), n_paths):
    n_samples, n_rejected, p_s and t_hat.
    """
    rng = np.random.default_rng(seed)
    shape = (len(eps_grid), len(delta_grid), n_paths)
    out = dict(n_samples=np.zeros(shape, dtype=np.int64),
               n_rejected=np.zeros(shape, dtype=np.int64),
               p_s=np.zeros(shape),
               t_hat=np.zeros(shape))
    for i, eps in enumerate(eps_grid):
        for j, delta in enumerate(delta_grid):
            for k in range(n_paths):
                r = first_hit(a, b, T, eps, delta, rng, alpha=alpha, beta=beta)
                out["n_samples"][i, j, k] = r.n_samples
                out["n_rejected"][i, j, k] = r.n_rejected
                out["p_s"][i, j, k] = r.p_s
                out["t_hat"][i, j, k] = r.t_hat
    return out


def _run_grid_kwargs(kwargs):
    return run_grid(**kwargs)


def run_grids(jobs, workers=None):
    """Run several run_grid jobs (a list of keyword dicts) in parallel processes.

    Each job has its own seed, so the result does not depend on the number of workers.
    """
    if workers is None:
        workers = min(len(jobs), os.cpu_count() or 1)
    if workers <= 1:
        return [run_grid(**job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run_grid_kwargs, jobs))


def collapse_axis(eps_grid, delta_grid):
    """x = ln(1/eps) ln(1/delta) for every (eps, delta) pair, flattened in grid order."""
    return np.outer(np.log(1 / np.asarray(eps_grid)), np.log(1 / np.asarray(delta_grid))).ravel()


def linear_fit(x, y):
    """Least squares line y ~ intercept + slope x and its R^2.

    Uses numpy.polynomial.Polynomial.fit, which rescales x to [-1, 1] before solving
    the least squares problem, so the fit is well conditioned.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    intercept, slope = Polynomial.fit(x, y, 1).convert().coef
    residual = y - (intercept + slope * x)
    r_squared = 1 - np.sum(residual ** 2) / np.sum((y - y.mean()) ** 2)
    return intercept, slope, r_squared


def cached(path, compute, rerun=False):
    """Load a dict of arrays from an .npz file, or compute it, save it and return it."""
    path = Path(path)
    if path.exists() and not rerun:
        with np.load(path) as data:
            return {key: data[key] for key in data.files}
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)
    return result
