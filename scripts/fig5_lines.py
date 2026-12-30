"""Fig. 5: samples N needed to find the first intersection with a line g(t) = beta t,
on the collapse axis x = ln(1/eps) ln(1/delta), one curve per slope beta.
beta = 0 is the zero level. Same (eps, delta) grid as Table 1, seed 0."""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, RESULTS, parse_args
from first_zero import config
from first_zero.experiments import cached, collapse_axis, linear_fit, run_grids
from first_zero.plotting import save, use_style


def slope_colors(betas):
    """Blue for lines moving toward the path (beta < 0), red for lines moving away, black for beta = 0."""
    neg = [b for b in betas if b < 0]
    pos = [b for b in betas if b > 0]
    colors = []
    for b in betas:
        if b < 0:
            colors.append(plt.cm.coolwarm(0.30 * neg.index(b) / max(len(neg) - 1, 1)))
        elif b > 0:
            colors.append(plt.cm.coolwarm(0.75 + 0.25 * pos.index(b) / max(len(pos) - 1, 1)))
        else:
            colors.append("k")
    return colors


def main(rerun=False, workers=None):
    use_style()

    def compute():
        jobs = [dict(eps_grid=config.EPS_GRID, delta_grid=config.DELTA_GRID, n_paths=config.PATHS_LINES,
                     seed=config.SEED_LINES, alpha=config.ALPHA, beta=beta) for beta in config.BETAS]
        runs = run_grids(jobs, workers=workers)
        return dict(n_samples=np.stack([run["n_samples"] for run in runs]),
                    found=np.stack([np.isfinite(run["t_hat"]) for run in runs]),
                    betas=np.array(config.BETAS))

    data = cached(RESULTS / "lines.npz", compute, rerun=rerun)
    betas = [float(b) for b in data["betas"]]
    median = np.median(data["n_samples"], axis=-1)        # (beta, eps, delta)
    x = collapse_axis(config.EPS_GRID, config.DELTA_GRID)
    x_line = np.linspace(0, 1.05 * x.max(), 100)

    fig, ax = plt.subplots(figsize=(13, 6))
    fits = {}
    for k, (beta, color) in enumerate(zip(betas, slope_colors(betas))):
        y = median[k].ravel()
        intercept, slope, r_squared = linear_fit(x, y)
        fits[beta] = dict(slope=slope, intercept=intercept, r_squared=r_squared)
        name = "zero boundary" if beta == 0 else rf"line, $\beta={beta:g}$"
        ax.plot(x, y, "o", ms=5, color=color, alpha=0.85,
                label=rf"{name}: slope {slope:.2f}, $R^2={r_squared:.3f}$")
        ax.plot(x_line, intercept + slope * x_line, "--", lw=1.2, color=color)
    ax.set_xlabel(r"$x = \ln(1/\varepsilon)\,\ln(1/\delta)$")
    ax.set_ylabel("samples $N$ (median over paths)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

    path = save(fig, FIGURES, "fig5_lines")
    print(f"Fig. 5 -> {path}")
    for beta, f in fits.items():
        print(f"    beta = {beta:+.2f}: slope {f['slope']:.3f}, R^2 = {f['r_squared']:.3f}")
    n_missing = int((~data["found"].astype(bool)).sum())
    if n_missing:
        print(f"    {n_missing} runs reached T without a crossing")
    return dict(fits={str(b): f for b, f in fits.items()}, runs_without_crossing=n_missing)


if __name__ == "__main__":
    args = parse_args(__doc__)
    main(rerun=args.rerun, workers=args.workers)
