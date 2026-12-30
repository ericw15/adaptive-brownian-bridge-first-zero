"""Fig. 2: the scaling experiment repeated with five seeds.
(a) median N per seed on the collapse axis. (b) mean and standard deviation over seeds of the
median N against 1/delta at eps = 1e-10."""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, parse_args, scaling_data
from first_zero import config
from first_zero.experiments import collapse_axis, linear_fit
from first_zero.plotting import power_of_ten, save, use_style


def main(rerun=False, workers=None):
    use_style()
    data = scaling_data(rerun=rerun, workers=workers)
    seeds = data["seeds"]
    median = np.median(data["n_samples"], axis=-1)        # (seed, eps, delta)
    eps = np.array(config.EPS_GRID)
    delta = np.array(config.DELTA_GRID)
    x = collapse_axis(eps, delta)

    fig, (ax_seeds, ax_delta) = plt.subplots(1, 2, figsize=(15, 5.4))

    # (a) every seed on the collapse axis, each with its own least squares line
    x_line = np.linspace(0, 1.05 * x.max(), 100)
    fits = {}
    for k, seed in enumerate(seeds):
        y = median[k].ravel()
        intercept, slope, r_squared = linear_fit(x, y)
        fits[int(seed)] = dict(slope=slope, intercept=intercept, r_squared=r_squared)
        ax_seeds.plot(x, y, "o", ms=4, color=f"C{k}", label=f"seed {seed}")
        ax_seeds.plot(x_line, intercept + slope * x_line, ":", lw=1.2, color=f"C{k}")
    ax_seeds.set_xlabel(r"$x = \ln(1/\varepsilon)\,\ln(1/\delta)$")
    ax_seeds.set_ylabel("samples $N$ (median over paths)")
    ax_seeds.legend(frameon=True)

    # (b) spread over seeds at one threshold
    i = config.EPS_GRID.index(config.EPS_SEED_PANEL)
    mean = median[:, i, :].mean(axis=0)
    sd = median[:, i, :].std(axis=0, ddof=1)
    ax_delta.fill_between(1 / delta, mean - sd, mean + sd, color="0.8")
    ax_delta.errorbar(1 / delta, mean, yerr=sd, fmt="o-", color="k", capsize=4,
                      label=rf"mean $\pm$ sd over seeds, $\varepsilon={power_of_ten(config.EPS_SEED_PANEL)}$")
    ax_delta.set_xscale("log")
    ax_delta.set_xlabel(r"$1/\delta$")
    ax_delta.set_ylabel("samples $N$ (median over paths)")
    ax_delta.legend(frameon=True, loc="upper left")

    fig.tight_layout()
    path = save(fig, FIGURES, "fig2_seeds")
    slopes = [f["slope"] for f in fits.values()]
    print(f"Fig. 2: slopes over seeds {min(slopes):.3f} to {max(slopes):.3f}, "
          f"largest sd of median N at eps = {config.EPS_SEED_PANEL:g}: {sd.max():.1f} -> {path}")
    return dict(fits=fits, sd_over_seeds=sd.tolist(), mean_over_seeds=mean.tolist())


if __name__ == "__main__":
    args = parse_args(__doc__)
    main(rerun=args.rerun, workers=args.workers)
