"""Fig. 1: samples N needed to find the first zero, against delta, against eps, and on the
collapse axis x = ln(1/eps) ln(1/delta). Seed 0 of the scaling experiment (Table 1)."""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, parse_args, scaling_data
from first_zero import config
from first_zero.experiments import collapse_axis, linear_fit
from first_zero.plotting import power_of_ten, save, use_style


def main(rerun=False, workers=None):
    use_style()
    data = scaling_data(rerun=rerun, workers=workers)
    seed_index = 0
    N = data["n_samples"][seed_index]                     # (eps, delta, path)
    median = np.median(N, axis=-1)
    q25, q75 = np.percentile(N, [25, 75], axis=-1)
    eps = np.array(config.EPS_GRID)
    delta = np.array(config.DELTA_GRID)

    fig, (ax_delta, ax_eps, ax_fit) = plt.subplots(1, 3, figsize=(19, 5.4))

    # (a) N against 1/delta, one curve per eps. Error bars: lower and upper quartile.
    for i, e in enumerate(eps):
        ax_delta.errorbar(1 / delta, median[i], yerr=[median[i] - q25[i], q75[i] - median[i]],
                          fmt="o-", ms=4, capsize=3, label=rf"$\varepsilon={power_of_ten(e)}$")
    ax_delta.set_xscale("log")
    ax_delta.set_xlabel(r"$1/\delta$")
    ax_delta.set_ylabel("samples $N$")
    ax_delta.legend(frameon=True)

    # (b) N against 1/eps, one curve per delta
    for j, d in enumerate(delta):
        ax_eps.errorbar(1 / eps, median[:, j], yerr=[median[:, j] - q25[:, j], q75[:, j] - median[:, j]],
                        fmt="o-", ms=4, capsize=3, label=rf"$\delta={power_of_ten(d)}$")
    ax_eps.set_xscale("log")
    ax_eps.set_xlabel(r"$1/\varepsilon$")
    ax_eps.set_ylabel("samples $N$")
    ax_eps.legend(frameon=True)

    # (c) median N against x = ln(1/eps) ln(1/delta), with a least squares line
    x = collapse_axis(eps, delta)
    y = median.ravel()
    intercept, slope, r_squared = linear_fit(x, y)
    x_line = np.linspace(0, 1.05 * x.max(), 100)
    ax_fit.plot(x, y, "o", ms=5)
    ax_fit.plot(x_line, intercept + slope * x_line, "k--", lw=1.2,
                label=rf"fit: $N \approx {slope:.2f}\,x {'-' if intercept < 0 else '+'} {abs(intercept):.0f}$, "
                      rf"$R^2={r_squared:.3f}$")
    ax_fit.set_xlabel(r"$x = \ln(1/\varepsilon)\,\ln(1/\delta)$")
    ax_fit.set_ylabel("samples $N$ (median)")
    ax_fit.legend(frameon=True, loc="upper left")

    fig.tight_layout()
    path = save(fig, FIGURES, "fig1_scaling")
    summary = dict(slope=slope, intercept=intercept, r_squared=r_squared,
                   n_runs=int(N.size), median_N_at_smallest=float(median[-1, -1]))
    print(f"Fig. 1: N ~ {slope:.3f} x {intercept:+.2f}, R^2 = {r_squared:.4f} "
          f"({N.size} runs) -> {path}")
    return summary


if __name__ == "__main__":
    args = parse_args(__doc__)
    main(rerun=args.rerun, workers=args.workers)
