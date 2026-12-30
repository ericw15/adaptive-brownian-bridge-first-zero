"""Fig. 4: mean probability P_s of having missed the first zero, eq. (6), against eps,
one curve per delta, over 300 paths per (eps, delta) pair."""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, RESULTS, parse_args
from first_zero import config
from first_zero.experiments import cached, run_grid
from first_zero.plotting import power_of_ten, save, use_style


def main(rerun=False, workers=None):
    use_style()
    data = cached(RESULTS / "miss_probability.npz",
                  lambda: run_grid(config.EPS_GRID, config.DELTA_GRID, config.PATHS_MISS, config.SEED_MISS),
                  rerun=rerun)
    mean_p_s = data["p_s"].mean(axis=-1)                  # (eps, delta)
    eps = np.array(config.EPS_GRID)
    delta = np.array(config.DELTA_GRID)

    fig, ax = plt.subplots(figsize=(8, 6))
    for j, d in enumerate(delta):
        ax.loglog(eps, mean_p_s[:, j], "o-", ms=5, label=rf"$\delta={power_of_ten(d)}$")
    ax.loglog(eps, eps, "k--", lw=1, label=r"$P_s=\varepsilon$")
    ax.invert_xaxis()                                     # tighter threshold to the right
    ax.set_xlabel(r"threshold $\varepsilon$")
    ax.set_ylabel(r"$P_s$ (mean over paths)")
    ax.legend(frameon=True)

    fig.tight_layout()
    path = save(fig, FIGURES, "fig4_miss_probability")
    ratio = mean_p_s / eps[:, None]
    print(f"Fig. 4: P_s / eps ranges from {ratio.min():.3f} to {ratio.max():.3f} -> {path}")
    for i, e in enumerate(eps):
        print(f"    eps = {e:.0e}: mean P_s / eps = " + "  ".join(f"{r:.3f}" for r in ratio[i]))
    return dict(mean_p_s=mean_p_s.tolist(), ratio_to_eps=ratio.tolist())


if __name__ == "__main__":
    args = parse_args(__doc__)
    main(rerun=args.rerun, workers=args.workers)
