"""Check of the algorithm's output (not a figure in the report).

Runs the search on 10,000 independent bridges with eps = 1e-10 and delta = 1e-12 and
compares the reported first zeros with the exact law of t_0 (see first_zero/exact.py):
histogram against the density, empirical against exact distribution function, and a
Kolmogorov-Smirnov test."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kstest

from common import FIGURES, RESULTS, parse_args
from first_zero import config, first_zero, first_zero_cdf, first_zero_pdf
from first_zero.experiments import cached
from first_zero.plotting import save, use_style


def main(rerun=False, workers=None):
    use_style()
    a, b, T = config.A, config.B_END, config.T
    check = config.LAW_CHECK

    def compute():
        rng = np.random.default_rng(check["seed"])
        t_hat = np.array([first_zero(a, b, T, check["eps"], check["delta"], rng).t_hat
                          for _ in range(check["n_paths"])])
        return dict(t_hat=t_hat)

    t_hat = cached(RESULTS / "first_zero_law.npz", compute, rerun=rerun)["t_hat"]
    ks = kstest(t_hat, lambda s: first_zero_cdf(s, a, b, T))

    s_grid = np.linspace(1e-4, T - 1e-4, 2000)
    fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(15, 5.4))

    ax_pdf.hist(t_hat, bins=60, range=(0, T), density=True, color="C0", alpha=0.55,
                label=f"algorithm ({len(t_hat):,} paths)")
    ax_pdf.plot(s_grid, first_zero_pdf(s_grid, a, b, T), color="k", lw=2, label="exact density")
    ax_pdf.set_xlabel(r"first zero $t_0$")
    ax_pdf.set_ylabel("density")
    ax_pdf.legend(frameon=False)

    ax_cdf.step(np.sort(t_hat), np.arange(1, len(t_hat) + 1) / len(t_hat), where="post",
                color="C0", lw=2, label="algorithm (empirical)")
    ax_cdf.plot(s_grid, first_zero_cdf(s_grid, a, b, T), "k--", lw=2, label="exact")
    ax_cdf.text(0.97, 0.06, f"KS statistic {ks.statistic:.4f}, p-value {ks.pvalue:.2f}",
                transform=ax_cdf.transAxes, ha="right")
    ax_cdf.set_xlabel(r"first zero $t_0$")
    ax_cdf.set_ylabel(r"$P(t_0 \leq s)$")
    ax_cdf.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    path = save(fig, FIGURES, "check_first_zero_law")
    print(f"Law check: KS statistic {ks.statistic:.4f}, p-value {ks.pvalue:.3f} "
          f"({len(t_hat)} paths) -> {path}")
    return dict(ks_statistic=float(ks.statistic), ks_pvalue=float(ks.pvalue), n_paths=len(t_hat))


if __name__ == "__main__":
    args = parse_args(__doc__)
    main(rerun=args.rerun, workers=args.workers)
