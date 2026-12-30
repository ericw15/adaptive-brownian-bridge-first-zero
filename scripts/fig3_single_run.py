"""Fig. 3: one run of the algorithm with eps = 1e-10 and delta = 1e-13.
(a) the sampled path, (b) the approach to the zero on logarithmic scales,
(c) the step length at each iteration.

The step floor is min_step = 1e-5 instead of delta, so that the step rule stops shrinking
the step at 1e-5 and the halving of rejected steps is visible. With the default floor
(min_step = delta) rejections are rare, as in the complexity experiments."""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, parse_args
from first_zero import config, first_zero
from first_zero.plotting import save, use_style

ACCEPTED = dict(color="C0")
REJECTED = dict(facecolors="none", edgecolors="C3", s=18, lw=1.0)


def main(rerun=False, workers=None):
    use_style()
    run = config.SINGLE_RUN
    rng = np.random.default_rng(run["seed"])
    result = first_zero(config.A, config.B_END, config.T, run["eps"], run["delta"], rng,
                        min_step=run["min_step"], record=True)
    hist = result.history
    accepted = [h for h in hist if h["accepted"]]
    rejected = [h for h in hist if not h["accepted"]]

    t_path = np.array([0.0] + [h["s"] for h in accepted])
    y_path = np.array([config.A] + [h["y_new"] for h in accepted])
    t_rej = np.array([h["s"] for h in rejected])
    y_rej = np.array([h["y_new"] for h in rejected])
    t0 = result.t_hat

    fig, (ax_path, ax_log, ax_step) = plt.subplots(1, 3, figsize=(20, 5.4))

    # (a) the sampled path
    ax_path.axhline(0, color="k", lw=0.8)
    ax_path.axvline(t0, color="0.4", ls=":", lw=1)
    ax_path.plot(t_path, y_path, "o-", ms=3, lw=1, label="accepted samples", **ACCEPTED)
    ax_path.scatter(t_rej, y_rej, label="rejected proposals", zorder=3, **REJECTED)
    ax_path.set_xlabel("$t$")
    ax_path.set_ylabel("$B(t)$")
    ax_path.legend(frameon=True, loc="upper left")

    # (b) distance from zero against time left until t_hat, both on log scales
    keep = t_path < t0
    keep_rej = (t_rej < t0) & (y_rej != 0)
    ax_log.loglog(t0 - t_path[keep], np.abs(y_path[keep]), "o-", ms=3, lw=1, **ACCEPTED)
    ax_log.scatter(t0 - t_rej[keep_rej], np.abs(y_rej[keep_rej]), zorder=3, **REJECTED)
    ax_log.invert_xaxis()
    ax_log.set_xlabel(r"$\hat t_0 - t$  (time runs right)")
    ax_log.set_ylabel(r"$|B(t)|$")

    # (c) step length at every iteration
    iteration = np.arange(len(hist))
    dt = np.array([h["dt"] for h in hist])
    is_acc = np.array([h["accepted"] for h in hist])
    ax_step.semilogy(iteration[is_acc], dt[is_acc], "o", ms=3, label=r"accepted step $\Delta t$", **ACCEPTED)
    ax_step.scatter(iteration[~is_acc], dt[~is_acc], label=r"rejected step $\Delta t$ (then halved)",
                    zorder=3, **REJECTED)
    ax_step.axhline(run["delta"], color="0.4", ls="--", lw=1, label=r"tolerance $\delta$")
    ax_step.set_xlabel("iteration")
    ax_step.set_ylabel(r"$\Delta t$")
    ax_step.legend(frameon=True, loc="upper left", bbox_to_anchor=(1.02, 1.0))

    fig.tight_layout()
    path = save(fig, FIGURES, "fig3_single_run")
    print(f"Fig. 3: t_hat = {t0:.6f}, {result.n_accepted} accepted, {result.n_rejected} rejected, "
          f"{result.n_samples} samples, P_s = {result.p_s:.2e} -> {path}")
    return dict(t_hat=t0, n_accepted=result.n_accepted, n_rejected=result.n_rejected,
                n_samples=result.n_samples, p_s=result.p_s)


if __name__ == "__main__":
    args = parse_args(__doc__)
    main(rerun=args.rerun, workers=args.workers)
