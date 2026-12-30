"""Reproduce every figure of the report, plus the check of t_0 against its exact law.

Simulations are cached in results/*.npz, so a second run only redraws the figures.
Pass --rerun to recompute them. The key numbers are written to results/summary.json."""

import json
import time

import check_first_zero_law
import fig1_scaling
import fig2_seeds
import fig3_single_run
import fig4_miss_probability
import fig5_lines
from common import RESULTS, parse_args

STEPS = [
    ("fig1_scaling", fig1_scaling.main),
    ("fig2_seeds", fig2_seeds.main),
    ("fig3_single_run", fig3_single_run.main),
    ("fig4_miss_probability", fig4_miss_probability.main),
    ("fig5_lines", fig5_lines.main),
    ("check_first_zero_law", check_first_zero_law.main),
]


def main(rerun=False, workers=None):
    summary = {}
    start = time.time()
    for name, run in STEPS:
        tic = time.time()
        summary[name] = run(rerun=rerun, workers=workers)
        print(f"    ({time.time() - tic:.0f} s)")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"Done in {time.time() - start:.0f} s. Figures in figures/, numbers in results/summary.json")
    return summary


if __name__ == "__main__":
    args = parse_args(__doc__)
    main(rerun=args.rerun, workers=args.workers)
