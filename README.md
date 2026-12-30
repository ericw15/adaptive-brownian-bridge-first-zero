# Adaptive Identification of the Smallest Zero of a Brownian Bridge

This is the code behind our AM205 final project by Eric Wolos and Alexander Meylikhov. Report: [pdf](report.pdf)

Take a Brownian bridge $B(t)$ on $[0, T]$ with $B(0) = a < 0$ and $B(T) = b > 0$. The path has to cross zero somewhere, and we want the first time it does:

$$t_0 = \min\{\, t \in [0, T] : B(t) = 0 \,\}.$$

The algorithm walks along the path from left to right. From the current point $(t, y)$ it proposes a step $\Delta t = (y/z)^2$ with $z = \Phi^{-1}(1 - \varepsilon/2)$. That is the step for which a free Brownian motion would reach zero with probability $\varepsilon$. It then samples the bridge at $t + \Delta t$, conditioned on every point sampled so far. Once both ends of the step are known, the probability that the path crossed zero in between is exactly $p = e^{-2 y \hat y / \Delta t}$. If $p < \varepsilon$ the step is accepted. Otherwise it is halved and tried again.

The search stops when it rejects a step no longer than the tolerance $\delta$. Along with $\hat t_0$ it reports $P_s = 1 - \prod_i (1 - p_i)$, the probability that some accepted step hid the first zero. The number of samples grows like $\log(1/\varepsilon)\,\log(1/\delta)$. The same idea also works for the first intersection with a line $g(t) = \alpha + \beta t$.

## Installing and running

```bash
git clone <this repository>
cd brownian-first-zero
pip install -e ".[test]"
pytest
python scripts/make_figures.py
```

To call the algorithm yourself:

```python
import numpy as np
from first_zero import first_zero, first_hit

rng = np.random.default_rng(0)
result = first_zero(a=-1.0, b=1.0, T=2.0, eps=1e-10, delta=1e-12, rng=rng)
print(result.t_hat, result.p_s, result.n_samples)

# first time the bridge meets the line g(t) = 0.2 t
result = first_hit(a=-1.0, b=1.0, T=2.0, eps=1e-10, delta=1e-12, rng=rng, beta=0.2)
```

The result holds the reported time `t_hat`, the miss probability `p_s`, the number of new samples `n_samples`, and how many steps were accepted and rejected. With `record=True` it also keeps every proposal in `result.history`.

## How the code follows the report

Bridge sampling, eq. (1), is `sample_bridge` in `src/first_zero/algorithm.py`. The step rule of eq. (4) is `threshold_z` and `step_zero`, and the sloped-line version from eq. (19) is `step_line`. Eqs. (5) and (20) are both `log_crossing_probability`. Algorithm 1 itself is `first_hit`, and `first_zero` just calls it with $\alpha = \beta = 0$. The parameters in Table 1 and in each figure caption are collected in `config.py`.

We were careful with floating point in a few places:

- $z$ is computed as $-\Phi^{-1}(\varepsilon/2)$. Writing $1 - \varepsilon/2$ first rounds to 1 once $\varepsilon$ drops below about $2 \times 10^{-16}$.
- Crossing probabilities are compared with $\varepsilon$ in log space. $P_s$ is built up as $Q = \sum_i \ln(1 - p_i)$ using `log1p` and returned as $-\mathrm{expm1}(Q)$.
- The sloped-line step uses the rationalized root $2c / (z + \sqrt{z^2 + 4\hat\kappa c})$, so there is no cancellation in $\sqrt{z^2 + 4\hat\kappa c} - z$.
- The straight-line fits in the figures use `numpy.polynomial.Polynomial.fit`, which rescales $x$ before solving and stays well conditioned.

## Reproducing the figures

Every figure has its own script in `scripts/`, and `make_figures.py` runs all of them. Simulation results are cached in `results/*.npz`, so after the first run the scripts only redraw. Use `--rerun` to throw the cache away and `--workers N` to choose the number of processes. Figures go to `figures/` as PNG and PDF, and the headline numbers go to `results/summary.json`.

The runs are seeded, so the scripts reproduce the numbers in the report exactly. All of them use the bridge $B(0) = -1$, $B(2) = 1$.

| Script | What it makes | Result |
| --- | --- | --- |
| `fig1_scaling.py` | Fig. 1, cost against $\delta$, $\varepsilon$ and $x = \ln(1/\varepsilon)\ln(1/\delta)$ | $N \approx 1.35x - 76$, $R^2 = 0.976$, over 15,000 runs |
| `fig2_seeds.py` | Fig. 2, five seeds | fitted slopes between 1.32 and 1.35 |
| `fig3_single_run.py` | Fig. 3, one run with $\varepsilon = 10^{-10}$ and $\delta = 10^{-13}$ | $\hat t_0 = 0.706472$, 375 accepted steps, 212 rejected |
| `fig4_miss_probability.py` | Fig. 4, mean $P_s$ against $\varepsilon$ | between $0.08\,\varepsilon$ and $0.27\,\varepsilon$ for $\varepsilon \le 10^{-6}$, barely affected by $\delta$ |
| `fig5_lines.py` | Fig. 5, lines of slope $\beta$ | slopes from 1.20 at $\beta = -3$ up to 1.40 at $\beta = 0.45$ |
| `check_first_zero_law.py` | a check that is not in the report | 10,000 values of $\hat t_0$ against the exact law, KS statistic 0.0062, p-value 0.83 |

![Fig. 1](figures/fig1_scaling.png)

![Fig. 3](figures/fig3_single_run.png)

## Checking the output

The first zero of the bridge has a known density,

$$f(s) = \frac{|a|}{\sqrt{2\pi s^3}}\, e^{-a^2/2s}\, \frac{\varphi_{T-s}(b)}{\varphi_T(b-a)},$$

where $\varphi_v$ is the $N(0, v)$ density. Its distribution function has a closed form, which is in `src/first_zero/exact.py`. `scripts/check_first_zero_law.py` compares the algorithm's output against it. The tests do the same for the zero level and for two sloped lines.

![Check of t_0 against its exact law](figures/check_first_zero_law.png)

## Layout

```
src/first_zero/
    algorithm.py     Algorithm 1, step rules, crossing probability, bridge sampling
    exact.py         exact density and distribution function of the first zero
    experiments.py   grid runs, parallel execution, least squares fits, caching
    config.py        parameters of Table 1 and of each figure
    plotting.py      figure style
scripts/             one script per figure, plus make_figures.py
tests/               unit tests and statistical tests against the exact law
figures/             generated figures (PNG and PDF)
results/             cached simulations (not tracked) and summary.json
```

## License
MIT, see [LICENSE](LICENSE).
