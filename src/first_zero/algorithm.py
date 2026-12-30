"""Adaptive search for the first zero of a Brownian bridge (Algorithm 1 of the report).

The bridge B(t), t in [0, T], has B(0) = a and B(T) = b. The search walks from left to
right. At the current point (t, y) it

1. proposes a step from the free Brownian motion bound (eq. 4, or eq. 19 for a line),
2. samples the bridge at the end of the step (eq. 1),
3. computes the exact probability that the path crossed the boundary inside the step
   (eq. 5, or eq. 20 for a line) and accepts the step if that probability is below eps.

A rejected step is halved, and the rejected sample is kept, because the path is already
fixed there. The search stops when a step no longer than delta is rejected.

The zero level is the special case alpha = beta = 0 of the line g(t) = alpha + beta t,
so a single routine, first_hit, serves both. first_zero is a thin wrapper.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.special import ndtri


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------
def threshold_z(eps):
    """z = Phi^{-1}(1 - eps/2) from eq. (4).

    Computed as -Phi^{-1}(eps/2). Forming 1 - eps/2 first would round to 1 for
    eps below about 2e-16 and give z = inf.
    """
    return -ndtri(eps / 2)


def step_zero(y, z):
    """Step proposal for the zero level, eq. (4): Delta t = (y / z)^2."""
    return (y / z) ** 2


def step_line(c, kappa, z):
    """Step proposal for a line, eq. (19).

    c is the distance from the line at the current point and kappa = sign(d1) beta is the
    speed at which the line closes in on the path. With kappa_hat = max(kappa, 0),

        Delta t = (2 c / (z + sqrt(z^2 + 4 kappa_hat c)))^2,

    the positive root of kappa_hat Delta t + z sqrt(Delta t) - c = 0 written without the
    cancellation in sqrt(z^2 + 4 kappa_hat c) - z. For kappa_hat = 0 it equals (c / z)^2.
    """
    kappa_hat = max(kappa, 0.0)
    if kappa_hat == 0.0:
        return step_zero(c, z)
    return (2.0 * c / (z + np.sqrt(z * z + 4.0 * kappa_hat * c))) ** 2


def log_crossing_probability(d1, d2, dt):
    """Natural log of the exact probability that a bridge crosses a line inside a step.

    d1 and d2 are the signed distances from the line at the two ends of a step of length dt.
    Eq. (5) for the zero level and eq. (20) for a line:
        p = exp(-2 d1 d2 / dt) if d1 d2 > 0, and 1 otherwise.
    Returning the log avoids underflow of exp for steps far from the boundary.
    """
    if d1 * d2 > 0:
        return -2.0 * d1 * d2 / dt
    return 0.0


def sample_bridge(t1, y1, t2, y2, s, rng):
    """Sample B(s) for t1 < s < t2 given B(t1) = y1 and B(t2) = y2, eq. (1)."""
    gap = t2 - t1
    mean = y1 + (s - t1) / gap * (y2 - y1)
    var = (s - t1) * (t2 - s) / gap
    return rng.normal(mean, np.sqrt(var))


# ---------------------------------------------------------------------------
# result container
# ---------------------------------------------------------------------------
@dataclass
class Result:
    """Outcome of one adaptive search.

    t_hat         reported first hitting time (nan if the boundary was never hit)
    y_hat         value of the path at t_hat
    found         False when the search reached T without a crossing (possible for lines)
    p_s           probability of having missed the first crossing, P_s = 1 - prod(1 - p_i), eq. (6)
    n_samples     number of new samples of the path drawn (the cost N in the report)
    n_accepted    number of accepted steps
    n_rejected    number of rejected steps
    history       list of proposals when record=True, otherwise None. Each entry is a dict
                  with keys t, y, s, y_new, dt, log_p, accepted, new_sample.
    """

    t_hat: float
    y_hat: float
    found: bool
    p_s: float
    n_samples: int
    n_accepted: int
    n_rejected: int
    history: list = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Algorithm 1
# ---------------------------------------------------------------------------
def first_hit(a, b, T, eps, delta, rng, alpha=0.0, beta=0.0, min_step=None, record=False):
    """First time the Brownian bridge B(0) = a, B(T) = b meets the line g(t) = alpha + beta t.

    Parameters
    ----------
    a, b, T   bridge endpoints and length of the interval
    eps       probability threshold: a step is accepted when its crossing probability is below eps
    delta     tolerance: the search stops when a rejected step is no longer than delta
    rng       numpy.random.Generator
    alpha, beta
              intercept and slope of the boundary line (alpha = beta = 0 is the zero level)
    min_step  floor on proposed steps, Delta t <- max(proposal, min_step). The default is delta,
              as in Algorithm 1. Fig. 3 of the report uses a larger floor to make halving visible.
    record    keep a list of every proposal in Result.history

    Returns
    -------
    Result
    """
    if min_step is None:
        min_step = delta
    z = threshold_z(eps)
    log_eps = np.log(eps)
    history = [] if record else None

    t, y = 0.0, float(a)
    d = y - alpha                                   # signed distance from the line at t = 0
    if d == 0.0:
        return Result(0.0, y, True, 0.0, 0, 0, 0, history)

    ahead = [(float(T), float(b))]                  # stack F of known points ahead, nearest on top
    dt = max(step_line(abs(d), np.sign(d) * beta, z), min_step)
    log_no_miss = 0.0                               # Q = ln prod(1 - p_i)
    n_samples = n_accepted = n_rejected = 0

    while True:
        t_next, y_next = ahead[-1]
        if t + dt >= t_next:                        # do not step past a known point
            s, y_new = t_next, y_next
            dt = s - t
            new_sample = False
        else:
            s = t + dt
            y_new = sample_bridge(t, y, t_next, y_next, s, rng)
            ahead.append((s, y_new))
            n_samples += 1
            new_sample = True

        d_new = y_new - (alpha + beta * s)
        log_p = log_crossing_probability(d, d_new, dt)
        accepted = log_p < log_eps
        if record:
            history.append(dict(t=t, y=y, s=s, y_new=y_new, dt=dt, log_p=log_p,
                                accepted=accepted, new_sample=new_sample))

        if accepted:
            log_no_miss += np.log1p(-np.exp(log_p))
            ahead.pop()
            t, y, d = s, y_new, d_new
            n_accepted += 1
            if t >= T:                              # reached the end without a crossing
                return Result(np.nan, y, False, -np.expm1(log_no_miss),
                              n_samples, n_accepted, n_rejected, history)
            dt = max(step_line(abs(d), np.sign(d) * beta, z), min_step)
        elif dt > delta:                            # reject and halve
            n_rejected += 1
            dt /= 2
        else:                                       # rejected step no longer than delta: stop
            n_rejected += 1
            return Result(t, y, True, -np.expm1(log_no_miss),
                          n_samples, n_accepted, n_rejected, history)


def first_zero(a, b, T, eps, delta, rng, min_step=None, record=False):
    """First zero of the Brownian bridge B(0) = a, B(T) = b (Algorithm 1). See first_hit."""
    return first_hit(a, b, T, eps, delta, rng, alpha=0.0, beta=0.0,
                     min_step=min_step, record=record)
