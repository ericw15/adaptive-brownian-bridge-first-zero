"""Exact law of the first zero of a Brownian bridge, used to check the algorithm's output.

For the bridge B(0) = a, B(T) = b with a != 0, the first zero t_0 has density

    f(s) = |a| / sqrt(2 pi s^3) exp(-a^2 / (2 s)) * phi_{T-s}(b) / phi_T(b - a),

where phi_v is the N(0, v) density. The first factor is the first passage density of
Brownian motion from a to 0, the second is the density of going from 0 to b in the
remaining time, and the denominator normalizes by the bridge density.

The distribution function follows from conditioning on B(s) = x ~ N(mu, sigma^2):
a zero before s is certain if x and a have opposite signs, and has probability
exp(-2 a x / s) otherwise (eq. 5). For a < 0 this gives

    F(s) = Phi(mu / sigma) + exp(lam mu + lam^2 sigma^2 / 2) Phi(-(mu + lam sigma^2) / sigma),

with lam = -2 a / s, mu = a + (b - a) s / T and sigma^2 = s (T - s) / T.
The case a > 0 follows by reflecting the bridge, (a, b) -> (-a, -b).

A line g(t) = alpha + beta t is handled by subtracting it, which leaves a bridge from
a - alpha to b - alpha - beta T (see shifted_endpoints).
"""

import numpy as np
from scipy.special import log_ndtr, ndtr


def _reflect(a, b):
    """Map a > 0 to a < 0. The law of the first zero is unchanged by B -> -B."""
    if a > 0:
        return -a, -b
    return a, b


def first_zero_pdf(s, a, b, T):
    """Density of the first zero t_0 of the bridge B(0) = a, B(T) = b, evaluated in log space."""
    a, b = _reflect(a, b)
    s = np.asarray(s, dtype=float)
    log_hit = np.log(abs(a)) - 0.5 * np.log(2 * np.pi * s ** 3) - a ** 2 / (2 * s)
    log_rest = -0.5 * np.log(2 * np.pi * (T - s)) - b ** 2 / (2 * (T - s))
    log_norm = -0.5 * np.log(2 * np.pi * T) - (b - a) ** 2 / (2 * T)
    return np.exp(log_hit + log_rest - log_norm)


def first_zero_cdf(s, a, b, T):
    """P(t_0 <= s) for the bridge B(0) = a, B(T) = b, in closed form.

    If a and b have the same sign the bridge may never reach zero, and F(T) < 1.
    """
    a, b = _reflect(a, b)
    s = np.asarray(s, dtype=float)
    mu = a + (b - a) * s / T
    sigma = np.sqrt(s * (T - s) / T)
    lam = -2 * a / s
    certain = ndtr(mu / sigma)
    log_bridge = lam * mu + 0.5 * lam ** 2 * sigma ** 2 + log_ndtr(-(mu + lam * sigma ** 2) / sigma)
    return certain + np.exp(log_bridge)


def shifted_endpoints(a, b, T, alpha, beta):
    """Endpoints of the bridge B(t) - (alpha + beta t), whose first zero is the first hit of the line."""
    return a - alpha, b - alpha - beta * T
