"""Tests of the step rules, the crossing probability, bridge sampling and the exact law."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from first_zero import (
    first_zero_cdf,
    first_zero_pdf,
    log_crossing_probability,
    sample_bridge,
    step_line,
    step_zero,
    threshold_z,
)


@pytest.mark.parametrize("eps", [1e-2, 1e-6, 1e-10, 1e-16, 1e-100, 1e-300])
def test_threshold_z_solves_eq4(eps):
    """2 Phi(-z) = eps, including eps far below machine epsilon."""
    z = threshold_z(eps)
    assert np.isfinite(z)
    assert 2 * ndtr(-z) == pytest.approx(eps, rel=1e-10)


@pytest.mark.parametrize("eps", [1e-4, 1e-10])
@pytest.mark.parametrize("y", [-1.0, 0.3, 1e-7])
def test_step_zero_hits_eps(eps, y):
    """The proposed step makes the free Brownian motion bound 2 Phi(-|y| / sqrt(dt)) equal to eps."""
    z = threshold_z(eps)
    dt = step_zero(y, z)
    assert 2 * ndtr(-abs(y) / np.sqrt(dt)) == pytest.approx(eps, rel=1e-8)


@pytest.mark.parametrize("c", [1e-8, 1e-3, 1.0])
@pytest.mark.parametrize("kappa", [-2.0, 0.0])
def test_step_line_reduces_to_zero_rule(c, kappa):
    """A line that does not approach the path (kappa <= 0) gets the zero-level step (c / z)^2."""
    z = threshold_z(1e-10)
    assert step_line(c, kappa, z) == step_zero(c, z)


@pytest.mark.parametrize("c", [1e-9, 1e-4, 0.5, 3.0])
@pytest.mark.parametrize("kappa", [1e-12, 1e-3, 0.45, 3.0, 1e6])
def test_step_line_solves_quadratic(c, kappa):
    """sqrt(dt) from eq. (19) is a root of kappa dt + z sqrt(dt) - c = 0, to rounding error."""
    z = threshold_z(1e-10)
    root = np.sqrt(step_line(c, kappa, z))
    residual = kappa * root ** 2 + z * root - c
    assert abs(residual) <= 1e-14 * max(c, kappa * root ** 2, z * root)


def test_step_line_rationalized_form_is_stable():
    """For kappa c << z^2 the textbook root (sqrt(z^2 + 4 kappa c) - z) / (2 kappa) loses all digits
    to cancellation, while the rationalized form stays accurate (compared with the series
    sqrt(dt) = c/z - kappa c^2 / z^3 + ...)."""
    z = threshold_z(1e-10)
    c, kappa = 1e-6, 1e-12
    rationalized = np.sqrt(step_line(c, kappa, z))
    textbook = (np.sqrt(z * z + 4 * kappa * c) - z) / (2 * kappa)
    series = c / z - kappa * c ** 2 / z ** 3
    assert rationalized == pytest.approx(series, rel=1e-14)
    assert abs(textbook - series) / series > 1e-3


def test_step_line_is_smaller_for_approaching_line():
    z = threshold_z(1e-10)
    assert step_line(0.5, 1.0, z) < step_line(0.5, 0.0, z)


def test_crossing_probability_eq5():
    assert log_crossing_probability(-0.5, -0.4, 0.1) == pytest.approx(-2 * 0.5 * 0.4 / 0.1)
    assert log_crossing_probability(0.5, 0.4, 0.1) == pytest.approx(-4.0)
    assert log_crossing_probability(-0.5, 0.4, 0.1) == 0.0      # sign change: crossing certain
    assert log_crossing_probability(-0.5, 0.0, 0.1) == 0.0      # endpoint on the boundary


def test_crossing_probability_against_density_ratio():
    """exp(-2 y y_hat / dt) is the ratio of the densities of ending at -y_hat and at y_hat (eq. 5)."""
    y, y_hat, dt = -0.3, -0.2, 0.05
    ratio = np.exp(-(y + y_hat) ** 2 / (2 * dt)) / np.exp(-(y - y_hat) ** 2 / (2 * dt))
    assert np.exp(log_crossing_probability(y, y_hat, dt)) == pytest.approx(ratio, rel=1e-12)


def test_sample_bridge_moments():
    """Mean and variance of eq. (1) by Monte Carlo (fixed seed, 5 standard errors)."""
    rng = np.random.default_rng(1)
    t1, y1, t2, y2, s = 0.2, -1.0, 1.4, 0.5, 0.5
    x = np.array([sample_bridge(t1, y1, t2, y2, s, rng) for _ in range(40_000)])
    mean = y1 + (s - t1) / (t2 - t1) * (y2 - y1)
    var = (s - t1) * (t2 - s) / (t2 - t1)
    assert abs(x.mean() - mean) < 5 * np.sqrt(var / len(x))
    assert abs(x.var() - var) < 5 * var * np.sqrt(2 / len(x))


@pytest.mark.parametrize("a, b, T", [(-1.0, 1.0, 2.0), (-0.3, 2.0, 1.0), (1.0, -0.5, 3.0)])
def test_exact_cdf_matches_integrated_pdf(a, b, T):
    for s in [0.1 * T, 0.5 * T, 0.9 * T]:
        integral, _ = quad(first_zero_pdf, 0, s, args=(a, b, T), epsabs=1e-12, epsrel=1e-10, limit=200)
        assert first_zero_cdf(s, a, b, T) == pytest.approx(integral, rel=1e-7, abs=1e-12)


def test_exact_cdf_reaches_one_when_endpoints_differ_in_sign():
    assert first_zero_cdf(2.0 - 1e-9, -1.0, 1.0, 2.0) == pytest.approx(1.0, abs=1e-6)


def test_exact_cdf_same_sign_endpoints():
    """Both endpoints below zero: the bridge reaches zero with probability exp(-2ab/T)."""
    a, b, T = -0.4, -0.6, 1.0
    assert first_zero_cdf(T - 1e-9, a, b, T) == pytest.approx(np.exp(-2 * a * b / T), rel=1e-5)
