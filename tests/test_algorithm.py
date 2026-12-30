"""Tests of Algorithm 1 and its extension to lines."""

import numpy as np
import pytest
from scipy.stats import kstest

from first_zero import first_hit, first_zero, first_zero_cdf, shifted_endpoints, threshold_z

A, B, T = -1.0, 1.0, 2.0


def test_deterministic_for_fixed_seed():
    r1 = first_zero(A, B, T, 1e-8, 1e-10, np.random.default_rng(3))
    r2 = first_zero(A, B, T, 1e-8, 1e-10, np.random.default_rng(3))
    assert r1.t_hat == r2.t_hat
    assert r1.n_samples == r2.n_samples


def test_report_fig3_run():
    """The single run shown in Fig. 3 of the report."""
    rng = np.random.default_rng(4)
    r = first_zero(A, B, T, 1e-10, 1e-13, rng, min_step=1e-5)
    assert r.t_hat == pytest.approx(0.706472, abs=5e-7)
    assert (r.n_accepted, r.n_rejected) == (375, 212)


@pytest.mark.parametrize("eps, delta", [(1e-4, 1e-6), (1e-10, 1e-12)])
def test_stops_next_to_the_zero(eps, delta):
    """At the stop a step no longer than delta was rejected, so the path is within a few
    z sqrt(delta) of zero, still on the starting side."""
    z = threshold_z(eps)
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = first_zero(A, B, T, eps, delta, rng)
        assert r.found
        assert 0 < r.t_hat < T
        assert r.y_hat < 0
        assert abs(r.y_hat) < 3 * z * np.sqrt(delta)


def test_line_with_zero_slope_and_intercept_is_the_zero_level():
    r_zero = first_zero(A, B, T, 1e-8, 1e-10, np.random.default_rng(7))
    r_line = first_hit(A, B, T, 1e-8, 1e-10, np.random.default_rng(7), alpha=0.0, beta=0.0)
    assert r_zero.t_hat == r_line.t_hat
    assert r_zero.p_s == r_line.p_s


def test_line_that_is_never_reached():
    """g = 5 is crossed with probability exp(-2 * 6 * 4 / 2), about 4e-11: the search reaches T."""
    r = first_hit(A, B, T, 1e-8, 1e-10, np.random.default_rng(0), alpha=5.0, beta=0.0)
    assert not r.found
    assert np.isnan(r.t_hat)


def test_start_on_the_line():
    r = first_hit(A, B, T, 1e-8, 1e-10, np.random.default_rng(0), alpha=-1.0, beta=0.3)
    assert r.t_hat == 0.0
    assert r.n_samples == 0


def test_history_is_consistent():
    r = first_zero(A, B, T, 1e-8, 1e-10, np.random.default_rng(2), record=True)
    assert len(r.history) == r.n_accepted + r.n_rejected
    assert sum(h["new_sample"] for h in r.history) == r.n_samples
    assert not r.history[-1]["accepted"]
    assert r.history[-1]["dt"] <= 1e-10


def test_miss_probability_is_order_eps():
    """Mean P_s is about 0.15 eps for small eps (Fig. 4)."""
    eps = 1e-8
    rng = np.random.default_rng(0)
    p_s = np.array([first_zero(A, B, T, eps, 1e-10, rng).p_s for _ in range(200)])
    assert 0.02 * eps < p_s.mean() < eps


def test_first_zero_follows_exact_law():
    """Kolmogorov-Smirnov test of 2000 reported first zeros against the exact law (fixed seed)."""
    rng = np.random.default_rng(11)
    t_hat = np.array([first_zero(A, B, T, 1e-8, 1e-10, rng).t_hat for _ in range(2000)])
    assert kstest(t_hat, lambda s: first_zero_cdf(s, A, B, T)).pvalue > 0.01


@pytest.mark.parametrize("beta", [-1.0, 0.3])
def test_first_hit_of_line_follows_exact_law(beta):
    """The first hit of g(t) = beta t is the first zero of the bridge B(t) - beta t."""
    rng = np.random.default_rng(12)
    t_hat = np.array([first_hit(A, B, T, 1e-8, 1e-10, rng, beta=beta).t_hat for _ in range(2000)])
    a_s, b_s = shifted_endpoints(A, B, T, 0.0, beta)
    assert kstest(t_hat, lambda s: first_zero_cdf(s, a_s, b_s, T)).pvalue > 0.01
