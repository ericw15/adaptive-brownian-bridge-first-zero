"""Adaptive identification of the first zero of a Brownian bridge.

Code for the AM205 project report by Eric Wolos and Alexander Meylikhov.
"""

from .algorithm import (
    Result,
    first_hit,
    first_zero,
    log_crossing_probability,
    sample_bridge,
    step_line,
    step_zero,
    threshold_z,
)
from .exact import first_zero_cdf, first_zero_pdf, shifted_endpoints

__all__ = [
    "Result",
    "first_hit",
    "first_zero",
    "log_crossing_probability",
    "sample_bridge",
    "step_line",
    "step_zero",
    "threshold_z",
    "first_zero_cdf",
    "first_zero_pdf",
    "shifted_endpoints",
]

__version__ = "1.0.0"
