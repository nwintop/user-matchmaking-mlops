
import numpy as np
import pandas as pd



def calculate_psi(expected, actual, buckets=10):

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    # Remove missing and infinite values
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]

    if len(expected) < 100:
        raise ValueError("Insufficient training reference data")

    if len(actual) < 100:
        raise ValueError("Insufficient production data")

    # Build bins using training data
    breakpoints = np.percentile(
        expected,
        np.linspace(0, 100, buckets + 1)
    )

    breakpoints = np.unique(breakpoints)

    # Handle constant features
    if len(breakpoints) < 2:
        return 0.0

    # Include values outside training range
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_counts, _ = np.histogram(
        expected,
        bins=breakpoints
    )

    actual_counts, _ = np.histogram(
        actual,
        bins=breakpoints
    )

    epsilon = 0.0001

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    expected_pct = np.maximum(expected_pct, epsilon)
    actual_pct = np.maximum(actual_pct, epsilon)

    psi = np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    )

    return float(psi)

