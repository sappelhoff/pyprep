"""Test various helper functions."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from scipy.stats import median_abs_deviation

from pyprep.utils import (
    _correlate_arrays,
    _eeglab_create_highpass,
    _filter_design,
    _find_dropouts,
    _get_random_subset,
    _mad,
    _mat_iqr,
    _mat_quantile,
    _mat_round,
)


def test_filter_design_rounds_edges_like_matlab():
    """At 2048 Hz, the edge at 90 Hz lies between two bins, and MATLAB rounds up."""
    amp = [1, 1, 0, 0]
    actual = _filter_design(100, amp, [0, 90 / 2048, 100 / 2048, 1])
    expected = _filter_design(100, amp, [0, 23 / 512, 25 / 512, 1])
    np.testing.assert_array_equal(actual, expected)


def test_mat_round():
    """Test the MATLAB-compatible rounding function."""
    # Test normal rounding behaviour
    assert _mat_round(1.5) == 2
    assert _mat_round(0.4) == 0
    assert _mat_round(0.6) == 1

    # Test MATLAB-specific rounding behaviour
    assert _mat_round(0.5) == 1


def test_mat_quantile_iqr():
    """Test MATLAB-compatible quantile and IQR functions.

    MATLAB code used to generate the comparison results:

    .. code-block:: matlab

       % Generate test data
       rng(435656);
       tst = rand(100, 3);

       % Calculate IQR and 0.98 quantile for test data
       quantile(tst, 0.98);
       iqr(tst);

       % Add NaNs to input and re-test
       tst(1, :) = nan;
       quantile(tst, 0.98);
       iqr(tst);

    """
    # Generate test data
    np.random.seed(435656)
    tst = np.transpose(np.random.rand(3, 100))

    # Create arrays containing MATLAB results
    quantile_expected = np.asarray([0.9710, 0.9876, 0.9802])
    iqr_expected = np.asarray([0.4776, 0.5144, 0.4851])

    # Test quantile equivalence with MATLAB
    quantile_actual = _mat_quantile(tst, 0.98, axis=0)
    assert all(np.isclose(quantile_expected, quantile_actual, atol=0.001))

    # Test IQR equivalence with MATLAB
    iqr_actual = _mat_iqr(tst, axis=0)
    assert all(np.isclose(iqr_expected, iqr_actual, atol=0.001))

    # Add NaNs to test data
    tst_nan = tst.copy()
    tst_nan[0, :] = np.nan

    # Create arrays containing MATLAB results for NaN test case
    quantile_expected = np.asarray([0.9712, 0.9880, 0.9807])
    iqr_expected = np.asarray([0.4764, 0.5188, 0.5044])

    # Test quantile equivalence with MATLAB for array with NaN
    quantile_actual = _mat_quantile(tst_nan, 0.98, axis=0)
    assert all(np.isclose(quantile_expected, quantile_actual, atol=0.001))

    # Test IQR equivalence with MATLAB for array with NaN
    iqr_actual = _mat_iqr(tst_nan, axis=0)
    assert all(np.isclose(iqr_expected, iqr_actual, atol=0.001))

    # Test quantile behaviour in special cases
    assert _mat_quantile([0.3], 0.98) == 0.3
    assert np.isnan(_mat_quantile([], 0.98))

    # Test error with 3 or more dimensional input
    tst_3d = tst.reshape(3, 5, -1)
    with pytest.raises(ValueError):
        _mat_quantile(tst_3d, 0.98, axis=0)


def test_get_random_subset():
    """Test the function for getting random channel subsets."""
    # Generate test data
    rng = np.random.RandomState(435656)
    chans = range(1, 61)

    # Compare random subset equivalence with MATLAB
    expected_picks = [6, 47, 55, 31, 29, 44, 36, 15]
    actual_picks = _get_random_subset(chans, size=8, rand_state=rng)
    assert all(np.equal(expected_picks, actual_picks))


def test_correlate_arrays():
    """Test MATLAB PREP-compatible array correlation function.

    MATLAB code used to generate the comparison results:

    .. code-block:: matlab

       % Generate test data
       rng(435656);
       a = rand(100, 3) - 0.5;
       b = rand(100, 3) - 0.5;

       % Calculate correlations
       correlations = sum(a.*b)./(sqrt(sum(a.^2)).*sqrt(sum(b.^2)));

    """
    # Generate test data
    np.random.seed(435656)
    a = np.random.rand(3, 100) - 0.5
    b = np.random.rand(3, 100) - 0.5

    # Test regular Pearson correlation
    corr_expected = np.asarray([-0.0898, 0.0340, -0.1068])
    corr_actual = _correlate_arrays(a, b)
    assert all(np.isclose(corr_expected, corr_actual, atol=0.001))

    # Test correlation equivalence with MATLAB PREP
    corr_expected = np.asarray([-0.0898, 0.0327, -0.1140])
    corr_actual = _correlate_arrays(a, b, matlab_strict=True)
    assert all(np.isclose(corr_expected, corr_actual, atol=0.001))


def test_eeglab_create_highpass():
    """Test EEGLAB-equivalent high-pass filter creation.

    NOTE: EEGLAB values were obtained using breakpoints in ``pop_eegfiltnew``,
    since filter creation and data filtering are both done in the same function.
    Values here are first 4 values of the array ``b`` which contains the FIR
    filter coefficients used by the function.

    """
    # Compare initial FIR filter coefficients with EEGLAB
    expected_vals = [5.3691e-5, 5.4165e-5, 5.4651e-5, 5.5149e-5]
    actual_vals = _eeglab_create_highpass(cutoff=1.0, srate=256)[:4]
    np.testing.assert_allclose(actual_vals, expected_vals, rtol=2e-5)

    # Compare middle FIR filter coefficient with EEGLAB
    vals = _eeglab_create_highpass(cutoff=1.0, srate=256)
    expected_val = 0.9961
    actual_val = vals[len(vals) // 2]
    np.testing.assert_allclose(actual_val, expected_val, rtol=0, atol=5e-5)


def test_mad():
    """Test the median absolute deviation from the median (MAD) function."""
    # Generate test data
    tst = np.array([[1, 2, 3, 4, 8], [80, 10, 20, 30, 40], [100, 200, 800, 300, 400]])
    expected = np.asarray([1, 10, 100])

    # Compare output to expected results
    assert all(np.equal(_mad(tst, axis=1), expected))
    assert all(np.equal(_mad(tst.T, axis=0), expected))
    assert _mad(tst) == 28  # Matches robust.mad from statsmodels

    # _mad must stay numerically identical to the scipy function it replaces
    # (scale=1, nan_policy="propagate"), which is what keeps its output
    # bit-identical while avoiding scipy's per-call overhead.
    rng = np.random.default_rng(42)
    data = rng.standard_normal((8, 200))
    assert np.array_equal(_mad(data, axis=1), median_abs_deviation(data, axis=1))
    assert np.array_equal(_mad(data, axis=0), median_abs_deviation(data, axis=0))
    assert _mad(data) == median_abs_deviation(data, axis=None)

    # A NaN propagates along the reduction axis, matching scipy's default policy
    data[0, 0] = np.nan
    assert np.isnan(_mad(data, axis=1)[0])
    assert not np.isnan(_mad(data, axis=1)[1])


def test_find_dropouts():
    """Find constant stretches of single channels that last for a second."""
    data = np.cumsum(np.ones((3, 1000)), axis=1) * 1e-6
    data[0, 200:310] = 5e-3  # a held value
    data[0, 400:490] = 0  # shorter than a second
    data[1, 450:650] = 0  # a dropout that continues in the pause
    data[:, 600:800] = 0  # a pause in all channels
    data[2, 820:930] = np.nan
    data[:2, 820:930] = 0  # a pause while the third channel has no data
    expected = np.zeros(data.shape, dtype=bool)
    # The first sample of a stretch differs from the one before
    expected[0, 201:310] = True
    expected[1, 451:601] = True
    actual = _find_dropouts(data, sfreq=100)
    np.testing.assert_array_equal(actual, expected)
