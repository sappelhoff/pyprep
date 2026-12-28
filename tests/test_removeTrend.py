"""Test remove trend."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

import pyprep.removeTrend as removeTrend


def test_highpass():
    """Test for checking high pass filters."""
    srate = 100
    t = np.arange(0, 30, 1 / srate)
    lowfreq_signal = np.sin(2 * np.pi * 0.1 * t)
    highfreq_signal = np.sin(2 * np.pi * 8 * t)
    signal = lowfreq_signal + highfreq_signal
    lowpass_filt1 = removeTrend.removeTrend(
        signal, detrendType="High pass sinc", sample_rate=srate, detrendCutoff=1
    )
    lowpass_filt2 = removeTrend.removeTrend(
        signal, detrendType="High pass", sample_rate=srate, detrendCutoff=1
    )
    lowpass_filt3 = removeTrend.removeTrend(
        signal,
        detrendType="High pass",
        sample_rate=srate,
        detrendCutoff=1,
        matlab_strict=True,
    )
    error1 = lowpass_filt1 - highfreq_signal
    error2 = lowpass_filt2 - highfreq_signal
    error3 = lowpass_filt3 - highfreq_signal
    assert np.sqrt(np.mean(error1**2)) < 0.1
    assert np.sqrt(np.mean(error2**2)) < 0.1
    assert np.sqrt(np.mean(error3**2)) < 0.1


def test_detrend():
    """Test for local regression to remove linear trend from EEG data."""
    # creating a new signal for checking detrending using local regression
    srate = 100
    t = np.arange(0, 30, 1 / srate)
    randgen = np.random.RandomState(9)
    npoints = len(t)
    signal = randgen.randn(npoints)
    signal_trend = 2 + 1.5 * np.linspace(0, 1, npoints) + signal
    signal_detrend = removeTrend.removeTrend(
        signal_trend, detrendType="Local detrend", sample_rate=100
    )
    error3 = signal_detrend - signal
    assert np.sqrt(np.mean(error3**2)) < 0.1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"detrendType": "high pass"},
        {"detrendType": "high pass", "matlab_strict": True},
        {"detrendType": "high pass sinc"},
        {"detrendType": "local detrend"},
    ],
)
def test_input_is_not_modified_by_default(kwargs):
    """The input array is only overwritten when copy=False."""
    rng = np.random.default_rng(0)
    signal = rng.normal(size=(2, 3000)) + np.linspace(0, 10, 3000)
    original = signal.copy()

    copied = removeTrend.removeTrend(signal, sample_rate=100, **kwargs)
    np.testing.assert_array_equal(signal, original)

    in_place = removeTrend.removeTrend(signal, sample_rate=100, copy=False, **kwargs)
    np.testing.assert_array_equal(in_place, copied)
    np.testing.assert_array_equal(signal, copied)


def test_detrend_rejects_unusable_step_size():
    """A local-detrend step size that cannot work raises instead of detrending."""
    signal = np.zeros(100)

    # A cutoff this high makes the window shorter than the fixed 0.02 s step.
    with pytest.raises(ValueError, match="Step size should be less"):
        removeTrend.removeTrend(
            signal, detrendType="Local detrend", sample_rate=100, detrendCutoff=1000
        )

    # A sample rate this low makes the step round down to zero samples.
    with pytest.raises(ValueError, match="at least 1 sample"):
        removeTrend.removeTrend(signal, detrendType="Local detrend", sample_rate=10)


@pytest.mark.parametrize("matlab_strict", [False, True])
def test_highpass_cutoff_and_channels(matlab_strict):
    """Only the given channels are filtered, at the given cutoff."""
    srate = 200
    t = np.arange(30 * srate) / srate
    slow, fast = np.sin(2 * np.pi * 3 * t), np.sin(2 * np.pi * 20 * t)
    filtered = removeTrend.removeTrend(
        np.tile(slow + fast, (3, 1)),
        sample_rate=srate,
        detrendCutoff=8,
        detrendChannels=[0, 2],
        matlab_strict=matlab_strict,
    )
    np.testing.assert_array_equal(filtered[1], slow + fast)
    # Leave out the edges, where the filters have transients
    inner = slice(5 * srate, -5 * srate)
    for ch in (0, 2):
        np.testing.assert_allclose(filtered[ch, inner], fast[inner], atol=0.01)


def test_strict_highpass_treats_both_edges_alike():
    """Filtering a reversed signal gives the reversed result.

    This must hold because the filter is symmetric and the signal is continued at
    both ends with its first and last value.
    """
    signal = np.random.default_rng(0).normal(size=3000) + np.linspace(0, 5, 3000)
    forward, backward = (
        removeTrend.removeTrend(x, sample_rate=100, matlab_strict=True)[0]
        for x in (signal, signal[::-1])
    )
    np.testing.assert_allclose(backward[::-1], forward, rtol=0, atol=1e-10)
