"""Test the find_noisy_channels module."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import logging
from unittest import mock

import mne
import numpy as np
import pytest

from pyprep.find_noisy_channels import NoisyChannels
from pyprep.ransac import find_bad_by_ransac
from pyprep.removeTrend import removeTrend

from .conftest import simulate_eeg

# Set a fixed random seed for reproducible test results

rng = np.random.default_rng(30)


# Define some fixtures and utility functions for use across multiple tests


@pytest.fixture(scope="session")
def raw_clean_detrend(raw_clean):
    """Return a pre-detrended `mne.io.Raw` object with no bad channels.

    Based on the data from the `raw_clean` fixture, which uses the data for
    subject 1, run 1 from the Physionet BCI2000 dataset.

    This is only run once per session to save time.

    """
    raw_clean_detrended = raw_clean.copy()
    raw_clean_detrended._data = removeTrend(
        raw_clean.get_data(), raw_clean.info["sfreq"]
    )
    return raw_clean_detrended


@pytest.fixture
def raw_tmp(raw_clean_detrend):
    """Return an unmodified copy of the `raw_clean_detrend` fixture.

    This is run once per NoisyChannels test, to keep any modifications to
    `raw_tmp` during a test from affecting `raw_tmp` in any others.

    """
    raw_tmp = raw_clean_detrend.copy()
    return raw_tmp


def _generate_signal(fmin, fmax, timepoints, fcount=1):
    """Generate an EEG signal from one or more sine waves in a frequency range."""
    signal = np.zeros_like(timepoints)
    for freq in rng.integers(fmin, fmax + 1, fcount):
        signal += np.sin(2 * np.pi * timepoints * freq)
    return signal * 1e-6


# Run unit tests for each bad channel type detected by NoisyChannels


@pytest.mark.parametrize("matlab_strict", [False, True])
def test_high_sample_rate_filter(matlab_strict):
    """Filter an 8 kHz recording unless exact MATLAB behaviour is requested."""
    sfreq = 8000
    time = np.arange(2 * sfreq) / sfreq
    low = 1 + np.cos(2 * np.pi * 10 * time)
    data = low + np.cos(2 * np.pi * 50 * time)
    raw = mne.io.RawArray(data[np.newaxis], mne.create_info(["Cz"], sfreq, "eeg"))
    nd = NoisyChannels(raw, do_detrend=False, matlab_strict=matlab_strict)

    if matlab_strict:
        with pytest.raises(ValueError, match="matlab_strict=False"):
            nd._get_filtered_data()
    else:
        # Away from the edges, retain DC and 10 Hz but reject 50 Hz.
        middle = slice(sfreq // 2, -sfreq // 2)
        filtered = nd._get_filtered_data()
        np.testing.assert_allclose(filtered[0, middle], low[middle], atol=0.01)


def test_bad_by_nan(raw_tmp):
    """Test the detection of channels containing any NaN values."""
    # Insert a NaN value into a random channel
    n_chans = raw_tmp.get_data().shape[0]
    nan_idx = int(rng.integers(0, n_chans, 1)[0])
    raw_tmp._data[nan_idx, 3] = np.nan

    # Test automatic detection of NaN channels on NoisyChannels init
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    assert nd.bad_by_nan == [raw_tmp.ch_names[nan_idx]]

    # Test manual re-running of NaN channel detection
    nd.find_bad_by_nan_flat()
    assert nd.bad_by_nan == [raw_tmp.ch_names[nan_idx]]


def test_bad_by_manual(raw_tmp):
    """Test the detection of channels marked bad a priori."""
    n_chans = raw_tmp.get_data().shape[0]
    nan_idx = int(rng.integers(0, n_chans, 1)[0])
    raw_tmp._data[nan_idx, 3] = np.nan
    raw_tmp.info["bads"] = [raw_tmp.ch_names[0]]

    # Test record of a priori bad channels on NoisyChannels init
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    assert nd.bad_by_manual == [raw_tmp.ch_names[0]]
    assert raw_tmp.ch_names[0] in nd.get_bads(as_dict=False)
    raw_tmp.info["bads"] = []


def test_bad_by_flat(raw_tmp):
    """Test the detection of channels with flat or very weak signals."""
    # Make the signal for a random channel extremely weak
    n_chans = raw_tmp.get_data().shape[0]
    flat_idx = int(rng.integers(0, n_chans, 1)[0])
    raw_tmp._data[flat_idx, :] = raw_tmp.get_data()[flat_idx, :] * 1e-12

    # Test automatic detection of flat channels on NoisyChannels init
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    assert nd.bad_by_flat == [raw_tmp.ch_names[flat_idx]]

    # Test manual re-running of flat channel detection
    nd.find_bad_by_nan_flat()
    assert nd.bad_by_flat == [raw_tmp.ch_names[flat_idx]]

    # Test detection when channel is completely flat
    raw_tmp._data[flat_idx, :] = 0
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    assert nd.bad_by_flat == [raw_tmp.ch_names[flat_idx]]


def test_bad_by_flat_criteria():
    """A channel that is zero most of the time is flat, a very weak one is not."""
    data = np.random.default_rng(0).normal(scale=1e-5, size=(6, 3000))
    # Mostly zero, so the MAD is zero, but the SD is about 1e-6 V
    data[1] = 0
    data[1, ::100] = 1e-5
    # Weak, but above the threshold
    data[2] *= 1e-8
    raw = mne.io.RawArray(data, mne.create_info(6, 200, "eeg"))
    nd = NoisyChannels(raw, do_detrend=False)
    assert nd.bad_by_flat == ["1"]


def test_bad_by_deviation(raw_tmp):
    """Test detection of channels with relatively high or low amplitudes."""
    # Set scaling factors for high and low deviation test channels
    low_dev_factor = 0.1
    high_dev_factor = 4.0

    # Make the signal for a random channel have a very high amplitude
    n_chans = raw_tmp.get_data().shape[0]
    high_dev_idx = int(rng.integers(0, n_chans, 1)[0])
    raw_tmp._data[high_dev_idx, :] *= high_dev_factor

    # Test detection of abnormally high-amplitude channels
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_deviation()
    assert nd.bad_by_deviation == [raw_tmp.ch_names[high_dev_idx]]

    # Make the signal for a different channel have a very low amplitude
    low_dev_idx = (high_dev_idx - 1) if high_dev_idx > 0 else 1
    raw_tmp._data[low_dev_idx, :] *= low_dev_factor

    # Test detection of abnormally low-amplitude channels
    # NOTE: The default z-score threshold (5.0) is too strict to allow detection
    # of abnormally low-amplitude channels in some datasets. Using a relaxed Z
    # threshold of 3.29 (p < 0.001, two-tailed) until a better solution is found.
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_deviation(deviation_threshold=3.29)
    bad_by_dev_idx = [low_dev_idx, high_dev_idx]
    assert nd.bad_by_deviation == [raw_tmp.ch_names[i] for i in bad_by_dev_idx]


def test_bad_by_hf_noise(raw_tmp):
    """Test detection of channels with high-frequency noise."""
    # Add some noise between 70 & 80 Hz to the signal of a random channel
    n_chans = raw_tmp.get_data().shape[0]
    hf_noise_idx = int(rng.integers(0, n_chans, 1)[0])
    hf_noise = _generate_signal(70, 80, raw_tmp.times, 5) * 10
    raw_tmp._data[hf_noise_idx, :] += hf_noise

    # Test detection of channels with high-frequency noise
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_hfnoise()
    assert nd.bad_by_hf_noise == [raw_tmp.ch_names[hf_noise_idx]]

    # Test lack of high-frequency noise detection when sample rate < 100 Hz
    raw_tmp.resample(80)  # downsample from 160 Hz to 80 Hz
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_hfnoise()
    assert len(nd.bad_by_hf_noise) == 0
    assert nd._extra_info["bad_by_hf_noise"]["median_channel_noisiness"] == 0
    assert nd._extra_info["bad_by_hf_noise"]["channel_noisiness_sd"] == 1


def test_bad_by_hf_noise_at_100_hz():
    """At 100 Hz, the signal contains nothing above 50 Hz to judge."""
    data = np.random.default_rng(0).normal(scale=1e-5, size=(8, 3000))
    raw = mne.io.RawArray(data, mne.create_info(8, 100, "eeg"))
    nd = NoisyChannels(raw, do_detrend=False)
    nd.find_bad_by_hfnoise()
    assert nd.bad_by_hf_noise == []


def test_bad_by_hf_noise_nan_noisiness():
    """A single NaN noisiness value must not make noise_sd NaN for all channels."""
    local_rng = np.random.default_rng(0)
    n_chans, n_times = 16, 250 * 20
    # Use power-of-two quanta so EEG00 equals the exact average reference.
    common = local_rng.integers(-100, 100, size=n_times) * (2.0**-20)
    data = np.zeros((n_chans, n_times))
    for i in range(1, n_chans - 1, 2):
        delta = local_rng.integers(-50, 50, size=n_times) * (2.0**-20)
        data[i] = common + delta
        data[i + 1] = common - delta
    data[0] = common
    data[-1] = common
    ch_names = [f"EEG{i:02d}" for i in range(n_chans)]
    raw = mne.io.RawArray(data, mne.create_info(ch_names, 250.0, "eeg"), verbose=False)

    nd = NoisyChannels(raw, do_detrend=False, average_reference=True)
    nd.find_bad_by_hfnoise()

    assert nd.bad_by_hf_noise == ["EEG00", f"EEG{n_chans - 1:02d}"]
    assert np.isfinite(nd._extra_info["bad_by_hf_noise"]["channel_noisiness_sd"])
    zscores = nd._extra_info["bad_by_hf_noise"]["hf_noise_zscores"]
    assert np.all(np.isfinite(zscores[1:-1]))


@pytest.mark.parametrize("average_reference", [False, True])
@pytest.mark.parametrize("n_flat", [4, 6, 7])
def test_single_window_dropout(average_reference, n_flat):
    """Dropouts depend on whole-window MAD, not a continuous flat stretch."""
    sfreq = 512
    time = np.arange(12 * sfreq) / sfreq
    signal = np.sin(2 * np.pi * 11 * time)
    noise = np.random.default_rng(5).normal(0, 0.15, (8, time.size))
    data = (signal + noise) * 1e-5
    start = 5 * sfreq
    portion = slice(start, start + sfreq)
    data[:n_flat, portion] = 2e-6
    # Every eighth sample differs; the window still has zero MAD.
    data[-1, portion] = 2e-6
    data[-1, start : start + sfreq : 8] = 8e-6
    raw = mne.io.RawArray(data, mne.create_info(8, sfreq, "eeg"))
    nd = NoisyChannels(raw, do_detrend=False, average_reference=average_reference)
    nd.find_bad_by_correlation()
    dropouts = nd._extra_info["bad_by_dropout"]["dropouts"]
    expected = np.zeros_like(dropouts)
    expected[:n_flat, 5] = expected[-1, 5] = 1
    np.testing.assert_array_equal(dropouts, expected)


def test_bad_by_dropout_after_filtering(raw_clean):
    """Detect a five-second dropout with the default high-pass detrending."""
    raw = raw_clean.copy()
    sfreq = int(raw.info["sfreq"])
    raw._data[0, 10 * sfreq : 15 * sfreq] = 0
    nd = NoisyChannels(raw)
    nd.find_bad_by_correlation()
    assert nd.bad_by_dropout == [raw.ch_names[0]]


@pytest.mark.parametrize("matlab_strict", [False, True])
def test_bad_by_dropout_threshold(raw_tmp, matlab_strict):
    """Test that near-zero stretches count as dropouts unless matlab_strict."""
    n_chans, n_samples = raw_tmp.get_data().shape
    dropout_idx = int(rng.integers(0, n_chans, 1)[0])
    x1, x2 = (int(n_samples / 10), int(2 * n_samples / 10))
    raw_tmp._data[dropout_idx, x1:x2] = rng.normal(scale=1e-17, size=x2 - x1)

    nd = NoisyChannels(raw_tmp, do_detrend=False, matlab_strict=matlab_strict)
    nd.find_bad_by_correlation()
    expected = [] if matlab_strict else [raw_tmp.ch_names[dropout_idx]]
    assert nd.bad_by_dropout == expected


def test_bad_by_correlation(raw_tmp):
    """Test detection of channels that correlate poorly with others."""
    # Replace a random channel's signal with uncorrelated values
    n_chans, n_samples = raw_tmp.get_data().shape
    low_corr_idx = int(rng.integers(0, n_chans, 1)[0])
    raw_tmp._data[low_corr_idx, :] = _generate_signal(10, 30, raw_tmp.times, 5)

    # Test detection of channels that correlate poorly with others
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_correlation()
    assert nd.bad_by_correlation == [raw_tmp.ch_names[low_corr_idx]]

    # Add a channel with dropouts to see if correlation detection still works
    dropout_idx = (low_corr_idx - 1) if low_corr_idx > 0 else 1
    x1, x2 = (int(n_samples / 10), int(2 * n_samples / 10))
    raw_tmp._data[dropout_idx, x1:x2] = 0  # flatten 10% of signal

    # Re-test detection of channels that correlate poorly with others
    # (only new bad-by-correlation channel should be dropout)
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_correlation()
    assert raw_tmp.ch_names[low_corr_idx] in nd.bad_by_correlation
    assert len(nd.bad_by_correlation) <= 2


def test_correlation_values_and_thresholds():
    """The maximum correlations of sine waves are known for each window.

    Sine waves with different whole-number frequencies are uncorrelated within
    windows of one second, so mixing two of them sets the correlation.
    """
    sfreq, n_windows = 200, 50
    time = np.arange(int((n_windows + 0.5) * sfreq)) / sfreq
    window = np.arange(time.size) // sfreq

    def mixture(corr, freq):
        other = np.sqrt(1 - corr**2) * np.sin(2 * np.pi * freq * time)
        return corr * np.sin(2 * np.pi * 10 * time) + other

    data = np.tile(np.sin(2 * np.pi * 10 * time), (8, 1))
    data[0] = np.where(window == 49, mixture(0.35, 15), data[0])
    data[1] = mixture(0.45, 20)
    data[2] *= -1
    raw = mne.io.RawArray(1e-5 * data, mne.create_info(8, sfreq, "eeg"))
    nd = NoisyChannels(raw, do_detrend=False)

    nd.find_bad_by_correlation()
    expected = np.ones((8, n_windows))
    expected[0, 49] = 0.35
    expected[1] = 0.45
    actual = nd._extra_info["bad_by_correlation"]["max_correlations"]
    np.testing.assert_allclose(actual, expected, atol=0.01)
    # One of 50 windows is more than the allowed 1 %
    assert nd.bad_by_correlation == ["0"]

    nd.find_bad_by_correlation(correlation_secs=2.0)
    actual = nd._extra_info["bad_by_correlation"]["max_correlations"]
    assert actual.shape == (8, n_windows // 2)


def test_bad_by_SNR(raw_tmp):
    """Test detection of channels that have low signal-to-noise ratios."""
    # Replace a random channel's signal with uncorrelated values
    n_chans = raw_tmp.get_data().shape[0]
    low_snr_idx = int(rng.integers(0, n_chans, 1)[0])
    raw_tmp._data[low_snr_idx, :] = _generate_signal(10, 30, raw_tmp.times, 5)

    # Add some high-frequency noise to the uncorrelated channel
    hf_noise = _generate_signal(70, 80, raw_tmp.times, 5) * 10
    raw_tmp._data[low_snr_idx, :] += hf_noise

    # Test detection of channels with a low signal-to-noise ratio
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_SNR()
    assert nd.bad_by_SNR == [raw_tmp.ch_names[low_snr_idx]]


def test_bad_by_PSD(raw_tmp):
    """Test detection of channels with abnormal power spectral density."""
    # set scaling factors for high and low PSD test channels
    low_psd_factor = 0.05
    high_psd_factor = 20.0

    # make the signal for a random channel have very high power (high PSD)
    n_chans = raw_tmp.get_data().shape[0]
    high_psd_idx = int(rng.integers(0, n_chans, 1)[0])
    raw_tmp._data[high_psd_idx, :] *= high_psd_factor

    # test detection of abnormally high-PSD channels
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_PSD()
    assert raw_tmp.ch_names[high_psd_idx] in nd.bad_by_psd

    # verify that extra_info is populated correctly with band-based metrics
    extra = nd._extra_info["bad_by_psd"]
    assert "psd_zscore" in extra
    assert len(extra["psd_zscore"]) == n_chans
    # Check band power arrays
    assert "band_power_low" in extra
    assert "band_power_mid" in extra
    assert "band_power_high" in extra
    # Check per-band z-scores
    assert "zscore_low" in extra
    assert "zscore_mid" in extra
    assert "zscore_high" in extra
    # Check detection criteria flags
    assert "bad_by_band" in extra
    assert "bad_by_1f_violation" in extra
    assert "bad_by_ratio" in extra

    # make the signal for a different channel have very low power (low PSD)
    low_psd_idx = (high_psd_idx - 1) if high_psd_idx > 0 else 1
    raw_tmp._data[low_psd_idx, :] *= low_psd_factor

    # test detection of both abnormally high and low PSD channels
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_PSD()
    assert raw_tmp.ch_names[high_psd_idx] in nd.bad_by_psd
    assert (
        raw_tmp.ch_names[low_psd_idx] not in nd.bad_by_psd
    )  # the low PSD criterion was ommitted

    # verify that bad_by_psd is included in get_bads() output
    all_bads = nd.get_bads(as_dict=True)
    assert "bad_by_psd" in all_bads
    assert raw_tmp.ch_names[high_psd_idx] in all_bads["bad_all"]


def _make_scaled_raw(gains_db):
    """Make channels that differ only in their gain, given in dB."""
    signal = np.random.default_rng(0).normal(scale=1e-5, size=6000)
    data = 10 ** (np.asarray(gains_db)[:, np.newaxis] / 20) * signal
    return mne.io.RawArray(data, mne.create_info(len(data), 200, "eeg"))


def _band_noise(raw, freq):
    """Make noise around one frequency that is 30 dB stronger than the signal."""
    noise = np.random.default_rng(1).normal(scale=3e-4, size=raw.n_times)
    return mne.filter.filter_data(
        noise,
        raw.info["sfreq"],
        l_freq=freq - 1,
        h_freq=freq + 1,
        l_trans_bandwidth=1,
        h_trans_bandwidth=1,
    )


def test_bad_by_PSD_threshold():
    """A gain shifts the log spectrum by a constant, so the z-scores are known."""
    gains_db = np.r_[np.linspace(-1, 1, 17), 2.78, 2.97, -3.2]
    deviations = gains_db - np.median(gains_db)
    expected = deviations / (1.4826 * np.median(np.abs(deviations)))
    assert 2.9 < expected[17] < 3 < expected[18] < 3.2

    nd = NoisyChannels(_make_scaled_raw(gains_db), do_detrend=False)
    nd.find_bad_by_PSD()
    for band in ("low", "mid", "high"):
        actual = nd._extra_info["bad_by_psd"][f"zscore_{band}"]
        np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert nd.bad_by_psd == ["18"]


@pytest.mark.parametrize("freq", [13, 17, 42])
def test_bad_by_PSD_each_band(freq):
    """Excess power in any one of the three bands is enough."""
    raw = _make_scaled_raw(np.linspace(-1, 1, 17))
    raw._data[8] += _band_noise(raw, freq)
    nd = NoisyChannels(raw, do_detrend=False)
    nd.find_bad_by_PSD()
    assert nd.bad_by_psd == ["8"]


def test_find_all_bads_options():
    """PSD is left out in strict mode, and correlation can be switched off."""
    raw = _make_scaled_raw(np.linspace(-1, 1, 18))
    raw._data[8] += _band_noise(raw, 28)
    raw._data[17] = np.random.default_rng(2).normal(scale=1e-5, size=raw.n_times)

    def find(matlab_strict=False, **kwargs):
        nd = NoisyChannels(raw, do_detrend=False, matlab_strict=matlab_strict)
        nd.find_all_bads(ransac=False, **kwargs)
        return nd

    nd = find()
    assert "8" in nd.bad_by_psd
    assert "17" in nd.bad_by_correlation
    assert find(matlab_strict=True).bad_by_psd == []
    assert find(correlation=False).bad_by_correlation == []


def test_bad_by_PSD_1f_violation(raw_tmp):
    """Test detection of channels violating the 1/f spectral profile."""
    n_chans = raw_tmp.get_data().shape[0]
    bad_idx = int(rng.integers(0, n_chans, 1)[0])

    # Replace channel with high-frequency dominated signal (violates 1/f)
    # Normal EEG has more power in low frequencies than high frequencies
    # This channel will have more power in 30-45 Hz than in 1-15 Hz
    high_freq_signal = _generate_signal(32, 44, raw_tmp.times, fcount=10)
    raw_tmp._data[bad_idx, :] = high_freq_signal * 50  # Strong high-freq signal

    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_PSD()

    # Channel should be flagged due to 1/f violation
    assert raw_tmp.ch_names[bad_idx] in nd.bad_by_psd

    # Verify the 1/f violation was detected
    extra = nd._extra_info["bad_by_psd"]
    # Find the index in usable channels (convert boolean mask to int indices)
    usable_int_idx = np.where(nd.usable_idx)[0]
    usable_names = [raw_tmp.ch_names[i] for i in usable_int_idx]
    if raw_tmp.ch_names[bad_idx] in usable_names:
        usable_pos = usable_names.index(raw_tmp.ch_names[bad_idx])
        assert extra["bad_by_1f_violation"][usable_pos]


@pytest.mark.parametrize("sfreq", [160, 2500])
@pytest.mark.parametrize("fmax", [40.0, 45.0])
def test_bad_by_PSD_1f_violation_margin(sfreq, fmax):
    """The high band must be more than 8 dB above the low band."""
    noise = np.random.default_rng(1).normal(scale=1e-5, size=30 * sfreq)
    high = mne.filter.filter_data(noise, sfreq, 30, None)
    # Scaling the high band by 10 ** (dB / 20) raises its log power by that many dB
    expected_db = np.array([0, 5, 11])
    gains = 10 ** (expected_db / 20) - 1
    data = noise + gains[:, np.newaxis] * high
    raw = mne.io.RawArray(data, mne.create_info(len(data), sfreq, "eeg"))

    nd = NoisyChannels(raw, do_detrend=False)
    nd.find_bad_by_PSD(fmax=fmax)
    extra = nd._extra_info["bad_by_psd"]
    diff_db = extra["band_power_high"] - extra["band_power_low"]
    np.testing.assert_allclose(diff_db - diff_db[0], expected_db, atol=0.5)
    np.testing.assert_array_equal(extra["bad_by_1f_violation"], [False, False, True])


def test_find_bad_by_ransac(raw_tmp):
    """Test the RANSAC component of NoisyChannels."""
    # Set a consistent random seed for all RANSAC runs
    ransac_rng = 435656

    # RANSAC identifies channels that go bad together and are highly correlated.
    # Inserting highly correlated signal in channels 0 through 6 at 30 Hz
    raw_tmp._data[0:6, :] = _generate_signal(30, 30, raw_tmp.times)

    corr = []
    raw_tmp.info["bads"] = ["Pz"]
    for matlab_strict in (False, True):
        nd = NoisyChannels(
            raw_tmp,
            do_detrend=False,
            random_state=ransac_rng,
            matlab_strict=matlab_strict,
        )
        nd.find_bad_by_ransac()
        assert nd.bad_by_ransac == raw_tmp.ch_names[0:6]
        corr.append(nd._extra_info["bad_by_ransac"]["ransac_correlations"])
    assert not np.allclose(*corr)

    # Ensure that RANSAC doesn't change random state if in MATLAB-strict mode
    rng = np.random.RandomState(ransac_rng)
    init_state = rng.get_state()[2]
    nd = NoisyChannels(raw_tmp, do_detrend=False, random_state=rng, matlab_strict=True)
    nd.find_bad_by_ransac()
    assert rng.get_state()[2] == init_state

    # Test calling the find_bad_by_ransac function directly
    chn_pos = np.stack([ch["loc"][0:3] for ch in raw_tmp.info["chs"]])
    bads, corr = find_bad_by_ransac(
        raw_tmp._data, raw_tmp.info["sfreq"], raw_tmp.info["ch_names"], chn_pos, []
    )


@pytest.mark.parametrize("matlab_strict", [False, True])
def test_ransac_with_generator(montage, matlab_strict):
    """RANSAC accepts a NumPy Generator, and only changes it in default mode."""
    rng = np.random.default_rng(1)
    state = rng.bit_generator.state
    nd = NoisyChannels(
        simulate_eeg(montage), random_state=rng, matlab_strict=matlab_strict
    )
    nd.find_bad_by_ransac()
    assert nd.ransac_performed
    assert (rng.bit_generator.state == state) == matlab_strict


def test_ransac_leaves_out_dropout_channels(montage):
    """A channel with dropouts has no more influence than one never recorded."""
    raw = simulate_eeg(montage)
    flat_ch, bad_ch = raw.ch_names[0], raw.ch_names[11]
    raw._data[0] = 0

    nd = NoisyChannels(raw, do_detrend=False, random_state=1)
    nd.bad_by_dropout = [bad_ch]
    # The sample size is a proportion of all channels that are not flat
    nd.find_bad_by_ransac(sample_prop=8 / 31)
    corr = nd._extra_info["bad_by_ransac"]["ransac_correlations"]

    raw_dropped = raw.copy().drop_channels([flat_ch, bad_ch])
    nd_dropped = NoisyChannels(raw_dropped, do_detrend=False, random_state=1)
    nd_dropped.find_bad_by_ransac(sample_prop=8 / 30)
    expected = nd_dropped._extra_info["bad_by_ransac"]["ransac_correlations"]
    np.testing.assert_allclose(np.delete(corr, [0, 11], axis=1), expected, atol=1e-6)


def test_find_bad_by_ransac_err(raw_tmp):
    """Test error handling in the `find_bad_by_ransac` method."""
    # Set n_samples very very high to trigger a memory error
    n_samples = int(1e100)
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    with pytest.raises(MemoryError):
        nd.find_bad_by_ransac(n_samples=n_samples)

    # Set n_samples to a float to trigger a type error
    n_samples = 35.5
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    with pytest.raises(TypeError):
        nd.find_bad_by_ransac(n_samples=n_samples)


def test_ransac_skipped_with_few_channels(raw_tmp, caplog):
    """If too few good channels are left, warn and record it in the results."""
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_ransac()
    assert nd.ransac_performed
    nd.bad_by_ransac = ["Cz"]
    nd.bad_by_deviation = raw_tmp.ch_names
    nd.find_bad_by_ransac()
    assert "Skipping RANSAC. Too many noisy channels" in caplog.text
    assert not nd.ransac_performed
    assert nd.bad_by_ransac == []

    raw_tmp._data[:51] = 0  # 13 channels left, 25% of them are 3
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    nd.find_bad_by_ransac()
    assert "Skipping RANSAC. Too few channels" in caplog.text
    assert not nd.ransac_performed


@pytest.mark.parametrize("matlab_strict", [False, True])
def test_ransac_measures_from_head_center(raw_tmp, matlab_strict):
    """The origin of the coordinates only matters in MATLAB-strict mode."""
    raw_tmp._data[0] = 0  # channels that are not used may lack a position
    positions = np.array([ch["loc"][:3] for ch in raw_tmp.info["chs"]])
    positions *= 0.095 / np.linalg.norm(positions, axis=1, keepdims=True)
    positions[0] = np.nan
    stored = positions + [0, 0, 0.045]
    for ch, position in zip(raw_tmp.info["chs"], stored, strict=True):
        ch["loc"][:3] = position

    nd = NoisyChannels(raw_tmp, do_detrend=False, matlab_strict=matlab_strict)
    with mock.patch(
        "pyprep.find_noisy_channels.find_bad_by_ransac", wraps=find_bad_by_ransac
    ) as ransac:
        nd.find_bad_by_ransac()
    expected = stored if matlab_strict else positions
    np.testing.assert_allclose(ransac.call_args.args[3], expected[1:], atol=1e-5)


@pytest.mark.parametrize("matlab_strict, sample_size", [(False, 4), (True, 5)])
def test_ransac_sample_size_rounding(raw_tmp, matlab_strict, sample_size):
    """25% of 18 channels are 5 channels in MATLAB, and 4 in Python."""
    raw_tmp.pick(raw_tmp.ch_names[:18])
    corrs = []
    for sample_prop in (0.25, sample_size / 18):
        nd = NoisyChannels(
            raw_tmp, do_detrend=False, random_state=1, matlab_strict=matlab_strict
        )
        nd.find_bad_by_ransac(sample_prop=sample_prop)
        corrs.append(nd._extra_info["bad_by_ransac"]["ransac_correlations"])
    np.testing.assert_array_equal(*corrs)


# Tests for reject_by_annotation functionality


def test_reject_by_annotation_omit(raw_tmp):
    """Exactly the samples outside of BAD segments are analyzed."""
    sfreq = raw_tmp.info["sfreq"]
    raw_tmp.set_annotations(
        mne.Annotations([0, 20, 40], [10, 5, 5], ["BAD_start", "bad_middle", "T1"])
    )
    time = np.arange(raw_tmp.n_times) / sfreq
    keep = (time >= 10) & ~((time >= 20) & (time < 25))

    nd = NoisyChannels(raw_tmp, do_detrend=False, reject_by_annotation="omit")
    np.testing.assert_array_equal(nd.EEGData, raw_tmp.get_data()[:, keep])
    assert nd.n_samples == keep.sum()
    assert nd.n_samples_original == raw_tmp.n_times

    nd = NoisyChannels(raw_tmp, do_detrend=False, reject_by_annotation=None)
    np.testing.assert_array_equal(nd.EEGData, raw_tmp.get_data())


def test_reject_by_annotation_invalid(raw_tmp):
    """Test that invalid reject_by_annotation values raise ValueError."""
    with pytest.raises(ValueError, match="reject_by_annotation must be"):
        NoisyChannels(raw_tmp, do_detrend=False, reject_by_annotation="invalid")

    with pytest.raises(ValueError, match="reject_by_annotation must be"):
        NoisyChannels(raw_tmp, do_detrend=False, reject_by_annotation="skip")


# Tests for average_reference functionality


def test_average_reference(raw_tmp):
    """Test that only usable channels are re-referenced, to their own average."""
    flat_ch, nan_ch, manual_ch = raw_tmp.ch_names[:3]
    raw_tmp._data[0, :] = 0
    raw_tmp._data[1, 3] = np.nan
    raw_tmp._data[2, :] *= 1e3

    nd = NoisyChannels(
        raw_tmp, do_detrend=False, bad_by_manual=[manual_ch], average_reference=True
    )

    # Flat and NaN channels are detected on the data as passed
    assert nd.bad_by_flat == [flat_ch]
    assert nd.bad_by_nan == [nan_ch]
    usable = raw_tmp.get_data(picks=raw_tmp.ch_names[3:])
    np.testing.assert_allclose(nd.EEGData, usable - usable.mean(axis=0))


def test_average_reference_ignores_unusable_channel_content(raw_tmp):
    """Test that results do not depend on the signal in a manually marked channel."""
    manual_ch = raw_tmp.ch_names[0]
    raw_noisy = raw_tmp.copy()
    raw_noisy._data[0, :] = rng.normal(scale=1e-3, size=raw_tmp.n_times)

    bads = []
    for raw in (raw_tmp, raw_noisy):
        nd = NoisyChannels(
            raw,
            do_detrend=False,
            ransac=False,
            bad_by_manual=[manual_ch],
            average_reference=True,
        )
        nd.find_all_bads()
        bads.append(nd.get_bads(as_dict=True))
    assert bads[0] == bads[1]


def test_average_reference_default_off(raw_tmp):
    """Test that the data are not re-referenced by default."""
    nd = NoisyChannels(raw_tmp, do_detrend=False)
    assert nd.average_reference is False
    np.testing.assert_array_equal(nd.EEGData, raw_tmp.get_data())


def test_average_reference_matlab_strict(raw_tmp, caplog):
    """Test that average_reference is ignored with a warning in matlab_strict mode."""
    with caplog.at_level(logging.WARNING, logger="pyprep"):
        nd = NoisyChannels(
            raw_tmp, do_detrend=False, matlab_strict=True, average_reference=True
        )
    assert "average_reference is not available in MATLAB PREP" in caplog.text
    assert nd.average_reference is False
    np.testing.assert_array_equal(nd.EEGData, raw_tmp.get_data())


def test_average_reference_too_few_usable(raw_tmp, caplog):
    """Test that a single usable channel is not referenced to itself."""
    raw_two = raw_tmp.copy().pick(raw_tmp.ch_names[:2])
    with caplog.at_level(logging.WARNING, logger="pyprep"):
        nd = NoisyChannels(
            raw_two,
            do_detrend=False,
            bad_by_manual=[raw_two.ch_names[0]],
            average_reference=True,
        )
    assert "Not average referencing" in caplog.text
    np.testing.assert_array_equal(nd.EEGData, raw_two.get_data(picks=[1]))


def test_average_reference_invalid(raw_tmp):
    """Test that a non-boolean average_reference is rejected."""
    with pytest.raises(AssertionError, match="average_reference must be boolean"):
        NoisyChannels(raw_tmp, do_detrend=False, average_reference="yes")


def _make_nan_raw():
    rng = np.random.default_rng(0)
    montage = mne.channels.make_standard_montage("spherical_1005")
    ch_names = montage.ch_names[:32]
    n_times = 250 * 120
    common = rng.standard_normal(n_times)
    data = (common + 0.5 * rng.standard_normal((32, n_times))) * 1e-5
    raw = mne.io.RawArray(data, mne.create_info(ch_names, 250.0, "eeg"))
    raw.set_montage(montage)
    return raw


def test_nan_in_bad_annotations_with_detrend():
    """NaNs inside BAD segments must not spread through detrending (omit)."""
    raw = _make_nan_raw()
    raw._data[:, 15000:15500] = np.nan  # gap across all channels
    raw.set_annotations(mne.preprocessing.annotate_nan(raw))
    orig = raw.get_data().copy()

    nd = NoisyChannels(raw, do_detrend=True, reject_by_annotation="omit")
    assert nd.n_chans_new == 32
    assert not np.isnan(nd.EEGData).any()
    assert nd.bad_by_nan == []
    np.testing.assert_array_equal(raw.get_data(), orig)  # input untouched

    # NaNs outside BAD segments are still detected
    raw._data[3, 20000:20100] = np.nan
    nd = NoisyChannels(raw, do_detrend=True, reject_by_annotation="omit")
    assert nd.bad_by_nan == [raw.ch_names[3]]


def test_omit_detrends_inside_edge_without_crossing_boundaries():
    """EDGE samples are retained, so they too need independent detrending."""
    raw = _make_nan_raw().crop(tmin=10, tmax=40)
    # MNE rounds the end at sample 3750.5 to 3750 relative to the cropped raw.
    raw.set_annotations(mne.Annotations([5], [10.002], ["EDGE boundary"]))
    raw._data[:, 1250:3750] += 1e-3
    data = raw.get_data()

    nd = NoisyChannels(raw, reject_by_annotation="omit")
    for span in (slice(0, 1250), slice(1250, 3750), slice(3750, None)):
        expected = removeTrend(data[:, span], 250)
        np.testing.assert_allclose(nd.EEGData[:, span], expected, atol=1e-15)
    assert nd.raw_mne.annotations == raw.annotations


def test_omit_detrend_matches_without_annotations():
    """Without BAD annotations, the "omit" detrend equals removeTrend."""
    raw = _make_nan_raw()
    nd_omit = NoisyChannels(raw, do_detrend=True, reject_by_annotation="omit")
    nd_none = NoisyChannels(raw, do_detrend=True, reject_by_annotation=None)
    np.testing.assert_allclose(nd_omit.EEGData, nd_none.EEGData)


def test_omit_detrend_ignores_data_in_bad_segments():
    """Data inside BAD segments does not leak into the retained data (omit)."""
    raw = _make_nan_raw()
    raw.set_annotations(mne.Annotations([60.0], [2.0], ["BAD_artifact"]))
    nd_clean = NoisyChannels(raw, do_detrend=True, reject_by_annotation="omit")

    raw._data[:, 15050:15450] += 1e-2
    nd_artifact = NoisyChannels(raw, do_detrend=True, reject_by_annotation="omit")
    np.testing.assert_array_equal(nd_artifact.EEGData, nd_clean.EEGData)


def test_bad_by_manual_unknown_channel(raw_tmp, caplog):
    """A misspelled channel is ignored with a warning, the others are used."""
    nd = NoisyChannels(raw_tmp, do_detrend=False, bad_by_manual=["Pz", "CZ"])
    assert "unknown channels in bad_by_manual: {'CZ'}" in caplog.text
    assert nd.bad_by_manual == ["Pz"]


def test_dropout_without_correlation(raw_tmp):
    """Switching off correlation must not switch off dropout detection."""
    n_samples = raw_tmp.n_times
    raw_tmp._data[5, n_samples // 10 : n_samples // 5] = 0
    raw_tmp._data[8] = _generate_signal(10, 30, raw_tmp.times, 5)

    nd = NoisyChannels(raw_tmp, do_detrend=False, ransac=False)
    nd.find_all_bads()
    assert raw_tmp.ch_names[8] in nd.bad_by_correlation

    nd = NoisyChannels(raw_tmp, do_detrend=False, ransac=False, correlation=False)
    nd.find_all_bads()
    assert nd.bad_by_dropout == [raw_tmp.ch_names[5]]
    assert nd.bad_by_correlation == []


@pytest.mark.parametrize(("n_samples", "n_windows"), [(2500, 9), (2501, 10)])
def test_correlation_window_count(n_samples, n_windows):
    """Examine ``length(1:250:(n_samples - 250))`` windows, as MATLAB PREP does."""
    data = np.random.default_rng(0).normal(scale=1e-5, size=(16, n_samples))
    raw = mne.io.RawArray(data, mne.create_info(16, 250, "eeg"))
    nd = NoisyChannels(raw, do_detrend=False)
    nd.find_bad_by_correlation()
    correlations = nd._extra_info["bad_by_correlation"]["max_correlations"]
    assert correlations.shape == (16, n_windows)


def test_bad_by_PSD_low_sample_rate():
    """Below 90 Hz, the high band ends at half the sampling rate."""
    rng = np.random.default_rng(3)
    signal = rng.normal(scale=1e-5, size=1600)
    raw = mne.io.RawArray(np.tile(signal, (16, 1)), mne.create_info(16, 80, "eeg"))
    raw._data += rng.normal(scale=1e-6, size=raw._data.shape)
    noise = rng.normal(scale=1e-4, size=1600)
    raw._data[4] += mne.filter.filter_data(noise, 80, 30, None)
    nd = NoisyChannels(raw, do_detrend=False, ransac=False)
    nd.find_all_bads()
    assert nd.bad_by_psd == [raw.ch_names[4]]
