"""Tests for adaptive sinusoidal line-noise removal.

Adapted from mnextend (BSD-3-Clause; see ``pyprep/_line_noise.py``).
"""

# Authors: The MNEXTEND developers, The PyPREP developers
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from pyprep import _line_noise
from pyprep._line_noise import _can_fit_sinusoids, _remove_line_noise


def _sinusoid_amplitude(data, sfreq, frequency):
    """Return the least-squares amplitude at one known frequency for each channel."""
    times = np.arange(data.shape[-1]) / sfreq
    basis = np.column_stack(
        (np.sin(2 * np.pi * frequency * times), np.cos(2 * np.pi * frequency * times))
    )
    coefficients, *_ = np.linalg.lstsq(basis, data.T, rcond=None)
    return np.linalg.norm(coefficients, axis=0)


@pytest.fixture
def synthetic_data():
    """Return smooth signal with stationary 50 Hz line noise and its harmonic."""
    sfreq = 500.0
    times = np.arange(int(12 * sfreq)) / sfreq
    clean = np.vstack(
        [
            0.8 * np.sin(2 * np.pi * 10 * times + phase)
            + 0.2 * np.sin(2 * np.pi * 23 * times - phase)
            for phase in (0.0, 0.4, 1.2)
        ]
    )
    line = np.vstack(
        [
            (1 + 0.2 * channel) * np.sin(2 * np.pi * 50 * times + 0.3 * channel)
            + 0.7 * np.cos(2 * np.pi * 100 * times + 0.2 * channel)
            for channel in range(clean.shape[0])
        ]
    )
    return clean + line, clean, sfreq


def test_harmonics_can_be_selected(synthetic_data):
    """Only requested frequencies are removed unless include_harmonics=True."""
    data, _, sfreq = synthetic_data
    clean_without = _remove_line_noise(
        data, sfreq, 50, include_harmonics=False, window_length=2
    )
    clean_with = _remove_line_noise(
        data, sfreq, 50, include_harmonics=True, window_length=2
    )

    assert np.max(_sinusoid_amplitude(clean_without, sfreq, 50)) < 1e-10
    assert np.max(_sinusoid_amplitude(clean_with, sfreq, 100)) < 1e-10
    assert np.min(_sinusoid_amplitude(clean_without, sfreq, 100)) > 0.65


@pytest.mark.parametrize(
    ("data", "sfreq", "line_freq", "kwargs", "exception", "match"),
    [
        (np.ones(10), 500, 50, {}, ValueError, "2-D array"),
        (np.ones((1, 10)), "500", 50, {}, TypeError, "sfreq"),
        (np.ones((1, 10)), np.nan, 50, {}, ValueError, "finite"),
        (np.ones((1, 10)), 0, 50, {}, ValueError, "greater than 0"),
        (np.ones((1, 10)), 500, True, {}, TypeError, "line_freq"),
        (np.ones((1, 10)), 500, np.nan, {}, ValueError, "finite"),
        (np.ones((1, 10)), 500, 0, {}, ValueError, "Nyquist"),
        (np.ones((1, 10)), 500, 250, {}, ValueError, "Nyquist"),
        (np.ones((1, 10)), 500, [], {}, ValueError, "at least one"),
        (np.ones((1, 10)), 500, 50, {"window_length": 0}, ValueError, "window_length"),
        (np.ones((1, 1)), 500, 50, {"window_length": 1}, ValueError, "two samples"),
        (np.ones((1, 10)), 500, 50, {"overlap": 1}, ValueError, "overlap"),
        (np.ones((1, 10)), 500, 50, {"overlap": 0.99}, ValueError, "fewer than one"),
        (np.ones((1, 10)), 500, 50, {"include_harmonics": "yes"}, TypeError, "boolean"),
        (
            np.ones((1, 10)),
            500,
            [50, 60],
            {"window_length": 0.003},
            ValueError,
            "independently estimable",
        ),
    ],
)
def test_invalid_inputs(data, sfreq, line_freq, kwargs, exception, match):
    """Invalid arguments raise informative TypeError or ValueError."""
    with pytest.raises(exception, match=match):
        _remove_line_noise(data, sfreq, line_freq, **kwargs)


def test_line_frequency_is_reduced_and_signal_preserved(synthetic_data):
    """Stationary line noise and its harmonic are removed without altering signal."""
    data, expected_clean, sfreq = synthetic_data
    before = data.copy()

    clean = _remove_line_noise(data, sfreq, [50, 100], window_length=2)

    np.testing.assert_array_equal(data, before)
    assert np.all(_sinusoid_amplitude(clean, sfreq, 50) < 1e-10)
    np.testing.assert_allclose(clean, expected_clean, atol=1e-10)


def test_nearby_sinusoid_is_preserved():
    """A sinusoid 2 Hz away from the line frequency is preserved."""
    sfreq = 500.0
    times = np.arange(int(4 * sfreq)) / sfreq
    nearby = 0.5 * np.sin(2 * np.pi * 48 * times)
    data = (nearby + np.sin(2 * np.pi * 50 * times))[np.newaxis, :]

    clean = _remove_line_noise(data, sfreq, 50, window_length=2)

    np.testing.assert_allclose(clean[0], nearby, atol=1e-10)


def test_overlap_add_avoids_window_boundary_artifacts():
    """Slow amplitude and phase drift is tracked smoothly across windows."""
    sfreq = 500.0
    times = np.arange(int(10 * sfreq)) / sfreq
    amplitude = 1 + 0.2 * np.sin(2 * np.pi * 0.02 * times)
    phase = 0.1 * np.sin(2 * np.pi * 0.015 * times)
    data = (amplitude * np.sin(2 * np.pi * 50 * times + phase))[np.newaxis, :]

    clean = _remove_line_noise(data, sfreq, 50, window_length=2, overlap=0.5)

    boundaries = np.arange(int(sfreq), clean.shape[-1], int(sfreq))
    assert np.max(np.abs(clean)) < 0.03
    assert np.max(np.abs(np.diff(clean[0])[boundaries - 1])) < 0.002


def test_short_data_and_non_divisible_trailing_window():
    """Recordings shorter than window_length and trailing partial hops both work."""
    sfreq = 500.0
    times = np.arange(100) / sfreq
    expected = 0.5 * np.sin(2 * np.pi * 10 * times)
    data = (expected + np.cos(2 * np.pi * 50 * times))[np.newaxis, :]
    clean_short = _remove_line_noise(data, sfreq, 50, window_length=10)
    np.testing.assert_allclose(clean_short[0], expected, atol=1e-12)

    times_odd = np.arange(1137) / sfreq
    expected_odd = 0.5 * np.sin(2 * np.pi * 10 * times_odd)
    data_odd = (expected_odd + np.sin(2 * np.pi * 50 * times_odd))[np.newaxis, :]
    clean_odd = _remove_line_noise(data_odd, sfreq, 50, window_length=1, overlap=0.5)
    np.testing.assert_allclose(clean_odd[0], expected_odd, atol=1e-10)


def test_empty_channel_array_returns_empty_copy():
    """Zero-channel 2-D input returns an empty array of matching shape."""
    data = np.empty((0, 100), dtype=float)
    clean = _remove_line_noise(data, 500.0, 50)
    assert clean.shape == (0, 100)
    assert clean is not data


def test_window_and_channel_batching_parity(synthetic_data, monkeypatch):
    """Chunking windows and channels produces identical results to a single batch."""
    data, _, sfreq = synthetic_data
    expected = _remove_line_noise(data, sfreq, [50, 100], window_length=2)

    monkeypatch.setattr(_line_noise, "_MAX_WINDOW_BATCH_SIZE", 2)
    monkeypatch.setattr(_line_noise, "_MAX_WORKING_SET_BYTES", 1)
    batched = _remove_line_noise(data, sfreq, [50, 100], window_length=2)

    np.testing.assert_allclose(batched, expected, rtol=0, atol=1e-14)


def test_non_integer_cycle_windows_and_dc_offset():
    """Non-integer-cycle windows remove pure sinusoids exactly and preserve DC."""
    for n_samples, sfreq, freqs, dc_offset in [
        (13, 250.0, [50.0, 60.0], 0.0),
        (37, 256.0, [50.0, 100.0], 0.0),
        (13, 250.0, [50.0], 0.0),
        (13, 250.0, [50.0, 60.0], 1e3),
        (37, 256.0, [50.0, 100.0], -250.0),
    ]:
        times = np.arange(n_samples, dtype=float) / sfreq
        line = sum(
            (idx + 1.0) * np.sin(2 * np.pi * f * times + 0.3 * idx)
            + (0.5 * idx + 0.7) * np.cos(2 * np.pi * f * times - 0.2 * idx)
            for idx, f in enumerate(freqs)
        )
        data = (dc_offset + line)[np.newaxis, :]
        cleaned = _remove_line_noise(data, sfreq, freqs, window_length=10.0)
        np.testing.assert_allclose(
            cleaned, np.full_like(data, dc_offset), rtol=0, atol=1e-12
        )


def test_can_fit_sinusoids_edge_cases():
    """_can_fit_sinusoids rejects too-short segments and too-short windows."""
    freqs = np.array([50.0])
    assert not _can_fit_sinusoids(2, 250.0, freqs)
    assert _can_fit_sinusoids(3, 250.0, freqs)
    assert not _can_fit_sinusoids(10, 250.0, freqs, window_length=0.004)
    assert not _can_fit_sinusoids(5, 250.0, np.array([50.0, 50.0]))
