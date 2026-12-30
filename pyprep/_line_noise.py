"""Adaptive subtraction of known line-noise sinusoids.

Adapted from mnextend (https://github.com/cbrnr/mnextend, commit 9758d5d1;
PRs #9, #19, #21), licensed under the BSD 3-Clause License:

© MNEXTEND developers
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

# Authors: The MNEXTEND developers, The PyPREP developers
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

# Keep temporary window arrays bounded for long, high-density recordings. The output
# itself necessarily has the size of the input data.
_MAX_WORKING_SET_BYTES = 64 * 1024**2
_MAX_WINDOW_BATCH_SIZE = 32


def _remove_line_noise(
    data,
    sfreq,
    line_freq,
    *,
    include_harmonics=False,
    window_length=10.0,
    overlap=0.5,
):
    """Subtract fitted line-noise sinusoids from 2-D EEG data.

    Parameters
    ----------
    data : np.ndarray, shape (n_channels, n_times)
        Continuous EEG data to clean.
    sfreq : float
        Sampling frequency in Hz.
    line_freq : float | array-like of float
        Line frequency or frequencies in Hz. Every value must be strictly between
        zero and the Nyquist frequency.
    include_harmonics : bool
        If ``True``, fit every positive integer harmonic below Nyquist in addition
        to the supplied frequencies. Defaults to ``False``.
    window_length : float
        Regression-window duration in seconds. Defaults to ``10.0``.
    overlap : float
        Fractional overlap between successive regression windows, in ``[0, 1)``.
        Defaults to ``0.5``.

    Returns
    -------
    cleaned : np.ndarray, shape (n_channels, n_times)
        Cleaned data array.
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError("data must be a 2-D array of shape (n_channels, n_times).")

    sfreq = _validate_real_scalar(sfreq, "sfreq", positive=True)
    frequencies = _prepare_frequencies(line_freq, sfreq, include_harmonics)
    window_length = _validate_real_scalar(window_length, "window_length", positive=True)
    window_samples = min(int(np.rint(window_length * sfreq)), data.shape[1])
    if window_samples < 2:
        raise ValueError(
            "window_length and sfreq must yield at least two samples per window."
        )

    overlap = _validate_real_scalar(overlap, "overlap")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be greater than or equal to 0 and less than 1.")
    hop = int(np.rint(window_samples * (1 - overlap)))
    if hop < 1:
        raise ValueError("overlap leaves fewer than one sample between window starts.")

    line_basis = _line_basis(window_samples, sfreq, frequencies)
    if line_basis is None:
        raise ValueError(
            "The requested frequencies are not independently estimable with this "
            "window_length and sfreq."
        )
    q_factor, sinusoids = line_basis

    if data.shape[0] == 0:
        return data.copy()

    window = np.hanning(window_samples + 2)[1:-1]
    starts = _window_starts(data.shape[1], window_samples, hop)
    return _remove_windows(data, q_factor, sinusoids, starts, window)


def _can_fit_sinusoids(n_samples, sfreq, frequencies, *, window_length=10.0):
    """Return whether a segment has enough samples to estimate all line sinusoids."""
    min_samples = 2 * len(frequencies) + 1
    if n_samples < min_samples:
        return False
    window_samples = min(int(np.rint(window_length * sfreq)), n_samples)
    if window_samples < min_samples:
        return False
    return _line_basis(window_samples, sfreq, frequencies) is not None


def _validate_real_scalar(value, name, *, positive=False):
    """Return a finite real scalar, optionally requiring it to be positive."""
    scalar = np.asarray(value)
    if scalar.ndim != 0 or scalar.dtype.kind not in "fiu" or scalar.dtype.kind == "b":
        raise TypeError(f"{name} must be a real scalar.")
    result = float(scalar)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    if positive and result <= 0:
        raise ValueError(f"{name} must be greater than 0.")
    return result


def _prepare_frequencies(line_freq, sfreq, include_harmonics=False):
    """Validate frequencies and optionally expand their valid harmonics."""
    if not isinstance(include_harmonics, (bool, np.bool_)):
        raise TypeError("include_harmonics must be a boolean.")

    values = np.asarray(line_freq)
    if values.ndim == 0:
        values = values.reshape(1)
    if values.ndim != 1 or values.dtype.kind not in "fiu" or values.dtype.kind == "b":
        raise TypeError("line_freq must be a real scalar or one-dimensional array.")
    if values.size == 0:
        raise ValueError("line_freq must contain at least one frequency.")

    fundamentals = values.astype(float, copy=False)
    if not np.isfinite(fundamentals).all():
        raise ValueError("line_freq must contain only finite values.")
    nyquist = sfreq / 2
    if np.any(fundamentals <= 0) or np.any(fundamentals >= nyquist):
        raise ValueError("line_freq values must be greater than 0 and below Nyquist.")

    frequencies = np.unique(fundamentals)
    if include_harmonics:
        max_frequency = np.nextafter(nyquist, 0.0)
        frequencies = np.unique(
            np.concatenate(
                [
                    fundamental
                    * np.arange(1, int(np.floor(max_frequency / fundamental)) + 1)
                    for fundamental in frequencies
                ]
            )
        )
    return frequencies


def _make_basis(window_samples, sfreq, frequencies):
    """Construct the sinusoid design matrix for one window shape."""
    times = np.arange(window_samples, dtype=float) / sfreq
    angles = 2 * np.pi * times[:, np.newaxis] * frequencies
    return np.concatenate((np.sin(angles), np.cos(angles)), axis=1)


def _line_basis(window_samples, sfreq, frequencies):
    """Return matrices to fit the sinusoids jointly with an offset, or ``None``.

    The sinusoids are demeaned and orthonormalized, yielding ``q_factor``. For
    data ``y``, the least-squares sinusoidal fit in the joint model with a
    constant offset is ``(y @ q_factor) @ sinusoids.T``, so the constant offset
    is fitted without being subtracted. ``None`` indicates that the sinusoids
    are not independently estimable.
    """
    basis = _make_basis(window_samples, sfreq, frequencies)
    demeaned = basis - basis.mean(axis=0)
    q_factor, r_factor = np.linalg.qr(demeaned, mode="reduced")
    if np.linalg.matrix_rank(r_factor) != basis.shape[1]:
        return None
    # demeaned = q_factor @ r with r = q_factor.T @ basis, so coefficients c of
    # q_factor correspond to coefficients inv(r) @ c of the original sinusoids.
    sinusoids = np.linalg.solve(basis.T @ q_factor, basis.T).T
    return q_factor, sinusoids


def _window_starts(n_times, window_samples, hop):
    """Return starts for complete windows."""
    if n_times <= window_samples:
        return np.array([0])

    starts = np.arange(0, n_times - window_samples + 1, hop)
    final_start = n_times - window_samples
    if starts[-1] != final_start:
        starts = np.append(starts, final_start)
    return starts


def _remove_windows(data, q_factor, sinusoids, starts, window):
    """Fit all channels in bounded window/channel batches using a cached QR basis."""
    n_channels, n_times = data.shape
    window_samples = q_factor.shape[0]
    out_dtype = np.result_type(data.dtype, np.float64)
    clean = np.zeros((n_channels, n_times), dtype=out_dtype)
    weights = np.zeros(n_times, dtype=np.float64)
    for start in starts:
        stop = min(start + window_samples, n_times)
        weights[start:stop] += window[: stop - start]

    # Three arrays of this size are live at once: data, fitted data, and residuals.
    # Split first by windows and then by channels when this estimate is large.
    window_batch_size = min(_MAX_WINDOW_BATCH_SIZE, len(starts))
    channel_batch_size = max(
        1,
        _MAX_WORKING_SET_BYTES
        // (3 * window_batch_size * window_samples * out_dtype.itemsize),
    )
    sample_offsets = np.arange(window_samples)

    for first_window in range(0, len(starts), window_batch_size):
        batch_starts = starts[first_window : first_window + window_batch_size]
        sample_indices = batch_starts[:, np.newaxis] + sample_offsets
        for first_channel in range(0, n_channels, channel_batch_size):
            last_channel = min(first_channel + channel_batch_size, n_channels)
            segments = data[first_channel:last_channel, sample_indices]
            residuals = segments - (segments @ q_factor) @ sinusoids.T

            for window_index, start in enumerate(batch_starts):
                stop = min(start + window_samples, n_times)
                width = stop - start
                clean[first_channel:last_channel, start:stop] += (
                    residuals[:, window_index, :width] * window[:width]
                )

    return clean / weights
