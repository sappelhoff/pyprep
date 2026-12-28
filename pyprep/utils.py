"""Module contains frequently used functions dealing with channel lists."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import math
import warnings
from cmath import sqrt

import numpy as np
import scipy.interpolate
from mne.surface import _normalize_vectors
from numpy.polynomial.legendre import legval
from psutil import virtual_memory
from scipy import linalg
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import firwin, lfilter, lfilter_zi


def _union(list1, list2):
    return list(set(list1 + list2))


def _set_diff(list1, list2):
    return list(set(list1) - set(list2))


def _mat_round(x):
    """Round to the nearest whole number, and halves up like MATLAB."""
    return np.ceil(x) if x % 1 >= 0.5 else np.floor(x)


def _mat_quantile(arr, q, axis=None):
    """Calculate a quantile like MATLAB, ignoring NaN.

    NumPy treats the values as the whole population, and MATLAB as a sample.

    Parameters
    ----------
    arr : np.ndarray
        A 1-D or 2-D array.
    q : float
        The quantile, between 0 and 1.
    axis : int | None
        The axis to calculate the quantile along. If ``None`` (default), the whole array
        is used.

    Returns
    -------
    quantile : float | np.ndarray
        The quantile(s).
    """
    if len(arr) == 0:
        return np.nan
    arr_sorted = np.sort(arr, axis=axis)

    if arr_sorted.ndim > 2:
        raise ValueError(
            "Only 1D and 2D arrays are supported "
            f"(input has {arr_sorted.ndim} dimensions)"
        )

    if axis is None:
        arr_sorted = arr_sorted.reshape(-1, 1)
    else:
        arr_sorted = np.moveaxis(arr_sorted, axis, 0)

    # The only value if there is one, and NaN if there is none
    quantiles = arr_sorted[0, :]

    n = np.sum(np.isfinite(arr_sorted), axis=0)
    n_usable = n[n > 1]

    if np.any(n > 1):
        # MATLAB adjusts the quantile to the size of the sample
        q = np.asarray(q, dtype=np.float64)
        q_adj = ((q - 0.5) * n_usable / (n_usable - 1)) + 0.5

        exact_idx = (n_usable - 1) * np.clip(q_adj, 0, 1)
        pre_idx = np.floor(exact_idx).astype(np.int32)
        post_idx = np.ceil(exact_idx).astype(np.int32)

        axis_idx = np.arange(len(n))[n > 1]
        pre = arr_sorted[pre_idx, axis_idx]
        post = arr_sorted[post_idx, axis_idx]
        quantiles[n > 1] = pre + (post - pre) * (exact_idx - pre_idx)

    return quantiles[0] if quantiles.size == 1 else quantiles


def _mat_iqr(arr, axis=None):
    """Calculate the interquartile range like MATLAB, see :func:`_mat_quantile`."""
    return _mat_quantile(arr, 0.75, axis) - _mat_quantile(arr, 0.25, axis)


def _eeglab_create_highpass(cutoff, srate):
    """Create the high-pass FIR filter of EEGLAB's ``pop_eegfiltnew``.

    Parameters
    ----------
    cutoff : float
        The lower pass-band edge in Hz.
    srate : float
        The sampling rate in Hz.

    Returns
    -------
    filter : np.ndarray
        The filter coefficients.
    """
    TRANSITION_WIDTH_RATIO = 0.25
    HAMMING_CONSTANT = 3.3  # note: not entirely clear what this represents

    trans_bandwidth = cutoff if cutoff < 2 else cutoff * TRANSITION_WIDTH_RATIO
    order = HAMMING_CONSTANT / (trans_bandwidth / srate)
    order = int(np.ceil(order / 2) * 2)  # ensure order is even
    stop = cutoff - trans_bandwidth
    transition = (stop + cutoff) / srate

    N = order + 1
    filt = np.zeros(N)
    filt[N // 2] = 1
    filt -= firwin(N, transition, window="hamming")
    return filt


def _eeglab_fir_filter(data, filt):
    """Apply an FIR filter like EEGLAB's ``firfilt`` does for continuous data.

    Parameters
    ----------
    data : np.ndarray, shape(channels, times)
        The EEG data.
    filt : np.ndarray
        The filter coefficients.

    Returns
    -------
    filtered : np.ndarray, shape(channels, times)
        The filtered data.
    """
    frames_per_window = 2000
    group_delay = int((len(filt) - 1) / 2)
    n_samples = data.shape[1]
    n_windows = int(np.ceil((n_samples - group_delay) / frames_per_window))
    pad_len = min(group_delay, n_samples)

    # Pad the start with the first sample
    start_pad_idx = np.zeros(pad_len, dtype=np.uint)
    start_padded = np.concatenate((data[:, start_pad_idx], data[:, :pad_len]), axis=1)
    zi_init = lfilter_zi(filt, 1) * np.take(start_padded, [0], axis=0)
    _, zi = lfilter(filt, 1, start_padded, axis=1, zi=zi_init)

    out = np.zeros_like(data)
    for w in range(n_windows):
        start = group_delay + w * frames_per_window
        end = min(start + frames_per_window, n_samples)
        start_out = start - group_delay
        end_out = end - group_delay
        out[:, start_out:end_out], zi = lfilter(
            filt, 1, data[:, start:end], axis=1, zi=zi
        )

    # Pad the end with the last sample
    end_pad_idx = np.zeros(pad_len, dtype=np.uint) + (n_samples - 1)
    end, _ = lfilter(filt, 1, data[:, end_pad_idx], axis=1, zi=zi)
    out[:, (n_samples - pad_len) :] = end[:, (group_delay - pad_len) :]

    return out


def _eeglab_calc_g(pos_from, pos_to, stiffness=4, num_lterms=7):
    """Calculate the spline function like ``computeg`` in EEGLAB's ``eeg_interp.m``.

    Parameters
    ----------
    pos_from : np.ndarray, shape(n_from, 3)
        The electrode positions to interpolate from.
    pos_to : np.ndarray, shape(n_to, 3)
        The electrode positions to interpolate.
    stiffness : float
        The stiffness of the spline.
    num_lterms : int
        The number of Legendre terms.

    Returns
    -------
    G : np.ndarray, shape(n_to, n_from)
        The values of the function.
    """
    # https://github.com/sccn/eeglab/blob/167dfc8/functions/popfunc/eeg_interp.m#L347

    n_to = pos_to.shape[0]
    n_from = pos_from.shape[0]

    dxyz = []
    for i in range(0, 3):
        d1 = np.repeat(pos_to[:, i], n_from).reshape((n_to, n_from))
        d2 = np.repeat(pos_from[:, i], n_to).reshape((n_from, n_to)).T
        dxyz.append((d1 - d2) ** 2)
    elec_dists = np.sqrt(sum(dxyz))

    # Not the cosine of the angle, see https://github.com/sccn/eeglab/issues/500
    EI = np.ones([n_to, n_from]) - elec_dists

    factors = [0]
    for n in range(1, num_lterms + 1):
        f = (2 * n + 1) / (n**stiffness * (n + 1) ** stiffness * 4 * np.pi)
        factors.append(f)

    return legval(EI, factors)


def _eeglab_interpolate(data, pos_from, pos_to):
    """Interpolate like ``spheric_spline`` in EEGLAB's ``eeg_interp.m``.

    Parameters
    ----------
    data : np.ndarray, shape(n_from, times)
        The signals of the good channels.
    pos_from : np.ndarray, shape(n_from, 3)
        The positions of the good channels.
    pos_to : np.ndarray, shape(n_to, 3)
        The positions of the bad channels.

    Returns
    -------
    interpolated : np.ndarray, shape(n_to, times)
        The signals of the bad channels.
    """
    # https://github.com/sccn/eeglab/blob/167dfc8/functions/popfunc/eeg_interp.m#L314

    G_from = _eeglab_calc_g(pos_from, pos_from)
    G_to_from = _eeglab_calc_g(pos_from, pos_to)

    avg_ref = np.mean(data, axis=0)
    data_tmp = data - avg_ref

    pad_ones = np.ones((1, pos_from.shape[0]))
    C_inv = linalg.pinv(np.vstack([G_from, pad_ones]))
    interp_mat = np.matmul(G_to_from, C_inv[:, :-1])

    interpolated = np.matmul(interp_mat, data_tmp) + avg_ref

    return interpolated


def _eeglab_interpolate_bads(raw):
    """Interpolate the bad EEG channels in place, like EEGLAB's ``eeg_interp``."""
    eeg_chans = np.array(
        [idx for idx, typ in enumerate(raw.get_channel_types()) if typ == "eeg"]
    )
    good_idx = np.array(
        [
            idx
            for idx, (ch, typ) in enumerate(zip(raw.ch_names, raw.get_channel_types()))
            if (typ == "eeg") and (ch not in raw.info["bads"])
        ]
    )
    bad_idx = sorted(_set_diff(eeg_chans, good_idx))

    elec_pos = raw._get_channel_positions(picks=eeg_chans)
    pos_good = elec_pos[good_idx, :].copy()
    pos_bad = elec_pos[bad_idx, :].copy()
    _normalize_vectors(pos_good)
    _normalize_vectors(pos_bad)

    interp = _eeglab_interpolate(raw.get_data()[good_idx, :], pos_good, pos_bad)
    raw._data[bad_idx, :] = interp

    eeg_bad_names = [raw.info["ch_names"][i] for i in bad_idx]
    bads_non_eeg = _set_diff(raw.info["bads"], eeg_bad_names)
    raw.info["bads"] = bads_non_eeg


def _get_random_subset(x, size, rand_state):
    """Draw items without replacement, like ``randsample`` in MATLAB PREP.

    The same seed gives the same items in both programs.

    Parameters
    ----------
    x : list | np.ndarray
        The items.
    size : int
        The number of items to draw.
    rand_state : np.random.Generator | np.random.RandomState
        The random number generator.

    Returns
    -------
    sample : list
        The drawn items.
    """
    sample = []
    remaining = list(x)
    for val in rand_state.random(size):
        index = round(1 + (len(remaining) - 1) * val) - 1
        pick = remaining.pop(index)
        sample.append(pick)
    return sample


def _correlate_arrays(a, b, matlab_strict=False):
    """Correlate the rows of two arrays.

    Parameters
    ----------
    a, b : np.ndarray, shape(channels, times)
        The arrays.
    matlab_strict : bool
        Whether to correlate like MATLAB PREP, without subtracting the means. Defaults
        to ``False`` (Pearson correlation).

    Returns
    -------
    correlations : np.ndarray, shape(channels,)
        The correlations.
    """
    if matlab_strict:
        SSa = np.sum(a**2, axis=1)
        SSb = np.sum(b**2, axis=1)
        SSab = np.sum(a * b, axis=1)
        return SSab / (np.sqrt(SSa) * np.sqrt(SSb))
    else:
        n_chan = a.shape[0]
        return np.diag(np.corrcoef(a, b)[:n_chan, n_chan:])


def _mad(x, axis=None):
    """Calculate the median absolute deviation from the median (MAD).

    The results are identical to :func:`scipy.stats.median_abs_deviation`, which is
    slower because it validates its input in each call.

    Parameters
    ----------
    x : np.ndarray
        The values.
    axis : int | None
        The axis to calculate the MAD along. If ``None`` (default), the whole array is
        used.

    Returns
    -------
    mad : float | np.ndarray
        The MAD(s), or NaN where the input contains any.
    """
    x = np.asarray(x)
    median = np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(x - median), axis=axis)


def _filter_design(N_order, amp, freq):
    """Create the low-pass FIR filter of MATLAB PREP with frequency sampling.

    Parameters
    ----------
    N_order : int
        The order of the filter.
    amp : np.ndarray
        The amplitudes (0 or 1) at the frequencies.
    freq : np.ndarray
        The frequencies, as fractions of the Nyquist frequency.

    Returns
    -------
    kernel : np.ndarray
        The filter coefficients.
    """
    nfft = np.maximum(512, 2 ** (np.ceil(math.log(100) / math.log(2))))
    bins = np.floor(np.multiply(nfft, freq) + 0.5)  # MATLAB rounds halves up
    if np.any(np.diff(bins) <= 0):
        raise ValueError(
            "The MATLAB PREP filter cannot resolve its frequency edges at this "
            "sampling rate. Use matlab_strict=False to use MNE filtering."
        )
    hamming_window = np.subtract(
        0.54,
        np.multiply(
            0.46,
            np.cos(
                np.divide(np.multiply(2 * math.pi, np.arange(N_order + 1)), N_order)
            ),
        ),
    )
    pchip_interpolate = scipy.interpolate.PchipInterpolator(bins, amp)
    freq = pchip_interpolate(np.arange(nfft + 1))
    freq = np.multiply(
        freq,
        np.exp(
            np.divide(
                np.multiply(-(0.5 * N_order) * sqrt(-1) * math.pi, np.arange(nfft + 1)),
                nfft,
            )
        ),
    )
    kernel = np.real(
        np.fft.ifft(np.concatenate([freq, np.conj(freq[len(freq) - 2 : 0 : -1])]))
    )
    kernel = np.multiply(kernel[0 : N_order + 1], (np.transpose(hamming_window[:])))
    return kernel


def _verify_free_ram(data, n_samples, n_channels, max_prop=0.95):
    """Raise a MemoryError if RANSAC needs more memory than there is.

    Parameters
    ----------
    data : np.ndarray, shape(channels, times)
        The EEG data of one window.
    n_samples : int
        The number of RANSAC samples.
    n_channels : int
        The number of channels to predict.
    max_prop : float
        The fraction of the free memory that RANSAC may use.
    """
    available_gb = virtual_memory().available * 1e-9 * max_prop
    needed_gb = (data[0, :].nbytes * 1e-9) * n_samples * n_channels
    if available_gb < needed_gb:
        ram_diff = needed_gb - available_gb
        raise MemoryError(
            f"For given data of shape {data.shape} and the requested"
            f" number of {n_samples} samples, {ram_diff} GB of additional memory"
            " would be needed. You could close other programs,"
            " downsample the data, or reduce the number"
            " of requested samples."
        )


def _warn_channel_wise(channel_wise, max_chunk_size):
    """Warn if a deprecated option of RANSAC is given."""
    if channel_wise is not None or max_chunk_size is not None:
        warnings.warn(
            "channel_wise and max_chunk_size have no effect anymore, and will be "
            "removed in version 0.13.0.",
            FutureWarning,
            stacklevel=3,
        )


def _find_dropouts(data, sfreq):
    """Find samples where a channel is constant for a second and others are not."""
    size = int(sfreq) | 1  # an odd size centers the filters
    constant = np.abs(np.diff(data, prepend=np.nan)) <= 1e-15
    constant = minimum_filter1d(constant, size, mode="constant")
    constant = maximum_filter1d(constant, size, mode="constant")
    # A pause in all channels says nothing about a single one
    return constant & ~(constant | np.isnan(data)).all(axis=0)
