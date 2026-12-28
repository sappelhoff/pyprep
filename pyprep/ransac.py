"""RANSAC bad channel identification."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import logging

import numpy as np
from mne.channels.interpolation import _make_interpolation_matrix
from mne.utils import ProgressBar, check_random_state

from pyprep.utils import (
    _correlate_arrays,
    _get_random_subset,
    _mat_round,
    _verify_free_ram,
    _warn_channel_wise,
)

logger = logging.getLogger(__name__)


class _TooFewChannelsError(OSError):
    """Raised if too few channels are left for RANSAC."""


def find_bad_by_ransac(
    data,
    sample_rate,
    complete_chn_labs,
    chn_pos,
    exclude,
    n_samples=50,
    sample_prop=0.25,
    corr_thresh=0.75,
    frac_bad=0.4,
    corr_window_secs=5.0,
    channel_wise=None,
    max_chunk_size=None,
    random_state=None,
    matlab_strict=False,
):
    """Detect channels that are not predicted well by the other channels.

    The signal of each channel is predicted from the signals and positions of random
    subsets of the good channels, using spherical splines (RANSAC, see [1]_ and [2]_).
    The median of the predictions is then correlated with the actual signal in windows
    of the recording. A channel is bad if this correlation is too low in too many
    windows.

    Parameters
    ----------
    data : np.ndarray, shape(channels, times)
        The detrended EEG data, without flat channels and channels that contain NaN.
    sample_rate : float
        The sampling rate in Hz.
    complete_chn_labs : array_like of str
        The names of the channels in ``data``.
    chn_pos : np.ndarray, shape(channels, 3)
        The positions of the channels in ``data``, relative to the center of the head.
    exclude : list of str
        Channels that are already known to be bad. They are neither used nor tested:
        their correlations are ``1`` and they are never flagged.
    n_samples : int
        The number of random subsets of channels. Defaults to ``50``.
    sample_prop : float
        The size of a subset, as a fraction of the channels in ``data``. Defaults to
        ``0.25``.
    corr_thresh : float
        The correlation with the prediction below which a window is bad. Defaults to
        ``0.75``.
    frac_bad : float
        The fraction of bad windows above which a channel is bad. Defaults to ``0.4``.
    corr_window_secs : float
        The length of the windows in seconds. In recordings that are not longer than one
        window, no channel is flagged. Defaults to ``5.0``.
    channel_wise, max_chunk_size : None
        Have no effect.

        .. deprecated:: 0.11.0
            These parameters will be removed in version 0.13.0.
    random_state : int | np.random.Generator | np.random.RandomState | None
        The random seed. If ``None`` (default), NumPy's global random state is used.
    matlab_strict : bool
        Whether to follow MATLAB PREP where PyPREP deviates from it, see
        :ref:`matlab-diffs`. Defaults to ``False``.

    Returns
    -------
    bad_by_ransac : list of str
        The bad channels.
    channel_correlations : np.ndarray, shape(windows, channels)
        The correlations of the channels with their predictions.

    Raises
    ------
    OSError
        If a subset would have fewer than four channels, or if there are not more good
        channels than channels in a subset.

    References
    ----------
    .. [1] Fischler, M.A., Bolles, R.C. (1981). Random sample consensus: A
        Paradigm for Model Fitting with Applications to Image Analysis and Automated
        Cartography. Communications of the ACM, 24, 381-395
    .. [2] Jas, M., Engemann, D.A., Bekhti, Y., Raimondo, F., Gramfort, A.
        (2017). Autoreject: Automated Artifact Rejection for MEG and EEG Data.
        NeuroImage, 159, 417-429
    """
    _warn_channel_wise(channel_wise, max_chunk_size)

    if np.isnan(chn_pos).any():
        raise ValueError(
            "Found NaN in channel positions. Did you supply a montage for the raw data?"
        )

    if not isinstance(n_samples, int):
        raise TypeError(
            f"Argument 'n_samples' must be an int (got {type(n_samples).__name__})"
        )

    complete_chn_labs = np.asarray(complete_chn_labs)

    good_idx = np.array(
        [idx for idx, ch in enumerate(complete_chn_labs) if ch not in exclude],
        dtype=int,
    )
    n_chans_good = good_idx.shape[0]
    chn_pos_good = chn_pos[good_idx, :]

    n_chans = data.shape[0]
    round_func = _mat_round if matlab_strict else np.around
    n_pred_chns = int(round_func(sample_prop * n_chans))

    if n_pred_chns <= 3:
        raise _TooFewChannelsError(
            "Too few channels in the data to reliably perform RANSAC "
            f"(a sample of {sample_prop:.0%} of {n_chans} channels has "
            f"{n_pred_chns} channels, need at least 4)."
        )
    elif n_chans_good < (n_pred_chns + 1):
        raise _TooFewChannelsError(
            "Too many noisy channels in the data to reliably perform RANSAC "
            f"(only {n_chans_good} good channels remaining, "
            f"need at least {n_pred_chns + 1})."
        )

    window_size = int(sample_rate * corr_window_secs)
    _verify_free_ram(data[:, :window_size], n_samples, n_chans_good)

    random_ch_picks = []
    good_chans = np.arange(chn_pos_good.shape[0])
    rng = check_random_state(random_state)
    for i in range(n_samples):
        picks = _get_random_subset(good_chans, n_pred_chns, rng)
        random_ch_picks.append(picks)

    interp_mats = _make_interpolation_matrices(random_ch_picks, chn_pos_good)

    correlation_frames = corr_window_secs * sample_rate
    signal_frames = data.shape[1]
    correlation_offsets = np.arange(
        0, (signal_frames - correlation_frames), correlation_frames
    )
    win_size = int(correlation_frames)
    win_count = correlation_offsets.shape[0]

    n_chans_complete = len(complete_chn_labs)
    channel_correlations = np.ones((win_count, n_chans_complete))

    logger.info("Executing RANSAC, this may take a while, so be patient...")

    channel_correlations[:, good_idx] = _ransac_by_window(
        data, good_idx, interp_mats, win_size, win_count, matlab_strict
    )

    thresholded_correlations = channel_correlations < corr_thresh
    frac_bad_corr_windows = np.mean(thresholded_correlations, axis=0)

    bad_by_ransac = complete_chn_labs[frac_bad_corr_windows > frac_bad].tolist()
    logger.info("RANSAC done!")

    return bad_by_ransac, channel_correlations


def _make_interpolation_matrices(random_ch_picks, chn_pos_good):
    """Create a matrix per subset that predicts all good channels from this subset.

    Parameters
    ----------
    random_ch_picks : list of list of int
        The random subsets of the good channels.
    chn_pos_good : np.ndarray, shape(good_channels, 3)
        The positions of the good channels, relative to the center of the head.

    Returns
    -------
    interpolation_mats : list of np.ndarray, shape(good_channels, good_channels)
        The matrices, to be multiplied with the EEG data.
    """
    n_chans_good = chn_pos_good.shape[0]

    interpolation_mats = []
    for sample in random_ch_picks:
        mat = np.zeros((n_chans_good, n_chans_good))
        subset_pos = chn_pos_good[sample, :]
        mat[:, sample] = _make_interpolation_matrix(subset_pos, chn_pos_good)
        interpolation_mats.append(mat)

    return interpolation_mats


def _ransac_by_window(
    data, good_idx, interpolation_mats, win_size, win_count, matlab_strict
):
    """Correlate channels with their predictions, window by window to save memory.

    Parameters
    ----------
    data : np.ndarray, shape(channels, times)
        The EEG data.
    good_idx : np.ndarray
        The indices of the good channels in ``data``.
    interpolation_mats : list of np.ndarray
        The interpolation matrices, one per subset.
    win_size : int
        The number of samples per window.
    win_count : int
        The number of windows.
    matlab_strict : bool
        Whether to follow MATLAB PREP.

    Returns
    -------
    correlations : np.ndarray, shape(windows, good_channels)
        The correlations.
    """
    correlations = np.ones((win_count, len(good_idx)))

    pb = ProgressBar(range(win_count))
    for window in pb:
        start = window * win_size
        end = (window + 1) * win_size
        actual = data[good_idx, start:end]

        predicted = _predict_median_signals(actual, interpolation_mats, matlab_strict)

        correlations[window, :] = _correlate_arrays(actual, predicted, matlab_strict)

    return correlations


def _predict_median_signals(window, interpolation_mats, matlab_strict=False):
    """Calculate the median of the predictions for a window of data.

    Parameters
    ----------
    window : np.ndarray, shape(channels, times)
        The EEG data of the good channels.
    interpolation_mats : list of np.ndarray
        The interpolation matrices, one per subset.
    matlab_strict : bool
        Whether to take the middle one of the sorted predictions, like MATLAB PREP. This
        is only the median if their number is odd.

    Returns
    -------
    predicted : np.ndarray, shape(channels, times)
        The predicted signals.
    """
    ransac_samples = len(interpolation_mats)
    merged_mats = np.concatenate(interpolation_mats, axis=0)

    predictions_per_sample = np.reshape(
        np.matmul(merged_mats, window),
        (ransac_samples, window.shape[0], window.shape[1]),
    )

    if matlab_strict:
        # Match MATLAB's rounding logic (.5 always rounded up)
        median_idx = int(_mat_round(ransac_samples / 2.0) - 1)
        predictions_per_sample.sort(axis=0)
        return predictions_per_sample[median_idx, :, :]
    else:
        return np.median(predictions_per_sample, axis=0)
