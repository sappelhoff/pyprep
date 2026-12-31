"""High-pass filter and locally detrend the EEG signal."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import logging
from copy import copy as shallow_copy

import mne
import numpy as np
from mne.annotations import _annotations_starts_stops

from pyprep.utils import _eeglab_create_highpass, _eeglab_fir_filter

logger = logging.getLogger(__name__)


def _with_edge_boundaries(raw):
    """Keep EDGE samples for filtering, splitting at both ends of each interval."""
    starts, stops = _annotations_starts_stops(raw, "edge")
    if np.array_equal(starts, stops):
        return raw

    # Round in sample coordinates before adding the offset of a cropped raw.
    boundaries = np.unique(np.concatenate((starts, stops)))
    times = raw.first_time + boundaries / raw.info["sfreq"]
    annotations = raw.annotations
    bad = [desc.lower().startswith("bad") for desc in annotations.description]

    # Share data and info, but give the filter only BAD spans and EDGE points.
    view = shallow_copy(raw)
    view._annotations = mne.Annotations(
        np.concatenate((annotations.onset[bad], times)),
        np.concatenate((annotations.duration[bad], np.zeros(len(times)))),
        ["BAD"] * sum(bad) + ["EDGE"] * len(times),
        orig_time=annotations.orig_time,
    )
    return view


def _filter_slices(raw, reject_by_annotation, matlab_strict):
    """Return the nonempty EEG spans to filter, in original sample coordinates."""
    if reject_by_annotation != "omit" or matlab_strict:
        return [slice(0, raw.n_times)]
    starts, stops = _annotations_starts_stops(
        _with_edge_boundaries(raw), ("edge", "bad"), invert=True
    )
    return [slice(start, stop) for start, stop in zip(starts, stops) if start < stop]


def removeTrend(
    EEG,
    sample_rate,
    detrendType="high pass",
    detrendCutoff=1.0,
    detrendChannels=None,
    matlab_strict=False,
    copy=True,
):
    """Remove slow drifts from EEG data.

    Parameters
    ----------
    EEG : np.ndarray, shape(channels, times)
        The EEG data.
    sample_rate : float
        The sampling rate in Hz.
    detrendType : str
        One of ``'high pass'`` (default), ``'high pass sinc'``, or ``'local detrend'``,
        a local linear regression as in ``runline`` of the Chronux toolbox [1]_.
    detrendCutoff : float
        The cutoff frequency in Hz. Defaults to ``1.0``. ``'high pass sinc'`` ignores it
        and always uses a pass-band edge of 1 Hz.
    detrendChannels : list of int | None
        The channels to detrend. If ``None`` (default), all channels.
    matlab_strict : bool
        Whether ``'high pass'`` uses the filter of MATLAB PREP (EEGLAB's
        ``pop_eegfiltnew``) instead of :func:`mne.filter.filter_data`, see
        :ref:`matlab-diffs`. Defaults to ``False``.
    copy : bool
        Whether to leave the input unchanged. ``False`` saves memory. Defaults to
        ``True``.

    Returns
    -------
    EEG : np.ndarray, shape(channels, times)
        The detrended EEG data.

    References
    ----------
    .. [1] http://chronux.org/
    """
    if len(EEG.shape) == 1:
        EEG = np.reshape(EEG, (1, EEG.shape[0]))

    if copy:
        EEG = EEG.copy()

    if detrendType.lower() == "high pass":
        if matlab_strict:
            picks = detrendChannels if detrendChannels else range(EEG.shape[0])
            filt = _eeglab_create_highpass(detrendCutoff, sample_rate)
            EEG[picks, :] = _eeglab_fir_filter(EEG[picks, :], filt)
        else:
            EEG = mne.filter.filter_data(
                EEG,
                sfreq=sample_rate,
                l_freq=detrendCutoff,
                h_freq=None,
                picks=detrendChannels,
                copy=False,
            )

    elif detrendType.lower() == "high pass sinc":
        fOrder = np.round(14080 * sample_rate / 512)
        fOrder = int(fOrder + fOrder % 2)
        EEG = mne.filter.filter_data(
            data=EEG,
            sfreq=sample_rate,
            l_freq=1,
            h_freq=None,
            picks=detrendChannels,
            filter_length=fOrder,
            fir_window="blackman",
            copy=False,
        )

    elif detrendType.lower() == "local detrend":
        if detrendChannels is None:
            detrendChannels = np.arange(0, EEG.shape[0])
        windowSize = 1.5 / detrendCutoff
        windowSize = np.minimum(windowSize, EEG.shape[1])
        stepSize = 0.02
        EEG = np.transpose(EEG)
        n = np.round(sample_rate * windowSize)
        dn = np.round(sample_rate * stepSize)

        if dn > n or dn < 1:
            raise ValueError(
                "Step size should be less than the window size and "
                "contain at least 1 sample"
            )
        if n != EEG.shape[0]:
            for ch in detrendChannels:
                EEG[:, ch] = runline(EEG[:, ch], int(n), int(dn))
        EEG = np.transpose(EEG)

    else:
        logger.warning(
            "No filtering/detrending performed since the detrend type did not match"
        )

    return EEG


def runline(y, n, dn):
    """Subtract a local linear regression from a channel, see [1]_.

    Parameters
    ----------
    y : np.ndarray, shape(times,)
        The signal, which is changed in place.
    n : int
        The length of the window in samples.
    dn : int
        The step size in samples.

    Returns
    -------
    y : np.ndarray, shape(times,)
        The detrended signal.

    References
    ----------
    .. [1] http://chronux.org/
    """
    nt = y.shape[0]
    y_line = np.zeros((nt, 1))
    norm = np.zeros((nt, 1))
    nwin = int(np.ceil((nt - n) / dn))
    yfit = np.zeros((nwin, n))
    xwt = (np.arange(1, n + 1) - n / 2) / (n / 2)
    wt = np.power(1 - np.power(np.absolute(xwt), 3), 3)
    for j in range(0, nwin):
        tseg = y[dn * j : dn * j + n]
        y1 = np.mean(tseg)
        y2 = np.mean(np.multiply(np.arange(1, n + 1), tseg)) * (2 / (n + 1))
        a = np.multiply(np.subtract(y2, y1), 6 / (n - 1))
        b = np.subtract(y1, a * (n + 1) / 2)
        yfit[j, :] = np.multiply(np.arange(1, n + 1), a) + b
        y_line[j * dn : j * dn + n] = y_line[j * dn : j * dn + n] + np.reshape(
            np.multiply(yfit[j, :], wt), (n, 1)
        )
        norm[j * dn : j * dn + n] = norm[j * dn : j * dn + n] + np.reshape(wt, (n, 1))

    for i in range(0, len(norm)):
        if norm[i] > 0:
            y_line[i] = y_line[i] / norm[i]
    indx = (nwin - 1) * dn + n - 1
    npts = len(y) - indx + 1
    y_line[indx - 1 :] = np.reshape(
        (np.multiply(np.arange(n + 1, n + npts + 1), a) + b), (npts, 1)
    )
    for i in range(0, len(y_line)):
        y[i] = y[i] - y_line[i, 0]
    return y
