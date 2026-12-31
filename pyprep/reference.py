"""functions of referencing part of PREP."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import logging
import warnings

import numpy as np
from mne.io.constants import FIFF
from mne.utils import check_random_state

from pyprep.find_noisy_channels import NoisyChannels
from pyprep.removeTrend import _filter_slices, removeTrend
from pyprep.utils import (
    _eeglab_interpolate_bads,
    _mat_iqr,
    _set_diff,
    _union,
    _warn_channel_wise,
)

logger = logging.getLogger(__name__)


class Reference:
    """Estimate a reference that is not affected by bad channels, and interpolate them.

    This is the second stage of :class:`~pyprep.PrepPipeline`, and corresponds to
    ``performReference`` in MATLAB PREP [1]_.

    Parameters
    ----------
    raw : mne.io.Raw
        The raw data.
    params : dict
        The settings of this stage. Unlike in :class:`~pyprep.PrepPipeline`, ``"eeg"``
        is not accepted: pass the channel names.

        - ``ref_chs`` : list of str
            - The channels that the reference is computed from.
        - ``reref_chs`` : list of str
            - The channels that the reference is subtracted from.
    ransac : bool
        Whether to use RANSAC, which finds bad channels that the other methods miss, but
        is slow. Defaults to ``True``.
    channel_wise, max_chunk_size : None
        Have no effect.

        .. deprecated:: 0.11.0
            These parameters will be removed in version 0.13.0.
    random_state : int | np.random.Generator | np.random.RandomState | None
        The random seed for RANSAC. If ``None`` (default), NumPy's global random state
        is used.
    reject_by_annotation : 'omit' | None
        If ``'omit'``, segments with annotations that start with "bad" in any case do
        not influence which channels are bad. If ``None`` (default), annotations are
        ignored.
    matlab_strict : bool
        Whether to follow MATLAB PREP where PyPREP deviates from it, see
        :ref:`matlab-diffs`. Defaults to ``False``.

    Attributes
    ----------
    raw : mne.io.Raw
        The EEG channels, processed after :meth:`perform_reference`.
    noisy_channels_original : dict
        Bad channels per criterion, before referencing.
    noisy_channels : dict
        Bad channels per criterion, accumulated over the iterations.
    unusable_channels : list of str
        Channels that are left out while the reference is estimated.
    bad_before_interpolation : list of str
        Bad channels after referencing, and the unusable channels.
    noisy_channels_before_interpolation : dict
        Bad channels per criterion, after referencing.
    EEG_before_interpolation : np.ndarray
        The referenced EEG data before interpolation, in volts.
    reference_signal : np.ndarray
        The reference signal before the final interpolation, in volts.
    reference_signal_new : np.ndarray
        The reference signal after the final interpolation, in volts.
    interpolated_channels : list of str
        The interpolated channels.
    still_noisy_channels : list of str
        Bad channels after interpolation.
    noisy_channels_after_interpolation : dict
        Bad channels per criterion, after interpolation.
    ransac_performed : bool
        ``False`` if RANSAC was switched off, or skipped at least once because too few
        good channels were left.

    References
    ----------
    .. [1] Bigdely-Shamlo, N., Mullen, T., Kothe, C., Su, K. M., Robbins, K. A.
       (2015). The PREP pipeline: standardized preprocessing for large-scale EEG
       analysis. Frontiers in Neuroinformatics, 9, 16.

    """

    def __init__(
        self,
        raw,
        params,
        ransac=True,
        channel_wise=None,
        max_chunk_size=None,
        random_state=None,
        reject_by_annotation=None,
        matlab_strict=False,
    ):
        """Initialize the class."""
        _warn_channel_wise(channel_wise, max_chunk_size)
        raw.load_data()
        self.raw = raw.copy()
        self.ch_names = self.raw.ch_names
        self.raw.pick("eeg", exclude=[])  # include previously marked bads
        self.bads_manual = list(self.raw.info["bads"])
        self.ch_names_eeg = self.raw.ch_names
        self.EEG = self.raw.get_data()
        self.reference_channels = params["ref_chs"]
        self.rereferenced_channels = params["reref_chs"]
        n_ref, n_eeg = len(self.reference_channels), len(self.ch_names_eeg)
        if n_ref < n_eeg / 2:
            warnings.warn(
                f"`ref_chs` contains only {n_ref} of {n_eeg} EEG channels, which makes "
                "robust referencing unreliable. Consider using all EEG channels, and "
                "`raw.set_eeg_reference` on the output of PyPREP.",
                UserWarning,
                stacklevel=2,
            )
        self.sfreq = self.raw.info["sfreq"]
        self.ransac_settings = {
            "ransac": ransac,
            "reject_by_annotation": reject_by_annotation,
        }
        self.random_state = check_random_state(random_state)
        self.matlab_strict = matlab_strict

        self.bad_before_interpolation = None
        self.EEG_before_interpolation = None
        self.noisy_channels_before_interpolation = None
        self.reference_signal_new = None
        self.interpolated_channels = None
        self.still_noisy_channels = None
        self.ransac_performed = ransac
        self.noisy_channels_after_interpolation = None
        self._extra_info = {
            "initial_bad": None,
            "interpolated": None,
            "remaining_bad": None,
        }

    def perform_reference(self, max_iterations=4, interpolate_bads=True):
        """Estimate the reference, subtract it, and interpolate bad channels.

        Parameters
        ----------
        max_iterations : int
            See :meth:`robust_reference`. Defaults to ``4``.
        interpolate_bads : bool
            Whether to interpolate the channels that are bad after referencing. Defaults
            to ``True``.
        """
        self.robust_reference(max_iterations)
        # Interpolating self.raw would change channels that are not reported
        interpolated = self.raw.copy()
        interpolated.info["bads"] = self.noisy_channels["bad_all"]
        self._interpolate(interpolated)
        self.reference_signal = self._mean_signal(interpolated, self.reference_channels)
        del interpolated

        self.EEG = self.remove_reference(
            self.EEG,
            self.reference_signal,
            self._channel_indices(self.rereferenced_channels),
        )

        self.raw._data = self.EEG
        # An average projection of the old reference would prevent MNE from adding a
        # new one, which inverse modeling needs
        average = FIFF.FIFFV_PROJ_ITEM_EEG_AVREF
        projs = [p for p in self.raw.info["projs"] if p["kind"] != average]
        with self.raw.info._unlock():
            self.raw.info["projs"] = projs
            self.raw.info["custom_ref_applied"] = FIFF.FIFFV_MNE_CUSTOM_REF_ON

        if not self.matlab_strict:
            # Dead channels now contain the inverted reference, which misleads RANSAC
            self.raw.info["bads"] = _union(self.bads_manual, self._dead)
        noisy_detector = self._detect_bads(self._same_reference(self.reference_signal))
        bad_channels = noisy_detector.get_bads(verbose=True)
        self.bad_before_interpolation = _union(bad_channels, self.unusable_channels)
        self.EEG_before_interpolation = self.EEG.copy()
        self.noisy_channels_before_interpolation = noisy_detector.get_bads(as_dict=True)
        self.noisy_channels_before_interpolation["bad_by_manual"] = self.bads_manual
        self._extra_info["interpolated"] = noisy_detector._extra_info
        del noisy_detector  # holds several copies of the recording

        self.raw.info["bads"] = self.bad_before_interpolation

        if interpolate_bads:
            self.interpolate_bads()

        return self

    def interpolate_bads(self):
        """Interpolate the channels that are bad after referencing.

        Only needed after :meth:`perform_reference` with ``interpolate_bads=False``, and
        possible only once.
        """
        if self.bad_before_interpolation is None:
            raise RuntimeError(
                "Robust referencing must be performed before remaining bad channels "
                "can be interpolated."
            )
        elif self.interpolated_channels is not None:
            raise RuntimeError(
                "Bad channel interpolation cannot be performed more than once - "
                "interpolating signals using other interpolated signals is likely "
                "to have poor results."
            )

        bad_channels = self.raw.info["bads"]
        self.reference_signal_new = self.reference_signal
        n_bad, n_eeg = len(bad_channels), len(self.ch_names_eeg)
        if n_bad > n_eeg / 2:
            warnings.warn(
                f"{n_bad} of {n_eeg} EEG channels are bad and will be interpolated. "
                "The output is unlikely to be reliable.",
                UserWarning,
                stacklevel=2,
            )
        if bad_channels:
            # Channels that are not re-referenced must have the same reference as
            # the others during this step. MATLAB PREP mixes the two references.
            others = _set_diff(self.ch_names_eeg, self.rereferenced_channels)
            others = [] if self.matlab_strict else self._channel_indices(others)
            self.raw._data[others] -= self.reference_signal
            self._interpolate(self.raw)
            reference_correct = self._mean_signal(self.raw, self.reference_channels)
            self.EEG = self.remove_reference(
                self.raw.get_data(),
                reference_correct,
                self._channel_indices(self.rereferenced_channels),
            )
            self.EEG[others] += self.reference_signal
            self.reference_signal_new = self.reference_signal + reference_correct
            self.raw._data = self.EEG  # Update the MNE Raw object

        self.interpolated_channels = bad_channels
        noisy_detector = self._detect_bads(
            self._same_reference(self.reference_signal_new)
        )
        self.still_noisy_channels = noisy_detector.get_bads()
        self.raw.info["bads"] = self.still_noisy_channels
        self.noisy_channels_after_interpolation = noisy_detector.get_bads(as_dict=True)
        self._extra_info["remaining_bad"] = noisy_detector._extra_info

        return self

    def robust_reference(self, max_iterations=4):
        """Detect bad channels and estimate the reference, without subtracting it.

        Parameters
        ----------
        max_iterations : int
            The reference is updated until the bad channels no longer change, but at
            most ``max_iterations + 1`` times, and at least twice unless
            ``max_iterations=0``. Defaults to ``4``.

        Returns
        -------
        noisy_channels : dict
            Bad channels per criterion, accumulated over the iterations.
        reference_signal : np.ndarray, shape(times,)
            The reference signal.
        """
        raw = self.raw.copy()
        for span in _filter_slices(
            raw, self.ransac_settings["reject_by_annotation"], self.matlab_strict
        ):
            removeTrend(
                raw._data[:, span],
                self.sfreq,
                matlab_strict=self.matlab_strict,
                copy=False,
            )

        noisy_detector = self._detect_bads(raw, do_detrend=False)
        weak, dropouts = [], []
        if not self.matlab_strict:
            # Re-referencing writes the reference into flat stretches and weak
            # channels, after which they cannot be detected anymore
            dropouts = noisy_detector.bad_by_dropout
            amplitudes = _mat_iqr(noisy_detector.EEGData, axis=1)
            is_weak = amplitudes < 0.01 * np.nanmedian(amplitudes)
            weak = noisy_detector.ch_names_new[is_weak].tolist()
            noisy_detector.bad_by_deviation = _union(
                noisy_detector.bad_by_deviation, weak
            )
        self._dead = noisy_detector.bad_by_flat + weak
        self.noisy_channels_original = noisy_detector.get_bads(as_dict=True)
        self._extra_info["initial_bad"] = noisy_detector._extra_info
        logger.info(f"Bad channels: {self.noisy_channels_original}")

        self.unusable_channels = _union(
            noisy_detector.bad_by_nan + noisy_detector.bad_by_flat,
            noisy_detector.bad_by_SNR + self.bads_manual + dropouts + weak,
        )
        reference_channels = _set_diff(self.reference_channels, self.unusable_channels)
        self._check_reference_channels(self.unusable_channels)

        noisy = {bad_type: [] for bad_type in self.noisy_channels_original}
        noisy["bad_by_nan"] = noisy_detector.bad_by_nan
        noisy["bad_by_flat"] = noisy_detector.bad_by_flat
        noisy["bad_by_deviation"] = weak
        del noisy_detector  # holds several copies of the recording

        signal = raw._data
        self.reference_signal = np.nanmedian(
            raw.get_data(picks=reference_channels), axis=0
        )
        reference_index = self._channel_indices(reference_channels)
        signal_tmp = self.remove_reference(
            signal, self.reference_signal, reference_index
        )

        iterations = 0
        previous_bads = set()

        while True:
            raw._data = signal_tmp
            raw.info["bads"] = self.bads_manual + weak
            noisy_new = self._detect_bads(raw, do_detrend=False).get_bads(as_dict=True)

            # MATLAB PREP ignores dropouts, possibly by mistake, see
            # https://github.com/VisLab/EEG-Clean-Tools/issues/28
            ignore = ["bad_by_SNR", "bad_all"]
            if self.matlab_strict:
                ignore += ["bad_by_dropout"]

            bad_chans = set()
            for bad_type, channels in noisy_new.items():
                noisy[bad_type] = _union(noisy[bad_type], channels)
                if bad_type not in ignore:
                    bad_chans.update(noisy[bad_type])
            noisy["bad_by_manual"] = self.bads_manual
            noisy["bad_all"] = list(bad_chans)
            logger.info(f"Bad channels: {noisy}")

            converged = iterations > 1 and (not bad_chans or bad_chans == previous_bads)
            if converged or iterations > max_iterations:
                logger.info("Robust reference done")
                self.noisy_channels = noisy
                break
            previous_bads = bad_chans

            self._check_reference_channels(bad_chans.union(self.unusable_channels))

            raw._data = signal.copy()
            raw.info["bads"] = list(bad_chans)
            self._interpolate(raw)

            self.reference_signal = self._mean_signal(raw, reference_channels)
            signal_tmp = self.remove_reference(
                signal, self.reference_signal, reference_index
            )
            iterations = iterations + 1
            logger.info(f"Iterations: {iterations}")

        return self.noisy_channels, self.reference_signal

    def _check_reference_channels(self, bads):
        """Raise an error if fewer than two reference channels are good."""
        good = _set_diff(self.reference_channels, bads)
        if len(good) < 2:
            raise ValueError(
                "RobustReference:TooManyBad Fewer than two channels in `ref_chs` are "
                f"good ({good}), bad channels are {sorted(bads)}. Consider using all "
                "EEG channels, and `raw.set_eeg_reference` on the output of PyPREP."
            )

    def _same_reference(self, reference):
        """Return the data with `reference` removed from all channels."""
        others = _set_diff(self.ch_names_eeg, self.rereferenced_channels)
        if self.matlab_strict or not others:
            return self.raw  # MATLAB PREP compares channels with different references
        raw = self.raw.copy()
        raw._data[self._channel_indices(others)] -= reference
        return raw

    def _detect_bads(self, raw, do_detrend=True):
        """Run all detection methods on `raw` with the settings of this object."""
        noisy_detector = NoisyChannels(
            raw,
            do_detrend=do_detrend,
            random_state=self.random_state,
            matlab_strict=self.matlab_strict,
            reject_by_annotation=self.ransac_settings["reject_by_annotation"],
            ransac=self.ransac_settings["ransac"],
        )
        noisy_detector.find_all_bads(**self.ransac_settings)
        self.ransac_performed &= noisy_detector.ransac_performed
        return noisy_detector

    def _interpolate(self, raw):
        """Interpolate the channels in ``raw.info["bads"]`` in place."""
        if not raw.info["bads"]:
            return
        if len(_set_diff(raw.ch_names, raw.info["bads"])) < 2:
            raise ValueError(
                "RobustReference:TooManyBad Fewer than two EEG channels are good, "
                "which is not enough to interpolate the others."
            )
        if self.matlab_strict:
            _eeglab_interpolate_bads(raw)
        else:
            raw.interpolate_bads()

    def _mean_signal(self, raw, channels):
        """Average the given channels, ignoring NaN."""
        return np.nanmean(raw.get_data(picks=channels), axis=0)

    def _channel_indices(self, channels):
        return [self.ch_names_eeg.index(ch) for ch in channels]

    @staticmethod
    def remove_reference(signal, reference, index=None):
        """Subtract the reference signal from the EEG signal.

        Parameters
        ----------
        signal : np.ndarray, shape(channels, times)
            The EEG signal.
        reference : np.ndarray, shape(times,)
            The reference signal.
        index : list of int | None
            The channels to subtract it from. If ``None`` (default), all channels.

        Returns
        -------
        np.ndarray, shape(channels, times)
            The referenced EEG signal.
        """
        if np.ndim(signal) != 2:
            raise ValueError(
                "RemoveReference: EEG signal must be 2D array (channels * times)"
            )
        if np.ndim(reference) != 1:
            raise ValueError("RemoveReference: Reference signal must be 1D array")
        if np.shape(signal)[1] != np.shape(reference)[0]:
            raise ValueError(
                "RemoveReference: The second dimension of EEG signal must be "
                "the same with the length of reference signal"
            )
        if index is None:
            signal_referenced = signal - reference
        else:
            if not isinstance(index, list):
                raise TypeError(
                    f"RemoveReference: Expected type list, got {type(index)} instead"
                )
            signal_referenced = signal.copy()
            signal_referenced[np.asarray(index), :] = (
                signal[np.asarray(index), :] - reference
            )
        return signal_referenced
