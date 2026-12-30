"""Module for PREP pipeline."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import warnings
from numbers import Real

import mne
import numpy as np
from mne.utils import check_random_state

from pyprep._line_noise import (
    _can_fit_sinusoids,
    _prepare_frequencies,
    _remove_line_noise,
)
from pyprep.reference import Reference
from pyprep.removeTrend import _filter_slices, removeTrend
from pyprep.utils import _find_dropouts, _warn_channel_wise


class PrepPipeline:
    """Early stage preprocessing (PREP) of EEG data, as described in [1]_.

    Parameters
    ----------
    raw : mne.io.Raw
        The data, with correct channel types (e.g., 'eog' for ocular channels).
    prep_params : dict
        The settings of PREP. Other keys than these are ignored, with a warning.

        - ref_chs : list of str | np.ndarray | 'eeg'
            - The channels that the reference is computed from. We recommend 'eeg' for
              all EEG channels, also if you want another reference: then call
              :meth:`mne.io.Raw.set_eeg_reference` on the output.
        - reref_chs : list of str | np.ndarray | 'eeg'
            - The channels that the reference is subtracted from.
        - line_freqs : list of float | np.ndarray
            - The frequencies of the line noise in Hz, for example
              ``np.arange(60, sfreq / 2, 60)``. An empty list skips this stage.
        - max_iterations : int | None
            - Limits the iterations of :meth:`robust_reference`. ``None`` and a missing
              key stand for ``4``.
    montage : mne.channels.DigMontage
        The electrode positions.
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
    filter_kwargs : dict | None
        Arguments for :func:`mne.filter.notch_filter`, except for "x", "Fs", "freqs",
        and "copy". When given, MNE's notch filter is used instead of PyPREP's default
        sinusoidal regression (without a "method", MNE's default FIR filter is used).
        If ``None`` (default), PyPREP's default windowed sinusoidal regression is used
        for explicit ``line_freqs`` (and MNE's ``spectrum_fit`` when ``line_freqs`` is
        ``None``).
    reject_by_annotation : 'omit' | None
        If ``'omit'``, segments with annotations that start with "bad" in any case do
        not influence which channels are bad, and are not used by the filters. They stay
        in the output and are re-referenced and interpolated, but keep their line noise,
        as do clean segments that are too short for the filter. If ``None`` (default),
        annotations are ignored.
    matlab_strict : bool
        Whether to follow MATLAB PREP where PyPREP deviates from it, see
        :ref:`matlab-diffs`. Defaults to ``False``.

    Attributes
    ----------
    raw : mne.io.Raw
        All channels, with the EEG channels first. Processed after :meth:`fit`.
    raw_eeg : mne.io.Raw
        The EEG channels. Processed after :meth:`fit`.
    raw_non_eeg : mne.io.Raw | None
        The other channels, which are never processed, or ``None`` if there are none.
    noisy_channels_original : dict
        Bad channels per criterion, before robust referencing.
    noisy_channels_before_interpolation : dict
        Bad channels per criterion, after robust referencing.
    noisy_channels_after_interpolation : dict
        Bad channels per criterion, after interpolation.
    bad_before_interpolation : list of str
        Bad channels after robust referencing, and channels that were already unusable
        before: flat, almost dead, with NaN, marked as bad, or bad by SNR or dropout.
    EEG_before_interpolation : np.ndarray
        The referenced EEG data before interpolation, in volts.
    reference_before_interpolation : np.ndarray
        The reference signal before interpolation, in volts.
    reference_after_interpolation : np.ndarray
        The reference signal after interpolation, in volts.
    interpolated_channels : list of str
        The interpolated channels.
    still_noisy_channels : list of str
        Bad channels after interpolation.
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
        prep_params,
        montage,
        ransac=True,
        channel_wise=None,
        max_chunk_size=None,
        random_state=None,
        filter_kwargs=None,
        reject_by_annotation=None,
        matlab_strict=False,
    ):
        """Initialize PREP class."""
        _warn_channel_wise(channel_wise, max_chunk_size)
        raw.load_data()
        self.raw_eeg = raw.copy()

        self.ch_names_all = raw.ch_names.copy()
        self.ch_types_all = raw.get_channel_types()
        self.ch_names_eeg = [
            self.ch_names_all[i]
            for i in range(len(self.ch_names_all))
            if self.ch_types_all[i] == "eeg"
        ]
        self.ch_names_non_eeg = [
            name
            for name, ch_type in zip(self.ch_names_all, self.ch_types_all)
            if ch_type != "eeg"
        ]
        self.raw_eeg.pick(self.ch_names_eeg)
        if self.ch_names_non_eeg == []:
            self.raw_non_eeg = None
        else:
            self.raw_non_eeg = raw.copy()
            self.raw_non_eeg.pick(self.ch_names_non_eeg)

        self.raw_eeg.set_montage(montage)
        # raw_non_eeg may not be compatible with the montage

        self.EEG_raw = self.raw_eeg.get_data()
        self.prep_params = prep_params.copy()
        known_keys = {"ref_chs", "reref_chs", "line_freqs", "max_iterations"}
        unknown_keys = [key for key in self.prep_params if key not in known_keys]
        if unknown_keys:
            warnings.warn(
                f"Ignoring unknown keys in `prep_params`: {unknown_keys}. Known keys "
                f"are {sorted(known_keys)}.",
                UserWarning,
                stacklevel=2,
            )
        for key in ("ref_chs", "reref_chs"):
            chs = np.asarray(self.prep_params[key]).tolist()
            self.prep_params[key] = self.ch_names_eeg if chs == "eeg" else chs
        if self.prep_params.get("max_iterations") is None:
            self.prep_params["max_iterations"] = 4
        self.sfreq = self.raw_eeg.info["sfreq"]
        self.ransac_settings = {
            "ransac": ransac,
            "reject_by_annotation": reject_by_annotation,
        }
        self.random_state = check_random_state(random_state)
        self.filter_kwargs = filter_kwargs
        self.matlab_strict = matlab_strict

        self._line_noise_removed = False
        self.noisy_channels_original = None
        self.noisy_channels_before_interpolation = None
        self.noisy_channels_after_interpolation = None
        self.bad_before_interpolation = None
        self.EEG_before_interpolation = None
        self.reference_before_interpolation = None
        self.reference_after_interpolation = None
        self.interpolated_channels = None
        self.still_noisy_channels = None
        self.ransac_performed = None

    @property
    def raw(self):
        """Return all channels, with the EEG channels first."""
        full_raw = self.raw_eeg.copy()
        if self.raw_non_eeg is None:
            return full_raw
        else:
            return full_raw.add_channels([self.raw_non_eeg], force_update_info=True)

    def remove_line_noise(self, line_freqs=None):
        """Remove line noise from all EEG channels.

        Line-noise removal runs on the detrended signal, and the slow drifts are added
        back afterwards. By default, when ``filter_kwargs`` is ``None`` and
        ``line_freqs`` is not ``None``, PyPREP subtracts fitted sinusoids in
        overlapping 10 s windows (adapted from ``mnextend``), preserving nearby
        background frequencies. Passing ``filter_kwargs`` (or ``line_freqs=None``)
        delegates to :func:`mne.filter.notch_filter`.

        Parameters
        ----------
        line_freqs : list of float | np.ndarray | None
            The frequencies in Hz. An empty list skips this stage. If ``None``
            (default), they are taken from ``prep_params``.
        """
        if line_freqs is None:
            line_freqs = self.prep_params["line_freqs"]
        if line_freqs is not None and np.size(line_freqs) == 0:
            self._line_noise_removed = True
            return

        use_sinusoidal_fit = self.filter_kwargs is None and line_freqs is not None
        filter_kwargs = self.filter_kwargs
        if not use_sinusoidal_fit and filter_kwargs is None:
            filter_kwargs = dict(
                method="spectrum_fit", mt_bandwidth=2, p_value=0.01, filter_length="10s"
            )
        reject = self.ransac_settings["reject_by_annotation"]
        spans = _filter_slices(self.raw_eeg, reject, self.matlab_strict)
        omit_short_segments = reject == "omit" and not self.matlab_strict

        if use_sinusoidal_fit:
            frequencies = _prepare_frequencies(
                line_freqs, self.sfreq, include_harmonics=False
            )

            def _can_clean(n_samples):
                return not omit_short_segments or _can_fit_sinusoids(
                    n_samples, self.sfreq, frequencies
                )

        else:
            min_samples = 0
            if omit_short_segments and filter_kwargs.get("method") == "spectrum_fit":
                bandwidth = filter_kwargs.get("mt_bandwidth")
                # DPSS needs time-bandwidth product >= 0.5. Without a bandwidth,
                # MNE uses a fixed half-bandwidth of 4, which requires N > 8.
                if bandwidth is None:
                    min_samples = 9
                elif isinstance(bandwidth, Real) and 0 < bandwidth < self.sfreq:
                    min_samples = max(2, self.sfreq / bandwidth)

            def _can_clean(n_samples):
                return n_samples >= min_samples

        n_times = self.raw_eeg.n_times
        if spans == [slice(0, n_times)] and _can_clean(n_times):
            self.EEG_new = removeTrend(
                self.EEG_raw, self.sfreq, matlab_strict=self.matlab_strict
            )
            # EEG_new is needed below to add the slow drifts back
            if use_sinusoidal_fit:
                self.EEG_clean = _remove_line_noise(
                    self.EEG_new, self.sfreq, frequencies
                )
            else:
                self.EEG_clean = mne.filter.notch_filter(
                    self.EEG_new,
                    self.sfreq,
                    line_freqs,
                    **{**filter_kwargs, "copy": True},
                )
            self.EEG = self.EEG_raw - self.EEG_new + self.EEG_clean
        else:
            # Keep the three public results independent and leave gaps untouched.
            self.EEG_new = self.EEG_raw.copy()
            self.EEG_clean = self.EEG_raw.copy()
            self.EEG = self.EEG_raw.copy()
            notch_kwargs = (
                None if use_sinusoidal_fit else dict(filter_kwargs, copy=False)
            )
            skipped = 0
            for span in spans:
                detrended = self.EEG_new[:, span]
                removeTrend(detrended, self.sfreq, copy=False)
                clean = self.EEG_clean[:, span]
                clean[:] = detrended
                if not _can_clean(span.stop - span.start):
                    skipped += 1
                    continue
                if use_sinusoidal_fit:
                    clean[:] = _remove_line_noise(clean, self.sfreq, frequencies)
                else:
                    clean[:] = mne.filter.notch_filter(
                        clean, self.sfreq, line_freqs, **notch_kwargs
                    )
                self.EEG[:, span] -= detrended
                self.EEG[:, span] += clean
            if skipped:
                warnings.warn(
                    f"Skipping notch filtering on {skipped} clean segment(s) too short "
                    "for line-noise estimation; original samples were retained.",
                    UserWarning,
                    stacklevel=2,
                )
        if not self.matlab_strict:
            # A signal written into flat stretches would hide them from detection
            dropouts = _find_dropouts(self.EEG_raw, self.sfreq)
            self.EEG[dropouts] = self.EEG_raw[dropouts]
        self.raw_eeg._data = self.EEG
        self._line_noise_removed = True

    def robust_reference(self, max_iterations=None, interpolate_bads=True):
        """Estimate a reference without bad channels, subtract it, and interpolate them.

        Channels that are unusable before referencing (e.g., flat or bad-by-SNR) are
        always interpolated, even if they are not flagged anymore afterwards, as in
        MATLAB PREP.

        Parameters
        ----------
        max_iterations : int | None
            The reference is updated until the bad channels no longer change, but at
            most ``max_iterations + 1`` times, and at least twice unless
            ``max_iterations=0``. If ``None`` (default), the value is taken from
            ``prep_params``.
        interpolate_bads : bool
            Whether to interpolate the channels that are bad after referencing. Defaults
            to ``True``.
        """
        if max_iterations is None:
            max_iterations = self.prep_params["max_iterations"]

        if not self._line_noise_removed:
            warnings.warn(
                "Robust referencing is being performed without prior line-noise "
                "removal. If this is intentional, you can safely ignore this "
                "warning; otherwise, call `remove_line_noise` first or use `fit`.",
                UserWarning,
                stacklevel=2,
            )

        reference = Reference(
            self.raw_eeg,
            self.prep_params,
            random_state=self.random_state,
            matlab_strict=self.matlab_strict,
            **self.ransac_settings,
        )
        # Reference keeps two equal copies, so that users can edit either of them
        # before the next step. Nothing edits them here, so one is enough.
        reference.EEG = reference.raw._data
        reference.perform_reference(max_iterations, interpolate_bads)

        self.raw_eeg = reference.raw
        self.noisy_channels_original = reference.noisy_channels_original
        self.noisy_channels_before_interpolation = (
            reference.noisy_channels_before_interpolation
        )
        self.noisy_channels_after_interpolation = (
            reference.noisy_channels_after_interpolation
        )
        self.bad_before_interpolation = reference.bad_before_interpolation
        self.EEG_before_interpolation = reference.EEG_before_interpolation
        self.reference_before_interpolation = reference.reference_signal
        self.reference_after_interpolation = reference.reference_signal_new
        self.interpolated_channels = reference.interpolated_channels
        self.still_noisy_channels = reference.still_noisy_channels
        self.ransac_performed = reference.ransac_performed

    def fit(self):
        """Run the whole PREP pipeline."""
        self.remove_line_noise()
        self.robust_reference(self.prep_params["max_iterations"])

        return self
