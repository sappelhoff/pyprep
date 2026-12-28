"""Module for PREP pipeline."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import warnings
from numbers import Real

import mne
import numpy as np
from mne.utils import check_random_state

from pyprep.reference import Reference
from pyprep.removeTrend import _filter_slices, removeTrend
from pyprep.utils import _find_dropouts, _warn_channel_wise


class PrepPipeline:
    """Early stage preprocessing (PREP) of EEG data.

    This class implements the functionality  of the PREP (preprocessing
    pipeline) for EEG data described in [1]_.

    Parameters
    ----------
    raw : mne.io.Raw
        The data. Channel types must be correctly assigned (e.g.,
        ocular channels are assigned the type 'eog').
    prep_params : dict
        Parameters of PREP which include at least the following keys:

        - ref_chs : {list, np.ndarray, 'eeg'}
            - A list of channel names to be used for rereferencing.
              These channels will be used to construct the reference
              signal.
              Can be a str 'eeg' to use all EEG channels, which is recommended.
              For another reference, such as the mastoids, also use 'eeg' here,
              and call :meth:`mne.io.Raw.set_eeg_reference` on the output.
        - reref_chs : {list, np.ndarray, 'eeg'}
            - A list of channel names to define from which channels the
              reference signal will be subtracted.
              Can be a str 'eeg' to use all EEG channels.
        - line_freqs : {np.ndarray, list}
            - list of floats indicating frequencies to be removed.
              For example, for 60Hz you may specify
              ``np.arange(60, sfreq / 2, 60)``. Specify an empty list to
              skip the line noise removal step.
        - max_iterations : int | None
            - Limits the iterations of robust referencing, see
              :meth:`robust_reference`. Defaults to ``4``, which ``None`` stands
              for as well.

        Other keys are ignored, with a warning.
    montage : mne.channels.DigMontage
        Digital montage of EEG data.
    ransac : bool
        Whether or not to use RANSAC for noisy channel detection in addition to
        the other methods in :class:`~pyprep.NoisyChannels`. RANSAC can detect
        bad channels that other methods are unable to catch, but also slows down
        noisy channel detection considerably. Defaults to ``True``.
    channel_wise, max_chunk_size : None
        Have no effect.

        .. deprecated:: 0.11.0
            These parameters will be removed in version 0.13.0.
    random_state : {int, None, np.random.RandomState} | None
        The random seed at which to initialize the class. This can be ``None``,
        an integer, or a :class:`~numpy.random.RandomState` object. If ``None``,
        NumPy's global random state is used. Defaults to ``None``.
    filter_kwargs : {dict, None} | None
        Optional keywords arguments to be passed on to mne.filter.notch_filter.
        Do not set the "x", "Fs", and "freqs" arguments via the filter_kwargs
        parameter, but use the "raw" and "prep_params" parameters instead.
        The given arguments replace all of pyprep's filter settings: without
        a "method" key, MNE's default FIR notch filter is used.
        The "copy" argument is ignored, because the filter always has to work
        on a copy of the data.
        If None is passed, the pyprep default settings for filtering are used
        instead.
    reject_by_annotation : {None, 'omit'} | None
        How to handle BAD-annotated time segments (annotations starting with
        "BAD" or "bad") during channel quality assessment. If ``'omit'``,
        clean segments are filtered separately, then concatenated for channel
        quality assessment. Segments too short for the multitaper notch are
        left unchanged at the line-noise removal stage, with a warning.
        If ``None`` (default), annotations are ignored and the
        full recording is used. This is useful when recordings contain breaks
        or movement artifacts that shouldn't influence channel rejection
        decisions.
    matlab_strict : bool
        Whether or not PyPREP should strictly follow MATLAB PREP's internal
        math, ignoring any improvements made in PyPREP over the original code
        (see :ref:`matlab-diffs` for more details). Defaults to ``False``.

    Notes
    -----
    With ``reject_by_annotation="omit"``, BAD segments stay in the output. They
    are re-referenced and interpolated like the other data, but keep their line
    noise.

    Attributes
    ----------
    raw : mne.io.Raw
        The data including eeg and non eeg channels, with all eeg channels
        first. It is unprocessed if accessed before the fit method, processed
        if accessed after a successful fit method.
    raw_eeg : mne.io.Raw
        The only-eeg part of the data. It is unprocessed if accessed before
        the fit method, processed if accessed after a successful fit method.
    raw_non_eeg : {mne.io.Raw, None}
        The non-eeg part of the data. It is not processed when calling
        the fit method. If the input was only EEG it will be None.
    noisy_channels_original : dict
       Detailed bad channels in each criteria before robust reference.
    noisy_channels_before_interpolation : dict
        Detailed bad channels in each criteria just before interpolation.
    noisy_channels_after_interpolation : dict
        Detailed bad channels in each criteria just after interpolation.
    bad_before_interpolation : list
        bad channels after robust reference but before interpolation, including
        those that were flat, almost dead, or bad by SNR or dropout in the original
        recording
    EEG_before_interpolation : np.ndarray
        EEG data in volts before the interpolation
    reference_before_interpolation : np.ndarray
        Reference signal in volts before interpolation.
    reference_after_interpolation : np.ndarray
        Reference signal in volts after interpolation.
    interpolated_channels : list
        Names of the interpolated channels.
    still_noisy_channels : list
        Names of the noisy channels after interpolation.
    ransac_performed : bool
        ``False`` if RANSAC was switched off, or if it was skipped in at least one
        round of bad channel detection because too few good channels were left.

    References
    ----------
    .. [1] Bigdely-Shamlo, N., Mullen, T., Kothe, C., Su, K. M., Robbins, K. A.
       (2015). The PREP pipeline: standardized preprocessing for large-scale
       EEG analysis. Frontiers in Neuroinformatics, 9, 16.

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

        # split eeg and non eeg channels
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
        # so it is not set for that object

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

        # Initialize attributes to be filled in later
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
        """Return a version of self.raw_eeg that includes the non-eeg channels."""
        full_raw = self.raw_eeg.copy()
        if self.raw_non_eeg is None:
            return full_raw
        else:
            return full_raw.add_channels([self.raw_non_eeg], force_update_info=True)

    def remove_line_noise(self, line_freqs=None):
        """Remove line noise from all EEG channels.

        Line noise is removed by detrending the signal, applying a notch filter,
        and adding the slow drifts back. By default the notch filter uses MNE's
        ``spectrum_fit`` method, which attempts to isolate and remove line noise
        while preserving unrelated background signal in the same frequency ranges
        (to minimize distortions in the power-spectral density). The filter can be
        configured via the ``filter_kwargs`` argument of :class:`PrepPipeline`.

        An empty list of frequencies skips the stage.

        Parameters
        ----------
        line_freqs : {np.ndarray, list, None}, optional
            A list of the frequencies (in Hz) at which line noise should be removed
            (e.g., ``np.arange(60, sfreq / 2, 60)`` for a recording with a powerline
            noise of 60 Hz). If ``None`` (default), the ``"line_freqs"`` entry of the
            ``prep_params`` passed to :class:`PrepPipeline` is used.

        """
        if line_freqs is None:
            line_freqs = self.prep_params["line_freqs"]
        if line_freqs is not None and np.size(line_freqs) == 0:
            self._line_noise_removed = True
            return

        # Remove line noise. When no filter kwargs are given, fall back to PREP's
        # default ``spectrum_fit`` settings; otherwise use the provided kwargs.
        filter_kwargs = self.filter_kwargs
        if filter_kwargs is None:
            filter_kwargs = dict(
                method="spectrum_fit", mt_bandwidth=2, p_value=0.01, filter_length="10s"
            )
        reject = self.ransac_settings["reject_by_annotation"]
        spans = _filter_slices(self.raw_eeg, reject, self.matlab_strict)
        min_samples = 0
        if (
            reject == "omit"
            and not self.matlab_strict
            and filter_kwargs.get("method") == "spectrum_fit"
        ):
            bandwidth = filter_kwargs.get("mt_bandwidth")
            # DPSS needs time-bandwidth product >= 0.5. Without a bandwidth,
            # MNE uses a fixed half-bandwidth of 4, which requires N > 8.
            if bandwidth is None:
                min_samples = 9
            elif isinstance(bandwidth, Real) and 0 < bandwidth < self.sfreq:
                min_samples = max(2, self.sfreq / bandwidth)

        n_times = self.raw_eeg.n_times
        if spans == [slice(0, n_times)] and n_times >= min_samples:
            self.EEG_new = removeTrend(
                self.EEG_raw, self.sfreq, matlab_strict=self.matlab_strict
            )
            # Filtering in place would overwrite EEG_new, which is still needed
            # below to add the slow drifts back.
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
            # The notch operates on a private buffer, never on the caller's data.
            notch_kwargs = dict(filter_kwargs, copy=False)
            skipped = 0
            for span in spans:
                detrended = self.EEG_new[:, span]
                removeTrend(detrended, self.sfreq, copy=False)
                clean = self.EEG_clean[:, span]
                clean[:] = detrended
                if span.stop - span.start < min_samples:
                    skipped += 1
                    continue
                clean[:] = mne.filter.notch_filter(
                    clean, self.sfreq, line_freqs, **notch_kwargs
                )
                self.EEG[:, span] -= detrended
                self.EEG[:, span] += clean
            if skipped:
                warnings.warn(
                    f"Skipping notch filtering on {skipped} clean segment(s) too short "
                    "for the multitaper bandwidth; original samples were retained.",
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
        """Perform robust referencing on the EEG signal and detect bad channels.

        This method uses an iterative approach to estimate a robust average
        reference signal free of contamination from bad channels, as detected
        automatically using the methods of :class:`~pyprep.NoisyChannels`. Once
        estimated, the robust average reference is applied to the data and bad
        channel detection is re-run to flag any noisy or unusable channels
        post-reference.

        By default, this method will also interpolate the signals of any channels
        detected as bad following robust referencing, re-reference the data
        accordingly, and re-detect any remaining bad channels.

        As in MATLAB PREP, channels that are bad-by-SNR in the first detection,
        before referencing, are left out of the reference and are always
        interpolated, even if they are not flagged anymore after referencing.

        Parameters
        ----------
        max_iterations : {int, None}, optional
            The number of iterations allowed beyond the first: the reference is
            updated at most ``max_iterations + 1`` times. Iterations stop earlier
            if the set of bad channels no longer changes, but not before the second
            update (unless ``max_iterations=0``). One more round of noisy channel
            detection is run than there are updates, so at least three for
            ``max_iterations >= 1``. If ``None`` (default), the
            ``"max_iterations"`` entry of the ``prep_params`` passed to
            :class:`PrepPipeline` is used.
        interpolate_bads : bool, optional
            Whether or not any remaining bad channels following robust referencing
            should be interpolated or left as-is. Defaults to ``True``.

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

        # Perform robust referencing on the signal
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
        # Step 1: Adaptive line noise removal
        self.remove_line_noise()

        # Step 2: Robust Referencing
        self.robust_reference(self.prep_params["max_iterations"])

        return self
