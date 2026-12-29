"""Find bad channels."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import logging
import warnings
from copy import deepcopy

import mne
import numpy as np
from mne.bem import _fit_sphere
from mne.utils import check_random_state
from scipy import signal

from pyprep.ransac import _TooFewChannelsError, find_bad_by_ransac
from pyprep.removeTrend import removeTrend
from pyprep.utils import (
    _filter_design,
    _mad,
    _mat_iqr,
    _mat_quantile,
    _warn_channel_wise,
)

logger = logging.getLogger(__name__)


class NoisyChannels:
    """Detect bad channels in an EEG recording with the methods of PREP [1]_.

    Run all methods with :meth:`find_all_bads`, or single ones. Channels of other types
    than EEG are ignored.

    Parameters
    ----------
    raw : mne.io.Raw
        The recording.
    do_detrend : bool
        Whether to remove slow drifts (below 1 Hz) before the detection. Only set this
        to ``False`` if they have already been removed. Defaults to ``True``.
    random_state : int | np.random.Generator | np.random.RandomState | None
        The random seed for RANSAC. If ``None`` (default), NumPy's global random state
        is used.
    matlab_strict : bool
        Whether to follow MATLAB PREP where PyPREP deviates from it, see
        :ref:`matlab-diffs`. Defaults to ``False``.
    ransac : bool
        Whether to use RANSAC, which finds bad channels that the other methods miss, but
        is slow. Defaults to ``True``.
    correlation : bool
        Whether to flag channels with a low correlation to others. Dropouts are detected
        in any case. Defaults to ``True``.
    bad_by_manual : list of str | None
        Channels that are known to be bad, in addition to those in ``raw.info["bads"]``.
        They are reported as bad, and not used to find others. Defaults to ``None``.
    reject_by_annotation : 'omit' | None
        If ``'omit'``, segments with annotations that start with "bad" in any case are
        left out, and the segments between them are high-pass filtered separately. If
        ``None`` (default), annotations are ignored.
    average_reference : bool
        Whether to subtract the average of the usable channels before the detection.
        Channels that are flat, contain NaN, or were marked as bad are left out of the
        average. Flat channels, NaN, and dropouts are detected without this reference.
        Not available with ``matlab_strict``. Defaults to ``False``.

    References
    ----------
    .. [1] Bigdely-Shamlo, N., Mullen, T., Kothe, C., Su, K. M., Robbins, K. A.
       (2015). The PREP pipeline: standardized preprocessing for large-scale EEG
       analysis. Frontiers in Neuroinformatics, 9, 16.

    """

    def __init__(
        self,
        raw,
        do_detrend=True,
        random_state=None,
        matlab_strict=False,
        *,
        ransac=True,
        correlation=True,
        bad_by_manual=None,
        reject_by_annotation=None,
        average_reference=False,
    ):
        assert isinstance(raw, mne.io.BaseRaw)

        raw.load_data()
        self.raw_mne = raw.copy()
        bad_by_manual = bad_by_manual if bad_by_manual else []
        unknown = set(bad_by_manual) - set(raw.ch_names)
        if unknown:
            logger.warning(f"Ignoring unknown channels in bad_by_manual: {unknown}")
        self.bad_by_manual = list(set(bad_by_manual + raw.info["bads"]) - unknown)
        self.raw_mne.pick("eeg")
        self.sample_rate = raw.info["sfreq"]
        self.matlab_strict = matlab_strict

        msg = f"ransac must be boolean, got: {ransac}"
        assert isinstance(ransac, bool), msg
        self.ransac = ransac

        msg = f"correlation must be boolean, got: {correlation}"
        assert isinstance(correlation, bool), msg
        self.correlation = correlation

        if reject_by_annotation is not None and reject_by_annotation != "omit":
            raise ValueError(
                f"reject_by_annotation must be None or 'omit', "
                f"got: {reject_by_annotation}"
            )
        if matlab_strict and reject_by_annotation is not None:
            logger.warning(
                "reject_by_annotation is not available in MATLAB PREP. "
                f"Setting reject_by_annotation to None (was '{reject_by_annotation}')."
            )
            reject_by_annotation = None
        self.reject_by_annotation = reject_by_annotation

        if do_detrend:
            if reject_by_annotation == "omit":
                # Filtering across BAD segments would spread NaN and artifacts
                self.raw_mne.filter(
                    l_freq=1.0,
                    h_freq=None,
                    skip_by_annotation=("edge", "bad"),
                    verbose=False,
                )
            else:
                self.raw_mne._data = removeTrend(
                    self.raw_mne._data,
                    self.sample_rate,
                    matlab_strict=matlab_strict,
                    copy=False,
                )

        msg = f"average_reference must be boolean, got: {average_reference}"
        assert isinstance(average_reference, bool), msg
        if matlab_strict and average_reference:
            logger.warning(
                "average_reference is not available in MATLAB PREP. "
                "Setting average_reference to False."
            )
            average_reference = False
        self.average_reference = average_reference

        if reject_by_annotation is not None:
            bad_annots = [
                a
                for a in raw.annotations
                if a["description"].startswith(("BAD", "bad"))
            ]
            n_bad_segments = len(bad_annots)
            if n_bad_segments > 0:
                total_bad_time = sum(a["duration"] for a in bad_annots)
                recording_length = raw.times[-1]
                bad_percentage = (total_bad_time / recording_length) * 100
                mean_duration = total_bad_time / n_bad_segments
                if bad_percentage > 15 and mean_duration < 5.0:
                    logger.warning(
                        f"Found {n_bad_segments} BAD segments covering "
                        f"{bad_percentage:.1f}% of the recording with mean duration "
                        f"{mean_duration:.1f}s. Using reject_by_annotation with many "
                        "short segments may introduce edge effects from concatenation. "
                        "This feature is intended for excluding a small number of "
                        "longer segments (e.g., recording breaks)."
                    )

        # Extra data for debugging
        self._extra_info = {
            "bad_by_deviation": {},
            "bad_by_hf_noise": {},
            "bad_by_correlation": {},
            "bad_by_dropout": {},
            "bad_by_psd": {},
            "bad_by_ransac": {},
        }

        self.random_state = check_random_state(random_state)

        self.bad_by_nan = []
        self.bad_by_flat = []
        self.bad_by_deviation = []
        self.bad_by_hf_noise = []
        self.bad_by_correlation = []
        self.bad_by_SNR = []
        self.bad_by_dropout = []
        self.bad_by_psd = []
        self.bad_by_ransac = []
        self.ransac_performed = False  # stays False if RANSAC is skipped

        ch_names = np.asarray(self.raw_mne.info["ch_names"])
        self.ch_names_original = ch_names
        self.n_chans_original = len(ch_names)
        self.n_samples_original = raw.n_times

        self.find_bad_by_nan_flat()
        bads_by_nan_flat = self.bad_by_nan + self.bad_by_flat

        bads_unusable = self.bad_by_manual + bads_by_nan_flat

        self.usable_idx = np.isin(ch_names, bads_unusable, invert=True)
        self.EEGData = self.raw_mne.get_data(
            picks=ch_names[self.usable_idx],
            reject_by_annotation=self.reject_by_annotation,
        )
        self.n_samples = self.EEGData.shape[1]
        self.EEGFiltered = None

        self.ch_names_new = np.asarray(ch_names[self.usable_idx])
        self.n_chans_new = len(self.ch_names_new)

        # Dropout detection adds this signal back
        self._reference_signal = None
        if self.average_reference:
            if self.n_chans_new < 2:
                logger.warning(
                    "Not average referencing: %s usable channel(s) left after "
                    "excluding NaN, flat, and manually marked channels.",
                    self.n_chans_new,
                )
            else:
                self._reference_signal = self.EEGData.mean(axis=0, keepdims=True)
                self.EEGData -= self._reference_signal

    def _get_filtered_data(self):
        """Low-pass filter the EEG signal if the sampling rate is above 100 Hz."""
        data = self.EEGData
        if self.sample_rate <= 100:
            return data.copy()

        if not self.matlab_strict:
            return mne.filter.filter_data(
                data,
                self.sample_rate,
                l_freq=None,
                h_freq=45,
                h_trans_bandwidth=5,
                verbose=False,
            )

        lowpass_filter = _filter_design(
            N_order=100,
            amp=np.array([1, 1, 0, 0]),
            freq=np.array([0, 90 / self.sample_rate, 100 / self.sample_rate, 1]),
        )
        return signal.filtfilt(lowpass_filter, 1, data, axis=-1)

    def get_bads(self, verbose=False, as_dict=False):
        """Get the channels that have been flagged as bad so far.

        Parameters
        ----------
        verbose : bool
            Whether to log a summary at the ``"INFO"`` level. Defaults to ``False``.
        as_dict : bool
            Whether to return the channels per criterion. Defaults to ``False``.

        Returns
        -------
        bads : list of str | dict
            The names of all bad channels, or a dict with a list per criterion and all
            of them in ``"bad_all"``.
        """
        bads = {
            "bad_by_nan": self.bad_by_nan,
            "bad_by_flat": self.bad_by_flat,
            "bad_by_deviation": self.bad_by_deviation,
            "bad_by_hf_noise": self.bad_by_hf_noise,
            "bad_by_correlation": self.bad_by_correlation,
            "bad_by_SNR": self.bad_by_SNR,
            "bad_by_dropout": self.bad_by_dropout,
            "bad_by_psd": self.bad_by_psd,
            "bad_by_ransac": self.bad_by_ransac,
            "bad_by_manual": self.bad_by_manual,
        }

        all_bads = set()
        for bad_chs in bads.values():
            all_bads.update(bad_chs)

        name_map = {
            "nan": "NaN",
            "hf_noise": "HF noise",
            "psd": "PSD",
            "ransac": "RANSAC",
        }
        if verbose:
            out = f"Found {len(all_bads)} uniquely bad channels:\n"
            for bad_type, bad_chs in bads.items():
                bad_type = bad_type.replace("bad_by_", "")
                if bad_type in name_map.keys():
                    bad_type = name_map[bad_type]
                out += f"\n{len(bad_chs)} by {bad_type}: {bad_chs}\n"
            logger.info(out)

        if as_dict:
            bads["bad_all"] = list(all_bads)
        else:
            bads = list(all_bads)

        return bads

    def find_all_bads(
        self,
        *,
        ransac=None,
        channel_wise=None,
        max_chunk_size=None,
        correlation=None,
        reject_by_annotation=None,
    ):
        """Run all methods to detect bad channels, except :meth:`find_bad_by_PSD`.

        Parameters
        ----------
        ransac, correlation : bool | None
            Replace the values given to :class:`~pyprep.NoisyChannels`, unless they are
            ``None`` (default).
        channel_wise, max_chunk_size : None
            Have no effect.

            .. deprecated:: 0.11.0
                These parameters will be removed in version 0.13.0.
        reject_by_annotation : 'omit' | None
            Has no effect here: pass it to :class:`~pyprep.NoisyChannels`.
        """
        _warn_channel_wise(channel_wise, max_chunk_size)

        # Only accepted so that `Reference` can pass its settings as they are
        del reject_by_annotation  # unused, applied in __init__
        if ransac is not None and ransac != self.ransac:
            msg = f"ransac must be boolean, got: {ransac}"
            assert isinstance(ransac, bool), msg
            logger.warning(
                "Overwriting `ransac` value. "
                f"Was `{self.ransac}` at instantiation "
                f"of NoisyChannels. Now setting to `{ransac}`."
            )
            self.ransac = ransac

        if correlation is not None and correlation != self.correlation:
            msg = f"correlation must be boolean, got: {correlation}"
            assert isinstance(correlation, bool), msg
            logger.warning(
                "Overwriting `correlation` value. "
                f"Was `{self.correlation}` at instantiation "
                f"of NoisyChannels. Now setting to `{correlation}`."
            )
            self.correlation = correlation

        # Flat channels and NaN are already detected in __init__
        self.find_bad_by_deviation()
        self.find_bad_by_hfnoise()
        self.find_bad_by_correlation()  # also detects dropouts
        if not self.correlation:
            self.bad_by_correlation = []
        self.find_bad_by_SNR()
        if self.ransac:
            self.find_bad_by_ransac()

    def find_bad_by_nan_flat(self, flat_threshold=1e-15):
        """Detect channels that contain NaN or are flat.

        A channel is flat if its standard deviation or its median absolute deviation is
        below the threshold. This method runs when a :class:`~pyprep.NoisyChannels`
        object is created, so that these channels do not affect the other methods.

        Parameters
        ----------
        flat_threshold : float
            The threshold in volts. Defaults to ``1e-15``, as in MATLAB PREP.
        """
        EEGData = self.raw_mne.get_data(reject_by_annotation=self.reject_by_annotation)

        nan_channel_mask = np.isnan(np.sum(EEGData, axis=1))
        nan_channels = self.ch_names_original[nan_channel_mask]

        flat_by_mad = _mad(EEGData, axis=1) < flat_threshold
        flat_by_stdev = np.std(EEGData, axis=1) < flat_threshold
        flat_channel_mask = flat_by_mad | flat_by_stdev
        flat_channels = self.ch_names_original[flat_channel_mask]

        self.bad_by_nan = nan_channels.tolist()
        self.bad_by_flat = flat_channels.tolist()

    def find_bad_by_deviation(self, deviation_threshold=5.0):
        """Detect channels with a much higher or lower amplitude than the others.

        The amplitude is a robust standard deviation, based on the interquartile range.
        Its z-score is ``(amplitude - median) / sd`` across channels, with a robust
        ``sd`` as well.

        Parameters
        ----------
        deviation_threshold : float
            The absolute z-score above which a channel is bad. Defaults to ``5.0``.
        """
        IQR_TO_SD = 0.7413  # Scales units of IQR to units of SD, assuming normality

        chan_amplitudes = _mat_iqr(self.EEGData, axis=1) * IQR_TO_SD
        amp_sd = _mat_iqr(chan_amplitudes) * IQR_TO_SD
        amp_median = np.nanmedian(chan_amplitudes)

        amplitude_zscore = np.zeros(self.n_chans_original)
        amplitude_zscore[self.usable_idx] = (chan_amplitudes - amp_median) / amp_sd

        abnormal_amplitude = np.abs(amplitude_zscore) > deviation_threshold
        deviation_channel_mask = np.isnan(amplitude_zscore) | abnormal_amplitude

        deviation_channels = self.ch_names_original[deviation_channel_mask]
        self.bad_by_deviation = deviation_channels.tolist()
        self._extra_info["bad_by_deviation"].update(
            {
                "median_channel_amplitude": amp_median,
                "channel_amplitude_sd": amp_sd,
                "robust_channel_deviations": amplitude_zscore,
            }
        )

    def find_bad_by_hfnoise(self, HF_zscore_threshold=5.0):
        """Detect channels with much more high-frequency noise than the others.

        The noise is the amplitude of the signal above 50 Hz, divided by the amplitude
        below. At sampling rates of 100 Hz or lower, no channel is flagged.

        Parameters
        ----------
        HF_zscore_threshold : float
            The robust z-score of the noise above which a channel is bad. Defaults to
            ``5.0``.
        """
        MAD_TO_SD = 1.4826  # Scales units of MAD to units of SD, assuming normality

        if self.EEGFiltered is None:
            self.EEGFiltered = self._get_filtered_data()

        noise_median, noise_sd = (0, 1)
        noise_zscore = np.zeros(self.n_chans_original)

        if self.sample_rate > 100:
            channels = zip(self.EEGData, self.EEGFiltered)
            noisiness = np.divide(
                np.array([_mad(ch - filtered) for ch, filtered in channels]),
                np.array([_mad(filtered) for filtered in self.EEGFiltered]),
            )
            # Not `_mad`, because the values may contain NaN
            noise_median = np.nanmedian(noisiness)
            noise_sd = np.nanmedian(np.abs(noisiness - noise_median)) * MAD_TO_SD
            noise_zscore[self.usable_idx] = (noisiness - noise_median) / noise_sd

        hf_mask = np.isnan(noise_zscore) | (noise_zscore > HF_zscore_threshold)
        hf_noise_channels = self.ch_names_original[hf_mask]

        self.bad_by_hf_noise = hf_noise_channels.tolist()
        self._extra_info["bad_by_hf_noise"].update(
            {
                "median_channel_noisiness": noise_median,
                "channel_noisiness_sd": noise_sd,
                "hf_noise_zscores": noise_zscore,
            }
        )

    def find_bad_by_correlation(
        self, correlation_secs=1.0, correlation_threshold=0.4, frac_bad=0.01
    ):
        """Detect channels that sometimes do not correlate with any other, and dropouts.

        The recording is split into windows. A window is bad for a channel if its
        highest absolute correlation with another channel (the 98th percentile) is below
        the threshold.

        A window is a dropout if the signal is flat: its median absolute deviation,
        before low-pass filtering and without an average reference, is below ``1e-15``
        volts. With ``matlab_strict``, that of the filtered signal has to be zero.

        Parameters
        ----------
        correlation_secs : float
            The length of the windows in seconds. Defaults to ``1.0``.
        correlation_threshold : float
            The correlation below which a window is bad. Defaults to ``0.4``.
        frac_bad : float
            The fraction of bad windows above which a channel is bad-by-correlation, and
            of dropouts above which it is bad-by-dropout. Defaults to ``0.01``.
        """
        IQR_TO_SD = 0.7413  # Scales units of IQR to units of SD, assuming normality

        # Same value as the default flat_threshold; MATLAB PREP requires zero.
        dropout_threshold = 1e-15

        if self.EEGFiltered is None:
            self.EEGFiltered = self._get_filtered_data()

        win_size = int(correlation_secs * self.sample_rate)
        win_count = (self.n_samples - 1) // win_size

        max_correlations = np.ones((win_count, self.n_chans_original))
        dropout = np.zeros((win_count, self.n_chans_original), dtype=bool)
        noiselevels = np.zeros((win_count, self.n_chans_original))
        channel_amplitudes = np.zeros((win_count, self.n_chans_original))

        for w in range(win_count):
            start, end = (w * win_size, (w + 1) * win_size)
            eeg_filtered = self.EEGFiltered[:, start:end]
            eeg_raw = self.EEGData[:, start:end]

            usable = self.usable_idx.copy()
            channel_amplitudes[w, usable] = _mat_iqr(eeg_raw, axis=1) * IQR_TO_SD

            eeg_amplitude = _mad(eeg_filtered, axis=1)
            if self.matlab_strict:
                is_dropout = eeg_amplitude == 0
            else:
                unreferenced = eeg_raw
                if self._reference_signal is not None:
                    unreferenced = eeg_raw + self._reference_signal[:, start:end]
                is_dropout = _mad(unreferenced, axis=1) < dropout_threshold
            dropout[w, usable] = is_dropout

            # Avoids divisions by zero below
            keep = (eeg_amplitude > 0) & ~is_dropout
            usable[usable] = keep
            eeg_raw = eeg_raw[keep, :]
            eeg_filtered = eeg_filtered[keep, :]
            eeg_amplitude = eeg_amplitude[keep]

            high_freq_amplitude = _mad(eeg_raw - eeg_filtered, axis=1)
            noiselevels[w, usable] = high_freq_amplitude / eeg_amplitude

            max_correlations[w, dropout[w, :]] = 0
            if eeg_filtered.shape[0] < 2:
                continue  # No pair of usable channels to correlate.
            win_correlations = np.corrcoef(eeg_filtered)
            abs_corr = np.abs(win_correlations - np.diag(np.diag(win_correlations)))
            max_correlations[w, usable] = _mat_quantile(abs_corr, 0.98, axis=0)

        thresholded_correlations = max_correlations < correlation_threshold
        fraction_bad_corr_windows = np.mean(thresholded_correlations, axis=0)
        bad_correlation_mask = fraction_bad_corr_windows > frac_bad
        bad_correlation_channels = self.ch_names_original[bad_correlation_mask]

        fraction_dropout_windows = np.mean(dropout, axis=0)
        dropout_mask = fraction_dropout_windows > frac_bad
        dropout_channels = self.ch_names_original[dropout_mask]

        self.bad_by_correlation = bad_correlation_channels.tolist()
        self.bad_by_dropout = dropout_channels.tolist()
        self._extra_info["bad_by_correlation"] = {
            "max_correlations": np.transpose(max_correlations),
            "median_max_correlations": np.median(max_correlations, axis=0),
            "bad_window_fractions": fraction_bad_corr_windows,
        }
        self._extra_info["bad_by_dropout"] = {
            "dropouts": np.transpose(dropout.astype(np.int8)),
            "bad_window_fractions": fraction_dropout_windows,
        }
        self._extra_info["bad_by_deviation"]["channel_amplitudes"] = channel_amplitudes
        self._extra_info["bad_by_hf_noise"]["noise_levels"] = noiselevels

    def find_bad_by_SNR(self):
        """Detect channels that are bad by both high-frequency noise and correlation."""
        if not len(self._extra_info["bad_by_hf_noise"]) > 1:
            self.find_bad_by_hfnoise()
        if not len(self._extra_info["bad_by_correlation"]) and self.correlation:
            self.find_bad_by_correlation()
        bad_by_hf = set(self.bad_by_hf_noise)
        bad_by_corr = set(self.bad_by_correlation)

        self.bad_by_SNR = list(bad_by_corr.intersection(bad_by_hf))

    def find_bad_by_PSD(self, zscore_threshold=3.0, fmin=1.0, fmax=45.0):
        """Detect channels with an abnormally high power spectral density (PSD).

        .. deprecated:: 0.11.0
            This method and ``bad_by_psd`` will be removed in version 0.13.0, because
            most channels that only this method flags are good (:gh:`251`).
            :meth:`find_all_bads` does not run it anymore.

        This method is not part of MATLAB PREP. A channel is bad if

        - its power is much higher than that of the others in one of three bands (up to
          15 Hz, 15 to 30 Hz, and above 30 Hz), or
        - its mean log power is more than 8 dB higher in the high band than in the low
          band, which is unusual for EEG and suggests muscle artifacts or a bad contact.

        Low power is not flagged, because it can reflect normal differences between
        channels.

        Parameters
        ----------
        zscore_threshold : float
            The robust z-score of the power in a band above which a channel is bad.
            Defaults to ``3.0``.
        fmin, fmax : float
            The frequency range in Hz. Defaults to ``1.0`` and ``45.0``, which excludes
            line noise.
        """
        warnings.warn(
            "find_bad_by_PSD will be removed in version 0.13.0, because most channels "
            "that only this method flags are good. See "
            "https://github.com/sappelhoff/pyprep/issues/251",
            FutureWarning,
            stacklevel=2,
        )
        MAD_TO_SD = 1.4826  # Scales units of MAD to units of SD, assuming normality

        fmax = min(fmax, self.sample_rate / 2)

        BAND_LOW = (fmin, 15.0)  # ~ delta, theta, alpha
        BAND_MID = (15.0, 30.0)  # ~ beta
        BAND_HIGH = (30.0, fmax)  # ~ gamma
        ONE_F_MARGIN_DB = 8.0

        if self.EEGFiltered is None:
            self.EEGFiltered = self._get_filtered_data()

        info = mne.create_info(
            ch_names=self.ch_names_new.tolist(),
            sfreq=self.sample_rate,
            ch_types="eeg",
        )
        raw_filtered = mne.io.RawArray(self.EEGFiltered, info, verbose=False)

        psd = raw_filtered.compute_psd(
            method="welch", fmin=fmin, fmax=fmax, verbose=False
        )
        psd_data = psd.get_data()
        freqs = psd.freqs
        log_psd = 10 * np.log10(psd_data)

        idx_low = (freqs >= BAND_LOW[0]) & (freqs < BAND_LOW[1])
        idx_mid = (freqs >= BAND_MID[0]) & (freqs < BAND_MID[1])
        idx_high = (freqs >= BAND_HIGH[0]) & (freqs <= BAND_HIGH[1])

        # The bands differ in their number of frequencies, so sums are not comparable
        band_power_low = np.mean(log_psd[:, idx_low], axis=1)
        band_power_mid = np.mean(log_psd[:, idx_mid], axis=1)
        band_power_high = np.mean(log_psd[:, idx_high], axis=1)

        def robust_zscore(values):
            """Compute z-scores with the median and the median absolute deviation."""
            median = np.median(values)
            sd = _mad(values) * MAD_TO_SD
            if sd > 0:
                return (values - median) / sd
            return np.zeros_like(values)

        zscore_low = robust_zscore(band_power_low)
        zscore_mid = robust_zscore(band_power_mid)
        zscore_high = robust_zscore(band_power_high)

        bad_by_band = (
            (zscore_low > zscore_threshold)
            | (zscore_mid > zscore_threshold)
            | (zscore_high > zscore_threshold)
        )

        # Smaller differences are common after average referencing
        bad_by_1f_violation = band_power_high - band_power_low > ONE_F_MARGIN_DB

        # Only for diagnostics: too sensitive to decide that a channel is bad
        eps = np.finfo(float).eps
        ratio_low_mid = band_power_low / (band_power_mid + eps)
        ratio_low_high = band_power_low / (band_power_high + eps)
        ratio_mid_high = band_power_mid / (band_power_high + eps)

        zscore_ratio_low_mid = robust_zscore(ratio_low_mid)
        zscore_ratio_low_high = robust_zscore(ratio_low_high)
        zscore_ratio_mid_high = robust_zscore(ratio_mid_high)

        bad_by_ratio = (
            (np.abs(zscore_ratio_low_mid) > zscore_threshold)
            | (np.abs(zscore_ratio_low_high) > zscore_threshold)
            | (np.abs(zscore_ratio_mid_high) > zscore_threshold)
        )

        bad_by_psd_usable = bad_by_band | bad_by_1f_violation

        psd_channel_mask = np.zeros(self.n_chans_original, dtype=bool)
        psd_channel_mask[self.usable_idx] = bad_by_psd_usable
        abnormal_psd_channels = self.ch_names_original[psd_channel_mask]

        psd_zscore = np.zeros(self.n_chans_original)
        max_band_zscore = np.maximum(
            np.abs(zscore_low), np.maximum(np.abs(zscore_mid), np.abs(zscore_high))
        )
        psd_zscore[self.usable_idx] = max_band_zscore

        self.bad_by_psd = abnormal_psd_channels.tolist()
        self._extra_info["bad_by_psd"].update(
            {
                "psd_zscore": psd_zscore,
                "band_power_low": band_power_low,
                "band_power_mid": band_power_mid,
                "band_power_high": band_power_high,
                "zscore_low": zscore_low,
                "zscore_mid": zscore_mid,
                "zscore_high": zscore_high,
                "bad_by_band": bad_by_band,
                "bad_by_1f_violation": bad_by_1f_violation,
                "bad_by_ratio": bad_by_ratio,
            }
        )

    def find_bad_by_ransac(
        self,
        n_samples=50,
        sample_prop=0.25,
        corr_thresh=0.75,
        frac_bad=0.4,
        corr_window_secs=5.0,
        channel_wise=None,
        max_chunk_size=None,
    ):
        """Detect channels that are not predicted well by the other channels.

        See :func:`~pyprep.ransac.find_bad_by_ransac` for the method. Channels that are
        already flagged by deviation, correlation, or dropout are neither used nor
        tested, so run these methods first. An empty ``bad_by_ransac`` says nothing
        about them.

        If too few good channels are left, a warning is logged and the attribute
        ``ransac_performed`` is ``False``.

        Parameters
        ----------
        n_samples : int
            The number of random subsets of channels. Defaults to ``50``.
        sample_prop : float
            The size of a subset, as a fraction of the usable channels. Defaults to
            ``0.25``.
        corr_thresh : float
            The correlation with the prediction below which a window is bad. Defaults to
            ``0.75``.
        frac_bad : float
            The fraction of bad windows above which a channel is bad. Defaults to
            ``0.4``.
        corr_window_secs : float
            The length of the windows in seconds. In recordings that are not longer than
            one window, no channel is flagged. Defaults to ``5.0``.
        channel_wise, max_chunk_size : None
            Have no effect.

            .. deprecated:: 0.11.0
                These parameters will be removed in version 0.13.0.
        """
        if self.EEGFiltered is None:
            self.EEGFiltered = self._get_filtered_data()

        _warn_channel_wise(channel_wise, max_chunk_size)
        exclude_from_ransac = (
            self.bad_by_correlation + self.bad_by_deviation + self.bad_by_dropout
        )

        if self.matlab_strict:
            rng = deepcopy(self.random_state)
        else:
            rng = self.random_state

        chn_pos = self.raw_mne._get_channel_positions(self.raw_mne.ch_names)
        if not self.matlab_strict:
            # The origin of MNE's coordinates is below the center of the head
            known = ~np.isnan(chn_pos).any(axis=1)
            chn_pos = chn_pos - _fit_sphere(chn_pos[known])[1]

        try:
            self.bad_by_ransac, ch_correlations_usable = find_bad_by_ransac(
                self.EEGFiltered,
                self.sample_rate,
                self.ch_names_new,
                chn_pos[self.usable_idx, :],
                exclude_from_ransac,
                n_samples,
                sample_prop,
                corr_thresh,
                frac_bad,
                corr_window_secs,
                random_state=rng,
                matlab_strict=self.matlab_strict,
            )
        except _TooFewChannelsError as error:
            logger.warning(f"Skipping RANSAC. {error}")
            self.bad_by_ransac, self.ransac_performed = [], False
            return
        self.ransac_performed = True

        n_ransac_windows = ch_correlations_usable.shape[0]
        ch_correlations = np.ones((n_ransac_windows, self.n_chans_original))
        ch_correlations[:, self.usable_idx] = ch_correlations_usable

        self._extra_info["bad_by_ransac"] = {
            "ransac_correlations": ch_correlations,
            "bad_window_fractions": np.mean(ch_correlations < corr_thresh, axis=0),
        }
