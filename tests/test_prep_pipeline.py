"""Test the full PREP pipeline."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import warnings
from unittest import mock

import mne
import numpy as np
import pytest

from pyprep.prep_pipeline import PrepPipeline
from pyprep.reference import Reference

from .conftest import make_random_mne_object, simulate_eeg


@pytest.fixture(scope="module")
def prep_fit(raw, montage):
    """Return the result of `PrepPipeline.fit` without RANSAC."""
    prep_params = {
        "ref_chs": "eeg",
        "reref_chs": "eeg",
        "line_freqs": np.arange(60, raw.info["sfreq"] / 2, 60),
    }
    prep = PrepPipeline(raw.copy(), prep_params, montage, ransac=False, random_state=42)
    return prep.fit()


@pytest.mark.parametrize("processor", [Reference, PrepPipeline])
def test_nan_inside_and_outside_bad_annotation(raw_clean, montage, processor):
    """Only a NaN outside the annotated gap should flag its channel."""
    raw = raw_clean.copy().crop(tmax=30)
    sfreq = int(raw.info["sfreq"])
    raw._data[:, 10 * sfreq : 12 * sfreq] = np.nan
    raw.set_annotations(mne.Annotations([10], [2], ["BAD_gap"]))
    raw._data[0, 20 * sfreq] = np.nan
    params = dict(ref_chs=raw.ch_names, reref_chs=raw.ch_names, line_freqs=[50])
    if processor is Reference:
        result = Reference(raw, params, ransac=False, reject_by_annotation="omit")
        result.perform_reference()
    else:
        result = PrepPipeline(
            raw, params, montage, ransac=False, reject_by_annotation="omit"
        )
        result.fit()

    assert result.noisy_channels_original["bad_by_nan"] == [raw.ch_names[0]]
    assert np.isfinite(result.raw.get_data(reject_by_annotation="omit")).all()
    assert np.isnan(result.raw.get_data(start=10 * sfreq, stop=12 * sfreq)).all()


@pytest.mark.parametrize(
    "filter_kwargs",
    [None, {"method": "fir", "copy": True}, {"method": "fir", "copy": False}],
)
def test_line_noise_filtered_only_between_bad_segments(montage, filter_kwargs):
    """Clean intervals lose the line noise; an annotated interval is untouched."""
    sfreq = 250
    time = np.arange(30 * sfreq) / sfreq
    line_noise = 1e-5 * np.sin(2 * np.pi * 50 * time)
    signal = 2e-5 * np.sin(2 * np.pi * 9 * time)
    data = signal + line_noise
    data[13 * sfreq : 13 * sfreq + 3] = [np.nan, np.inf, -np.inf]
    raw = mne.io.RawArray(data[None, :].copy(), mne.create_info(["Cz"], sfreq, "eeg"))
    raw.set_annotations(mne.Annotations([0, 12], [0, 6], ["EDGE boundary", "BAD_gap"]))
    prep = PrepPipeline(
        raw,
        dict(ref_chs="eeg", reref_chs="eeg", line_freqs=[50]),
        montage,
        reject_by_annotation="omit",
        filter_kwargs=filter_kwargs,
    )
    prep.remove_line_noise()
    filtered = prep.raw_eeg.get_data()[0]
    np.testing.assert_array_equal(prep.EEG_raw[0], data)
    gap = slice(12 * sfreq, 18 * sfreq)
    np.testing.assert_array_equal(filtered[gap], data[gap])
    for start, stop in ((2, 10), (20, 28)):
        keep = slice(start * sfreq, stop * sfreq)
        np.testing.assert_allclose(filtered[keep], signal[keep], atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    "filter_kwargs,minimum",
    [
        (None, 125),
        (dict(method="spectrum_fit", mt_bandwidth=4), 63),
        (dict(method="spectrum_fit"), 9),
    ],
)
def test_short_clean_segments_skip_only_notch(montage, filter_kwargs, minimum):
    """Short prefix, island and suffix must not stop filtering longer intervals."""
    sfreq = 250
    # Alternate clean and BAD spans. One clean island is exactly at the limit.
    lengths = [1, 250, minimum - 1, 250, minimum, 250, 3000, 250, 2]
    bounds = np.r_[0, np.cumsum(lengths)]
    time = np.arange(bounds[-1]) / sfreq
    signal = 2e-5 * np.sin(2 * np.pi * 9 * time)
    data = signal + 1e-5 * np.sin(2 * np.pi * 50 * time)
    raw = mne.io.RawArray(data[None, :].copy(), mne.create_info(["Cz"], sfreq, "eeg"))
    raw.set_annotations(
        mne.Annotations(
            bounds[1:-1:2] / sfreq, np.array(lengths[1::2]) / sfreq, ["BAD_gap"] * 4
        )
    )
    prep = PrepPipeline(
        raw,
        dict(ref_chs="eeg", reref_chs="eeg", line_freqs=[50]),
        montage,
        reject_by_annotation="omit",
        filter_kwargs=filter_kwargs,
    )
    with pytest.warns(UserWarning, match="Skipping notch.*3") as caught:
        prep.remove_line_noise()
    assert sum("Skipping notch" in str(w.message) for w in caught) == 1
    output = prep.raw_eeg.get_data()[0]
    for i in (0, 2, 8):
        span = slice(bounds[i], bounds[i + 1])
        np.testing.assert_array_equal(output[span], data[span])
        np.testing.assert_array_equal(prep.EEG_clean[:, span], prep.EEG_new[:, span])
    assert not np.array_equal(
        prep.EEG_new[0, bounds[2] : bounds[3]], data[bounds[2] : bounds[3]]
    )
    # At the minimum length the notch runs; the longer segment preserves 9 Hz.
    span = slice(bounds[4], bounds[5])
    assert np.max(np.abs(output[span] - data[span])) > 1e-6
    interior = slice(bounds[6] + sfreq, bounds[7] - sfreq)
    np.testing.assert_allclose(output[interior], signal[interior], atol=1e-6, rtol=0)


@pytest.mark.usefixtures("raw", "montage")
def test_prep_pipeline_non_eeg(raw, montage):
    """Test prep pipeline with non eeg channels."""
    raw_copy = raw.copy()

    # make arbitrary non eeg channels from the register
    sfreq = raw_copy.info["sfreq"]  # Sampling frequency
    times = np.array(list(range(raw_copy.get_data().shape[1])))
    ch_names_non_eeg = ["misc" + str(i) for i in range(4)]
    ch_types_non_eeg = ["misc" for i in range(4)]
    raw_non_eeg, _, _ = make_random_mne_object(
        ch_names_non_eeg,
        ch_types_non_eeg,
        times,
        sfreq,
        rng=np.random.default_rng(1337),
    )

    raw_copy.add_channels([raw_non_eeg], force_update_info=True)

    prep_params = {
        "ref_chs": "eeg",
        "reref_chs": "eeg",
        "line_freqs": np.arange(60, sfreq / 2, 60),
    }
    prep = PrepPipeline(raw_copy, prep_params, montage, random_state=42)

    prep.fit()

    # correct non-eeg channels configured in init
    assert set(prep.ch_names_non_eeg) == set(ch_names_non_eeg)
    # original (all) channel names same as full_raw names
    assert set(prep.raw.ch_names) == set(raw_copy.ch_names)
    # names of raw (only eeg)  same as full names - non eeg names
    assert set(prep.raw_eeg.ch_names) == set(raw_copy.ch_names) - set(ch_names_non_eeg)
    # quantity of raw (only eeg) same as quantity of all - non eeg lists
    assert prep.raw_eeg.get_data().shape[0] == len(raw_copy.ch_names) - len(
        prep.ch_names_non_eeg
    )
    # quantity of channels in is the same as qty of full raw
    assert raw_copy.get_data().shape[0] == prep.raw.get_data().shape[0]


def test_line_noise_removed_with_copy_false(montage):
    """In-place filter_kwargs still remove line noise and keep slow drifts."""
    sfreq = 250
    times = np.arange(30 * sfreq) / sfreq
    signal = 2e-5 * np.sin(2 * np.pi * 9 * times)
    signal += 5e-5 * np.sin(2 * np.pi * 0.1 * times)
    line_noise = 1e-5 * np.sin(2 * np.pi * 50 * times)
    raw = mne.io.RawArray(
        (signal + line_noise)[np.newaxis], mne.create_info(["Cz"], sfreq, "eeg")
    )
    prep_params = {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": [50]}

    prep = PrepPipeline(
        raw, prep_params, montage, filter_kwargs={"method": "fir", "copy": False}
    )
    prep.remove_line_noise()

    # Leave out the edges, where the filters have transients
    inner = slice(5 * sfreq, -5 * sfreq)
    cleaned = prep.raw_eeg.get_data()[0]
    np.testing.assert_allclose(cleaned[inner], signal[inner], rtol=0, atol=1e-7)


@pytest.mark.parametrize("matlab_strict", [False, True])
def test_line_noise_removal_keeps_slow_drifts(montage, matlab_strict):
    """Slow drifts are added back after line-noise removal."""
    sfreq = 160
    times = np.arange(60 * sfreq) / sfreq
    drift = 1e-4 * np.sin(2 * np.pi * 0.05 * times)
    line_noise = 1e-5 * np.sin(2 * np.pi * 60 * times)
    raw = mne.io.RawArray(
        (drift + line_noise)[np.newaxis], mne.create_info(["Cz"], sfreq, "eeg")
    )
    prep_params = {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": [60]}

    prep = PrepPipeline(raw, prep_params, montage, matlab_strict=matlab_strict)
    prep.remove_line_noise()

    inner = slice(10 * sfreq, -10 * sfreq)
    cleaned = prep.raw_eeg.get_data()[0]
    np.testing.assert_allclose(cleaned[inner], drift[inner], rtol=0, atol=1e-6)


def test_line_freqs_argument(montage):
    """Frequencies given to remove_line_noise replace those in prep_params."""
    sfreq = 250
    times = np.arange(30 * sfreq) / sfreq
    at_50_hz, at_60_hz = (1e-5 * np.sin(2 * np.pi * f * times) for f in (50, 60))
    raw = mne.io.RawArray(
        (at_50_hz + at_60_hz)[np.newaxis], mne.create_info(["Cz"], sfreq, "eeg")
    )
    prep_params = {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": [60]}
    prep = PrepPipeline(raw, prep_params, montage)
    prep.remove_line_noise(line_freqs=[50])

    # Leave out the edges, where the filters have transients
    inner = slice(5 * sfreq, -5 * sfreq)
    cleaned = prep.raw_eeg.get_data()[0, inner]
    np.testing.assert_allclose(cleaned, at_60_hz[inner], rtol=0, atol=1e-6)


def test_fit_uses_filter_kwargs(montage):
    """A wide notch filter removes what the default method would keep."""
    raw = simulate_eeg(montage)
    tone = 3e-6 * np.sin(2 * np.pi * 46 * raw.times)
    raw._data[14] += tone
    prep_params = {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": [50]}

    def tone_left(filter_kwargs):
        prep = PrepPipeline(
            raw, prep_params, montage, ransac=False, filter_kwargs=filter_kwargs
        ).fit()
        assert raw.ch_names[14] not in prep.interpolated_channels
        return prep.raw.get_data()[14] @ tone / (tone @ tone)

    wide = {"method": "fir", "phase": "zero-double", "notch_widths": 20}
    assert tone_left(wide) < 0.1
    assert tone_left(None) > 0.9


@pytest.mark.parametrize(
    "setting",
    [{"matlab_strict": True}, {"reject_by_annotation": "omit"}, {"ransac": True}],
)
def test_settings_reach_robust_reference(montage, setting):
    """Without line noise, the pipeline does the same as Reference."""
    raw = simulate_eeg(montage, seconds=10.5)
    # One channel for each setting, bad only if that setting is on or off
    during = (raw.times >= 3) & (raw.times < 6)
    raw._data[14, during] += 1e-3 * np.sin(2 * np.pi * 20 * raw.times[during])
    raw.set_annotations(mne.Annotations([2.5], [4], ["BAD_artifact"]))
    raw._data[0] = raw._data[raw.ch_names.index("Oz")]
    prep_params = {"ref_chs": raw.ch_names, "reref_chs": raw.ch_names, "line_freqs": []}

    def reference(settings):
        rng = np.random.RandomState(3)
        result = Reference(raw, prep_params, random_state=rng, **settings)
        return result.perform_reference().raw.get_data(), rng.get_state()[1:3]

    settings = {"ransac": False} | setting
    expected, (expected_keys, expected_pos) = reference(settings)
    assert not np.allclose(expected, reference({"ransac": False})[0], atol=1e-9)

    rng = np.random.RandomState(3)
    prep = PrepPipeline(raw, prep_params, montage, random_state=rng, **settings).fit()
    np.testing.assert_array_equal(prep.raw.get_data(), expected)
    # Only RANSAC draws from the given random state, and the same numbers in both
    keys, pos = rng.get_state()[1:3]
    assert (pos != np.random.RandomState(3).get_state()[2]) == settings["ransac"]
    np.testing.assert_array_equal(keys, expected_keys)
    assert pos == expected_pos


@pytest.mark.filterwarnings("ignore:Robust referencing is being performed")
@pytest.mark.parametrize(
    "method, in_prep_params, kwargs",
    [
        ("fit", 2, {}),
        ("robust_reference", 2, {}),
        ("robust_reference", 4, {"max_iterations": 2}),
    ],
)
def test_max_iterations(montage, method, in_prep_params, kwargs):
    """Robust referencing stops at the limit if it always finds more bad channels.

    Like MATLAB PREP, it stops once the counter, which starts at 0, exceeds the
    limit. There is one detection before the loop and two after it.
    """
    raw = simulate_eeg(montage, seconds=4)
    prep_params = {
        "ref_chs": "eeg",
        "reref_chs": "eeg",
        "line_freqs": [],
        "max_iterations": in_prep_params,
    }
    n_detections = 0

    def find_one_more(self, **kwargs):
        nonlocal n_detections
        n_detections += 1
        self.bad_by_deviation = self.ch_names_original[:n_detections].tolist()

    with mock.patch("pyprep.NoisyChannels.find_all_bads", new=find_one_more):
        getattr(PrepPipeline(raw, prep_params, montage), method)(**kwargs)
    assert n_detections == 1 + (2 + 2) + 2


@pytest.mark.usefixtures("montage")
def test_prep_pipeline_keeps_prep_params(montage):
    """The prep_params dict of the user must not be changed."""
    sfreq = 100
    times = np.arange(10 * sfreq)
    prep_params = {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": []}
    prep_params_orig = prep_params.copy()

    ch_names = ["Fz", "Cz", "Pz", "Oz"]
    raw, _, _ = make_random_mne_object(
        ch_names, ["eeg"] * 4, times, sfreq, rng=np.random.default_rng(1)
    )
    prep = PrepPipeline(raw, prep_params, montage)
    assert prep_params == prep_params_orig
    assert prep.prep_params["ref_chs"] == ch_names
    assert prep.prep_params["max_iterations"] == 4

    # "eeg" must be resolved again for a recording with other channels
    ch_names = ["C3", "C4", "Cz"]
    raw, _, _ = make_random_mne_object(
        ch_names, ["eeg"] * 3, times, sfreq, rng=np.random.default_rng(2)
    )
    prep = PrepPipeline(raw, prep_params, montage)
    assert prep.prep_params["ref_chs"] == ch_names
    assert prep.prep_params["reref_chs"] == ch_names


@pytest.mark.parametrize("mains_freq, max_error", [(50.0, 0.35e-6), (50.02, 1e-6)])
def test_line_noise_removal_recovers_signal(montage, mains_freq, max_error):
    """Mains noise and its harmonic are removed, and the signal next to them stays.

    The nominal frequencies are given. MNE versions differ in how well they
    follow mains that are off by 0.02 Hz, which the larger tolerance allows for.
    """
    sfreq = 250
    times = np.arange(60 * sfreq) / sfreq
    rng = np.random.default_rng(0)
    signal = 2e-6 * rng.standard_normal((2, len(times)))
    for freq in (48, 52, 98, 102):
        signal += 5e-6 * np.sin(2 * np.pi * freq * times + rng.uniform(0, 2 * np.pi))
    line_noise = 1e-5 * np.sin(2 * np.pi * mains_freq * times + 1)
    line_noise += 3e-6 * np.sin(2 * np.pi * 2 * mains_freq * times + 2)
    raw = mne.io.RawArray(
        signal + [line_noise, np.zeros_like(line_noise)],
        mne.create_info(["Cz", "Pz"], sfreq, "eeg"),
    )
    prep_params = {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": [50, 100]}

    prep = PrepPipeline(raw, prep_params, montage)
    prep.remove_line_noise()

    inner = slice(10 * sfreq, -10 * sfreq)
    error = (prep.raw_eeg.get_data() - signal)[:, inner]
    error_noisy, error_clean = np.std(error, axis=1)
    assert error_noisy < max_error
    assert error_clean < 0.35e-6

    for harmonic, max_left in ((1, 0.5e-6), (2, 0.3e-6)):
        wave = np.exp(-2j * np.pi * harmonic * mains_freq * times[inner])
        assert 2 * np.abs(np.mean(error[0] * wave)) < max_left


def _pipeline_with_sinusoids(montage, freqs, **kwargs):
    """Return a pipeline for one channel, sampled at 250 Hz, with these sinusoids."""
    sfreq = 250
    times = np.arange(20 * sfreq) / sfreq
    data = 1e-5 * sum(np.sin(2 * np.pi * freq * times) for freq in freqs)
    raw = mne.io.RawArray(data[np.newaxis], mne.create_info(["Cz"], sfreq, "eeg"))
    prep_params = {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": freqs}
    return PrepPipeline(raw, prep_params, montage, **kwargs)


@pytest.mark.parametrize(
    "filter_kwargs, line_freqs",
    [
        (None, [50, 100]),
        ({"method": "spectrum_fit"}, np.array([50, 100])),
        ({"method": "fir"}, [50, 100]),
        ({"method": "iir"}, [50]),
        (None, [-50]),
    ],
)
def test_notch_width_does_not_depend_on_mne(montage, filter_kwargs, line_freqs):
    """The width is passed to MNE, whose default differs between versions."""
    prep = _pipeline_with_sinusoids(montage, line_freqs, filter_kwargs=filter_kwargs)
    with mock.patch("mne.filter.notch_filter", wraps=mne.filter.notch_filter) as notch:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            prep.remove_line_noise()
    np.testing.assert_array_equal(
        notch.call_args.kwargs["notch_widths"], [0.25, 0.5][: len(line_freqs)]
    )


def test_notch_width_in_segments_between_bad_annotations(montage):
    """Each segment is filtered with the same width as a whole recording."""
    prep = _pipeline_with_sinusoids(montage, [50, 100], reject_by_annotation="omit")
    prep.raw_eeg.set_annotations(mne.Annotations([8], [2], "BAD_break"))
    with mock.patch("mne.filter.notch_filter", wraps=mne.filter.notch_filter) as notch:
        prep.remove_line_noise()
    assert notch.call_count == 2
    for call in notch.call_args_list:
        np.testing.assert_array_equal(call.kwargs["notch_widths"], [0.25, 0.5])


def test_notch_widths_of_the_user_are_used(montage):
    """A wide notch in filter_kwargs also removes a signal next to the line."""
    inner = slice(5 * 250, -5 * 250)
    amplitudes = []
    for widths in ({}, {"notch_widths": 10}):
        filter_kwargs = {"method": "fir", **widths}
        prep = _pipeline_with_sinusoids(montage, [47], filter_kwargs=filter_kwargs)
        prep.remove_line_noise([50])
        amplitudes.append(np.abs(prep.raw_eeg.get_data()[0, inner]).max())
        assert filter_kwargs == {"method": "fir", **widths}
    assert amplitudes[0] > 0.95e-5
    assert amplitudes[1] < 0.05e-5


def test_automatic_line_noise_search_needs_no_notch_width(montage):
    """Without given frequencies, MNE finds the line itself."""
    prep = _pipeline_with_sinusoids(montage, [50])
    prep.prep_params["line_freqs"] = None
    prep.remove_line_noise()
    inner = slice(5 * 250, -5 * 250)
    assert np.abs(prep.raw_eeg.get_data()[0, inner]).max() < 0.05e-5


@pytest.mark.usefixtures("raw", "montage")
def test_prep_pipeline_stages_match_fit(raw, montage, prep_fit):
    """Running the stages manually should be identical to calling fit()."""
    sfreq = raw.info["sfreq"]
    prep_params = {
        "ref_chs": "eeg",
        "reref_chs": "eeg",
        "line_freqs": np.arange(60, sfreq / 2, 60),
    }

    # Run the stages one by one, with the settings of prep_fit
    prep_staged = PrepPipeline(
        raw.copy(), prep_params, montage, ransac=False, random_state=42
    )
    prep_staged.remove_line_noise()
    prep_staged.robust_reference()

    # The processed signals and detected bad channels should be identical
    np.testing.assert_allclose(prep_fit.raw.get_data(), prep_staged.raw.get_data())
    assert prep_fit.bad_before_interpolation == prep_staged.bad_before_interpolation
    assert prep_fit.interpolated_channels == prep_staged.interpolated_channels
    assert prep_fit.still_noisy_channels == prep_staged.still_noisy_channels


@pytest.mark.usefixtures("raw", "montage")
def test_prep_pipeline_skip_interpolation(raw, montage, prep_fit):
    """Robust referencing with interpolate_bads=False should skip interpolation."""
    sfreq = raw.info["sfreq"]
    prep_params = {
        "ref_chs": "eeg",
        "reref_chs": "eeg",
        "line_freqs": np.arange(60, sfreq / 2, 60),
    }

    # Same settings as prep_fit, but with the final interpolation disabled
    prep_noint = PrepPipeline(
        raw.copy(), prep_params, montage, ransac=False, random_state=42
    )
    prep_noint.remove_line_noise()
    prep_noint.robust_reference(interpolate_bads=False)

    # Bad channels detected post-reference are the same (interpolation is later)
    assert prep_noint.bad_before_interpolation == prep_fit.bad_before_interpolation
    assert prep_noint.reference_before_interpolation is not None
    assert prep_noint.EEG_before_interpolation is not None

    # The post-interpolation outputs were never computed
    assert prep_noint.interpolated_channels is None
    assert prep_noint.still_noisy_channels is None
    assert prep_noint.reference_after_interpolation is None
    assert prep_noint.noisy_channels_after_interpolation is None


@pytest.mark.usefixtures("raw", "montage")
def test_robust_reference_warns_without_line_noise(raw, montage):
    """robust_reference warns if line noise was not removed first, fit() does not."""
    sfreq = raw.info["sfreq"]
    prep_params = {
        "ref_chs": "eeg",
        "reref_chs": "eeg",
        "line_freqs": np.arange(60, sfreq / 2, 60),
    }

    # Detection results are irrelevant here, so skip them for speed
    with mock.patch("pyprep.NoisyChannels.find_all_bads", return_value=True):
        # Calling robust_reference directly, out of order, warns
        prep = PrepPipeline(
            raw.copy(), prep_params, montage, ransac=False, random_state=42
        )
        with pytest.warns(UserWarning, match="without prior line-noise"):
            prep.robust_reference(interpolate_bads=False)

        # Running the full pipeline through fit() must not emit that warning
        prep2 = PrepPipeline(
            raw.copy(), prep_params, montage, ransac=False, random_state=42
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            prep2.fit()
        assert not any("without prior line-noise" in str(w.message) for w in record)


@pytest.mark.usefixtures("raw", "montage")
def test_fit_without_line_freqs_does_not_warn(raw, montage):
    """An empty line_freqs is a deliberate skip and must not trigger a warning."""
    prep_params = {
        "ref_chs": "eeg",
        "reref_chs": "eeg",
        "line_freqs": [],
    }

    with mock.patch("pyprep.NoisyChannels.find_all_bads", return_value=True):
        prep = PrepPipeline(
            raw.copy(), prep_params, montage, ransac=False, random_state=42
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            prep.fit()
        assert not any("without prior line-noise" in str(w.message) for w in record)
