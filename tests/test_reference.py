"""Test Robust Reference."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MITs

from unittest import mock

import mne
import numpy as np
import pytest

from pyprep.reference import Reference
from pyprep.removeTrend import removeTrend

from .conftest import simulate_eeg


def _params(raw):
    return {"ref_chs": raw.ch_names, "reref_chs": raw.ch_names}


@pytest.mark.parametrize("problem", ["loud", "manual"])
def test_one_bad_channel(montage, problem):
    """With one bad channel, the output is close to that of the clean recording."""
    clean = simulate_eeg(montage)
    amplitude = clean.get_data().std()
    clean._data += 1e-4 * np.sin(2 * np.pi * 0.05 * clean.times)
    raw = clean.copy()
    bad = raw.ch_names.index("C3")
    if problem == "loud":
        raw._data[bad] *= 30
    else:
        # The signal of another electrode, which only the user can know
        raw._data[bad] = raw._data[raw.ch_names.index("P8")]
        raw.info["bads"] = ["C3"]

    # Bad channels are detected on high-pass filtered data
    _, estimate = Reference(raw, _params(raw), ransac=False).robust_reference()
    expected = removeTrend(clean.get_data(), raw.info["sfreq"]).mean(axis=0)
    assert np.std(estimate - expected) < 0.015 * amplitude

    reference = Reference(raw, _params(raw), ransac=False).perform_reference()
    assert "C3" in reference.interpolated_channels
    expected = clean.get_data().mean(axis=0)
    for estimate in (reference.reference_signal, reference.reference_signal_new):
        assert np.std(estimate - expected) < 0.015 * amplitude
    error = reference.raw.get_data() - (clean.get_data() - expected)
    assert error.std(axis=1).max() < 0.25 * amplitude


def test_reference_and_rereferenced_channels(montage):
    """The reported reference is the one that was removed, only where requested."""
    raw = simulate_eeg(montage)
    raw._data[5] = np.random.default_rng(1).normal(scale=2e-4, size=raw.n_times)
    raw.set_annotations(mne.Annotations([1], [2], ["an event"]))
    ref_chs, reref_chs = raw.ch_names[:20], raw.ch_names[:28]
    params = {"ref_chs": ref_chs.copy(), "reref_chs": reref_chs.copy()}
    reference = Reference(raw, params, ransac=False)
    reference.perform_reference()

    interpolated = reference.interpolated_channels
    assert raw.ch_names[5] in interpolated
    assert isinstance(interpolated, list)
    assert isinstance(reference.still_noisy_channels, list)
    assert params == {"ref_chs": ref_chs, "reref_chs": reref_chs}
    assert reference.raw.annotations == raw.annotations

    removed = raw.get_data() - reference.raw.get_data()
    for ch, ch_name in enumerate(raw.ch_names):
        if ch_name not in interpolated:
            in_reref = ch_name in reref_chs
            expected = reference.reference_signal_new if in_reref else 0
            np.testing.assert_allclose(removed[ch], expected, rtol=0, atol=1e-15)
    average = reference.raw.get_data(picks=ref_chs).mean(axis=0)
    np.testing.assert_allclose(average, 0, atol=1e-15)


def test_no_bad_channels(montage):
    """Without bad channels, the average of the reference channels is removed."""
    raw = simulate_eeg(montage)
    params = {"ref_chs": raw.ch_names[:20], "reref_chs": raw.ch_names}
    with mock.patch("pyprep.NoisyChannels.find_all_bads"):
        reference = Reference(raw, params, ransac=False).perform_reference()

    assert reference.noisy_channels_original["bad_all"] == []
    assert reference.noisy_channels["bad_all"] == []
    assert reference.interpolated_channels == []
    average = raw.get_data(picks=params["ref_chs"]).mean(axis=0)
    for estimate in (reference.reference_signal, reference.reference_signal_new):
        np.testing.assert_allclose(estimate, average, rtol=0, atol=1e-15)
    expected = raw.get_data() - average
    np.testing.assert_allclose(reference.raw.get_data(), expected, rtol=0, atol=1e-15)


def test_flat_channel_is_interpolated(montage):
    """A flat channel stays bad although it is not flat after referencing."""
    raw = simulate_eeg(montage)
    raw._data[5] = 0
    # Only flat and NaN channels are found, so nothing else can flag the channel
    with mock.patch("pyprep.NoisyChannels.find_all_bads"):
        reference = Reference(raw, _params(raw), ransac=False).perform_reference()
    assert reference.interpolated_channels == [raw.ch_names[5]]


def test_artifact_in_bad_segment(montage):
    """No detection stage looks at BAD segments, unless they are to be used."""
    raw = simulate_eeg(montage, seconds=40.5)
    during = (raw.times >= 10) & (raw.times < 20)
    raw._data[14, during] += 1e-3 * np.sin(2 * np.pi * 20 * raw.times[during])
    raw.set_annotations(mne.Annotations([9.5], [11], ["BAD_artifact"]))

    def stages_with_artifact(reject_by_annotation):
        reference = Reference(
            raw, _params(raw), ransac=False, reject_by_annotation=reject_by_annotation
        ).perform_reference()
        stages = {
            "original": reference.noisy_channels_original,
            "loop": reference.noisy_channels,
            "before interpolation": reference.noisy_channels_before_interpolation,
            "after interpolation": reference.noisy_channels_after_interpolation,
        }
        return [k for k, v in stages.items() if raw.ch_names[14] in v["bad_all"]]

    assert stages_with_artifact("omit") == []
    # Interpolation removes the artifact from the last stage
    expected = ["original", "loop", "before interpolation"]
    assert stages_with_artifact(None) == expected


@pytest.mark.usefixtures("raw", "montage")
def test_basic_input(raw, montage):
    """Test Reference output data type."""
    ch_names = raw.info["ch_names"]

    raw_tmp = raw.copy()
    raw_tmp.set_montage(montage)
    params = {"ref_chs": ch_names, "reref_chs": ch_names}
    reference = Reference(raw_tmp, params, ransac=False)
    reference.perform_reference()
    assert isinstance(reference.noisy_channels, dict)
    assert isinstance(reference.noisy_channels["bad_by_manual"], list)
    assert isinstance(reference.noisy_channels_original, dict)
    assert isinstance(reference.bad_before_interpolation, list)
    assert isinstance(reference.reference_signal, np.ndarray)
    assert isinstance(reference.interpolated_channels, list)
    assert isinstance(reference.still_noisy_channels, list)
    assert isinstance(reference.raw, mne.io.edf.edf.RawEDF)

    # Make sure the set of reference channels weren't modified by re-referencing
    assert params["ref_chs"] == reference.reference_channels


@pytest.mark.usefixtures("raw_clean")
def test_interpolate_bads_guards(raw_clean):
    """Test the guard rails on Reference.interpolate_bads."""
    ch_names = raw_clean.info["ch_names"]
    params = {"ref_chs": ch_names, "reref_chs": ch_names}

    # Detection results are irrelevant here, so skip them for speed
    with mock.patch("pyprep.NoisyChannels.find_all_bads", return_value=True):
        # Interpolating before robust referencing has run should fail
        reference = Reference(raw_clean, params, ransac=False)
        with pytest.raises(RuntimeError, match="must be performed"):
            reference.interpolate_bads()

        # After referencing without interpolation, a single call works...
        reference.perform_reference(interpolate_bads=False)
        assert reference.interpolated_channels is None
        reference.interpolate_bads()
        assert reference.interpolated_channels is not None

        # ...but interpolating a second time should fail
        with pytest.raises(RuntimeError, match="more than once"):
            reference.interpolate_bads()


@pytest.mark.usefixtures("raw_clean")
def test_clean_input(raw_clean):
    """Test robust referencing with a clean input signal."""
    ch_names = raw_clean.info["ch_names"]
    params = {"ref_chs": ch_names, "reref_chs": ch_names}

    # Here we monkey-patch Reference to skip bad channel detection, ensuring
    # a run with all clean channels is tested
    with mock.patch("pyprep.NoisyChannels.find_all_bads", return_value=True):
        reference = Reference(raw_clean, params, ransac=False)
        reference.robust_reference()

    assert len(reference.unusable_channels) == 0
    assert len(reference.noisy_channels_original["bad_all"]) == 0
    assert len(reference.noisy_channels["bad_all"]) == 0


@pytest.mark.usefixtures("raw_clean")
def test_all_bad_input(raw_clean):
    """Test robust reference when all reference channels are bad."""
    ch_names = raw_clean.info["ch_names"]
    params = {"ref_chs": ch_names, "reref_chs": ch_names}

    # Define a mock function to make all channels bad by deviation
    def _bad_by_dev(self):
        self.bad_by_deviation = self.ch_names_original.tolist()

    # Here we monkey-patch Reference to make all channels bad by deviation, allowing
    # us to test the 'too-few-good-channels' exception
    with mock.patch("pyprep.NoisyChannels.find_bad_by_deviation", new=_bad_by_dev):
        reference = Reference(raw_clean, params, ransac=False)
        with pytest.raises(ValueError):
            reference.robust_reference()


def test_remove_reference():
    """Test removing the reference."""
    signal = np.array([[1, 2, 3, 4], [0, 1, 2, 3], [3, 4, 5, 6]])
    reference = np.array([1, 1, 2, 2])
    with pytest.raises(ValueError):
        Reference.remove_reference(reference, reference)
    with pytest.raises(ValueError):
        Reference.remove_reference(signal, signal)
    with pytest.raises(ValueError):
        Reference.remove_reference(signal, reference[0:3])
    with pytest.raises(TypeError):
        Reference.remove_reference(signal, reference, np.array([1, 2]))
    assert np.array_equal(
        Reference.remove_reference(signal, reference, [1, 2]),
        np.array([[1, 2, 3, 4], [-1, 0, 0, 1], [2, 3, 3, 4]]),
    )
