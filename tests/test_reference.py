"""Test Robust Reference."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

from unittest import mock

import mne
import numpy as np
import pytest
from mne.io.constants import FIFF

from pyprep.reference import Reference
from pyprep.removeTrend import removeTrend
from pyprep.utils import _eeglab_interpolate_bads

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
    assert interpolated == [raw.ch_names[5]]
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


def test_ransac_off_does_not_warn(raw_clean, caplog):
    """Switching off RANSAC is a setting, not a conflict to warn about."""
    raw = raw_clean.copy().crop(tmax=10)
    params = {"ref_chs": raw.ch_names, "reref_chs": raw.ch_names}
    Reference(raw, params, ransac=False).perform_reference(max_iterations=1)
    assert [r.message for r in caplog.records if r.levelname == "WARNING"] == []


@pytest.mark.usefixtures("raw_clean")
@pytest.mark.parametrize("matlab_strict", [False, True])
def test_no_second_reference_without_bads(raw_clean, matlab_strict):
    """Test that the robust reference is kept if no channel is bad at the end."""
    ch_names = raw_clean.ch_names
    params = {"ref_chs": ch_names, "reref_chs": ch_names}
    bads = ["Cz"]
    find_reference = Reference.robust_reference

    def _flag(self, **kwargs):
        self.bad_by_deviation = list(bads)

    def _no_bads_afterwards(self, *args):
        find_reference(self, *args)
        bads.clear()

    with (
        mock.patch(
            "pyprep.NoisyChannels.find_all_bads", autospec=True, side_effect=_flag
        ) as find_all_bads,
        mock.patch.object(Reference, "robust_reference", new=_no_bads_afterwards),
    ):
        reference = Reference(
            raw_clean, params, ransac=False, matlab_strict=matlab_strict
        ).perform_reference()
    assert reference.noisy_channels["bad_all"] == ["Cz"]
    assert reference.interpolated_channels == []
    # The bad channels do not change, so the reference is updated only twice. There is
    # one detection before the updates, one before and after each, and two at the end.
    assert find_all_bads.call_count == 1 + 3 + 2

    interpolated = raw_clean.copy()
    interpolated.info["bads"] = ["Cz"]
    if matlab_strict:
        _eeglab_interpolate_bads(interpolated)
    else:
        interpolated.interpolate_bads()
    robust_reference = interpolated.get_data().mean(axis=0)
    for actual, expected in (
        (reference.reference_signal_new, robust_reference),
        (reference.raw.get_data(), raw_clean.get_data() - robust_reference),
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.usefixtures("raw_clean")
@pytest.mark.parametrize(
    "bads, matlab_strict", [(["F3", "P4"], False), ([], False), ([], True)]
)
@pytest.mark.parametrize("reref", [slice(40, 64), slice(0, 56)])
def test_some_channels_not_rereferenced(raw_clean, bads, matlab_strict, reref):
    """Test that ``reref_chs`` may exclude reference channels or other channels."""
    ref_chs, reref_chs = raw_clean.ch_names[:40], raw_clean.ch_names[reref]
    assert "F3" in ref_chs and "P4" in reref_chs

    def _flag(self, **kwargs):
        self.bad_by_deviation = list(bads)

    with mock.patch("pyprep.NoisyChannels.find_all_bads", new=_flag):
        reference = Reference(
            raw_clean,
            {"ref_chs": ref_chs, "reref_chs": reref_chs},
            ransac=False,
            matlab_strict=matlab_strict,
        ).perform_reference()

    expected = raw_clean.copy()
    expected.info["bads"] = bads
    if bads:
        expected.interpolate_bads()
    average = expected.get_data(picks=ref_chs).mean(axis=0)
    expected._data[reref] -= average
    np.testing.assert_allclose(
        reference.reference_signal_new, average, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        reference.raw.get_data(), expected.get_data(), rtol=0, atol=1e-12
    )


@pytest.mark.usefixtures("raw_clean")
def test_reref_chs_do_not_affect_detection(raw_clean):
    """Test that channels are compared with the same reference in all of them."""
    ch_names = raw_clean.ch_names
    every, some = (
        Reference(
            raw_clean, {"ref_chs": ch_names, "reref_chs": reref_chs}, ransac=False
        ).perform_reference()
        for reref_chs in (ch_names, ch_names[:60])
    )
    assert set(some.interpolated_channels) == set(every.interpolated_channels)
    assert set(some.still_noisy_channels) == set(every.still_noisy_channels)


@pytest.mark.usefixtures("raw_clean")
def test_flat_channels_do_not_mislead_ransac(raw_clean):
    """Test that flat channels have the same effect as channels marked as bad."""
    flat = ["C3", "C1", "C5", "FC3", "CP3", "CP1", "CP5", "FC1"]
    raw = raw_clean.copy()
    raw._data[mne.pick_channels(raw.ch_names, flat)] = 0
    params = {"ref_chs": raw.ch_names, "reref_chs": raw.ch_names}
    found = Reference(raw, params, random_state=1).perform_reference()
    raw.info["bads"] = flat
    marked = Reference(raw, params, random_state=1).perform_reference()
    assert set(found.interpolated_channels) == set(marked.interpolated_channels)


@pytest.mark.usefixtures("raw_clean")
@pytest.mark.parametrize("matlab_strict", [False, True])
def test_manual_bads_have_no_influence(raw_clean, matlab_strict):
    """Test that the signals of manually marked channels do not affect the results."""
    ch_names = raw_clean.ch_names
    params = {"ref_chs": ch_names, "reref_chs": ch_names}
    raw_quiet = raw_clean.copy()
    raw_quiet.info["bads"] = ch_names[::5]
    raw_loud = raw_quiet.copy()
    disturbance = np.random.default_rng(42).normal(scale=1e-3, size=raw_loud.n_times)
    raw_loud._data[::5] += disturbance

    quiet, loud = (
        Reference(
            raw, params, ransac=False, matlab_strict=matlab_strict
        ).perform_reference()
        for raw in (raw_quiet, raw_loud)
    )
    for bad_type, channels in quiet.noisy_channels.items():
        assert sorted(loud.noisy_channels[bad_type]) == sorted(channels), bad_type
        assert len(channels) == len(set(channels)), bad_type
    np.testing.assert_allclose(
        loud.raw.get_data(), quiet.raw.get_data(), rtol=0, atol=1e-12
    )


@pytest.mark.usefixtures("raw_clean")
def test_flat_channel_is_bad_before_interpolation(raw_clean):
    """Test that a flat channel is reported although referencing adds a signal."""
    ch_names = raw_clean.ch_names
    raw_flat = raw_clean.copy()
    raw_flat._data[ch_names.index("Cz")] = 0
    params = {"ref_chs": ch_names, "reref_chs": ch_names}
    reference = Reference(raw_flat, params, ransac=False)
    reference.perform_reference(interpolate_bads=False)

    assert np.ptp(reference.raw.get_data(picks="Cz")) > 0
    assert reference.noisy_channels_before_interpolation["bad_by_flat"] == []
    assert "Cz" in reference.bad_before_interpolation

    bad_before_interpolation = set(reference.bad_before_interpolation)
    reference.interpolate_bads()
    assert set(reference.interpolated_channels) == bad_before_interpolation


@pytest.mark.usefixtures("raw_clean")
def test_non_eeg_channel_marked_as_bad(raw_clean):
    """Test that bad channels of other types are ignored, as they are not used."""
    raw = raw_clean.copy().set_channel_types({"Fpz": "eog"})
    ch_names = [ch for ch in raw.ch_names if ch != "Fpz"]
    params = {"ref_chs": ch_names, "reref_chs": ch_names}
    outputs = []
    for bads in (["Cz"], ["Cz", "Fpz"]):
        raw.info["bads"] = bads
        reference = Reference(raw, params, ransac=False).perform_reference()
        assert reference.noisy_channels["bad_by_manual"] == ["Cz"]
        outputs.append(reference.raw.get_data())
    np.testing.assert_array_equal(*outputs)


@pytest.mark.parametrize("ref_chs", [["Cz"], ["Pz", "Cz"]])
def test_too_few_good_reference_channels(raw_clean, ref_chs):
    """At least two reference channels must be good from the start."""
    raw = raw_clean.copy()
    raw._data[raw.ch_names.index("Cz")] = 0
    params = {"ref_chs": ref_chs, "reref_chs": raw.ch_names}
    with pytest.warns(UserWarning, match=f"only {len(ref_chs)} of 64 EEG channels"):
        reference = Reference(raw, params, ransac=False)
    with pytest.raises(ValueError, match=r"Fewer than two .*bad channels are \['Cz'\]"):
        reference.perform_reference()


def test_reference_channels_become_bad(raw_clean):
    """Reference channels that turn out to be bad in a later round also count."""
    ref_chs = raw_clean.ch_names[:32]
    params = {"ref_chs": ref_chs, "reref_chs": raw_clean.ch_names}
    reference = Reference(raw_clean, params, ransac=False)
    calls = []

    def _flag(self, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            self.bad_by_SNR = ref_chs[:15]
        else:
            self.bad_by_deviation = ref_chs[15:31]

    with (
        mock.patch("pyprep.NoisyChannels.find_all_bads", new=_flag),
        pytest.raises(ValueError, match="Fewer than two"),
    ):
        reference.robust_reference()


def test_output_is_marked_as_rereferenced(raw_clean):
    """MNE knows about the new reference, and can add a projection to it."""
    raw = raw_clean.copy()
    artifact = mne.compute_proj_raw(raw, n_grad=0, n_mag=0, n_eeg=1)
    raw.add_proj(artifact).set_eeg_reference(projection=True)
    params = {"ref_chs": raw.ch_names, "reref_chs": raw.ch_names}
    output = Reference(raw, params, ransac=False).perform_reference().raw
    assert output.info["custom_ref_applied"] == FIFF.FIFFV_MNE_CUSTOM_REF_ON
    assert output.info["projs"] == artifact

    output.set_eeg_reference(projection=True)
    assert output.info["custom_ref_applied"] == FIFF.FIFFV_MNE_CUSTOM_REF_OFF


@pytest.mark.parametrize("reref", [slice(40, 64), slice(0, 56)])
def test_strict_mode_mixes_references(raw_clean, reref):
    """Like MATLAB PREP, ignore that some channels keep their reference."""
    ref_chs, reref_chs = raw_clean.ch_names[:40], raw_clean.ch_names[reref]
    raw = raw_clean.copy()
    raw.info["bads"] = ["F3", "P4"]
    expected = raw.copy()
    reference_signal = 0
    for _ in range(2):
        interpolated = expected.copy()
        _eeglab_interpolate_bads(interpolated)
        average = interpolated.get_data(picks=ref_chs).mean(axis=0)
        expected = interpolated if np.ndim(reference_signal) else expected
        expected._data[reref] -= average
        reference_signal = reference_signal + average

    with mock.patch("pyprep.NoisyChannels.find_all_bads"):
        reference = Reference(
            raw,
            {"ref_chs": ref_chs, "reref_chs": reref_chs},
            ransac=False,
            matlab_strict=True,
        ).perform_reference()
    np.testing.assert_allclose(
        reference.reference_signal_new, reference_signal, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        reference.raw.get_data(), expected.get_data(), rtol=0, atol=1e-12
    )


def test_robust_reference_without_bads(raw_clean):
    """Without bad channels, all rounds give the average of the detrended data."""
    params = {"ref_chs": raw_clean.ch_names, "reref_chs": raw_clean.ch_names}
    with mock.patch("pyprep.NoisyChannels.find_all_bads"):
        _, actual = Reference(raw_clean, params, ransac=False).robust_reference()
    expected = removeTrend(raw_clean.get_data(), raw_clean.info["sfreq"]).mean(axis=0)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def test_ransac_performed(raw_clean):
    """One round of bad channel detection without RANSAC is recorded."""
    raw = raw_clean.copy().pick(raw_clean.ch_names[:20])
    params = {"ref_chs": raw.ch_names, "reref_chs": raw.ch_names}
    n_calls = 0

    def _flag(self, **kwargs):
        nonlocal n_calls
        n_calls += 1
        self.ransac_performed = n_calls != 2

    with mock.patch("pyprep.NoisyChannels.find_all_bads", new=_flag):
        reference = Reference(raw, params).perform_reference()
    assert n_calls > 2
    assert not reference.ransac_performed


def test_channel_wise_is_deprecated(raw_clean):
    """The warning points to the code of the user, and appears only once."""
    params = {"ref_chs": raw_clean.ch_names, "reref_chs": raw_clean.ch_names}
    with pytest.warns(FutureWarning, match="no effect anymore") as record:
        Reference(raw_clean, params, channel_wise=False)
    assert [warning.filename for warning in record] == [__file__]


@pytest.mark.usefixtures("raw_clean")
def test_almost_dead_channel_is_treated_like_flat(raw_clean):
    """An almost dead channel is reported, and does not influence the others."""
    raw = raw_clean.copy().crop(0, 20)
    dead = raw.ch_names.index("Cz")
    # Very different amplitudes keep the z-score of the dead channel above -5
    raw._data[::3] *= 2
    # Its neighbor has to be interpolated in the rounds
    raw._data[raw.ch_names.index("C1")] *= 30
    params = {"ref_chs": raw.ch_names, "reref_chs": raw.ch_names}

    references = []
    for scale in (1e-3, 0):
        raw_tmp = raw.copy()
        raw_tmp._data[dead] *= scale
        reference = Reference(raw_tmp, params, random_state=42)
        references.append(reference.perform_reference())
    weak, flat = references

    zscores = weak._extra_info["initial_bad"]["bad_by_deviation"][
        "robust_channel_deviations"
    ]
    assert zscores[dead] > -5
    assert "Cz" in weak.noisy_channels_original["bad_by_deviation"]
    assert "Cz" in weak.noisy_channels_original["bad_all"]
    assert "C1" in weak.noisy_channels["bad_by_deviation"]
    assert set(weak.interpolated_channels) == set(flat.interpolated_channels)
    np.testing.assert_allclose(
        weak.reference_signal, flat.reference_signal, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(weak.EEG, flat.EEG, rtol=0, atol=1e-12)


def test_many_bad_channels(raw_clean):
    """Warn if most channels are interpolated, and stop if only one is good."""
    ch_names = raw_clean.ch_names
    params = {"ref_chs": ch_names, "reref_chs": ch_names}
    with mock.patch("pyprep.NoisyChannels.find_all_bads"):
        reference = Reference(raw_clean, params, ransac=False)
        reference.perform_reference(interpolate_bads=False)
        reference.raw.info["bads"] = ch_names[1:]
        with (
            pytest.warns(UserWarning, match="63 of 64 EEG channels are bad"),
            pytest.raises(ValueError, match="Fewer than two EEG channels are good"),
        ):
            reference.interpolate_bads()
