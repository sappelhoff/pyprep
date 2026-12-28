"""
==============================================
Restore the recording reference after PREP
==============================================


Your EEG was recorded against an electrode such as FCz, which is therefore missing
from the data. How do you get this channel back? This example compares two ways:
adding the channel before running :class:`~pyprep.PrepPipeline`, and computing it
afterwards.

.. currentmodule:: pyprep
"""  # noqa: D205 D400

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

###############################################################################
# First we import what we need for this example.
import matplotlib.pyplot as plt
import mne
from mne.datasets import eegbci

from pyprep import PrepPipeline

mne.set_log_level("warning")

###############################################################################
# Make a recording with FCz as its reference
# ------------------------------------------
#
# We use subject 1, run 1 from the PhysioNet BCI2000 (eegbci) dataset. It contains
# FCz as a normal channel. We subtract FCz from all channels and drop it, which
# gives us the data that an amplifier with FCz as its reference would have stored.
# In contrast to a real recording, we know what the result should look like.

edf_fpath = eegbci.load_data(subjects=1, runs=1, update_path=True)[0]
original = mne.io.read_raw_edf(edf_fpath, preload=True)
eegbci.standardize(original)
montage = mne.channels.make_standard_montage("spherical_1005")

recording = original.copy().set_eeg_reference(["FCz"]).drop_channels("FCz")


prep_params = {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": [60]}
random_state = 1200474413

###############################################################################
# Adding the channel before PREP
# ------------------------------
#
# FCz was compared with itself, so its signal in this recording is zero at all
# times. MNE can add such a channel. But for PREP, a channel without a signal is a
# broken one, so it gets interpolated:

with_zeros = mne.add_reference_channels(recording, "FCz")

prep_zeros = PrepPipeline(
    with_zeros, prep_params, montage, random_state=random_state
).fit()

print(f"Flat: {prep_zeros.noisy_channels_original['bad_by_flat']}")
print(f"FCz interpolated: {'FCz' in prep_zeros.interpolated_channels}")

###############################################################################
# The interpolated signal is only an estimate from the surrounding channels,
# although the recording contains everything needed to compute the real one.
#
# Computing the channel after PREP
# --------------------------------
#
# PREP subtracts the same reference signal from all channels, and stores it in
# ``reference_after_interpolation``. FCz only has to be treated in the same way:
# we add it as zeros after PREP, and subtract this signal. Setting the montage
# again gives FCz a position. MNE warns about the missing position if the other
# channels already have theirs, so we remove the montage first.

prep = PrepPipeline(recording, prep_params, montage, random_state=random_state).fit()

without_montage = prep.raw.set_montage(None)
restored = mne.add_reference_channels(without_montage, "FCz").set_montage(montage)
restored = restored.apply_function(
    lambda signal: signal - prep.reference_after_interpolation, picks="FCz"
)

###############################################################################
# Compare both with the original
# ------------------------------
#
# The three recordings have different references. The difference between two
# channels does not depend on the reference, so we compare FCz minus Cz. The
# original still contains line noise, which we exclude with a filter.


def fcz_minus_cz(raw):
    """Return the difference between FCz and Cz in μV, from 1 to 40 Hz."""
    fcz, cz = raw.copy().filter(1, 40).get_data(["FCz", "Cz"])
    return 1e6 * (fcz - cz)


truth = fcz_minus_cz(original)
signals = {
    "Added before PREP, interpolated": fcz_minus_cz(prep_zeros.raw),
    "Computed after PREP": fcz_minus_cz(restored),
}

fig, axs = plt.subplots(
    2, 1, figsize=(8, 5), sharex=True, sharey=True, layout="constrained"
)
for ax, (label, signal) in zip(axs, signals.items()):
    error = (signal - truth).std()
    ax.plot(original.times, truth, "0.6", lw=3, label="Original")
    ax.plot(original.times, signal, "C1", lw=1, label=label)
    ax.set(
        title=f"{label}: error {error:.2f} μV (signal: {truth.std():.2f} μV)",
        ylabel="FCz minus Cz (μV)",
        xlim=(10, 14),
    )
    ax.legend(loc="upper right", ncols=2)
axs[-1].set_xlabel("Time (s)")

###############################################################################
# The channel computed after PREP matches the original, and the interpolated one
# does not.
#
# One thing is left to do. PREP computed the average reference without FCz. To
# include it, compute the average again. MNE neither uses nor changes channels in
# ``restored.info["bads"]``, where PREP lists those that are still noisy. If there
# are any, interpolate or drop them first.

restored = restored.set_eeg_reference("average")
