"""
==========================================
Restore the recording reference after PREP
==========================================

The electrode that your EEG was recorded against, such as FCz, is missing from the
data. This example gets its signal back after :class:`~pyprep.PrepPipeline`, and shows
why adding it before does not work.
"""  # noqa: D205 D400

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

# %%
import matplotlib.pyplot as plt
import mne
from mne.datasets import eegbci

from pyprep import PrepPipeline

mne.set_log_level("warning")

# %%
# Make a recording with FCz as its reference
# ------------------------------------------
#
# This recording from the PhysioNet EEGBCI dataset contains FCz. We subtract it from
# all channels and drop it, as if it had been the reference. So we know what the
# result should look like.

edf_fpath = eegbci.load_data(subjects=1, runs=1, update_path=True)[0]
original = mne.io.read_raw_edf(edf_fpath, preload=True)
eegbci.standardize(original)
montage = mne.channels.make_standard_montage("spherical_1005")

recording = original.copy().set_eeg_reference(["FCz"]).drop_channels("FCz")

params = {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": [60]}
random_state = 1200474413

# %%
# Adding the channel before PREP
# ------------------------------
#
# FCz measured against itself is zero, so MNE can add it as a channel of zeros. But PREP
# takes such a channel for a broken one and interpolates it, which gives only an
# estimate:

with_zeros = mne.add_reference_channels(recording, "FCz")
prep_zeros = PrepPipeline(with_zeros, params, montage, random_state=random_state).fit()
print("FCz interpolated:", "FCz" in prep_zeros.interpolated_channels)

# %%
# Computing the channel after PREP
# --------------------------------
#
# PREP subtracts the same signal, ``reference_after_interpolation``, from all channels.
# So we add FCz as zeros after PREP and subtract this signal from it as well. The
# montage is removed first, because MNE warns if only the new channel has no position.

prep = PrepPipeline(recording, params, montage, random_state=random_state).fit()

restored = mne.add_reference_channels(prep.raw.set_montage(None), "FCz")
restored.set_montage(montage)
restored.apply_function(lambda x: x - prep.reference_after_interpolation, picks="FCz")

# %%
# Compare both with the original
# ------------------------------
#
# The three recordings have different references. This does not matter for the
# difference between two channels, so we compare FCz minus Cz.


def fcz_minus_cz(raw):
    """Return FCz minus Cz in μV, without drifts and line noise."""
    fcz, cz = raw.copy().filter(1, 40).get_data(["FCz", "Cz"])
    return 1e6 * (fcz - cz)


truth = fcz_minus_cz(original)
signals = {
    "Added before PREP, interpolated": fcz_minus_cz(prep_zeros.raw),
    "Computed after PREP": fcz_minus_cz(restored),
}

fig, axs = plt.subplots(2, figsize=(8, 5), sharex=True, sharey=True, layout="tight")
for ax, (label, signal) in zip(axs, signals.items()):
    error = (signal - truth).std()
    ax.plot(original.times, truth, "0.6", lw=3, label="Original")
    ax.plot(original.times, signal, "C1", lw=1, label=label)
    ax.set(title=f"{label}: error {error:.2f} μV", ylabel="FCz minus Cz (μV)")
    ax.legend(loc="upper right", ncols=2)
axs[-1].set(xlabel="Time (s)", xlim=(10, 14))

# %%
# Only the channel computed after PREP matches the original.
#
# The average reference does not include FCz yet, so compute it again. MNE leaves
# channels in ``restored.info["bads"]`` out: interpolate or drop them first.

restored.set_eeg_reference("average")
