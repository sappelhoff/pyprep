"""
=================
Run the full PREP
=================

This example runs :class:`~pyprep.PrepPipeline` on an EEG recording, and shows
which channels it interpolated and how the data changed.
"""  # noqa: D205 D400

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

# %%
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci

from pyprep import PrepPipeline, setup_logging

mne.set_log_level("warning")
setup_logging("info")

# %%
# Load the data
# -------------
#
# One minute of 64-channel EEG from the PhysioNet EEGBCI dataset, with only a few
# bad channels. PREP needs electrode positions, so we load a montage.

edf_fpath = eegbci.load_data(subjects=1, runs=1, update_path=True)[0]
raw = mne.io.read_raw_edf(edf_fpath, preload=True)
eegbci.standardize(raw)  # fixes the channel names
montage = mne.channels.make_standard_montage("spherical_1005")
raw.set_montage(montage)

# %%
# Run PREP
# --------
#
# The reference is computed from ``ref_chs`` and subtracted from ``reref_chs``. The
# recording is from the US, so we remove line noise at 60 Hz and its multiples.
#
# RANSAC draws random subsets of channels, so set ``random_state`` to get the same
# result every time. Choose this number once, for example with
# ``secrets.randbits(31)``, and do not try several until you like the result.

prep_params = {
    "ref_chs": "eeg",
    "reref_chs": "eeg",
    "line_freqs": np.arange(60, raw.info["sfreq"] / 2, 60),
}
prep = PrepPipeline(raw, prep_params, montage, random_state=466171092)
prep.fit()

# %%
# Bad channels
# ------------
#
# Channels can be bad in the original recording, but fine after robust referencing,
# or the other way around. Those that are still noisy at the end are not interpolated
# again: inspect them, and drop them if necessary.

print("Bad in the original:", sorted(prep.noisy_channels_original["bad_all"]))
print("Interpolated:", sorted(prep.interpolated_channels))
print("Still noisy:", sorted(prep.still_noisy_channels))

# %%
# Before and after
# ----------------
#
# The peak at 60 Hz is gone, and so is the channel that stuck out between 40 and
# 50 Hz, because it was interpolated.

fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True, layout="constrained")
for ax, data, title in zip(axs, (raw, prep.raw), ("Before PREP", "After PREP")):
    data.compute_psd(fmax=80).plot(axes=ax, show=False)
    ax.set(title=title, xlabel="Frequency (Hz)")

# %%
# This is the signal of that channel:

psd = raw.compute_psd(fmin=40, fmax=50, picks=prep.interpolated_channels)
ch = psd.ch_names[psd.get_data().mean(axis=1).argmax()]

fig, axs = plt.subplots(2, 1, figsize=(10, 5), sharex=True, layout="constrained")
for ax, data, title in zip(axs, (raw, prep.raw), ("before PREP", "interpolated")):
    ax.plot(raw.times, 1e6 * data.get_data(ch)[0], lw=0.5)
    ax.set(title=f"{ch}, {title}", ylabel="μV", xlim=(0, 5))
axs[-1].set_xlabel("Time (s)")

# %%
# ``prep.raw`` is a :class:`mne.io.Raw` object, ready for the next steps of your
# analysis.
