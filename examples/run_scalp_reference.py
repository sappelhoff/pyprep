"""
==================================
Bad channels next to the reference
==================================

If the reference of a recording is an electrode on the scalp,
:class:`~pyprep.NoisyChannels` can flag good channels next to it. This example shows
why, and how a second detection with the average reference helps to recognize them.
"""  # noqa: D205 D400

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

# %%
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci

from pyprep import NoisyChannels

mne.set_log_level("warning")

# %%
# Use Cz as the reference
# -----------------------
#
# We use a recording from the PhysioNet EEGBCI dataset, and damage CP1, which is close
# to Cz, with added noise. Then we subtract Cz from all channels, as if it had been the
# reference during the recording.

edf_fpath = eegbci.load_data(subjects=1, runs=1, update_path=True)[0]
raw = mne.io.read_raw_edf(edf_fpath, preload=True)
eegbci.standardize(raw)
raw.set_montage("spherical_1005")

noise = 20e-6 * np.random.default_rng(1).standard_normal(raw.n_times)
raw.apply_function(lambda x: x + noise, picks="CP1")

positions = raw.get_montage().get_positions()["ch_pos"]
raw.set_eeg_reference(["Cz"])
raw.drop_channels(["Cz"])

# %%
# Find bad channels with both references
# --------------------------------------
#
# With ``average_reference=True``, :class:`~pyprep.NoisyChannels` subtracts the average
# of the channels before the detection. This does not change ``raw``.

bads = {}
for average_reference in (False, True):
    nd = NoisyChannels(raw, random_state=1, average_reference=average_reference)
    nd.find_all_bads()
    bads[average_reference] = sorted(nd.get_bads())

print("Reference Cz:     ", bads[False])
print("Average reference:", bads[True])

# %%
# Why C2 is flagged
# -----------------
#
# Electrodes that are close together record almost the same brain signal. So if we
# subtract Cz, little of it is left in the channels around Cz, while the noise of each
# electrode stays. This is why C2 no longer correlates well with the other channels,
# although nothing is wrong with it: with the original reference, it is not flagged.

distance = [
    1000 * np.linalg.norm(positions[ch] - positions["Cz"]) for ch in raw.ch_names
]
raw_average = raw.copy().set_eeg_reference("average")

fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
fig.suptitle("Flagged channels (orange) and others (gray)")
axs[0].set_ylabel("Standard deviation (μV)")
for ax, data, found, title in zip(
    axs, (raw, raw_average), bads.values(), ("Reference Cz", "Average reference")
):
    amplitude = 1e6 * data.copy().filter(1, None).get_data().std(axis=1)
    colors = ["C1" if ch in found else "0.7" for ch in raw.ch_names]
    ax.scatter(distance, amplitude, c=colors)
    for ch in found:
        i = raw.ch_names.index(ch)
        ax.annotate(ch, (distance[i], amplitude[i]), (6, 0), textcoords="offset points")
    ax.margins(x=0.12)
    ax.set(title=title, xlabel="Distance to Cz (mm)")

# %%
# Use the result
# --------------
#
# Next to the reference, only trust a flag if the channel is flagged both times: CP1 is
# bad, and C2 is not. For the other channels, use the first detection. We count channels
# within 50 mm of Cz as next to it.

near = {ch for ch, d in zip(raw.ch_names, distance) if d < 50}
raw.info["bads"] = [ch for ch in bads[False] if ch not in near or ch in bads[True]]
print("Bad channels:", raw.info["bads"])

# %%
# This check has two limits:
#
# - It is only meant for channels next to the reference. Both detections can also differ
#   elsewhere, like here at F8 and T10, and the average reference is not better in
#   general: with it, more good channels are flagged.
# - Weak noise can be missed. With 10 instead of 20 μV of noise, CP1 is only flagged
#   with Cz as the reference.
#
# Look at the channels that are flagged only once, for example with
# :meth:`raw.plot() <mne.io.Raw.plot>`.
