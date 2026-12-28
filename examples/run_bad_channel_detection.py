"""
=============================================
Find bad channels without running all of PREP
=============================================

If you have your own preprocessing pipeline, you can use only the bad channel
detection of PREP. This example damages four channels of a recording, and finds them
with :class:`~pyprep.NoisyChannels`.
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
# Damage four channels
# --------------------
#
# We use a recording from the PhysioNet EEGBCI dataset. Detecting bad channels with
# RANSAC needs electrode positions, so we set a montage.

edf_fpath = eegbci.load_data(subjects=30, runs=1, update_path=True)[0]
raw = mne.io.read_raw_edf(edf_fpath, preload=True)
eegbci.standardize(raw)
raw.set_montage("spherical_1005")

noise = 40e-6 * np.random.default_rng(1883049157).standard_normal(raw.n_times)
raw.apply_function(lambda x: 0 * x, picks="P1")
raw.apply_function(lambda x: x + noise, picks="CP2")
raw.apply_function(lambda x: 12 * x, picks="FC2")
raw.apply_function(lambda x: x[::-1], picks="O2")

damage = {
    "P1": "no signal",
    "CP2": "added noise",
    "FC2": "12 times the amplitude",
    "O2": "reversed in time",
}

# %%
# Each damaged channel is shown with an undamaged neighbor. O2 is the most difficult
# one: it looks like normal EEG, but does not fit to the channels around it.

fig, axs = plt.subplots(4, 1, figsize=(8, 7), sharex=True, layout="constrained")
segment = raw.copy().filter(1, None).crop(20, 24)
for ax, ch, neighbor in zip(axs, damage, ("P3", "CP4", "FC4", "Oz")):
    ax.plot(segment.times, 1e6 * segment.get_data(neighbor)[0], "0.6", label=neighbor)
    ax.plot(segment.times, 1e6 * segment.get_data(ch)[0], "C1", lw=1, label=ch)
    ax.set(title=f"{ch}: {damage[ch]}", ylabel="μV")
    ax.legend(loc="upper right", ncols=2)
axs[-1].set_xlabel("Time (s)")

# %%
# Find the bad channels
# ---------------------
#
# RANSAC draws random subsets of channels, so set ``random_state`` to get the same
# result every time.

nd = NoisyChannels(raw, random_state=435656087)
nd.find_all_bads()
bads = sorted(nd.get_bads())
print("Bad channels:", bads)

# %%
# With ``as_dict=True``, we also learn which criteria each channel met:
#
# - ``nan``, ``flat``: missing values, or no signal at all
# - ``deviation``: much higher or lower amplitude than the other channels
# - ``hf_noise``: much more noise above 50 Hz than the other channels
# - ``correlation``: sometimes does not correlate with any other channel
# - ``SNR``: both ``hf_noise`` and ``correlation``
# - ``dropout``: sometimes has no signal
# - ``psd``: much more power than the other channels in a frequency band, or much
#   more power at high than at low frequencies
# - ``ransac``: does not match the prediction from other channels. Channels that
#   already meet ``deviation``, ``correlation``, or ``dropout`` are not tested

criteria = {
    name.removeprefix("bad_by_"): channels
    for name, channels in nd.get_bads(as_dict=True).items()
    if name not in ("bad_by_manual", "bad_all")
}
channels = list(damage) + [ch for ch in bads if ch not in damage]

fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
ax.xaxis.update_units(list(criteria))  # show all criteria, also unmet ones
ax.set_xlim(-0.5, len(criteria) - 0.5)
for ch in reversed(channels):
    met = [name for name, found in criteria.items() if ch in found]
    color = "C1" if ch in damage else "0.6"
    ax.scatter(met, [ch] * len(met), s=150, marker="s", color=color)
ax.set_title("Criteria met by the damaged channels (orange) and by others (gray)")
ax.grid(alpha=0.3)
ax.set_axisbelow(True)

# %%
# Use the result
# --------------
#
# All four damaged channels are found, by different criteria. So do not require that
# several criteria agree: P1 meets only one, because a channel without a signal is left
# out of all other checks.
#
# The gray channels were flagged as well, although we did not damage them. A flag is a
# reason to look at a channel, for example with :meth:`raw.plot() <mne.io.Raw.plot>`,
# and not proof that it is bad.
#
# :class:`~pyprep.NoisyChannels` does not change ``raw``. Store the names there once
# you have decided, so that MNE leaves the channels out or can interpolate them:

raw.info["bads"] = bads
