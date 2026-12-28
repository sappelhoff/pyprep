"""
===============================================
Find bad channels without running all of PREP
===============================================


How do you get a list of bad channels if you have your own preprocessing
pipeline and do not need the rest of PREP? This example damages four channels of
a recording on purpose, and shows how :class:`~pyprep.NoisyChannels` finds them
and what to do with the result.

.. currentmodule:: pyprep
"""  # noqa: D205 D400

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

###############################################################################
# First we import what we need for this example.
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci

from pyprep import NoisyChannels

mne.set_log_level("warning")

###############################################################################
# Load a recording and damage four channels
# -----------------------------------------
#
# We use subject 30, run 1 from the PhysioNet BCI2000 (eegbci) dataset: one
# minute of 64-channel EEG. One of the detection methods, RANSAC, predicts each
# channel from other channels, so the recording needs sensor positions.

edf_fpath = eegbci.load_data(subjects=30, runs=1, update_path=True)[0]
raw = mne.io.read_raw_edf(edf_fpath, preload=True)
eegbci.standardize(raw)
raw.set_montage(mne.channels.make_standard_montage("spherical_1005"))

rng = np.random.default_rng(1883049157)


def add_noise(signal):
    """Add white noise with a standard deviation of 40 μV."""
    return signal + 40e-6 * rng.standard_normal(signal.size)


raw.apply_function(lambda signal: signal * 0, picks="P1")
raw.apply_function(add_noise, picks="CP2")
raw.apply_function(lambda signal: signal * 12, picks="FC2")
raw.apply_function(lambda signal: signal[::-1], picks="O2")

damage = {
    "P1": "no signal",
    "CP2": "added noise",
    "FC2": "12 times the amplitude",
    "O2": "reversed in time",
}

###############################################################################
# The last one is the most difficult: the signal of O2 looks like normal EEG, but
# has nothing to do with what the electrodes around it record. Each damaged
# channel is shown here with an undamaged neighbor.

neighbors = {"P1": "P3", "CP2": "CP4", "FC2": "FC4", "O2": "Oz"}

fig, axs = plt.subplots(4, 1, figsize=(8, 7), sharex=True, layout="constrained")
segment = raw.copy().filter(1, None).crop(20, 24)
for ax, (ch, description) in zip(axs, damage.items()):
    neighbor = neighbors[ch]
    ax.plot(segment.times, 1e6 * segment.get_data(neighbor)[0], "0.6", label=neighbor)
    ax.plot(segment.times, 1e6 * segment.get_data(ch)[0], "C1", lw=1, label=ch)
    ax.set(title=f"{ch}: {description}", ylabel="μV")
    ax.legend(loc="upper right", ncols=2)
axs[-1].set_xlabel("Time (s)")

###############################################################################
# Find the bad channels
# ---------------------
#
# :meth:`~pyprep.NoisyChannels.find_all_bads` runs all detection methods. RANSAC
# draws random subsets of channels, so we fix its random seed to get the same
# result every time.

nd = NoisyChannels(raw, random_state=435656087)
nd.find_all_bads()
bads = sorted(nd.get_bads())
print(f"Bad channels: {', '.join(bads)}")

###############################################################################
# With ``as_dict=True``, we also learn which criteria each channel met:
#
# - ``nan``, ``flat``: contains missing values, or no signal at all
# - ``deviation``: has a much higher or lower amplitude than the other channels
# - ``hf_noise``: has much more noise above 50 Hz than the other channels, relative
#   to its signal below 50 Hz
# - ``correlation``: correlates poorly with all other channels for some of the time
# - ``SNR``: meets both of the previous two criteria
# - ``dropout``: has no signal for some of the time
# - ``psd``: has much more power than the other channels in some frequency range, or
#   more power at high than at low frequencies
# - ``ransac``: does not match the signal predicted from other channels. Channels
#   that already meet ``deviation``, ``correlation``, or ``dropout`` are not tested

criteria = {
    name.removeprefix("bad_by_"): channels
    for name, channels in nd.get_bads(as_dict=True).items()
    if name not in ("bad_by_manual", "bad_all")
}
channels = list(damage) + [ch for ch in bads if ch not in damage]
met = np.array([[ch in found for found in criteria.values()] for ch in channels])

fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
colors = np.where(np.isin(channels, list(damage)), "C1", "0.6")
rows, columns = np.nonzero(met)
ax.scatter(columns, rows, s=150, marker="s", c=colors[rows])
ax.set_xticks(range(len(criteria)), criteria)
ax.set_yticks(range(len(channels)), channels)
ax.set(
    xlim=(-0.5, len(criteria) - 0.5),
    ylim=(len(channels) - 0.5, -0.5),
    title="Criteria met by the damaged channels (orange) and by others (gray)",
)
ax.grid(alpha=0.3)
ax.set_axisbelow(True)

n_criteria = dict(zip(channels, met.sum(axis=1).tolist()))
print(f"Number of criteria met: {n_criteria}")

###############################################################################
# How to use the result
# ---------------------
#
# pyprep finds all four damaged channels. It can be tempting to require that
# several criteria agree before a channel counts as bad, but this does not work:
# different kinds of damage meet different criteria. A channel without any signal only
# meets one, because it is left out of all further checks. If we asked for three
# criteria, we would keep these damaged channels:

print([ch for ch in damage if n_criteria[ch] < 3])

###############################################################################
# The gray channels were flagged as well, although we did not damage them. A flag
# is a reason to look at a channel, and not proof that it is bad. So plot the
# recording, for example with :meth:`raw.plot() <mne.io.Raw.plot>`, before you
# decide.
#
# ``NoisyChannels`` does not change ``raw``. Once you have decided, store the
# names there, so that MNE leaves these channels out of further steps or can
# interpolate them:

raw.info["bads"] = bads

###############################################################################
# This is all that happened. The recording still contains line noise and has its
# original reference, and both can change which criteria a channel meets. With
# ``NoisyChannels(raw, average_reference=True)``, the channels are compared after
# subtracting their average. The full pipeline takes care of both, see
# :ref:`sphx_glr_auto_examples_run_full_prep.py`.
