"""
==================
Run PREP in stages
==================

:meth:`~pyprep.PrepPipeline.fit` runs all of PREP. This example runs its two stages
one by one, and stops before bad channels are interpolated, so that you can decide
what to do with them.
"""  # noqa: D205 D400

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

# %%
import mne
import numpy as np
from mne.datasets import eegbci

from pyprep import PrepPipeline, setup_logging

mne.set_log_level("warning")
setup_logging("info")

# %%
# We use a noisy recording from the PhysioNet EEGBCI dataset, in which many channels
# are bad.

edf_fpath = eegbci.load_data(subjects=4, runs=1, update_path=True)[0]
raw = mne.io.read_raw_edf(edf_fpath, preload=True)
eegbci.standardize(raw)  # fixes the channel names
montage = mne.channels.make_standard_montage("spherical_1005")

prep_params = {
    "ref_chs": "eeg",
    "reref_chs": "eeg",
    "line_freqs": np.arange(60, raw.info["sfreq"] / 2, 60),
}
prep = PrepPipeline(raw, prep_params, montage, random_state=1507900087)

# %%
# Stage 1: remove line noise
# --------------------------

prep.remove_line_noise()

# %%
# Stage 2: robust referencing, without interpolation
# --------------------------------------------------

prep.robust_reference(interpolate_bads=False)
print("Bad channels:", sorted(prep.bad_before_interpolation))

# %%
# These channels are also marked as bad in the output, so MNE leaves them out of
# further steps, and shows them in red:

raw_clean = prep.raw
fig = raw_clean.plot_sensors(show_names=True)

# %%
# Many of them are next to each other, so interpolation has little to work with. You
# can drop them instead, for example:

raw_clean.drop_channels(raw_clean.info["bads"])

# %%
# If you want PREP to interpolate them after all, create a new
# :class:`~pyprep.PrepPipeline`. Calling
# :meth:`~pyprep.PrepPipeline.robust_reference` again would start from data that are
# already referenced.
