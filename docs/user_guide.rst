.. _user_guide:

User guide
==========

PREP is an early preprocessing step for continuous EEG: it removes line noise,
finds and interpolates bad channels, and computes an average reference that they
do not contaminate. It does **not** high-pass filter its output, remove
artifacts such as blinks, reject time segments, or make epochs.

Quickstart
----------

The code on this page runs as it is, on a recording that MNE-Python downloads.

.. code-block:: python

   import mne
   import numpy as np
   import pyprep

   path = mne.datasets.eegbci.load_data(1, runs=1, update_path=True)[0]
   raw = mne.io.read_raw_edf(path, preload=True)  # your recording
   mne.datasets.eegbci.standardize(raw)  # fixes its channel names
   raw.set_montage("spherical_1005")

   line_freqs = np.arange(60, raw.info["sfreq"] / 2, 60)  # or 50, ...
   params = {"ref_chs": "eeg", "reref_chs": "eeg"}
   params["line_freqs"] = line_freqs
   prep = pyprep.PrepPipeline(
       raw, params, raw.get_montage(), random_state=435656
   )
   prep.fit()

``ref_chs`` are the channels that the average reference is computed from, and
``reref_chs`` those it is subtracted from.

First set the type of EOG, ECG and other non-EEG channels (they are returned
unprocessed), and give every EEG channel a position. Channels that you list in
``raw.info["bads"]`` are treated as bad and interpolated. Do not filter before:
PREP handles drifts and line noise.

Results
-------

.. code-block:: python

   raw_clean = prep.raw
   print(prep.interpolated_channels)  # bad, replaced by an estimate
   print(prep.still_noisy_channels)  # flagged in the final check

If many channels were interpolated, look at the recording before you use it.
Of the EEG channels, ``raw_clean.info["bads"]`` lists only the still noisy ones:
inspect them.
The data are average referenced and keep their slow drifts, so high-pass filter
them before ICA or epoching. Interpolation and average reference lower the rank,
which ICA, covariance estimation and source analysis need to know:

.. code-block:: python

   raw_ica = raw_clean.copy().filter(l_freq=1.0, h_freq=None)
   rank = mne.compute_rank(raw_ica, rank=None)["eeg"]
   ica = mne.preprocessing.ICA(n_components=rank, method="infomax")
   ica.fit(raw_ica)

Only finding bad channels
-------------------------

If you have your own pipeline, use :class:`~pyprep.NoisyChannels`. It does not
remove line noise (which then counts as high-frequency noise) or interpolate,
and re-references only with ``average_reference=True``:

.. code-block:: python

   noisy = pyprep.NoisyChannels(raw, random_state=435656)
   noisy.find_all_bads()
   raw.info["bads"] = noisy.get_bads()

If the recording reference is an electrode on the scalp, good channels next to it
(within about 5 cm) have a small signal and can be flagged by mistake. Run the
detection a second time with ``average_reference=True``, and trust a flag next to the
reference only if it appears both times
(:ref:`example <sphx_glr_auto_examples_run_scalp_reference.py>`).

Good to know
------------

- **Breaks:** with ``reject_by_annotation="omit"``, segments annotated as
  ``BAD`` do not influence which channels are bad. They stay in the output, with
  their line noise.
- **Reproducibility:** set and report ``random_state``. RANSAC draws random
  channel subsets, so the bad channels can differ between seeds.
- **MATLAB PREP:** to compare results, use ``matlab_strict=True`` and
  ``random_state=435656`` (:ref:`differences <matlab-diffs>`).
  This mode uses the electrode positions as they are stored in the recording. It
  matches MATLAB PREP only if both programs have the same positions, for example
  from the same ``.set`` file, and not after :meth:`mne.io.Raw.set_montage`.

More in the :doc:`examples <examples>` and the
:ref:`API documentation <api_documentation>`.
