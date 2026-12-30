:orphan:

.. _matlab-diffs:

Deliberate Differences from MATLAB PREP
=======================================

By default, PyPREP deviates from MATLAB PREP in the places listed here. With
``matlab_strict=True``, :class:`~pyprep.PrepPipeline`, :class:`~pyprep.Reference`,
and :class:`~pyprep.NoisyChannels` follow MATLAB PREP instead. Differences that
remain in this mode are marked with **also in strict mode**.

To compare results, also set ``random_state=435656``, the seed of MATLAB PREP.

.. contents:: Table of Contents
    :depth: 3


Filters
-------

Detrending
^^^^^^^^^^

MATLAB PREP removes slow drifts with EEGLAB's ``pop_eegfiltnew``, and PyPREP with
:func:`mne.filter.filter_data`. MNE's filter is slightly shorter at some sampling
rates (e.g., 845 instead of 847 samples at 256 Hz), and pads the signal with its
reflection instead of repeating the first and last sample. This changes RANSAC
correlations by about 0.002.

Low-pass filter for bad channel detection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For sampling rates above 100 Hz, PyPREP uses MNE's zero-phase FIR filter with a
transition from 45 to 50 Hz. The filter of MATLAB PREP cannot be computed at some
sampling rates (e.g., 8 kHz), which raises an error in strict mode.


Line-noise removal
------------------

**Also in strict mode:** MATLAB PREP uses a modified version of CleanLine, and
PyPREP subtracts sinusoids fitted in overlapping 10 s windows (adapted from
`mnextend <https://github.com/cbrnr/mnextend>`_) by default when ``line_freqs``
are specified. Both fit sinusoids at the line frequencies and subtract them, but
their results are not identical, which can change the channels that are flagged
later. Detrending, bad channel detection, and robust referencing do match MATLAB
PREP in strict mode if they get the same input, except for the two differences in
RANSAC marked below.

When ``filter_kwargs`` is supplied or ``line_freqs=None``, PyPREP delegates to
:func:`mne.filter.notch_filter` instead. If you select MNE's ``spectrum_fit``
method, note that its results depend on the version of MNE, which rewrote
``spectrum_fit`` after version 1.13.2 (`mne-python#14310
<https://github.com/mne-tools/mne-python/pull/14310>`_). In 15 EEGBCI recordings,
this changed the output of that stage by 0.5 to 23% (RMS, median channel). Use the
same MNE version for all recordings of a study, and report it.


Dropouts
--------

MATLAB PREP counts a window as flat if the median absolute deviation of the
low-pass filtered signal is exactly zero. The filter can smear the edges of a
dropout, so PyPREP uses the signal before this filter, and a threshold of
``1e-15`` volts.

MATLAB PREP detects channels with dropouts, but does not interpolate them during
robust referencing. PyPREP does. It also leaves them out of the reference from the
start, together with almost dead channels (less than 1% of the median channel
amplitude): re-referencing writes the inverted reference into such signals, after
which they may not be detected anymore. For the same reason, PyPREP leaves dropouts
as recorded when it removes line noise.


RANSAC
------

:func:`~pyprep.ransac.find_bad_by_ransac` predicts each channel from random subsets
of the other channels, and flags channels that differ from their prediction.

Random seed
^^^^^^^^^^^

MATLAB PREP sets the seed to ``435656`` before each run of RANSAC. PyPREP sets
``random_state`` once for the whole pipeline, so each run draws different subsets.

Median of the predictions
^^^^^^^^^^^^^^^^^^^^^^^^^

MATLAB PREP sorts the predictions and takes the one in the middle. This is not the
median if their number is even, as it is by default (50). PyPREP uses the median.

Correlation with the prediction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

MATLAB PREP does not subtract the mean of the signals before it correlates them.
PyPREP uses the Pearson correlation. The results are similar, because the signals
are high-pass filtered.

Electrode positions
^^^^^^^^^^^^^^^^^^^

The predictions depend on the directions of the electrodes as seen from the origin
of their coordinates, which lies below the center of the head in MNE. PyPREP
therefore measures from the center of a sphere fitted to all EEG channels.

In strict mode, it uses the positions as stored, like MATLAB PREP. RANSAC then
matches MATLAB PREP if both have the same positions (e.g., from the same ``.set``
file), and not after :meth:`mne.io.Raw.set_montage`, which changes them.

Minimum number of channels
^^^^^^^^^^^^^^^^^^^^^^^^^^

**Also in strict mode:** PyPREP requires at least 4 channels per subset, and thus
14 usable channels with the default subset size of 25%. MATLAB PREP requires 2 per
subset. Both warn and continue without RANSAC if there are fewer.

Fraction of bad windows
^^^^^^^^^^^^^^^^^^^^^^^

**Also in strict mode:** a channel is bad if more than 40% of the windows are.
MATLAB PREP includes the samples after the last window in the total duration, so at
some recording lengths it needs one more bad window.


Robust referencing
------------------

Both programs estimate the reference like this:

1) Channels that are flat, contain NaN, or are bad-by-SNR are left out of the
   reference during these steps, and are interpolated at the end even if they are not
   flagged again. The median of the other reference channels is subtracted.
2) Bad channels are detected and added to those found so far.
3) They are interpolated in the original signal. The mean of the reference channels
   is the new reference, which is subtracted from the original signal.
4) Steps 2 and 3 are repeated until the bad channels no longer change, but at least
   twice, and at most ``max_iterations + 1`` times. With the default of 4, bad
   channels are detected three to six times.
5) All bad channels are interpolated once more, and the mean of all reference
   channels is the final reference.

Interpolation
^^^^^^^^^^^^^

MATLAB PREP interpolates with EEGLAB's ``eeg_interp``, and PyPREP with
:meth:`mne.io.Raw.interpolate_bads`. Both use spherical splines, but their results
differ considerably:

- MNE follows `Perrin et al. (1989) <https://doi.org/10.1016/0013-4694(89)90180-6>`_
  and evaluates the spline at the cosine of the angle between two electrodes.
  ``eeg_interp`` uses 1 minus their distance on a sphere with radius 1, because the
  cosine failed when large areas were missing (`white paper
  <https://github.com/sccn/eeglab/issues/500>`_).
- ``eeg_interp`` solves a different linear system.
- MNE measures from the center of a sphere fitted to the electrodes, and
  ``eeg_interp`` from the origin.

This also affects channels that are not interpolated, because the others contribute
to the average reference, and because it changes which channels are flagged.

Second reference after interpolation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After the final interpolation, the average of the reference channels is subtracted
again. In MATLAB PREP, channels that are in ``ref_chs`` but not in ``reref_chs``
still contain the first reference at this point, so a part of it is subtracted from
the others a second time. PyPREP brings all channels to the same reference for this
step.


Only in PyPREP
--------------

These features are switched off in strict mode.

Bad channels by PSD
^^^^^^^^^^^^^^^^^^^

:meth:`~pyprep.NoisyChannels.find_bad_by_PSD` flags channels with much more power
than the others in one of three frequency bands, or with much more power at high
than at low frequencies (more than 8 dB). It is part of
:meth:`~pyprep.NoisyChannels.find_all_bads`.

Average reference before detection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``average_reference=True``, :class:`~pyprep.NoisyChannels` subtracts the average
of the usable channels before it looks for bad ones. Calling
:meth:`mne.io.Raw.set_eeg_reference` before is not the same: it writes the average
into flat channels, which are then missed, and includes bad channels in the average.

Excluding annotated segments
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``reject_by_annotation="omit"``, segments with an annotation that starts with
"bad" in any case (see :ref:`mne:tut-reject-data-spans`) do not influence which
channels are flagged. They stay in the output, with their line noise. The parts
between them are detrended and cleaned of line noise separately, so that artifacts
do not spread.

This is meant for a few longer segments, such as breaks. PyPREP warns if there are
many short ones, because joining the parts between them can cause edge effects. It
also warns if a clean part is too short to remove its line noise (by default, fewer
than ``2 * len(line_freqs) + 1`` samples or too short for the requested sinusoids to
be independently estimable; when delegating to MNE's ``spectrum_fit`` via
``filter_kwargs`` or ``line_freqs=None``, less than 0.5 s by default).

When delegating to MNE 1.13's ``spectrum_fit`` method, line noise can remain in clean
segments: 1 to 65% of its amplitude in simulated segments of 2 to 30 s. The next
version of MNE reduces this to 1 to 2%.
