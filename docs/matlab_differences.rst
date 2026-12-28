:orphan:

.. _matlab-diffs:

Deliberate Differences from MATLAB PREP
=======================================

Although PyPREP aims to be a faithful reimplementation of the original MATLAB
version of PREP, there are a few places where PyPREP has deliberately chosen
to use different defaults than the MATLAB PREP.

To override these differences, you can set the ``matlab_strict`` parameter
for :class:`~pyprep.PrepPipeline`, :class:`~pyprep.Reference`, or
:class:`~pyprep.NoisyChannels` to ``True`` in order to match the original
PREP's internal math. The exception is line-noise removal, which has no
MATLAB-strict mode (see `Differences in line-noise removal`_).

.. contents:: Table of Contents
    :depth: 3


Differences in ``find_bad_by_nan_flat``
---------------------------------------

Unlike in MATLAB PREP, PyPREP allows editing the threshold value for a channel
to be considered 'bad-by-flat' by modifying the argument ``flat_threshold``
in the method :meth:`~pyprep.NoisyChannels.find_bad_by_nan_flat`.
However, the default value remains the same as in MATLAB PREP: ``1e-15`` volts
(that is, 1e-9 microvolts).

Low-pass filtering for noisy channel detection
----------------------------------------------

For sampling rates above 100 Hz, :class:`~pyprep.NoisyChannels` uses MNE's
zero-phase FIR low-pass filter with a transition from 45 to 50 Hz. This step
is separate from high-pass detrending. With ``matlab_strict=True``, PyPREP
uses the original PREP filter. At some sampling rates (e.g., 8 kHz), that
filter's frequency grid cannot distinguish the transition edges.

Differences in ``find_bad_by_correlation``
------------------------------------------

In MATLAB PREP, a correlation window counts towards a channel being
'bad-by-dropout' only if the median absolute deviation (MAD) of the channel's
filtered signal in that window is exactly zero. PyPREP keeps that rule when
``matlab_strict=True``. By default it instead measures the MAD of the
unreferenced signal after optional high-pass detrending but before low-pass
filtering, which can smear the edges of a dropout. The window counts as flat
if its MAD is below ``1e-15`` volts, allowing for small detrending residuals.
This is a whole-window statistic: identical samples need not be consecutive.


Differences in Signal Detrending
--------------------------------

In the PREP pipeline, trends (i.e., slow drifts in EEG baseline signal) are
temporarily removed from the data prior to adaptive line-noise removal
as well as prior to bad channel detection via :class:`~pyprep.NoisyChannels`,
which occurs at multiple points during robust re-referencing. This is done to
improve the accuracy of both of these processes, which are sensitive to
influence from trends in the signal.

In MATLAB PREP, the default method of trend removal is to use EEGLAB's
``pop_eegfiltnew``, which creates and applies an FIR high-pass filter to the
data. MNE's :func:`mne.filter.filter_data` offers similar functionality, but
with two small differences:

1) With the default cutoff of 1 Hz, MNE's FIR filter is slightly shorter than
   EEGLAB's at some sampling rates (e.g., 845 instead of 847 samples at 256 Hz).
   At others, such as 160 Hz and 512 Hz, the filters are identical.
2) The signal is padded differently at its edges: EEGLAB repeats the first and
   last sample, whereas MNE pads with a reflection of the signal.

Both methods compensate for the delay of the filter and therefore do not shift
the phase of the signal.

As a result of these differences, :class:`~pyprep.NoisyChannels` values also
differ slightly (on the order of ~0.002) for RANSAC correlations between the
filtering methods.

To rely on MNE's maintained and widely used filtering code, PyPREP defaults to
using :func:`mne.filter.filter_data` for high-pass trend removal. However, for
numeric equivalence, PyPREP has a basic re-implementation of EEGLAB's
``pop_eegfiltnew`` in Python that reproduces the results of MATLAB PREP's
``removeTrend`` when the ``matlab_strict`` parameter is set to ``True``.


Differences in line-noise removal
---------------------------------

MATLAB PREP removes line noise with a modified version of the CleanLine plugin
for EEGLAB. PyPREP instead uses :func:`mne.filter.notch_filter`, by default with
``method="spectrum_fit"``. Both estimate sinusoids at the line frequencies with
a multitaper method and subtract them from the detrended signal, but they are
separate implementations with different numerical results.

This difference is **not** affected by ``matlab_strict``: there is no
reimplementation of CleanLine in PyPREP. As a consequence, the output of the
full :class:`~pyprep.PrepPipeline` is not numerically identical to the output of
MATLAB PREP, even with ``matlab_strict=True``. Small differences at this stage
can change which channels are detected as bad later on. With
``matlab_strict=True`` and ``random_state=435656``, trend removal, noisy channel
detection, and robust referencing match MATLAB PREP when they are given the same
input data.

The results also depend on the version of MNE, which rewrote ``spectrum_fit``
after version 1.13.2 (`mne-python#14310
<https://github.com/mne-tools/mne-python/pull/14310>`_). In 15 recordings of the
EEGBCI dataset, this changed the output of line-noise removal by 0.5 to 23% (RMS,
median channel). Use the same MNE version for all recordings of a study, and
report it.


Differences in RANSAC
---------------------

During the "find-bad-by-RANSAC" step of noisy channel detection (see
:func:`~pyprep.ransac.find_bad_by_ransac`), PREP does the following steps to
identify channels that aren't well-predicted by the signals of other channels:

1) Generates a bunch of random subsets of currently-good channels from the data
   (50 samples by default). Currently-good channels are those not yet flagged by
   correlation, deviation, or dropout. The size of each subset is 25% of the
   usable channels (all EEG channels that are not flat, contain no NaNs, and are
   not marked as bad by hand).

2) Uses the signals and spatial locations of those channels to predict what the
   signals will be at the spatial locations of the currently-good channels, with
   each random subset generating a different prediction for each of them (i.e.,
   50 predicted signals per channel by default). Channels that are already
   flagged are not predicted, so RANSAC does not judge them: an empty
   ``bad_by_ransac`` says nothing about them.

3) For each channel, calculates the median predicted signal from the full set of
   predictions.

4) Splits the full data into small non-overlapping windows (5 seconds by
   default) and calculates the correlation between the median predicted signal
   and the actual signal for each channel within each window.

5) Compares the correlations for each channel against a threshold value (0.75
   by default), flags all windows that fall below that threshold as 'bad', and
   calculates the proportions of 'bad' windows for each channel.

6) Flags all channels with an excessively high proportion of 'bad' windows
   (minimum 0.4 by default) as being 'bad-by-RANSAC'.

With that in mind, here are the areas where PyPREP's defaults deliberately
differ from the original PREP implementation:


Use of random seeds
^^^^^^^^^^^^^^^^^^^

In MATLAB PREP, the random seed used for RANSAC is always ``435656``, which is
set just before random channel sampling occurs. This means that every run of
RANSAC will result in identical random samples of channels given the same
input, and will produce similar random samples of channels if a channel or two
are removed between iterations.

Conversely, PyPREP defaults to setting an initial random state for the whole
pipeline, meaning that RANSAC's random channel picks will differ between
consecutive runs during robust re-referencing or bad channel detection. This
approach has the benefit of better randomness, but may also lead to more
variability in PREP results between different seed values. More testing is
required to determine which approach produces better results.

Note that to match MATLAB PREP exactly when the ``matlab_strict`` parameter is
set to ``True``, the random seed ``435656`` must be used.


Calculation of median estimated signal
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In MATLAB PREP, the median signal in step 3 is calculated by sorting the
different predictions for each EEG sample/channel from low to high and then
taking the value at the middle index for each. The relevant lines of MATLAB
PREP's ``findNoisyChannels.m`` are reproduced below:

.. code-block:: matlab

   function rX = calculateRansacWindow(XX, P, n, m, p)
       YY = sort(reshape(XX*P, n, m, p),3);
       YY = YY(:, :, round(end/2));
       rX = sum(XX.*YY)./(sqrt(sum(XX.^2)).*sqrt(sum(YY.^2)));

The first line of the function generates the full set of predicted signals for
each RANSAC sample, and then sorts the predicted values for each channel /
timepoint from low to high. The second line calculates the index of the middle
value (``round(end/2)``) and then uses it to take the middle slice of the
sorted array to get the median predicted signal for each channel.

Because this logic only returns the correct result for odd numbers of samples,
the current function will instead return the true median signal across
predictions unless strict MATLAB equivalence is requested.


Correlation of predicted vs. actual signals
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In MATLAB PREP, RANSAC channel predictions are correlated with actual data
in step 4 using a non-standard method: essentially, it uses the standard Pearson
correlation formula but without subtracting the channel means from each channel
before calculating sums of squares. This is done in the last line of the
``calculateRansacWindow`` function reproduced above:

.. code-block:: matlab

   rX = sum(XX.*YY)./(sqrt(sum(XX.^2)).*sqrt(sum(YY.^2)));

For readability, here's the same formula written in Python code::

   SSxx = np.sum(xx ** 2)
   SSyy = np.sum(yy ** 2)
   rX = np.sum(xx * yy) / (np.sqrt(SSxx) * np.sqrt(SSyy))

Because the EEG data will have already been filtered to remove slow drifts in
baseline before RANSAC, the signals correlated by this method will already be
roughly mean-centered and will thus produce similar values to normal Pearson
correlation. However, to avoid making any assumptions about the signal for any
given channel / window, PyPREP defaults to normal Pearson correlation unless
strict MATLAB equivalence is requested.


Electrode positions
^^^^^^^^^^^^^^^^^^^

The predictions in step 2 depend on the directions of the electrodes as seen from
the origin of their coordinates. In MNE, this origin lies between the ears, below
the center of the head. PyPREP therefore defaults to measuring from the center of
a sphere fitted to the positions of all EEG channels, similar to MNE when it
interpolates channels.

With ``matlab_strict=True``, PyPREP uses the positions as they are, like MATLAB
PREP. RANSAC then matches MATLAB PREP if both use the same positions (e.g., from
the same ``.set`` file). It does not after :meth:`mne.io.Raw.set_montage`, which
changes the coordinates.


Minimum number of channels
^^^^^^^^^^^^^^^^^^^^^^^^^^

If too few good channels are left for RANSAC, both programs warn and continue
without it. PyPREP requires at least 4 channels per random subset, and thus at
least 14 usable channels with the default subset size of 25%, whereas MATLAB PREP
requires 2 channels per subset. This difference is **not** affected by
``matlab_strict``.


Fraction of bad windows
^^^^^^^^^^^^^^^^^^^^^^^

In step 6, MATLAB PREP compares the duration of the bad windows with 40% of the
duration of the whole recording, including the samples at its end that do not
belong to any window. PyPREP compares the number of bad windows with 40% of the
number of windows. At some recording lengths, MATLAB PREP therefore needs one more
bad window to flag a channel. This difference is **not** affected by
``matlab_strict``.


Differences in Robust Referencing
---------------------------------

During the robust referencing part of the pipeline, PREP tries to estimate a
"clean" average reference signal for the dataset, excluding any channels
flagged as noisy from contaminating the reference. The robust referencing
process is performed using the following logic:

1) First, an initial pass of noisy channel detection is performed to identify
   channels bad by NaN values, flat signal, or low SNR. These channels are
   marked as "unusable". The median across the other reference channels is then
   subtracted from them as a first reference estimate, and the unusable channels
   are excluded from any future reference. Within this loop, a reference is only
   subtracted from the reference channels (``ref_chs``).

2) Noisy channel detection is performed on a copy of the re-referenced signal,
   and any newly detected bad channels are added to the full set of channels
   to be excluded from the reference signal.

3) After noisy channel detection, all bad channels detected so far are
   interpolated, and a new estimate of the robust average reference is
   calculated using the mean signal of all good channels and all interpolated
   bad channels (except those flagged as "unusable" during the first step).

4) The new reference signal calculated in Step 3 is subtracted from a fresh copy
   of the signal as it was before Step 1.

5) Steps 2 through 4 are repeated until either the reference has been updated
   at least twice and the set of noisy channels has not changed since the
   previous iteration, or it has been updated ``max_iterations + 1`` times.

Channels that are unusable in Step 1 are always interpolated at the end, also
as in MATLAB PREP. This includes channels that are bad-by-SNR before
referencing and are not flagged anymore afterwards.

As in MATLAB PREP, ``max_iterations`` (default: 4) therefore counts the rounds
beyond the first. With the default, the loop runs noisy channel detection three
to six times.


Exclusion of dropout channels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In MATLAB PREP, dropout channels (i.e., channels that have intermittent periods
of flat signal) are detected on each iteration of the reference loop, but are
currently not factored into the full set of "bad" channels to be interpolated.
By contrast, PyPREP will detect and interpolate any bad-by-dropout channels
detected during robust referencing.

Channels with dropouts and channels that are almost dead (less than 1% of the
median channel amplitude) in the first pass of noisy channel detection are also
marked as "unusable". They contain the inverted reference signal after
re-referencing, and may not be detected anymore. For the same reason, PyPREP
leaves dropouts as recorded when it removes line noise. With
``matlab_strict=True``, PyPREP behaves like MATLAB PREP.


Bad channel interpolation
^^^^^^^^^^^^^^^^^^^^^^^^^

MATLAB PREP uses EEGLAB's internal ``eeg_interp`` method of spherical spline
interpolation for interpolating identified bad channels during robust reference
estimation and (if enabled) immediately after the robust reference signal is
applied in order to remove any remaining detected bad channels once referencing
is complete.

``eeg_interp`` and MNE both use spherical splines, but their results differ
considerably, for up to three reasons. First, ``eeg_interp`` evaluates the
spline's Legendre series at :math:`1 - d`, where :math:`d` is the distance
between two electrodes on the unit sphere, instead of at the cosine of the angle
between them. This is deliberate: `a white paper by Arnaud Delorme
<https://github.com/sccn/eeglab/issues/500>`_ introduces it because the cosine
failed when large areas of electrodes were missing. Second, it solves a
different linear system. Third, it measures electrode positions from the origin,
and MNE from the center of a sphere fitted to the electrodes. This makes no
difference if the origin is that center, as in the ``spherical_1005`` montage.

PyPREP defaults to MNE's :meth:`~mne.io.Raw.interpolate_bads` for interpolation
during and following robust referencing. It follows Perrin et al. (1989) [1]_,
and RANSAC predictions use the same MNE code. For numeric equivalence with
MATLAB PREP, PyPREP uses a Python reimplementation of ``eeg_interp`` instead
when ``matlab_strict`` is set to ``True``.

The choice of method also affects channels that are not interpolated, in two
ways: interpolated channels contribute to the average reference, and the method
changes which channels are flagged as bad.


Second reference after interpolation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After interpolating the channels that are still bad once the robust reference
has been removed, PREP averages the reference channels again and removes this
average as well. Channels that are in ``ref_chs`` but not in ``reref_chs`` still
contain the full reference signal at this point, so MATLAB PREP subtracts it
twice, and interpolates channels from neighbors that have a different reference.
PyPREP brings all channels to the same reference for this step, unless
``matlab_strict=True``.


PyPREP-Only Features
--------------------

The following features are available in PyPREP but are not present in the
original MATLAB PREP implementation.


Bad channel detection by PSD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :meth:`~pyprep.NoisyChannels.find_bad_by_PSD` method detects channels with
abnormally high or low power spectral density (PSD) compared to other channels.
This method is not part of the original MATLAB PREP pipeline, but can be
considered a refinement of the ``bad_by_hfnoise`` detection in MATLAB PREP,
which flags channels based on the ratio of the amplitude above 50 Hz to the
amplitude of the low-passed signal.

A channel is considered "bad-by-PSD" if its power is considerably higher than
that of the other channels in any of three bands (1-15, 15-30, or 30-45 Hz by
default; computed with Welch's method, below the line noise frequencies). The
deviation is calculated as a robust Z-score based on the median absolute
deviation (MAD). Channels with unusually low power are not flagged by this
rule. A channel is also flagged if its mean log power in the high band is more
than 8 dB above that in the low band, which is unusual for EEG and suggests
muscle noise.

This method is called by :meth:`~pyprep.NoisyChannels.find_all_bads` by default,
but is skipped when ``matlab_strict=True`` to maintain equivalence with the
original MATLAB PREP pipeline.


Average referencing before detection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Setting ``average_reference=True`` in :class:`~pyprep.NoisyChannels` average
references the usable EEG channels before bad channel detection. Usable channels
are those that are not bad-by-NaN, bad-by-flat, or manually marked as bad, so
these channels do not contribute to the reference.

Re-referencing the data with :meth:`mne.io.Raw.set_eeg_reference` before passing
it to :class:`~pyprep.NoisyChannels` is not equivalent: subtracting the average
of all channels adds that average to flat channels, which then go undetected by
:meth:`~pyprep.NoisyChannels.find_bad_by_nan_flat`, spreads NaN values to all
channels, and mixes channels already known to be bad into every other channel.
With ``average_reference=True``, NaN and flat detection run on the data as
passed, and the dropout detection in
:meth:`~pyprep.NoisyChannels.find_bad_by_correlation` is evaluated on the
unreferenced signal.

MATLAB PREP does not have this option. It is automatically set to ``False`` when
``matlab_strict`` is set to ``True``.


Annotation-Based Segment Rejection
----------------------------------

PyPREP supports the ``reject_by_annotation`` parameter in
:class:`~pyprep.PrepPipeline`, :class:`~pyprep.Reference`, and
:class:`~pyprep.NoisyChannels`, which allows excluding BAD-annotated time
segments from channel quality assessment. BAD segments are any MNE annotations
with descriptions starting with "BAD" or "bad" (see
:ref:`mne:tut-reject-data-spans` for details). This is useful when recordings
contain breaks, movement artifacts, or other periods that shouldn't influence
channel rejection decisions.

MATLAB PREP does not have this feature. In fact, MATLAB PREP explicitly warns
against using PREP on data with discontinuities (such as boundary markers from
paused/resumed recordings). However, the ``reject_by_annotation`` feature in
PyPREP is designed for a different use case: temporarily excluding known-bad
segments (e.g., participant movement during breaks) from *statistical analysis*
while preserving the original continuous data structure in the output.

When ``reject_by_annotation`` is set to ``'omit'``, MNE's
:meth:`~mne.io.Raw.get_data` is used to concatenate non-BAD segments for
computing channel quality metrics. The final processed output retains the
original continuous structure with all time points intact.

High-pass filtering and line-noise removal are applied to each segment between
BAD annotations separately, so that artifacts and NaNs in BAD segments do not
spread into the retained data. BAD segments keep their line noise in the output.

.. note::

   With MNE-Python 1.13, line noise can remain in clean segments, because
   ``method="spectrum_fit"`` of :func:`mne.filter.notch_filter` subtracts a
   sinusoid at the frequency bin closest to the line frequency, and for most
   segment lengths no bin falls exactly on it. In simulated segments of 2 to 30 s
   with line noise at 50 Hz, 1 to 65% of its amplitude remained, depending on the
   length of the segment. A
   `change in MNE-Python <https://github.com/mne-tools/mne-python/pull/14310>`_
   that is not released yet reduces this to 1 to 2%. Clean segments too short for
   the filter (less than 0.5 s by default) keep their line noise, and PyPREP emits
   a warning.

.. note::

   This feature is intended for excluding a small number of longer segments
   (e.g., recording breaks). Using it with many short BAD segments (e.g., from
   automated muscle artifact detection via
   :func:`mne.preprocessing.annotate_muscle_zscore`) may introduce edge effects
   at concatenation boundaries, particularly for methods that apply filtering
   to the concatenated data. PyPREP will emit a warning if many small BAD
   segments are detected.

This parameter has no equivalent in MATLAB PREP. When ``matlab_strict`` is set
to ``True``, ``reject_by_annotation`` is automatically set to ``None``.


References
----------

.. [1] Perrin, F., Pernier, J., Bertrand, O. and Echallier, JF. (1989).
   Spherical splines for scalp potential and current density mapping.
   Electroencephalography Clinical Neurophysiology, Feb; 72(2):184-7.
