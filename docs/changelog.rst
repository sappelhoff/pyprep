:orphan:

Authors
=======

Please see the ``authors`` section in the ``CITATION.cff`` file for authors
who have contributed to this software across releases.

.. _changelog:

Changelog
=========

Here we list what's new in ``pyprep``.

.. contents:: Contents
   :local:
   :depth: 1

.. currentmodule:: pyprep

.. _current:

Version 0.11.0 (unreleased)
---------------------------

Changelog
~~~~~~~~~
- With ``reject_by_annotation="omit"``, :class:`~pyprep.Reference` and :class:`~pyprep.PrepPipeline` detrend clean segments separately so NaNs in BAD intervals do not spread. Line-noise removal leaves BAD intervals unchanged and warns when a clean segment is too short for the multitaper notch. This changes results for all recordings with BAD annotations. With MNE-Python 1.13, more line noise can remain in the clean segments than before (see :ref:`matlab-diffs`), by `Daria Agafonova`_ (:gh:`224`)
- :class:`~pyprep.NoisyChannels` now uses MNE for low-pass filtering in default mode. This changes results at all sampling rates above 100 Hz and allows rates such as 8 kHz. Dropouts are checked before low-pass filtering. MATLAB-strict mode retains the original filter and reports when its frequency grid cannot resolve the transition. Fixed a crash when fewer than two usable channels remain in a correlation window, by `Daria Agafonova`_ (:gh:`220`)
- With ``do_detrend=True`` and ``reject_by_annotation="omit"``, :class:`~pyprep.NoisyChannels` now high-pass filters each segment between BAD annotations separately. NaNs inside BAD segments (e.g., ``BAD_NAN`` from :func:`mne.preprocessing.annotate_nan`) no longer spread over the whole channel and flag every channel as bad-by-NaN, and artifacts inside BAD segments no longer leak into the retained data. This changes results for all recordings with BAD annotations, by `Benedikt Ehinger`_ (:gh:`222`)
- Raise the minimum versions of NumPy (2.1.0) and SciPy (1.14.0) to those that MNE-Python 1.13 already requires, and of psutil to 5.9.5, and test the lowest supported versions in continuous integration, by `Stefan Appelhoff`_ (:gh:`232`)
- :class:`~pyprep.PrepPipeline` now warns about unknown keys in ``prep_params``, for example ``max_iteration`` instead of ``max_iterations``. Previously, they were ignored without notice, by `Stefan Appelhoff`_ (:gh:`242`)
- :class:`~pyprep.PrepPipeline` needs less memory. Without RANSAC, the peak fell from about 16 to 11.5 times the size of a recording of 200 s, and to 14 times for one of 60 s. Results do not change, by `Stefan Appelhoff`_ (:gh:`242`)
- RANSAC now measures electrode positions from the center of the head in default mode, similar to :meth:`mne.io.Raw.interpolate_bads`. Previously, it used the origin of MNE's head coordinates, which lies between the ears, about 4 cm lower for most montages. This changes RANSAC correlations, and sometimes the channels flagged as bad-by-RANSAC. MATLAB-strict mode still uses the positions as they are, like MATLAB PREP, by `Stefan Appelhoff`_ (:gh:`65`, :gh:`246`)
- If too few good channels are left for RANSAC, :class:`~pyprep.NoisyChannels`, :class:`~pyprep.Reference`, and :class:`~pyprep.PrepPipeline` now log a warning and continue without it, like MATLAB PREP, instead of raising an ``OSError``. Their new attribute ``ransac_performed`` is ``False`` in this case, by `Stefan Appelhoff`_ (:gh:`246`)
- ``random_state`` can now also be a :class:`numpy.random.Generator`. Results for integer seeds do not change, by `Stefan Appelhoff`_ (:gh:`150`, :gh:`250`)

Bug
~~~
- :class:`~pyprep.PrepPipeline` now removes line noise when ``filter_kwargs`` contains ``copy=False``. Previously, the data were returned with the line noise still in them, without an error or warning. The ``copy`` argument is now ignored, by `Stefan Appelhoff`_ (:gh:`228`)
- :meth:`~pyprep.NoisyChannels.find_bad_by_hfnoise` now ignores NaNs when computing the robust standard deviation of channel noisiness, matching MATLAB PREP. Previously, a single usable channel with NaN noisiness (e.g., a channel identical to the average reference with ``average_reference=True``) turned all noisiness z-scores into NaN and flagged every usable channel as bad-by-high-frequency-noise. This changes which channels are flagged as bad-by-high-frequency-noise whenever a usable channel has NaN noisiness, by `Chen-Yang Su`_ (:gh:`225`)
- :class:`~pyprep.PrepPipeline` with ``matlab_strict=True`` now adds slow drifts back after line-noise removal, like MATLAB PREP and like the default mode. Previously, the returned data were high-pass filtered at 1 Hz, because :func:`pyprep.removeTrend.removeTrend` overwrote its input. That function now respects its ``copy`` argument for all detrending types, by `Stefan Appelhoff`_ (:gh:`229`)
- :meth:`~pyprep.NoisyChannels.find_bad_by_PSD` now flags a 1/f violation if the mean log power in the high frequency band is more than 8 dB above that in the low frequency band. Previously, the sums of the log power were compared, so the limit depended on the number of frequencies in each band, and thus on the sampling rate and on ``fmax``: about 8 dB at 160 and 250 Hz and 0 dB at 2500 Hz, while ``fmax=40`` flagged every channel. This can change which channels are flagged as bad-by-PSD, by `Huihao Jing`_ (:gh:`241`)
- The non-EEG channels in ``PrepPipeline.raw`` now keep the order of the input recording. Previously, their order could change from one Python session to the next, so that, for example, :func:`mne.concatenate_raws` failed, by `Stefan Appelhoff`_ (:gh:`242`)
- :class:`~pyprep.PrepPipeline` now accepts ``None`` for ``max_iterations``, as documented, and arrays of channel names for ``ref_chs`` and ``reref_chs``. :meth:`~pyprep.PrepPipeline.fit` and :meth:`~pyprep.PrepPipeline.remove_line_noise` now accept the same ``line_freqs``: arrays, lists (also empty ones, which skip this stage), single numbers, and ``None``, with which MNE searches for the frequencies, by `Stefan Appelhoff`_ (:gh:`242`)
- :class:`~pyprep.PrepPipeline` and :class:`~pyprep.Reference` with ``ransac=False`` no longer warn in every round of bad channel detection that this setting is overwritten, by `Stefan Appelhoff`_ (:gh:`242`)
- :meth:`~pyprep.NoisyChannels.find_bad_by_PSD`, which :class:`~pyprep.PrepPipeline` runs by default, no longer raises an error for recordings with sampling rates below 90 Hz, by `Stefan Appelhoff`_ (:gh:`243`)
- :class:`~pyprep.NoisyChannels` with ``correlation=False`` still detects channels with dropouts now. Previously, this setting also switched off dropout detection without saying so, by `Stefan Appelhoff`_ (:gh:`243`)
- :meth:`~pyprep.NoisyChannels.find_bad_by_correlation` now also checks the last window if the recording is a multiple of the window length plus one sample long, as MATLAB PREP does. This is the case, for example, after ``raw.crop(0, 60)``, and can change which channels are flagged, by `Stefan Appelhoff`_ (:gh:`243`)
- :class:`~pyprep.NoisyChannels` now warns about names in ``bad_by_manual`` that are not in the recording. Previously, a misspelled channel silently stayed in the analysis, by `Stefan Appelhoff`_ (:gh:`243`)
- The low-pass filter for noisy channel detection with ``matlab_strict=True`` is now identical to that of MATLAB PREP at 2048 and 4096 Hz as well, where a filter edge was rounded differently. As a consequence, this mode does not support 10240 and 18432 Hz anymore, by `Stefan Appelhoff`_ (:gh:`243`)
- :class:`~pyprep.Reference` and :class:`~pyprep.PrepPipeline` with ``matlab_strict=False`` (the default) no longer subtract the reference twice if channels in ``ref_chs`` are missing from ``reref_chs``, and no longer interpolate channels from neighbors that have a different reference. This changes the returned data considerably if ``reref_chs`` does not contain all EEG channels, and has no effect otherwise, by `Stefan Appelhoff`_ (:gh:`245`)
- :class:`~pyprep.Reference` and :class:`~pyprep.PrepPipeline` now keep the robust reference if no channel is bad after referencing, instead of replacing it with the plain average. A round of robust referencing without bad channels no longer estimates the reference from data that are already referenced. Both follow MATLAB PREP, and only change the results of recordings in which no channel is bad in one of these steps, by `Stefan Appelhoff`_ (:gh:`245`)
- :class:`~pyprep.Reference` and :class:`~pyprep.PrepPipeline` now keep channels that were marked as bad in ``raw.info["bads"]`` out of all rounds of robust referencing. Previously, they were compared with the other channels again from the second round on, and could cause good channels to be flagged. This can change results for recordings with manually marked channels, by `Stefan Appelhoff`_ (:gh:`245`)
- The ``bad_before_interpolation`` attribute of :class:`~pyprep.Reference` and :class:`~pyprep.PrepPipeline` now also lists channels that were flat or bad by SNR in the original recording, which are interpolated as well, by `Stefan Appelhoff`_ (:gh:`245`)
- The data returned by :class:`~pyprep.Reference` and :class:`~pyprep.PrepPipeline` are now marked as re-referenced (``raw.info["custom_ref_applied"]``), and average reference projections are removed from them, as :func:`mne.set_eeg_reference` does. Call ``raw.set_eeg_reference(projection=True)`` on them before inverse modeling, by `Stefan Appelhoff`_ (:gh:`245`)
- :class:`~pyprep.Reference` and :class:`~pyprep.PrepPipeline` with ``matlab_strict=False`` (the default) now compare channels with the same reference when they look for bad channels after referencing. Previously, good channels could be flagged and interpolated if ``reref_chs`` did not contain all EEG channels, by `Stefan Appelhoff`_ (:gh:`257`)
- :class:`~pyprep.Reference` and :class:`~pyprep.PrepPipeline` with ``matlab_strict=False`` (the default) no longer use channels that are flat or almost dead in the original recording to look for bad channels after referencing. Previously, RANSAC predicted other channels from them, so that good neighbors could be flagged and interpolated, by `Stefan Appelhoff`_ (:gh:`257`)
- :class:`~pyprep.Reference` and :class:`~pyprep.PrepPipeline` now raise an error if fewer than two of the channels in ``ref_chs`` are good, as MATLAB PREP does, and warn if ``ref_chs`` contains fewer than half of the EEG channels. Previously, a single reference channel was replaced by an interpolation of its neighbors, by `Stefan Appelhoff`_ (:gh:`245`)
- :class:`~pyprep.Reference` no longer raises an error if a channel that is not an EEG channel is marked as bad, by `Stefan Appelhoff`_ (:gh:`245`)
- With ``matlab_strict=True``, the number of channels per RANSAC sample is now rounded as in MATLAB PREP. Previously, one channel too few was used by default for 18, 26, 34, 42, 50, 58, ... usable channels, by `Stefan Appelhoff`_ (:gh:`246`)
- :class:`~pyprep.PrepPipeline` no longer changes the ``prep_params`` dict it is given. Previously, ``"eeg"`` in ``ref_chs`` and ``reref_chs`` was replaced by the channel names of the recording, so that reusing the dict for a recording with other channels referenced to the channels of the first one, by `Huihao Jing`_ (:gh:`238`)
- With ``reject_by_annotation="omit"``, the warning about many short BAD segments now also counts annotations such as "Bad segment". They were already left out of the analysis, by `Stefan Appelhoff`_ (:gh:`255`)

API
~~~
- The arguments ``channel_wise`` and ``max_chunk_size`` are deprecated and have no effect anymore. RANSAC now always predicts all channels at once in short time windows, which was at least as fast in our tests and usually needed less memory. Results change by rounding errors only, by `Stefan Appelhoff`_ (:gh:`246`)
- :class:`~pyprep.Reference` and :class:`~pyprep.PrepPipeline` now leave out of the reference and interpolate channels that are flat for a while (dropouts, in more than 1% of the one-second windows) or almost dead (less than 1% of the median channel amplitude) in the original recording, unless ``matlab_strict=True``. Previously, re-referencing wrote the inverted reference into them, after which they could look normal. In addition, line-noise removal no longer writes a signal into dropouts. Gaps shorter than about 4 seconds are still not found, because the high-pass filter smears the signal around them into the gap. A recording in which all channels pause for a while can now cause an error, by `Stefan Appelhoff`_ (:gh:`83`, :gh:`97`, :gh:`247`)
- :class:`~pyprep.Reference` and :class:`~pyprep.PrepPipeline` now warn if more than half of the EEG channels are interpolated, and explain the error if fewer than two are left for the interpolation, by `Stefan Appelhoff`_ (:gh:`247`)

Doc
~~~
- Corrected the description of detrending in :ref:`matlab-diffs`: neither EEGLAB's nor MNE's filter shifts the phase of the signal. Also documented the differences in line-noise removal, and that it depends on the version of MNE, by `Stefan Appelhoff`_ (:gh:`231`, :gh:`240`)
- Added a short :ref:`user guide <user_guide>` with a quickstart and the use of :class:`~pyprep.NoisyChannels` on its own, by `Stefan Appelhoff`_ (:gh:`131`, :gh:`248`)
- Documented how many rounds robust referencing runs (:gh:`54`) and that channels bad-by-SNR before referencing are always interpolated (:gh:`94`), as in MATLAB PREP, by `Stefan Appelhoff`_ (:gh:`248`)
- Corrected docstrings and :ref:`matlab-diffs`, among others: the data attributes of :class:`~pyprep.PrepPipeline` are in volts, which channels RANSAC predicts, the first reference estimate, the high-frequency noise and PSD criteria, the two interpolation methods, the random state used for ``random_state=None``, and the reach of ``reject_by_annotation``, by `Stefan Appelhoff`_ (:gh:`248`)
- Added examples on :ref:`finding bad channels without running all of PREP <sphx_glr_auto_examples_run_bad_channel_detection.py>` and :ref:`restoring the recording reference after PREP <sphx_glr_auto_examples_run_restore_reference.py>`. The first one replaces the ``run_ransac`` example. The ``run_full_prep`` example now uses a recording with fewer bad channels, by `Stefan Appelhoff`_ (:gh:`244`)
- Shortened the page on :ref:`differences from MATLAB PREP <matlab-diffs>`, the examples, and the docstrings, by `Stefan Appelhoff`_ (:gh:`249`)

.. _changes_0_10_0:

Version 0.10.0 (2026-10-27)
---------------------------

Changelog
~~~~~~~~~
- :class:`~pyprep.NoisyChannels` gained the ``average_reference`` parameter to average reference the usable channels (excluding bad-by-NaN, bad-by-flat, and manually marked channels) before detection, while NaN, flat, and dropout detection still see the unreferenced signal, by `Stefan Appelhoff`_ (:gh:`217`)
- :meth:`~pyprep.NoisyChannels.find_bad_by_correlation` now counts a window as flat for "bad-by-dropout" when the median absolute deviation of the filtered signal is below ``1e-15`` volts instead of exactly zero, so that dropouts are detected despite filter residue, by `Stefan Appelhoff`_ (:gh:`218`)
- Python 3.11 or higher is now required, by `Stefan Appelhoff`_ (:gh:`214`)
- MNE-Python 1.13.0 or higher is now required, by `Stefan Appelhoff`_ (:gh:`214`)
- Switched standard montages in tests and examples to ``spherical_1005`` (and ``spherical_1020`` for the standalone RANSAC example), following MNE's montage deprecations, by `Stefan Appelhoff`_ (:gh:`214`)

.. _changes_0_9_0:

Version 0.9.0 (2026-08-21)
--------------------------

Changelog
~~~~~~~~~
- The new :func:`pyprep.set_log_level` changes the level of the ``pyprep`` logger without touching its handler, stream, format, or propagation, mirroring :func:`mne.set_log_level`. Use it instead of calling :func:`pyprep.setup_logging` a second time, which would reset all of those, by `Stefan Appelhoff`_ (:gh:`211`)
- :func:`pyprep.setup_logging` now accepts level names in any case, so ``setup_logging("warning")`` works like :func:`mne.set_log_level` instead of raising ``ValueError``. Its ``stream`` argument became keyword-only and now defaults to :data:`sys.stdout` on every call rather than keeping whatever stream a previous call had installed, and a new keyword-only ``fmt`` argument sets the format of the installed handler, by `Stefan Appelhoff`_ (:gh:`211`)
- All three examples now switch pyprep's logging on themselves with ``pyprep.setup_logging("info")``, since importing the package no longer does. Channel-wise RANSAC no longer logs a bare chunk counter on every chunk, reporting the chunk size and the number of chunks once instead, and two of its messages no longer carry embedded newlines that split them across two log lines, by `Stefan Appelhoff`_ (:gh:`211`)

API
~~~
- ``pyprep`` no longer configures logging when it is imported. 0.8.0 attached a handler on :data:`sys.stdout` to the ``pyprep`` logger at import time, so users got ``"INFO"`` output for free; a library cannot know whether the application wants stdout, a file, JSON to an aggregator, or a Rich console, so that decision is handed back to the caller. Without any configuration ``pyprep`` is quiet but not silent: warnings and errors still reach :data:`sys.stderr` through :data:`logging.lastResort`, and ``"INFO"`` records appear once you call :func:`pyprep.setup_logging` or :func:`pyprep.set_log_level`. Note that no :class:`logging.NullHandler` is installed either, deliberately: one would satisfy the handler search in ``logging.Logger.callHandlers`` and suppress the ``lastResort`` fallback, dropping warnings and errors instead of merely hiding ``"INFO"``, by `Stefan Appelhoff`_ (:gh:`211`)
- The ``propagate`` argument of :func:`pyprep.setup_logging` was removed. It existed to undo the import-time configuration and hand the records to the application's handlers; with nothing configured on import, propagation is simply what happens when :func:`pyprep.setup_logging` is never called, by `Stefan Appelhoff`_ (:gh:`211`)

Bug
~~~
- :func:`pyprep.removeTrend.removeTrend` now raises a :class:`ValueError` for a ``'local detrend'`` step size that is larger than the window or smaller than one sample, instead of logging an error and detrending with it anyway, by `Stefan Appelhoff`_ (:gh:`211`)

Doc
~~~
- The ``ransac``, ``channel_wise`` and ``matlab_strict`` parameters of :class:`~pyprep.PrepPipeline`, :class:`~pyprep.Reference`, :class:`~pyprep.NoisyChannels` and :func:`~pyprep.ransac.find_bad_by_ransac` were documented as ``bool | None`` in twelve places although each has a plain bool default and never accepts ``None``. They are now documented as ``bool``; the entries in :meth:`~pyprep.NoisyChannels.find_all_bads`, where ``None`` means "use the value from instantiation", keep ``bool | None``. The copied descriptions of ``ransac``, ``random_state``, ``matlab_strict``, ``reject_by_annotation`` and ``interpolate_bads`` had drifted apart between those same classes and were reconciled, by `Stefan Appelhoff`_ (:gh:`212`)

.. _changes_0_8_0:

Version 0.8.0 (2026-08-08)
--------------------------

Changelog
~~~~~~~~~
- ``pyprep`` now logs through its own ``pyprep`` logger, configured at import time to log at ``"INFO"`` through its own handler on :data:`sys.stdout`. The new :func:`pyprep.setup_logging` changes the level, redirects the stream, or hands the records over to the application's own handlers; the root logger is never configured. :mod:`pyprep.find_noisy_channels` and :mod:`pyprep.ransac` previously logged through MNE's logger, so :func:`mne.set_log_level` no longer silences them — use :func:`pyprep.setup_logging` instead, by `Stefan Appelhoff`_ (:gh:`209`)

Bug
~~~
- :func:`pyprep.removeTrend.removeTrend` no longer logs to the root logger; its two messages now go through the ``pyprep.removeTrend`` logger like the rest of the package, by `Stefan Appelhoff`_ (:gh:`209`)

.. _changes_0_7_1:

Version 0.7.1 (2026-06-15)
--------------------------

Changelog
~~~~~~~~~
- Unified all median absolute deviation (MAD) computations in :class:`~pyprep.NoisyChannels` behind a single direct-NumPy helper (``pyprep.utils._mad``), replacing the previous mix of :func:`scipy.stats.median_abs_deviation` calls and inline implementations. This keeps the speedup of the windowed loop in :meth:`~pyprep.NoisyChannels.find_bad_by_correlation` while producing bit-identical output, by `Stefan Appelhoff`_ (:gh:`197`)
- :class:`~pyprep.NoisyChannels` now detrends the EEG signal in place during initialization, avoiding two transient full-size copies of the recording; :func:`pyprep.removeTrend.removeTrend` gained a ``copy`` keyword argument (default ``True``, preserving the previous behavior) to support this, by `Stefan Appelhoff`_ (:gh:`196`)
- :meth:`~pyprep.NoisyChannels.find_bad_by_correlation` (and any other method that uses the internally band-pass-filtered signal) is now substantially faster: ``NoisyChannels._get_filtered_data`` filters all channels at once instead of channel-by-channel, with bit-identical output, by `Stefan Appelhoff`_ (:gh:`195`)

.. _changes_0_7_0:

Version 0.7.0 (2026-06-13)
--------------------------

Changelog
~~~~~~~~~
- :class:`~pyprep.PrepPipeline` can now be run in stages: the new :meth:`~pyprep.PrepPipeline.remove_line_noise` and :meth:`~pyprep.PrepPipeline.robust_reference` methods expose the individual PREP stages that :meth:`~pyprep.PrepPipeline.fit` runs in sequence, and final bad-channel interpolation can be skipped via the new ``interpolate_bads`` argument of :meth:`~pyprep.PrepPipeline.robust_reference` (and the matching :meth:`pyprep.Reference.perform_reference` / :meth:`pyprep.Reference.interpolate_bads` methods). These additions are fully backward compatible: :meth:`~pyprep.PrepPipeline.fit` and all existing attributes are unchanged, by `Austin Hurst`_ and `Stefan Appelhoff`_ (:gh:`191`)
- :meth:`~pyprep.NoisyChannels.find_bad_by_nan_flat` now respects the ``reject_by_annotation`` setting of the :class:`~pyprep.NoisyChannels` instance, consistent with all other detection methods, by `Roy Eric Wieske`_ (:gh:`185`)
- Removed the unmaintained, non-asserting matplotlib-based PREP tests and the ``run_full_prep`` example (along with its committed MATLAB ``.mat`` artifacts); PyPREP's fidelity to MATLAB PREP is validated by ``tests/test_matprep_compare.py`` instead, by `Stefan Appelhoff`_ (:gh:`163`)
- Added a new ``run_full_prep`` example demonstrating how to run the full pipeline on a noisy recording, inspect the detected bad channels, and compare the data before and after cleaning, by `Stefan Appelhoff`_ (:gh:`188`)
- The MATLAB PREP artifact-generation scripts (previously the external ``matprep_artifacts`` git submodule) are now vendored in ``tools/matprep/`` and run by a new ``matprep_artifacts`` GitHub Actions workflow that publishes the reference artifacts used by ``tests/test_matprep_compare.py``; the EEGLAB and MATLAB PREP versions are now pinned for reproducibility, by `Stefan Appelhoff`_ (:gh:`160`)

Bug
~~~
- ``pyprep`` no longer calls :func:`logging.basicConfig` at import time (in :mod:`pyprep.reference`), which previously reconfigured the root logger of any downstream application that imported ``pyprep``, by `Stefan Appelhoff`_
- :class:`~pyprep.Reference` no longer emits a spurious "No bad channels to interpolate" warning during robust referencing when there are no bad channels to interpolate, by `Stefan Appelhoff`_ (:gh:`192`)

Code health
~~~~~~~~~~~
- Added support for Python 3.14 to the test matrix and package metadata, and bumped the pre-commit hooks and GitHub Actions used for development and CI, by `Stefan Appelhoff`_ (:gh:`192`)

.. _changes_0_6_0:

Version 0.6.0 (2026-02-26)
--------------------------

Changelog
~~~~~~~~~
- Added :meth:`~pyprep.NoisyChannels.find_bad_by_PSD` method for detecting channels with abnormally high or low power spectral density. This is a PyPREP-only feature not present in MATLAB PREP, by `Roy Eric Wieske`_ (:gh:`145`)
- Added ``reject_by_annotation`` parameter to :class:`~pyprep.PrepPipeline`, :class:`~pyprep.Reference`, and :class:`~pyprep.NoisyChannels` to exclude BAD-annotated time segments from channel quality assessment, by `Roy Eric Wieske`_ (:gh:`180`)
- Users can now determine whether or not to use ``correlation`` as a method for finding bad channels in :meth:`~pyprep.NoisyChannels.find_all_bads` (defaults to True), by `Stefan Appelhoff`_ (:gh:`169`)
- Manually marked bad channels are ignored for finding further bads (just like NaN and flat channels) in :meth:`~pyprep.NoisyChannels.find_all_bads`, by `Stefan Appelhoff`_ (:gh:`168`)

.. _changes_0_5_0:

Version 0.5.0 (2025-07-17)
--------------------------

Changelog
~~~~~~~~~
- :meth:`~pyprep.NoisyChannels.find_bad_by_nan_flat` now accepts a ``flat_threshold`` argument, by `Nabil Alibou`_ (:gh:`144`)
- replaced an internal implementation of the MAD algorithm with :func:`scipy.stats.median_abs_deviation`, by `Ayush Agarwal`_ (:gh:`153`) and `Stefan Appelhoff`_ (:gh:`155`)
- The :class:`~pyprep.NoisyChannels` class now accepts a `ransac` boolean argument at instantiation that is carried over to :meth:`~pyprep.NoisyChannels.find_all_bads`, by `Stefan Appelhoff`_ (:gh:`164`)
- Python 3.10 or higher is now required.

Bug
~~~
- :class:`~pyprep.Reference` now keeps and interpolates channels manually marked as bad before PREP, by `John Veillette`_ (:gh:`146`)

Code health
~~~~~~~~~~~
- Make ``pyprep`` compatible with ``numpy`` version 2, by `Stefan Appelhoff`_ (:gh:`148`)

.. _changes_0_4_3:

Version 0.4.3 (2023-10-27)
--------------------------

Changelog
~~~~~~~~~
- Use MNE logger and ProgressBar instead of prints to display logging messages, by `Mathieu Scheltienne`_ (:gh:`112`).
- Clarify the use of ``ref_chs`` and ``reref_chs`` for the ``prep_params`` dict in :class:`~pyprep.PrepPipeline`, by `Stefan Appelhoff`_ (:gh:`137`).

Bug
~~~
- :func:`find_bad_by_ransac <ransac.find_bad_by_ransac>` now accepts channel labels (``complete_chn_labs``) as a list as well, by `Ole Bialas`_ (:gh:`116`).

.. _changes_0_4_2:

Version 0.4.2 (2022-03-16)
--------------------------

Changelog
~~~~~~~~~
- Fixing an issue in ``.zenodo.json`` metadata from 0.4.1.

.. _changes_0_4_1:

Version 0.4.1 (2022-03-16)
--------------------------

Changelog
~~~~~~~~~
- This is a patch release, including a short documentation update (:gh:`110`) and several infrastructure fixes. Most importantly, this version is released to trigger an archive at `Zenodo <https://zenodo.org/>`_ via the GitHub integration.

.. _changes_0_4_0:

Version 0.4.0 (2021-10-22)
--------------------------

Changelog
~~~~~~~~~
- Created a new module named :mod:`pyprep.ransac` which contains :func:`find_bad_by_ransac <ransac.find_bad_by_ransac>`,  a standalone function mirroring the previous ransac method from the :class:`NoisyChannels` class, by `Yorguin Mantilla`_ (:gh:`51`)
- Added two attributes :attr:`PrepPipeline.noisy_channels_before_interpolation <pyprep.PrepPipeline>` and :attr:`PrepPipeline.noisy_channels_after_interpolation <pyprep.PrepPipeline>` which have the detailed output of each noisy criteria, by `Yorguin Mantilla`_ (:gh:`45`)
- Added two keys to the :attr:`PrepPipeline.noisy_channels_original <pyprep.PrepPipeline>` dictionary: ``bad_by_dropout`` and ``bad_by_SNR``, by `Yorguin Mantilla`_ (:gh:`45`)
- Changed RANSAC chunking logic to reduce max memory use and prefer equal chunk sizes where possible, by `Austin Hurst`_ (:gh:`44`)
- Changed RANSAC's random channel sampling code to produce the same results as MATLAB PREP for the same random seed, additionally changing the default RANSAC sample size from 25% of all *good* channels (e.g. 15 for a 64-channel dataset with 4 bad channels) to 25% of *all* channels (e.g. 16 for the same dataset), by `Austin Hurst`_ (:gh:`62`)
- Changed RANSAC so that "bad by high-frequency noise" channels are retained when making channel predictions (provided they aren't flagged as bad by any other metric), matching MATLAB PREP behaviour, by `Austin Hurst`_ (:gh:`64`)
- Added a new flag ``matlab_strict`` to :class:`~pyprep.PrepPipeline`, :class:`~pyprep.Reference`, :class:`~pyprep.NoisyChannels`, and :func:`~pyprep.ransac.find_bad_by_ransac` for optionally matching MATLAB PREP's internal math as closely as possible, overriding areas where PyPREP attempts to improve on the original, by `Austin Hurst`_ (:gh:`70`)
- Added a ``matlab_strict`` method for high-pass trend removal, exactly matching MATLAB PREP's values if ``matlab_strict`` is enabled, by `Austin Hurst`_ (:gh:`71`)
- Added a window-wise implementation of RANSAC and made it the default method, reducing the typical RAM demands of robust re-referencing considerably, by `Austin Hurst`_ (:gh:`66`)
- Added `max_chunk_size` parameter for specifying the maximum chunk size to use for channel-wise RANSAC, allowing more control over PyPREP RAM usage, by `Austin Hurst`_ (:gh:`66`)
- Changed :class:`~pyprep.Reference` to exclude "bad-by-SNR" channels from initial average referencing, matching MATLAB PREP behaviour, by `Austin Hurst`_ (:gh:`78`)
- Changed :class:`~pyprep.Reference` to only flag "unusable" channels (bad by flat, NaNs, or low SNR) from the first pass of noisy detection for permanent exclusion from the reference signal, matching MATLAB PREP behaviour, by `Austin Hurst`_ (:gh:`78`)
- Added a framework for automated testing of PyPREP's components against their MATLAB PREP counterparts (using ``.mat`` and ``.set`` files generated with the `matprep_artifacts`_ script), helping verify that the two PREP implementations are numerically equivalent when `matlab_strict` is ``True``, by `Austin Hurst`_ (:gh:`79`)
- Changed :class:`~pyprep.NoisyChannels` to reuse the same random state for each run of RANSAC when ``matlab_strict`` is ``True``, matching MATLAB PREP behaviour, by `Austin Hurst`_ (:gh:`89`)
- Added a new argument `as_dict` for :meth:`~pyprep.NoisyChannels.get_bads`, allowing easier retrieval of flagged noisy channels by category, by `Austin Hurst`_ (:gh:`93`)
- Added a new argument `max_iterations` for :meth:`~pyprep.Reference.perform_reference` and :meth:`~pyprep.Reference.robust_reference`, allowing the maximum number of referencing iterations to be user-configurable, by `Austin Hurst`_ (:gh:`93`)
- Changed :meth:`~pyprep.Reference.robust_reference` to ignore bad-by-dropout channels during referencing if ``matlab_strict`` is ``True``, matching MATLAB PREP behaviour, by `Austin Hurst`_ (:gh:`93`)
- Changed :meth:`~pyprep.Reference.robust_reference` to allow initial bad-by-SNR channels to be used for rereferencing interpolation if no longer bad following initial average reference, matching MATLAB PREP behaviour, by `Austin Hurst`_ (:gh:`93`)
- Added a ``matlab_strict`` method for bad channel interpolation, allowing for full numeric equivalence with MATLAB PREP's robust referencing, by `Austin Hurst`_ (:gh:`96`)

.. _matprep_artifacts: https://github.com/a-hurst/matprep_artifacts

Bug
~~~
- Fixed RANSAC to give consistent results with a fixed seed across different chunk sizes, by `Austin Hurst`_ and `Yorguin Mantilla`_ (:gh:`43`)
- Fixed "bad channel by flat" threshold in :meth:`NoisyChannels.find_bad_by_nan_flat` to be consistent with MATLAB PREP, by `Austin Hurst`_ (:gh:`60`)
- Changed "bad channel by deviation" and "bad channel by correlation" detection code in :class:`NoisyChannels` to compute IQR and quantiles in the same manner as MATLAB, thus producing identical results to MATLAB PREP, by `Austin Hurst`_ (:gh:`57`)
- Fixed a bug where EEG data was getting reshaped into RANSAC windows incorrectly (channel samples were not sequential), which was causing considerable variability and noise in RANSAC results, by `Austin Hurst`_ (:gh:`67`)
- Fixed RANSAC to avoid making unnecessary signal predictions for known-bad channels, matching MATLAB behaviour and reducing RAM requirements, by `Austin Hurst`_ (:gh:`72`)
- Fixed a bug in :meth:`NoisyChannels.find_bad_by_correlation` that prevented it from being able to handle channels with dropouts (intermittent flat regions), by `Austin Hurst`_ (:gh:`81`).
- Fixed :class:`~pyprep.NoisyChannels` so that it always runs "bad channel by NaN" and "bad channel by flat" detection, preventing these channels from causing problems with other :class:`~pyprep.NoisyChannels` methods, by `Austin Hurst`_ (:gh:`79`)
- Fixed :class:`~pyprep.Reference` so that channels are no longer excluded from final average reference calculation if they were originally bad by NaN, flat, or low SNR, by `Austin Hurst`_ (:gh:`92`)

API
~~~
- The permissible parameters for the following methods were removed and/or reordered: `ransac._ransac_correlations`, `ransac._run_ransac`, and `ransac._get_ransac_pred` methods, by `Yorguin Mantilla`_ (:gh:`51`)
- The following methods have been moved to a new module named :mod:`~pyprep.ransac` and are now private: `NoisyChannels.ransac_correlations`, `NoisyChannels.run_ransac`, and `NoisyChannels.get_ransac_pred` methods, by `Yorguin Mantilla`_ (:gh:`51`)
- The permissible parameters for the following methods were removed and/or reordered: `NoisyChannels.ransac_correlations`, `NoisyChannels.run_ransac`, and `NoisyChannels.get_ransac_pred` methods, by `Austin Hurst`_ and `Yorguin Mantilla`_ (:gh:`43`)
- Changed the meaning of the argument `channel_wise` in :meth:`~pyprep.NoisyChannels.find_bad_by_ransac` to mean 'perform RANSAC across chunks of channels instead of window-wise', from its original meaning of 'perform channel-wise RANSAC one channel at a time', by `Austin Hurst`_ (:gh:`66`)
- The arguments `fraction_bad` and `fraction_good` were renamed to `frac_bad` and `sample_prop`, respectively, for :meth:`~pyprep.NoisyChannels.find_bad_by_ransac` and :func:`~pyprep.ransac.find_bad_by_ransac`, by `Austin Hurst`_ (:gh:`88`)
- The units of all user-facing EEG data attributes in :obj:`~pyprep.PrepPipeline` and :obj:`~pyprep.Reference` were changed from mV to Volts to better match MNE convention, by `Austin Hurst`_ (:gh:`102`)

.. _changes_0_3_1:

Version 0.3.1 (2020-10-10)
--------------------------

Changelog
~~~~~~~~~
- It's now possible to pass keyword arguments to the notch filter inside :class:`PrepPipeline <pyprep.PrepPipeline>`; see the ``filter_kwargs`` parameter by `Yorguin Mantilla`_ (:gh:`40`)
- The default filter length for the spectrum_fit method will be '10s' to fix memory issues, by `Yorguin Mantilla`_ (:gh:`40`)
- Channel types  are now available from a new ``ch_types_all`` attribute, and non-EEG channel names are now available from a new ``ch_names_non_eeg`` attribute from :class:`PrepPipeline <pyprep.PrepPipeline>`, by `Yorguin Mantilla`_ (:gh:`34`)
- Renaming of ``ch_names`` attribute of :class:`PrepPipeline <pyprep.PrepPipeline>` to ``ch_names_all``, by `Yorguin Mantilla`_ (:gh:`34`)
- It's now possible to pass ``'eeg'`` to ``ref_chs`` and ``reref_chs`` keywords to the ``prep_params`` parameter of :class:`PrepPipeline <pyprep.PrepPipeline>` to select only eeg channels for referencing, by `Yorguin Mantilla`_ (:gh:`34`)
- :class:`PrepPipeline <pyprep.PrepPipeline>` will retain the non eeg channels through the ``raw`` attribute. The eeg-only and non-eeg parts will be in raw_eeg and raw_non_eeg respectively. See the ``raw`` attribute, by `Christian O'Reilly`_ (:gh:`34`)
- When a ransac call needs more memory than available, pyprep will now automatically switch to a slower but less memory-consuming version of ransac, by `Yorguin Mantilla`_ (:gh:`32`)
- It's now possible to pass an empty list for the ``line_freqs`` param in :class:`PrepPipeline <pyprep.PrepPipeline>` to skip the line noise removal, by `Yorguin Mantilla`_ (:gh:`29`)
- The three main classes :class:`~pyprep.PrepPipeline`, :class:`~pyprep.NoisyChannels`, and :class:`pyprep.Reference` now have a ``random_state`` parameter to set a seed that gets passed on to all their internal methods and class calls, by `Stefan Appelhoff`_ (:gh:`31`)


Bug
~~~

- Corrected inconsistency of :class:`~pyprep.Reference` with the matlab version (:gh:`19`), by `Yorguin Mantilla`_ (:gh:`32`)
- Prevented an over detrending in :class:`~pyprep.Reference`, by `Yorguin Mantilla`_ (:gh:`32`)


API
~~~

- Remove ``noisy.py`` module from the ``pyprep`` package. Its main functionality has been migrated to the remaining modules, and the functions for FASTER have been dropped because they were out of scope, by `Stefan Appelhoff`_ (:gh:`39`)

.. _changes_0_3_0:

Version 0.3.0 (2020-01-04)
--------------------------

Changelog
~~~~~~~~~

- Include a boolean ``do_detrend`` in :meth:`~pyprep.Reference.robust_reference` to indicate whether detrend should be done internally or not for the use with :class:`~pyprep.NoisyChannels`, by `Yorguin Mantilla`_ (:gh:`9`)
- Robust average referencing + tests, by  `Victor Xiang`_ (:gh:`6`)
- Removing trend in the EEG data by high pass filtering and local linear regression + tests, by `Aamna Lawrence`_ (:gh:`6`)
- Finding noisy channels with comparable output to Matlab + tests-including test for ransac, by `Aamna Lawrence`_ (:gh:`6`)
- Stringing all the things together for the PREP pipeline + tests, by `Victor Xiang`_ (:gh:`6`)
- Finding noisy channels with comparable output to Matlab + tests-including test for ransac, by `Aamna Lawrence`_ (:gh:`6`)
- Finding the appropriate parameters in the MNE notch filter for implementing clean line noise functionality of Eeglab, by `Aamna Lawrence`_ (:gh:`6`)
- Finding the reason for the difference between the Matlab and Pyprep's output- Probably minor differences in the filter functions and also rounding done by functions like quantile, by `Victor Xiang`_  and `Aamna Lawrence`_ (:gh:`6`)

Bug
~~~

- Prevent an undoing of the detrending in :class:`~pyprep.NoisyChannels`, by `Yorguin Mantilla`_ (:gh:`9`)

API
~~~

- Oversaw modularization of PREP pipeline's submodules and a scikit learn style ``pyprep.fit``, by `Adam Li`_ (:gh:`6`)
- Oversaw ChangeLog by `Victor Xiang`_  and `Aamna Lawrence`_ for transitioning pyprep to Version 0.3.0, by `Adam Li`_ (:gh:`6`)

.. _changes_0_2_3:

Version 0.2.3 (2019-02-02)
--------------------------

Doc
~~~

- update formatting and docs and fix tags and releases post-hoc, by `Stefan Appelhoff`_

.. _changes_0_2_2:

Version 0.2.2 (2018-05-01)
--------------------------

Bug
~~~

- :class:`mne.Epochs` index start at 0, not 1, by `Stefan Appelhoff`_ (:gh:`commit/3780abb`)

.. _changes_0_2_1:

Version 0.2.1 (2018-04-29)
--------------------------

Changelog
~~~~~~~~~
- Add ``find_bad_epochs`` based on the FASTER algorithm, by `Stefan Appelhoff`_ (:gh:`commit/0fa9c06`)

.. _changes_0_1_1:

Version 0.1.1 (2018-04-29)
--------------------------

Changelog
~~~~~~~~~
- Miscellaneous changes

.. _changes_0_1_0:

Version 0.1.0 (2018-04-24)
--------------------------

Changelog
~~~~~~~~~
- Initial commit: 2018-04-12
- Miscellaneous changes

.. include:: authors.rst
