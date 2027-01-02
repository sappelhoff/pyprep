# Paired bad-channel detection stress test on public resting EEG

Analysis plan fixed before running any channel detector on the selected records (2027-01-02). This is a bounded development validation, not a clinical diagnostic evaluation or a comparison against the original MATLAB implementation.

## Input and sampling

- PyPREP source revision: `a5f5121120e8e240225b0dfd3a6ace5ad7348b6a` (main).
- Public PhysioNet **EEG Motor Movement/Imagery Dataset**, v1.0.0, DOI [10.13026/C28G6P](https://doi.org/10.13026/C28G6P); see [dataset metadata and license](https://physionet.org/content/eegmmidb/1.0.0/). Data are not redistributed.
- Select subjects 1, 10, 19, 28, 37, 46, 55, 64, 73, 82, 91, 100 by fixed arithmetic spacing; both baseline runs (R01 eyes open and R02 eyes closed), excluding subjects 4 and 30 already used by PyPREP's tests/examples. This yields 24 recordings. No filtering or substitution based on results.
- Use the first 60 seconds of each EDF (64 EEG channels, 160 Hz). Fail/report malformed or missing input rather than substitute it. Standardize EEGBCI names and use MNE's spherical_1005 montage for both conditions. Preserve original signals otherwise. The unmodified record is a paired control, not a known-clean gold standard.

## Perturbations

For each record, select five distinct channels from the alphabetically sorted channel names using NumPy's default_rng seeded with `198715 + 100 * subject + run` (independent of detector results). In the sampled order:
1. flat: set the full trace to zero;
2. gain: multiply its trace by 6;
3. high-frequency noise: add a 60 Hz sine with amplitude twice the median across-channel robust standard deviation (1.4826 times MAD) in the unmodified record; use a reproducible random phase from the same RNG;
4. dropout: set [10,12), [25,27), [40,42) seconds of the channel to zero;
5. reversed: reverse the complete trace in time.

All five changes are applied jointly, less than 8% of electrodes. This is deliberate synthetic corruption of real EEG, not observed clinical labels. The detector receives neither corruption indicators nor target channel names. Confirm untouched channels are exactly unchanged.

## Detector and scoring

Run `NoisyChannels(..., random_state=435656087, matlab_strict=<False|True>, ransac=True)` and `find_all_bads()` on each original and perturbed copy; use library defaults and report RANSAC skipped/failed conditions. Store exact criterion-level channel lists. There are 96 planned detector calls. No tuning, dropped hard cases, or changing the sampled subjects after seeing results.

Primary: number of injected targets flagged out of all 120 targets, by mode, and per corruption type (24 each). Also report detection amongst targets unflagged in both modes' unmodified controls (same denominator); targets flagged originally are identified. Report mean/median non-target channels newly flagged after perturbation compared to the same mode's paired control. These are not false-positive rates, since unmodified channels may already be noisy. Report complete original-control flag counts and paired target-detection differences.

Secondary: remove PSD-only calls from the default mode's criterion union and RANSAC-only calls from each mode's final union for the same run, separately; this is a *criterion-union ablation* of bad-channel detection, not a rerun of the full PREP interpolation/reference pipeline. Record injected targets uniquely detected by each criterion and non-target flags unique to that criterion. The PSD ablation is motivated by the open deprecation discussion #251 and is descriptive. No comparison of actual MATLAB implementations is performed.

Bootstrap paired default-minus-strict total target detection difference at the subject level (both recordings and all five targets together), 10,000 fixed-seed draws, percentile 95% interval. Treat the interval as descriptive for this nonrandomly selected small sample; no p-values or population-level performance claims.

Archive the exact input URL, byte length, SHA-256, dependency versions, criterion-level per-record data and summary. Rerun a fixed two-record subset to confirm deterministic labels; do not tune the benchmark to obtain a desired result.
