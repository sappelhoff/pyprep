# Bad-channel detection under controlled corruption of resting EEG

This independent, paired validation expands the single-recording demonstration in the PyPREP examples into a small, fixed multi-recording stress test. It also provides empirical context for the proposed PSD criterion deprecation ([#251](https://github.com/sappelhoff/pyprep/issues/251), [#252](https://github.com/sappelhoff/pyprep/pull/252)) and the [JOSS manuscript](https://github.com/sappelhoff/pyprep/pull/254). It is not a comparison with MATLAB-produced output or a claim of clinical validity.

## Design and provenance

The complete [analysis plan](PROTOCOL.md) was fixed before running the channel detectors. Twelve systematically spaced subjects from the public PhysioNet [EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) contribute one eyes-open and one eyes-closed recording each (24 total), with 60 seconds, 64 channels and 160 Hz per recording. The two subjects already used in PyPREP's unit tests or bad-channel example (4 and 30) are not in the sample. This is a new sample from the same dataset, not independent-cohort validation.

The [inputs manifest](inputs.json) records each EDF's official URL, byte length and SHA-256. All 24 files (30,622,464 bytes) matched the dataset's distributed checksum manifest. Data are used under the Open Data Commons Attribution License v1.0; no original or modified recordings are redistributed.

For each recording, five randomly selected distinct electrodes are corrupted jointly: flat signal, sixfold amplitude, 60 Hz added noise, three two-second dropouts, and time reversal. The unmodified recording serves as its own control. Both the default and MATLAB-compatible configurations are run on each copy, with RANSAC enabled and fixed random state. Evaluation uses the **union** of the detector's named criteria. No target names or injected labels are given to the detector, no settings are tuned to the results, and no selected record is excluded.

## Results

All 96 planned runs (24 records × original/perturbed × two modes) completed, and RANSAC ran in all 96. The stress test uses 230,400 samples per channel across recordings and 120 deliberately corrupted channel instances.

| Injected corruption | Default | MATLAB-compatible | Default, PSD excluded from union |
|---|---:|---:|---:|
| Flat | 24/24 | 24/24 | 24/24 |
| Sixfold gain | 24/24 | 24/24 | 24/24 |
| 60 Hz added noise | 24/24 | 24/24 | 24/24 |
| Dropout | 20/24 | 18/24 | 18/24 |
| Time reversal | 24/24 | 24/24 | 24/24 |
| **All targets** | **116/120 (96.7%)** | **114/120 (95.0%)** | **114/120 (95.0%)** |
| **Targets unflagged by both modes before corruption** | **97/101 (96.0%)** | **97/101 (96.0%)** | **97/101 (96.0%)** |
| Total flags on unmodified recordings | 192 | 99 | 98 |
| Non-target flags newly appearing after corruption, total | 3 | 0 | 1 |
| Non-target flags newly appearing after corruption, mean/record | 0.125 | 0 | 0.042 |

The two additional all-target detections in the default mode were dropouts on AF8 (S010R01) and Fp1 (S028R01); both electrodes had already been flagged by that mode on the unmodified recordings. Thus neither is evidence of additional detection of previously unflagged targets. The mean subject-level paired difference in all-target detection was +1.67 percentage points (default minus MATLAB-compatible; descriptive subject-resampled percentile interval 0 to 4.17 percentage points, 10,000 fixed-seed bootstrap draws). The difference is zero in 10/12 selected subjects.

Removing the PSD criterion only from the final decision union reduced unmodified-record flags from 192 to 98, removed 84 uniquely PSD-flagged non-target channel instances after corruption, and changed no detections in the common originally-unflagged target set (97/101). RANSAC likewise contributed no unique injected-target calls in this particular design; this is **not** evidence that RANSAC is dispensable in other conditions. The default without-PSD result is a criterion-union ablation, not a new full-pipeline run or direct test of a future release. It supports testing the proposed PSD deprecation further.

All four missed targets in the default mode were dropouts. These should not be quietly excluded or treated as preprocessing failures in a clinical sense.

## Limitations

- Artificial corruptions do not represent all physiological or acquisition artifacts. The unmodified recordings have no expert channel-adjudication labels, and the sample is not representative of all EEG. Non-target flags, including those unique to PSD, must **not** be called false positives.
- Five simultaneous perturbations can interact. A single fixed corruption strength and a single RANSAC seed do not measure dose–response, seed sensitivity, precision or clinical utility. The bootstrap is descriptive because subjects were deterministically selected.
- The strict mode is PyPREP's MATLAB-compatible option, not an execution of MATLAB PREP. Neither signal interpolation nor downstream robust-reference quality is assessed. Line-noise removal is not performed by this detector-only experiment. The 60 Hz perturbation tests sensitivity rather than physiological interpretation.
- No conclusions about diagnostic accuracy, EEG quality, or the superiority of either mode should be drawn. The empirical result is the measured response to these controlled corruptions and the paired change in flags.

## Reproduce

Run from the repository root using the PyPREP revision `a5f5121120e8e240225b0dfd3a6ace5ad7348b6a` plus this validation directory. The actual package versions are archived in [results/versions.json](results/versions.json); the version string reflects the shallow Git checkout. Python 3.12.16, MNE 1.13.2, NumPy 2.6.0, SciPy 1.18.1, psutil 7.2.2.

```bash
python -m pip install -e . numpy==2.6.0 scipy==1.18.1 mne==1.13.2 psutil==7.2.2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/validation/eegbci/validate.py --cache /tmp/pyprep-edf --out /tmp/pyprep-results
python tools/validation/eegbci/check_results.py /tmp/pyprep-results

# Independently repeat the first and last record (eight detector calls).
python tools/validation/eegbci/validate.py --cache /tmp/pyprep-edf --out /tmp/pyprep-replay --repeat-control
python - <<'PY'
import json
from pathlib import Path

results = json.loads(Path("/tmp/pyprep-results/records.json").read_text())
replay = json.loads(Path("/tmp/pyprep-replay/records.json").read_text())
assert replay == [results[0], results[-1]]
print("PASS: exact per-criterion replay")
PY
```

The run on 2027-01-02 verified all official source checksums and passed the independent count verifier. The fixed replay reproduced both recordings' perturbations and all eight criterion-level detection outputs exactly. No raw samples are stored in Git. The [record-level results](results/records.json) include channel names and criteria only; [summary.json](results/summary.json) includes all counts, ablation metrics and the bootstrap.

## Possible manuscript wording (subject to author review)

> In a complementary detector-only stress test on 24 resting recordings from 12 additional EEGBCI participants, both PyPREP modes detected 97 of 101 artificially corrupted channels that neither mode flagged before corruption. Omitting PSD from the default detector's decision union reduced flags on the unmodified recordings (192 to 98) without changing detection among these 101 targets. This experiment used synthetic corruption of real EEG and does not establish clinical performance or measure post-interpolation data quality.

The comparison provides evidence relevant to the current design decision, not a new claim about MATLAB parity.

## Source references

- Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset*, v1.0.0. PhysioNet. [DOI: 10.13026/C28G6P](https://doi.org/10.13026/C28G6P).
- Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: A general-purpose brain-computer interface (BCI) system. IEEE Transactions on Biomedical Engineering, 51(6), 1034–1043. [DOI: 10.1109/TBME.2004.827072](https://doi.org/10.1109/TBME.2004.827072).
- Bigdely-Shamlo, N., Mullen, T., Kothe, C., Su, K.-M., & Robbins, K. A. (2015). The PREP pipeline: standardized preprocessing for large-scale EEG analysis. Frontiers in Neuroinformatics, 9, 16. [DOI: 10.3389/fninf.2015.00016](https://doi.org/10.3389/fninf.2015.00016).

Analysis code, drafting and verification were assisted by OpenAI ChatGPT; human review of the protocol, results and interpretation is required before incorporation into the manuscript.
