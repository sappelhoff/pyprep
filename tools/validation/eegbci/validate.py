#!/usr/bin/env python3
"""Reproduce the fixed paired EEGBCI bad-channel detection stress test."""

# SPDX-License-Identifier: MIT

import argparse
import hashlib
import importlib.metadata
import json
import platform
import urllib.request
from pathlib import Path

import mne
import numpy as np
from mne.datasets import eegbci

from pyprep import NoisyChannels

HERE = Path(__file__).resolve().parent
SUBJECTS = tuple(range(1, 101, 9))
RECORDS = tuple(f"S{s:03}R{r:02}" for s in SUBJECTS for r in (1, 2))
TYPES = ("flat", "gain", "hf_noise", "dropout", "reversed")
SEED = 435656087
MODES = ("default", "matlab_strict")


def write_json(path, value):
    """Write deterministic JSON."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def verified_input(cache, row):
    """Download a missing EDF and verify the pinned official checksum."""
    path = cache / (row["record"] + ".edf")
    if not path.exists():
        with urllib.request.urlopen(row["url"], timeout=60) as response:
            data = response.read()
        if (
            len(data) != row["bytes"]
            or hashlib.sha256(data).hexdigest() != row["sha256"]
        ):
            raise ValueError(f"Invalid downloaded input: {path.name}")
        path.write_bytes(data)
    data = path.read_bytes()
    if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Input checksum mismatch: {path.name}")
    return path


def load_record(path):
    """Read the first 60 seconds and attach the same standard montage."""
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    if raw.info["sfreq"] != 160 or len(raw.ch_names) != 64 or raw.n_times < 9600:
        raise ValueError(f"Unexpected EDF structure: {path.name}")
    eegbci.standardize(raw)
    raw.set_montage("spherical_1005")
    raw.crop(tmin=0, tmax=9599 / 160)
    if raw.n_times != 9600 or len(set(raw.ch_names)) != 64:
        raise ValueError(f"Unexpected normalized EDF: {path.name}")
    if not np.isfinite(raw.get_data()).all():
        raise ValueError(f"Non-finite original input: {path.name}")
    return raw


def corrupt(raw, subject, run):
    """Return the five pre-specified perturbations on a copy."""
    rng = np.random.default_rng(198715 + 100 * subject + run)
    target_names = rng.choice(sorted(raw.ch_names), size=len(TYPES), replace=False)
    targets = dict(zip(TYPES, map(str, target_names), strict=True))

    original = raw.get_data()
    copy = raw.copy()
    mad = np.median(
        np.abs(original - np.median(original, axis=1, keepdims=True)), axis=1
    )
    amplitude = 2.0 * 1.4826 * np.median(mad)
    if not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("Median robust amplitude must be positive")
    time = np.arange(raw.n_times) / raw.info["sfreq"]
    phase = float(rng.uniform(0, 2 * np.pi))

    def dropout(x):
        value = x.copy()
        for left, right in [(10, 12), (25, 27), (40, 42)]:
            value[(time >= left) & (time < right)] = 0
        return value

    operations = (
        lambda x: np.zeros_like(x),
        lambda x: 6 * x,
        lambda x: x + amplitude * np.sin(2 * np.pi * 60 * time + phase),
        dropout,
        lambda x: x[::-1].copy(),
    )
    for name, op in zip(targets.values(), operations, strict=True):
        copy.apply_function(op, picks=[name])
    untouched = [
        i for i, name in enumerate(raw.ch_names) if name not in targets.values()
    ]
    np.testing.assert_array_equal(copy.get_data()[untouched], original[untouched])
    np.testing.assert_array_equal(raw.get_data(), original)
    return copy, targets, float(amplitude)


def detect(raw, strict):
    """Run the public detector without passing information about injected channels."""
    before = raw.get_data()
    detector = NoisyChannels(raw, matlab_strict=strict, random_state=SEED, ransac=True)
    detector.find_all_bads()
    flags = {k: sorted(set(v)) for k, v in detector.get_bads(as_dict=True).items()}
    total = set(flags["bad_all"])
    union = set().union(*(v for k, v in flags.items() if k != "bad_all"))
    if total != union or not total <= set(raw.ch_names):
        raise AssertionError("Detector returned inconsistent channel flags")
    np.testing.assert_array_equal(raw.get_data(), before)
    return {"flags": flags, "ransac_performed": bool(detector.ransac_performed)}


def selected(detection, omit=None):
    """Recompute the union with one optional criterion excluded."""
    return set().union(
        *(v for k, v in detection["flags"].items() if k not in ("bad_all", omit))
    )


def evaluate_record(cache, row):
    """Run the four paired conditions on one verified recording."""
    record = row["record"]
    subject, run = int(record[1:4]), int(record[5:])
    raw = load_record(verified_input(cache, row))
    changed, targets, amplitude = corrupt(raw, subject, run)
    results = {}
    for mode in MODES:
        strict = mode == "matlab_strict"
        results[mode] = {
            "control": detect(raw, strict),
            "corrupt": detect(changed, strict),
        }
    return {
        "record": record,
        "subject": subject,
        "run": run,
        "n_channels": len(raw.ch_names),
        "samples": int(raw.n_times),
        "targets": targets,
        "hf_amplitude_volts": amplitude,
        "modes": results,
    }


def count_mode(rows, mode, omit=None):
    """Calculate injected-target and paired non-target flag counts."""
    hits = dict.fromkeys(TYPES, 0)
    original_flags = 0
    originally_flagged_targets = 0
    jointly_unflagged = 0
    jointly_detected = 0
    new_non_targets = []
    unique_targets = 0
    unique_non_targets = 0
    skipped = 0
    for row in rows:
        targets = set(row["targets"].values())
        dets = row["modes"][mode]
        control = selected(dets["control"], omit)
        after = selected(dets["corrupt"], omit)
        common_unflagged = targets - set().union(
            *(selected(row["modes"][m]["control"]) for m in MODES)
        )
        jointly_unflagged += len(common_unflagged)
        jointly_detected += len(after & common_unflagged)
        originally_flagged_targets += len(control & targets)
        original_flags += len(control)
        for kind, channel in row["targets"].items():
            hits[kind] += channel in after
        new_non_targets.append(len((after - control) - targets))
        if omit:
            full = selected(dets["corrupt"])
            unique = full - after
            unique_targets += len(unique & targets)
            unique_non_targets += len(unique - targets)
        skipped += sum(not dets[c]["ransac_performed"] for c in ("control", "corrupt"))
    return {
        "targets": len(rows) * len(TYPES),
        "detected": sum(hits.values()),
        "by_type": hits,
        "original_control_flags": original_flags,
        "originally_flagged_targets": originally_flagged_targets,
        "jointly_control_unflagged": jointly_unflagged,
        "jointly_control_unflagged_detected": jointly_detected,
        "new_non_target_flags_total": sum(new_non_targets),
        "new_non_target_flags_mean_per_record": float(np.mean(new_non_targets)),
        "new_non_target_flags_median_per_record": float(np.median(new_non_targets)),
        "new_non_target_flags_per_record": new_non_targets,
        "unique_targets_removed_by_ablation": unique_targets,
        "unique_non_targets_removed_by_ablation": unique_non_targets,
        "ransac_not_performed_calls": skipped,
    }


def summarize(rows):
    """Compute the planned paired and ablation summaries."""
    if [r["record"] for r in rows] != list(RECORDS):
        raise ValueError("Full summary requires every planned record in order")
    output = {
        "n_records": len(rows),
        "n_subjects": len(SUBJECTS),
        "n_samples_per_channel": sum(r["samples"] for r in rows),
        "n_detector_calls": 4 * len(rows),
        "default": count_mode(rows, "default"),
        "matlab_strict": count_mode(rows, "matlab_strict"),
        "default_without_psd_union": count_mode(rows, "default", "bad_by_psd"),
        "default_without_ransac_union": count_mode(rows, "default", "bad_by_ransac"),
        "strict_without_ransac_union": count_mode(
            rows, "matlab_strict", "bad_by_ransac"
        ),
    }
    diffs = []
    for subject in SUBJECTS:
        values = []
        for row in rows:
            if row["subject"] != subject:
                continue
            targets = set(row["targets"].values())
            a, b = (selected(row["modes"][m]["corrupt"]) for m in MODES)
            values.append((len(a & targets) - len(b & targets)) / len(targets))
        assert len(values) == 2
        diffs.append(float(np.mean(values)))
    rng = np.random.default_rng(198716)
    means = rng.choice(diffs, size=(10000, len(SUBJECTS)), replace=True).mean(axis=1)
    output["paired_detection_difference"] = {
        "default_minus_strict": float(np.mean(diffs)),
        "subject_differences": diffs,
        "bootstrap_percentile_95": np.quantile(means, [0.025, 0.975]).tolist(),
    }
    return output


def main():
    """Evaluate every record, or check deterministic labels on a fixed subset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat-control", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    mne.set_log_level("ERROR")
    inputs = json.loads((HERE / "inputs.json").read_text())["records"]
    assert [row["record"] for row in inputs] == list(RECORDS)
    if args.repeat_control:
        # A pre-specified first/last-record replay.
        inputs = [inputs[0], inputs[-1]]
    rows = []
    for row in inputs:
        print("Evaluating", row["record"], flush=True)
        rows.append(evaluate_record(args.cache, row))
        # Keep partial results if a record fails; only a full run emits summary.
        write_json(args.out / "records.json", rows)
    versions = {
        package: importlib.metadata.version(package)
        for package in ("numpy", "scipy", "mne", "pyprep", "psutil")
    }
    write_json(
        args.out / "versions.json", {"python": platform.python_version(), **versions}
    )
    if not args.repeat_control:
        write_json(args.out / "summary.json", summarize(rows))


if __name__ == "__main__":
    main()
