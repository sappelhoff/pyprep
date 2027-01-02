#!/usr/bin/env python3
"""Independently reconstruct headline counts from released per-record flags."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    """Check completeness and recalculate all published count summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    records = json.loads((args.results / "records.json").read_text())
    summary = json.loads((args.results / "summary.json").read_text())
    expected_ids = [f"S{s:03}R{r:02}" for s in range(1, 101, 9) for r in (1, 2)]
    assert [record["record"] for record in records] == expected_ids
    assert summary["n_records"] == 24 and summary["n_subjects"] == 12
    assert summary["n_detector_calls"] == 96
    assert sum(r["samples"] for r in records) == summary["n_samples_per_channel"]
    all_modes = ("default", "matlab_strict")
    configurations = (
        ("default", "default", None),
        ("matlab_strict", "matlab_strict", None),
        ("default_without_psd_union", "default", "bad_by_psd"),
        ("default_without_ransac_union", "default", "bad_by_ransac"),
        ("strict_without_ransac_union", "matlab_strict", "bad_by_ransac"),
    )
    for record in records:
        assert record["n_channels"] == 64 and record["samples"] == 9600
        assert len(record["targets"]) == len(set(record["targets"].values())) == 5
        for mode in all_modes:
            for condition in ("control", "corrupt"):
                flags = record["modes"][mode][condition]["flags"]
                assert set(flags["bad_all"]) == {
                    ch
                    for key, channels in flags.items()
                    if key != "bad_all"
                    for ch in channels
                }

    for label, mode, omitted in configurations:
        by_type = {}
        count = baseline = originally_flagged = clean_target_total = 0
        clean_target_hits = unique_targets = unique_other = skipped = 0
        extra = []
        for record in records:
            flags = record["modes"][mode]
            target_names = set(record["targets"].values())

            def include(channel, condition, flags=flags, omitted=omitted):
                record_flags = flags[condition]["flags"]
                if not omitted:
                    return channel in record_flags["bad_all"]
                return any(
                    channel in names
                    for key, names in record_flags.items()
                    if key not in ("bad_all", omitted)
                )

            baseline_set = flags["control"]["flags"]["bad_all"]
            after_set = flags["corrupt"]["flags"]["bad_all"]
            baseline += sum(include(ch, "control") for ch in baseline_set)
            extra.append(
                sum(
                    include(ch, "corrupt") and not include(ch, "control")
                    for ch in after_set
                    if ch not in target_names
                )
            )
            for kind, channel in record["targets"].items():
                found = include(channel, "corrupt")
                by_type[kind] = by_type.get(kind, 0) + found
                count += found
                originally_flagged += include(channel, "control")
                allowed = all(
                    channel not in record["modes"][m]["control"]["flags"]["bad_all"]
                    for m in all_modes
                )
                clean_target_total += allowed
                clean_target_hits += allowed and found
            removed = [ch for ch in after_set if not include(ch, "corrupt")]
            unique_targets += sum(ch in target_names for ch in removed)
            unique_other += sum(ch not in target_names for ch in removed)
            skipped += sum(
                not flags[c]["ransac_performed"] for c in ("control", "corrupt")
            )
        result = summary[label]
        assert result["targets"] == 120
        assert result["detected"] == count and result["by_type"] == by_type
        assert result["original_control_flags"] == baseline
        assert result["originally_flagged_targets"] == originally_flagged
        assert result["jointly_control_unflagged"] == clean_target_total
        assert result["jointly_control_unflagged_detected"] == clean_target_hits
        assert result["new_non_target_flags_per_record"] == extra
        assert result["new_non_target_flags_total"] == sum(extra)
        assert result["new_non_target_flags_mean_per_record"] == np.mean(extra)
        assert result["new_non_target_flags_median_per_record"] == np.median(extra)
        assert result["unique_targets_removed_by_ablation"] == unique_targets
        assert result["unique_non_targets_removed_by_ablation"] == unique_other
        assert result["ransac_not_performed_calls"] == skipped
    counts = summary["default"]["detected"] - summary["matlab_strict"]["detected"]
    paired = summary["paired_detection_difference"]
    np.testing.assert_allclose(paired["default_minus_strict"], counts / 120)
    subject_values = []
    for subject in range(1, 101, 9):
        total = 0
        for row in records:
            if row["subject"] == subject:
                for target in row["targets"].values():
                    total += int(
                        target in row["modes"]["default"]["corrupt"]["flags"]["bad_all"]
                    )
                    total -= int(
                        target
                        in row["modes"]["matlab_strict"]["corrupt"]["flags"]["bad_all"]
                    )
        subject_values.append(total / 10)
    np.testing.assert_allclose(subject_values, paired["subject_differences"])
    rng = np.random.default_rng(198716)
    draw = rng.integers(0, 12, size=(10000, 12))
    means = np.array(subject_values)[draw].mean(axis=1)
    np.testing.assert_allclose(
        np.quantile(means, [0.025, 0.975]), paired["bootstrap_percentile_95"]
    )
    print(
        "PASS: 24 records, 96 detector calls, 120 targets and all five count summaries"
    )


if __name__ == "__main__":
    main()
