"""Post-hoc error diagnostics for frozen out-of-fold context predictions.

The decomposition uses complete held-out recording/class residuals. It is an
algebraic description of frozen predictions, not a causal model, a correction
to predictions, or a revised gate. It does not remove scene confounding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ("H5", "H30", "scene_prior")


def analyze(source: Path) -> dict:
    with np.load(source, allow_pickle=False) as archive:
        all_models = archive["models"].tolist()
        classes = archive["classes"].tolist()
        predictions = archive["predictions"][[all_models.index(m) for m in MODEL_NAMES]].astype(np.float64)
        targets = archive["targets"].astype(np.float64)
        mask = archive["mask"].astype(bool)
        recording_ids = archive["recording_ids"].copy()
    if predictions.shape[1:] != targets.shape or mask.shape != targets.shape:
        raise ValueError("Prediction/target/mask shapes disagree")
    if len(recording_ids) != len(targets) or not np.isfinite(predictions).all() or not np.isfinite(targets).all():
        raise ValueError("Invalid prediction archive")
    records = sorted(set(recording_ids.tolist()))
    errors = predictions - targets[None, :, :]
    per_record, maximum_identity_error = {}, 0.0
    for recording in records:
        selected = recording_ids == recording
        available = mask[selected]
        count = int(available.sum())
        if count == 0:
            raise ValueError(f"No available labels for {recording}")
        by_model = {}
        for k, model in enumerate(MODEL_NAMES):
            residual = errors[k, selected]
            bias_component = variance_component = 0.0
            for j in range(len(classes)):
                values = residual[available[:, j], j]
                if not len(values):
                    continue
                mean_error = float(values.mean())
                squared_bias = mean_error ** 2
                centered_variance = float(np.mean((values - mean_error) ** 2))
                direct = float(np.mean(values ** 2))
                maximum_identity_error = max(maximum_identity_error, abs(direct - squared_bias - centered_variance))
                weight = len(values) / count
                bias_component += weight * squared_bias
                variance_component += weight * centered_variance
            primary = float(np.mean(residual[available] ** 2))
            maximum_identity_error = max(maximum_identity_error, abs(primary - bias_component - variance_component))
            by_model[model] = {"brier": primary, "squared_record_class_mean_error": bias_component,
                               "within_record_class_error_variance": variance_component}
        per_record[recording] = by_model
    aggregates = {}
    for model in MODEL_NAMES:
        aggregates[model] = {key: float(np.mean([per_record[r][model][key] for r in records]))
                              for key in ("brier", "squared_record_class_mean_error", "within_record_class_error_variance")}
        row = aggregates[model]
        maximum_identity_error = max(maximum_identity_error, abs(row["brier"] - row["squared_record_class_mean_error"] - row["within_record_class_error_variance"]))
    scene_summary = {}
    for scene in sorted({r.rsplit("_", 1)[0] for r in records}):
        ids = [r for r in records if r.rsplit("_", 1)[0] == scene]
        scores = {m: float(np.mean([per_record[r][m]["brier"] for r in ids])) for m in MODEL_NAMES}
        difference = np.array([per_record[r]["H30"]["brier"] - per_record[r]["H5"]["brier"] for r in ids])
        scene_summary[scene] = {"n_recordings": len(ids), "record_equal_primary_brier": scores,
            "delta_H30_minus_H5": scores["H30"] - scores["H5"],
            "relative_improvement_H30_over_H5": (scores["H5"] - scores["H30"]) / scores["H5"] if scores["H5"] else None,
            "H30_improved_recordings_over_H5": int(np.count_nonzero(difference < 0)),
            "H30_worse_recordings_than_H5": int(np.count_nonzero(difference > 0)),
            "H30_tied_recordings_with_H5": int(np.count_nonzero(difference == 0))}
    class_summary = {}
    for j, label in enumerate(classes):
        active = mask[:, j]
        if not active.any():
            raise ValueError(f"No available targets for {label}")
        scores = {m: float(np.mean(errors[k, active, j] ** 2)) for k, m in enumerate(MODEL_NAMES)}
        class_summary[label] = {"n_available_cells": int(active.sum()),
            "n_available_recordings": len(set(recording_ids[active].tolist())),
            "pooled_masked_brier": scores, "delta_H30_minus_H5": scores["H30"] - scores["H5"]}
    improvement = aggregates["H5"]["brier"] - aggregates["H30"]["brier"]
    mean_error_improvement = aggregates["H5"]["squared_record_class_mean_error"] - aggregates["H30"]["squared_record_class_mean_error"]
    variance_improvement = aggregates["H5"]["within_record_class_error_variance"] - aggregates["H30"]["within_record_class_error_variance"]
    improvement_identity_error = abs(improvement - mean_error_improvement - variance_improvement)
    if maximum_identity_error > 1e-12 or improvement_identity_error > 1e-12:
        raise ArithmeticError("MSE decomposition identity failed")
    return {"schema_version": 1, "analysis_status": "post-hoc exploratory",
        "source": {"file": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                   "precision": "float64 recomputation from stored float32 predictions and targets; this cannot recover pre-save float64 precision"},
        "scope": {"models": list(MODEL_NAMES), "recordings": len(records), "retained_time_bins": len(targets),
            "metrics": "Custom masked squared error to soft annotator consensus; not official DCASE-comparable scores.",
            "primary_weighting": "Within each recording, equal weight per available time/class cell; then equal weight per recording.",
            "class_weighting": "For each class, pool all available time cells across recordings; this differs from the primary weighting.",
            "decomposition": "For each recording and available class, mean(e^2) = mean(e)^2 + mean((e-mean(e))^2), where e=prediction-target. Weight class components by available cell count within recording, then average recordings equally.",
            "limitations": "Full held-out recording statistics are used solely for post-hoc decomposition. No predictions are corrected. This is not a new causal model, does not exclude scene confounding or annotation smoothing, and does not change the frozen P0 gate. The variance term describes time-varying prediction errors, not proof of learned temporal dynamics."},
        "by_scene": scene_summary, "by_class": class_summary,
        "primary_decomposition": {"by_model": aggregates,
            "H5_to_H30_improvement": {"total_brier_reduction": improvement,
                "reduction_from_squared_mean_error": mean_error_improvement,
                "reduction_from_centered_error_variance": variance_improvement,
                "squared_mean_error_share_of_net_improvement": mean_error_improvement / improvement if improvement else None,
                "centered_variance_share_of_net_improvement": variance_improvement / improvement if improvement else None,
                "share_interpretation": "Algebraic contributions to the net difference; signed shares may be negative or exceed one."},
            "maximum_absolute_identity_error": maximum_identity_error,
            "absolute_improvement_identity_error": improvement_identity_error}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=PROJECT / "reports/context_pilot/predictions.npz")
    parser.add_argument("--output", type=Path, default=PROJECT / "reports/context_diagnostics.json")
    args = parser.parse_args()
    report = analyze(args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "primary_decomposition": report["primary_decomposition"],
                      "scene_improved_counts": {s: [r["H30_improved_recordings_over_H5"], r["n_recordings"]] for s, r in report["by_scene"].items()}}, indent=2))


if __name__ == "__main__":
    main()
