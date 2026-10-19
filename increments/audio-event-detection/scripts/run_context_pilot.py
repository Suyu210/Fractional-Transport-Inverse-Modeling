"""Five-fold, causal history-availability pilot; no fractional-memory claim.

All contexts discard the first 30 seconds. Hyperparameters, thresholds, and
short/long context selection use validation recordings only. Missing classes
outside each scene's annotation vocabulary are masked rather than negatives.
"""
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "2"

import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy

PROJECT = Path(__file__).resolve().parents[1]
CONTEXTS = (0, 1, 5, 15, 30)
WARMUP = 30
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
THRESHOLDS = np.round(np.arange(0.1, 0.9001, 0.05), 2)
SHARED_CLASSES = ("children voices", "footsteps", "people talking")
MODELS = tuple(f"H{h}" for h in CONTEXTS) + ("selected_short", "selected_long", "scene_prior")


def scene_of(recording: str) -> str:
    return recording.rsplit("_", 1)[0]


def context_features(x: np.ndarray, history: int, warmup: int = WARMUP) -> np.ndarray:
    """Current bin plus strictly earlier H-bin mean, at common timestamps."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Features must be a finite 2-D array")
    if history < 0 or history > warmup or len(x) <= warmup:
        raise ValueError("History must fit warmup and recording must exceed warmup")
    current = x[warmup:]
    past = np.zeros_like(current)
    if history:
        sums = np.vstack((np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)))
        ends = np.arange(warmup, len(x))
        past = (sums[ends] - sums[ends - history]) / history
    return np.concatenate((current, past), axis=1)


def validate_folds(folds: dict, expected: set[str]) -> None:
    if len(folds) != 5:
        raise ValueError("Exactly five official folds are required")
    all_test = []
    for name, fold in folds.items():
        groups = []
        for part in ("train", "val", "test"):
            entries = fold[part]
            if not entries or len(entries) != len(set(entries)):
                raise ValueError(f"Fold {name} has empty or duplicated {part} IDs")
            groups.append(set(entries))
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError(f"Recording leakage between partitions of fold {name}")
        if set.union(*groups) != expected:
            raise ValueError(f"Fold {name} does not partition the complete dataset")
        all_test.extend(fold["test"])
    if len(all_test) != len(expected) or set(all_test) != expected:
        raise ValueError("Every recording must occur in exactly one test partition")


def read_annotations(paths: list[Path]) -> tuple[dict, dict]:
    annotations, scene_classes = {}, {}
    for path in paths:
        if path.stem in annotations:
            raise ValueError(f"Duplicate annotation ID: {path.stem}")
        rows = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            start, end, label, value = line.split("\t")
            start, end, value = float(start), float(end), float(value)
            if abs(start - round(start)) > 1e-5 or abs(end - start - 1) > 1e-5:
                raise ValueError(f"Expected one-second aligned annotations: {path.name}")
            if value < -1e-6 or value > 1 + 1e-6 or not np.isfinite(value):
                raise ValueError(f"Invalid soft target in {path.name}: {value}")
            rows.append((int(round(start)), label, value))
            scene_classes.setdefault(scene_of(path.stem), set()).add(label)
        if not rows:
            raise ValueError(f"Empty annotations: {path}")
        annotations[path.stem] = rows
    return annotations, scene_classes


def label_arrays(rows: list, n_bins: int, classes: list[str], offered: set[str]) -> tuple[np.ndarray, np.ndarray, int]:
    """Zero-fill sparse rows only within the known scene vocabulary."""
    index = {label: j for j, label in enumerate(classes)}
    y = np.zeros((n_bins, len(classes)), dtype=np.float64)
    mask = np.tile([label in offered for label in classes], (n_bins, 1))
    seen, clipped = set(), 0
    for second, label, value in rows:
        if second < 0 or second >= n_bins:
            raise ValueError("Annotation timestamp extends outside complete audio bins")
        if label not in index:
            continue
        key = (second, label)
        if key in seen:
            raise ValueError(f"Duplicate annotation cell: {key}")
        seen.add(key)
        clipped += int(value < 0 or value > 1)
        y[second, index[label]] = np.clip(value, 0, 1)
    return y, mask, clipped


def load_dataset(project: Path) -> tuple[dict, dict, list[str], dict]:
    metadata = project / "data/metadata"
    folds = json.loads((metadata / "splits.json").read_text(encoding="utf-8-sig"))["folds"]
    classes = json.loads((metadata / "classes.json").read_text(encoding="utf-8-sig"))["evaluation_labels"]
    if len(classes) != 11 or not set(SHARED_CLASSES).issubset(classes):
        raise ValueError("Expected the eleven official evaluation classes")
    paths = sorted((project / "data/raw/development_annotation").rglob("*.txt"))
    annotations, scene_classes = read_annotations(paths)
    expected = set(annotations)
    if len(expected) != 49:
        raise ValueError(f"Need all 49 annotations, found {len(expected)}")
    validate_folds(folds, expected)
    feature_paths = {}
    for path in sorted((project / "data/features").rglob("*.npz")):
        if path.stem in feature_paths:
            raise ValueError(f"Duplicate feature ID: {path.stem}")
        feature_paths[path.stem] = path
    if set(feature_paths) != expected:
        missing = sorted(expected - set(feature_paths))
        extra = sorted(set(feature_paths) - expected)
        raise ValueError(f"Feature set incomplete or mismatched; missing={missing}; extra={extra}")
    records, clips = {}, 0
    for recording in sorted(expected):
        with np.load(feature_paths[recording], allow_pickle=False) as data:
            x = data["x"].astype(np.float64)
            ends = data["end_times"].copy()
            feature_metadata = json.loads(str(data["metadata_json"]))
            fingerprint = str(data["wav_sha256"])
        if x.shape != (len(ends), 48) or len(x) <= WARMUP or not np.isfinite(x).all():
            raise ValueError(f"Invalid features: {recording}")
        if not np.array_equal(ends, np.arange(1, len(x) + 1)):
            raise ValueError(f"Nonconforming feature timestamps: {recording}")
        if feature_metadata["feature_version"] != "native_logmel_1s_v1":
            raise ValueError(f"Unexpected feature version: {recording}")
        scene = scene_of(recording)
        y, mask, count = label_arrays(annotations[recording], len(x), classes, scene_classes[scene])
        clips += count
        records[recording] = {"features": {h: context_features(x, h) for h in CONTEXTS},
            "y": y[WARMUP:], "mask": mask[WARMUP:], "end_times": ends[WARMUP:],
            "scene": scene, "wav_sha256": fingerprint}
    details = {"recordings": len(records), "retained_bins": sum(len(r["y"]) for r in records.values()),
        "clipped_evaluation_target_values": clips,
        "scene_offered_classes": {s: sorted(v) for s, v in scene_classes.items()},
        "source_wav_sha256": {name: r["wav_sha256"] for name, r in records.items()}}
    return records, folds, classes, details


def stack(records: dict, ids: list[str], history: int) -> tuple:
    return (np.concatenate([records[i]["features"][history] for i in ids]),
            np.concatenate([records[i]["y"] for i in ids]),
            np.concatenate([records[i]["mask"] for i in ids]))


def macro_brier(y: np.ndarray, prediction: np.ndarray, mask: np.ndarray, columns=None) -> float:
    columns = range(y.shape[1]) if columns is None else columns
    scores = [float(np.mean((prediction[mask[:, j], j] - y[mask[:, j], j]) ** 2))
              for j in columns if mask[:, j].any()]
    if not scores:
        raise ValueError("No observed target classes for metric")
    return float(np.mean(scores))


def macro_f1(y: np.ndarray, hard_prediction: np.ndarray, mask: np.ndarray) -> float:
    scores = []
    for j in range(y.shape[1]):
        active = mask[:, j]
        if not active.any():
            continue
        truth, guess = y[active, j] > 0.5, hard_prediction[active, j]
        tp = np.count_nonzero(truth & guess)
        denominator = np.count_nonzero(truth) + np.count_nonzero(guess)
        scores.append(2 * tp / denominator if denominator else 0.0)
    return float(np.mean(scores))


def select_thresholds(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> np.ndarray:
    chosen = np.empty(y.shape[1])
    for j in range(y.shape[1]):
        active = mask[:, j]
        if not active.any():
            raise ValueError(f"Validation has no available labels for class {j}")
        truth = y[active, j] > 0.5
        options = []
        for threshold in THRESHOLDS:
            guess = p[active, j] >= threshold
            denominator = np.count_nonzero(truth) + np.count_nonzero(guess)
            f1 = 2 * np.count_nonzero(truth & guess) / denominator if denominator else 0.0
            options.append((f1, -abs(threshold - 0.5), -threshold, threshold))
        chosen[j] = max(options)[-1]
    return chosen


def fit_ridge_candidates(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> list[dict]:
    """Mean squared loss + lambda*||w||^2; intercept is never penalized."""
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    normalized = (x - mean) / scale
    models = [{"mean": mean, "scale": scale, "w": np.zeros((x.shape[1], y.shape[1])),
               "b": np.zeros(y.shape[1]), "lambda": lam} for lam in LAMBDAS]
    for j in range(y.shape[1]):
        active = mask[:, j]
        if not active.any():
            raise ValueError(f"Training has no available labels for class {j}")
        xc, yc = normalized[active], y[active, j]
        xm, ym = xc.mean(axis=0), yc.mean()
        centered = xc - xm
        gram = centered.T @ centered / len(yc)
        rhs = centered.T @ (yc - ym) / len(yc)
        eigenvalues, basis = np.linalg.eigh(gram)
        projected = basis.T @ rhs
        for model in models:
            weights = basis @ (projected / (np.maximum(eigenvalues, 0) + model["lambda"]))
            model["w"][:, j] = weights
            model["b"][j] = ym - xm @ weights
    return models


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    return np.clip(((x - model["mean"]) / model["scale"]) @ model["w"] + model["b"], 0, 1)


def bootstrap_difference(delta: np.ndarray, seed: int = 20261012) -> dict:
    rng = np.random.default_rng(seed)
    samples = delta[rng.integers(0, len(delta), size=(1000, len(delta)))].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"mean_delta": float(delta.mean()), "ci95_low": float(low), "ci95_high": float(high),
            "resamples": 1000, "seed": seed,
            "interpretation": "Conditional descriptive recording bootstrap with fixed predictions; no refitting; overlapping training sets and label smoothing are not accounted for."}


def scene_prior(records: dict, train_ids: list[str], evaluation_ids: list[str]) -> dict:
    priors = {}
    for scene in sorted({records[i]["scene"] for i in evaluation_ids}):
        ids = [i for i in train_ids if records[i]["scene"] == scene]
        if not ids:
            raise ValueError(f"No training recording for scene prior: {scene}")
        y = np.concatenate([records[i]["y"] for i in ids])
        mask = np.concatenate([records[i]["mask"] for i in ids])
        denominator = mask.sum(axis=0)
        priors[scene] = np.divide((y * mask).sum(axis=0), denominator,
                                  out=np.zeros(y.shape[1]), where=denominator > 0)
    return {i: np.tile(priors[records[i]["scene"]], (len(records[i]["y"]), 1)) for i in evaluation_ids}


def run_pilot(records: dict, folds: dict, classes: list[str]) -> tuple:
    shared = [classes.index(c) for c in SHARED_CLASSES]
    per_record, fold_details, outputs = [], {}, []
    for fold_name in sorted(folds, key=int):
        fold = folds[fold_name]
        val_predictions, test_predictions, thresholds, choices = {}, {}, {}, {}
        for h in CONTEXTS:
            xt, yt, mt = stack(records, fold["train"], h)
            xv, yv, mv = stack(records, fold["val"], h)
            candidates = fit_ridge_candidates(xt, yt, mt)
            candidate_predictions = [predict(model, xv) for model in candidates]
            losses = [macro_brier(yv, pv, mv) for pv in candidate_predictions]
            best = int(np.argmin(losses))
            name = f"H{h}"
            model = candidates[best]
            val_predictions[name] = candidate_predictions[best]
            thresholds[name] = select_thresholds(yv, val_predictions[name], mv)
            test_predictions[name] = {i: predict(model, records[i]["features"][h]) for i in fold["test"]}
            choices[name] = {"context_seconds": h, "lambda": model["lambda"],
                             "validation_macro_class_brier": losses[best],
                             "thresholds": thresholds[name].tolist(),
                             "all_lambda_validation_brier": dict(zip(map(str, LAMBDAS), losses))}
        for name, options in (("selected_short", (1, 5)), ("selected_long", (15, 30))):
            h = min(options, key=lambda value: choices[f"H{value}"]["validation_macro_class_brier"])
            source = f"H{h}"
            choices[name] = dict(choices[source])
            thresholds[name] = thresholds[source]
            test_predictions[name] = test_predictions[source]
        prior_predictions = scene_prior(records, fold["train"], fold["val"] + fold["test"])
        prior_val = np.concatenate([prior_predictions[i] for i in fold["val"]])
        thresholds["scene_prior"] = select_thresholds(yv, prior_val, mv)
        test_predictions["scene_prior"] = {i: prior_predictions[i] for i in fold["test"]}
        choices["scene_prior"] = {"context_seconds": None, "lambda": None,
            "validation_macro_class_brier": macro_brier(yv, prior_val, mv),
            "thresholds": thresholds["scene_prior"].tolist(), "role": "scene metadata oracle diagnostic"}
        fold_details[fold_name] = choices
        for recording in fold["test"]:
            record = records[recording]
            predictions = np.stack([test_predictions[name][recording] for name in MODELS])
            hard = np.stack([test_predictions[name][recording] >= thresholds[name] for name in MODELS])
            for j, name in enumerate(MODELS):
                masked_error = (predictions[j] - record["y"]) ** 2
                per_record.append({"fold": fold_name, "recording": recording, "scene": record["scene"],
                    "model": name, "context_seconds": choices[name]["context_seconds"],
                    "lambda": choices[name]["lambda"], "n_bins": len(record["y"]),
                    "brier": float(masked_error[record["mask"]].mean()),
                    "shared3_brier": macro_brier(record["y"], predictions[j], record["mask"], shared),
                    "macro_f1": macro_f1(record["y"], hard[j], record["mask"])})
            outputs.append({"recording": recording, "fold": fold_name, "end_times": record["end_times"],
                            "y": record["y"], "mask": record["mask"], "p": predictions, "hard": hard})
        print(f"fold {fold_name}: short H{choices['selected_short']['context_seconds']}, long H{choices['selected_long']['context_seconds']}", flush=True)
    y = np.concatenate([o["y"] for o in outputs])
    mask = np.concatenate([o["mask"] for o in outputs])
    p = np.concatenate([o["p"] for o in outputs], axis=1)
    hard = np.concatenate([o["hard"] for o in outputs], axis=1)
    aggregate = {}
    for j, name in enumerate(MODELS):
        rows = [r for r in per_record if r["model"] == name]
        aggregate[name] = {"record_mean_masked_brier": float(np.mean([r["brier"] for r in rows])),
            "pooled_macro_class_brier": macro_brier(y, p[j], mask),
            "pooled_macro_f1": macro_f1(y, hard[j], mask),
            "record_mean_shared3_brier": float(np.mean([r["shared3_brier"] for r in rows]))}
    by_id = {(r["recording"], r["model"]): r for r in per_record}
    paired = []
    for recording in sorted(records):
        short, long = by_id[(recording, "selected_short")], by_id[(recording, "selected_long")]
        paired.append({"recording": recording, "scene": scene_of(recording), "fold": short["fold"],
            "short_context": short["context_seconds"], "long_context": long["context_seconds"],
            "short_brier": short["brier"], "long_brier": long["brier"],
            "delta_long_minus_short": long["brier"] - short["brier"],
            "shared3_delta": long["shared3_brier"] - short["shared3_brier"]})
    bootstrap = bootstrap_difference(np.array([r["delta_long_minus_short"] for r in paired]))
    short_score = aggregate["selected_short"]["record_mean_masked_brier"]
    long_score = aggregate["selected_long"]["record_mean_masked_brier"]
    relative = (short_score - long_score) / short_score if short_score else 0.0
    shared_delta = float(np.mean([r["shared3_delta"] for r in paired]))
    gate = {"relative_brier_improvement": relative, "minimum_relative_improvement": 0.02,
            "conditional_bootstrap": bootstrap, "shared3_mean_delta": shared_delta,
            "passed": bool(relative >= 0.02 and bootstrap["ci95_high"] < 0 and shared_delta <= 0),
            "interpretation": "Exploratory history-availability screen for this hand-crafted 48-mel plus linear probe only. Failure does not rule out useful long history for other front ends or models. Passing does not establish fractional advantage, exact event-boundary accuracy, or removal of annotation smoothing and scene confounding."}
    metrics = {"aggregate": aggregate, "folds": fold_details, "gate": gate}
    saved = {"predictions": p.astype(np.float32), "hard_predictions": hard,
        "targets": y.astype(np.float32), "mask": mask, "models": np.array(MODELS), "classes": np.array(classes),
        "end_times": np.concatenate([o["end_times"] for o in outputs]),
        "recording_ids": np.concatenate([np.repeat(o["recording"], len(o["y"])) for o in outputs]),
        "fold_ids": np.concatenate([np.repeat(o["fold"], len(o["y"])) for o in outputs])}
    return metrics, per_record, paired, saved


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(output: Path, metrics: dict, paired: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    scores = [metrics["aggregate"][f"H{h}"]["record_mean_masked_brier"] for h in CONTEXTS]
    axes[0].plot(CONTEXTS, scores, marker="o", color="#28618C")
    axes[0].set(xlabel="Strictly prior context (seconds)", ylabel="Record-mean masked Brier",
                title="Out-of-fold context comparison", xticks=CONTEXTS)
    delta = sorted(r["delta_long_minus_short"] for r in paired)
    axes[1].bar(range(len(delta)), delta, color=["#28618C" if d < 0 else "#C77837" for d in delta])
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set(xlabel="Held-out recording (ordered by difference)", ylabel="Long minus short Brier",
                title="Contexts selected on validation only")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(output / "context_pilot.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=PROJECT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    started, cpu_started = time.perf_counter(), time.process_time()
    records, folds, classes, dataset = load_dataset(args.project_dir)
    metrics, per_record, paired, predictions = run_pilot(records, folds, classes)
    metrics["dataset"] = dataset
    metrics["protocol"] = {"contexts_seconds": list(CONTEXTS), "warmup_seconds": WARMUP,
        "first_prediction_end_time_seconds": WARMUP + 1, "features_per_model": 96,
        "state_budget_note": "History buffers differ across H; this is not an equal-state or fractional comparison. H0's past block is zero and has only 48 varying inputs.",
        "label_mask": "Scene-level label vocabulary union; scene-unoffered classes excluded. Missing per-bin rows inside the scene vocabulary are zero-filled as a sparse-label export assumption.",
        "labels": "Soft consensus in [0,1]; hard target >0.5. Annotations aggregate overlapping 10-second tagging windows.",
        "score_comparability": "Custom scene-masked scores; Brier is squared error to soft consensus. These are not official DCASE-comparable scores.",
        "normalization": "Training-recording feature mean and standard deviation only, separately for each context and fold.",
        "lambda_selection": "Shared across classes, selected by validation pooled macro-class Brier.",
        "threshold_selection": "Per class on validation only, grid 0.10..0.90 step 0.05; F1 ties favor 0.5 then lower threshold.",
        "f1_zero_denominator": 0.0, "primary": "Equal-record average of per-record available-cell Brier.",
        "shared_classes": list(SHARED_CLASSES), "scene_prior": "Training-only scene-conditioned mean, with true scene metadata; oracle diagnostic, not a deployable model."}
    metrics["runtime"] = {"wall_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu_started, "python": sys.version,
        "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
        "linear_algebra_threads_requested": 2,
        "scope": "Loading, training, validation selection, and scoring; excludes feature extraction and output plotting. Not a real-time hardware benchmark."}
    output = args.output_dir or args.project_dir / "reports/context_pilot"
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(output / "per_record.csv", per_record)
    write_csv(output / "paired_record_differences.csv", paired)
    np.savez_compressed(output / "predictions.npz", **predictions)
    if not args.no_plot:
        plot_results(output, metrics, paired)
    print(json.dumps({"output": str(output), "gate": metrics["gate"], "runtime": metrics["runtime"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()


