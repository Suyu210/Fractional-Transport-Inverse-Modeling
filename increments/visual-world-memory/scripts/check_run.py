"""Recompute saved pilot results on CPU and summarize paired episode scores."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fvm.data import MNISTWorldDataset, WorldConfig
from fvm.models import build_model


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rebuild_split(cfg, split, count, length):
    data = MNISTWorldDataset(
        ROOT / "data" / "mnist", split, count,
        WorldConfig(world_size=cfg["world_size"], patch_size=cfg["patch_size"],
                    sprite_size=cfg["sprite_size"], n_objects=cfg["n_objects"],
                    sequence_length=length), seed=cfg["data_seed"],
    )
    examples = [data[i] for i in range(count)]
    return {key: torch.stack([item[key] for item in examples])
            for key in ("observation", "action")}


def tensor_digest(data):
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(data[key].numpy().tobytes())
    return digest.hexdigest()


def numpy_metrics(prediction, target, threshold, foreground_weight):
    """Independent float64 implementation of the published pixel metrics."""
    error = (prediction.astype(np.float64) - target.astype(np.float64)) ** 2
    foreground = target > threshold
    background = ~foreground
    axes = (-3, -2, -1)
    weights = 1 + (foreground_weight - 1) * foreground
    count = foreground.sum(axis=axes)
    fg_error = np.full(count.shape, np.nan, dtype=np.float64)
    np.divide((error * foreground).sum(axis=axes), count,
              out=fg_error, where=count > 0)
    predicted_foreground = prediction > threshold
    intersection = (foreground & predicted_foreground).sum(axis=axes)
    union = (foreground | predicted_foreground).sum(axis=axes)
    return {
        "mse": error.mean(axis=axes),
        "weighted_mse": (error * weights).sum(axis=axes) / weights.sum(axis=axes),
        "foreground_mse": fg_error,
        "background_mse": (error * background).sum(axis=axes) / np.maximum(background.sum(axis=axes), 1),
        "iou": np.where(union > 0, intersection / np.maximum(union, 1), 1.),
    }


@torch.no_grad()
def cpu_predictions(checkpoint, cfg, data):
    model = build_model(checkpoint["method"], world_size=cfg["world_size"],
                        patch_size=cfg["patch_size"], channels=cfg["channels"],
                        modes=cfg["modes"])
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    observations, actions = data["observation"][:4], data["action"][:4]
    context, horizon = cfg["context_frames"], cfg["test_horizon"]
    state = model.init_state(len(observations), "cpu")
    for t in range(context):
        state = model.observe(state, observations[:, t])
        if t < context - 1:
            state = model.advance(state, actions[:, t])
    predictions = []
    for h in range(horizon):
        state = model.advance(state, actions[:, context - 1 + h])
        predictions.append(model.read(state).numpy())
    return np.stack(predictions, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/pilot_20261014")
    parser.add_argument("--full-dataset-hashes", action="store_true",
                        help="Regenerate training and validation tensors as well as test tensors")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = ROOT / args.run
    cfg = read_json(run / "config.json")
    results = read_json(run / "results.json")
    expected = {(method, seed) for method in cfg["methods"] for seed in cfg["seeds"]}
    found = [(item["method"], item["seed"]) for item in results]
    require(len(found) == len(set(found)) and set(found) == expected,
            f"Run incomplete or duplicated: found {len(found)}, expected {len(expected)}")
    require(len(cfg["methods"]) == 6 and len(cfg["seeds"]) == 2,
            "This checker expects the declared six-method, two-seed pilot")
    source_hashes = read_json(run / "source_hashes.json")
    for name, expected_hash in source_hashes.items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected_hash,
                f"Frozen source changed: {name}")
    manifest = read_json(run / "split_manifest.json")
    lengths = {"train": cfg["context_frames"] + cfg["train_horizon"],
               "validation": cfg["context_frames"] + cfg["train_horizon"],
               "test": cfg["context_frames"] + cfg["test_horizon"]}
    counts = {"train": cfg["train_episodes"], "validation": cfg["val_episodes"],
              "test": cfg["test_episodes"]}
    for split, count in counts.items():
        require(manifest[split]["episodes"] == count, f"Split count differs: {split}")
    checked_splits = {}
    test = None
    for split in ("train", "validation", "test"):
        if split != "test" and not args.full_dataset_hashes:
            continue
        tensors = rebuild_split(cfg, split, counts[split], lengths[split])
        digest = tensor_digest(tensors)
        require(digest == manifest[split]["sha256"], f"Dataset hash differs: {split}")
        checked_splits[split] = digest
        if split == "test":
            test = tensors
    with np.load(run / "test_examples.npz") as examples:
        for key in ("observation", "action"):
            np.testing.assert_array_equal(examples[key], test[key][:4].numpy())
    context, horizon = cfg["context_frames"], cfg["test_horizon"]
    target = test["observation"][:, context:context + horizon].numpy()
    metric_options = (cfg["foreground_threshold"], cfg["foreground_weight"])
    by_method = {method: [] for method in cfg["methods"]}
    checks = []
    for result in results:
        method, seed = result["method"], result["seed"]
        folder = run / f"{method}_seed{seed}"
        require(read_json(folder / "result.json") == result, f"Result index differs: {folder.name}")
        training = read_json(folder / "training.json")
        require(training["trace"] == result["trace"], f"Training trace differs: {folder.name}")
        best = min(result["trace"], key=lambda item: item["validation"]["weighted_mse"])
        require(result["best_step"] == best["step"], f"Checkpoint step is not validation minimum: {folder.name}")
        require(result["best_validation_weighted_mse"] == best["validation"]["weighted_mse"],
                f"Validation minimum differs: {folder.name}")
        checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        require(checkpoint["config"] == cfg and checkpoint["method"] == method and checkpoint["seed"] == seed,
                f"Checkpoint configuration differs: {folder.name}")
        with np.load(folder / "test_arrays.npz") as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        saved_prediction = arrays.pop("prediction")
        for key, values in arrays.items():
            require(values.shape == (cfg["test_episodes"], horizon), f"Metric dimensions differ: {folder.name}/{key}")
            if key != "foreground_mse":
                require(np.isfinite(values).all(), f"Nonfinite metric: {folder.name}/{key}")
            np.testing.assert_allclose(np.nanmean(values, dtype=np.float64), result["test"][key], rtol=2e-6, atol=1e-8)
            for start, stop in ((0, 12), (12, 24), (24, horizon)):
                label = f"{start+1}-{stop}"
                np.testing.assert_allclose(np.nanmean(values[:, start:stop], dtype=np.float64),
                                           result["test_horizon_bands"][label][key], rtol=2e-6, atol=1e-8)
        independently_scored = numpy_metrics(saved_prediction, target[:4], *metric_options)
        for key, values in independently_scored.items():
            np.testing.assert_allclose(values, arrays[key][:4], rtol=2e-5, atol=1e-7, equal_nan=True)
        cpu_prediction = cpu_predictions(checkpoint, cfg, test)
        pixel_difference = cpu_prediction.astype(np.float64) - saved_prediction.astype(np.float64)
        prediction_difference = float(np.max(np.abs(pixel_difference)))
        prediction_rms_difference = float(np.sqrt(np.mean(pixel_difference ** 2)))
        # CPU and cuDNN convolutions need not be bitwise identical. Require
        # agreement on the absolute [0,1] intensity scale and in aggregate;
        # record the actual differences instead of claiming exact reproduction.
        require(prediction_difference <= 5e-4 and prediction_rms_difference <= 2e-5,
                f"CPU/GPU prediction disagreement: {folder.name}, max={prediction_difference}, rms={prediction_rms_difference}")
        cpu_metrics = numpy_metrics(cpu_prediction, target[:4], *metric_options)
        # IoU changes discretely when a near-threshold pixel changes side across
        # CPU/GPU arithmetic; its saved-prediction calculation is checked above.
        # For predictions and labels in [0, 1], a prediction perturbation delta
        # changes each squared error by at most 2*delta + delta**2. All four
        # metrics are normalized positive averages, so the same bound applies.
        metric_bound = 2 * prediction_difference + prediction_difference ** 2 + 1e-7
        metric_differences = {"iou": float(np.max(np.abs(cpu_metrics["iou"] - arrays["iou"][:4])))}
        for key in ("mse", "weighted_mse", "foreground_mse", "background_mse"):
            np.testing.assert_allclose(cpu_metrics[key], arrays[key][:4], rtol=0, atol=metric_bound, equal_nan=True)
            metric_differences[key] = float(np.nanmax(np.abs(cpu_metrics[key] - arrays[key][:4])))
        checks.append({"method": method, "seed": seed, "best_step": best["step"],
                       "checkpoint_sha256": hashlib.sha256((folder / "model.pt").read_bytes()).hexdigest(),
                       "cpu_prediction_max_abs_difference": prediction_difference,
                       "cpu_prediction_rms_difference": prediction_rms_difference,
                       "cpu_metric_max_abs_differences": metric_differences,
                       "squared_error_perturbation_bound": metric_bound})
        by_method[method].append((seed, arrays))
    references = read_json(run / "references.json")
    for name, prediction in (("zero", np.zeros_like(target)),
                             ("last_view", np.broadcast_to(test["observation"][:, context-1:context].numpy(), target.shape))):
        metrics = numpy_metrics(prediction, target, *metric_options)
        for key, values in metrics.items():
            np.testing.assert_allclose(np.nanmean(values), references[name][key], rtol=2e-6, atol=1e-8)
    summary = {"primary_metric": "foreground-weighted MSE",
               "aggregation": "Mean over frames within each episode; average the two fixed training seeds within each episode; mean over episodes.",
               "paired_unit": "held-out episode after averaging the two training seeds",
               "uncertainty_scope": "Per-seed scores are reported separately. Episode win counts do not estimate training-seed uncertainty.",
               "test_episodes": cfg["test_episodes"], "training_seeds": cfg["seeds"],
               "methods": {}, "paired_comparisons": {}}
    episode_scores = {}
    for method, records in by_method.items():
        values = np.stack([arrays["weighted_mse"].astype(np.float64) for _, arrays in records])
        episode_scores[method] = values.mean(axis=(0, 2))
        summary["methods"][method] = {
            "weighted_mse": float(episode_scores[method].mean()),
            "per_seed_weighted_mse": {str(seed): float(arrays["weighted_mse"].mean(dtype=np.float64)) for seed, arrays in records},
            "horizon_bands": {f"{start+1}-{stop}": float(values[:, :, start:stop].mean())
                              for start, stop in ((0, 12), (12, 24), (24, horizon))},
        }
    proposed = episode_scores["fractional_aligned"]
    for method, comparator in episode_scores.items():
        if method == "fractional_aligned":
            continue
        difference = comparator - proposed
        summary["paired_comparisons"][f"fractional_aligned_vs_{method}"] = {
            "mean_error_reduction": float(difference.mean()),
            "relative_error_reduction_percent": float(100 * difference.mean() / comparator.mean()),
            "episodes_improved": int((difference > 0).sum()),
            "episodes_tied": int((difference == 0).sum()),
            "episodes_worsened": int((difference < 0).sum()),
        }
    verification = {"status": "passed", "device": "cpu", "cpu_threads": 1,
                    "runs_checked": len(checks), "recomputed_prediction_episodes_per_run": 4,
                    "cpu_gpu_prediction_tolerances": {"maximum_absolute": 5e-4, "rms": 2e-5},
                    "source_hashes": source_hashes, "regenerated_split_hashes": checked_splits,
                    "checks": checks}
    (run / "independent_check.json").write_text(json.dumps(verification, indent=2, allow_nan=False), encoding="utf-8")
    (run / "paired_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": "passed", "runs_checked": len(checks),
                      "regenerated_splits": list(checked_splits),
                      "paired_comparisons": summary["paired_comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
