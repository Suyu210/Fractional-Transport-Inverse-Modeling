"""Independently reproduce occlusion scores, checkpoint selection, and pairing."""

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

from fvm.data import identity_indices
from fvm.occlusion_data import cache_occlusion_split
from fvm.occlusion_models import build_occlusion_model


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def finite_mean(values):
    values = np.asarray(values, dtype=np.float64)
    good = np.isfinite(values)
    return float(values[good].mean()) if good.any() else None


def close(actual, expected, label, atol=1e-8, rtol=2e-6):
    if expected is None:
        require(actual is None, f"Expected unavailable metric: {label}")
    else:
        require(actual is not None, f"Unexpected unavailable metric: {label}")
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=label)


def tensor_digest(data):
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(data[key].numpy().tobytes())
    return digest.hexdigest()


def numpy_metrics(prediction, target, known, cfg):
    """Float64 metric calculations independent of the training implementation."""
    error = (prediction.astype(np.float64) - target.astype(np.float64)) ** 2
    foreground = target > cfg["foreground_threshold"]
    background = ~foreground
    axes = (-3, -2, -1)
    weights = 1 + (cfg["foreground_weight"] - 1) * foreground
    fg_count, known_count = foreground.sum(axis=axes), known.sum(axis=axes)
    fg_error = np.full(fg_count.shape, np.nan)
    known_error = np.full(known_count.shape, np.nan)
    np.divide((error * foreground).sum(axis=axes), fg_count,
              out=fg_error, where=fg_count > 0)
    np.divide((error * known).sum(axis=axes), known_count,
              out=known_error, where=known_count > 0)
    predicted_fg = prediction > cfg["foreground_threshold"]
    intersection = (foreground & predicted_fg).sum(axis=axes)
    union = (foreground | predicted_fg).sum(axis=axes)
    return {
        "mse": error.mean(axis=axes),
        "weighted_mse": (error * weights).sum(axis=axes) / weights.sum(axis=axes),
        "foreground_mse": fg_error,
        "background_mse": (error * background).sum(axis=axes) / np.maximum(background.sum(axis=axes), 1),
        "iou": np.where(union > 0, intersection / np.maximum(union, 1), 1.),
        "known_foreground_mse": known_error,
        "known_foreground_pixels": known_count,
    }


@torch.no_grad()
def independent_cpu_predictions(checkpoint, cfg, data, gap):
    """Walk calendar frames; read before any currently available image is written."""
    model = build_occlusion_model(checkpoint["method"], cfg, torch.device("cpu"))
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    obs, actions = data["observation"][:4], data["action"][:4]
    c, r = cfg["context_frames"], cfg["recovery_frames"]
    end = c + gap + r
    state = model.init_state(len(obs), "cpu")
    output = {"blind": [], "recovery": []}
    for frame in range(end):
        if frame:
            state = model.advance(state, actions[:, frame - 1])
        if frame >= c:
            phase = "blind" if frame < c + gap else "recovery"
            output[phase].append(model.read(state).numpy())
        if frame < end - 1 and (frame < c or frame >= c + gap):
            state = model.observe(state, obs[:, frame])
    return {key: np.stack(value, axis=1) for key, value in output.items()}


def derived_summary(arrays, cfg, gap):
    tail = min(cfg["primary_tail_frames"], gap)
    summary = {key: finite_mean(value) for key, value in arrays.items()
               if not key.startswith("prediction_") and not key.endswith("pixels")}
    summary.update({
        "blind_tail_weighted_mse": finite_mean(arrays["blind_weighted_mse"][:, -tail:]),
        "blind_tail_known_foreground_mse": finite_mean(arrays["blind_known_foreground_mse"][:, -tail:]),
        "last_blind_weighted_mse": finite_mean(arrays["blind_weighted_mse"][:, -1]),
        "reappearance_weighted_mse": finite_mean(arrays["recovery_weighted_mse"][:, 0]),
        "after_three_observations_weighted_mse": finite_mean(arrays["recovery_weighted_mse"][:, -1]),
        "known_foreground_frame_fraction": float((arrays["blind_known_foreground_pixels"] > 0).mean()),
        "known_foreground_tail_frame_fraction": float((arrays["blind_known_foreground_pixels"][:, -tail:] > 0).mean()),
    })
    return summary


def check_training_record(record, label):
    best = min(record["trace"], key=lambda item: item["validation"]["blind_weighted_mse"])
    require(best["step"] == record["best_step"], f"Checkpoint is not short-validation minimum: {label}")
    close(record["best_validation_weighted_mse"], best["validation"]["blind_weighted_mse"], label)


def check_tuning(path, cfg, formal_manifest):
    selected = read_json(path / "selected_config.json")
    records = read_json(path / "tuning_results.json")
    require(len(records) == 2 * len(cfg["timescale_candidates"]), "Tuning grid is incomplete")
    result = {}
    for method, key in (("single", "single_timescale"), ("single_matched", "matched_single_timescale")):
        candidates = [item for item in records if item["method"] == method]
        require([item["tau"] for item in candidates] == cfg["timescale_candidates"], "Tuning grid differs")
        winner = min(candidates, key=lambda item: item["short_validation"])
        require(cfg[key] == selected[key] == winner["tau"], f"Frozen timescale differs: {method}")
        for item in candidates:
            folder = path / f"{method}_tau{item['tau']:g}"
            record = read_json(folder / "training.json")
            check_training_record(record, folder.name)
            require(record["seed"] == cfg["tuning_seed"], "Tuning seed differs")
            close(record["best_validation_weighted_mse"], item["short_validation"], folder.name)
            checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            require(checkpoint["config"][key] == item["tau"], "Candidate timescale differs")
            require(checkpoint["config"]["validation_gap"] == cfg["validation_gap"], "Tuning gap differs")
        result[method] = winner
    tuning_manifest = read_json(path / "split_manifest.json")
    require("test" not in tuning_manifest, "Tuning unexpectedly materialized test data")
    for split in ("train", "validation"):
        require(tuning_manifest[split] == formal_manifest[split], f"Tuning data differ from formal run: {split}")
    return result


def paired_summary(cfg, all_arrays, results):
    """Report seed variation separately from a conditional episode bootstrap."""
    summary = {
        "primary_gap": cfg["primary_gap"], "primary_tail_frames": cfg["primary_tail_frames"],
        "training_seeds": cfg["seeds"], "test_episodes": cfg["test_episodes"],
        "difference_direction": "comparator minus fractional; positive favors fractional",
        "seed_uncertainty": "Per-seed paired differences and their sample SD; each seed is one training run.",
        "bootstrap_scope": "95% episode-bootstrap intervals conditional on these fixed training seeds; not training-seed confidence intervals.",
        "gaps": {},
    }
    indexed = {(item["method"], item["seed"]): item for item in results}
    rng = np.random.default_rng(1041901)
    indices = rng.integers(cfg["test_episodes"], size=(2000, cfg["test_episodes"]))
    for gap in cfg["test_gaps"]:
        tail = min(cfg["primary_tail_frames"], gap)
        gap_summary = {"methods": {}, "fractional_vs": {}}
        primary = {}
        for method in cfg["methods"]:
            arrays = [all_arrays[(method, seed, gap)] for seed in cfg["seeds"]]
            primary[method] = np.stack([item["blind_weighted_mse"][:, -tail:].mean(axis=1, dtype=np.float64)
                                        for item in arrays])
            records = [indexed[(method, seed)]["gaps"][str(gap)] for seed in cfg["seeds"]]
            metrics = {key: finite_mean([r[key] for r in records if r[key] is not None])
                       for key in records[0]}
            seed_scores = primary[method].mean(axis=1)
            gap_summary["methods"][method] = {
                "mean_metrics": metrics,
                "tail_wmse_per_seed": dict(zip(map(str, cfg["seeds"]), seed_scores.tolist())),
                "tail_wmse_seed_sd": float(seed_scores.std(ddof=1)) if len(seed_scores) > 1 else None,
            }
        fractional = primary["fractional"]
        for method in cfg["methods"]:
            if method == "fractional":
                continue
            comparator = primary[method]
            delta = comparator - fractional
            per_seed = delta.mean(axis=1)
            relative_seed = 100 * per_seed / comparator.mean(axis=1)
            episode_delta = delta.mean(axis=0)
            boot_delta = episode_delta[indices].mean(axis=1)
            episode_comparator = comparator.mean(axis=0)
            boot_relative = 100 * boot_delta / episode_comparator[indices].mean(axis=1)
            gap_summary["fractional_vs"][method] = {
                "tail_wmse_difference": float(delta.mean()),
                "tail_relative_improvement_percent": float(100 * delta.mean() / comparator.mean()),
                "per_seed_difference": dict(zip(map(str, cfg["seeds"]), per_seed.tolist())),
                "per_seed_relative_improvement_percent": dict(zip(map(str, cfg["seeds"]), relative_seed.tolist())),
                "paired_seed_difference_sd": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None,
                "seeds_favoring_fractional": int((per_seed > 0).sum()),
                "episodes_favoring_fractional_after_seed_average": int((episode_delta > 0).sum()),
                "conditional_episode_bootstrap_95pct_difference": np.quantile(boot_delta, [.025, .975]).tolist(),
                "conditional_episode_bootstrap_95pct_relative_percent": np.quantile(boot_relative, [.025, .975]).tolist(),
            }
        summary["gaps"][str(gap)] = gap_summary
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/occlusion_20261019")
    parser.add_argument("--tuning-run")
    parser.add_argument("--full-dataset-hashes", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = ROOT / args.run
    cfg, results = read_json(run / "config.json"), read_json(run / "results.json")
    expected = {(method, seed) for method in cfg["methods"] for seed in cfg["seeds"]}
    found = [(item["method"], item["seed"]) for item in results]
    require(len(found) == len(set(found)) and set(found) == expected, "Run is incomplete or duplicated")
    require(cfg["validation_gap"] <= max(cfg["train_gaps"]), "Validation exceeds the short-training interval")
    total_frames = cfg["context_frames"] + max(cfg["test_gaps"]) + cfg["recovery_frames"]
    require(total_frames <= cfg["world_size"], "Scored frames include a full-world period")
    for name, expected_hash in read_json(run / "source_hashes.json").items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected_hash,
                f"Frozen source changed: {name}")
    require(len(np.intersect1d(identity_indices("train"), identity_indices("validation"))) == 0,
            "MNIST training and validation identities overlap")
    manifest = read_json(run / "split_manifest.json")
    short = cfg["context_frames"] + max(max(cfg["train_gaps"]), cfg["validation_gap"]) + cfg["recovery_frames"]
    counts = {"train": cfg["train_episodes"], "validation": cfg["val_episodes"], "test": cfg["test_episodes"]}
    checked_splits, test = {}, None
    for split, count in counts.items():
        length = total_frames if split == "test" else short
        require(manifest[split]["episodes"] == count and manifest[split]["frames"] == length,
                f"Split dimensions differ: {split}")
        if split != "test" and not args.full_dataset_hashes:
            continue
        data = cache_occlusion_split(ROOT / "data" / "mnist", split, count, cfg, length)
        digest = tensor_digest(data)
        require(digest == manifest[split]["sha256"], f"Dataset hash differs: {split}")
        checked_splits[split] = digest
        if split == "test":
            test = data
    with np.load(run / "test_examples.npz") as examples:
        require(set(examples.files) == set(test), "Example fields differ")
        for key in test:
            np.testing.assert_array_equal(examples[key], test[key][:4].numpy())
    tuning = check_tuning(ROOT / args.tuning_run, cfg, manifest) if args.tuning_run else None
    checks, all_arrays = [], {}
    c, r = cfg["context_frames"], cfg["recovery_frames"]
    for result in results:
        method, seed = result["method"], result["seed"]
        label = f"{method}_seed{seed}"
        folder = run / label
        require(read_json(folder / "result.json") == result, f"Result index differs: {label}")
        training = read_json(folder / "training.json")
        require(all(result[key] == value for key, value in training.items()), f"Training record differs: {label}")
        check_training_record(result, label)
        checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        require(checkpoint["config"] == cfg and checkpoint["method"] == method and checkpoint["seed"] == seed,
                f"Checkpoint configuration differs: {label}")
        saved_model = build_occlusion_model(method, cfg, torch.device("cpu"))
        saved_model.load_state_dict(checkpoint["weights"])
        np.testing.assert_allclose(saved_model.spectrum_weights().detach().numpy(), result["spectrum_weights"], rtol=2e-6, atol=1e-8)
        np.testing.assert_allclose(saved_model.rho.numpy(), result["rho"], rtol=2e-6, atol=1e-8)
        require(sum(p.numel() for p in saved_model.parameters()) == result["resources"]["parameters"],
                f"Parameter count differs: {label}")
        state = saved_model.init_state(1, "cpu")
        require(sum(value.numel() * value.element_size() for value in state.values()) == result["resources"]["state_bytes_per_episode"],
                f"Persistent state count differs: {label}")
        del saved_model, state
        check = {"method": method, "seed": seed, "best_step": result["best_step"],
                 "checkpoint_sha256": hashlib.sha256((folder / "model.pt").read_bytes()).hexdigest(), "gaps": {}}
        for gap in cfg["test_gaps"]:
            with np.load(folder / f"gap{gap}.npz") as archive:
                arrays = {key: archive[key].copy() for key in archive.files}
            all_arrays[(method, seed, gap)] = arrays
            summary = derived_summary(arrays, cfg, gap)
            require(set(summary) == set(result["gaps"][str(gap)]), f"Summary fields differ: {label}/{gap}")
            for key, value in summary.items():
                close(result["gaps"][str(gap)][key], value, f"{label}/{gap}/{key}")
            cpu = independent_cpu_predictions(checkpoint, cfg, test, gap)
            phase_checks = {}
            for phase, start, length in (("blind", c, gap), ("recovery", c + gap, r)):
                prediction = arrays[f"prediction_{phase}"]
                require(prediction.shape == (min(4, cfg["test_episodes"]), length, 1, cfg["patch_size"], cfg["patch_size"]),
                        f"Prediction dimensions differ: {label}/{gap}/{phase}")
                require(np.isfinite(prediction).all() and prediction.min() >= 0 and prediction.max() <= 1,
                        f"Invalid predicted intensity: {label}/{gap}/{phase}")
                target = test["observation"][:4, start:start + length].numpy()
                known = test["known_foreground"][:4, start:start + length].numpy()
                all_known = test["known_foreground"][:, start:start + length].numpy()
                all_target = test["observation"][:, start:start + length].numpy()
                known_count = all_known.sum(axis=(-3, -2, -1))
                foreground_count = (all_target > cfg["foreground_threshold"]).sum(axis=(-3, -2, -1))
                np.testing.assert_array_equal(arrays[f"{phase}_known_foreground_pixels"], known_count)
                np.testing.assert_array_equal(np.isnan(arrays[f"{phase}_known_foreground_mse"]), known_count == 0)
                np.testing.assert_array_equal(np.isnan(arrays[f"{phase}_foreground_mse"]), foreground_count == 0)
                independently_scored = numpy_metrics(prediction, target, known, cfg)
                for key, values in independently_scored.items():
                    saved = arrays[f"{phase}_{key}"]
                    require(saved.shape == (cfg["test_episodes"], length), f"Metric dimensions differ: {label}/{gap}/{key}")
                    if key not in {"foreground_mse", "known_foreground_mse"}:
                        require(np.isfinite(saved).all(), f"Nonfinite metric: {label}/{gap}/{key}")
                    else:
                        require(not np.isinf(saved).any(), f"Infinite metric: {label}/{gap}/{key}")
                    np.testing.assert_allclose(values, saved[:4], rtol=2e-5, atol=1e-7, equal_nan=True)
                difference = cpu[phase].astype(np.float64) - prediction.astype(np.float64)
                max_difference = float(np.abs(difference).max())
                rms_difference = float(np.sqrt(np.mean(difference ** 2)))
                require(max_difference <= 5e-4 and rms_difference <= 2e-5,
                        f"CPU/GPU prediction disagreement: {label}/{gap}/{phase}, max={max_difference}, rms={rms_difference}")
                cpu_metrics = numpy_metrics(cpu[phase], target, known, cfg)
                bound = 2 * max_difference + max_difference ** 2 + 1e-7
                for key in ("mse", "weighted_mse", "foreground_mse", "background_mse", "known_foreground_mse"):
                    np.testing.assert_allclose(cpu_metrics[key], arrays[f"{phase}_{key}"][:4],
                                               rtol=0, atol=bound, equal_nan=True)
                phase_checks[phase] = {"cpu_prediction_max_abs_difference": max_difference,
                                       "cpu_prediction_rms_difference": rms_difference,
                                       "squared_error_perturbation_bound": bound}
            check["gaps"][str(gap)] = phase_checks
        checks.append(check)
        longest = all_arrays[(method, seed, max(cfg["test_gaps"]))]
        for gap in cfg["test_gaps"]:
            shorter = all_arrays[(method, seed, gap)]
            for key, value in shorter.items():
                if key.startswith("blind_") or key == "prediction_blind":
                    np.testing.assert_allclose(value, longest[key][:, :gap], rtol=2e-6, atol=1e-7, equal_nan=True,
                                               err_msg=f"Blind prefix differs across gaps: {label}/{gap}/{key}")
        print(json.dumps({"checked": label, "gaps": cfg["test_gaps"]}), flush=True)
    references = read_json(run / "references.json")
    for gap in cfg["test_gaps"]:
        target = test["observation"][:, c:c + gap].numpy()
        known = test["known_foreground"][:, c:c + gap].numpy()
        for name, prediction in (("zero", np.zeros_like(target)),
                                 ("last_view", np.broadcast_to(test["observation"][:, c - 1:c].numpy(), target.shape))):
            metrics = numpy_metrics(prediction, target, known, cfg)
            for key, values in metrics.items():
                if not key.endswith("pixels"):
                    close(references[str(gap)][name][key], finite_mean(values), f"reference/{gap}/{name}/{key}")
            close(references[str(gap)][name]["blind_tail_weighted_mse"],
                  finite_mean(metrics["weighted_mse"][:, -cfg["primary_tail_frames"]:]), f"reference/{gap}/{name}/tail")
    write_json(run / "independent_check.json", {"passed": True, "runs": len(results),
               "checked_split_hashes": checked_splits, "tuning_selection": tuning,
               "cpu_threads": 1, "examples_per_run_and_gap": min(4, cfg["test_episodes"]),
               "metric_recalculation": "Independent float64 NumPy calculations; independent calendar-frame CPU recurrence.",
               "checks": checks})
    write_json(run / "paired_summary.json", paired_summary(cfg, all_arrays, results))
    print(json.dumps({"passed": True, "runs": len(results), "gaps": cfg["test_gaps"]}), flush=True)


if __name__ == "__main__":
    main()
