"""Causal training and held-out evaluation for the visual-memory pilot."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from fvm.data import MNISTWorldDataset, WorldConfig
from fvm.models import build_model, state_nbytes


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict_future(model, context_observation, actions, horizon, return_context=False):
    """Accept observed prefix only. Future actions are known intervention inputs.

    action[t] moves the camera from time t to t+1. The first returned frame
    is at time context_length. No target tensor enters the recurrent model.
    """
    batch, context = context_observation.shape[:2]
    if context < 1 or horizon < 1:
        raise ValueError("context and horizon must be positive")
    if actions.shape[1] < context + horizon - 1:
        raise ValueError("one camera action is required per predicted transition")
    state = model.init_state(batch, context_observation.device)
    context_predictions = []
    for t in range(context):
        state = model.observe(state, context_observation[:, t])
        state = model.advance(state, actions[:, t])
        prediction = model.read(state)
        if return_context and t < context - 1:
            context_predictions.append(prediction)
    predictions = [prediction]
    for k in range(1, horizon):
        state = model.advance(state, actions[:, context + k - 1])
        predictions.append(model.read(state))
    future = torch.stack(predictions, dim=1)
    prefix = torch.stack(context_predictions, dim=1) if context_predictions else None
    return future, prefix, state


def weighted_mse(prediction, target, threshold=0.15, foreground_weight=5.0):
    weight = 1.0 + (foreground_weight - 1.0) * (target > threshold).float()
    dims = tuple(range(1, prediction.ndim))
    # Each episode carries equal weight even when its foreground coverage differs.
    per_episode = ((prediction - target).square() * weight).sum(dims) / weight.sum(dims)
    return per_episode.mean()


def pixel_metrics(prediction, target, threshold=0.15, foreground_weight=5.0):
    """Return [episode, horizon] metrics; labels are used only for scoring."""
    err = (prediction - target).square()
    fg = target > threshold
    bg = ~fg
    dims = (-3, -2, -1)
    weights = 1 + (foreground_weight - 1) * fg.float()
    result = {
        "mse": err.mean(dims),
        "weighted_mse": (err * weights).sum(dims) / weights.sum(dims),
        "foreground_mse": torch.where(fg.sum(dims) > 0,
                                       (err * fg).sum(dims) / fg.sum(dims).clamp_min(1),
                                       torch.full_like(err.mean(dims), float("nan"))),
        "background_mse": (err * bg).sum(dims) / bg.sum(dims).clamp_min(1),
    }
    pred_fg = prediction > threshold
    intersection = (fg & pred_fg).sum(dims)
    union = (fg | pred_fg).sum(dims)
    result["iou"] = torch.where(union > 0, intersection / union.clamp_min(1), torch.ones_like(union, dtype=torch.float32))
    return result


def cache_split(root, split, count, cfg, length):
    dataset = MNISTWorldDataset(
        root=root / "data" / "mnist", split=split, n_episodes=count,
        config=WorldConfig(world_size=cfg["world_size"], patch_size=cfg["patch_size"],
                           sprite_size=cfg["sprite_size"], n_objects=cfg["n_objects"],
                           sequence_length=length), seed=cfg["data_seed"],
        include_world=False,
    )
    observations, actions = [], []
    for i in range(count):
        item = dataset[i]
        observations.append(item["observation"])
        actions.append(item["action"])
    return {"observation": torch.stack(observations), "action": torch.stack(actions)}


def get_batch(data, indices, device):
    return {key: value[indices].to(device, non_blocking=False) for key, value in data.items()}


def make_model(method, cfg, device):
    return build_model(method, world_size=cfg["world_size"], patch_size=cfg["patch_size"],
                       channels=cfg["channels"], modes=cfg["modes"]).to(device)


@torch.no_grad()
def evaluate(model, data, cfg, device, horizon, save_examples=0):
    model.eval()
    context = cfg["context_frames"]
    arrays = {}
    examples = []
    batch_size = cfg["batch_size"]
    for first in range(0, len(data["observation"]), batch_size):
        batch = get_batch(data, slice(first, first + batch_size), device)
        prediction, _, _ = predict_future(model, batch["observation"][:, :context], batch["action"], horizon)
        target = batch["observation"][:, context:context + horizon]
        metrics = pixel_metrics(prediction, target, cfg["foreground_threshold"], cfg["foreground_weight"])
        for key, value in metrics.items():
            arrays.setdefault(key, []).append(value.cpu().numpy())
        if first < save_examples:
            examples.append(prediction[: min(batch_size, save_examples - first)].cpu().numpy())
    arrays = {key: np.concatenate(value) for key, value in arrays.items()}
    summary = {key: float(np.nanmean(value)) for key, value in arrays.items()}
    return summary, arrays, np.concatenate(examples) if examples else None


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def measure_latency(model, cfg, device, repetitions=100):
    model.eval()
    state = model.init_state(1, device)
    patch = torch.zeros(1, 1, cfg["patch_size"], cfg["patch_size"], device=device)
    action = torch.tensor([[1, -1]], device=device)
    timings = []
    for i in range(repetitions + 20):
        synchronize(device)
        start = time.perf_counter()
        state = model.observe(state, patch)
        state = model.advance(state, action)
        model.read(state)
        synchronize(device)
        if i >= 20:
            timings.append((time.perf_counter() - start) * 1000)
    return {"batch1_update_read_p50_ms": float(np.percentile(timings, 50)),
            "batch1_update_read_p95_ms": float(np.percentile(timings, 95)),
            "batch1_update_read_p99_ms": float(np.percentile(timings, 99)),
            "state_bytes_per_episode": state_nbytes(state),
            "parameters": sum(p.numel() for p in model.parameters())}


def train_one(method, seed, cfg, train, validation, run_dir, device):
    seed_everything(seed)
    model = make_model(method, cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    trace, best_score, best_step, best_weights = [], float("inf"), 0, None
    start = time.perf_counter()
    context, horizon = cfg["context_frames"], cfg["train_horizon"]
    for step in range(1, cfg["train_steps"] + 1):
        model.train()
        indices = torch.randint(len(train["observation"]), (cfg["batch_size"],), generator=generator)
        batch = get_batch(train, indices, device)
        optimizer.zero_grad(set_to_none=True)
        prediction, prefix, _ = predict_future(model, batch["observation"][:, :context], batch["action"], horizon, return_context=True)
        target = batch["observation"][:, context:context + horizon]
        future_loss = weighted_mse(prediction, target, cfg["foreground_threshold"], cfg["foreground_weight"])
        prefix_loss = weighted_mse(prefix, batch["observation"][:, 1:context], cfg["foreground_threshold"], cfg["foreground_weight"])
        loss = future_loss + 0.25 * prefix_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % cfg["validation_every"] == 0 or step == cfg["train_steps"]:
            scores, _, _ = evaluate(model, validation, cfg, device, horizon)
            score = scores["weighted_mse"]
            trace.append({"step": step, "training_loss": float(loss.detach()), "validation": scores,
                          "elapsed_seconds": time.perf_counter() - start})
            if score < best_score:
                best_score, best_step = score, step
                best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            print(json.dumps({"method": method, "seed": seed, "step": step,
                              "train_loss": round(float(loss.detach()), 6), "val_wmse": round(score, 6),
                              "elapsed_s": round(time.perf_counter() - start, 1)}), flush=True)
    model.load_state_dict(best_weights)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    resource = measure_latency(model, cfg, device)
    resource.update({"training_and_validation_seconds": elapsed, "training_peak_allocated_bytes": peak})
    result = {"method": method, "seed": seed, "best_step": best_step,
              "best_validation_weighted_mse": best_score, "resources": resource, "trace": trace}
    folder = run_dir / f"{method}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": best_weights, "method": method, "seed": seed, "config": cfg}, folder / "model.pt")
    (folder / "training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return model, result, folder


def dataset_digest(data):
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(data[key].numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.json")
    parser.add_argument("--run", default="runs/pilot")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / args.config).read_text(encoding="utf-8"))
    if args.methods:
        cfg["methods"] = args.methods
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.steps:
        cfg["train_steps"] = args.steps
    if args.probe:
        cfg.update(train_episodes=16, val_episodes=8, test_episodes=8, train_steps=4, validation_every=4)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = root / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    environment = {"python": platform.python_version(), "torch": torch.__version__,
                   "numpy": np.__version__, "device": str(device),
                   "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                   "cpu_threads": torch.get_num_threads(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (run_dir / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    source_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                     for name in ["fvm/data.py", "fvm/models.py", "fvm/experiment.py"]}
    (run_dir / "source_hashes.json").write_text(json.dumps(source_hashes, indent=2), encoding="utf-8")
    print(json.dumps({"stage": "data", "config": cfg, "environment": environment}), flush=True)
    context, train_horizon, test_horizon = cfg["context_frames"], cfg["train_horizon"], cfg["test_horizon"]
    train = cache_split(root, "train", cfg["train_episodes"], cfg, context + train_horizon)
    val = cache_split(root, "val", cfg["val_episodes"], cfg, context + train_horizon)
    # Lock the test episodes before any model is fitted. No test metric selects a checkpoint.
    test = cache_split(root, "test", cfg["test_episodes"], cfg, context + test_horizon)
    manifest = {name: {"episodes": len(data["observation"]), "sha256": dataset_digest(data)}
                for name, data in [("train", train), ("validation", val), ("test", test)]}
    (run_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    np.savez_compressed(run_dir / "test_examples.npz", observation=test["observation"][:4].numpy(), action=test["action"][:4].numpy())
    results = []
    for method in cfg["methods"]:
        for seed in cfg["seeds"]:
            model, result, folder = train_one(method, seed, cfg, train, val, run_dir, device)
            scores, arrays, examples = evaluate(model, test, cfg, device, test_horizon, save_examples=4)
            result["test"] = scores
            result["test_horizon_bands"] = {
                f"{first+1}-{last}": {key: float(np.nanmean(value[:, first:last])) for key, value in arrays.items()}
                for first, last in [(0, 12), (12, 24), (24, test_horizon)] if last > first}
            np.savez_compressed(folder / "test_arrays.npz", **arrays, prediction=examples)
            (folder / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            results.append(result)
            (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(json.dumps({"finished": method, "seed": seed, "test": scores, "resources": result["resources"]}), flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    # Zero and latest-view references contain no learned parameters and use the same test targets.
    target = test["observation"][:, context:context + test_horizon]
    references = {}
    for name, prediction in [("zero", torch.zeros_like(target)),
                              ("last_view", test["observation"][:, context-1:context].expand_as(target))]:
        arrays = pixel_metrics(prediction, target, cfg["foreground_threshold"], cfg["foreground_weight"])
        references[name] = {key: float(value.nanmean()) for key, value in arrays.items()}
    (run_dir / "references.json").write_text(json.dumps(references, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
