"""Evaluate the saved single-seed timescale grid without changing model selection."""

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

from fvm.occlusion_data import cache_occlusion_split
from fvm.occlusion_experiment import evaluate_gap
from fvm.occlusion_models import build_occlusion_model


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def tensor_digest(data):
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(data[key].numpy().tobytes())
    return digest.hexdigest()


def move_support(support, model, action):
    """Transport a boolean record of prefix writes, without temporal decay."""
    shifts = model.velocities[None] - action[:, None]
    axis = torch.arange(model.world_size, device=support.device)
    rows = (axis[None, None, :, None] - shifts[:, :, 0, None, None]) % model.world_size
    cols = (axis[None, None, None, :] - shifts[:, :, 1, None, None]) % model.world_size
    indices = (rows * model.world_size + cols).flatten(-2)[:, :, None]
    flat = support.flatten(-2)
    return flat.gather(-1, indices.expand_as(flat)).reshape_as(support)


def distribution(values, floor):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"count": 0, "fraction_below_normalization_floor": None, "quantiles": None}
    require(np.isfinite(values).all() and (values >= 0).all(), "Invalid evidence intensity")
    return {
        "count": int(len(values)),
        "fraction_below_normalization_floor": float((values < floor).mean()),
        "quantiles": dict(zip(("min", "p01", "p05", "median", "p95", "max"),
                              np.quantile(values, [0, .01, .05, .5, .95, 1]).tolist())),
    }


@torch.no_grad()
def evidence_diagnostics(model, data, cfg, device):
    """Measure memory only on context-observed foreground with prefix-write support.

    Every velocity bank is a hypothesis, not an oracle velocity assignment.
    A separate boolean support field records whether any context image pixel
    was written along that bank's transported path. Background writes count:
    they are valid evidence that a visible cell was empty.
    """
    c, gap, floor = cfg["context_frames"], cfg["primary_gap"], 1e-6
    names = {"context_end": c - 1, "last_blind": c + gap - 1}
    accumulated = {name: {"bank_evidence": [], "total_evidence": [],
                           "known_pixels": 0, "bank_pairs": 0,
                           "supported_pairs": 0, "supported_pixels": 0,
                           "per_bank": [[] for _ in range(model.n_velocities)]}
                   for name in names}

    def record(name, state, support, known):
        _, evidence = model._summary(state)
        evidence, support = model._crop(evidence), model._crop(support)
        eligible = known[:, None] & support
        item = accumulated[name]
        item["bank_evidence"].append(evidence[eligible].cpu().numpy())
        pooled = evidence.sum(dim=1)
        pooled_eligible = known & support.any(dim=1)
        item["total_evidence"].append(pooled[pooled_eligible].cpu().numpy())
        item["known_pixels"] += int(known.sum())
        item["bank_pairs"] += int(known.sum()) * model.n_velocities
        item["supported_pairs"] += int(eligible.sum())
        item["supported_pixels"] += int(pooled_eligible.sum())
        for bank in range(model.n_velocities):
            item["per_bank"][bank].append(evidence[:, bank][eligible[:, bank]].cpu().numpy())

    offset = (model.world_size - model.patch_size) // 2
    for start in range(0, len(data["observation"]), cfg["batch_size"]):
        obs = data["observation"][start:start + cfg["batch_size"]].to(device)
        actions = data["action"][start:start + cfg["batch_size"]].to(device)
        known = data["known_foreground"][start:start + cfg["batch_size"]].to(device)
        state = model.init_state(len(obs), device)
        support = torch.zeros(len(obs), model.n_velocities, 1, model.world_size, model.world_size,
                              dtype=torch.bool, device=device)
        for t in range(c):
            state = model.observe(state, obs[:, t])
            support[..., offset:offset + model.patch_size, offset:offset + model.patch_size] = True
            if t < c - 1:
                state = model.advance(state, actions[:, t])
                support = move_support(support, model, actions[:, t])
        record("context_end", state, support, known[:, c - 1])
        for frame in range(c, c + gap):
            state = model.advance(state, actions[:, frame - 1])
            support = move_support(support, model, actions[:, frame - 1])
        record("last_blind", state, support, known[:, c + gap - 1])
    summaries, raw = {}, {}
    for name, item in accumulated.items():
        bank_values = np.concatenate(item["bank_evidence"])
        pooled_values = np.concatenate(item["total_evidence"])
        raw[f"{name}_supported_bank_evidence"] = bank_values
        raw[f"{name}_supported_total_evidence"] = pooled_values
        summaries[name] = {
            "frame_index": names[name], "normalization_floor": floor,
            "known_foreground_pixels": item["known_pixels"],
            "known_foreground_velocity_pairs": item["bank_pairs"],
            "prefix_supported_pairs": item["supported_pairs"],
            "prefix_supported_pixels": item["supported_pixels"],
            "supported_fraction_of_known_velocity_pairs": item["supported_pairs"] / item["bank_pairs"] if item["bank_pairs"] else None,
            "supported_bank_evidence": distribution(bank_values, floor),
            "supported_total_evidence_over_all_banks": distribution(pooled_values, floor),
            "per_velocity_bank": [{"velocity_dy_dx": velocity.tolist(),
                                   **distribution(np.concatenate(values), floor)}
                                  for velocity, values in zip(model.velocities.cpu(), item["per_bank"])],
        }
    return summaries, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/occlusion_20261019")
    parser.add_argument("--tuning-run", default="runs/occlusion_tuning_20261019")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    run, tuning = ROOT / args.run, ROOT / args.tuning_run
    cfg = read_json(run / "config.json")
    results = read_json(run / "results.json")
    require(len(results) == len(cfg["methods"]) * len(cfg["seeds"]), "Finish the formal experiment before sensitivity analysis")
    for name, expected in read_json(run / "source_hashes.json").items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, f"Frozen source changed: {name}")
    length = cfg["context_frames"] + max(cfg["test_gaps"]) + cfg["recovery_frames"]
    data = cache_occlusion_split(ROOT / "data" / "mnist", "test", cfg["test_episodes"], cfg, length)
    test_hash = tensor_digest(data)
    require(test_hash == read_json(run / "split_manifest.json")["test"]["sha256"], "Sensitivity test data differ")
    selection_records = read_json(tuning / "tuning_results.json")
    output = run / "timescale_sensitivity"
    output.mkdir(exist_ok=True)
    report = {
        "scope": "Mechanism diagnosis using the eight existing tuning checkpoints from one fixed training seed; separate from the five-seed formal comparison.",
        "selection_rule": "The formal single-scale models retain the timescale selected by minimum short-gap validation error. Long-gap scores do not change any selected model.",
        "tuning_seed": cfg["tuning_seed"], "test_episodes": cfg["test_episodes"],
        "test_sha256": test_hash, "device": str(device),
        "evidence_population": "Foreground pixels of context-observed objects, paired with velocity hypotheses that have a transported record of at least one prefix write. All nine hypotheses are included; they are not true-velocity labels.",
        "evidence_interpretation": "Per-bank evidence below 1e-6 activates the feature-normalization floor. Total evidence below 1e-6 activates the intensity-normalization floor. Unwritten paths are counted separately and excluded from the evidence distributions.",
        "records": [],
    }
    for method, key in (("single", "single_timescale"), ("single_matched", "matched_single_timescale")):
        short_records = [item for item in selection_records if item["method"] == method]
        winner = min(short_records, key=lambda item: item["short_validation"])
        require(winner["tau"] == cfg[key], f"Formal timescale differs from short-validation choice: {method}")
        for tau in cfg["timescale_candidates"]:
            label = f"{method}_tau{tau:g}"
            checkpoint_path = tuning / label / "model.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            require(checkpoint["method"] == method and checkpoint["seed"] == cfg["tuning_seed"], "Tuning checkpoint identity differs")
            require(checkpoint["config"][key] == tau, "Tuning checkpoint timescale differs")
            model = build_occlusion_model(method, checkpoint["config"], device)
            model.load_state_dict(checkpoint["weights"])
            model.eval()
            record = {"method": method, "tau": tau, "seed": cfg["tuning_seed"],
                      "selected_by_short_validation": tau == cfg[key],
                      "short_validation_weighted_mse": next(item["short_validation"] for item in short_records if item["tau"] == tau),
                      "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(), "gaps": {}}
            for gap in cfg["test_gaps"]:
                scores, arrays = evaluate_gap(model, data, cfg, gap, device, examples=4)
                record["gaps"][str(gap)] = scores
                np.savez_compressed(output / f"{label}_gap{gap}.npz", **arrays)
            diagnostic, raw = evidence_diagnostics(model, data, cfg, device)
            record["evidence_diagnostic"] = diagnostic
            np.savez_compressed(output / f"{label}_evidence.npz", **raw)
            report["records"].append(record)
            (run / "timescale_sensitivity.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            print(json.dumps({"evaluated": label, "selected_by_short_validation": record["selected_by_short_validation"],
                              "long_gap_tail_wmse": record["gaps"][str(cfg["primary_gap"])]["blind_tail_weighted_mse"]}), flush=True)
            del model
    print(json.dumps({"complete": True, "checkpoints": len(report["records"])}), flush=True)


if __name__ == "__main__":
    main()
