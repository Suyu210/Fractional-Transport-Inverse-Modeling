"""Frozen-checkpoint sensitivity to the evidence denominator's numerical floor.

No training or checkpoint selection is performed. This supplementary diagnosis
does not replace the official results, which use the original 1e-6 floor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import MethodType

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fvm.occlusion_data import cache_occlusion_split
from fvm.occlusion_experiment import digest, evaluate_gap, finite_mean
from fvm.occlusion_models import build_occlusion_model


def _summary_with_floor(self, state):
    weights = self.spectrum_weights().float().view(1, self.modes, 1, 1, 1, 1)
    values = (state["values"] * weights).sum(dim=1)
    evidence = (state["evidence"] * weights).sum(dim=1)
    features = values / evidence.clamp_min(self.diagnostic_floor)
    return features, evidence


def _read_logits_with_floor(self, state):
    bank, features, evidence = self._bank_input(state)
    intensity = (features[:, :, :1] * evidence).sum(1) / evidence.sum(1).clamp_min(self.diagnostic_floor)
    base = intensity.clamp(0.01, 0.99)
    return torch.logit(base) + self.decoder(bank).float()


def set_evidence_floor(model, epsilon):
    """Change only the two denominator floors on this diagnostic instance."""
    if epsilon <= 0:
        raise ValueError("The evidence floor must be positive")
    model.diagnostic_floor = float(epsilon)
    model._summary = MethodType(_summary_with_floor, model)
    model.read_logits = MethodType(_read_logits_with_floor, model)


def self_test():
    """Small CPU-only check against the original methods and exact examples."""
    torch.set_num_threads(1)
    cfg = {"world_size": 8, "patch_size": 4, "channels": 1,
           "modes": 4, "single_timescale": 2.0}
    model = build_occlusion_model("single", cfg, "cpu").eval()
    state = model.init_state(2)
    state["evidence"][0].fill_(2e-8)
    state["evidence"][1].fill_(0.25)
    state["values"].copy_(state["evidence"] * 0.4)
    with torch.no_grad():
        original_summary = model._summary(state)
        original_logits = model.read_logits(state)
        original_weights = {k: v.clone() for k, v in model.state_dict().items()}
        set_evidence_floor(model, 1e-6)
        for original, patched in zip(original_summary, model._summary(state)):
            torch.testing.assert_close(original, patched, rtol=0, atol=0)
        torch.testing.assert_close(original_logits, model.read_logits(state), rtol=0, atol=0)
        original_confidence = model._bank_input(state)[0][:, 1::2].clone()
        set_evidence_floor(model, 1e-12)
        reduced_logits = model.read_logits(state)
        torch.testing.assert_close(reduced_logits[1], original_logits[1], rtol=0, atol=0)
        torch.testing.assert_close(reduced_logits[0].sigmoid(),
                                   torch.full_like(reduced_logits[0], 0.4), rtol=1e-6, atol=1e-7)
        assert not torch.allclose(reduced_logits[0], original_logits[0])
        torch.testing.assert_close(original_confidence, model._bank_input(state)[0][:, 1::2],
                                   rtol=0, atol=0)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, original_weights[key], rtol=0, atol=0)
    return {"passed": True, "device": "cpu", "threads": 1,
            "checks": ["original 1e-6 methods reproduced exactly",
                       "high-evidence prediction unchanged",
                       "low-evidence prediction restored to the synthetic intensity",
                       "evidence confidence unchanged", "learned state unchanged"]}


def check_reference(summary, arrays, folder):
    expected = json.loads((folder / "result.json").read_text(encoding="utf-8"))["gaps"]["32"]
    with np.load(folder / "gap32.npz") as saved:
        differences = {}
        for key, value in arrays.items():
            np.testing.assert_allclose(value, saved[key], rtol=1e-5, atol=1e-7, equal_nan=True,
                                       err_msg=f"Default-floor replay mismatch: {folder.name}/{key}")
            finite = np.isfinite(value) & np.isfinite(saved[key])
            differences[key] = float(np.abs(value[finite] - saved[key][finite]).max()) if finite.any() else None
    for key, value in summary.items():
        if value is None or expected[key] is None:
            if value != expected[key]:
                raise AssertionError(f"Missing-value mismatch: {folder.name}/{key}")
        else:
            np.testing.assert_allclose(value, expected[key], rtol=1e-5, atol=1e-7,
                                       err_msg=f"Default-floor summary mismatch: {folder.name}/{key}")
    return {"passed": True, "rtol": 1e-5, "atol": 1e-7, "max_absolute_array_difference": differences}


def per_episode_metrics(arrays):
    fields = {
        "blind_weighted_mse": arrays["blind_weighted_mse"],
        "blind_tail_weighted_mse": arrays["blind_weighted_mse"][:, -4:],
        "blind_known_foreground_mse": arrays["blind_known_foreground_mse"],
        "blind_tail_known_foreground_mse": arrays["blind_known_foreground_mse"][:, -4:],
        "reappearance_weighted_mse": arrays["recovery_weighted_mse"][:, :1],
        "after_three_observations_weighted_mse": arrays["recovery_weighted_mse"][:, -1:],
    }
    return [{"episode_index": i, **{key: finite_mean(value[i]) for key, value in fields.items()}}
            for i in range(len(arrays["blind_weighted_mse"]))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Completed official run directory, relative to the project or absolute")
    parser.add_argument("--output", help="Separate output directory; defaults to RUN/floor_diagnostic")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    if not args.run:
        parser.error("--run is required unless --self-test is used")
    torch.set_num_threads(args.threads)
    run = (ROOT / args.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if cfg["primary_gap"] != 32 or cfg["primary_tail_frames"] != 4 or cfg["recovery_frames"] != 4:
        raise ValueError("This diagnosis is defined for gap 32, four tail frames and four recovery predictions")
    if len(cfg["seeds"]) != 5:
        raise ValueError("Expected the five-seed formal experiment")
    expected_results = [run / f"{method}_seed{seed}" / "result.json"
                        for method in cfg["methods"] for seed in cfg["seeds"]]
    if not (run / "references.json").is_file() or not all(path.is_file() for path in expected_results):
        raise FileNotFoundError("Wait for every formal training/evaluation run and its references to finish")
    expected_hashes = json.loads((run / "source_hashes.json").read_text(encoding="utf-8"))
    for name, expected in expected_hashes.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source changed since the official run: {name}")
    folders = [(method, seed, run / f"{method}_seed{seed}")
               for method in ("single", "single_matched") for seed in cfg["seeds"]]
    for _, _, folder in folders:
        for name in ("model.pt", "result.json", "gap32.npz"):
            if not (folder / name).is_file():
                raise FileNotFoundError(f"Wait for the formal run to finish: {folder / name}")
    environment = json.loads((run / "environment.json").read_text(encoding="utf-8"))
    torch.backends.cudnn.benchmark = False
    for key, backend in (("cudnn_allow_tf32", torch.backends.cudnn),
                         ("matmul_allow_tf32", torch.backends.cuda.matmul)):
        if key in environment:
            backend.allow_tf32 = environment[key]
    length = cfg["context_frames"] + 32 + cfg["recovery_frames"]
    data = cache_occlusion_split(ROOT / "data" / "mnist", "test", cfg["test_episodes"], cfg, length)
    manifest = json.loads((run / "split_manifest.json").read_text(encoding="utf-8"))
    if digest(data) != manifest["test"]["sha256"]:
        raise ValueError("Regenerated test split differs from the official split")
    output = (ROOT / args.output).resolve() if args.output else run / "floor_diagnostic"
    if output == run or any(output == folder for _, _, folder in folders):
        raise ValueError("Use a separate diagnostic output directory")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "results.json"
    if destination.exists():
        raise FileExistsError(f"Diagnostic results already exist: {destination}")
    report = {
        "complete": False,
        "scope": "Frozen original-training checkpoints; numerical inference diagnosis only",
        "checkpoint_selection": "Unchanged official short-gap validation selection",
        "training_epsilon": 1e-6, "inference_epsilons": [1e-6, 1e-12], "gap": 32,
        "changes": "Only denominator floors in _summary and read_logits; confidence and output clipping preserved",
        "device": args.device, "cpu_threads": args.threads, "torch": torch.__version__,
        "test_split_sha256": digest(data),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runs": [],
    }
    device = torch.device(args.device)
    for method, seed, folder in folders:
        checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        if checkpoint["method"] != method or checkpoint["seed"] != seed or checkpoint["config"] != cfg:
            raise ValueError(f"Checkpoint identity/config mismatch: {folder.name}")
        model = build_occlusion_model(method, cfg, device)
        model.load_state_dict(checkpoint["weights"])
        set_evidence_floor(model, 1e-6)
        original, original_arrays = evaluate_gap(model, data, cfg, 32, device)
        replay = check_reference(original, original_arrays, folder)
        set_evidence_floor(model, 1e-12)
        reduced, reduced_arrays = evaluate_gap(model, data, cfg, 32, device)
        filename = f"{method}_seed{seed}_metrics.npz"
        np.savez_compressed(output / filename,
                            **{f"original_{k}": v for k, v in original_arrays.items()},
                            **{f"reduced_{k}": v for k, v in reduced_arrays.items()})
        report["runs"].append({
            "method": method, "seed": seed,
            "checkpoint_sha256": hashlib.sha256((folder / "model.pt").read_bytes()).hexdigest(),
            "default_floor_replay": replay,
            "original_floor_summary": original, "reduced_floor_summary": reduced,
            "original_floor_per_episode": per_episode_metrics(original_arrays),
            "reduced_floor_per_episode": per_episode_metrics(reduced_arrays),
            "frame_metrics_file": filename,
        })
        destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"finished": method, "seed": seed, "default_replay_passed": True}), flush=True)
        del model
    report["complete"] = True
    destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
