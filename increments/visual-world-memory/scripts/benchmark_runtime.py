"""Measure one streaming update on saved visual episodes and checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from fvm.experiment import make_model, synchronize
from fvm.models import state_nbytes


@torch.no_grad()
def measure(model, observations, actions, repetitions):
    device = observations.device
    state = model.init_state(1, device)
    timings = []
    for i in range(20 + repetitions):
        t = i % observations.shape[1]
        if t == 0:
            state = model.init_state(1, device)
        synchronize(device)
        start = time.perf_counter()
        state = model.observe(state, observations[:, t])
        state = model.advance(state, actions[:, t])
        model.read(state)
        synchronize(device)
        if i >= 20:
            timings.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": float(np.percentile(timings, 50)),
            "p95_ms": float(np.percentile(timings, 95)),
            "p99_ms": float(np.percentile(timings, 99)),
            "state_bytes": state_nbytes(state), "samples_ms": timings}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/pilot_20261014")
    parser.add_argument("--repetitions", type=int, default=200)
    args = parser.parse_args()
    if args.repetitions < 20:
        raise ValueError("Use at least 20 timed repetitions")
    root = Path(__file__).resolve().parents[1]
    run = root / args.run
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    with np.load(run / "test_examples.npz") as examples:
        observation = torch.from_numpy(examples["observation"][:1, :cfg["context_frames"]].copy())
        action = torch.from_numpy(examples["action"][:1, :cfg["context_frames"]].copy())
    records = []
    settings = [("cpu", 1), ("cpu", 4)]
    if torch.cuda.is_available():
        settings.append(("cuda", 4))
    for name, threads in settings:
        torch.set_num_threads(threads)
        device = torch.device(name)
        inputs = observation.to(device), action.to(device)
        for method in cfg["methods"]:
            path = run / f"{method}_seed17" / "model.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = make_model(method, cfg, device).eval()
            model.load_state_dict(checkpoint["weights"])
            result = measure(model, *inputs, args.repetitions)
            result.update({"method": method, "device": name, "cpu_threads": threads,
                           "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            records.append(result)
            print(json.dumps({key: value for key, value in result.items()
                              if key not in {"samples_ms", "checkpoint_sha256"}}), flush=True)
            del model
    payload = {"python": platform.python_version(), "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "measurement": "Batch 1; observe, advance, read; FP32; no_grad; 20 warmups. Inputs resident on device. State initialization and input transfer excluded. GPU synchronized before and after each sample.",
               "input": "First test episode, observed prefix cycled; state reset each prefix. Fixed seed 17 checkpoints.",
               "repetitions": args.repetitions, "records": records}
    (run / "runtime_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
