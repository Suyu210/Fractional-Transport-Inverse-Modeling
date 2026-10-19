"""Short-occlusion training with fixed-checkpoint long-occlusion evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from fvm.experiment import seed_everything, weighted_mse, pixel_metrics, measure_latency
from fvm.occlusion_data import cache_occlusion_split
from fvm.occlusion_models import build_occlusion_model


SOURCES = ["fvm/data.py", "fvm/models.py", "fvm/experiment.py",
           "fvm/occlusion_data.py", "fvm/occlusion_models.py", "fvm/occlusion_experiment.py"]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def finite_mean(values):
    values = np.asarray(values, dtype=np.float64)
    return float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else None


def predict_occlusion(model, context, actions, gap, recovery_observations, return_prefix=False):
    """Predict before observing each recovery image.

    context covers [0,C). Missing frames are [C,C+gap). The explicit recovery
    inputs cover [C+gap,C+gap+R-1); R predictions include the first reappearance
    before its image is assimilated. No missing image or target is accepted.
    """
    if gap < 1 or context.shape[1] < 2:
        raise ValueError("Need a positive gap and at least two context frames")
    c = context.shape[1]
    r = recovery_observations.shape[1] + 1
    if actions.shape[1] < c + gap + r - 1:
        raise ValueError("Insufficient actions for the prediction interval")
    state = model.init_state(context.shape[0], context.device)
    prefix = []
    for t in range(c):
        state = model.observe(state, context[:, t])
        state = model.advance(state, actions[:, t])
        pred = model.read(state)
        if return_prefix and t < c-1:
            prefix.append(pred)
    blind = [pred]
    for k in range(1, gap):
        state = model.advance(state, actions[:, c+k-1])
        blind.append(model.read(state))
    state = model.advance(state, actions[:, c+gap-1])
    recovered = [model.read(state)]
    for k in range(r-1):
        state = model.observe(state, recovery_observations[:, k])
        state = model.advance(state, actions[:, c+gap+k])
        recovered.append(model.read(state))
    return {"blind": torch.stack(blind, 1), "recovery": torch.stack(recovered, 1),
            "prefix": torch.stack(prefix, 1) if prefix else None, "state": state}


def loss_parts(output, observation, gap, cfg):
    c, r = cfg["context_frames"], cfg["recovery_frames"]
    options = (cfg["foreground_threshold"], cfg["foreground_weight"])
    blind = weighted_mse(output["blind"], observation[:, c:c+gap], *options)
    recovery = weighted_mse(output["recovery"], observation[:, c+gap:c+gap+r], *options)
    prefix = weighted_mse(output["prefix"], observation[:, 1:c], *options)
    total = blind + cfg["prefix_loss_weight"] * prefix + cfg["recovery_loss_weight"] * recovery
    return total, {"blind": blind, "recovery": recovery, "prefix": prefix}


def score_images(prediction, target, known, cfg):
    metrics = pixel_metrics(prediction, target, cfg["foreground_threshold"], cfg["foreground_weight"])
    dims = (-3, -2, -1)
    count = known.sum(dims)
    error = (prediction - target).square()
    metrics["known_foreground_mse"] = torch.where(
        count > 0, (error * known).sum(dims) / count.clamp_min(1),
        torch.full_like(error.mean(dims), float("nan")))
    metrics["known_foreground_pixels"] = count
    return metrics


@torch.no_grad()
def evaluate_gap(model, data, cfg, gap, device, examples=0):
    model.eval()
    c, r = cfg["context_frames"], cfg["recovery_frames"]
    arrays, saved_blind, saved_recovery = {}, [], []
    for start in range(0, len(data["observation"]), cfg["batch_size"]):
        stop = min(start + cfg["batch_size"], len(data["observation"]))
        obs = data["observation"][start:stop].to(device)
        actions = data["action"][start:stop].to(device)
        output = predict_occlusion(model, obs[:, :c], actions, gap, obs[:, c+gap:c+gap+r-1])
        for phase, span in (("blind", slice(c,c+gap)), ("recovery", slice(c+gap,c+gap+r))):
            known = data["known_foreground"][start:stop, span].to(device)
            scored = score_images(output[phase], obs[:, span], known, cfg)
            for key, value in scored.items():
                arrays.setdefault(f"{phase}_{key}", []).append(value.cpu().numpy())
        if start < examples:
            saved_blind.append(output["blind"][:min(stop-start, examples-start)].cpu().numpy())
            saved_recovery.append(output["recovery"][:min(stop-start, examples-start)].cpu().numpy())
    arrays = {key: np.concatenate(value) for key,value in arrays.items()}
    tail = min(cfg["primary_tail_frames"], gap)
    summary = {key: finite_mean(value) for key,value in arrays.items() if not key.endswith("pixels")}
    summary.update({
        "blind_tail_weighted_mse": finite_mean(arrays["blind_weighted_mse"][:, -tail:]),
        "blind_tail_known_foreground_mse": finite_mean(arrays["blind_known_foreground_mse"][:, -tail:]),
        "last_blind_weighted_mse": finite_mean(arrays["blind_weighted_mse"][:, -1]),
        "reappearance_weighted_mse": finite_mean(arrays["recovery_weighted_mse"][:, 0]),
        "after_three_observations_weighted_mse": finite_mean(arrays["recovery_weighted_mse"][:, -1]),
        "known_foreground_frame_fraction": float((arrays["blind_known_foreground_pixels"] > 0).mean()),
        "known_foreground_tail_frame_fraction": float((arrays["blind_known_foreground_pixels"][:, -tail:] > 0).mean()),
    })
    if examples:
        arrays["prediction_blind"] = np.concatenate(saved_blind)
        arrays["prediction_recovery"] = np.concatenate(saved_recovery)
    return summary, arrays


def train_one(method, seed, cfg, train, validation, folder, device):
    folder.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    model = build_occlusion_model(method, cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)
    rng = torch.Generator().manual_seed(seed)
    c, r = cfg["context_frames"], cfg["recovery_frames"]
    trace, best, best_step, best_weights = [], float("inf"), 0, None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for step in range(1, cfg["train_steps"]+1):
        model.train()
        indices = torch.randint(len(train["observation"]), (cfg["batch_size"],), generator=rng)
        gap = cfg["train_gaps"][int(torch.randint(len(cfg["train_gaps"]), (), generator=rng))]
        obs = train["observation"][indices].to(device)
        actions = train["action"][indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        output = predict_occlusion(model, obs[:, :c], actions, gap, obs[:, c+gap:c+gap+r-1], True)
        loss, parts = loss_parts(output, obs, gap, cfg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % cfg["validation_every"] == 0 or step == cfg["train_steps"]:
            validation_score, _ = evaluate_gap(model, validation, cfg, cfg["validation_gap"], device)
            score = validation_score["blind_weighted_mse"]
            record = {"step":step, "gap":gap, "loss":float(loss.detach()),
                      "loss_parts":{k:float(v.detach()) for k,v in parts.items()},
                      "validation":validation_score, "elapsed_seconds":time.perf_counter()-started}
            trace.append(record)
            if score < best:
                best, best_step = score, step
                best_weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print(json.dumps({"method":method,"seed":seed,"step":step,"gap":gap,
                              "val_wmse":round(score,6),"seconds":round(record["elapsed_seconds"],1)}),flush=True)
        del output, loss, parts
    elapsed = time.perf_counter()-started
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    model.load_state_dict(best_weights)
    resources = measure_latency(model, cfg, device)
    resources.update(training_and_validation_seconds=elapsed, training_peak_allocated_bytes=peak)
    result = {"method":method,"seed":seed,"best_step":best_step,"best_validation_weighted_mse":best,
              "resources":resources,"trace":trace,
              "spectrum_weights":model.spectrum_weights().detach().cpu().tolist(),
              "rho":model.rho.detach().cpu().tolist()}
    torch.save({"weights":best_weights,"method":method,"seed":seed,"config":cfg},folder/"model.pt")
    dump(folder/"training.json",result)
    return model,result


def digest(data):
    h = hashlib.sha256()
    for key in sorted(data):
        h.update(key.encode()); h.update(data[key].numpy().tobytes())
    return h.hexdigest()


def prepare(root, cfg, include_test=True):
    short = cfg["context_frames"]+max(max(cfg["train_gaps"]),cfg["validation_gap"])+cfg["recovery_frames"]
    data_root = root / "data" / "mnist"
    train = cache_occlusion_split(data_root,"train",cfg["train_episodes"],cfg,short)
    val = cache_occlusion_split(data_root,"validation",cfg["val_episodes"],cfg,short)
    test = None
    if include_test:
        long = cfg["context_frames"]+max(cfg["test_gaps"])+cfg["recovery_frames"]
        test = cache_occlusion_split(data_root,"test",cfg["test_episodes"],cfg,long)
    return train,val,test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config",default="configs/occlusion.json")
    p.add_argument("--run",default="runs/occlusion_20261019")
    p.add_argument("--probe",action="store_true")
    p.add_argument("--tune",action="store_true")
    p.add_argument("--methods",nargs="+")
    p.add_argument("--seeds",nargs="+",type=int)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root/args.config).read_text(encoding="utf-8"))
    if args.methods:cfg["methods"]=args.methods
    if args.seeds:cfg["seeds"]=args.seeds
    if args.probe:
        cfg.update(train_episodes=16,val_episodes=8,test_episodes=8,train_steps=4,
                   validation_every=4,seeds=[17],data_seed=94019)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = root/args.run; run.mkdir(parents=True,exist_ok=True)
    hashes = {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in SOURCES}
    for name,value in (("config.json",cfg),("source_hashes.json",hashes)):
        if (run/name).exists() and json.loads((run/name).read_text()) != value:
            raise RuntimeError(f"Existing run has different {name}; choose a new run directory")
        dump(run/name,value)
    dump(run/"environment.json",{"python":platform.python_version(),"torch":torch.__version__,
         "numpy":np.__version__,"device":str(device),"cpu_threads":torch.get_num_threads(),
         "gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None,
         "cudnn_allow_tf32":torch.backends.cudnn.allow_tf32,
         "matmul_allow_tf32":torch.backends.cuda.matmul.allow_tf32,
         "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})
    print(json.dumps({"stage":"data","probe":args.probe,"tuning":args.tune,"config":cfg}),flush=True)
    train,val,test=prepare(root,cfg,include_test=not args.tune)
    splits=[("train",train),("validation",val)]+([] if test is None else [("test",test)])
    dump(run/"split_manifest.json",{name:{"episodes":len(d["observation"]),"sha256":digest(d),
         "frames":d["observation"].shape[1],"seen_objects_mean":float(d["seen_object_count"].float().mean())}
         for name,d in splits})
    if args.tune:
        selections={}; records=[]
        for method,key in (("single","single_timescale"),("single_matched","matched_single_timescale")):
            best=float("inf")
            for tau in cfg["timescale_candidates"]:
                candidate=dict(cfg);candidate[key]=tau
                folder=run/f"{method}_tau{tau:g}"
                if (folder/"training.json").exists():
                    result=json.loads((folder/"training.json").read_text())
                else:
                    model,result=train_one(method,cfg["tuning_seed"],candidate,train,val,folder,device)
                    del model
                records.append({"method":method,"tau":tau,"short_validation":result["best_validation_weighted_mse"]})
                if result["best_validation_weighted_mse"] < best:
                    best=result["best_validation_weighted_mse"];selections[key]=tau
                dump(run/"tuning_results.json",records)
            print(json.dumps({"selected":method,"tau":selections[key],"validation":best}),flush=True)
        cfg.update(selections)
        dump(run/"selected_config.json",cfg)
        return
    np.savez_compressed(run/"test_examples.npz",**{k:v[:4].numpy() for k,v in test.items()})
    results=[]
    for method in cfg["methods"]:
        for seed in cfg["seeds"]:
            folder=run/f"{method}_seed{seed}"
            if (folder/"result.json").exists():
                result=json.loads((folder/"result.json").read_text())
            else:
                model,result=train_one(method,seed,cfg,train,val,folder,device)
                result["gaps"]={}
                for gap in cfg["test_gaps"]:
                    scores,arrays=evaluate_gap(model,test,cfg,gap,device,examples=4)
                    result["gaps"][str(gap)]=scores
                    np.savez_compressed(folder/f"gap{gap}.npz",**arrays)
                dump(folder/"result.json",result)
                del model
                print(json.dumps({"finished":method,"seed":seed,"test":result["gaps"][str(cfg["primary_gap"])],
                                  "resources":result["resources"]}),flush=True)
            results.append(result);dump(run/"results.json",results)
            if device.type=="cuda":torch.cuda.empty_cache()
    c=cfg["context_frames"];references={}
    for gap in cfg["test_gaps"]:
        target=test["observation"][:,c:c+gap]
        known=test["known_foreground"][:,c:c+gap]
        references[str(gap)]={}
        for name,pred in (("zero",torch.zeros_like(target)),
                          ("last_view",test["observation"][:,c-1:c].expand_as(target))):
            scored=score_images(pred,target,known,cfg)
            references[str(gap)][name]={k:finite_mean(v.numpy()) for k,v in scored.items() if not k.endswith("pixels")}
            references[str(gap)][name]["blind_tail_weighted_mse"]=finite_mean(scored["weighted_mse"][:,-cfg["primary_tail_frames"]:].numpy())
    dump(run/"references.json",references)
    print(json.dumps({"complete":True,"runs":len(results)}),flush=True)


if __name__ == "__main__":
    main()
