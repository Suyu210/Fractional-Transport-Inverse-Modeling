"""Plot complete short-to-long occlusion runs and saved, fixed-example movies.

Only saved test predictions and metrics are used. Plot bands show the range
of training-seed means, not confidence intervals. No first-pilot assets are
modified: the default destination is reports/occlusion/.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from fvm.occlusion_models import build_occlusion_model


LABELS = {
    "fractional": "Fractional", "free": "Free (fractional start)",
    "uniform": "Uniform mixture", "free_uniform": "Free (uniform start)",
    "single": "Single scale", "single_matched": "Single scale, matched state",
}
COLORS = {
    "fractional": "#245b8a", "free": "#008b8b", "uniform": "#b57b17",
    "free_uniform": "#8865ac", "single": "#b75442", "single_matched": "#4b5563",
}
MARKERS = {"fractional": "o", "free": "s", "uniform": "^", "free_uniform": "D", "single": "v", "single_matched": "P"}
DISPLAY = ["fractional", "free", "uniform", "single_matched", "single"]
DISPLAY_LABELS = ["Fractional kernel", "Free kernel", "Uniform mixture", "Single scale · matched state", "Single scale · compact state"]


def mean_finite(values):
    values = np.asarray(values, dtype=float)
    present = values[np.isfinite(values)]
    return float(present.mean()) if present.size else None


def load_run(run):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    expected = {(method, seed) for method in cfg["methods"] for seed in cfg["seeds"]}
    actual = {(row["method"], row["seed"]) for row in results}
    if actual != expected or len(results) != len(expected):
        raise RuntimeError(f"Complete results required: found {len(actual)} of {len(expected)} method/seed pairs")
    arrays = {}
    for row in results:
        method, seed = row["method"], row["seed"]
        for gap in cfg["test_gaps"]:
            with np.load(run / f"{method}_seed{seed}" / f"gap{gap}.npz") as saved:
                data = {key: saved[key].copy() for key in saved.files}
            for phase, length in (("blind", gap), ("recovery", cfg["recovery_frames"])):
                metric = data[f"{phase}_weighted_mse"]
                if metric.shape != (cfg["test_episodes"], length) or not np.isfinite(metric).all():
                    raise ValueError(f"Invalid metric array: {method}/{seed}/{gap}/{phase}")
            tail = data["blind_weighted_mse"][:, -min(gap, cfg["primary_tail_frames"]):].mean()
            if not np.isclose(tail, row["gaps"][str(gap)]["blind_tail_weighted_mse"], rtol=1e-6):
                raise ValueError(f"Stored result disagrees with array: {method}/{seed}/{gap}")
            arrays[(method, seed, gap)] = data
    return cfg, results, arrays


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#cbd5df", "text.color": "#24303b",
                         "axes.labelcolor": "#334155", "xtick.color": "#526170",
                         "ytick.color": "#526170", "svg.fonttype": "none",
                         "savefig.facecolor": "white", "figure.dpi": 120})


def save(fig, assets, name, caption):
    fig.text(0.075, 0.018, caption, fontsize=8.2, color="#536373", va="bottom")
    for extension in ("png", "svg"):
        fig.savefig(assets / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_band(ax, x, samples, method, label=None):
    samples = np.asarray(samples)
    ax.plot(x, samples.mean(0), label=label or LABELS[method], color=COLORS[method],
            marker=MARKERS[method], markersize=4, markevery=max(1, len(x) // 8),
            lw=2.2 if method == "fractional" else 1.6,
            ls="--" if method in {"free_uniform", "single"} else "-")
    ax.fill_between(x, samples.min(0), samples.max(0), color=COLORS[method], alpha=0.09)
    ax.grid(axis="y", color="#e5eaf0", lw=0.7)


def aggregate(cfg, results, arrays):
    by_key = {(r["method"], r["seed"]): r for r in results}
    summary = []
    for method in cfg["methods"]:
        row = {"method": method, "state_bytes": by_key[(method, cfg["seeds"][0])]["resources"]["state_bytes_per_episode"], "gaps": {}}
        for gap in cfg["test_gaps"]:
            metrics = {}
            for metric in ("blind_tail_weighted_mse", "blind_tail_known_foreground_mse",
                           "reappearance_weighted_mse", "after_three_observations_weighted_mse"):
                values = [by_key[(method, seed)]["gaps"][str(gap)][metric] for seed in cfg["seeds"]]
                present = np.asarray([v for v in values if v is not None], dtype=float)
                metrics[metric] = {"mean": mean_finite(present), "seed_values": values,
                                   "seed_min": float(present.min()) if present.size else None,
                                   "seed_max": float(present.max()) if present.size else None}
            row["gaps"][str(gap)] = metrics
        summary.append(row)
    return summary


def make_plots(cfg, results, arrays, assets):
    style()
    methods, seeds, gaps = cfg["methods"], cfg["seeds"], cfg["test_gaps"]
    primary = cfg["primary_gap"]
    by_key = {(r["method"], r["seed"]): r for r in results}
    note = f"{cfg['test_episodes']} locked test episodes; {len(seeds)} training seeds. Lines: means; shading: range of seed means (not a confidence interval)."

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.3))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.27, wspace=0.29)
    for metric, ax, title in zip(("blind_weighted_mse", "blind_known_foreground_mse"), axes,
                                 ("Foreground-weighted error", "Previously seen foreground error")):
        for method in methods:
            samples = [[mean_finite(arrays[(method, seed, gap)][metric][:, -min(gap, cfg["primary_tail_frames"]):])
                        for gap in gaps] for seed in seeds]
            plot_band(ax, gaps, samples, method)
        ax.set(xlabel="Occlusion duration (frames)", ylabel="Tail-frame MSE", xticks=gaps, ylim=(0, None))
        ax.set_title(title, loc="left", pad=12)
        ax.axvspan(min(gaps) - 0.4, cfg["validation_gap"] + 0.4, color="#edf1f5", zorder=-1)
    fig.suptitle(f"Short training, long occlusion: final {cfg['primary_tail_frames']} hidden frames", x=0.075, ha="left", fontsize=16, y=0.96)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.067, 0.073), ncol=3, frameon=False, fontsize=9)
    save(fig, assets, "error_by_gap", note + "\nTraining gaps: " + ", ".join(map(str, cfg["train_gaps"])) + "; all checkpoint and single-scale selection uses the short validation gap.")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.1))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.25, wspace=0.29)
    for metric, ax, title in zip(("blind_weighted_mse", "blind_known_foreground_mse"), axes,
                                 ("Foreground-weighted MSE", "Previously seen foreground MSE")):
        for method in methods:
            samples = np.stack([np.nanmean(arrays[(method, seed, primary)][metric], axis=0) for seed in seeds])
            plot_band(ax, np.arange(1, primary + 1), samples, method)
        ax.axvline(max(cfg["train_gaps"]), ls=":", color="#7b8794", lw=1)
        ax.set(xlabel="Hidden frame after the observed prefix", ylabel=title, xlim=(1, primary), ylim=(0, None))
        ax.set_title(title, loc="left", pad=12)
    fig.suptitle(f"Prediction throughout {primary} hidden frames", x=0.075, ha="left", fontsize=16, y=0.96)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.067, 0.067), ncol=3, frameon=False, fontsize=9)
    save(fig, assets, "gap32_error_by_frame", note)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.1))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.27, wspace=0.29)
    for metric, ax, title in zip(("recovery_weighted_mse", "recovery_known_foreground_mse"), axes,
                                 ("Foreground-weighted MSE", "Previously seen foreground MSE")):
        for method in methods:
            samples = np.stack([np.nanmean(arrays[(method, seed, primary)][metric], axis=0) for seed in seeds])
            plot_band(ax, np.arange(cfg["recovery_frames"]), samples, method)
        ax.set(xlabel="New observations already assimilated", ylabel=title,
               xticks=np.arange(cfg["recovery_frames"]), ylim=(0, None))
        ax.set_title(title, loc="left", pad=12)
    fig.suptitle(f"Recovery after {primary} hidden frames", x=0.075, ha="left", fontsize=16, y=0.96)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.067, 0.075), ncol=3, frameon=False, fontsize=9)
    save(fig, assets, "recovery", note + "\nAt 0, the first reappearance image has not been seen; each later prediction follows assimilation of the preceding image.")

    ages = np.arange(cfg["kernel_fit_horizon"] + 1)
    kernels = {"ages": ages.tolist(), "target": ((1 + ages) ** (cfg["alpha"] - 1)).tolist()}
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.3))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.26, wspace=0.29)
    for method in methods:
        initial = build_occlusion_model(method, cfg).impulse_kernel(torch.tensor(ages)).detach().numpy()
        curves = []
        for seed in seeds:
            row = by_key[(method, seed)]
            c, rho = np.asarray(row["spectrum_weights"]), np.asarray(row["rho"])
            curves.append((c[:, None] * rho[:, None] ** ages[None]).sum(0))
        curves = np.stack(curves)
        kernels[method] = {"initial": initial.tolist(), "trained_seed_curves": curves.tolist()}
        if method in {"free", "free_uniform"}:
            plot_band(axes[0], ages + 1, curves, method, LABELS[method] + ", trained")
            axes[0].plot(ages + 1, initial, ls=":", color=COLORS[method], lw=1.6, label=LABELS[method] + ", initial")
        else:
            axes[1].plot(ages + 1, initial, color=COLORS[method], lw=2,
                         ls="--" if method == "single" else "-", label=LABELS[method])
    axes[1].plot(ages + 1, kernels["target"], color="#202b35", ls=":", lw=1.3, label="Prescribed power law")
    for ax, title in zip(axes, ("What the free mixtures learned", "Fixed effective kernels")):
        ax.set(xscale="log", yscale="log", xlim=(1, ages[-1] + 1), ylim=(1e-5, 1.1),
               xlabel="Memory age + 1 (frames)", ylabel="Injected weight before evidence normalization")
        ax.set_title(title, loc="left", pad=12)
        ax.grid(axis="y", color="#e5eaf0", lw=0.7)
        ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.24), ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Temporal kernels use the same unit injection scale", x=0.075, ha="left", fontsize=16, y=0.96)
    save(fig, assets, "memory_kernels", "All kernels satisfy k(0) = 1. Free variants share the fixed poles; only their positive mixture weights are learned.\nCurves below 0.00001 are clipped by the displayed vertical range; the complete arrays are saved in results_summary.json.")

    fig, ax = plt.subplots(figsize=(10.4, 6.2))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.28)
    for method in methods:
        values = np.array([by_key[(method, seed)]["gaps"][str(primary)]["blind_tail_weighted_mse"] for seed in seeds])
        state_kib = by_key[(method, seeds[0])]["resources"]["state_bytes_per_episode"] / 1024
        ax.scatter(np.full(len(values), state_kib), values, s=29, marker=MARKERS[method],
                   facecolors="none", edgecolors=COLORS[method], alpha=0.6)
        ax.errorbar(state_kib, values.mean(), yerr=[[values.mean() - values.min()], [values.max() - values.mean()]],
                    color=COLORS[method], fmt=MARKERS[method], ms=8, capsize=4, label=LABELS[method])
    ax.set(xlabel="Actual persistent state per episode (KiB, FP32)",
           ylabel=f"Tail weighted MSE after {primary} hidden frames", ylim=(0, None))
    ax.margins(x=0.25)
    ax.grid(axis="y", color="#e5eaf0", lw=0.7)
    ax.set_title("Long-occlusion accuracy at the actual memory cost", loc="left", pad=16)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.21), ncol=3, frameon=False, fontsize=9)
    save(fig, assets, "error_vs_state", "Open points: individual training seeds. Filled points: means. Whiskers: seed ranges, not confidence intervals.\nThe matched single-scale model spends the same state bytes on more visual channels; its network parameter count differs.")
    return kernels


def pixels(values):
    values = np.asarray(values)
    if not np.isfinite(values).all() or values.min() < -1e-6 or values.max() > 1 + 1e-6:
        raise ValueError("Demo image arrays must contain finite intensities in [0,1]")
    return np.clip(np.rint(values * 255), 0, 255).astype(np.uint8)


def load_diagnostics(run, cfg):
    """Read optional, completed diagnostics without changing official metrics."""
    sources = {"timescale": run / "timescale_sensitivity.json",
               "floor": run / "floor_diagnostic" / "results.json"}
    diagnostics = {}
    for name, path in sources.items():
        if not path.is_file():
            continue
        content = json.loads(path.read_text(encoding="utf-8"))
        if name == "timescale":
            expected = {(m, tau) for m in ("single", "single_matched") for tau in cfg["timescale_candidates"]}
            found = {(row["method"], row["tau"]) for row in content["records"]}
            if found != expected or len(content["records"]) != len(expected):
                raise RuntimeError("Wait for the complete saved-timescale diagnosis")
        else:
            expected = {(m, seed) for m in ("single", "single_matched") for seed in cfg["seeds"]}
            found = {(row["method"], row["seed"]) for row in content["runs"]}
            if not content["complete"] or found != expected or len(content["runs"]) != len(expected):
                raise RuntimeError("Wait for the complete frozen-checkpoint floor diagnosis")
        diagnostics[name] = {"source": str(path.relative_to(run)),
                             "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "content": content}
    return diagnostics


def make_diagnostic_plot(cfg, diagnostics, assets):
    """Separate model-timescale sensitivity from fixed-weight numerical changes."""
    if set(diagnostics) != {"timescale", "floor"}:
        return False
    timescale = diagnostics["timescale"]["content"]
    floor = diagnostics["floor"]["content"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.8))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.29, wspace=0.29)
    for method in ("single", "single_matched"):
        rows = sorted((row for row in timescale["records"] if row["method"] == method), key=lambda row: row["tau"])
        x = [row["tau"] for row in rows]
        short = [row["short_validation_weighted_mse"] for row in rows]
        long = [row["gaps"][str(cfg["primary_gap"])]["blind_tail_weighted_mse"] for row in rows]
        color, marker = COLORS[method], MARKERS[method]
        short_label = "Small state" if method == "single" else "Matched state"
        axes[0].plot(x, short, ls=":", marker=marker, color=color, label=f"{short_label}: short validation")
        axes[0].plot(x, long, ls="-", marker=marker, color=color, label=f"{short_label}: long test tail")
        selected = [i for i, row in enumerate(rows) if row["selected_by_short_validation"]]
        axes[0].scatter([x[i] for i in selected], [short[i] for i in selected], marker="*", color=color, s=130, zorder=4)
    axes[0].set(xscale="log", xlabel="Single-scale time constant (frames)", ylabel="Foreground-weighted MSE",
                xticks=cfg["timescale_candidates"], ylim=(0, None))
    axes[0].set_xticklabels([f"{tau:g}" for tau in cfg["timescale_candidates"]])
    axes[0].set_title("Short-validation choice and long-gap behavior", loc="left", pad=13)
    axes[0].legend(loc="upper left", bbox_to_anchor=(-0.02, -0.23), ncol=1, frameon=False, fontsize=8)

    for group, method in enumerate(("single", "single_matched")):
        rows = sorted((row for row in floor["runs"] if row["method"] == method), key=lambda row: row["seed"])
        values = np.array([[row["original_floor_summary"]["blind_tail_weighted_mse"],
                            row["reduced_floor_summary"]["blind_tail_weighted_mse"]] for row in rows])
        x = np.array([group * 3, group * 3 + 1])
        color = COLORS[method]
        for sample in values:
            axes[1].plot(x, sample, color=color, alpha=0.30, lw=1, marker="o", ms=3)
        means = values.mean(0)
        axes[1].plot(x, means, color=color, lw=2.5, marker=MARKERS[method], ms=7, label=LABELS[method])
        axes[1].errorbar(x, means, yerr=[means - values.min(0), values.max(0) - means],
                         fmt="none", color=color, capsize=4, lw=1.2)
    axes[1].set(xticks=[0, 1, 3, 4], xticklabels=["Default\n1e-6", "Reduced\n1e-12"] * 2,
                xlabel="Evidence-normalization floor at inference", ylabel="Long-gap tail weighted MSE", ylim=(0, None))
    axes[1].set_title("Numerical sensitivity of frozen checkpoints", loc="left", pad=13)
    axes[1].legend(loc="upper left", bbox_to_anchor=(-0.02, -0.23), frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", color="#e5eaf0", lw=0.7)
    fig.suptitle("Two mechanisms behind long-occlusion prediction", x=0.075, ha="left", fontsize=16, y=0.96)
    save(fig, assets, "mechanism_diagnostics",
         f"Left: eight saved tuning checkpoints, seed {timescale['tuning_seed']}; stars mark the formal short-validation choice. Test scores do not reselect it.\n"
         f"Right: {len(cfg['seeds'])} formal checkpoints per method; thin lines are paired seeds, thick lines are means, whiskers are seed ranges. Only inference denominator floors change.")
    return True


HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Short training, long occlusion</title><style>
:root{font-family:"Segoe UI",Arial,sans-serif;color:#24303b;background:#f3f5f7}*{box-sizing:border-box}body{margin:0}.page{max-width:1300px;margin:32px auto;padding:0 24px 40px}.eyebrow{font-size:12px;color:#6b7b89;letter-spacing:.12em}h1{font-size:30px;margin:10px 0 14px}.lead{font-size:15px;color:#526170;line-height:1.9;margin-bottom:22px}.panel{background:white;border:1px solid #dbe2e9;border-radius:12px;padding:22px}.toolbar{display:flex;gap:15px;align-items:center;flex-wrap:wrap;margin-bottom:22px}button,select{font:inherit;border:1px solid #b6c3cf;background:white;color:#24303b;border-radius:6px;padding:8px 12px}button{cursor:pointer}.primary{background:#245b8a;color:white;border-color:#245b8a}label{display:flex;align-items:center;gap:8px;font-size:14px}.phase{color:#245b8a;font-weight:600;font-size:14px;margin-left:auto}.grid{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:14px}.card h2{font-size:13px;min-height:20px;margin:0 0 10px}.card canvas{width:100%;aspect-ratio:1;background:black;image-rendering:pixelated;display:block}.card p{font-size:12px;color:#657583;line-height:1.6;min-height:39px;margin:9px 0}.slider{display:flex;gap:16px;align-items:center;margin:18px 0 8px}.slider input{flex:1;min-width:0;accent-color:#245b8a}.slider output{width:70px;font-size:13px;text-align:right;font-variant-numeric:tabular-nums}.timeline{display:flex;margin-right:86px;font-size:12px;color:#657583}.timeline span{padding-top:7px;border-top:3px solid #9aa8b5}.timeline span:nth-child(2){border-color:#245b8a}.timeline span:nth-child(3){border-color:#1d8879}.detail{margin-top:20px;padding-top:16px;border-top:1px solid #e3e8ec;font-size:13px;color:#526170;line-height:1.9}.foot{font-size:12px;color:#657583;line-height:1.9;margin:17px 1px}.links{display:flex;gap:17px;flex-wrap:wrap}a{font-size:13px;color:#245b8a;text-decoration:none;border-bottom:1px solid #b7c9da}@media(max-width:900px){.grid{grid-template-columns:repeat(3,minmax(0,1fr))}.phase{margin-left:0;width:100%}.page{padding:0 14px}.panel{padding:16px}}@media(max-width:480px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}h1{font-size:24px}}
</style></head><body><main class="page"><div class="eyebrow">FRACTIONAL VISUAL MEMORY · OCCLUSION STUDY</div><h1>How far can short training carry prediction through occlusion?</h1><p class="lead">Training uses occlusions of only 1, 2 and 4 frames. The models share a 12-frame observed prefix, then predict hidden images from memory and known camera actions. During recovery, each image is predicted before it is observed. All predictions are saved test outputs.</p>
<section class="panel"><div class="toolbar"><button class="primary" id="play">Play</button><button id="reset">Reset to first observation</button><label>Occlusion length<select id="gap"></select></label><label>Test episode<select id="episode"><option value="0">0 · default</option><option value="1">1</option><option value="2">2</option><option value="3">3</option></select></label><label>Speed<select id="speed"><option value="4">4 fps</option><option value="8" selected>8 fps</option><option value="12">12 fps</option></select></label><span class="phase" id="phase"></span></div><div class="grid" id="cards"></div><div class="slider"><input id="frame" type="range" min="0" aria-label="Frame"><output id="position"></output></div><div class="timeline"><span id="contextSegment">Observed prefix</span><span id="blindSegment">Hidden-frame prediction</span><span id="recoverySegment">Recovery</span></div><div class="detail" id="detail"></div></section>
<p class="foot" id="foot"></p><p class="foot" id="coverage"></p><div class="links"><a href="assets/error_by_gap.png">Error by occlusion length</a><a href="assets/gap32_error_by_frame.png">Long-occlusion frame errors</a><a href="assets/recovery.png">Recovery curves</a><a href="assets/memory_kernels.png">Memory kernels</a><a href="assets/error_vs_state.png">Error and state capacity</a><a href="assets/prediction_contact_sheet.png">Fixed-episode comparison</a></div><noscript>This demonstration requires JavaScript. Use the links above to view the static figures.</noscript></main>
<script type="application/json" id="payload">__PAYLOAD__</script><script>
const D=JSON.parse(document.getElementById('payload').textContent);
const decode=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
const obs=decode(D.observation),P=D.patch,C=D.context,R=D.recovery,MAXT=D.max_frames;
const pred=Object.fromEntries(Object.entries(D.predictions).map(([g,methods])=>[g,methods.map(decode)]));
const cards=document.getElementById('cards'),canvases=[],notes=[],titles=['True local view',...D.labels];
titles.forEach((title,i)=>{const card=document.createElement('article');card.className='card';const h=document.createElement('h2');h.textContent=title;const canvas=document.createElement('canvas');canvas.width=P;canvas.height=P;const note=document.createElement('p');card.append(h,canvas,note);cards.append(card);canvases.push(canvas);notes.push(note);});
const gapSelect=document.getElementById('gap');D.gaps.forEach(g=>{const option=document.createElement('option');option.value=g;option.textContent=`${g} frames`;gapSelect.append(option);});
let episode=0,gap=D.primary_gap,frame=C,playing=false,timer=null;gapSelect.value=gap;
function paint(canvas,data,offset){const ctx=canvas.getContext('2d'),image=ctx.createImageData(P,P);for(let i=0;i<P*P;i++){const v=data[offset+i];image.data[4*i]=v;image.data[4*i+1]=v;image.data[4*i+2]=v;image.data[4*i+3]=255;}ctx.putImageData(image,0,0);}
function draw(){const total=C+gap+R;document.getElementById('frame').max=total-1;document.getElementById('frame').value=frame;paint(canvases[0],obs,(episode*MAXT+frame)*P*P);notes[0].textContent='Ground-truth image · evaluation reference';for(let i=1;i<canvases.length;i++){if(frame<C){paint(canvases[i],obs,(episode*MAXT+frame)*P*P);notes[i].textContent='Shared observed input (not a prediction)';}else{paint(canvases[i],pred[gap][i-1],(episode*(gap+R)+frame-C)*P*P);notes[i].textContent=`${D.state_kib[i-1]} KiB recurrent state · current prediction`;}}document.getElementById('position').textContent=`${frame+1} / ${total}`;document.getElementById('contextSegment').style.width=`${100*C/total}%`;document.getElementById('blindSegment').style.width=`${100*gap/total}%`;document.getElementById('recoverySegment').style.width=`${100*R/total}%`;let phase,detail;if(frame<C){phase=`Observed prefix ${frame+1} / ${C}`;detail='Each model panel shows the same observed input. These frames build the initial memory.';}else if(frame<C+gap){phase=`Hidden-frame prediction ${frame-C+1} / ${gap}`;detail='Neither the current hidden image nor any earlier hidden image has entered the model. Predictions use the pre-occlusion memory and known camera actions.';}else{const assimilated=frame-C-gap;phase=`Recovery prediction ${assimilated+1} / ${R}`;detail=assimilated===0?'This is the first prediction after images reappear. No recovery image has entered the model yet.':`The model has received ${assimilated} recovery images. The current image is still predicted before it is observed.`;}document.getElementById('phase').textContent=phase;if(frame>0){const a=D.action[episode][frame-1];detail+=` Camera displacement: dy=${a[0]}, dx=${a[1]}.`;}detail+=` Sufficiently observed objects: ${D.seen_object_count[episode]}; current known-object foreground: ${D.known_foreground_pixels[episode][frame]} pixels.`;if(D.seen_object_count[episode]===0)detail+=' This episode contributes to full-scene prediction scores and has no eligible known-object foreground.';document.getElementById('detail').textContent=detail;}
function pause(){playing=false;clearInterval(timer);document.getElementById('play').textContent='Play';}
function play(){pause();playing=true;document.getElementById('play').textContent='Pause';timer=setInterval(()=>{if(frame>=C+gap+R-1){pause();return;}frame++;draw();},1000/Number(document.getElementById('speed').value));}
document.getElementById('play').onclick=()=>{if(playing)pause();else{if(frame===C+gap+R-1)frame=0;play();draw();}};
document.getElementById('reset').onclick=()=>{pause();frame=0;draw();};
document.getElementById('frame').oninput=e=>{pause();frame=Number(e.target.value);draw();};
document.getElementById('episode').onchange=e=>{pause();episode=Number(e.target.value);draw();};
gapSelect.onchange=e=>{pause();gap=Number(e.target.value);frame=Math.min(frame,C+gap+R-1);draw();};
document.getElementById('speed').onchange=()=>{if(playing)play();};
document.getElementById('foot').textContent=`Training seed 17; the first four test episodes (0–3), selected before examining results. Playback starts at episode 0's first hidden frame. Summary plots cover all ${D.test_episodes} test trajectories and ${D.seed_count} training seeds. Images use 8-bit grayscale; metrics use the original floating-point outputs. All models use the same motion alignment.`;
document.getElementById('coverage').textContent=`Known objects are identified from the first ${C} frames: at least half of each object's sprite intensity must contribute in at least two frames. Across the test set, ${(100*D.coverage_frame_fraction).toFixed(1)}% of frames in the ${D.primary_gap}-frame hidden interval contain eligible known-object foreground; the fraction is ${(100*D.coverage_tail_frame_fraction).toFixed(1)}% in the last four frames. Known-object foreground error uses eligible frames; full-scene error uses every frame.`;draw();
</script></body></html>'''


def make_demo(run, reports, cfg, results, arrays):
    if 17 not in cfg["seeds"] or any(method not in cfg["methods"] for method in DISPLAY):
        raise ValueError("Demo needs seed 17 and all five displayed methods")
    with np.load(run / "test_examples.npz") as saved:
        observation, actions = saved["observation"], saved["action"]
        seen_counts = saved["seen_object_count"].astype(int).tolist()
        known_pixels = saved["known_foreground"].sum(axis=(2, 3, 4)).astype(int).tolist()
    c, r, patch = cfg["context_frames"], cfg["recovery_frames"], cfg["patch_size"]
    expected_shape = (4, c + max(cfg["test_gaps"]) + r, 1, patch, patch)
    if observation.shape != expected_shape:
        raise ValueError(f"Unexpected demonstration input shape: {observation.shape}")
    payload = {"context": c, "recovery": r, "patch": patch, "max_frames": observation.shape[1],
               "primary_gap": cfg["primary_gap"], "gaps": cfg["test_gaps"], "labels": DISPLAY_LABELS,
               "test_episodes": cfg["test_episodes"], "seed_count": len(cfg["seeds"]),
               "seen_object_count": seen_counts, "known_foreground_pixels": known_pixels,
               "observation": base64.b64encode(pixels(observation).tobytes()).decode("ascii"),
               "action": actions.astype(int).tolist(), "predictions": {}}
    by_key = {(row["method"], row["seed"]): row for row in results}
    payload["state_kib"] = [by_key[(m, 17)]["resources"]["state_bytes_per_episode"] / 1024 for m in DISPLAY]
    coverage = by_key[("fractional", 17)]["gaps"][str(cfg["primary_gap"])]
    payload["coverage_frame_fraction"] = coverage["known_foreground_frame_fraction"]
    payload["coverage_tail_frame_fraction"] = coverage["known_foreground_tail_frame_fraction"]
    for gap in cfg["test_gaps"]:
        images = []
        for method in DISPLAY:
            data = arrays[(method, 17, gap)]
            combined = np.concatenate((data["prediction_blind"], data["prediction_recovery"]), axis=1)
            if combined.shape != (4, gap + r, 1, patch, patch):
                raise ValueError(f"Unexpected demonstration prediction shape for {method}, gap {gap}")
            images.append(base64.b64encode(pixels(combined).tobytes()).decode("ascii"))
        payload["predictions"][str(gap)] = images
    html = HTML.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    (reports / "demo.html").write_text(html, encoding="utf-8")

    gap = cfg["primary_gap"]
    selected = [4, min(16, gap), gap, gap + 1, gap + r]
    fig, axes = plt.subplots(len(selected), len(DISPLAY) + 1, figsize=(12.6, 10.4))
    for row, index in enumerate(selected):
        for column, method in enumerate([None] + DISPLAY):
            if method is None:
                frame = observation[0, c + index - 1, 0]
            elif index <= gap:
                frame = arrays[(method, 17, gap)]["prediction_blind"][0, index - 1, 0]
            else:
                frame = arrays[(method, 17, gap)]["prediction_recovery"][0, index - gap - 1, 0]
            ax = axes[row, column]
            ax.imshow(frame, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title("Ground truth" if method is None else LABELS[method].replace(" (fractional start)", "").replace(", matched state", "\nmatched state"), fontsize=9)
            if column == 0:
                label = f"Hidden {index}" if index <= gap else f"Recovery {index-gap}\n{index-gap-1} new inputs"
                ax.set_ylabel(label, fontsize=9)
    fig.suptitle(f"Fixed test episode 0: {gap} hidden frames and recovery", x=0.075, ha="left", y=0.985, fontsize=16)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.93, bottom=0.07, wspace=0.06, hspace=0.14)
    save(fig, reports / "assets", "prediction_contact_sheet", "Training seed 17, fixed test episode 0. Same observed prefix and known camera actions. Every recovery output precedes its current image input.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/occlusion_20261019")
    parser.add_argument("--reports", default="reports/occlusion")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run, reports = root / args.run, root / args.reports
    cfg, results, arrays = load_run(run)
    if args.check_only:
        print(json.dumps({"valid": True, "runs": len(results), "gap_arrays": len(arrays)}))
        return
    if reports.resolve() == (root / "reports").resolve():
        raise ValueError("Use a dedicated report subdirectory; first-pilot assets are preserved")
    paired_path = run / "paired_summary.json"
    if not paired_path.is_file():
        raise RuntimeError("Run scripts/check_occlusion_run.py before generating final visualizations")
    paired = json.loads(paired_path.read_text(encoding="utf-8"))
    diagnostics = load_diagnostics(run, cfg)
    assets = reports / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    kernels = make_plots(cfg, results, arrays, assets)
    diagnostic_plot = make_diagnostic_plot(cfg, diagnostics, assets)
    make_demo(run, reports, cfg, results, arrays)
    metadata = {"run": str(run.relative_to(root)), "config": cfg, "seeds": cfg["seeds"], "test_episodes": cfg["test_episodes"],
                "primary_gap": cfg["primary_gap"], "primary_tail_frames": cfg["primary_tail_frames"],
                "range_definition": "Minimum and maximum of training-seed means; not a confidence interval",
                "demo": {"seed": 17, "episode_indices": [0, 1, 2, 3], "default_episode": 0,
                         "selection": "First four locked test episodes, without outcome-based selection"},
                "source_results_sha256": hashlib.sha256((run / "results.json").read_bytes()).hexdigest(),
                "source_examples_sha256": hashlib.sha256((run / "test_examples.npz").read_bytes()).hexdigest(),
                "paired_source": str(paired_path.relative_to(root)),
                "paired_source_sha256": hashlib.sha256(paired_path.read_bytes()).hexdigest(),
                "paired_comparisons": paired,
                "per_seed_results": [{key: row[key] for key in
                                      ("method", "seed", "best_step", "best_validation_weighted_mse",
                                       "resources", "spectrum_weights", "rho", "gaps")} for row in results],
                "summary": aggregate(cfg, results, arrays), "kernels": kernels,
                "mechanism_diagnostics": diagnostics}
    (reports / "results_summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"demo": str(reports / "demo.html"), "plots": 6 + int(diagnostic_plot), "method_seed_pairs": len(results)}))


if __name__ == "__main__":
    main()
