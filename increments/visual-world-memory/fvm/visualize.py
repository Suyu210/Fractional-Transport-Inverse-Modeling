"""Render held-out pilot results and a fixed-example, offline prediction demo.

Run after every configured method/seed has completed:
    python -m fvm.visualize --run runs/pilot_20261014

Plots use all test episodes and all configured seeds. Demo examples are always
the first four locked test episodes, with seed 17 / episode 0 selected first.
Only display pixels are rounded to 8 bits; metrics retain saved precision.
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
from PIL import Image, ImageDraw, ImageFont


LABELS = {
    "fractional_aligned": "Fractional + alignment",
    "free_aligned": "Free spectrum + alignment",
    "exponential_aligned": "Exponential + alignment",
    "persistent_aligned": "Persistent + alignment",
    "fractional_unaligned": "Fractional, no alignment",
    "exponential_unaligned": "Exponential, no alignment",
}
COLORS = {
    "fractional_aligned": "#235789",
    "free_aligned": "#087f8c",
    "exponential_aligned": "#bc6c25",
    "persistent_aligned": "#646c78",
    "fractional_unaligned": "#235789",
    "exponential_unaligned": "#bc6c25",
}
DISPLAY_METHODS = ["fractional_aligned", "free_aligned", "exponential_aligned", "persistent_aligned"]
SHORT_LABELS = ["Ground truth", "Fractional", "Free spectrum", "Exponential", "Persistent"]


def load_results(run_dir: Path):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    expected = {(method, seed) for method in config["methods"] for seed in config["seeds"]}
    actual = {(result["method"], result["seed"]) for result in results}
    if actual != expected or len(results) != len(expected):
        raise RuntimeError(f"The run is incomplete: {len(actual)}/{len(expected)} method/seed results")
    arrays = {}
    for result in results:
        key = (result["method"], result["seed"])
        with np.load(run_dir / f"{key[0]}_seed{key[1]}" / "test_arrays.npz") as saved:
            arrays[key] = {name: saved[name].copy() for name in saved.files}
        if arrays[key]["weighted_mse"].shape != (config["test_episodes"], config["test_horizon"]):
            raise ValueError(f"Unexpected test metric shape for {key}")
        if not np.isclose(arrays[key]["weighted_mse"].mean(), result["test"]["weighted_mse"], rtol=1e-6):
            raise ValueError(f"Saved metrics disagree with result summary for {key}")
    return config, results, arrays


def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 16,
        "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#cbd0d5", "axes.labelcolor": "#232a31",
        "xtick.color": "#535d67", "ytick.color": "#535d67",
        "text.color": "#232a31", "savefig.facecolor": "white",
        "svg.fonttype": "none", "figure.dpi": 120,
    })


def save_figure(fig, assets: Path, stem: str, subtitle: str):
    fig.text(0.08, 0.02, subtitle, fontsize=8.5, color="#535d67", ha="left", va="bottom")
    fig.savefig(assets / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(assets / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_charts(run_dir, assets, config, results, arrays):
    apply_style()
    methods, seeds = config["methods"], config["seeds"]
    horizon = config["test_horizon"]
    by_key = {(r["method"], r["seed"]): r for r in results}
    summary_rows = []
    for method in methods:
        per_seed = np.array([arrays[(method, seed)]["weighted_mse"].mean() for seed in seeds])
        resources = [by_key[(method, seed)]["resources"] for seed in seeds]
        summary_rows.append({
            "method": method, "mean_weighted_mse": float(per_seed.mean()),
            "seed_weighted_mse": per_seed.tolist(),
            "state_kib": resources[0]["state_bytes_per_episode"] / 1024,
            "seed_p95_ms": [r["batch1_update_read_p95_ms"] for r in resources],
        })

    fig, ax = plt.subplots(figsize=(9.4, 6.1))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.32)
    for method in methods:
        values = np.stack([arrays[(method, seed)]["weighted_mse"].mean(axis=0) for seed in seeds])
        style = "--" if method.endswith("unaligned") else "-"
        color = COLORS[method]
        ax.plot(np.arange(1, horizon + 1), values.mean(0), label=LABELS[method], color=color, ls=style, lw=2,
                marker="o" if method == "fractional_aligned" else None,
                markevery=6, markersize=4, markeredgecolor="white", markeredgewidth=0.7)
        ax.fill_between(np.arange(1, horizon + 1), values.min(0), values.max(0), color=color, alpha=0.08)
    ax.axvline(config["train_horizon"], color="#7e8790", lw=1, ls=":")
    ax.text(config["train_horizon"] + 0.6, ax.get_ylim()[1] * 0.93, "Training horizon", fontsize=8, color="#68717a")
    ax.set(xlabel="Prediction horizon (frames after the observed prefix)", ylabel="Foreground-weighted MSE", xlim=(1, horizon), ylim=(0, None))
    ax.set_title("Prediction error as the blind rollout grows", loc="left", pad=16)
    ax.grid(axis="y", color="#e9ecef", lw=0.7)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.23), ncol=2, frameon=False, fontsize=9)
    save_figure(fig, assets, "error_by_horizon", f"{config['test_episodes']} fixed test episodes; {len(seeds)} training seeds. Curves: episode/seed means. Shading: range of seed means, not a confidence interval.")

    fig, ax = plt.subplots(figsize=(9.4, 5.7))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.88, bottom=0.18)
    offsets = {
        "fractional_aligned": (-12, -30), "free_aligned": (-12, 16),
        "exponential_aligned": (13, -28), "persistent_aligned": (13, 12),
        "fractional_unaligned": (-12, 14), "exponential_unaligned": (13, 18),
    }
    for row in summary_rows:
        method = row["method"]
        marker = "X" if method.endswith("unaligned") else "o"
        values = np.array(row["seed_weighted_mse"])
        ax.scatter([row["state_kib"]] * len(values), values, s=24, marker=marker,
                   facecolors="none", edgecolors=COLORS[method], alpha=0.5)
        ax.scatter(row["state_kib"], row["mean_weighted_mse"], s=68, marker=marker, color=COLORS[method], zorder=3)
        dx, dy = offsets[method]
        ax.annotate(LABELS[method], (row["state_kib"], row["mean_weighted_mse"]), xytext=(dx, dy),
                    textcoords="offset points", ha="right" if dx < 0 else "left", fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": "#bcc3c9", "lw": 0.6})
    ax.set(xlabel="Actual persistent state per episode (KiB, FP32)", ylabel="Mean foreground-weighted MSE",
           xlim=(0, max(r["state_kib"] for r in summary_rows) * 1.09), ylim=(0, None))
    ax.set_xticks([0, 243, 486, 729, 972])
    ax.set_title("Prediction accuracy and actual memory use", loc="left", pad=16)
    ax.grid(axis="y", color="#e9ecef", lw=0.7)
    save_figure(fig, assets, "error_vs_state", "Each filled mark is a method mean; open marks are training seeds. Fractional/free: equal state size; single-mode references: smaller actual state.")

    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    fig.subplots_adjust(left=0.31, right=0.96, top=0.86, bottom=0.16)
    ordered = sorted(summary_rows, key=lambda row: np.mean(row["seed_p95_ms"]))
    for i, row in enumerate(ordered):
        values = np.array(row["seed_p95_ms"])
        avg = values.mean()
        ax.barh(i, avg, color=COLORS[row["method"]], alpha=0.8, height=0.6,
                hatch="//" if row["method"].endswith("unaligned") else None)
        ax.plot(values, [i] * len(values), "o", ms=4, color="#232a31")
        ax.text(max(values.max(), avg) + 0.12, i, f"{avg:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(ordered)), [LABELS[row["method"]] for row in ordered])
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(row["seed_p95_ms"]) for row in ordered) * 1.18)
    ax.set_xlabel("P95 update + prediction latency (ms, batch size 1)")
    ax.set_title("Measured recurrent inference latency", loc="left", pad=16)
    ax.grid(axis="x", color="#e9ecef", lw=0.7)
    ax.set_axisbelow(True)
    environment = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    save_figure(fig, assets, "latency_p95", f"{environment.get('gpu', environment['device'])}. Bars: mean across seed checkpoints; dots: each checkpoint's measured P95. Includes observe + advance + read.")

    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.29)
    ages = np.arange(97)
    target = (1 + ages) ** -0.5
    ax.plot(ages, target, color="#242a30", lw=2, ls=":", label=r"Target: $(1 + a)^{-1/2}$")
    kernel_rows = {"age": ages.tolist(), "target": target.tolist()}
    for method in DISPLAY_METHODS:
        curves = []
        for seed in seeds:
            checkpoint = torch.load(run_dir / f"{method}_seed{seed}" / "model.pt", map_location="cpu", weights_only=True)
            state = checkpoint["weights"]
            rho = state["rho"].numpy().astype(float)
            if "weight_logits" in state:
                weight = state["weight_logits"].softmax(0).numpy().astype(float)
            else:
                weight = state["fixed_weights"].numpy().astype(float)
            gain = np.ones_like(rho) if method.startswith("persistent") else 1 - rho
            curve = ((weight * gain)[:, None] * rho[:, None] ** ages[None]).sum(0)
            curves.append(curve / curve[0])
        curves = np.stack(curves)
        kernel_rows[method] = curves.tolist()
        ax.plot(ages, curves.mean(0), color=COLORS[method], lw=2, label=LABELS[method].replace(" + alignment", ""))
        ax.fill_between(ages, curves.min(0), curves.max(0), color=COLORS[method], alpha=0.1)
    ax.set(xlabel="Memory age (frames)", ylabel="Normalized injected impulse weight", xlim=(0, 96), ylim=(0, 1.04))
    ax.set_title("Temporal retention before evidence normalization", loc="left", pad=16)
    ax.grid(axis="y", color="#e9ecef", lw=0.7)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.20), ncol=3, frameon=False, fontsize=9)
    save_figure(fig, assets, "memory_kernels", "Weights include each mode's injection gain. Free spectrum: learned checkpoints. Persistent: retention of a single observation before any overwrite.")
    return summary_rows, kernel_rows


def to_pixels(array):
    return np.clip(np.rint(np.asarray(array) * 255), 0, 255).astype(np.uint8)


def font(size):
    for path in (Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/arial.ttf")):
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def make_gif_and_contact(assets, observations, predictions, context, horizon):
    size, gap, margin, head = 120, 14, 22, 98
    width, height = 5 * size + 4 * gap + 2 * margin, head + size + 52
    frames = []
    for t in range(context + horizon):
        frame = Image.new("RGB", (width, height), "#f7f8fa")
        draw = ImageDraw.Draw(frame)
        draw.text((margin, 13), "Visual prediction beyond the observed view", font=font(20), fill="#202830")
        phase = f"Observed input {t + 1}/{context} (shared input, not model prediction)" if t < context else f"Blind prediction {t - context + 1}/{horizon} | no new visual observations"
        draw.text((margin, 44), phase, font=font(13), fill="#526170")
        for col, label in enumerate(SHORT_LABELS):
            x = margin + col * (size + gap)
            draw.text((x, head - 23), label, font=font(13), fill="#202830")
            pixels = observations[0, t, 0] if col == 0 or t < context else predictions[DISPLAY_METHODS[col - 1]][0, t - context, 0]
            frame.paste(Image.fromarray(to_pixels(pixels)).convert("RGB").resize((size, size), Image.Resampling.NEAREST), (x, head))
        draw.text((margin, height - 31), "Training seed 17 | fixed test episode 0 | camera actions remain known", font=font(12), fill="#526170")
        frames.append(frame)
    frames[0].save(assets / "comparison.gif", save_all=True, append_images=frames[1:], duration=150,
                   loop=0, optimize=False, disposal=2)
    selected = [1, 12, 24, horizon]
    fig, axes = plt.subplots(len(selected), 5, figsize=(9.4, 8.5))
    for row, step in enumerate(selected):
        for col in range(5):
            array = observations[0, context + step - 1, 0] if col == 0 else predictions[DISPLAY_METHODS[col - 1]][0, step - 1, 0]
            axes[row, col].imshow(array, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(SHORT_LABELS[col], fontsize=10, pad=9)
            if col == 0:
                axes[row, col].set_ylabel(f"Horizon {step}", fontsize=10)
    fig.suptitle("Fixed-example open-loop predictions", x=0.08, ha="left", y=0.985, fontsize=16)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.07, wspace=0.08, hspace=0.12)
    save_figure(fig, assets, "prediction_contact_sheet", "Training seed 17, test episode 0. Same observed prefix and known camera actions for every model. Display range fixed to [0, 1].")


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Visual prediction with finite memory</title><style>
:root{font-family:"Segoe UI",Arial,sans-serif;color:#24303a;background:#f5f6f8;font-synthesis:none}
*{box-sizing:border-box}body{margin:0}.page{max-width:1160px;margin:38px auto;padding:0 26px 50px}.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;color:#657381}h1{font-size:30px;line-height:1.3;font-weight:650;margin:10px 0 14px}.lead{color:#536373;line-height:1.8;max-width:950px;margin:0 0 24px}.panel{background:white;border:1px solid #dce1e6;border-radius:12px;padding:24px}.toolbar{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin-bottom:20px}button,select{font:inherit;padding:8px 13px;border-radius:6px;border:1px solid #b7c3cd;background:white;color:#24303a}button{cursor:pointer}button.primary{background:#235789;color:white;border-color:#235789}label{font-size:14px;display:flex;align-items:center;gap:8px}.phase{margin-left:auto;font-size:14px;font-weight:600;color:#235789}.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:15px}.card{min-width:0}.card h2{font-size:14px;font-weight:650;margin:0 0 10px}.card p{font-size:12px;line-height:1.6;color:#627180;margin:8px 0}.card canvas{width:100%;aspect-ratio:1;background:#000;image-rendering:pixelated;display:block;border-radius:3px}.slider{display:flex;gap:15px;align-items:center;margin:24px 0 5px}.slider input{flex:1;accent-color:#235789;min-width:0}.slider output{width:75px;text-align:right;font-variant-numeric:tabular-nums;font-size:13px}.timeline{display:flex;gap:0;font-size:12px;color:#657381;margin:0 90px 17px 0}.timeline span:first-child{width:33.333%;border-top:3px solid #abb5bf;padding-top:7px}.timeline span:last-child{width:66.667%;border-top:3px solid #235789;padding:7px 0 0 8px}.detail{font-size:13px;color:#536373;line-height:1.9;border-top:1px solid #e3e7eb;padding-top:15px}.foot{font-size:12px;color:#687783;line-height:1.8;margin:18px 1px}.links{display:flex;gap:16px;flex-wrap:wrap;margin-top:16px}a{color:#235789;text-decoration:none;border-bottom:1px solid #b8cbdc}.noscript{padding:24px;background:white}.badge{font-size:12px;background:#edf2f6;color:#4c6275;padding:4px 7px;border-radius:4px;margin-left:8px}
@media(max-width:800px){.page{margin:22px auto;padding:0 14px 25px}h1{font-size:24px}.panel{padding:16px}.grid{grid-template-columns:repeat(3,minmax(0,1fr))}.phase{margin-left:0;width:100%}}@media(max-width:480px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.toolbar{gap:10px}.card h2{font-size:13px}}
</style></head><body><main class="page"><div class="eyebrow">Fractional visual memory · first pilot</div>
<h1>How does a model keep predicting after observations stop?</h1>
<p class="lead">Observe __CONTEXT__ consecutive frames, then predict __HORIZON__ frames using only known camera actions and the stored memory. Compare the true local view with four memory models on the same test scene. Every displayed prediction comes from saved test outputs.</p>
<section class="panel"><div class="toolbar"><button id="play" class="primary">Play</button><button id="reset">Reset to first observation</button><label>Test episode<select id="episode"><option value="0">0 · default</option><option value="1">1</option><option value="2">2</option><option value="3">3</option></select></label><label>Speed<select id="speed"><option value="4">4 fps</option><option value="8" selected>8 fps</option><option value="12">12 fps</option></select></label><span id="phase" class="phase"></span></div>
<div class="grid" id="cards"></div><div class="slider"><input id="frame" type="range" min="0" max="__MAXFRAME__" value="__CONTEXT__" aria-label="Frame"><output id="position"></output></div><div class="timeline"><span>Observed prefix</span><span>Prediction without new images</span></div><div class="detail" id="detail"></div></section>
<p class="foot">Training seed 17; the first four test episodes (0–3), selected before examining results. Playback starts at episode 0's first prediction. Summary plots cover all __EPISODES__ test trajectories and __SEEDS__ training seeds. Images use 8-bit grayscale; metrics use the original prediction precision.<br>__RUN__ · Partially observed motion on a two-dimensional torus · View __PATCH__ × __PATCH__; the complete world and true object velocities are not model inputs.</p>
<div class="links"><a href="assets/comparison.gif">Fixed-episode GIF</a><a href="assets/prediction_contact_sheet.png">Prediction comparison</a><a href="assets/error_by_horizon.png">Error by prediction horizon</a><a href="assets/error_vs_state.png">Error and state capacity</a><a href="assets/latency_p95.png">Measured latency</a><a href="assets/memory_kernels.png">Memory kernels</a></div>
<noscript><div class="noscript">This demonstration requires JavaScript. The GIF and static figures above provide an alternative view of the results.</div></noscript></main>
<script id="payload" type="application/json">__PAYLOAD__</script><script>
const D=JSON.parse(document.getElementById('payload').textContent);
function bytes(s){return Uint8Array.from(atob(s),c=>c.charCodeAt(0));}
const obs=bytes(D.observation),pred=D.prediction.map(bytes),P=D.patch,C=D.context,H=D.horizon,T=C+H;
const titles=['True local view','Fractional memory','Free-spectrum memory','Single-exponential memory','Persistent memory'];
const descriptions=['Ground-truth reference',...D.state_kib.map((k,i)=>`Temporal modes: ${i<2?D.modes:1} · ${k} KiB`)];
const cards=document.getElementById('cards');let canvases=[],phaseNotes=[];
titles.forEach((title,i)=>{const card=document.createElement('article');card.className='card';const head=document.createElement('h2');head.textContent=title;const canvas=document.createElement('canvas');canvas.width=P;canvas.height=P;const note=document.createElement('p');note.textContent=descriptions[i];card.append(head,canvas,note);cards.append(card);canvases.push(canvas);phaseNotes.push(note);});
let episode=0,frame=C,playing=false,timer=null;
function paint(canvas,data,offset){const ctx=canvas.getContext('2d');const image=ctx.createImageData(P,P);for(let i=0;i<P*P;i++){const value=data[offset+i];image.data[4*i]=value;image.data[4*i+1]=value;image.data[4*i+2]=value;image.data[4*i+3]=255;}ctx.putImageData(image,0,0);}
function draw(){paint(canvases[0],obs,(episode*T+frame)*P*P);for(let i=1;i<5;i++){if(frame<C){paint(canvases[i],obs,(episode*T+frame)*P*P);phaseNotes[i].textContent='Shared observed input (not a prediction)';}else{paint(canvases[i],pred[i-1],(episode*H+frame-C)*P*P);phaseNotes[i].textContent=descriptions[i];}}document.getElementById('frame').value=frame;document.getElementById('position').textContent=`${frame+1} / ${T}`;document.getElementById('phase').textContent=frame<C?`Observed ${frame+1} / ${C}`:`Unobserved prediction ${frame-C+1} / ${H}`;let text=frame<C?'The models are building memory from the observed images. All four model panels show their shared input at this stage.':'Image input has stopped. The current prediction uses only stored memory and known camera actions.';if(frame>0){const action=D.action[episode][frame-1];text+=` Camera displacement: dy=${action[0]}, dx=${action[1]}.`;}document.getElementById('detail').textContent=text;}
function pause(){playing=false;clearInterval(timer);document.getElementById('play').textContent='Play';}
function play(){pause();playing=true;document.getElementById('play').textContent='Pause';timer=setInterval(()=>{if(frame>=T-1){pause();return;}frame++;draw();},1000/Number(document.getElementById('speed').value));}
document.getElementById('play').onclick=()=>{if(playing)pause();else{if(frame===T-1)frame=0;play();draw();}};
document.getElementById('reset').onclick=()=>{pause();frame=0;draw();};
document.getElementById('frame').oninput=e=>{pause();frame=Number(e.target.value);draw();};
document.getElementById('episode').onchange=e=>{pause();episode=Number(e.target.value);draw();};
document.getElementById('speed').onchange=()=>{if(playing)play();};draw();
</script></body></html>'''


def make_demo(run_dir, reports, config, arrays):
    if 17 not in config["seeds"]:
        raise ValueError("The fixed demonstration requires training seed 17")
    with np.load(run_dir / "test_examples.npz") as saved:
        observations, actions = saved["observation"], saved["action"]
    predictions = {method: arrays[(method, 17)]["prediction"] for method in DISPLAY_METHODS}
    context, horizon, patch = config["context_frames"], config["test_horizon"], config["patch_size"]
    if observations.shape != (4, context + horizon, 1, patch, patch):
        raise ValueError("The demo requires the four preselected test episodes")
    for method, prediction in predictions.items():
        if prediction.shape != (4, horizon, 1, patch, patch) or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid saved prediction for {method}")
    payload = {
        "context": context, "horizon": horizon, "patch": patch, "modes": config["modes"],
        "state_kib": [json.loads((run_dir / f"{m}_seed17" / "result.json").read_text(encoding="utf-8"))["resources"]["state_bytes_per_episode"] / 1024 for m in DISPLAY_METHODS],
        "observation": base64.b64encode(to_pixels(observations).tobytes()).decode("ascii"),
        "prediction": [base64.b64encode(to_pixels(predictions[m]).tobytes()).decode("ascii") for m in DISPLAY_METHODS],
        "action": actions.astype(int).tolist(),
    }
    html = HTML
    replacements = {
        "__CONTEXT__": str(context), "__HORIZON__": str(horizon), "__MAXFRAME__": str(context + horizon - 1), "__PATCH__": str(patch),
        "__EPISODES__": str(config["test_episodes"]), "__SEEDS__": str(len(config["seeds"])),
        "__RUN__": run_dir.name, "__PAYLOAD__": json.dumps(payload, separators=(",", ":")),
    }
    for key, value in replacements.items():
        html = html.replace(key, value)
    (reports / "demo.html").write_text(html, encoding="utf-8")
    make_gif_and_contact(reports / "assets", observations, predictions, context, horizon)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/pilot_20261014")
    parser.add_argument("--reports", default="reports")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run_dir, reports = root / args.run, root / args.reports
    config, results, arrays = load_results(run_dir)
    assets = reports / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    summary, kernels = make_charts(run_dir, assets, config, results, arrays)
    make_demo(run_dir, reports, config, arrays)
    metadata = {
        "run": str(run_dir.relative_to(root)), "training_seeds": config["seeds"],
        "test_episodes": config["test_episodes"], "context_frames": config["context_frames"],
        "prediction_horizon": config["test_horizon"], "demo_seed": 17,
        "demo_episode_indices": [0, 1, 2, 3], "default_episode": 0,
        "selection": "Fixed first four test episodes; no outcome-based selection",
        "metric_grain": "Equal-weight episode and seed mean; horizon is an ordered frame index",
        "display_precision": "8-bit grayscale; metrics use saved floating-point arrays",
        "source_results_sha256": hashlib.sha256((run_dir / "results.json").read_bytes()).hexdigest(),
        "source_examples_sha256": hashlib.sha256((run_dir / "test_examples.npz").read_bytes()).hexdigest(),
        "summary": summary, "kernels": kernels,
    }
    (assets / "visualization_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"demo": str(reports / "demo.html"), "assets": str(assets), "plots": 5, "gif_frames": config["context_frames"] + config["test_horizon"]}))


if __name__ == "__main__":
    main()
