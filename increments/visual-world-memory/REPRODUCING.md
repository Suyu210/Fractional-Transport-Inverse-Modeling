# Reproduce the visual-memory studies

All commands below run **inside this component**, not at the FTIM repository root. The examples use a standard Python environment and work from a nested checkout.

~~~powershell
cd increments/visual-world-memory
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

On Linux or macOS, activate the environment with:

~~~sh
source .venv/bin/activate
~~~

Install a PyTorch build appropriate for the machine. The reported experiments used Python 3.14.3, PyTorch 2.12.1 with CUDA 13.0, NumPy 2.4.4 and an RTX 4060 Laptop GPU. The requirements file declares minimum dependency versions; hardware and library differences may produce small numerical differences. Each new run records its actual environment.

## Download data and check the interface

The generator verifies the original MNIST archive checksums before loading. Raw data stay local.

~~~powershell
python -c "from fvm.data import ensure_mnist; ensure_mnist('data/mnist', download=True)"
python -m pytest -q
~~~

The full suite contains 57 tests plus 16 subtests. It checks data identities, coordinate transport, causality, masks, state bytes, kernels, gradients, losses and model selection. Tests using real MNIST archives require the download above.

For a clean-clone check before obtaining data, run the four model/protocol modules:

~~~powershell
python -m pytest -q tests/test_models.py tests/test_protocol.py tests/test_occlusion_models.py tests/test_occlusion_protocol.py
~~~

This subset contains 39 tests plus 16 subtests. [Data preparation and attribution](data/README.md) describes the on-demand moving worlds.

## v0.1 — Motion-memory pilot

A small resource probe checks the model's execution path. The full experiment then trains all six methods on the original two seeds:

~~~powershell
python -m fvm.experiment --config configs/resource_probe.json --probe --methods fractional_aligned free_aligned --seeds 17 --run runs/probe
python -m fvm.experiment --config configs/pilot.json --run runs/pilot
python scripts/check_run.py --run runs/pilot --full-dataset-hashes
python -m scripts.benchmark_runtime --run runs/pilot
python -m fvm.visualize --run runs/pilot --reports runs/pilot/figures
~~~

The checker regenerates the data digests, verifies checkpoint selection and independently recomputes metrics from a CPU replay of four fixed examples per model. The runtime command adds batch-one CPU and GPU measurements. Visualizations read the saved model outputs; they do not retrain.

The checked-in [pilot result summary](reports/results.json) records the original experiment. A reproduction's plots go to the new run directory above, preserving the published figures.

## v0.2 — Short training, long occlusion

First select single-scale time constants using only short validation. Then run the locked five-seed comparison:

~~~powershell
python -m fvm.occlusion_experiment --config configs/occlusion.json --tune --run runs/occlusion_tuning
python -m fvm.occlusion_experiment --config runs/occlusion_tuning/selected_config.json --run runs/occlusion
python scripts/check_occlusion_run.py --run runs/occlusion --tuning-run runs/occlusion_tuning --full-dataset-hashes
~~~

The configuration includes candidate time constants. The effective formal configuration is the generated selection file; in the reported experiment both selected time constants were two frames. The formal runner automatically uses CUDA when available and otherwise uses CPU. No long-gap test score enters tuning or checkpoint selection.

The two diagnostics use completed checkpoints:

~~~powershell
python scripts/analyze_occlusion_timescales.py --run runs/occlusion --tuning-run runs/occlusion_tuning
python scripts/analyze_occlusion_floor.py --run runs/occlusion --device cpu --threads 4
python -m fvm.occlusion_visualize --run runs/occlusion --reports runs/occlusion/figures
~~~

The floor diagnostic can use GPU by choosing the CUDA device option. It first replays each original checkpoint with the original floor and verifies the saved metric, then evaluates the smaller floor. The time-scale diagnostic evaluates the existing eight tuning candidates without replacing the formal short-validation choices.

The generated report folder contains seven plots, numerical summaries and an offline HTML demonstration. Formal results, diagnostic results and newly generated figures have separate paths.

## Output and rerun rules

Each run writes its effective configuration, environment, source digests, split digests, training/validation traces, selected checkpoint, metrics and saved examples. Existing compatible completed runs can resume. Use a fresh run name when changing configuration or source; the runner rejects mismatched saved configuration or source hashes.

All output paths above are relative to this component. No command requires the original development folder, modifies the parent FTIM experiment, or depends on a sibling increment.

The checked-in result summaries retain the measured historical scores. A reproduction is checked by its recorded configuration, data identities, selection rules and quantitative comparison; exact floating-point equality across different accelerators is not a requirement.

