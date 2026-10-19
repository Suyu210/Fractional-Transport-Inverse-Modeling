# Research increments: finite memory for perception

FTIM studies how nonlocal transport connects hidden physical states to an observed production curve. Two independent research increments ask how a compact state can retain useful history for perception. Each has its own model, evidence, dependencies, tests and version record.

| Increment | Research question | Baseline | Start here |
|---|---|---|---|
| Sound event detection | What does longer acoustic history contribute, and how can a fixed-size state retain it? | 0.1.1: causal history screening on real recordings | [Audio research story](audio-event-detection/README.md) |
| Visual world memory | What can a small model still predict after observations stop? | 0.2.2: motion memory, long occlusions and numerical mechanisms | [Visual research story](visual-world-memory/README.md) |

The original reservoir study remains in the repository root. The increments run from their own directories and do not import or modify the reservoir solver. Install each increment's dependencies separately; the root installation continues to cover the FTIM paper case.

## Independent versions

Each directory contains `VERSION`, `BASELINE.md`, `CHANGELOG.md` and `baseline.json`. The last file identifies the exact files in this version by SHA-256. Component versions advance independently: an audio update does not renumber the visual baseline, and neither renumbers the reservoir study. Research stages described in the change records are retrospective descriptions of completed work; version labels identify this delivery's snapshots.

Recorded experiments, mathematical explanations and proposed experiments have distinct roles. The audio baseline establishes the value of historical context; its fractional-versus-free comparison is the next experiment. The visual baseline already compares temporal kernels and includes the numerical diagnoses that changed the interpretation of its single-scale comparison.

## Run independently

Follow the commands in the chosen increment's README after entering its directory. The repository-root test command continues to collect only the original FTIM tests. Each increment has a separate test configuration, dataset acquisition procedure and result directory.

Verify both recorded file baselines from the repository root:

```sh
python increments/check_baselines.py
```
