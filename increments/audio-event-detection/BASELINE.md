# Audio baseline 0.1.0

Prepared for review on 19 October 2026. The experiment was conducted on 12 October 2026. The planned release tag is `audio-memory-v0.1.0`; this local candidate does not establish a published tag.

## Contract

This directory is an independent FTIM increment. Its scripts resolve data and output paths relative to this directory. It does not import, replace, or alter the transport solver, inverse-model code, or the visual increment.

The baseline includes the causal log-mel frontend, official recording-level split handling, context windows, ridge selection, threshold selection, synthetic controls, scene/class diagnostics, tests, and scientific reports. It establishes the history-availability experiment. The equal-state fractional-kernel comparison is prospective.

## Scientific anchors

- Data: MAESTRO Real, Zenodo record 7244360; 49 recordings, 189 min 51.54 s measured from WAV headers, 9,899 retained evaluation bins.
- Official folds and class definitions: `marmoi/dcase2023_task4b_baseline`, commit `1f9e1a04d03ee17d4124b3e860867e6b0ae27662`.
- Evaluation: five official recording-level folds, common 30-second warm-up, scene-available labels, equal-record primary squared error; validation-only model and threshold selection.
- Result: selected 30-second history gives 0.03478845 Brier versus 0.03580163 for selected 5-second history; relative reduction 2.83%.
- Reference implementation: [experiment provenance](reports/experiment_provenance.json) records the original numerical-source and result hashes; [baseline manifest](baseline.json) identifies this complete publication candidate.

The computational feature, training, scoring, and diagnostic code and the numerical result files are retained from the original experiment. Publication changes add navigation, an explicit research progression, data-source records, and a pinned default official-metadata version. Fresh source snapshots written by `scripts/capture_manifest.py` go to ignored `runs/`, preserving the original experiment record.

## Reproduction and regression

Use the commands in [README.md](README.md). `python -m unittest discover -s tests -v` runs without downloading the research dataset. It checks temporal causality, chunk invariance, PCM handling, record isolation, label masks, selection rules, out-of-fold alignment, descriptive resampling, and pinned source retrieval.

A full reproduction obtains the original data, verifies official MD5 checksums and ZIP CRC, fetches the pinned official metadata, extracts features, fits the five folds, and writes new predictions under `runs/context_reproduction/`. The analysis script independently decomposes those saved predictions. The dependency versions and Python runtime used for the reported experiment are in [experiment provenance](reports/experiment_provenance.json).

The published evidence includes aggregate metrics, each recording's scores, paired differences, source-data checks, a result figure, and mechanism diagnostics. Raw audio, per-second annotation files, downloaded archives, feature arrays, and exported predictions are acquired or regenerated locally. Official source URLs, archive checksums, and the full MAESTRO license are supplied in [data/](data/README.md).

## Next baseline

Keep the present window experiment as the reference. Add fixed-capacity kernels, training-recording subsets, and measured streaming resources as a separate stage with its own protocol and result files. Changes in metric weighting or annotation interpretation require an explicit comparison to this baseline.

