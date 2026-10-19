# MAESTRO Real sources

The audio baseline uses **MAESTRO Real — Multi-Annotator Estimated Strong Labels**, provided by the **Machine Listening Group at Tampere University**. The source is [Zenodo record 7244360](https://zenodo.org/records/7244360), DOI [10.5281/zenodo.7244360](https://doi.org/10.5281/zenodo.7244360).

The data's [full original license](LICENSE.MAESTRO.txt) is retained here. It permits experimental and non-commercial use subject to its stated conditions, including the complete copyright notice and source acknowledgement. The repository's software license does not replace the MAESTRO data terms. Research figures and statistics in this increment are derived from this dataset.

[sources.json](sources.json) records official archive URLs, file sizes, MD5 checksums, and hashes of the official fold/class source files. Audio and per-second annotations are downloaded directly from the provider and are not bundled here.

## Acquisition

Run from the audio increment directory:

```powershell
python scripts/fetch_data.py
python scripts/download_audio.py
python scripts/fetch_data.py --audio
python scripts/audit_data.py --require-audio
```

The first command downloads the small source files and annotation archive. The second obtains the large audio archive in resumable ranges and verifies its complete MD5. The third verifies that archive again, checks ZIP CRC and member paths, then extracts it. The audit retrieves official folds and class definitions pinned to commit `1f9e1a04d03ee17d4124b3e860867e6b0ae27662`, checks all 49 recording IDs, and verifies WAV headers. Subsequent audits may use `--offline`.

The source commit remains fixed for reproducing this baseline. `--refresh` explicitly changes the official metadata version; use it only when preparing a new experimental baseline.

## Local layout

| Directory | Locally generated content |
|---|---|
| `raw/` | Original licenses, metadata, ZIP archives, range parts, WAV files, and annotation files |
| `metadata/` | Retrieved official split/class sources and derived machine-readable contracts |
| `features/` | One-second features with source WAV SHA256 and frontend metadata |

All three generated directories are ignored by Git. The source records and this license remain tracked. Measured dataset duration is 189 min 51.54 s; the [data audit](../reports/data_audit.json) retains the discrepancy between the source README duration and measured audio headers.

For annotation construction, cite Martín-Morató and Mesaros, [Strong Labeling of Sound Events Using Crowdsourced Weak Labels and Annotator Competence Estimation](https://arxiv.org/abs/2302.14572), and consult the [DCASE 2023 Task 4B description](https://dcase.community/challenge2023/task-sound-event-detection-with-soft-labels).

