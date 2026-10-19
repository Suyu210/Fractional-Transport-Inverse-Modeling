# Data and causality contract

## Sources and use

The study uses the MAESTRO Real development set of environmental sound recordings, available as Zenodo record [7244360](https://zenodo.org/records/7244360). The provider permits experimental and non-commercial use; the original license notice is retained in the data directory. Downloads must pass the official MD5 checks, and ZIP archives must pass CRC checks. Feature metadata also record the SHA256 of each source WAV.

Raw audio, annotations, download parts and caches remain local and are excluded from this repository. The increment includes scripts, protocols, aggregate metrics, per-recording statistics and figures with documented sources. Official sources, checksums and the complete data license are listed in [data/README.md](../data/README.md).

## Verified annotation properties

- The 49 recording-level annotation files contain 67,159 rows; every interval is one second wide.
- The soft annotations cover 17 classes; the official evaluation uses 11. Annotators are given 6 candidate classes for each acoustic scene.
- Missing per-second annotation rows within a scene are set to zero according to the data export convention. Classes not offered for that scene are masked in the primary analysis. Neither treatment amounts to independent human confirmation that a sound is absent.
- One soft label exceeds 1 by approximately 0.0000000313. The original file is preserved; the loader clips this rounding excess to 1 and records the number of affected values. It must reject values that exceed the permitted rounding tolerance.
- Labels are constructed from overlapping ten-second annotation windows. A one-second output grid does not imply one-second accuracy for physical event boundaries.

## Discrepancies in the source descriptions

Zenodo gives the development-set duration as 189 minutes 52 seconds, while the bundled README states 97 minutes 4 seconds and lists an incomplete set of classes. The experiment checks the actual annotations, audio headers and a pinned version of the official class definitions. The audio inspection section of `reports/data_audit.json` records the measured duration. Duration figures in the source descriptions are not treated as measurements until the audio has been downloaded and inspected.

## Data splits

The five official folds are fixed by original recording ID. Their training/validation/test counts are 26/12/11, 27/12/10, 27/12/10, 27/12/10 and 28/13/8. The three sets are disjoint within each fold, and the five test sets evaluate every original recording exactly once. Segments retain their original recording ID, and memory must reset between recordings.

The official recording-level splits prevent direct overlap of the same recording. The available metadata do not establish independence of all locations, people or recording conditions, so the results do not establish cross-location generalization.

## Causality and metrics

Inputs use only samples already acquired before the prediction timestamp. Centered STFTs, bidirectional recurrent networks, whole-recording normalization and padding with future audio are excluded. Frontend and classifier causality are tested separately.

The primary loss is squared error against per-second soft labels, measuring agreement with annotator consensus. Class thresholds are selected on validation data. Scene masking differs from the official evaluation, which zero-fills across all evaluation classes. Results must state this difference, and these scores cannot be compared directly with the official leaderboard.
