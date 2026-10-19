"""Audit MAESTRO Real sources, recording splits, annotations and WAV headers.

Only official public manifests are downloaded. Audio and annotations are read-only.
Run again after audio extraction; use --require-audio for a complete dataset check.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import urllib.request
import wave

ROOT = Path(__file__).resolve().parents[1]
REPO = "marmoi/dcase2023_task4b_baseline"
PINNED_COMMIT = "1f9e1a04d03ee17d4124b3e860867e6b0ae27662"
ZENODO = "https://zenodo.org/records/7244360"
TASK = "https://dcase.community/challenge2023/task-sound-event-detection-with-soft-labels"
PAPER = "https://arxiv.org/abs/2302.14572"


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def get_bytes(url):
    request = urllib.request.Request(url, headers={"User-Agent": "FractionalAudioMemory-data-audit/0.1"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()


def official_metadata(root, offline, refresh, errors):
    metadata = root / "data/metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    provenance_path = metadata / "official_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
    sources = provenance.setdefault("files", {})
    commit = provenance.get("commit")
    if not commit and not refresh and not offline:
        commit = PINNED_COMMIT
        provenance.update(repository=f"https://github.com/{REPO}", commit=commit,
                          source_policy="Published pilot commit; --refresh opts into a later source version.")
    if refresh and not offline:
        url = f"https://api.github.com/repos/{REPO}/commits/main"
        try:
            commit = json.loads(get_bytes(url))["sha"]
            if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
                raise ValueError("Invalid official Git commit SHA")
            provenance.update(repository=f"https://github.com/{REPO}", commit=commit,
                              commit_lookup_url=url, retrieved_at=now())
        except Exception as exc:
            errors.append({"kind": "source_fetch", "url": url, "message": str(exc)})
    if not commit:
        errors.append({"kind": "missing_provenance", "message": "No official commit available; no split IDs invented."})
        return None, None

    def source(relative):
        destination = metadata / "official" / relative
        url = f"https://raw.githubusercontent.com/{REPO}/{commit}/{relative}"
        cached = destination.exists() and sources.get(relative, {}).get("commit") == commit
        if (not cached or refresh) and not offline:
            try:
                payload = get_bytes(url)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
                sources[relative] = {"url": url, "commit": commit, "sha256": hashlib.sha256(payload).hexdigest(),
                                     "retrieved_at": now(), "bytes": len(payload)}
            except Exception as exc:
                errors.append({"kind": "source_fetch", "url": url, "message": str(exc)})
        if not destination.exists() or sources.get(relative, {}).get("commit") != commit:
            errors.append({"kind": "missing_official_file", "path": str(destination), "url": url})
            return None
        payload = destination.read_bytes()
        if hashlib.sha256(payload).hexdigest() != sources[relative]["sha256"]:
            errors.append({"kind": "source_checksum", "path": str(destination)})
            return None
        return payload.decode("utf-8-sig")

    folds = {}
    for fold in range(1, 6):
        parts = {}
        for part in ("train", "val", "test"):
            text = source(f"development_folds/fold{fold}_{part}.csv")
            if text is None:
                continue
            rows = list(csv.DictReader(io.StringIO(text)))
            parts[part] = [Path(row["filename"].strip().replace("\\", "/")).stem for row in rows]
        folds[str(fold)] = parts
    config = source("config.py")
    classes = None
    if config is not None:
        extracted = {}
        for node in ast.parse(config).body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in ("labels_soft", "labels_hard"):
                        extracted[target.id] = ast.literal_eval(node.value)
        if set(extracted) != {"labels_soft", "labels_hard"}:
            errors.append({"kind": "class_contract", "message": "Official class lists not found"})
        else:
            classes = {"schema_version": 1, "soft_labels": extracted["labels_soft"],
                       "evaluation_labels": extracted["labels_hard"], "source": sources["config.py"],
                       "annotation_resolution_seconds": 1,
                       "annotation_window_seconds": 10, "annotation_hop_seconds": 1,
                       "training_target": "soft annotator consensus",
                       "hard_label_rule": "soft label > 0.5 (official evaluation.py)",
                       "missing_class_policy": "Missing rows or scene-unoffered classes are not verified negative observations. Official baseline zero-fills them; report this convention if adopted.",
                       "timing_interpretation": "Labels aggregate overlapping 10-second tagging windows; boundary errors describe agreement with 1-second consensus labels, not exact acoustic onset/offset."}
            save_json(metadata / "classes.json", classes)
    splits = {"schema_version": 1, "recording_id_format": "original recording filename stem",
              "source_repository": f"https://github.com/{REPO}", "source_commit": commit, "folds": folds}
    save_json(metadata / "splits.json", splits)
    save_json(provenance_path, provenance)
    return splits, classes


def annotation_audit(root, known_classes, errors):
    folder = root / "data/raw/development_annotation"
    paths = sorted(folder.rglob("*.txt")) if folder.exists() else []
    recordings = {}
    scene_files = Counter()
    scene_labels = defaultdict(set)
    value_counts = Counter()
    total_rows = 0
    boundary_roundoff = []
    for path in paths:
        recording = path.stem
        if recording in recordings:
            errors.append({"kind": "duplicate_annotation_id", "recording": recording})
            continue
        scene = recording.rsplit("_", 1)[0]
        labels = set()
        intervals = set()
        keys = set()
        counts = Counter()
        max_end = 0.0
        for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                fields = line.split("\t")
                if len(fields) != 4:
                    raise ValueError(f"Expected 4 tab-separated columns; got {len(fields)}")
                start, end, label, value = float(fields[0]), float(fields[1]), fields[2], float(fields[3])
                if not all(math.isfinite(v) for v in (start, end, value)) or not (0 <= start < end and -1e-6 <= value <= 1 + 1e-6):
                    raise ValueError("Invalid interval or soft-label range")
                if not 0 <= value <= 1:
                    boundary_roundoff.append({"recording": recording, "line": line_number, "value": value})
                    counts["unit_interval_roundoff_rows"] += 1
                key = (start, end, label)
                if key in keys:
                    raise ValueError("Duplicate interval/class row")
                keys.add(key)
                if abs(end - start - 1.0) > 1e-8 or abs(start - round(start)) > 1e-8:
                    counts["non_unit_second_bins"] += 1
                if known_classes and label not in known_classes:
                    counts["unknown_class_rows"] += 1
                labels.add(label)
                intervals.add((start, end))
                max_end = max(max_end, end)
                counts["rows"] += 1
                counts["positive_soft_rows"] += value > 0
                counts["explicit_zero_rows"] += value == 0
                counts["hard_positive_rows"] += value > 0.5
                counts["exact_threshold_rows"] += value == 0.5
            except ValueError as exc:
                errors.append({"kind": "annotation_row", "recording": recording, "line": line_number, "message": str(exc)})
        total_rows += counts["rows"]
        value_counts.update(counts)
        scene_files[scene] += 1
        scene_labels[scene].update(labels)
        recordings[recording] = {"path": path.relative_to(root).as_posix(), "scene": scene,
                                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                "observed_labels": sorted(labels), "unique_time_bins": len(intervals),
                                "max_annotation_end_seconds": max_end, **dict(counts),
                                "official_classes_without_rows": sorted(set(known_classes) - labels)}
    if not paths:
        errors.append({"kind": "missing_annotations", "path": str(folder)})
    return {"recording_count": len(recordings), "rows": total_rows,
            "row_counts": dict(value_counts), "scene_recording_counts": dict(scene_files),
            "unit_interval_roundoff": boundary_roundoff, "roundoff_tolerance": 1e-6,
            "roundoff_policy": "Raw files unchanged. Values outside [0,1] within tolerance are recorded, not rejected; model loaders should explicitly clip them and log the count.",
            "scene_observed_vocabularies": {k: sorted(v) for k, v in sorted(scene_labels.items())},
            "recordings": recordings,
            "absence_interpretation": "No row is not an independently verified negative; scene vocabularies show observed labels, not proof that other sounds cannot occur."}


def audio_audit(root, annotations, errors):
    folder = root / "data/raw/development_audio"
    paths = sorted(folder.rglob("*.wav")) if folder.exists() else []
    recordings = {}
    header_errors = []
    for path in paths:
        recording = path.stem
        if recording in recordings:
            errors.append({"kind": "duplicate_audio_id", "recording": recording})
            continue
        try:
            with wave.open(str(path), "rb") as stream:
                frames, sample_rate = stream.getnframes(), stream.getframerate()
                record = {"path": path.relative_to(root).as_posix(), "frames": frames,
                          "sample_rate_hz": sample_rate, "channels": stream.getnchannels(),
                          "sample_width_bytes": stream.getsampwidth(), "duration_seconds": frames / sample_rate,
                          "file_bytes": path.stat().st_size}
            recordings[recording] = record
            if recording in annotations["recordings"]:
                end = annotations["recordings"][recording]["max_annotation_end_seconds"]
                record["annotation_end_minus_audio_seconds"] = end - record["duration_seconds"]
                if end - record["duration_seconds"] > 1.0 + 1e-8:
                    errors.append({"kind": "annotation_beyond_audio", "recording": recording,
                                   "difference_seconds": end - record["duration_seconds"]})
        except (OSError, EOFError, wave.Error) as exc:
            header_errors.append({"recording": recording, "message": str(exc)})
    annotation_ids = set(annotations["recordings"])
    audio_ids = set(recordings)
    return {"wav_paths_found": len(paths), "headers_read": len(recordings), "header_errors": header_errors,
            "complete_against_annotations": bool(annotation_ids) and audio_ids == annotation_ids and not header_errors,
            "missing_audio_ids": sorted(annotation_ids - audio_ids), "audio_without_annotation": sorted(audio_ids - annotation_ids),
            "total_duration_seconds": sum(r["duration_seconds"] for r in recordings.values()),
            "recordings": recordings, "verification_scope": "WAV headers only; compressed archive integrity belongs to fetch_data.py."}


def split_audit(splits, annotation_ids, errors):
    result = {}
    test_counts = Counter()
    if splits is None:
        return {"available": False}
    for fold, parts in splits["folds"].items():
        sets = {part: set(parts.get(part, [])) for part in ("train", "val", "test")}
        overlaps = {f"{a}_{b}": sorted(sets[a] & sets[b])
                    for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
        union = set.union(*sets.values())
        duplicates = {p: sorted(x for x, n in Counter(parts.get(p, [])).items() if n > 1) for p in sets}
        valid = (set(parts) == set(sets) and not any(overlaps.values()) and not any(duplicates.values())
                 and union == annotation_ids and bool(union))
        if not valid:
            errors.append({"kind": "split_contract", "fold": fold})
        result[fold] = {"counts": {p: len(parts.get(p, [])) for p in sets}, "overlaps": overlaps,
                        "duplicates": duplicates, "union_count": len(union), "valid": valid,
                        "unmatched_manifest_ids": sorted(union - annotation_ids),
                        "annotations_absent_from_manifest": sorted(annotation_ids - union)}
        test_counts.update(parts.get("test", []))
    exactly_once = set(test_counts) == annotation_ids and all(n == 1 for n in test_counts.values())
    if not exactly_once:
        errors.append({"kind": "cross_validation_test_coverage", "message": "Test IDs are not exactly-once across five folds"})
    return {"available": True, "folds": result, "test_recordings_exactly_once": exactly_once,
            "test_multiplicities": dict(sorted(test_counts.items())),
            "interpretation": "Official recording IDs are disjoint within each fold. This does not establish independence between recording locations or capture sessions."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--offline", action="store_true", help="Read previously verified metadata without network")
    parser.add_argument("--refresh", action="store_true", help="Resolve latest official commit and refetch metadata")
    parser.add_argument("--require-audio", action="store_true", help="Exit nonzero unless all annotation IDs have readable WAV headers")
    args = parser.parse_args()
    if args.offline and args.refresh:
        parser.error("--offline and --refresh are mutually exclusive")
    root = args.root.resolve()
    errors = []
    splits, classes = official_metadata(root, args.offline, args.refresh, errors)
    annotations = annotation_audit(root, classes["soft_labels"] if classes else [], errors)
    audio = audio_audit(root, annotations, errors)
    split_report = split_audit(splits, set(annotations["recordings"]), errors)
    if annotations["recording_count"] != 49:
        errors.append({"kind": "development_count", "expected": 49, "observed": annotations["recording_count"]})
    if audio["header_errors"]:
        errors.append({"kind": "audio_headers", "errors": audio["header_errors"]})
    if args.require_audio and not audio["complete_against_annotations"]:
        errors.append({"kind": "audio_incomplete", "message": "--require-audio requested complete matching audio headers"})
    report = {"schema_version": 1, "generated_at": now(),
              "status": "failed" if errors else ("complete" if audio["complete_against_annotations"] else "annotations_complete_audio_pending"),
              "errors": errors, "sources": {"zenodo": ZENODO, "official_task": TASK, "annotation_method": PAPER,
                                               "official_repository": f"https://github.com/{REPO}"},
              "annotations": annotations, "audio": audio, "splits": split_report,
              "class_contract": classes,
              "known_source_conflict": {"zenodo_development_duration_seconds": 11392,
                                          "readme_development_duration_seconds": 5824,
                                          "resolution": "Use measured audio headers. README's 97m04s conflicts with Zenodo's 189m52s; do not silently copy either."},
              "license": {"url": ZENODO + "/files/LICENSE.txt?download=1",
                          "kind": "custom experimental and non-commercial",
                          "notice": "Retain full copyright notice and source acknowledgement; keep original data local and use official download links."},
              "causal_protocol": {"official_baseline_is_causal": False,
                                  "reason": "Bidirectional GRU and time-centered same-padded convolution in official model.py.",
                                  "threshold_policy": "Select deployment thresholds on validation; official best-threshold test F1 is an oracle diagnostic.",
                                  "context_caution": "Compare 5 to 15/30 seconds as well as 1 second. Annotation aggregation spans overlapping 10-second windows; extra context may fit label smoothing rather than latent acoustic memory."}}
    path = root / "reports/data_audit.json"
    save_json(path, report)
    print(json.dumps({"report": str(path), "status": report["status"], "annotation_recordings": annotations["recording_count"],
                      "audio_headers": audio["headers_read"], "audio_duration_seconds": audio["total_duration_seconds"],
                      "split_coverage_exactly_once": split_report.get("test_recordings_exactly_once"), "errors": errors}, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

