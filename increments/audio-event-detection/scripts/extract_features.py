"""Extract reproducible causal features from local development WAV files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.io import wavfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from audio_features import CausalLogMel, FEATURE_VERSION, N_MELS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_file(wav_path: Path, input_dir: Path, output_dir: Path) -> dict:
    sample_rate, samples = wavfile.read(wav_path)
    extractor = CausalLogMel(sample_rate)
    started = time.perf_counter()
    x, end_times = extractor.push(samples)
    elapsed = time.perf_counter() - started
    fingerprint = sha256(wav_path)
    relative = wav_path.relative_to(input_dir)
    output_path = output_dir / relative.with_suffix(".npz")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "feature_version": FEATURE_VERSION,
        "source_relative_path": relative.as_posix(),
        "wav_sha256": fingerprint,
        "sample_rate": int(sample_rate),
        "sample_count": int(samples.shape[0]),
        "channels": 1 if samples.ndim == 1 else int(samples.shape[1]),
        "source_dtype": str(samples.dtype),
        "channel_rule": "scale integer PCM then arithmetic mean across channels",
        "n_mels": N_MELS,
        "window_samples": extractor.window_samples,
        "hop_samples": extractor.hop_samples,
        "fft_samples": extractor.n_fft,
        "frequency_bounds_hz": [80.0, min(8000.0, sample_rate / 2.0)],
        "frame_rule": "right-aligned frames plus a leading frame when needed, all wholly within each one-second bin",
        "aggregation": "natural log of mean frame power through unit-sum mel filters",
        "energy_floor": 1e-12,
        "incomplete_tail_samples": int(len(extractor.pending)),
        "timestamp_rule": "exclusive end of one-second bin; end_times[0] = 1",
        "resampling": "none",
    }
    np.savez_compressed(output_path, x=x, end_times=end_times,
                        wav_sha256=np.array(fingerprint),
                        metadata_json=np.array(json.dumps(metadata, sort_keys=True)))
    return {"recording": relative.as_posix(), "bins": len(x),
            "feature_path": str(output_path), "sample_rate": int(sample_rate),
            "extraction_seconds": round(elapsed, 6), "wav_sha256": fingerprint}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT / "data/raw/development_audio")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/features")
    parser.add_argument("--limit", type=int, help="Process only the first N sorted WAV paths")
    args = parser.parse_args()
    files = sorted(p for p in args.input_dir.rglob("*") if p.suffix.lower() == ".wav")
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        files = files[:args.limit]
    if not files:
        parser.error(f"No WAV files found under {args.input_dir}")
    for path in files:
        print(json.dumps(extract_file(path, args.input_dir, args.output_dir), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

