"""Temporal causality, PCM interpretation, and metadata contract checks."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from audio_features import CausalLogMel, extract_logmel, pcm_to_mono


class AudioFeatureTests(unittest.TestCase):
    def test_future_audio_cannot_change_completed_bins(self):
        rng = np.random.default_rng(8)
        fs = 16000
        prefix = rng.normal(0, 0.1, 2 * fs)
        a, times = extract_logmel(np.concatenate((prefix, np.zeros(fs))), fs)
        b, _ = extract_logmel(np.concatenate((prefix, rng.normal(0, 0.8, fs))), fs)
        np.testing.assert_array_equal(a[:2], b[:2])
        self.assertGreater(np.max(np.abs(a[2] - b[2])), 1.0)
        np.testing.assert_array_equal(times, [1.0, 2.0, 3.0])

    def test_arbitrary_chunks_equal_batch_including_stereo(self):
        rng = np.random.default_rng(27)
        fs = 44100
        pcm = rng.integers(-20000, 20000, size=(3 * fs + 203, 2), dtype=np.int16)
        expected, expected_times = extract_logmel(pcm, fs)
        streaming = CausalLogMel(fs)
        outputs, timestamps = [], []
        cuts = [0, 11, fs - 1, fs + 400, 2 * fs + 105, len(pcm)]
        for first, last in zip(cuts, cuts[1:]):
            x, t = streaming.push(pcm[first:last])
            outputs.append(x)
            timestamps.append(t)
        np.testing.assert_array_equal(np.concatenate(outputs), expected)
        np.testing.assert_array_equal(np.concatenate(timestamps), expected_times)
        self.assertEqual(len(streaming.pending), 203)

    def test_zero_short_and_noninteger_duration(self):
        for fs in (8000, 16000, 44100, 48000):
            x, times = extract_logmel(np.zeros(2 * fs + fs // 3, dtype=np.int16), fs)
            self.assertEqual(x.shape, (2, 48))
            self.assertEqual(x.dtype, np.float32)
            self.assertTrue(np.isfinite(x).all())
            np.testing.assert_allclose(x, np.log(1e-12), rtol=1e-6)
            np.testing.assert_array_equal(times, [1.0, 2.0])
            short, times = extract_logmel(np.zeros(fs - 1), fs)
            self.assertEqual(short.shape, (0, 48))
            self.assertEqual(len(times), 0)

    def test_integer_scaling_precedes_channel_average(self):
        signed = np.array([[-32768, 32767], [16384, 16384]], dtype=np.int16)
        np.testing.assert_array_equal(pcm_to_mono(signed), [-0.5 / 32768, 0.5])
        np.testing.assert_array_equal(pcm_to_mono(np.array([0, 128, 255], dtype=np.uint8)),
                                      [-1.0, 0.0, 127 / 128])
        np.testing.assert_array_equal(pcm_to_mono(np.array([-2147483648, 1073741824], dtype=np.int32)),
                                      [-1.0, 0.5])

    def test_float_and_pcm_have_same_features(self):
        fs = 16000
        pcm = np.round(12000 * np.sin(2 * np.pi * 440 * np.arange(fs) / fs)).astype(np.int16)
        a, _ = extract_logmel(pcm, fs)
        b, _ = extract_logmel(pcm.astype(np.float64) / 32768, fs)
        np.testing.assert_array_equal(a, b)
        self.assertGreater(float(np.ptp(a)), 5.0)

    def test_wav_output_has_fingerprint_and_timing_metadata(self):
        spec = importlib.util.spec_from_file_location("extract_features", PROJECT / "scripts/extract_features.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            wav = source / "sample.wav"
            wavfile.write(wav, 8000, np.zeros((8500, 2), dtype=np.int16))
            result = module.extract_file(wav, source, root / "features")
            with np.load(result["feature_path"], allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata_json"]))
                self.assertEqual(data["x"].shape, (1, 48))
                np.testing.assert_array_equal(data["end_times"], [1.0])
                self.assertEqual(str(data["wav_sha256"]), hashlib.sha256(wav.read_bytes()).hexdigest())
                self.assertEqual(metadata["incomplete_tail_samples"], 500)
                self.assertEqual(metadata["channels"], 2)
                self.assertEqual(metadata["resampling"], "none")


if __name__ == "__main__":
    unittest.main()
