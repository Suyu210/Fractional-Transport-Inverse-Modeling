"""Causal, one-second log-mel summaries computed at the WAV's native rate.

Each output at time n contains samples [(n-1)*fs, n*fs) only. Short
analysis frames are right-aligned within that bin, plus a leading frame to cover
the beginning when necessary; no padding, resampling,
recording-level normalization, or future audio is used. Incomplete final
seconds are deliberately left unreported. The one-second decision interval
is an algorithmic buffering cost, not a measured inference latency.
"""
from __future__ import annotations

import numpy as np
from scipy.signal.windows import hann

FEATURE_VERSION = "native_logmel_1s_v1"
N_MELS = 48


def pcm_to_mono(samples: np.ndarray) -> np.ndarray:
    """Scale integer PCM to [-1, 1) before arithmetic channel averaging."""
    samples = np.asarray(samples)
    if samples.ndim not in (1, 2) or (samples.ndim == 2 and samples.shape[1] == 0):
        raise ValueError("Audio must have shape (samples,) or (samples, channels)")
    if samples.dtype.kind == "i":
        mono = samples.astype(np.float64) / float(2 ** (samples.dtype.itemsize * 8 - 1))
    elif samples.dtype == np.uint8:
        mono = (samples.astype(np.float64) - 128.0) / 128.0
    elif samples.dtype.kind == "f":
        mono = samples.astype(np.float64)
    else:
        raise ValueError(f"Unsupported PCM dtype: {samples.dtype}")
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    if not np.isfinite(mono).all():
        raise ValueError("Audio contains nonfinite samples")
    return mono


def mel_filterbank(sample_rate: int, n_fft: int) -> np.ndarray:
    """48 area-normalized triangular filters, 80 Hz to min(8 kHz, Nyquist)."""
    low, high = 80.0, min(8000.0, sample_rate / 2.0)
    mel_edges = np.linspace(2595 * np.log10(1 + low / 700),
                            2595 * np.log10(1 + high / 700), N_MELS + 2)
    edges = 700 * (10 ** (mel_edges / 2595) - 1)
    frequencies = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    filters = np.empty((N_MELS, frequencies.size), dtype=np.float64)
    for j in range(N_MELS):
        up = (frequencies - edges[j]) / (edges[j + 1] - edges[j])
        down = (edges[j + 2] - frequencies) / (edges[j + 2] - edges[j + 1])
        weights = np.maximum(0.0, np.minimum(up, down))
        total = weights.sum()
        if total == 0:
            raise ValueError("Sample rate/FFT resolution cannot resolve all mel bands")
        filters[j] = weights / total
    return filters


class CausalLogMel:
    """Chunk-independent streaming extractor retaining less than one second."""

    def __init__(self, sample_rate: int):
        if not isinstance(sample_rate, (int, np.integer)) or sample_rate < 8000:
            raise ValueError("sample_rate must be an integer of at least 8000 Hz")
        self.sample_rate = int(sample_rate)
        self.window_samples = round(0.025 * self.sample_rate)
        self.hop_samples = round(0.010 * self.sample_rate)
        self.n_fft = 1 << (self.window_samples - 1).bit_length()
        self.window = hann(self.window_samples, sym=False)
        self.filters = mel_filterbank(self.sample_rate, self.n_fft)
        ends = np.arange(self.sample_rate, self.window_samples - 1,
                         -self.hop_samples)[::-1]
        if ends[0] > self.window_samples:
            ends = np.concatenate(([self.window_samples], ends))
        self.frame_indices = ends[:, None] - self.window_samples + np.arange(self.window_samples)
        self.pending = np.empty(0, dtype=np.float64)
        self.seconds_emitted = 0

    def _one_second(self, audio: np.ndarray) -> np.ndarray:
        frames = audio[self.frame_indices] * self.window
        spectrum = np.fft.rfft(frames, n=self.n_fft, axis=1)
        power = np.abs(spectrum) ** 2 / (self.sample_rate * np.sum(self.window ** 2))
        power[:, 1:-1] *= 2.0
        energy = power.mean(axis=0) @ self.filters.T
        return np.log(np.maximum(energy, 1e-12)).astype(np.float32)

    def push(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return completed bins and their exclusive end times in seconds."""
        mono = pcm_to_mono(samples)
        audio = np.concatenate((self.pending, mono))
        count = len(audio) // self.sample_rate
        x = np.empty((count, N_MELS), dtype=np.float32)
        for i in range(count):
            x[i] = self._one_second(audio[i * self.sample_rate:(i + 1) * self.sample_rate])
        end_times = np.arange(self.seconds_emitted + 1,
                              self.seconds_emitted + count + 1, dtype=np.float64)
        self.seconds_emitted += count
        self.pending = audio[count * self.sample_rate:].copy()
        return x, end_times


def extract_logmel(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Batch wrapper with exactly the same causal bins as streaming push()."""
    return CausalLogMel(sample_rate).push(samples)

