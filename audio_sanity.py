
"""
audio_sanity.py
A tiny, dependency-light helper for microphone frame normalization, VAD-legalization,
simple energy gating, and resampling to 16 kHz mono int16 for ASR pipelines.

Usage:
    from audio_sanity import (
        enforce_vad_legal_params, to_int16_mono, resample_if_needed,
        dbfs, energy_gate, VadWrapper
    )

This module does not open audio devices; it only sanitizes/validates audio frames.
"""

from __future__ import annotations
import numpy as np

try:
    import webrtcvad
    _HAS_VAD = True
except Exception:
    webrtcvad = None
    _HAS_VAD = False


LEGAL_VAD_MS = (10, 20, 30)
LEGAL_VAD_RATES = (8000, 16000, 32000, 48000)


def closest_legal_ms(ms: int) -> int:
    return int(min(LEGAL_VAD_MS, key=lambda x: abs(x - int(ms))))


def enforce_vad_legal_params(sample_rate: int, frame_ms: int) -> tuple[int, int, int]:
    """
    Returns (legal_sample_rate, legal_frame_ms, frame_samples)
    """
    if sample_rate not in LEGAL_VAD_RATES:
        sample_rate = 16000
    frame_ms = closest_legal_ms(frame_ms)
    frame_samples = int(sample_rate * frame_ms / 1000)
    return sample_rate, frame_ms, frame_samples


def to_int16_mono(pcm: np.ndarray) -> np.ndarray:
    """
    Ensure mono int16. Accepts int16 mono/stereo or float32 in -1..1.
    """
    if pcm is None:
        return pcm
    arr = np.asarray(pcm)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if arr.dtype != np.int16:
        arr = np.clip(arr.astype(np.float32), -1.0, 1.0)
        arr = (arr * 32767.0).astype(np.int16)
    return arr


def resample_if_needed(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or pcm is None or len(pcm) == 0:
        return pcm
    # Linear interpolation is sufficient for VAD/ASR input
    x = np.arange(len(pcm), dtype=np.float32)
    new_len = int(round(len(pcm) * float(dst_sr) / float(src_sr)))
    if new_len <= 0:
        return pcm
    xi = np.linspace(0, len(pcm) - 1, new_len, dtype=np.float32)
    yi = np.interp(xi, x, pcm.astype(np.float32)).astype(np.int16)
    return yi


def dbfs(pcm: np.ndarray) -> float:
    if pcm is None or len(pcm) == 0:
        return -np.inf
    x = pcm.astype(np.float32)
    peak = float(np.max(np.abs(x))) if x.size else 1.0
    return 20.0 * np.log10(max(peak, 1.0) / 32768.0 + 1e-12)


def energy_gate(pcm: np.ndarray, threshold: int) -> bool:
    if pcm is None or len(pcm) == 0:
        return False
    return (np.mean(np.abs(pcm)) > threshold)


class VadWrapper:
    """
    Small wrapper around WebRTC VAD (if available). Falls back to energy gate.
    """
    def __init__(self, aggressiveness: int = 2, threshold: int = 250):
        self.aggr = int(aggressiveness)
        self.threshold = int(threshold)
        if _HAS_VAD:
            self.vad = webrtcvad.Vad(self.aggr)
        else:
            self.vad = None

    def is_speech(self, frame_int16_mono: np.ndarray, sample_rate: int) -> bool:
        if frame_int16_mono is None or len(frame_int16_mono) == 0:
            return False
        if self.vad is None:
            # fallback: energy gate
            return energy_gate(frame_int16_mono, self.threshold)
        try:
            return self.vad.is_speech(frame_int16_mono.tobytes(), sample_rate)
        except Exception:
            # Any error -> fallback
            return energy_gate(frame_int16_mono, self.threshold)
