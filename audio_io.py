"""
audio_io.py
-----------
Reusable audio I/O helpers built on sounddevice + numpy.

Features
- Device autodiscovery (system default by default)
- Optional overrides via env: JARVIS_MIC / JARVIS_SPK (index or substring), JARVIS_SR
- Device enumeration helpers
- Threaded microphone capture with a Queue (pull frames when ready)
- Interruptible audio playback (stop on demand)
- Convenience record()/play() utilities

Dependencies
- sounddevice==0.4.6
- numpy==1.26.4
"""

from __future__ import annotations
import os
import time
import queue
import threading
from typing import Optional, List, Tuple

import numpy as np
import sounddevice as sd

DEFAULT_SR = 16000  # 16kHz is standard for speech, 48kHz for general audio
DEFAULT_CH = 1
DEFAULT_DTYPE = "int16"
DEFAULT_FRAME_MS = 30
DEFAULT_BLOCKSIZE = int(DEFAULT_SR * DEFAULT_FRAME_MS / 1000)

# ---------------------------------------------------------------------
# Autodiscovery / Defaults
# ---------------------------------------------------------------------

def _parse_device_env(val: Optional[str]) -> Optional[int | str]:
    """
    Returns:
      - int index if env is an integer string
      - str (name substring) if non-empty non-integer
      - None if unset / 'default' / 'auto' / 'system'
    """
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"default", "auto", "system", "none"}:
        return None
    if s.isdigit():
        return int(s)
    return s  # name substring

def _resolve_device(want_output: bool, override: Optional[int | str]) -> Optional[int]:
    """
    Try to resolve an override (index or substring); otherwise None (system default).
    """
    if override is None:
        return None
    try:
        if isinstance(override, int):
            info = sd.query_devices(override)
            if want_output and info.get("max_output_channels", 0) > 0:
                return override
            if not want_output and info.get("max_input_channels", 0) > 0:
                return override
            return None
        # substring
        name_sub = str(override).lower()
        for i, d in enumerate(sd.query_devices()):
            if want_output and d.get("max_output_channels", 0) <= 0:
                continue
            if not want_output and d.get("max_input_channels", 0) <= 0:
                continue
            if name_sub in d.get("name", "").lower():
                return i
        return None
    except Exception:
        return None

def _pick_samplerate(mic_idx: Optional[int], spk_idx: Optional[int]) -> int:
    # env beats discovery
    sr_env = os.getenv("JARVIS_SR", "").strip()
    if sr_env.isdigit():
        return int(sr_env)

    def dev_sr(idx: Optional[int], kind: str) -> Optional[int]:
        try:
            d = sd.query_devices(idx, kind)  # idx may be None for current default
            sr = d.get("default_samplerate")
            return int(sr) if sr else None
        except Exception:
            return None

    # Prefer the device defaults → input then output → current global defaults → fallback
    for idx, kind in ((mic_idx, "input"), (spk_idx, "output"), (None, "input"), (None, "output")):
        sr = dev_sr(idx, kind)
        if sr:
            return sr

    return DEFAULT_SR

def init_audio_defaults() -> Tuple[Optional[int], Optional[int], int]:
    """
    Apply system default devices unless overridden by env:
      JARVIS_MIC / JARVIS_SPK: index or substring (e.g., 'USB', 'Headset')
      JARVIS_SR: integer samplerate
    Sets sd.default.device and sd.default.samplerate.
    Returns (mic_idx, spk_idx, sr).
    """
    mic_env = _parse_device_env(os.getenv("JARVIS_MIC"))
    spk_env = _parse_device_env(os.getenv("JARVIS_SPK"))

    mic_idx = _resolve_device(False, mic_env)
    spk_idx = _resolve_device(True, spk_env)

    # Apply devices (None means "use system default")
    try:
        sd.default.device = (mic_idx, spk_idx)
    except Exception as e:
        print(f"[audio] could not set devices mic={mic_idx} spk={spk_idx}: {e!r}")
        print("[audio] falling back to system defaults")
        sd.default.device = None  # (None, None)

    # Pick an SR that the hardware likes
    sr = _pick_samplerate(mic_idx, spk_idx)
    sd.default.samplerate = sr

    # Log what we ended up with
    def _actual(kind: str):
        try:
            d = sd.query_devices(None, kind)
            return d.get("name"), int(d.get("default_samplerate") or sr)
        except Exception:
            return ("<unknown>", sr)

    in_name, in_sr = _actual("input")
    out_name, out_sr = _actual("output")

    print(f"[audio] input:  {in_name}")
    print(f"[audio] output: {out_name}")
    print(f"[audio] samplerate: {sr} Hz (in default {in_sr} / out default {out_sr})")

    return mic_idx, spk_idx, sr

# Call once on import so most users get “it just works”
try:
    init_audio_defaults()
except Exception as _e:
    print(f"[audio] init_audio_defaults failed: {_e!r}. Continuing with sounddevice defaults.")

# -----------------------------
# Device utilities
# -----------------------------

def list_input_devices() -> List[Tuple[int, str]]:
    """Return [(index, name), ...] of input-capable devices."""
    devices = []
    for idx, info in enumerate(sd.query_devices()):
        if info.get("max_input_channels", 0) > 0:
            devices.append((idx, info.get("name", f"Device {idx}")))
    return devices

def list_output_devices() -> List[Tuple[int, str]]:
    """Return [(index, name), ...] of output-capable devices."""
    devices = []
    for idx, info in enumerate(sd.query_devices()):
        if info.get("max_output_channels", 0) > 0:
            devices.append((idx, info.get("name", f"Device {idx}")))
    return devices

# -----------------------------
# Microphone capture
# -----------------------------

class Mic:
    """
    Threaded microphone capture that pushes frames into a Queue.

    Usage:
        mic = Mic(sample_rate=16000, channels=1, frame_samples=480)
        mic.start()
        frame = mic.read(timeout=0.1)  # np.ndarray[int16] shape (N,)
        mic.stop()
    """
    def __init__(
        self,
        sample_rate: int = DEFAULT_SR,
        channels: int = DEFAULT_CH,
        dtype: str = DEFAULT_DTYPE,
        frame_samples: int = DEFAULT_BLOCKSIZE,
        device: Optional[int] = None,
        queue_size: int = 100,
        latency: str = "low",
    ):
        self.sample_rate = sample_rate or int(sd.default.samplerate or DEFAULT_SR)
        self.channels = channels
        self.dtype = dtype
        self.frame_samples = frame_samples
        self.device = device  # None → use sd.default.device input (system default)
        self.latency = latency

        self.q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=queue_size)
        self._stream: Optional[sd.InputStream] = None

    def _callback(self, indata, frames, time_info, status):
        if status:
            # In production, log or handle status here
            pass
        data = indata.copy()
        # Mix to mono if needed
        if self.channels > 1:
            data = data.reshape(-1, self.channels).mean(axis=1, keepdims=True)
        data = data.astype(np.int16).reshape(-1)
        try:
            self.q.put_nowait(data)
        except queue.Full:
            # Drop frame on backpressure
            pass

    def start(self):
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=self.dtype,
            blocksize=self.frame_samples,
            device=self.device,   # None → default input
            callback=self._callback,
            latency=self.latency,
        )
        self._stream.start()

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def read(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        """Return a frame (mono int16) or None if timeout occurs."""
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

def record(
    seconds: float,
    sample_rate: int = DEFAULT_SR,
    channels: int = DEFAULT_CH,
    dtype: str = DEFAULT_DTYPE,
    device: Optional[int] = None,
) -> np.ndarray:
    """Blocking convenience recorder; returns mono int16 PCM."""
    sr = sample_rate or int(sd.default.samplerate or DEFAULT_SR)
    frames = int(seconds * sr)
    audio = sd.rec(frames, samplerate=sr, channels=channels, dtype=dtype, device=device)
    sd.wait()
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1, keepdims=True)
    return audio.astype(np.int16).reshape(-1)

# -----------------------------
# Playback (interruptible)
# -----------------------------

class Player:
    """
    Interruptible audio player. Call .stop() to barge-in.
    Accepts int16 or float32 mono arrays.
    Adapts to device's native sample rate and resamples if needed.
    """
    def __init__(
        self,
        sample_rate: Optional[int] = None,
        device: Optional[int] = None,
        blocksize: int = 1024,
        latency: Optional[str] = "high",
    ):
        self.device = device  # None → use sd.default.device output (system default)
        self.latency = latency

        # Prefer current default samplerate, else provided, else DEFAULT_SR
        try:
            # If explicit device given, use its default; else the active default output
            info = sd.query_devices(self.device, "output") if self.device is not None else sd.query_devices(None, "output")
            dev_sr = int(info.get("default_samplerate") or 0)
        except Exception:
            dev_sr = 0

        self.sample_rate = int(sample_rate or dev_sr or int(sd.default.samplerate or DEFAULT_SR))

        # Round blocksize to a sane power-of-two (helps PortAudio scheduling)
        def _nearest_pow2(n: int) -> int:
            n = max(256, int(n))
            p = 1
            while p < n:
                p <<= 1
            return p if (p - n) < (n - (p >> 1)) else (p >> 1)

        self.blocksize = _nearest_pow2(blocksize)

        self._stop_flag = threading.Event()
        self._lock = threading.Lock()
        self._stream: Optional[sd.OutputStream] = None

    def stop(self):
        with self._lock:
            self._stop_flag.set()
            try:
                if self._stream:
                    self._stream.abort(ignore_errors=True)
            except Exception:
                pass

    @staticmethod
    def _sanitize_pcm(audio: Optional[np.ndarray]) -> np.ndarray:
        """Return float32 mono in [-1,1]; empty array if invalid."""
        if audio is None:
            return np.zeros(0, dtype=np.float32)
        arr = np.asarray(audio)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float32)

        # mix to mono
        if arr.ndim > 1:
            arr = arr.reshape(-1, arr.shape[-1]).mean(axis=1)

        # convert types + scale if int16-like
        if arr.dtype == np.int16:
            arr = arr.astype(np.float32) / 32768.0
        elif arr.dtype != np.float32:
            arr = arr.astype(np.float32, copy=False)

        # clean NaN/Inf and clamp
        if np.isnan(arr).any() or np.isinf(arr).any():
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        # remove DC
        if arr.size:
            arr = arr - np.mean(arr)

        # peak control (hard cap + soft limiter)
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 1.0:
            arr = arr / peak
        if peak > 0.98:
            arr = arr / (peak / 0.98)
        arr = np.tanh(2.0 * arr) / np.tanh(2.0)
        arr = np.clip(arr, -1.0, 1.0).astype(np.float32)
        return arr

    def play(self, audio: np.ndarray):
        """
        Play audio; blocks until completion or stop() called.
        Auto-resamples incoming PCM to the OutputStream samplerate.
        """
        with self._lock:
            self._stop_flag.clear()

        arr = self._sanitize_pcm(audio)

        # --- RESAMPLE IF NEEDED ---
        src_sr = int(sd.default.samplerate or DEFAULT_SR)  # assume upstream produced at default
        dst_sr = self.sample_rate
        if src_sr != dst_sr and arr.size:
            # Small smoothing before upsampling to reduce hiss
            kernel = np.ones(5, dtype=np.float32) / 5.0
            arr = np.convolve(arr, kernel, mode="same").astype(np.float32)

            x = np.arange(arr.size, dtype=np.float32)
            t_new = np.linspace(0, x[-1], int(arr.size * (dst_sr / src_sr)), dtype=np.float32)
            arr = np.interp(t_new, x, arr).astype(np.float32)

        # --- CHUNK STREAMING ---
        def gen_chunks(a: np.ndarray, block: int):
            i, n = 0, a.shape[0]
            while i < n:
                j = min(i + block, n)
                yield a[i:j]
                i = j

        chunks = gen_chunks(arr.reshape(-1), self.blocksize)

        def cb(outdata, frames, time_info, status):
            if status:
                # xruns happen; keep going
                pass
            if self._stop_flag.is_set():
                raise sd.CallbackAbort
            try:
                chunk = next(chunks)
            except StopIteration:
                raise sd.CallbackStop

            # pad/trim
            if chunk.shape[0] < frames:
                pad = np.zeros((frames - chunk.shape[0],), dtype=np.float32)
                chunk = np.concatenate([chunk, pad], axis=0)
            elif chunk.shape[0] > frames:
                chunk = chunk[:frames]

            outdata[:, 0] = chunk

        # If no audio, just return quietly (avoid Windows ding)
        if arr.size == 0:
            return

        with sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=cb,
            device=self.device,   # None → default output
            blocksize=self.blocksize,
            latency=self.latency,
        ) as self._stream:
            while not self._stop_flag.is_set() and self._stream.active:
                time.sleep(0.01)
