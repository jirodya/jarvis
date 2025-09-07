
"""
audio_io.py
-----------
Reusable audio I/O helpers built on sounddevice + numpy.

Features
- Device enumeration helpers
- Threaded microphone capture with a Queue (pull frames when ready)
- Interruptible audio playback (stop on demand)
- Convenience record()/play() utilities

Dependencies
- sounddevice==0.4.6
- numpy==1.26.4
"""

from __future__ import annotations
import time
import queue
import threading
from typing import Optional, List, Tuple

import numpy as np
import sounddevice as sd

DEFAULT_SR = 16000 # 16kHz is standard for speech, 48kHz for general audio
DEFAULT_CH = 1
DEFAULT_DTYPE = "int16"
DEFAULT_FRAME_MS = 30
DEFAULT_BLOCKSIZE = int(DEFAULT_SR * DEFAULT_FRAME_MS / 1000)

#-----------------------------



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
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype
        self.frame_samples = frame_samples
        self.device = device
        self.latency = latency

        self.q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=queue_size)
        self._stream: Optional[sd.InputStream] = None

    def _callback(self, indata, frames, time_info, status):
        if status:
            # In production, log or handle status here
            pass
        # Convert to mono int16
        data = indata.copy()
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
            device=self.device,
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
    frames = int(seconds * sample_rate)
    audio = sd.rec(frames, samplerate=sample_rate, channels=channels, dtype=dtype, device=device)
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
    def __init__(self, sample_rate: int = DEFAULT_SR, device: Optional[int] = None, blocksize: int = 1024, latency: Optional[str] = "high"):
        self.device = device
        self.latency = latency

        # Prefer the device's default samplerate (AirPods/BLE ≈ 48000)
        try:
            info = sd.query_devices(self.device or sd.default.device[1])
            dev_sr = int(info.get("default_samplerate") or 0)
        except Exception:
            dev_sr = 0

        self.sample_rate = int(dev_sr or sample_rate or DEFAULT_SR)

        # round blocksize to a sane power-of-two (helps PortAudio scheduling)
        def _nearest_pow2(n: int) -> int:
            n = max(256, int(n))
            p = 1
            while p < n: p <<= 1
            # choose the closer of p/2 or p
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

    def play(self, audio: np.ndarray):
        """
        Play audio; blocks until completion or stop() called.
        Auto-resamples incoming PCM to the OutputStream samplerate.
        """
        with self._lock:
            self._stop_flag.clear()

        # --- CLEAN & NORMALIZE PCM ---
        arr = audio.astype(np.float32)

        # mix to mono if needed
        if arr.ndim > 1:
            arr = arr.reshape(-1, arr.shape[-1]).mean(axis=1)

        # if it looks like raw int16 range, scale to [-1, 1]
        if np.max(np.abs(arr)) > 200.0:
            arr = arr / 32768.0

        # remove DC offset
        if arr.size:
            arr = arr - np.mean(arr)

        # tame peaks: hard cap then gentle soft limiter
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 0.98:
            arr = arr / peak * 0.98
        # soft limiter to reduce harshness
        arr = np.tanh(2.0 * arr) / np.tanh(2.0)

        # --- RESAMPLE IF NEEDED ---
        # Ideally synthesize at the device rate to avoid this.
        # If upstream used a different SR (e.g., 16k) and device is 48k, upsample here.
        src_sr = DEFAULT_SR      # if you now pass in device SR to TTS, set src_sr = self.sample_rate
        dst_sr = self.sample_rate
        if src_sr != dst_sr and arr.size:
            # mild low-pass via small moving average to reduce hiss on upsampling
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
                # xruns happen; we keep going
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

        with sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=cb,
            device=self.device,
            blocksize=self.blocksize,
            latency=self.latency,
        ) as self._stream:
            while not self._stop_flag.is_set() and self._stream.active:
                time.sleep(0.01)