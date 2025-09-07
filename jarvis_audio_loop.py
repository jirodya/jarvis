"""
jarvis_audio_loop.py (complete)
----------------------------------------------
State machine:
  IDLE -> AWAKE_LISTENING -> SPEAKING
Wake word: stub (energy spike) — replace with a real detector.
VAD: webrtcvad if present, else energy gate.
"""

import os
import time
from dataclasses import dataclass
from typing import Optional, Deque
from collections import deque

import numpy as np

# ---- TTS/Playback/Interrupt configuration ----
def _as_bool(s: str) -> bool:
    return str(s).strip().lower() in {"1","true","yes","on"}

ALLOW_BARGE_IN = _as_bool(os.getenv("ALLOW_BARGE_IN", "0"))  # default off
BARGE_IN_FACTOR = float(os.getenv("BARGE_IN_FACTOR", "6.0")) # if enabled, stricter threshold
# Use a power-of-two blocksize; 4096 is great for BLE, 2048–4096 for built-in
JARVIS_BLOCK = int(os.getenv("JARVIS_BLOCK", "4096"))
_spk_env = os.getenv("JARVIS_SPK")
JARVIS_SPK = int(_spk_env) if (_spk_env and _spk_env.isdigit()) else None

# honor AUDIO_RATE / CHUNK_MS from .env if present
from audio_io import Mic, Player, DEFAULT_SR as _DEFAULT_SR, DEFAULT_FRAME_MS as _DEFAULT_FRAME_MS
SAMPLE_RATE = int(os.getenv("AUDIO_RATE", str(_DEFAULT_SR)))
FRAME_MS    = int(os.getenv("CHUNK_MS",  str(_DEFAULT_FRAME_MS)))
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)

KEEP_AWAKE_SECS = 10.0
MIN_PHRASE_MS = 200
MAX_PHRASE_MS = 12000
MAX_SILENCE_MS = 700
ENERGY_THRESHOLD = 250
WAKEWORD_ENERGY_SPIKE = 5000

# ---- Backend integration (auto-detect common names in backend.py) ----
_BACKEND_ERR = None
_B_ASR = None
_B_CHAT = None
_B_TTS = None

#-----------------------------
# Other helpers
#-----------------------------
# --- status tones ---
def _chirp(sample_rate: int, f0: float, f1: float, dur_ms: int = 220, amp: float = 0.12) -> np.ndarray:
    n = int(sample_rate * dur_ms / 1000)
    t = np.arange(n) / sample_rate
    freqs = np.linspace(f0, f1, n)
    sig = amp * np.sin(2 * np.pi * freqs * t)
    w = np.linspace(0, 1, int(0.05*n))
    sig[:w.size] *= w
    sig[-w.size:] *= w[::-1]
    return (sig * 32767).astype(np.int16)

def _tone_ok(sample_rate: int) -> np.ndarray:
    return _chirp(sample_rate, 600, 1100, 220, 0.12)

def _tone_sleep(sample_rate: int) -> np.ndarray:
    return _chirp(sample_rate, 900, 400, 240, 0.10)

def _pick_attr(mod, names):
    for n in names:
        fn = getattr(mod, n, None)
        if callable(fn):
            return fn, n
    return None, None

def _init_backend():
    global _BACKEND_ERR, _B_ASR, _B_CHAT, _B_TTS
    try:
        import importlib
        backend = importlib.import_module("backend")
        _B_ASR, _ = _pick_attr(backend, [
            "asr_transcribe", "transcribe", "speech_to_text", "stt_transcribe", "stt"
        ])
        _B_CHAT, _ = _pick_attr(backend, [
            "chat_complete", "chat", "complete", "generate_reply", "llm_reply", "respond"
        ])
        _B_TTS, _ = _pick_attr(backend, [
            "tts_synthesize", "synthesize_speech", "text_to_speech", "tts"
        ])
        if not _B_ASR:
            _BACKEND_ERR = "Missing ASR in backend.py"
        if not _B_CHAT:
            _BACKEND_ERR = (_BACKEND_ERR + " | " if _BACKEND_ERR else "") + "Missing CHAT in backend.py"
        if not _B_TTS:
            _BACKEND_ERR = (_BACKEND_ERR + " | " if _BACKEND_ERR else "") + "Missing TTS in backend.py"
        if not _BACKEND_ERR:
            print("[backend] wired → ASR/CHAT/TTS")
        else:
            print(f"[backend] warning: {_BACKEND_ERR}")
    except Exception as e:
        _BACKEND_ERR = f"Error importing backend.py: {e!r}"
        print(f"[backend] error: {_BACKEND_ERR}")

_init_backend()

def now_ms() -> int:
    import time as _t
    return int(_t.time() * 1000)

def dbfs(int16_audio: np.ndarray) -> float:
    if int16_audio.size == 0:
        return -120.0
    peak = np.max(np.abs(int16_audio).astype(np.float32))
    if peak == 0:
        return -120.0
    return 20.0 * np.log10(peak / 32768.0 + 1e-12)

class WakeWordDetector:
    def __init__(self, spike_threshold=WAKEWORD_ENERGY_SPIKE):
        self.threshold = spike_threshold
    def detect(self, frame: np.ndarray) -> bool:
        return np.max(np.abs(frame)) > self.threshold

class VAD:
    def __init__(self, sample_rate=SAMPLE_RATE, frame_ms=FRAME_MS, energy_threshold=ENERGY_THRESHOLD):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.energy_threshold = energy_threshold
        try:
            import webrtcvad  # type: ignore
            self._vad = webrtcvad.Vad(2)
            self._use_webrtc = True
        except Exception:
            self._vad = None
            self._use_webrtc = False
    def is_speech(self, frame: np.ndarray) -> bool:
        if self._use_webrtc:
            return self._vad.is_speech(frame.astype(np.int16).tobytes(), self.sample_rate)
        return np.mean(np.abs(frame)) > self.energy_threshold

@dataclass
class Phrase:
    start_ms: int
    end_ms: int
    audio: np.ndarray

class PhraseCollector:
    def __init__(self, vad: VAD):
        self.vad = vad
        self.reset()
    def reset(self):
        self.collecting = False
        self.active_start_ms = 0
        self.last_voice_ms = 0
        self.buffers: Deque[np.ndarray] = deque()
        self.total_ms = 0
    def process(self, frame: np.ndarray, frame_ms: int) -> Optional[Phrase]:
        ts = now_ms()
        speech = self.vad.is_speech(frame)
        self.total_ms += frame_ms
        if speech and not self.collecting:
            self.collecting = True
            self.active_start_ms = ts
            self.last_voice_ms = ts
            self.buffers.clear()
            self.buffers.append(frame)
            return None
        if speech and self.collecting:
            self.buffers.append(frame)
            self.last_voice_ms = ts
            if (ts - self.active_start_ms) > MAX_PHRASE_MS:
                audio = np.concatenate(list(self.buffers)) if self.buffers else np.zeros((0,), dtype=np.int16)
                phrase = Phrase(self.active_start_ms, ts, audio)
                self.reset()
                return phrase
            return None
        if not speech and self.collecting:
            self.buffers.append(frame)
            if (ts - self.last_voice_ms) > MAX_SILENCE_MS:
                end_ts = ts
                audio = np.concatenate(list(self.buffers)) if self.buffers else np.zeros((0,), dtype=np.int16)
                if (end_ts - self.active_start_ms) >= MIN_PHRASE_MS:
                    phrase = Phrase(self.active_start_ms, end_ts, audio)
                    self.reset()
                    return phrase
                else:
                    self.reset()
                    return None
        return None

# ---- Backend hooks ----
def transcribe_only(audio_pcm: np.ndarray, sample_rate: int) -> str:
    if _B_ASR and not _BACKEND_ERR:
        txt = _B_ASR(audio_pcm, sample_rate)
        return txt if isinstance(txt, str) else str(txt)
    lvl = dbfs(audio_pcm)
    return f"(demo) level {lvl:.1f} dBFS"

def send_audio_for_transcription(audio_pcm: np.ndarray, sample_rate: int) -> str:
    if _B_ASR and _B_CHAT and not _BACKEND_ERR:
        user_text = _B_ASR(audio_pcm, sample_rate)
        if not isinstance(user_text, str):
            user_text = str(user_text)
        if not user_text.strip():
            return ""
        reply_text = _B_CHAT(user_text)
        if not isinstance(reply_text, str):
            reply_text = str(reply_text)
        return reply_text
    lvl = dbfs(audio_pcm)
    return "Hello! (demo)" if lvl > -20 else "I heard you softly. (demo)"

def synthesize_speech(text: str, sample_rate: int) -> np.ndarray:
    if _B_TTS and not _BACKEND_ERR:
        audio = _B_TTS(text, sample_rate)
        a = np.asarray(audio)
        if a.dtype != np.int16:
            a = (a.astype(np.float32) * 32767.0).astype(np.int16) if a.dtype == np.float32 else a.astype(np.int16)
        return a.reshape(-1)
    dur = min(2.0 + len(text) * 0.03, 6.0)
    t = np.arange(int(dur * sample_rate)) / sample_rate
    tone = 0.1 * np.sin(2 * np.pi * 440 * t)
    return (tone * 32767).astype(np.int16)

class JarvisAudioLoop:
    IDLE = "IDLE"
    AWAKE_LISTENING = "AWAKE_LISTENING"
    SPEAKING = "SPEAKING"

    def __init__(self):
        # mic selection via env: JARVIS_MIC=1
        mic_idx_env = os.getenv("JARVIS_MIC")
        mic_idx = int(mic_idx_env) if mic_idx_env and mic_idx_env.isdigit() else None

        self.mic = Mic(sample_rate=SAMPLE_RATE, frame_samples=FRAME_SAMPLES, device=mic_idx)
        print(f"Chosen mic: {self.mic.device} @ {self.mic.sample_rate} Hz")
        self.vad = VAD()
        self.collector = PhraseCollector(self.vad)
        self.wake = WakeWordDetector()

        # use the globals we parsed already
        self.player = Player(sample_rate=SAMPLE_RATE, device=JARVIS_SPK, blocksize=JARVIS_BLOCK, latency="high")

        self.state = self.IDLE
        self.awake_until = 0.0
        self._stop = False
        self._tts_started_at = 0.0
        self._tts_thread = None

    def _set_awake(self):
        self.state = self.AWAKE_LISTENING
        self.awake_until = time.time() + KEEP_AWAKE_SECS
        self.collector.reset()
        print("🔊  Listening… (say your request)")
        try:
            self.player.play(_tone_ok(SAMPLE_RATE))
        except Exception:
            pass

    def _maybe_sleep(self):
        if time.time() > self.awake_until and self.state == self.AWAKE_LISTENING:
            self.state = self.IDLE
            print("😴  Sleeping — say “Hey Jarvis” to wake.")
            try:
                self.player.play(_tone_sleep(SAMPLE_RATE))
            except Exception:
                pass

    def run(self):
        print("Starting mic…")
        try:
            self.mic.start()
        except Exception as e:
            print(f"[audio] failed to open mic: {e!r}")
            from audio_io import list_input_devices
            print("Input devices:")
            for idx, name in list_input_devices():
                print(f"  {idx}: {name}")
            return

        print("Say wake word (loud 'Hey Jarvis' for demo).")

        try:
            while not self._stop:
                frame = self.mic.read(timeout=0.1)
                if frame is None:
                    self._maybe_sleep()
                    continue

                if self.state == self.IDLE:
                    if self.wake.detect(frame):
                        print("[wake] Awake")
                        self._set_awake()
                    continue

                elif self.state == self.AWAKE_LISTENING:
                    self._maybe_sleep()
                    phrase = self.collector.process(frame, FRAME_MS)
                    if phrase is not None:
                        print(f"[phrase] {phrase.audio.shape[0]/SAMPLE_RATE:.2f}s @ {dbfs(phrase.audio):.1f} dBFS")
                        self.awake_until = time.time() + KEEP_AWAKE_SECS

                        user_text = transcribe_only(phrase.audio, SAMPLE_RATE)
                        print(f"[ASR] {user_text}")

                        text = send_audio_for_transcription(phrase.audio, SAMPLE_RATE)
                        print(f"[ASR/LLM] {text}")

                        if any(k in text.lower() for k in ("dismiss", "go to sleep", "stop listening")):
                            print("[state] Dismissed → IDLE")
                            print("😴  Sleeping — say 'Hey Jarvis' to wake.")
                            try:
                                self.player.play(_tone_sleep(SAMPLE_RATE))
                            except Exception:
                                pass
                            self.state = self.IDLE
                            continue

                        self.player.stop()
                        self.state = self.SPEAKING
                        # pause mic to avoid barge-in from our own speaker output
                        try:
                            self.mic.stop()
                        except Exception:
                            pass
                        self._tts_started_at = time.time()
                        audio_out = synthesize_speech(text, SAMPLE_RATE)
                        try:
                            self.player.play(audio_out)
                        except Exception as e:
                            print(f"[audio] playback error: {e!r}")
                        finally:
                            # resume mic after speaking
                            try:
                                self.mic.start()
                            except Exception as e:
                                print(f"[audio] failed to restart mic: {e!r}")
                        self.state = self.AWAKE_LISTENING
                        self.awake_until = time.time() + KEEP_AWAKE_SECS

                elif self.state == self.SPEAKING:
                    if ALLOW_BARGE_IN:
                        # ignore the first 0.5s to avoid our own TTS triggering barge-in
                        if (time.time() - getattr(self, "_tts_started_at", 0.0)) >= 0.5:
                            if np.mean(np.abs(frame)) > (BARGE_IN_FACTOR * ENERGY_THRESHOLD):
                                print("[interrupt] User speaking → stop TTS")
                                self.player.stop()
                                self.state = self.AWAKE_LISTENING
                                self.awake_until = time.time() + KEEP_AWAKE_SECS

        except KeyboardInterrupt:
            pass
        finally:
            self.player.stop()
            self.mic.stop()

if __name__ == "__main__":
    JarvisAudioLoop().run()