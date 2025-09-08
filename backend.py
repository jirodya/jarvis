# backend.py
import io, wave, threading
import os, asyncio, json, websockets
from typing import Optional
import numpy as np
from dotenv import load_dotenv, find_dotenv
from logger import get_logger
from data_parser import _extract_text_from_message

# Load .env from CWD or parents
env_path = find_dotenv(usecwd=True)
load_dotenv(env_path, override=False)


API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL   = os.getenv("OPENAI_MODEL") or os.getenv("JARVIS_MODEL") or "gpt-4o-realtime-preview"
# backend.py (top)
def _as_bool(s: str) -> bool:
    return str(s).strip().lower() in {"1","true","yes","on"}

USE_OPENAI_WHISPER = _as_bool(os.getenv("USE_OPENAI_WHISPER", "0"))

_log    = get_logger("backend")

USE_OPENAI_WHISPER = False
_asr_lock = threading.Lock()
_asr_model = None  # lazy-loaded faster-whisper model

def _pcm16_to_wav_bytes(pcm: np.ndarray, sample_rate: int) -> bytes:
    """Wrap raw int16 mono PCM into a WAV in-memory file."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(int(sample_rate or 16000))
        wf.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()

# def _load_faster_whisper():
#     global _asr_model
#     if _asr_model is not None:
#         return _asr_model
#     from faster_whisper import WhisperModel
#     # choose a size: tiny / base / small / medium / large-v3 (bigger = better but slower)
#     model_size = os.getenv("ASR_MODEL_SIZE", "small")
#     compute_type = os.getenv("ASR_COMPUTE_TYPE", "int8")  # "int8" or "float16" on Apple Silicon is good
#     _log.info(f"[asr] loading faster-whisper model={model_size} compute_type={compute_type}")
#     _asr_model = WhisperModel(model_size, compute_type=compute_type)
#     return _asr_model

def _load_faster_whisper():
    global _asr_model
    if _asr_model is not None:
        return _asr_model
    from faster_whisper import WhisperModel

    # choose a size: tiny / base / small / medium / large-v3
    model_size = os.getenv("ASR_MODEL_SIZE", "small")

    # override via env if you want
    device = os.getenv("ASR_DEVICE", "cpu")           # cpu | cuda | auto
    compute_type = os.getenv("ASR_COMPUTE_TYPE", "int8")

    _log.info(f"[asr] loading faster-whisper model={model_size} device={device} compute_type={compute_type}")
    _asr_model = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _asr_model


def _mask(s: str) -> str:
    if not s: return "<EMPTY>"
    return f"{s[:4]}...{s[-4:]} (len={len(s)})"

_log.info(f"[config] .env: {env_path or '<none>'}  model={MODEL}  key={_mask(API_KEY)}")

# ---------- Realtime client ----------
class JarvisBackend:
    def __init__(self, api_key: str, model: str, debug: bool = True):
        self.url = f"wss://api.openai.com/v1/realtime?model={model}"
        self.headers = [
            ("Authorization", f"Bearer {api_key}"),
            ("OpenAI-Beta", "realtime=v1"),
        ]
        self.debug = debug
        self.ws: Optional[websockets.WebSocketClientProtocol] = None
        self.log = _log

    async def connect(self):
        if self.ws and not self.ws.closed:
            return
        if not API_KEY.strip():
            raise RuntimeError("OPENAI_API_KEY is empty")
        self.ws = await websockets.connect(self.url, extra_headers=self.headers, ping_interval=20)
        # drain initial events (optional)
        try:
            for _ in range(2):
                raw = await asyncio.wait_for(self.ws.recv(), timeout=5)
                if self.debug:
                    try:
                        self.log.debug("DBG<- %s", json.loads(raw).get("type"))
                    except Exception:
                        self.log.debug("DBG<- (nonjson) %s", raw)
        except asyncio.TimeoutError:
            pass
        # ensure text modality
        await self.ws.send(json.dumps({
            "type": "session.update",
            "session": {"modalities": ["text"], "tool_choice": "none"}
        }))
        if self.debug: self.log.debug("DBG-> session.update")

    async def aclose(self):
        if self.ws and not self.ws.closed:
            await self.ws.close()

    async def chat(self, user_text: str) -> str:
        if not self.ws or self.ws.closed:
            raise RuntimeError("Call connect() once before chat()")

        # user message
        await self.ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": user_text}],
            },
        }))
        if self.debug: self.log.debug("DBG-> conversation.item.create")

        # trigger response
        await self.ws.send(json.dumps({"type": "response.create", "response": {"modalities": ["text"]}}))
        if self.debug: self.log.debug("DBG-> response.create")

        parts = []
        while True:
            raw = await asyncio.wait_for(self.ws.recv(), timeout=60)
            try:
                msg = json.loads(raw)
            except Exception:
                if self.debug: self.log.debug("DBG<- (nonjson) %s", raw)
                continue

            t = msg.get("type", "")
            if self.debug and t not in ("response.output_text.delta",):
                self.log.debug("DBG<- %s", t)

            if t == "response.output_text.delta":
                parts.append(msg.get("delta", ""))

            elif t in ("message.delta", "message.created", "response.output_text.done"):
                seg = _extract_text_from_message(msg)
                if seg: parts.append(seg)

            elif t in ("response.completed", "response.done"):
                resp = msg.get("response") or {}
                if resp.get("status") == "failed":
                    details = resp.get("status_details", {}) or {}
                    err = (details.get("error") or {}).get("message", "unknown error")
                    return f"(realtime failed: {err})"
                text = "".join(parts).strip()
                if text: return text
                seg = _extract_text_from_message(msg)
                return (seg or "[no text content in response]").strip()

            elif t == "error":
                raise RuntimeError(msg.get("error", {}).get("message", "Realtime error"))

# ---------- Singleton + module-level wrappers the audio loop expects ----------
_backend = JarvisBackend(api_key=API_KEY, model=MODEL, debug=True)

def _run(coro):
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    if loop.is_running():
        new_loop = asyncio.new_event_loop()
        try:
            return new_loop.run_until_complete(coro)
        finally:
            new_loop.close()
    return loop.run_until_complete(coro)

def asr_transcribe(audio_pcm: np.ndarray, sample_rate: int) -> str:
    """
    Real ASR using either local faster-whisper or OpenAI Whisper API.
    Returns a plain transcript string.
    """
    try:
        if USE_OPENAI_WHISPER:
            # ---- Cloud path (OpenAI Whisper) ----
            if not API_KEY.strip():
                return "(asr: missing OPENAI_API_KEY)"
            import requests
            wav_bytes = _pcm16_to_wav_bytes(audio_pcm, sample_rate)
            # Whisper expects multipart/form-data
            files = {
                "file": ("audio.wav", wav_bytes, "audio/wav")
            }
            data = {
                "model": os.getenv("WHISPER_MODEL", "gpt-4o-mini-transcribe"),
                # Or "whisper-1" depending on your account; set explicitly if needed
                "response_format": "text",   # simplest: returns raw text
                # "language": "es",          # optional: lock to Spanish, otherwise auto
            }
            headers = {"Authorization": f"Bearer {API_KEY}"}
            r = requests.post("https://api.openai.com/v1/audio/transcriptions",
                              headers=headers, data=data, files=files, timeout=60)
            if r.status_code != 200:
                return f"(asr api error {r.status_code}) {r.text}"
            return r.text.strip()

        else:
            # ---- Local path (faster-whisper) ----
            model = _load_faster_whisper()
            # faster-whisper expects float32 in [-1,1] or path; we can pass numpy audio directly
            audio_f32 = (audio_pcm.astype(np.float32) / 32768.0)
            # language=None => auto-detect; you can set "es" if you want to force Spanish
            # beam_size balances quality/speed; vad_filter=True helps with small silences
            segments, info = model.transcribe(
                audio_f32,
                beam_size=int(os.getenv("ASR_BEAM_SIZE", "5")),
                vad_filter=True,
                language=os.getenv("ASR_LANG") or None,
                condition_on_previous_text=True
            )
            text = "".join(seg.text for seg in segments).strip()
            return text or "(asr empty)"
    except Exception as e:
        _log.exception("ASR error")
        return f"(asr error: {e})"

def chat_complete(user_text: str) -> str:
    try:
        if not API_KEY.strip():
            return f"(realtime disabled: missing OPENAI_API_KEY) You said: {user_text}"
        if not _backend.ws or _backend.ws.closed:
            _run(_backend.connect())
        return _run(_backend.chat(user_text))
    except websockets.exceptions.ConnectionClosedError as e:
        return f"(realtime failed: invalid key/session) You said: {user_text}"
    except Exception as e:
        return f"(realtime error: {e}) You said: {user_text}"

def tts_synthesize(text: str, sample_rate: int) -> np.ndarray:
    """
    OpenAI TTS -> WAV/MP3 -> mono int16 at `sample_rate`.
    Requests the provided sample_rate to match the output device (e.g., 48000).
    If resampling is still needed, applies a tiny low-pass first to reduce hiss.
    """
    import os, io, json, wave, contextlib, numpy as np, tempfile, subprocess

    sr_out = int(sample_rate or 16000)
    api = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
    voice = os.getenv("TTS_VOICE", "alloy")
    tts_only = os.getenv("OPENAI_TTS_ONLY", "0").lower() in {"1","true","yes","on"}

    def _lowpass_ma(x: np.ndarray, n: int = 5) -> np.ndarray:
        # tiny moving-average low-pass (cheap & cheerful)
        if x.size == 0 or n <= 1: return x
        kernel = np.ones(n, dtype=np.float32) / n
        y = np.convolve(x.astype(np.float32), kernel, mode="same")
        return y.astype(np.float32)

    def _resample_int16(pcm: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
        if sr_in == sr_out or pcm.size == 0:
            return pcm.astype(np.int16)
        # mild low-pass before upsampling to cut harsh highs
        y = _lowpass_ma(pcm.astype(np.float32), 5)
        x = np.arange(y.size, dtype=np.float32)
        t_new = np.linspace(0, x[-1], int(y.size * sr_out / sr_in), dtype=np.float32)
        z = np.interp(t_new, x, y)
        return np.clip(z, -32768, 32767).astype(np.int16)

    def _fallback_say(msg: str) -> np.ndarray:
        try:
            with tempfile.TemporaryDirectory() as td:
                wav_path = os.path.join(td, "out.wav")
                subprocess.run(["say", "-o", wav_path, f"--data-format=LEI16@{sr_out}", msg], check=True)
                with contextlib.closing(wave.open(wav_path, "rb")) as wf:
                    ch = wf.getnchannels(); fr = wf.getframerate(); n = wf.getnframes()
                    pcm = np.frombuffer(wf.readframes(n), dtype=np.int16)
                if ch > 1: pcm = pcm.reshape(-1, ch).mean(axis=1).astype(np.int16)
                if fr != sr_out: pcm = _resample_int16(pcm, fr, sr_out)
                return pcm.reshape(-1)
        except Exception as e:
            _log.warning("say() fallback failed: %r", e)
            t = np.arange(sr_out, dtype=np.float32)/sr_out
            return (0.08*np.sin(2*np.pi*440*t)*32767).astype(np.int16)

    if not api:
        _log.warning("OPENAI_API_KEY missing; %s", "blocking (OPENAI_TTS_ONLY)" if tts_only else "using say() fallback")
        return (np.zeros((0,), np.int16) if tts_only else _fallback_say(text))

    try:
        import requests
        # ask explicitly for this rate; server may still return MP3
        payload = {"model": model, "voice": voice, "input": text, "format": "wav", "sample_rate": sr_out}
        r = requests.post(
            "https://api.openai.com/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {api}",
                "Content-Type": "application/json",
                "Accept": "audio/wav",
            },
            json=payload, timeout=60,
        )
        ctype = r.headers.get("Content-Type", "")
        data = r.content
        _log.info("TTS status=%s ct=%s len=%s", r.status_code, ctype, len(data))

        if r.status_code != 200:
            try: _log.warning("TTS error: %s", r.text[:600])
            except Exception: pass
            return (np.zeros((0,), np.int16) if tts_only else _fallback_say(text))

        # --- WAV path ---
        if (len(data) >= 12 and data[:4] == b"RIFF") or ("wav" in ctype):
            with contextlib.closing(wave.open(io.BytesIO(data), "rb")) as wf:
                ch = wf.getnchannels(); fr = wf.getframerate(); n = wf.getnframes()
                pcm = np.frombuffer(wf.readframes(n), dtype=np.int16)
            if ch > 1: pcm = pcm.reshape(-1, ch).mean(axis=1).astype(np.int16)
            if fr != sr_out: pcm = _resample_int16(pcm, fr, sr_out)
            return pcm.reshape(-1)

        # --- MP3 path ---
        if ("mpeg" in ctype) or (len(data) >= 3 and data[:3] == b"ID3") or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
            try:
                with tempfile.TemporaryDirectory() as td:
                    mp3p = os.path.join(td, "in.mp3")
                    wavp = os.path.join(td, "out.wav")
                    with open(mp3p, "wb") as f: f.write(data)
                    subprocess.run(["afconvert", mp3p, wavp, "-f", "WAVE", "-d", "LEI16", "-c", "1", "-r", str(sr_out)], check=True)
                    with contextlib.closing(wave.open(wavp, "rb")) as wf:
                        ch = wf.getnchannels(); fr = wf.getframerate(); n = wf.getnframes()
                        pcm = np.frombuffer(wf.readframes(n), dtype=np.int16)
                    if ch > 1: pcm = pcm.reshape(-1, ch).mean(axis=1).astype(np.int16)
                    if fr != sr_out: pcm = _resample_int16(pcm, fr, sr_out)
                    return pcm.reshape(-1)
            except Exception as e:
                _log.warning("MP3->WAV conversion failed: %r", e)
                return (np.zeros((0,), np.int16) if tts_only else _fallback_say(text))

        _log.warning("Unexpected TTS content-type: %s", ctype)
        return (np.zeros((0,), np.int16) if tts_only else _fallback_say(text))

    except Exception as e:
        _log.warning("OpenAI TTS exception: %r", e)
        return (np.zeros((0,), np.int16) if tts_only else _fallback_say(text))

    """
    OpenAI TTS -> audio bytes (WAV or MP3) -> mono int16 at `sample_rate`.
    If server returns MP3 (audio/mpeg), convert to WAV using macOS `afconvert`.
    Falls back to macOS `say` only if OPENAI_TTS_ONLY is not set.
    """
    import os, io, json, wave, contextlib, numpy as np, tempfile, subprocess

    sr_out = int(sample_rate or 16000)
    api = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
    voice = os.getenv("TTS_VOICE", "alloy")
    tts_only = os.getenv("OPENAI_TTS_ONLY", "0").lower() in {"1","true","yes","on"}

    def _resample_int16(pcm: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
        if sr_in == sr_out or pcm.size == 0:
            return pcm.astype(np.int16)
        x = np.arange(pcm.size, dtype=np.float32)
        t_new = np.linspace(0, x[-1], int(pcm.size * sr_out / sr_in), dtype=np.float32)
        y = np.interp(t_new, x, pcm.astype(np.float32))
        return np.clip(y, -32768, 32767).astype(np.int16)

    def _fallback_say(msg: str) -> np.ndarray:
        try:
            with tempfile.TemporaryDirectory() as td:
                wav_path = os.path.join(td, "out.wav")
                subprocess.run(["say", "-o", wav_path, f"--data-format=LEI16@{sr_out}", msg], check=True)
                with contextlib.closing(wave.open(wav_path, "rb")) as wf:
                    ch = wf.getnchannels(); fr = wf.getframerate(); n = wf.getnframes()
                    pcm = np.frombuffer(wf.readframes(n), dtype=np.int16)
                if ch > 1:
                    pcm = pcm.reshape(-1, ch).mean(axis=1).astype(np.int16)
                if fr != sr_out:
                    pcm = _resample_int16(pcm, fr, sr_out)
                return pcm.reshape(-1)
        except Exception as e:
            _log.warning("say() fallback failed: %r", e)
            t = np.arange(sr_out, dtype=np.float32)/sr_out
            return (0.08*np.sin(2*np.pi*440*t)*32767).astype(np.int16)

    if not api:
        _log.warning("OPENAI_API_KEY missing; %s", "blocking (OPENAI_TTS_ONLY)" if tts_only else "using say() fallback")
        return (np.zeros((0,), np.int16) if tts_only else _fallback_say(text))

    try:
        import requests
        payload = {"model": model, "voice": voice, "input": text, "format": "wav"}  # ask for wav
        r = requests.post(
            "https://api.openai.com/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {api}",
                "Content-Type": "application/json",
                "Accept": "audio/wav",  # still may return audio/mpeg
            },
            json=payload,
            timeout=60,
        )

        ctype = r.headers.get("Content-Type", "")
        data = r.content
        _log.info("TTS status=%s ct=%s len=%s", r.status_code, ctype, len(data))

        if r.status_code != 200:
            # log server message and fallback/return
            try:
                _log.warning("TTS error: %s", r.text[:600])
            except Exception:
                pass
            return (np.zeros((0,), np.int16) if tts_only else _fallback_say(text))

        # --- case A: WAV/RIFF payload ---
        if (len(data) >= 12 and data[:4] == b"RIFF") or ("wav" in ctype):
            with contextlib.closing(wave.open(io.BytesIO(data), "rb")) as wf:
                ch = wf.getnchannels(); fr = wf.getframerate(); n = wf.getnframes()
                pcm = np.frombuffer(wf.readframes(n), dtype=np.int16)
            if ch > 1:
                pcm = pcm.reshape(-1, ch).mean(axis=1).astype(np.int16)
            if fr != sr_out:
                pcm = _resample_int16(pcm, fr, sr_out)
            return pcm.reshape(-1)

        # --- case B: MP3 (audio/mpeg) payload ---
        if ("mpeg" in ctype) or (len(data) >= 3 and data[:3] == b"ID3") or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
            # convert MP3 -> WAV using macOS afconvert (built-in)
            try:
                with tempfile.TemporaryDirectory() as td:
                    mp3p = os.path.join(td, "in.mp3")
                    wavp = os.path.join(td, "out.wav")
                    with open(mp3p, "wb") as f:
                        f.write(data)
                    subprocess.run(["afconvert", mp3p, wavp, "-f", "WAVE", "-d", "LEI16", "-c", "1", "-r", str(sr_out)], check=True)
                    with contextlib.closing(wave.open(wavp, "rb")) as wf:
                        ch = wf.getnchannels(); fr = wf.getframerate(); n = wf.getnframes()
                        pcm = np.frombuffer(wf.readframes(n), dtype=np.int16)
                    if ch > 1:
                        pcm = pcm.reshape(-1, ch).mean(axis=1).astype(np.int16)
                    if fr != sr_out:
                        pcm = _resample_int16(pcm, fr, sr_out)
                    return pcm.reshape(-1)
            except Exception as e:
                _log.warning("MP3->WAV conversion failed: %r", e)
                return (np.zeros((0,), np.int16) if tts_only else _fallback_say(text))

        # unknown content type → fallback or silence
        _log.warning("Unexpected TTS content-type: %s", ctype)
        return (np.zeros((0,), np.int16) if tts_only else _fallback_say(text))

    except Exception as e:
        _log.warning("OpenAI TTS exception: %r", e)
        return (np.zeros((0,), np.int16) if tts_only else _fallback_say(text))