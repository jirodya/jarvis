import os
from dotenv import load_dotenv

def load_config():
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("❌ No API key found. Did you set OPENAI_API_KEY in .env?")

    return {
        "api_key": api_key,
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-realtime-preview-2024-12-17"),
        "rate": int(os.getenv("AUDIO_RATE", 16000)),
        "chunk": int(os.getenv("CHUNK_MS", 50)),
    }

