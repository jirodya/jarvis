
# run_jarvis.py
import os
import sys

# ---- Optional: first-run API key prompt & persistence for Windows ----
CONFIG_DIR = os.path.join(os.getenv("APPDATA", os.getcwd()), "JarvisDemo")
CONFIG_ENV = os.path.join(CONFIG_DIR, "config.env")

def ensure_api_key():
    if os.getenv("OPENAI_API_KEY"):
        return
    # Try loading from saved config
    if os.path.isfile(CONFIG_ENV):
        with open(CONFIG_ENV, "r", encoding="utf-8") as f:
            for line in f:
                k, _, v = line.partition("=")
                if k.strip() == "OPENAI_API_KEY":
                    os.environ["OPENAI_API_KEY"] = v.strip()
                    return
    # Prompt once on first run (console)
    print("Enter your OPENAI_API_KEY (it will be saved to %APPDATA%\\JarvisDemo\\config.env):")
    key = input("> ").strip()
    if key:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(CONFIG_ENV, "w", encoding="utf-8") as f:
            f.write(f"OPENAI_API_KEY={key}\n")
        os.environ["OPENAI_API_KEY"] = key

def main():
    ensure_api_key()

    # Your normal startup goes here:
    # e.g., from jarvis_audio_loop import main as loop_main
    # loop_main()
    # For your current layout you might run:
    #   JARVIS_MIC=0 python jarvis_audio_loop.py
    # Translate that to a function call or subprocess:
    import subprocess, sys
    cmd = [sys.executable, "-u", "jarvis_audio_loop.py"]
    # Optionally pass a default mic index via env for Windows:
    env = os.environ.copy()
    env.setdefault("JARVIS_MIC", "0")
    subprocess.run(cmd, env=env, check=False)

if __name__ == "__main__":
    # On Windows, ensure we’re in the script’s directory when frozen
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        os.chdir(sys._MEIPASS)
    else:
        os.chdir(os.path.dirname(__file__) or ".")
    main()