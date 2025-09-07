# main.py
import asyncio
from utils import load_config
from backend import JarvisBackend
from logger import get_logger    

async def run():
    log = get_logger("main") 
    cfg = load_config()
    backend = JarvisBackend(cfg["api_key"], cfg["model"], debug=True)
    await backend.connect()  # <-- open ONE session

    print("Jarvis ready. Type something, or Ctrl+C to quit.")
    try:
        while True:
            user_text = input("You: ")
            reply = await backend.chat(user_text)
            print("Jarvis:", reply)
    except KeyboardInterrupt:
        log.info("KeyboardInterrupt: exiting") 
    except Exception as e:
        print("ERR:", e)
        log.exception("Unhandled error")       
    finally:
        try:
            await backend.aclose()
        except Exception:
            log.info("Uknown exeption: exiting") 

if __name__ == "__main__":
    asyncio.run(run())