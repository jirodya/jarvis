# logger.py
import logging
import os
import datetime
from typing import Optional

# keep a registry so multiple calls don't add duplicate handlers
_LOGGERS: dict[str, logging.Logger] = {}

def _ensure_day_dir() -> str:
    day = datetime.date.today().strftime("%Y%m%d")
    path = os.path.join("logs", day)
    os.makedirs(path, exist_ok=True)
    return path

def get_logger(name: str, level: int = logging.DEBUG, console: bool = False) -> logging.Logger:
    """
    Returns a module-specific logger that writes to:
      logs/YYYYMMDD/{name}.log

    - One logger per name (no duplicate handlers).
    - Keeps websockets and root loggers quiet to avoid leaking headers.
    - Set console=True if you also want a console stream (default off).
    """
    if name in _LOGGERS:
        return _LOGGERS[name]

    log_dir = _ensure_day_dir()
    file_path = os.path.join(log_dir, f"{name}.log")

    logger = logging.getLogger(f"jarvis.{name}")
    logger.setLevel(level)
    logger.propagate = False  # don’t bubble up to root

    # file handler
    fh = logging.FileHandler(file_path, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(fh)

    # optional console handler (off by default)
    if console:
        ch = logging.StreamHandler()
        ch.setLevel(level)
        ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(ch)

    # quiet third-party spam (and sensitive headers) globally, but do this once
    root = logging.getLogger()
    if not getattr(root, "_jarvis_quieted", False):
        root.setLevel(logging.INFO)
        logging.getLogger("websockets").setLevel(logging.WARNING)
        logging.getLogger("websockets.client").setLevel(logging.WARNING)
        setattr(root, "_jarvis_quieted", True)

    _LOGGERS[name] = logger
    return logger