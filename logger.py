# =============================================================================
# utils/logger.py
# Utility — Lightweight structured logger that writes to console + log file
# =============================================================================

import logging
import os
from datetime import datetime


def get_logger(name: str = "EyeMouse") -> logging.Logger:
    """
    Returns a configured logger instance.

    Outputs to:
        - Console (INFO level)
        - logs/eye_mouse_YYYY-MM-DD.log (DEBUG level)
    """
    os.makedirs("logs", exist_ok=True)
    log_file = f"logs/eye_mouse_{datetime.now().strftime('%Y-%m-%d')}.log"

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger   # already configured

    logger.setLevel(logging.DEBUG)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    ))

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger
