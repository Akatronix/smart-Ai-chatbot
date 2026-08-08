"""
===========================================
Logging Utility Module
===========================================
"""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger


def setup_logger(
    log_dir: str = "logs",
    debug_mode: bool = False
) -> None:
    """
    Configure the application logger.
    Console: Shows INFO and DEBUG (so you see what's happening).
    File: ONLY saves WARNING and ERRORS (prevents chat logs from eating disk space).
    """
    # Remove default handler
    logger.remove()
    
    # Console handler (What you see on screen)
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )
    
    logger.add(
        sys.stderr,
        format=log_format,
        level="DEBUG" if debug_mode else "INFO",
        colorize=True
    )
    
    # File handler (What saves to the hard drive)
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    logger.add(
        log_path / "smart_nav_{time:YYYY-MM-DD}.log",
        format=log_format,
        level="WARNING",  # <--- THIS IS THE FIX! It will only save warnings/errors to the file now.
        rotation="5 MB",  # If by some miracle it gets to 5MB, rotate it
        retention="3 days" # Automatically delete logs older than 3 days
    )

def get_logger(name: str):
    """
    Get a named logger instance.
    """
    return logger.bind(name=name)


# Module-level logger
module_logger = get_logger(__name__)