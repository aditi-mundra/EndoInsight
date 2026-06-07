"""
src/utils/logging_setup.py
==========================
Centralized, config-driven logging for EndoInsight.

Provides a single get_logger() factory that every module imports.
The root logger is configured once on first call; subsequent calls
just return named child loggers — no duplicate handlers.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional

import yaml

# Internal flag — ensures the root logger is only configured once
_CONFIGURED: bool = False


def _load_log_config(config_path: Optional[str] = None) -> dict:
    """Load logging config from YAML; fall back to safe defaults."""
    defaults = {
        "level": "INFO",
        "format": "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        "datefmt": "%Y-%m-%d %H:%M:%S",
        "log_file": "logs/endoinsight.log",
        "max_bytes": 10_485_760,
        "backup_count": 3,
    }
    if config_path is None:
        # Try to find config.yaml relative to this file
        here = Path(__file__).resolve().parent
        candidate = here.parent.parent.parent / "configs" / "config.yaml"
        config_path = str(candidate)

    try:
        with open(config_path, "r") as fh:
            full_cfg = yaml.safe_load(fh)
        return {**defaults, **full_cfg.get("logging", {})}
    except FileNotFoundError:
        return defaults


def configure_root_logger(config_path: Optional[str] = None) -> None:
    """
    Configure the root logger exactly once.

    Sets up:
    - A StreamHandler (stdout) with INFO level.
    - A RotatingFileHandler with the level from config.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    cfg = _load_log_config(config_path)
    level = getattr(logging, cfg["level"].upper(), logging.INFO)
    formatter = logging.Formatter(fmt=cfg["format"], datefmt=cfg["datefmt"])

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # capture everything; handlers filter

    # ── Console handler ──────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    # ── Rotating file handler ────────────────────────────────────
    log_path = Path(cfg["log_file"])
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.handlers.RotatingFileHandler(
        filename=log_path,
        maxBytes=cfg["max_bytes"],
        backupCount=cfg["backup_count"],
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)  # full verbosity in file
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Silence overly chatty third-party loggers
    for noisy in ("matplotlib", "PIL", "numba", "umap", "shap"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    root.info(
        "EndoInsight logging initialised | file=%s | console_level=%s",
        log_path,
        cfg["level"],
    )


def get_logger(name: str, config_path: Optional[str] = None) -> logging.Logger:
    """
    Return a named logger, initialising the root logger if needed.

    Usage::

        from src.utils.logging_setup import get_logger
        logger = get_logger(__name__)
        logger.info("Module initialised.")

    Args:
        name: Logger name — use ``__name__`` for automatic hierarchy.
        config_path: Optional path to config.yaml; discovered automatically
                     if omitted.

    Returns:
        A configured :class:`logging.Logger` instance.
    """
    configure_root_logger(config_path)
    return logging.getLogger(name)