"""
src/utils/config_loader.py
===========================
Config-driven design helper for EndoInsight.

Loads config.yaml once and exposes a typed, dot-accessible namespace.
All modules should use ``load_config()`` rather than hard-coding paths.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class DotDict(dict):
    """
    A dict subclass that allows attribute-style access (d.key) in addition
    to the standard item-style access (d['key']).  Nested dicts are
    recursively converted.
    """

    def __getattr__(self, item: str) -> Any:
        try:
            val = self[item]
        except KeyError as exc:
            raise AttributeError(
                f"Config has no key '{item}'. Check configs/config.yaml."
            ) from exc
        return DotDict(val) if isinstance(val, dict) else val

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __delattr__(self, item: str) -> None:
        try:
            del self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc


def _find_config_path() -> Path:
    """
    Locate configs/config.yaml by walking up from this file.
    Supports running from any sub-directory.
    """
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        candidate = parent / "configs" / "config.yaml"
        if candidate.exists():
            return candidate
    # Last resort: check CWD
    cwd_candidate = Path(os.getcwd()) / "configs" / "config.yaml"
    if cwd_candidate.exists():
        return cwd_candidate
    raise FileNotFoundError(
        "configs/config.yaml not found. "
        "Run from the project root or set ENDOINSIGHT_CONFIG env var."
    )


@lru_cache(maxsize=1)
def load_config(config_path: Optional[str] = None) -> DotDict:
    """
    Load and cache the project configuration.

    The config is loaded exactly once per process (LRU-cached).

    Args:
        config_path: Explicit path to config.yaml.  If ``None``, the file
                     is discovered automatically.

    Returns:
        A :class:`DotDict` with dot-accessible nested config values.

    Example::

        cfg = load_config()
        print(cfg.project.name)          # "EndoInsight"
        print(cfg.preprocessing.zscore_normalize)  # True
    """
    if config_path is None:
        env_path = os.environ.get("ENDOINSIGHT_CONFIG")
        path = Path(env_path) if env_path else _find_config_path()
    else:
        path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as fh:
        raw = yaml.safe_load(fh)

    cfg = DotDict(raw)
    logger.debug("Config loaded from %s", path)
    return cfg


def get_path(key: str, config_path: Optional[str] = None) -> Path:
    """
    Retrieve a path from the config and return it as an absolute Path.

    Args:
        key: Dot-separated key under ``paths``, e.g. ``'raw_data'``.
        config_path: Optional explicit config path.

    Returns:
        Absolute :class:`pathlib.Path`.
    """
    cfg = load_config(config_path)
    raw_path = cfg.paths[key]
    project_root = _find_config_path().parent
    return (project_root / raw_path).resolve()