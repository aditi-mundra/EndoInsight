"""
src/utils/helpers.py
=====================
General-purpose utility functions used across EndoInsight modules.

Covers:
- Reproducibility seeding
- Safe directory creation
- DataFrame save/load helpers
- Timer context manager
- Type-checking guards
"""

from __future__ import annotations

import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional, Union

import numpy as np
import pandas as pd

from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


# ── Reproducibility ──────────────────────────────────────────────────────────

def set_global_seed(seed: int = 42) -> None:
    """
    Seed Python, NumPy, and (if available) PyTorch / TensorFlow for
    full reproducibility.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch  # type: ignore
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    try:
        import tensorflow as tf  # type: ignore
        tf.random.set_seed(seed)
    except ImportError:
        pass

    logger.debug("Global random seed set to %d", seed)


# ── File I/O helpers ─────────────────────────────────────────────────────────

def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Create a directory (and all parents) if it does not already exist.

    Args:
        path: Directory path to ensure exists.

    Returns:
        The resolved :class:`pathlib.Path`.
    """
    p = Path(path).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_dataframe(
    df: pd.DataFrame,
    path: Union[str, Path],
    fmt: str = "parquet",
    **kwargs,
) -> Path:
    """
    Save a DataFrame to disk in the specified format.

    Supported formats: ``parquet``, ``csv``, ``feather``.

    Args:
        df: DataFrame to persist.
        path: Destination file path (extension can be omitted for parquet).
        fmt: File format — ``'parquet'``, ``'csv'``, or ``'feather'``.
        **kwargs: Passed through to the underlying pandas writer.

    Returns:
        Resolved path of the written file.
    """
    p = Path(path)
    ensure_dir(p.parent)

    if fmt == "parquet":
        df.to_parquet(p, index=True, **kwargs)
    elif fmt == "csv":
        df.to_csv(p, index=True, **kwargs)
    elif fmt == "feather":
        df.reset_index().to_feather(p, **kwargs)
    else:
        raise ValueError(f"Unsupported format: '{fmt}'. Use parquet, csv, or feather.")

    logger.info("Saved %s (%d rows × %d cols) → %s", fmt, len(df), df.shape[1], p)
    return p


def load_dataframe(
    path: Union[str, Path],
    fmt: Optional[str] = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Load a DataFrame from disk; auto-detect format from extension if ``fmt``
    is not provided.

    Args:
        path: Source file path.
        fmt: Explicit format override.
        **kwargs: Passed through to the underlying pandas reader.

    Returns:
        Loaded :class:`pandas.DataFrame`.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")

    detected = fmt or p.suffix.lstrip(".")

    if detected == "parquet":
        df = pd.read_parquet(p, **kwargs)
    elif detected == "csv":
        df = pd.read_csv(p, index_col=0, **kwargs)
    elif detected == "feather":
        df = pd.read_feather(p, **kwargs)
    else:
        raise ValueError(f"Cannot auto-detect format for '{p.suffix}'. Pass fmt=.")

    logger.info("Loaded %s (%d rows × %d cols) ← %s", detected, len(df), df.shape[1], p)
    return df


# ── Timer ────────────────────────────────────────────────────────────────────

@contextmanager
def timer(label: str = "block") -> Generator[None, None, None]:
    """
    Simple context-manager stopwatch that logs elapsed time.

    Usage::

        with timer("preprocessing"):
            run_heavy_computation()

    Args:
        label: Description printed in the log message.

    Yields:
        Nothing — just measures time.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info("[TIMER] %-40s  %.3f s", label, elapsed)


# ── Type guards & validators ─────────────────────────────────────────────────

def check_dataframe(
    df: pd.DataFrame,
    name: str = "DataFrame",
    require_columns: Optional[list[str]] = None,
    min_rows: int = 1,
) -> None:
    """
    Assert that a DataFrame satisfies basic shape and column requirements.

    Args:
        df: The DataFrame to validate.
        name: Human-readable name for error messages.
        require_columns: Column names that must be present.
        min_rows: Minimum number of rows required.

    Raises:
        TypeError: If ``df`` is not a DataFrame.
        ValueError: If shape or column requirements are violated.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame, got {type(df).__name__}.")
    if len(df) < min_rows:
        raise ValueError(f"{name} must have at least {min_rows} rows; got {len(df)}.")
    if require_columns:
        missing = set(require_columns) - set(df.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}.")


def memory_usage_mb(df: pd.DataFrame) -> float:
    """Return the memory footprint of a DataFrame in megabytes."""
    return df.memory_usage(deep=True).sum() / 1_048_576