"""Shared logging, IO, and formatting utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from config import LOG_LEVEL


def get_logger(name: str) -> logging.Logger:
    """Create or retrieve a configured console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))
    return logger


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(data: Any, path: Path) -> Path:
    """Persist dictionary/list cleanly as UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=_json_default, ensure_ascii=False)
    return path


def load_json(path: Path) -> Any:
    """Load JSON file as Python object."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def format_indian_number(value: float | int | None, decimals: int = 0) -> str:
    """Format a number concisely using Indian Lakh/Crore suffixes where appropriate."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1e7:
        return f"{sign}{abs_val / 1e7:.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}{abs_val / 1e5:.2f} L"
    if decimals == 0:
        return f"{sign}{abs_val:,.0f}"
    return f"{sign}{abs_val:,.{decimals}f}"
