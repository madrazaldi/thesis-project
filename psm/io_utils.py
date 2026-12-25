"""Output helpers — CSV writers and run-log appenders."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import RESULTS_DIR


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(df: pd.DataFrame, filename: str) -> Path:
    ensure_dirs()
    out = RESULTS_DIR / filename
    df.to_csv(out, index=False)
    return out


def write_text(content: str, filename: str) -> Path:
    ensure_dirs()
    out = RESULTS_DIR / filename
    out.write_text(content, encoding="utf-8")
    return out


def append_log(message: str, filename: str = "run_log.txt") -> None:
    ensure_dirs()
    out = RESULTS_DIR / filename
    stamp = datetime.now().isoformat(timespec="seconds")
    with out.open("a", encoding="utf-8") as handle:
        handle.write(f"[{stamp}] {message}\n")
