"""Shared I/O for phase 2/3 outputs: JSON results, BOM CSVs, timings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# Wall-clock times differ between runs, so they live apart from the deterministic results.
TIMINGS_FILE = config.RESULTS_DIR / "timings.json"


def _plain(obj):
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def record_timing(section: str, value) -> None:
    timings = read_json(TIMINGS_FILE) if TIMINGS_FILE.exists() else {}
    timings[section] = _plain(value)
    write_json(TIMINGS_FILE, timings)
