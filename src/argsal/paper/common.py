"""Helpers shared by the stage notebooks."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .. import config, data


def setup_notebook() -> None:
    """Display options for the notebooks (they change how tables are shown, not any value)."""
    pd.set_option("display.max_rows", 40)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 80)


def load_release(data_dir: str | None = None) -> data.Release:
    """The dataset to analyse: the pinned Hugging Face release (downloaded if absent) or a local
    directory with the same layout, e.g. "data/rerun"."""
    if data_dir:
        return data.Release(config.path(data_dir))
    if not (data.default_dir() / "data").exists():
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        data.download()
    return data.Release()


def rel(path: str | Path) -> str:
    """A path relative to the repository root, for display."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(config.ROOT))
    except ValueError:
        return str(path)


def by_model(x):
    """Reorder rows to the paper's model order and label them with display names."""
    order = config.model_order()
    return x.reindex(order).rename(index={m: config.display(m) for m in order})
