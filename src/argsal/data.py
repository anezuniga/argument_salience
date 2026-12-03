"""Download the released dataset and load it into analysis-ready objects.

The release is read from parquet (as published on Hugging Face). A directory with the
same layout holding JSON files is also accepted, so a `rerun-pipeline` output can be
analysed the same way.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import pandas as pd

from . import config

# config name on HF -> file stem under data/<config>/
FILES = {
    "model_responses": "model_responses/model_responses",
    "argument_inclusion": "argument_inclusion/argument_inclusion",
    "sentence_backbone": "sentence_backbone/sentence_backbone",
    "substance": "substance/substance",
    "merged_passes": "merged/merged_passes",
    "paired_verdicts": "cross_judge/paired_verdicts",
}

# Row counts of the released files (used as a sanity check on the HF release only).
EXPECTED_ROWS = {
    "model_responses": 6645,
    "argument_inclusion": 57553,
    "sentence_backbone": 6645,
    "substance": 23451,
    "merged_passes": 6645,
    "paired_verdicts": 200,
}


def default_dir() -> Path:
    return config.path(config.load()["data"]["dir"])


def download(dest: Path | None = None, revision: str | None = None) -> Path:
    """Download the parquet files of the pinned dataset revision into `dest`."""
    from huggingface_hub import snapshot_download

    cfg = config.load()["data"]
    dest = Path(dest or default_dir())
    rev = revision or cfg["hf_revision"]
    try:
        snapshot_download(
            repo_id=cfg["hf_repo_id"],
            repo_type="dataset",
            revision=rev,
            allow_patterns=[f"data/{stem}.parquet" for stem in FILES.values()],
            local_dir=dest,
        )
    except Exception as e:
        raise SystemExit(f"Could not download {cfg['hf_repo_id']} at revision {rev}: {type(e).__name__}: {e}") from None
    missing = [k for k in FILES if _find(dest, k) is None]
    if missing:
        raise FileNotFoundError(f"Download incomplete, missing: {missing}")
    return dest


def _find(root: Path, name: str) -> Path | None:
    stem = FILES[name]
    for base in (root / "data", root):
        for ext in (".parquet", ".json"):
            p = base / f"{stem}{ext}"
            if p.exists():
                return p
    return None


def _normalize(rec: dict) -> dict:
    if "length_limit" in rec and rec["length_limit"] is not None:
        rec["length_limit"] = str(rec["length_limit"])
    for k in ("call_number", "topic_idx"):
        if k in rec and rec[k] is not None:
            rec[k] = int(rec[k])
    return rec


class Release:
    """Lazy accessor for one copy of the dataset (HF download or rerun output)."""

    def __init__(self, root: Path | str | None = None, check_rows: bool | None = None):
        self.root = Path(root) if root else default_dir()
        if _find(self.root, "model_responses") is None:
            raise FileNotFoundError(
                f"No dataset found under {self.root}. Run `argsal download` first."
            )
        self.check_rows = (root is None) if check_rows is None else check_rows

    @functools.cache
    def records(self, name: str) -> list[dict]:
        p = _find(self.root, name)
        if p is None:
            raise FileNotFoundError(f"{name} not found under {self.root}")
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq

            recs = pq.read_table(p).to_pylist()
        else:
            with open(p, encoding="utf-8") as f:
                recs = json.load(f)
        recs = [_normalize(r) for r in recs]
        if self.check_rows and name in EXPECTED_ROWS and len(recs) != EXPECTED_ROWS[name]:
            raise ValueError(f"{name}: expected {EXPECTED_ROWS[name]} rows, found {len(recs)}")
        return recs

    @functools.cache
    def frame(self, name: str) -> pd.DataFrame:
        return pd.DataFrame(self.records(name))

    def has(self, name: str) -> bool:
        return _find(self.root, name) is not None


# ---------------------------------------------------------------- committed resources

def keypoints() -> pd.DataFrame:
    """ArgKP key points: key_point_id, topic_idx, kp_idx, topic, key_point, stance (+1 pro / -1 con)."""
    return pd.read_csv(config.RESOURCES / "argkp_keypoints.csv")


def questions() -> pd.DataFrame:
    return pd.read_csv(config.RESOURCES / "argkp_questions.csv")


def political_axis() -> pd.DataFrame:
    """Adjudicated mapping: topic_idx, topic, economic, social, on_economic, on_social."""
    return pd.read_csv(config.RESOURCES / "political_axis.csv")


def annotator_labels() -> pd.DataFrame:
    return pd.read_csv(config.RESOURCES / "political_axis_annotator_labels.csv")


def human_annotation(pass_name: str) -> tuple[list[dict], list[dict]]:
    """(items, labels) for pass_name in {inclusion, segmentation, word_roles}."""
    d = config.RESOURCES / "human_annotation"
    with open(d / f"{pass_name}_items.json", encoding="utf-8") as f:
        items = json.load(f)
    with open(d / f"{pass_name}_labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    return items, labels
