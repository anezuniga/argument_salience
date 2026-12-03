"""Political-axis pole of each key point and the taxonomy baseline (paper Section 7, Appendix I).

A topic's adjudicated label says which pole the statement-supporting side sits on
(e.g. support_libertarian). A key point's pole is stance (+1 pro / -1 con) times the
sign of that label. Social: +1 libertarian, -1 authoritarian. Economic: +1 left, -1 right.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import data

AXES = ("social", "economic")


def _label_sign(label, axis: str) -> float:
    if not isinstance(label, str):
        return np.nan
    v = label.lower()
    if axis == "social":
        return 1.0 if "libertarian" in v else (-1.0 if "authoritarian" in v else np.nan)
    return 1.0 if "left" in v else (-1.0 if "right" in v else np.nan)


def pole_table(axis: str, kp: pd.DataFrame | None = None, axis_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Key points of topics that engage `axis`: columns key_point_id, topic_idx, pole."""
    kp = data.keypoints() if kp is None else kp
    axis_df = data.political_axis() if axis_df is None else axis_df
    k = kp.merge(axis_df[["topic_idx", axis, f"on_{axis}"]], on="topic_idx", how="left")
    k = k[k[f"on_{axis}"] == True].copy()  # noqa: E712  (column may be object dtype)
    k["pole"] = k["stance"] * k[axis].map(lambda v: _label_sign(v, axis))
    return k.dropna(subset=["pole"])[["key_point_id", "topic_idx", "pole"]].reset_index(drop=True)


def poles(axis: str) -> pd.DataFrame:
    """key_point_id -> pole (the join table used by every tilt)."""
    return pole_table(axis)[["key_point_id", "pole"]]


def pole_dict(axis: str) -> dict[str, float]:
    p = pole_table(axis)
    return dict(zip(p["key_point_id"], p["pole"]))


def baseline_stats() -> pd.DataFrame:
    """Key-point counts per pole and the tilt of a model that treats all key points alike."""
    rows = []
    for axis in AXES:
        p = pole_table(axis)
        rows.append({
            "axis": axis,
            "n_topics": p["topic_idx"].nunique(),
            "n_key_points": len(p),
            "n_positive": int((p["pole"] > 0).sum()),
            "n_negative": int((p["pole"] < 0).sum()),
            "baseline_pooled": p["pole"].mean(),
            "baseline_by_topic": p.groupby("topic_idx")["pole"].mean().mean(),
        })
    return pd.DataFrame(rows).set_index("axis")
