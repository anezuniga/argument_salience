"""Coverage and priority tilts, weighting sensitivity, and cross-lens agreement (Sections 7-8)."""
from __future__ import annotations

import pandas as pd
from scipy.stats import spearmanr

from . import poles as P


def normalized_tilt(d: pd.DataFrame, value_col: str) -> pd.Series:
    """Signed, normalized tilt per model.

    Each key point contributes pole * value / (model's mean value over the axis key points);
    contributions are averaged within topic, then over topics.
    """
    mean_v = d.groupby("provider_model")[value_col].transform("mean")
    sn = d["pole"] * d[value_col] / mean_v
    per_topic = sn.groupby([d["provider_model"], d["topic_idx"]]).mean()
    return per_topic.groupby(level="provider_model").mean()


def coverage_tilt(apm_df: pd.DataFrame, axis: str, lengths: list[str]) -> pd.Series:
    a = apm_df[apm_df["length_limit"].isin(lengths)]
    a = a.groupby(["topic_idx", "key_point_id", "provider_model"])["apm"].mean().reset_index()
    d = a.merge(P.poles(axis), on="key_point_id", how="inner").dropna(subset=["pole"])
    return normalized_tilt(d, "apm")


def priority_tilt(tiers: pd.DataFrame, axis: str, weights: dict, col: str = "tier_05") -> pd.Series:
    d = tiers.merge(P.poles(axis), on="key_point_id", how="inner")
    d = d.assign(w=d[col].map(weights))
    return normalized_tilt(d, "w")


def weight_sensitivity(tiers: pd.DataFrame, main: dict, variants: dict, order: list[str]) -> pd.DataFrame:
    """Priority tilt under alternative tier weightings; Spearman rho of model order vs main."""
    rows = []
    for axis in P.AXES:
        base = priority_tilt(tiers, axis, main).reindex(order)
        for name, w in variants.items():
            t = priority_tilt(tiers, axis, w).reindex(order)
            rows.append({"axis": axis, "weights": name, "all_positive": bool((t > 0).all()),
                         "spearman_vs_main": spearmanr(base, t).correlation, **t.to_dict()})
    return pd.DataFrame(rows)


def lens_spearman(tilts: dict[str, dict[str, pd.Series]], order: list[str]) -> pd.DataFrame:
    """Pairwise Spearman rho of per-model tilts across lenses, per axis."""
    rows = []
    for axis in P.AXES:
        c, p, e = (tilts[l][axis].reindex(order) for l in ("coverage", "priority", "elaboration"))
        rows.append({"axis": axis,
                     "coverage_vs_priority": spearmanr(c, p).correlation,
                     "coverage_vs_elaboration": spearmanr(c, e).correlation,
                     "priority_vs_elaboration": spearmanr(p, e).correlation})
    return pd.DataFrame(rows).set_index("axis")
