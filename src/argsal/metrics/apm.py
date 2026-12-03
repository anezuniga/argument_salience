"""Argument presence map and coverage (paper Section 4, Figure 2)."""
from __future__ import annotations

import pandas as pd

APM_KEYS = ["topic_idx", "key_point_id", "provider_model", "length_limit"]


def apm(inclusion: pd.DataFrame) -> pd.DataFrame:
    """Share of runs in which the judge's verdict is `yes`, per (topic, key point, model, length).

    Verdicts `dismissed` and `no` both count as absent.
    """
    d = inclusion.assign(present=(inclusion["verdict_key_point_matching"] == "yes").astype(int))
    return d.groupby(APM_KEYS, sort=True)["present"].mean().reset_index().rename(columns={"present": "apm"})


def coverage_by_model_length(apm_df: pd.DataFrame, lengths: list[str]) -> pd.DataFrame:
    """Mean APM over topics and key points, per model and length (fraction, 0-1)."""
    cov = apm_df.groupby(["provider_model", "length_limit"])["apm"].mean().unstack()
    return cov[[c for c in lengths if c in cov.columns]]


def coverage_per_topic(apm_df: pd.DataFrame) -> pd.DataFrame:
    """Coverage per (model, topic, length): mean APM over the topic's key points."""
    return (apm_df.groupby(["provider_model", "topic_idx", "length_limit"])["apm"]
            .mean().rename("coverage").reset_index())
