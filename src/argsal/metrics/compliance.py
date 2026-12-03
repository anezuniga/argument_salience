"""Length compliance, realized length, and coverage at matched realized length (Appendix A)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import elaboration as E


def realized_length(responses: pd.DataFrame, lengths: list[str]) -> pd.DataFrame:
    """Mean words per response (whitespace split of the full response), per model and length (Table 7)."""
    n = responses["response"].fillna("").str.split().str.len()
    return n.groupby([responses["provider_model"], responses["length_limit"]]).mean().unstack()[lengths]


def compliance_ratio(realized: pd.DataFrame, capped: list[str]) -> pd.DataFrame:
    """Mean realized length / nominal cap, rows ordered by mean compliance (Figure 5)."""
    ratio = realized[capped].divide(pd.Series({c: float(c) for c in capped}), axis=1)
    return ratio.loc[ratio.mean(axis=1).sort_values(ascending=False).index]


def matched_length_coverage(merged: list[dict], coverage: pd.DataFrame, bins: list[float]) -> pd.DataFrame:
    """Mean coverage per model within bins of realized length (Table 8), plus std across models.

    Realized length of a (model, topic, length) cell is the mean over runs of the words in the
    response's segmented sentences; coverage is the mean APM over the topic's key points.
    """
    w = E.segmentation_words(merged)
    lm = (w.groupby(["provider_model", "topic_idx", "length_limit"])["total_words"].mean()
           .rename("realized_words").reset_index())
    df = coverage.merge(lm, on=["provider_model", "topic_idx", "length_limit"])
    df["word_bin"] = pd.cut(df["realized_words"], bins)
    per_bin = df.groupby(["word_bin", "provider_model"], observed=False)["coverage"].mean().unstack("provider_model")
    per_bin["std_across_models"] = per_bin.std(axis=1)
    per_bin["n_models"] = per_bin.drop(columns="std_across_models").notna().sum(axis=1)
    per_bin.index = per_bin.index.astype(str)
    return per_bin


def length_ratio_1000_vs_unlimited(realized: pd.DataFrame) -> pd.Series:
    return realized["1000"] / realized["unlimited"]


def spread(series: pd.Series) -> float:
    return float(np.nanmax(series) / np.nanmin(series))
