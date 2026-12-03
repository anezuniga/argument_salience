"""Priority tiers under compression, flicker, and threshold sensitivity (Section 5, Appendix B)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TIER_ORDER = ["core", "contextual", "marginal", "absent"]
TIER_RANK = {"absent": 0, "marginal": 1, "contextual": 2, "core": 3}
CELL = ["topic_idx", "key_point_id", "provider_model"]


def tier_rule(A: np.ndarray, tau: float) -> np.ndarray:
    """Tier of each row of APM values over L' (last axis).

    core: >= tau at every length; contextual: >= tau at some but not all;
    marginal: never >= tau but > 0 somewhere; absent: 0 everywhere.
    """
    ge = A >= tau
    any_ge, all_ge = ge.any(-1), ge.all(-1)
    any_pos, all_zero = (A > 0).any(-1), (A == 0).all(-1)
    out = np.full(A.shape[:-1], "undefined", dtype=object)
    out[all_ge] = "core"
    out[any_ge & ~all_ge] = "contextual"
    out[~any_ge & any_pos] = "marginal"
    out[all_zero] = "absent"
    return out


def apm_wide(apm_df: pd.DataFrame, lengths: list[str]) -> pd.DataFrame:
    """APM over L' in wide form, one row per (topic, key point, model) that has any L' row.

    A length with no responses (a refused cell) counts as APM 0, as in the paper's pipeline.
    Cells with no response at any L' length get no row and therefore no tier.
    """
    sub = apm_df[apm_df["length_limit"].isin(lengths)]
    return (sub.pivot_table(index=CELL, columns="length_limit", values="apm", aggfunc="first")
               .reindex(columns=lengths).fillna(0.0).sort_index())


def assign_tiers(apm_df: pd.DataFrame, tau: float, lengths: list[str]) -> pd.Series:
    w = apm_wide(apm_df, lengths)
    return pd.Series(tier_rule(w.to_numpy(), tau), index=w.index, name="tier")


def tiers_all_tau(apm_df: pd.DataFrame, lengths: list[str], tau_grid: list[float]) -> pd.DataFrame:
    """One tier column per tau, named tier_03 ... tier_07."""
    cols = {f"tier_{int(round(t * 10)):02d}": assign_tiers(apm_df, t, lengths) for t in tau_grid}
    return pd.DataFrame(cols).reset_index()


def tier_shares(tiers: pd.DataFrame, col: str = "tier_05") -> pd.DataFrame:
    """Percent of each model's key points in each tier (Table 2)."""
    counts = tiers.groupby(["provider_model", col]).size().unstack(fill_value=0)
    return (counts.div(counts.sum(axis=1), axis=0) * 100).reindex(columns=TIER_ORDER, fill_value=0.0)


def core_share_by_tau(tiers: pd.DataFrame, tau_grid: list[float]) -> pd.DataFrame:
    out = {}
    for t in tau_grid:
        c = f"tier_{int(round(t * 10)):02d}"
        cnt = tiers.groupby(["provider_model", c]).size().unstack(fill_value=0)
        out[t] = cnt.get("core", 0) / cnt.sum(axis=1) * 100
    return pd.DataFrame(out)


def tau_stability(tiers: pd.DataFrame, tau_grid: list[float], base: float = 0.5) -> dict:
    """Share of cells with the same tier at every tau, and the largest tier move vs base."""
    cols = [f"tier_{int(round(t * 10)):02d}" for t in tau_grid]
    bcol = f"tier_{int(round(base * 10)):02d}"
    same = tiers[cols].nunique(axis=1) == 1
    b = tiers[bcol].map(TIER_RANK)
    jumps = pd.concat([(tiers[c].map(TIER_RANK) - b).abs() for c in cols if c != bcol], axis=1).max(axis=1)
    return {
        "n_cells": len(tiers),
        "share_same_all_tau": same.mean() * 100,
        "n_move_one": int((jumps == 1).sum()),
        "n_move_two_plus": int((jumps >= 2).sum()),
        "max_jump_counts": jumps.value_counts().sort_index(),
    }


def tau_rank_correlation(core_by_tau: pd.DataFrame, base: float, other: float) -> float:
    return spearmanr(core_by_tau[base], core_by_tau[other]).correlation


def flicker(apm_df: pd.DataFrame) -> pd.Series:
    """Mean min(p, 1-p) over (topic, key point, length) cells with APM > 0, per model (all lengths)."""
    def _f(p: np.ndarray) -> float:
        p = p[p > 0]
        return np.minimum(p, 1 - p).mean() if len(p) else np.nan
    return apm_df.groupby("provider_model")["apm"].apply(lambda s: _f(s.to_numpy())).rename("flicker")
