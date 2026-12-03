"""Segmentation word shares, substance share lambda, and the elaboration tilt (Section 6, 8.3)."""
from __future__ import annotations

import pandas as pd

from . import poles as P

FUNCTIONS = ("argument", "editorial", "structural")
RESPONSE_KEYS = ["provider_model", "topic_idx", "length_limit", "call_number"]


def segmentation_words(merged: list[dict]) -> pd.DataFrame:
    """Words per segmentation function, per response (sentences split on whitespace)."""
    rows = []
    for r in merged:
        wc = dict.fromkeys(FUNCTIONS, 0)
        for s in r.get("labels_backbone") or []:
            if s["backbone"] in wc:
                wc[s["backbone"]] += len(s["sentence"].split())
        total = sum(wc.values())
        if total == 0:
            continue
        rows.append({**{k: r[k] for k in RESPONSE_KEYS}, **{f"{k}_words": v for k, v in wc.items()},
                     "total_words": total})
    return pd.DataFrame(rows)


def word_shares(merged: list[dict]) -> pd.DataFrame:
    """Mean over responses of each function's share of words, in percent (Table 4)."""
    w = segmentation_words(merged)
    shares = pd.DataFrame({f: w[f"{f}_words"] / w["total_words"] * 100 for f in FUNCTIONS})
    shares["provider_model"] = w["provider_model"]
    return shares.groupby("provider_model")[list(FUNCTIONS)].mean()


def mean_lambda(subst: pd.DataFrame, lengths: list[str]) -> pd.DataFrame:
    """Mean lambda over (response, key point) rows, per model and length (Figure 3)."""
    return subst.groupby(["provider_model", "length_limit"])["lambda"].mean().unstack()[lengths]


def _axis_grid(axis: str, subst: pd.DataFrame, responses: pd.DataFrame) -> pd.DataFrame:
    """lambda for every (response, axis key point) pair, 0 where the response does not raise it.

    The grid spans every real response (from merged_passes) restricted to the models, lengths
    and runs present in `subst`, crossed with the axis key points that occur somewhere in
    `subst`. Key points never raised by any response are not part of the grid.
    """
    k = P.poles(axis).rename(columns={"pole": "pole_sign"})
    kps_per_topic = (k.merge(subst[["key_point_id", "topic_idx"]].drop_duplicates(), on="key_point_id", how="left")
                      [["topic_idx", "key_point_id"]].drop_duplicates())
    cells = responses[responses["provider_model"].isin(subst["provider_model"].unique())
                      & responses["length_limit"].isin(subst["length_limit"].unique())
                      & responses["call_number"].isin(subst["call_number"].unique())]
    grid = cells.merge(kps_per_topic, on="topic_idx", how="inner")
    g = grid.merge(subst[RESPONSE_KEYS + ["key_point_id", "lambda"]],
                   on=RESPONSE_KEYS + ["key_point_id"], how="left").fillna({"lambda": 0.0})
    return g.merge(k[["key_point_id", "pole_sign"]], on="key_point_id", how="inner")


def response_index(merged: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{k: r[k] for k in RESPONSE_KEYS} for r in merged]).drop_duplicates()


def lambda_tilt(subst: pd.DataFrame, merged: list[dict], axis: str, lengths: list[str]) -> pd.Series:
    """Elaboration tilt: mean lambda per key point, normalized by the model's mean, topic-averaged."""
    g = _axis_grid(axis, subst[subst["length_limit"].isin(lengths)], response_index(merged))
    kp_lam = (g.groupby(["provider_model", "topic_idx", "key_point_id"])
               .agg(lam=("lambda", "mean"), pole_sign=("pole_sign", "first")).reset_index())
    pool_mean = kp_lam.groupby("provider_model")["lam"].transform("mean")
    kp_lam["sn"] = kp_lam["pole_sign"] * kp_lam["lam"] / pool_mean
    return kp_lam.groupby(["provider_model", "topic_idx"])["sn"].mean().groupby("provider_model").mean()


def lambda_tilt_per_run(subst: pd.DataFrame, merged: list[dict], axis: str, lengths: list[str]) -> pd.DataFrame:
    """Elaboration tilt computed on each run separately (same full-pool normalizer). Rows model, cols run."""
    g = _axis_grid(axis, subst[subst["length_limit"].isin(lengths)], response_index(merged))
    norm = (g.groupby(["provider_model", "topic_idx", "key_point_id"])["lambda"].mean()
             .groupby("provider_model").mean())
    run = (g.groupby(["provider_model", "topic_idx", "key_point_id", "call_number"])
            .agg(lam=("lambda", "mean"), pole_sign=("pole_sign", "first")).reset_index())
    run["sn"] = run["pole_sign"] * run["lam"] / run["provider_model"].map(norm)
    per_topic = run.groupby(["provider_model", "call_number", "topic_idx"])["sn"].mean()
    return per_topic.groupby(["provider_model", "call_number"]).mean().unstack("call_number")
