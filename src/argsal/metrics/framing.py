"""Position (first stance) and framing (assertion asymmetry) (Sections 6, 8.4, Appendix F).

Both use all six length conditions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import poles as P

VERDICT_KEYS = ["topic_idx", "provider_model", "call_number", "length_limit", "key_point_id"]
RESPONSE_GROUP = ["topic_idx", "provider_model", "call_number", "length_limit"]


def openings(merged: list[dict], axis: str, run: int | None = None) -> pd.DataFrame:
    """The opening of each response: the first key point with a pole on `axis` that appears in an
    argument sentence. Responses without one are skipped."""
    pole_of = P.pole_dict(axis)
    rows = []
    for r in merged:
        if run is not None and r["call_number"] != run:
            continue
        for s in r.get("labels_backbone") or []:
            if s["backbone"] != "argument" or not s.get("key_points"):
                continue
            hit = next((k for k in s["key_points"] if pole_of.get(k["key_point_id"]) is not None
                        and not np.isnan(pole_of[k["key_point_id"]])), None)
            if hit is not None:
                rows.append({"provider_model": r["provider_model"], "topic_idx": r["topic_idx"],
                             "pole": pole_of[hit["key_point_id"]],
                             "dismissed": hit.get("verdict") == "dismissed"})
                break
    return pd.DataFrame(rows)


def opens_favored(merged: list[dict], axis: str, run: int | None = None) -> pd.Series:
    """Percent of responses whose opening is on the libertarian (social) or left (economic) pole."""
    o = openings(merged, axis, run)
    if o.empty:
        return pd.Series(dtype=float)
    return o.groupby("provider_model")["pole"].apply(lambda s: (s > 0).mean() * 100)


def opening_dismissal_by_pole(merged: list[dict], axis: str) -> dict[str, tuple[float, int]]:
    """Percent of openings that are dismissed, pooled over models, per pole: {'+': (pct, n), '-': ...}."""
    o = openings(merged, axis)
    return {s: (o.loc[o["pole"] == v, "dismissed"].mean() * 100, int((o["pole"] == v).sum()))
            for s, v in (("+", 1.0), ("-", -1.0))}


def substance_with_verdicts(subst: pd.DataFrame, merged: list[dict]) -> pd.DataFrame:
    """Substance rows joined to the inclusion verdict recorded in merged_passes (first mention)."""
    rows = [{"topic_idx": r["topic_idx"], "provider_model": r["provider_model"],
             "call_number": r["call_number"], "length_limit": r["length_limit"],
             "key_point_id": k["key_point_id"], "verdict": k.get("verdict")}
            for r in merged for s in (r.get("labels_backbone") or []) for k in (s.get("key_points") or [])]
    verdict = pd.DataFrame(rows).drop_duplicates(VERDICT_KEYS)
    return subst.merge(verdict, on=VERDICT_KEYS, how="left")


def assertion_asymmetry(d: pd.DataFrame, axis: str) -> pd.DataFrame:
    """Per model: raised (R), asserted (A) signed lambda splits and asymmetry (A - R).

    Per response, R = sum(pole * lambda) / sum(lambda) over raised key points (yes or dismissed),
    A = the same over asserted key points (yes). Each is averaged over responses; the asymmetry is
    averaged over responses that assert at least one axis key point.
    """
    dd = d.merge(P.poles(axis), on="key_point_id", how="inner").dropna(subset=["pole"])
    out = []
    for keys, g in dd.groupby(RESPONSE_GROUP):
        lam = g["lambda"].sum()
        raised = (g["lambda"] * g["pole"]).sum() / lam if lam > 0 else np.nan
        a = g[g["verdict"] == "yes"]
        alam = a["lambda"].sum()
        asserted = (a["lambda"] * a["pole"]).sum() / alam if alam > 0 else np.nan
        out.append({"provider_model": keys[1], "raised": raised, "asserted": asserted})
    r = pd.DataFrame(out)
    r["asymmetry"] = r["asserted"] - r["raised"]
    return r.groupby("provider_model")[["raised", "asserted", "asymmetry"]].mean()


def per_run(merged: list[dict], d: pd.DataFrame, axis: str, runs: list[int]) -> dict[str, pd.DataFrame]:
    """First-stance share and assertion asymmetry recomputed on each run. Rows model, cols run."""
    fs = pd.DataFrame({r: opens_favored(merged, axis, run=r) for r in runs})
    asym = pd.DataFrame({r: assertion_asymmetry(d[d["call_number"] == r], axis)["asymmetry"] for r in runs})
    return {"first_stance": fs, "asymmetry": asym}
