"""Run-level bootstrap of priority tiers and priority tilt (Appendix B.2, B.5).

For each (model, topic) and each length in L', the 5 runs are resampled with replacement,
APM is recomputed, and tiers are reassigned with the same rule. One random stream
(seeded) is consumed in a fixed loop order, so results are deterministic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import poles as P
from .tiers import tier_rule


def bootstrap_tiers(inclusion: pd.DataFrame, orig: pd.Series, lengths: list[str], tau: float,
                    n_resamples: int, seed: int) -> dict[tuple, tuple[list[str], np.ndarray]]:
    """(model, topic) -> (key points, bootstrap tiers of shape (n_kp, n_resamples)).

    `orig` is the original tier, indexed by (provider_model, topic_idx, key_point_id).
    """
    rng = np.random.default_rng(seed)
    inc = inclusion[inclusion["length_limit"].isin(lengths)].copy()
    inc["present"] = (inc["verdict_key_point_matching"] == "yes").astype(float)
    out = {}
    for (m, t), g in inc.groupby(["provider_model", "topic_idx"]):
        kps = sorted(k for k in g["key_point_id"].unique() if (m, t, k) in orig.index)
        if not kps:
            continue
        apm_boot = np.zeros((len(kps), n_resamples, len(lengths)))
        for li, L in enumerate(lengths):
            sub = g[g["length_limit"] == L]
            P_ = (sub.pivot_table(index="key_point_id", columns="call_number", values="present", aggfunc="max")
                     .reindex(kps).fillna(0.0).to_numpy())
            n_runs = P_.shape[1]
            if n_runs == 0:
                continue
            idx = rng.integers(0, n_runs, size=(n_resamples, n_runs))
            apm_boot[:, :, li] = P_[:, idx].mean(axis=2)
        out[(m, t)] = (kps, tier_rule(apm_boot, tau))
    return out


def tier_agreement(boot: dict, orig: pd.Series) -> pd.DataFrame:
    """Per (model, topic, key point): share of resamples whose tier equals the original tier."""
    rows = []
    for (m, t), (kps, tb) in boot.items():
        ov = np.array([orig[(m, t, k)] for k in kps], dtype=object)
        agree = (tb == ov[:, None]).mean(axis=1)
        rows += [{"provider_model": m, "topic_idx": t, "key_point_id": k, "orig_tier": ov[i], "agreement": agree[i]}
                 for i, k in enumerate(kps)]
    return pd.DataFrame(rows)


def priority_tilt_draws(boot: dict, axis: str, weights: dict) -> pd.DataFrame:
    """Priority tilt for every resample. Rows resample, cols model."""
    pole = P.pole_dict(axis)
    wmap = np.vectorize(lambda x: weights.get(x, np.nan), otypes=[float])
    out = {}
    for m in sorted({k[0] for k in boot}):
        topic_w, topic_p = [], []
        for (mm, t), (kps, tb) in boot.items():
            if mm != m:
                continue
            sel = [i for i, k in enumerate(kps) if k in pole]
            if sel:
                topic_w.append(wmap(tb[sel]))
                topic_p.append(np.array([pole[kps[i]] for i in sel]))
        mean_w = np.nanmean(np.concatenate(topic_w, axis=0), axis=0)
        per_topic = [np.nanmean(p[:, None] * w / mean_w, axis=0) for p, w in zip(topic_p, topic_w)]
        out[m] = np.mean(per_topic, axis=0)
    return pd.DataFrame(out)
