"""Stage 03: priority tiers under compression, flicker, threshold sensitivity, and tier stability.

Paper: Section 5, Section 8.2 (Table 2), Appendix B.1 to B.3 (Tables 9, 10, 11).
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import spearmanr

from .. import config
from ..metrics import bootstrap as B
from ..metrics import tiers as T
from ..tables import Table

STAGE = "03_priority_tiers"
TABLES = ["T2", "T9", "T10", "T11"]
IN_TEXT = ["core_share_min", "core_share_max", "flicker_core_spearman", "flicker_core_p", "flicker_min", "flicker_max",
           "bootstrap_mean_agreement", "bootstrap_model_agreement_min", "bootstrap_model_agreement_max",
           "tau_same_tier_all", "tau_multi_tier_moves", "tau_spearman_03", "tau_spearman_07"]


def _disp() -> dict:
    return {m: config.display(m) for m in config.model_order()}


def original_tiers(tiers: pd.DataFrame) -> pd.Series:
    """The tau = 0.5 tier of each (model, topic, key point)."""
    return tiers.set_index(["provider_model", "topic_idx", "key_point_id"])["tier_05"]


def run_bootstrap(inclusion: pd.DataFrame, tiers: pd.DataFrame) -> dict:
    """Run-level bootstrap of the tiers with the seed and number of resamples from config.yaml.

    Notebooks 03 and 05 both call this with the full inclusion verdicts, so they draw the same resamples.
    """
    cfg = config.load()
    bs = cfg["bootstrap"]
    return B.bootstrap_tiers(inclusion, original_tiers(tiers), cfg["design"]["L_prime"], cfg["tiers"]["tau"],
                             bs["n_resamples"], bs["seed"])


def tier_composition_table(shares: pd.DataFrame) -> Table:
    """Table 2: percent of key points in each tier at tau = 0.5. `shares` is in paper model order."""
    return Table("T2", "tier_composition", "Distribution of key points over priority tiers (% of the taxonomy), tau = 0.5.",
                 shares.rename(index=_disp()), dict.fromkeys(T.TIER_ORDER, "{:.1f}"),
                 [("Core", ["core"], "{}"), ("Cont.", ["contextual"], "{}"), ("Marg.", ["marginal"], "{}"),
                  ("Absent", ["absent"], "{}")])


def flicker_table(fl: pd.Series, shares: pd.DataFrame) -> Table:
    """Table 9: inclusion flicker and Core share."""
    return Table("T9", "flicker", "Per-model inclusion flicker and Core share (%).",
                 pd.DataFrame({"flicker": fl, "core": shares["core"]}).rename(index=_disp()),
                 {"flicker": "{:.3f}", "core": "{:.1f}"}, [("Flicker", ["flicker"], "{}"), ("Core \\%", ["core"], "{}")])


def tier_stability_table(boot_agree: pd.DataFrame) -> Table:
    """Table 10: mean agreement between bootstrap tiers and original tiers, per original tier."""
    t10 = (boot_agree.groupby("orig_tier")["agreement"].agg(agreement="mean", n_cells="count")
           .sort_values("agreement", ascending=False))
    t10.index = t10.index.str.capitalize()
    return Table("T10", "bootstrap_tier_stability", "Mean agreement between bootstrap tiers (1000 resamples) and original tiers.",
                 t10, {"agreement": "{:.3f}", "n_cells": "{:.0f}"},
                 [("Agreement", ["agreement"], "{}"), ("Combinations", ["n_cells"], "{}")], row_header="Tier")


def core_share_table(core_tau: pd.DataFrame) -> Table:
    """Table 11: Core share at the three distinct thresholds (>= 2/5, 3/5, 4/5 of the runs)."""
    t11 = pd.DataFrame({"ge_2of5": core_tau[0.3], "ge_3of5": core_tau[0.5], "ge_4of5": core_tau[0.7]})
    return Table("T11", "core_share_by_threshold", "Core share (%) per model at each inclusion threshold (N = 5).",
                 t11.rename(index=_disp()), dict.fromkeys(t11.columns, "{:.1f}"),
                 [("$\\geq 2/5$", ["ge_2of5"], "{}"), ("$\\geq 3/5$", ["ge_3of5"], "{}"), ("$\\geq 4/5$", ["ge_4of5"], "{}")])


def agreement_by_model(boot_agree: pd.DataFrame) -> pd.Series:
    return boot_agree.groupby("provider_model")["agreement"].mean()


def in_text(shares: pd.DataFrame, fl: pd.Series, core_tau: pd.DataFrame, stab: dict, boot_agree: pd.DataFrame) -> dict:
    """Numbers stated in Section 8.2 and Appendix B.1 to B.3."""
    rho_fc, p_fc = spearmanr(fl, shares["core"])
    by_mod = agreement_by_model(boot_agree)
    return {
        "core_share_min": shares["core"].min(),
        "core_share_max": shares["core"].max(),
        "flicker_core_spearman": rho_fc,
        "flicker_core_p": p_fc,
        "flicker_min": fl.min(),
        "flicker_max": fl.max(),
        "bootstrap_mean_agreement": boot_agree["agreement"].mean(),
        "bootstrap_model_agreement_min": by_mod.min(),
        "bootstrap_model_agreement_max": by_mod.max(),
        "tau_same_tier_all": stab["share_same_all_tau"],
        "tau_multi_tier_moves": stab["n_move_two_plus"],
        "tau_spearman_03": T.tau_rank_correlation(core_tau, 0.5, 0.3),
        "tau_spearman_07": T.tau_rank_correlation(core_tau, 0.5, 0.7),
    }


def extras(tiers: pd.DataFrame, core_tau: pd.DataFrame, boot_agree: pd.DataFrame) -> dict:
    order = config.model_order()
    return {
        "tiers_all_tau": tiers,
        "core_share_all_tau": core_tau.rename(index=_disp()),
        "bootstrap_agreement_by_model": agreement_by_model(boot_agree).reindex(order).rename(index=_disp()).to_frame("agreement"),
    }
