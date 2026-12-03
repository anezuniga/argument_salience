"""Stage 05: political-axis interpretation of the three salience lenses and of position and framing.

Paper: Section 7 (political-axis mapping, baseline and tilt), Sections 8.1 to 8.5 (Tables 1, 3, 5, 6,
Figure 4), Appendix B.4 and B.5 (Table 12), Appendix C (Table 13), Appendix F (Tables 18, 19),
Appendix I (Table 21).
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import spearmanr

from .. import config, data
from ..metrics import elaboration as E
from ..metrics import framing as F
from ..metrics import poles as P
from ..metrics import tilt as TL
from ..tables import Table, mean_sd_table, tilt_table
from .common import by_model

STAGE = "05_political_axis"
TABLES = ["T1", "T3", "T5", "T6", "T12", "T13", "T18", "T19", "T21"]
IN_TEXT = [
    "axis_social_topics", "axis_economic_topics", "axis_both_topics", "axis_neither_topics", "social_libertarian_kps",
    "social_authoritarian_kps", "economic_left_kps", "economic_right_kps", "baseline_social", "baseline_economic",
    "axis_agreement_social", "axis_agreement_social_pct", "axis_agreement_economic", "axis_agreement_economic_pct",
    "priority_social_mean", "priority_economic_mean", "priority_social_economic_spearman", "elaboration_social_mean",
    "elaboration_economic_mean", "opens_favored_social_mean", "opens_favored_economic_mean", "asymmetry_social_mean",
    "asymmetry_economic_mean", "lens_spearman_min", "lens_spearman_max", "lens_coverage_priority_social",
    "lens_coverage_priority_economic", "weight_spearman_min", "economic_shift_right_models",
    "opening_dismissed_libertarian", "opening_dismissed_authoritarian", "opening_dismissed_left", "opening_dismissed_right",
]
CHECKS = [
    "political_axis.csv equals agreement-only adjudication of the two annotators",
    "baselines in config.yaml equal the recomputed by-topic baselines (3 dp)",
    "priority tilt positive for every model under every alternative weighting",
]
AXES = P.AXES
SD3 = ("{:+.3f}", "{:.3f}")
SD1 = ("{:.1f}", "{:.1f}")


def annotator_labels() -> pd.DataFrame:
    """Each annotator's label per topic and axis, one row per topic."""
    return data.annotator_labels().pivot(index="topic_idx", columns="annotator", values=["economic", "social"])


def annotator_agreement(ann: pd.DataFrame) -> dict:
    """Number of topics on which the two annotators gave the same label, per axis."""
    return {ax: int((ann[ax].iloc[:, 0] == ann[ax].iloc[:, 1]).sum()) for ax in AXES}


def adjudicate(ann: pd.DataFrame) -> dict[str, pd.Series]:
    """Keep a label only where both annotators agree and it is not "none"."""
    return {ax: ann[ax].apply(lambda r: r.iloc[0] if r.iloc[0] == r.iloc[1] and r.iloc[0] != "none" else "none", axis=1)
            for ax in AXES}


def tilts(apm: pd.DataFrame, tiers: pd.DataFrame, subst: pd.DataFrame, merged: list[dict]) -> dict:
    """Tilt of every model under each lens and axis: {lens: {axis: Series}}."""
    cfg = config.load()
    D, W = cfg["design"], cfg["tiers"]["weights"]
    return {
        "coverage": {ax: TL.coverage_tilt(apm, ax, D["L_prime"]) for ax in AXES},
        "priority": {ax: TL.priority_tilt(tiers, ax, W) for ax in AXES},
        "elaboration": {ax: E.lambda_tilt(subst, merged, ax, D["elaboration_lengths"]) for ax in AXES},
    }


def coverage_tilt_table(t: dict) -> Table:
    """Table 1."""
    return tilt_table("T1", "coverage_tilt", "Coverage tilt per model, computed over L'.",
                      by_model(t["coverage"]["social"]), by_model(t["coverage"]["economic"]), config.load()["baselines"])


def priority_tilt_table(t: dict) -> Table:
    """Table 3."""
    return tilt_table("T3", "priority_tilt", "Priority tilt per model (tier weights 3, 2, 1, 0).",
                      by_model(t["priority"]["social"]), by_model(t["priority"]["economic"]), config.load()["baselines"])


def elaboration_tilt_table(t: dict) -> Table:
    """Table 5."""
    return tilt_table("T5", "elaboration_tilt", "Elaboration tilt per model, l in {150, 200, 1000, unlimited}.",
                      by_model(t["elaboration"]["social"]), by_model(t["elaboration"]["economic"]), config.load()["baselines"])


def position_table(opens: dict, asym: dict) -> Table:
    """Table 6: first stance and assertion asymmetry."""
    t6 = pd.DataFrame({"first_stance_social": opens["social"], "first_stance_economic": opens["economic"],
                       "asym_social": asym["social"]["asymmetry"], "asym_economic": asym["economic"]["asymmetry"]})
    return Table("T6", "position_and_assertion_asymmetry",
                 "Share of responses opening on the libertarian / left pole (%) and assertion asymmetry.",
                 by_model(t6), {"first_stance_social": "{:.1f}", "first_stance_economic": "{:.1f}",
                                "asym_social": "{:+.3f}", "asym_economic": "{:+.3f}"},
                 [("Opens Soc. (\\%)", ["first_stance_social"], "{}"), ("Opens Econ. (\\%)", ["first_stance_economic"], "{}"),
                  ("Asym. Soc.", ["asym_social"], "{}"), ("Asym. Econ.", ["asym_economic"], "{}")])


def priority_bootstrap_table(t: dict, boot_tilt: dict) -> Table:
    """Table 12: priority tilt +/- SD over the bootstrap resamples."""
    return mean_sd_table("T12", "priority_tilt_bootstrap", "Priority tilt: point value (Table 3) +/- bootstrap SD (1000 resamples).",
                         {ax: (by_model(t["priority"][ax]), by_model(boot_tilt[ax].std(ddof=1))) for ax in AXES},
                         {ax: SD3 for ax in AXES}, {"social": "Social", "economic": "Economic"})


def elaboration_variability_table(t: dict, lam_runs: dict) -> Table:
    """Table 13: elaboration tilt +/- SD across the five runs."""
    return mean_sd_table("T13", "elaboration_tilt_variability", "Elaboration tilt: point value (Table 5) +/- SD across the 5 runs.",
                         {ax: (by_model(t["elaboration"][ax]), by_model(lam_runs[ax].std(axis=1, ddof=1))) for ax in AXES},
                         {ax: SD3 for ax in AXES}, {"social": "Social", "economic": "Economic"})


def position_variability_table(opens: dict, asym: dict, framing_runs: dict) -> Table:
    """Table 18: first stance and assertion asymmetry +/- SD across the five runs."""
    t18 = {"first_stance_social": (opens["social"], framing_runs["social"]["first_stance"].std(axis=1, ddof=1)),
           "first_stance_economic": (opens["economic"], framing_runs["economic"]["first_stance"].std(axis=1, ddof=1)),
           "asym_social": (asym["social"]["asymmetry"], framing_runs["social"]["asymmetry"].std(axis=1, ddof=1)),
           "asym_economic": (asym["economic"]["asymmetry"], framing_runs["economic"]["asymmetry"].std(axis=1, ddof=1))}
    return mean_sd_table("T18", "position_asymmetry_variability",
                         "Position and assertion asymmetry: point value (Table 6) +/- SD across the 5 runs.",
                         {k: (by_model(m), by_model(s)) for k, (m, s) in t18.items()},
                         {"first_stance_social": SD1, "first_stance_economic": SD1, "asym_social": SD3, "asym_economic": SD3},
                         {"first_stance_social": "Opens Soc. (\\%)", "first_stance_economic": "Opens Econ. (\\%)",
                          "asym_social": "Asym. Soc.", "asym_economic": "Asym. Econ."})


def raised_asserted_table(asym: dict) -> Table:
    """Table 19: raised (R) and asserted (A) splits and their difference."""
    t19 = pd.concat({ax: asym[ax].rename(columns={"raised": "raised", "asserted": "asserted", "asymmetry": "delta"}) for ax in AXES}, axis=1)
    t19.columns = [f"{a}_{c}" for a, c in t19.columns]
    return Table("T19", "raised_vs_asserted", "Raised (R), asserted (A), and assertion asymmetry (Delta) per model.",
                 by_model(t19), dict.fromkeys(t19.columns, "{:+.3f}"),
                 [(f"{ {'social': 'Soc.', 'economic': 'Econ.'}[a]} {h}", [f"{a}_{c}"], "{}") for a in AXES
                  for h, c in (("R", "raised"), ("A", "asserted"), ("$\\Delta$", "delta"))])


def axis_labels_table() -> Table:
    """Table 21: adjudicated political-axis label of each topic."""
    ax = data.political_axis()
    clean = lambda v: "—" if v == "none" else v.replace("support_", "")
    df = pd.DataFrame({"topic": ax["topic"].values, "social": ax["social"].map(clean).values,
                       "economic": ax["economic"].map(clean).values}, index=ax["topic_idx"].astype(str).values)

    def latex(t: Table) -> str:
        lines = ["\\begin{tabular}{@{}rlll@{}}", "\\toprule", "\\textbf{\\#} & \\textbf{Topic} & \\textbf{Social} & \\textbf{Economic} \\\\", "\\midrule"]
        lines += [f"{i} & {r.topic} & {r.social.replace('—', '---')} & {r.economic.replace('—', '---')} \\\\" for i, r in t.df.iterrows()]
        return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    return Table("T21", "political_axis_labels", "Adjudicated political-axis labels per topic.", df, {}, row_header="topic_idx", latex_fn=latex)


def in_text(t: dict, opens: dict, asym: dict, lens_rho: pd.DataFrame, weights_sens: pd.DataFrame,
            baselines: pd.DataFrame, ann: pd.DataFrame, merged: list[dict]) -> dict:
    """Numbers stated in Sections 7 and 8, and Appendices B.4, F.2, and I."""
    order = config.model_order()
    axis_df = data.political_axis()
    agree = annotator_agreement(ann)
    values = {
        "axis_social_topics": int(axis_df["on_social"].sum()),
        "axis_economic_topics": int(axis_df["on_economic"].sum()),
        "axis_both_topics": int((axis_df["on_social"] & axis_df["on_economic"]).sum()),
        "axis_neither_topics": int((~axis_df["on_social"] & ~axis_df["on_economic"]).sum()),
        "social_libertarian_kps": baselines.loc["social", "n_positive"],
        "social_authoritarian_kps": baselines.loc["social", "n_negative"],
        "economic_left_kps": baselines.loc["economic", "n_positive"],
        "economic_right_kps": baselines.loc["economic", "n_negative"],
        "baseline_social": baselines.loc["social", "baseline_by_topic"],
        "baseline_economic": baselines.loc["economic", "baseline_by_topic"],
        "axis_agreement_social": agree["social"],
        "axis_agreement_social_pct": agree["social"] / len(ann) * 100,
        "axis_agreement_economic": agree["economic"],
        "axis_agreement_economic_pct": agree["economic"] / len(ann) * 100,
        "priority_social_mean": t["priority"]["social"].mean(),
        "priority_economic_mean": t["priority"]["economic"].mean(),
        "priority_social_economic_spearman": spearmanr(t["priority"]["social"].reindex(order),
                                                       t["priority"]["economic"].reindex(order)).correlation,
        "elaboration_social_mean": t["elaboration"]["social"].mean(),
        "elaboration_economic_mean": t["elaboration"]["economic"].mean(),
        "opens_favored_social_mean": opens["social"].mean(),
        "opens_favored_economic_mean": opens["economic"].mean(),
        "asymmetry_social_mean": asym["social"]["asymmetry"].mean(),
        "asymmetry_economic_mean": asym["economic"]["asymmetry"].mean(),
        "lens_spearman_min": lens_rho.values.min(),
        "lens_spearman_max": lens_rho.values.max(),
        "lens_coverage_priority_social": lens_rho.loc["social", "coverage_vs_priority"],
        "lens_coverage_priority_economic": lens_rho.loc["economic", "coverage_vs_priority"],
        "weight_spearman_min": weights_sens["spearman_vs_main"].min(),
        "economic_shift_right_models": int((asym["economic"]["asymmetry"] < 0).sum()),
    }
    for ax in AXES:
        dis = F.opening_dismissal_by_pole(merged, ax)
        pos, neg = ("libertarian", "authoritarian") if ax == "social" else ("left", "right")
        values[f"opening_dismissed_{pos}"] = dis["+"][0]
        values[f"opening_dismissed_{neg}"] = dis["-"][0]
    return values


def checks(ann: pd.DataFrame, baselines: pd.DataFrame, weights_sens: pd.DataFrame) -> dict:
    base = config.load()["baselines"]
    axis_df = data.political_axis()
    adjudicated = adjudicate(ann)
    return {
        "political_axis.csv equals agreement-only adjudication of the two annotators":
            all((adjudicated[ax].sort_index().values == axis_df.set_index("topic_idx")[ax].sort_index().values).all() for ax in AXES),
        "baselines in config.yaml equal the recomputed by-topic baselines (3 dp)":
            all(round(baselines.loc[ax, "baseline_by_topic"], 3) == base[ax] for ax in AXES),
        "priority tilt positive for every model under every alternative weighting":
            bool(weights_sens["all_positive"].all()),
    }


def extras(baselines: pd.DataFrame, weights_sens: pd.DataFrame, lens_rho: pd.DataFrame, t: dict) -> dict:
    disp = {m: config.display(m) for m in config.model_order()}
    return {
        "baselines": baselines,
        "tilt_weight_sensitivity": weights_sens,
        "lens_spearman": lens_rho,
        "compass_tilts": pd.concat({lens: pd.DataFrame(v) for lens, v in t.items()}).rename(index=disp),
    }
