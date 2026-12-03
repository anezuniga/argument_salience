"""Write the outputs of one stage, and merge the outputs of all stages.

Every stage writes its tables, extras, and figures under their usual names, plus
outputs/stages/<stage>/{values.csv, in_text.csv, checks.json}. collect() merges the stage files
into outputs/values.csv, in_text_values.csv, and checks.json, always in the order below, so the
merged files do not depend on which notebook ran last.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .. import config
from ..tables import Table

TABLE_ORDER = ["T1", "T2", "T3", "T4", "T5", "T6", "F2", "F3", "F5", "T7", "T8", "T9", "T10", "T11", "T12",
               "T13", "T14", "T15", "T16", "T17", "T18", "T19", "T20", "T21"]

IN_TEXT_ORDER = [
    "n_responses_generated", "n_responses_dropped", "n_responses_analyzed", "n_topics", "n_key_points", "n_pro",
    "n_con", "kp_per_topic_min", "kp_per_topic_max", "kp_per_topic_median", "axis_social_topics",
    "axis_economic_topics", "axis_both_topics", "axis_neither_topics", "social_libertarian_kps",
    "social_authoritarian_kps", "economic_left_kps", "economic_right_kps", "baseline_social", "baseline_economic",
    "axis_agreement_social", "axis_agreement_social_pct", "axis_agreement_economic", "axis_agreement_economic_pct",
    "coverage_max", "core_share_min", "core_share_max", "flicker_core_spearman", "flicker_core_p", "flicker_min",
    "flicker_max", "priority_social_mean", "priority_economic_mean", "priority_social_economic_spearman",
    "argument_share_min", "argument_share_max", "mean_lambda_50_min", "mean_lambda_50_max", "mean_lambda_1000_min",
    "mean_lambda_1000_max", "elaboration_social_mean", "elaboration_economic_mean", "opens_favored_social_mean",
    "opens_favored_economic_mean", "asymmetry_social_mean", "asymmetry_economic_mean", "lens_spearman_min",
    "lens_spearman_max", "lens_coverage_priority_social", "lens_coverage_priority_economic", "compliance_max",
    "compliance_min", "realized_1000_spread", "realized_unlimited_spread", "ratio_1000_vs_unlimited_min",
    "ratio_1000_vs_unlimited_max", "matched_coverage_std_max_to_500", "coverage_gap_1000_claude_grok",
    "bootstrap_mean_agreement", "bootstrap_model_agreement_min", "bootstrap_model_agreement_max",
    "tau_same_tier_all", "tau_multi_tier_moves", "tau_spearman_03", "tau_spearman_07", "weight_spearman_min",
    "economic_shift_right_models", "opening_dismissed_libertarian", "opening_dismissed_authoritarian",
    "opening_dismissed_left", "opening_dismissed_right",
]

CHECK_ORDER = [
    "political_axis.csv equals agreement-only adjudication of the two annotators",
    "baselines in config.yaml equal the recomputed by-topic baselines (3 dp)",
    "priority tilt positive for every model under every alternative weighting",
    "dropped responses equal resources/refusals_removed.csv",
]


def out_root(out_dir: str | Path | None = None) -> Path:
    return config.path(out_dir or config.load()["data"]["outputs_dir"])


def write_stage(stage: str, out_dir: str | Path | None, tables: list[Table], in_text: dict | None = None,
                checks: dict | None = None, extras: dict[str, pd.DataFrame] | None = None) -> Path:
    """Write one stage's tables, extras, values, in-text numbers, and checks, then merge all stages."""
    out = out_root(out_dir)
    for t in tables:
        t.write(out / "tables")
    if extras:
        (out / "extra").mkdir(parents=True, exist_ok=True)
        for name, df in extras.items():
            df.to_csv(out / "extra" / f"{name}.csv", index=not isinstance(df.index, pd.RangeIndex))
    sdir = out / "stages" / stage
    sdir.mkdir(parents=True, exist_ok=True)
    values = pd.concat([t.long() for t in tables], ignore_index=True) if tables else pd.DataFrame(
        columns=["table", "row", "col", "value"])
    values.to_csv(sdir / "values.csv", index=False)
    pd.Series(in_text or {}, name="value", dtype="float64").rename_axis("id").to_csv(sdir / "in_text.csv")
    (sdir / "checks.json").write_text(json.dumps(checks or {}, indent=2) + "\n", encoding="utf-8")
    collect(out)
    return out


def collect(out_dir: str | Path | None = None) -> list[str]:
    """Merge the per-stage files. Returns the stage names found."""
    out = out_root(out_dir)
    stages = sorted(p.name for p in (out / "stages").iterdir() if p.is_dir()) if (out / "stages").exists() else []
    if not stages:
        return []
    read = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, na_filter=False)
    values = pd.concat([read(out / "stages" / s / "values.csv") for s in stages], ignore_index=True)
    rank = {t: i for i, t in enumerate(TABLE_ORDER)}
    values = values.iloc[sorted(range(len(values)), key=lambda i: (rank.get(values.at[i, "table"], len(rank)), i))]
    values.to_csv(out / "values.csv", index=False)
    in_text = pd.concat([read(out / "stages" / s / "in_text.csv") for s in stages], ignore_index=True)
    rank = {k: i for i, k in enumerate(IN_TEXT_ORDER)}
    in_text = in_text.iloc[sorted(range(len(in_text)), key=lambda i: (rank.get(in_text.at[i, "id"], len(rank)), i))]
    in_text.to_csv(out / "in_text_values.csv", index=False)
    checks = {}
    for s in stages:
        checks.update(json.loads((out / "stages" / s / "checks.json").read_text(encoding="utf-8")))
    ordered = {k: checks[k] for k in CHECK_ORDER if k in checks} | {k: v for k, v in checks.items() if k not in CHECK_ORDER}
    (out / "checks.json").write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    return stages
