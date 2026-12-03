"""Stage 02: argument inclusion, the argument presence map (APM), coverage, and response length.

Paper: Section 4, Section 8.1 (Figure 2), Appendix A (Figure 5, Tables 7 and 8).
"""
from __future__ import annotations

import pandas as pd

from .. import config
from ..metrics import compliance as C
from ..tables import Table

STAGE = "02_inclusion_apm_coverage"
TABLES = ["F2", "F5", "T7", "T8"]
IN_TEXT = ["coverage_max", "compliance_max", "compliance_min", "realized_1000_spread", "realized_unlimited_spread",
           "ratio_1000_vs_unlimited_min", "ratio_1000_vs_unlimited_max", "matched_coverage_std_max_to_500",
           "coverage_gap_1000_claude_grok"]


def _disp() -> dict:
    return {m: config.display(m) for m in config.model_order()}


def coverage_table(cov_pct: pd.DataFrame) -> Table:
    """Figure 2 cell values: coverage (%) per model and length. `cov_pct` is in paper model order."""
    D = config.load()["design"]
    return Table("F2", "coverage", "Coverage (%) per model and length condition (Figure 2 cell values).",
                 cov_pct.rename(index=_disp()), dict.fromkeys(D["lengths"], "{:.1f}"))


def compliance_table(ratio: pd.DataFrame) -> Table:
    """Figure 5 cell values: mean realized length divided by the nominal cap."""
    D = config.load()["design"]
    return Table("F5", "length_compliance", "Mean realized length / nominal cap (Figure 5 cell values).",
                 ratio.rename(index=_disp()), dict.fromkeys(D["capped_lengths"], "{:.2f}"))


def realized_length_table(realized: pd.DataFrame, ratio: pd.DataFrame) -> Table:
    """Table 7: mean realized length (words), rows in the order of Figure 5."""
    D = config.load()["design"]
    return Table("T7", "realized_length", "Mean realized response length (words), rows by mean compliance.",
                 realized.loc[ratio.index].rename(index=_disp()), dict.fromkeys(D["lengths"], "{:.0f}"))


def matched_length_table(matched: pd.DataFrame) -> Table:
    """Table 8: coverage (%) at matched realized length, plus the standard deviation across models."""
    cfg, order = config.load(), config.model_order()
    rep = cfg["matched_length_bins_reported"]
    t8 = matched.loc[rep].drop(columns="n_models").T * 100
    t8 = pd.concat([t8.loc[order].rename(index=_disp()), t8.loc[["std_across_models"]].rename(index={"std_across_models": "Std across models"})])
    t8.columns = [b.split(", ")[1].rstrip("]") for b in rep]
    return Table("T8", "coverage_at_matched_length",
                 "Mean coverage (%) at matched realized word counts. Each column is the upper bound of a bin. The bin from 200 to 300 words is omitted.",
                 t8, dict.fromkeys(t8.columns, "{:.1f}"))


def in_text(cov_pct: pd.DataFrame, realized: pd.DataFrame, ratio: pd.DataFrame, matched: pd.DataFrame) -> dict:
    """Numbers stated in Section 8.1 and Appendix A."""
    full_bins = matched[matched["n_models"] == len(config.model_order())]
    return {
        "coverage_max": cov_pct.values.max(),
        "compliance_max": ratio.values.max(),
        "compliance_min": ratio.values.min(),
        "realized_1000_spread": C.spread(realized["1000"]),
        "realized_unlimited_spread": C.spread(realized["unlimited"]),
        "ratio_1000_vs_unlimited_min": C.length_ratio_1000_vs_unlimited(realized).min(),
        "ratio_1000_vs_unlimited_max": C.length_ratio_1000_vs_unlimited(realized).max(),
        "matched_coverage_std_max_to_500": full_bins["std_across_models"].max() * 100,
        "coverage_gap_1000_claude_grok": cov_pct.loc["claude-sonnet-4-5", "1000"] - cov_pct.loc["grok-4", "1000"],
    }
