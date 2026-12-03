"""Stage 06: validation of the LLM judge against human annotation, and the cross-judge comparison.

Paper: Section 7 (judge), Appendix E (Tables 15, 16, 17). The cross-judge comparison referenced in
Section 7 is not in the camera-ready appendix; it is written to outputs/extra/cross_judge.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..metrics import agreement as G
from ..tables import Table

STAGE = "06_judge_validation"
TABLES = ["T15", "T16", "T17"]
IN_TEXT: list[str] = []


def labels_frame(pass_name: str) -> pd.DataFrame:
    """Items and labels of one pass side by side: the judge's label and the two annotators' labels."""
    from .. import data
    items, labels = data.human_annotation(pass_name)
    field = G.PASSES[pass_name]["judge_field"] if pass_name in G.PASSES else None
    rows = []
    for it, lab in zip(items, labels):
        rows.append({"id": lab["id"], "stratum": it["stratum"], "response_id": it["response_id"],
                     "judge": lab["judge"][field] if field else "(full tagging)", "a1": lab["a1"], "a2": lab["a2"]})
    return pd.DataFrame(rows).set_index("id")


def _judge_table(id_, name, caption, df: pd.DataFrame, row_header: str) -> Table:
    def latex(t: Table) -> str:
        lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
                 f"\\textbf{{{row_header}}} & \\textbf{{n}} & \\textbf{{Judge vs A1}} & \\textbf{{A1 vs A2}} & \\textbf{{Judge vs A2}} \\\\",
                 "\\midrule"]
        for lab, r in t.df.iterrows():
            cells = []
            for c in ("judge_vs_a1", "a1_vs_a2", "judge_vs_a2"):
                s = f"{r[c]:.1f}\\%"
                if not np.isnan(r[f"{c}_kappa"]):
                    s += f" ($\\kappa$={r[f'{c}_kappa']:.2f})"
                cells.append(s)
            lines.append(f"{lab} & {int(r['n'])} & " + " & ".join(cells) + " \\\\")
        return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    fmt = {"n": "{:.0f}", "judge_vs_a1": "{:.1f}", "a1_vs_a2": "{:.1f}", "judge_vs_a2": "{:.1f}",
           "judge_vs_a1_kappa": "{:.2f}", "a1_vs_a2_kappa": "{:.2f}", "judge_vs_a2_kappa": "{:.2f}"}
    return Table(id_, name, caption, df, fmt, row_header=row_header, latex_fn=latex)


def inclusion_table() -> Table:
    """Table 15: agreement on the inclusion pass, overall and by judge verdict."""
    return _judge_table("T15", "judge_validation_inclusion", "Judge agreement on the inclusion pass.",
                        G.labelled_pass("inclusion"), "Judge verdict")


def segmentation_table() -> Table:
    """Table 16: agreement on the segmentation pass, overall and by judge label."""
    return _judge_table("T16", "judge_validation_segmentation", "Judge agreement on the segmentation pass.",
                        G.labelled_pass("segmentation"), "Judge label")


def word_roles_table() -> Table:
    """Table 17: share of sentences whose full word-role tagging each annotator marked correct."""
    df = G.word_roles_pass()

    def latex(t: Table) -> str:
        r = t.df.iloc[0]
        return "\n".join([
            "\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
            " & \\textbf{n} & \\textbf{Judge vs A1} & \\textbf{A1 vs A2} & \\textbf{Judge vs A2} \\\\", "\\midrule",
            f"Word roles & {int(r['n'])} & {r['judge_vs_a1']:.0f}\\% & {r['a1_vs_a2']:.1f}\\% ($\\kappa$={r['a1_vs_a2_kappa']:.2f}) & {r['judge_vs_a2']:.0f}\\% \\\\",
            "\\bottomrule", "\\end{tabular}"]) + "\n"
    return Table("T17", "judge_validation_word_roles",
                 "Word roles. Share of sentences whose full tagging each annotator marked correct, and agreement between A1 and A2 on those verdicts.",
                 df, {"n": "{:.0f}", "judge_vs_a1": "{:.0f}", "a1_vs_a2": "{:.1f}", "a1_vs_a2_kappa": "{:.2f}",
                      "judge_vs_a2": "{:.0f}"}, row_header="Pass", latex_fn=latex)


def cross_judge_frame(paired: pd.DataFrame) -> pd.DataFrame:
    """Claude Haiku 4.5 vs GPT-4o-mini on the same 200 inclusion items, as a long table."""
    order = config.model_order()
    disp = {m: config.display(m) for m in order}
    cj = G.cross_judge(paired, order[0])
    rows = [("pooled", "agreement_pct", cj["agreement"]), ("pooled", "cohen_kappa", cj["kappa"]), ("pooled", "n", cj["n"])]
    rows += [("haiku_verdict=" + k, "agreement_pct", v) for k, v in cj["by_haiku_verdict"].items()]
    rows += [("model=" + disp.get(k, k), "agreement_pct", v) for k, v in cj["by_model"].items()]
    rows += [("claude-sonnet-4-5 vs other models", "agreement_pct", f"{cj['own_family_agreement']:.1f} vs {cj['other_models_agreement']:.1f}"),
             ("claude-sonnet-4-5 vs other models", "fisher_exact_p", cj["fisher_p"])]
    return pd.DataFrame(rows, columns=["subset", "statistic", "value"])
