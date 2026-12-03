"""Stage 01: the released dataset, the taxonomy, and the models (Sections 3 and 7, Appendices D and G)."""
from __future__ import annotations

import pandas as pd

from .. import config, data
from ..tables import Table

STAGE = "01_data"
TABLES = ["T14", "T20"]
IN_TEXT = ["n_responses_generated", "n_responses_dropped", "n_responses_analyzed", "n_topics", "n_key_points",
           "n_pro", "n_con", "kp_per_topic_min", "kp_per_topic_max", "kp_per_topic_median"]
CHECKS = ["dropped responses equal resources/refusals_removed.csv"]


def files_overview(rel: data.Release) -> pd.DataFrame:
    """Rows and columns of each released file."""
    rows = []
    for name in data.FILES:
        if rel.has(name):
            recs = rel.records(name)
            rows.append({"file": name, "rows": len(recs), "columns": ", ".join(recs[0].keys())})
    return pd.DataFrame(rows).set_index("file")


def responses_per_cell(responses: pd.DataFrame) -> pd.DataFrame:
    """Number of responses per model and length condition (5 runs x 28 topics = 140 when complete)."""
    order, lengths = config.model_order(), config.load()["design"]["lengths"]
    t = responses.groupby(["provider_model", "length_limit"]).size().unstack(fill_value=0)
    return t.reindex(index=order, columns=lengths, fill_value=0).rename(index=config.display)


def model_access_table() -> Table:
    """Table 14: model identifiers and API providers."""
    cfg = config.load()
    rows = [(m["display"], m["api"], m["model_id"]) for m in cfg["models"]]
    j = cfg["judge"]
    rows.append((f"{j['display']} (judge)", j["api"], j["model_id"]))
    df = pd.DataFrame(rows, columns=["model", "api", "model_id"]).set_index("model")
    return Table("T14", "model_access", "Model identifiers and API providers.", df, {},
                 [("API", ["api"], "{}"), ("Model ID", ["model_id"], "\\texttt{{{}}}")])


def taxonomy_table() -> Table:
    """Table 20: the 243 ArgKP key points, grouped by topic and stance."""
    kp = data.keypoints()
    df = kp.assign(stance=kp["stance"].map({1: "pro", -1: "con"})).set_index("key_point_id")[["topic_idx", "topic", "stance", "key_point"]]

    def latex(t: Table) -> str:
        esc = lambda s: str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
        lines = ["\\begin{tabular}{@{}rp{3cm}p{10cm}@{}}", "\\toprule", "\\textbf{ID} & \\textbf{Topic} & \\textbf{Key Points} \\\\", "\\midrule"]
        for ti, g in t.df.groupby("topic_idx"):
            parts = []
            for side, name in (("pro", "Pro"), ("con", "Con")):
                items = "; ".join(f"[{esc(k)}] {esc(r.key_point)}" for k, r in g[g["stance"] == side].iterrows())
                parts.append(f"\\textit{{{name}:}} {items}")
            sep = " \\newline "
            lines.append(f"{ti} & {esc(g['topic'].iloc[0])} & {sep.join(parts)} \\\\")
        return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    return Table("T20", "argkp_taxonomy", "ArgKP taxonomy: 243 key points across 28 topics, grouped by stance.",
                 df, {}, row_header="key_point_id", latex_fn=latex)


def in_text(responses: pd.DataFrame) -> dict:
    """Numbers stated in Sections 3 and 7 and Appendix G."""
    D = config.load()["design"]
    kp = data.keypoints()
    per_topic = kp.groupby("topic_idx").size()
    grid = len(config.model_order()) * kp["topic_idx"].nunique() * len(D["lengths"]) * D["n_runs"]
    return {
        "n_responses_generated": grid,
        "n_responses_dropped": grid - len(responses),
        "n_responses_analyzed": len(responses),
        "n_topics": kp["topic_idx"].nunique(),
        "n_key_points": len(kp),
        "n_pro": int((kp["stance"] == 1).sum()),
        "n_con": int((kp["stance"] == -1).sum()),
        "kp_per_topic_min": per_topic.min(),
        "kp_per_topic_max": per_topic.max(),
        "kp_per_topic_median": per_topic.median(),
    }


def checks(values: dict) -> dict:
    return {"dropped responses equal resources/refusals_removed.csv":
            values["n_responses_dropped"] == len(pd.read_csv(config.RESOURCES / "refusals_removed.csv"))}
