"""Judge validation against human annotation (Appendix E) and the cross-judge comparison."""
from __future__ import annotations

from collections import Counter

import pandas as pd
from scipy.stats import fisher_exact

from .. import data

PASSES = {
    "inclusion": {"judge_field": "verdict", "labels": ["yes", "dismissed", "no"]},
    "segmentation": {"judge_field": "backbone", "labels": ["argument", "editorial", "structural"]},
}


def cohen_kappa(pairs: list[tuple], labels: list[str]) -> float:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca.get(l, 0) / n * cb.get(l, 0) / n for l in labels)
    return 1.0 if pe >= 1 else (po - pe) / (1 - pe)


def _agree(pairs: list[tuple]) -> float:
    return sum(a == b for a, b in pairs) / len(pairs) * 100


def labelled_pass(pass_name: str) -> pd.DataFrame:
    """Judge, A1 and A2 labels per item for the inclusion or segmentation pass (Tables 15, 16).

    Rows: Overall and one per judge label. Agreement in percent; kappa for the pooled set only.
    """
    cfg = PASSES[pass_name]
    _, labels = data.human_annotation(pass_name)
    df = pd.DataFrame([{"judge": r["judge"][cfg["judge_field"]], "a1": r["a1"], "a2": r["a2"]} for r in labels])
    pairs = {"judge_vs_a1": ("a1", "judge"), "a1_vs_a2": ("a1", "a2"), "judge_vs_a2": ("a2", "judge")}
    rows = []
    for row, sub in [("Overall", df)] + [(l, df[df["judge"] == l]) for l in cfg["labels"]]:
        rec = {"label": row, "n": len(sub)}
        for name, (x, y) in pairs.items():
            p = list(zip(sub[x], sub[y]))
            rec[name] = _agree(p)
            rec[f"{name}_kappa"] = cohen_kappa(p, cfg["labels"]) if row == "Overall" else float("nan")
        rows.append(rec)
    return pd.DataFrame(rows).set_index("label")


def word_roles_pass() -> pd.DataFrame:
    """Share of sentences each annotator marked the judge's full tagging correct, and A1-A2 agreement (Table 17)."""
    _, labels = data.human_annotation("word_roles")
    df = pd.DataFrame([{"a1": r["a1"], "a2": r["a2"]} for r in labels])
    p = list(zip(df["a1"], df["a2"]))
    return pd.DataFrame([{
        "n": len(df),
        "judge_vs_a1": (df["a1"] == "yes").mean() * 100,
        "a1_vs_a2": _agree(p),
        "a1_vs_a2_kappa": cohen_kappa(p, ["yes", "no"]),
        "judge_vs_a2": (df["a2"] == "yes").mean() * 100,
    }], index=["Overall"])


def cross_judge(paired: pd.DataFrame, own_family_model: str) -> dict:
    """Haiku 4.5 vs GPT-4o-mini on the same 200 inclusion items (referenced in Section 7)."""
    agree = paired["haiku_verdict"] == paired["gpt_verdict"]
    pairs = list(zip(paired["haiku_verdict"], paired["gpt_verdict"]))
    own = paired["provider_model"] == own_family_model
    table = [[int(agree[own].sum()), int((~agree[own]).sum())],
             [int(agree[~own].sum()), int((~agree[~own]).sum())]]
    return {
        "n": len(paired),
        "agreement": agree.mean() * 100,
        "kappa": cohen_kappa(pairs, ["yes", "dismissed", "no"]),
        "by_haiku_verdict": agree.groupby(paired["haiku_verdict"]).mean() * 100,
        "by_model": agree.groupby(paired["provider_model"]).mean() * 100,
        "own_family_agreement": agree[own].mean() * 100,
        "other_models_agreement": agree[~own].mean() * 100,
        "fisher_p": fisher_exact(table)[1],
    }
