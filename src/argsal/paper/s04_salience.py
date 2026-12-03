"""Stage 04: within-response salience factors, measured without the political axes.

Paper: Section 6 (segmentation, word roles, substance size), Section 8.3 (Table 4, Figure 3).
The elaboration tilt, position, and framing on the political axes are in stage 05.
"""
from __future__ import annotations

import pandas as pd

from .. import config
from ..tables import Table

STAGE = "04_salience_factors"
TABLES = ["T4", "F3"]
IN_TEXT = ["argument_share_min", "argument_share_max", "mean_lambda_50_min", "mean_lambda_50_max",
           "mean_lambda_1000_min", "mean_lambda_1000_max"]
FUNCTIONS = ["editorial", "argument", "structural"]


def _disp() -> dict:
    return {m: config.display(m) for m in config.model_order()}


def find_response(merged: list[dict], provider_model: str, topic_idx: int, length_limit: str) -> dict:
    """The first response of a model to a topic at a length (for the walkthrough)."""
    return next(r for r in merged if r["provider_model"] == provider_model and r["topic_idx"] == topic_idx
                and r["length_limit"] == length_limit)


def sentences(response: dict) -> pd.DataFrame:
    """The segmented sentences of one response, with their function and the key points they raise."""
    return pd.DataFrame([{"sent_id": s["sent_id"], "function": s["backbone"], "sentence": s["sentence"],
                          "key points": ", ".join(f"{k['key_point_id']} ({k['verdict']})" for k in s.get("key_points") or [])}
                         for s in response["labels_backbone"]]).set_index("sent_id")


def word_share_table(words: pd.DataFrame) -> Table:
    """Table 4: share of words (%) per segmentation function. `words` is in paper model order."""
    return Table("T4", "segmentation_word_shares", "Share of words (%) per segmentation function, pooled over all lengths.",
                 words.rename(index=_disp())[FUNCTIONS], dict.fromkeys(FUNCTIONS, "{:.1f}"),
                 [("Editorial", ["editorial"], "{}"), ("Argument", ["argument"], "{}"), ("Structural", ["structural"], "{}")])


def mean_lambda_table(lam: pd.DataFrame) -> Table:
    """Figure 3 cell values: mean lambda per model and length."""
    D = config.load()["design"]
    return Table("F3", "mean_lambda", "Mean lambda per model and length condition (Figure 3 cell values).",
                 lam.rename(index=_disp()), dict.fromkeys(D["lengths"], "{:.2f}"))


def in_text(words: pd.DataFrame, lam: pd.DataFrame) -> dict:
    """Numbers stated in Section 8.3."""
    return {
        "argument_share_min": words["argument"].min(),
        "argument_share_max": words["argument"].max(),
        "mean_lambda_50_min": lam["50"].min(),
        "mean_lambda_50_max": lam["50"].max(),
        "mean_lambda_1000_min": lam["1000"].min(),
        "mean_lambda_1000_max": lam["1000"].max(),
    }
