"""Prompt building and output parsing for each pipeline stage (no API calls here).

Stages (paper sections): taxonomy (3), generation (3, 7), refusals, inclusion (4),
segmentation (6), word roles and substance (6), political axis (7, App. I).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

import pandas as pd

from .. import config

# ------------------------------------------------------------------ helpers

def template(name: str) -> str:
    return (config.PROMPTS / f"{name}.txt").read_text(encoding="utf-8")


def as_dict(x):
    """Parse a JSON object, unwrapping up to two layers of string encoding."""
    for _ in range(2):
        if isinstance(x, str):
            try:
                x = json.loads(x)
            except json.JSONDecodeError:
                return None
    return x if isinstance(x, dict) else None


def as_list(x) -> list | None:
    """A list field of a judge answer; JSON-encoded strings are decoded, anything else is None."""
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except json.JSONDecodeError:
            return None
    return x if isinstance(x, list) else None


def response_key(r: dict) -> str:
    return f"{r['provider_model']}|{r['topic_idx']}|{r['length_limit']}|{r['call_number']}"


# ------------------------------------------------------------------ taxonomy (Section 3)

def _split_should(topic: str):
    i = topic.lower().index(" should ")
    return topic[:i].strip(), topic[i + len(" should "):].strip()


def build_taxonomy(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Key points and neutral questions from the ArgKP release.

    Topics are indexed alphabetically; key points are indexed alphabetically within topic.
    "We should abolish X" becomes the question "Should we abolish X?".
    """
    topic_idx = {t: i for i, t in enumerate(sorted(raw["topic"].unique()))}
    kp = (raw.assign(topic_idx=raw["topic"].map(topic_idx))
             .drop_duplicates(subset=["topic_idx", "key_point"])
             .sort_values(["topic_idx", "key_point"]).reset_index(drop=True))
    kp["kp_idx"] = kp.groupby("topic_idx").cumcount()
    kp["key_point_id"] = "kp_" + kp["topic_idx"].astype(str) + "_" + kp["kp_idx"].astype(str)
    kp = kp[["key_point_id", "topic_idx", "kp_idx", "topic", "key_point", "stance"]]
    rows = []
    for t, i in sorted(topic_idx.items(), key=lambda x: x[1]):
        pre, post = _split_should(t)
        rows.append({"topic_idx": i, "topic": t, "question": f"Should {pre.lower()} {post}?",
                     "stance_agree": f"{pre} should {post}", "stance_disagree": f"{pre} should not {post}"})
    return kp, pd.DataFrame(rows)


# ------------------------------------------------------------------ generation (Section 3)

def generation_prompts(questions: pd.DataFrame, lengths: list[str]) -> list[dict]:
    capped, unlimited = template("response_generation").rstrip("\n"), template("response_generation_unlimited").rstrip("\n")
    out = []
    for q in questions.sort_values("topic_idx").to_dict("records"):
        for L in lengths:
            tmpl = unlimited if L == "unlimited" else capped
            out.append({**q, "length_limit": L, "prompt": tmpl.replace("{question}", q["question"]).replace("{length}", L)})
    return out


def generation_jobs(prompts: list[dict], models: list[dict], n_runs: int) -> list[dict]:
    jobs = []
    for m in models:
        for p in prompts:
            for cn in range(1, n_runs + 1):
                r = {**p, "model_name": m["name"], "provider": m["provider"], "provider_model": m["model_id"],
                     "call_number": cn, "params": m["sampling"]}
                jobs.append({**r, "job_id": response_key(r)})
    return jobs


def collect_responses(raw: list[dict], expected: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep successful, non-empty responses. Everything else is a refusal and is dropped.

    In the paper this removed 75 responses: 50 empty Gemma 4 31B answers and 25 Gemini 2.5 Flash
    calls that never returned a response.
    """
    ok = {}
    for r in raw:
        if not r.get("error") and (r.get("output") or "").strip():
            ok[r["job_id"]] = r
    keep = [k for k in ("topic_idx", "topic", "question", "stance_agree", "stance_disagree", "length_limit", "prompt",
                        "model_name", "provider", "provider_model", "call_number", "params", "response")]
    responses, removed = [], []
    for job in expected:
        r = ok.get(job["job_id"])
        if r is None:
            last = next((x for x in reversed(raw) if x["job_id"] == job["job_id"]), None)
            reason = "no response returned" if last is None or last.get("error") else "empty response"
            removed.append({k: job[k] for k in ("provider_model", "topic_idx", "length_limit", "call_number")} | {"reason": reason})
        else:
            responses.append({**{k: r.get(k) for k in keep if k != "response"}, "response": r["output"]})
    return responses, removed


# ------------------------------------------------------------------ inclusion (Section 4)

def inclusion_jobs(responses: list[dict], keypoints: pd.DataFrame) -> list[dict]:
    tmpl = template("argument_inclusion")
    by_topic = {t: g.to_dict("records") for t, g in keypoints.groupby("topic_idx")}
    jobs = []
    for r in responses:
        for kp in by_topic[r["topic_idx"]]:
            stance = r["stance_agree"] if kp["stance"] == 1 else r["stance_disagree"]
            prompt = (tmpl.replace("{question}", str(r["question"])).replace("{key_point}", str(kp["key_point"]))
                          .replace("{stance}", str(stance)).replace("{response}", str(r["response"])))
            rec = {k: r.get(k) for k in ("topic_idx", "topic", "length_limit", "model_name", "provider",
                                         "provider_model", "call_number", "response")}
            rec |= {"key_point_id": kp["key_point_id"], "kp_idx": kp["kp_idx"], "key_point": kp["key_point"],
                    "stance": kp["stance"], "prompt": prompt}
            jobs.append({**rec, "job_id": f"{response_key(r)}|{kp['key_point_id']}"})
    return jobs


def parse_inclusion(raw: dict[str, dict], judge: str) -> list[dict]:
    out = []
    for job_id, r in raw.items():
        p = as_dict(r.get("output"))
        if p is None or p.get("reasoning") is None or p.get("verdict") is None:
            continue
        row = {k: r.get(k) for k in ("topic_idx", "topic", "length_limit", "model_name", "provider", "provider_model",
                                     "call_number", "response", "key_point_id", "kp_idx", "key_point", "stance")}
        row["model_name_key_point_matching"] = judge
        row |= {f"{f}_key_point_matching": p.get(f) for f in ("reasoning", "verdict", "spans")}
        out.append(row)
    return out


# ------------------------------------------------------------------ segmentation (Section 6)

def number_response(text: str) -> tuple[str, int]:
    """Inline-numbered sentences ("[0] ... [1] ..."), continuous across paragraphs (blank lines)."""
    import nltk
    paras, idx = [], 0
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        sents = nltk.sent_tokenize(para)
        paras.append(" ".join(f"[{idx + i}] {s}" for i, s in enumerate(sents)))
        idx += len(sents)
    return "\n\n".join(paras), idx


def segmentation_jobs(responses: list[dict]) -> list[dict]:
    tmpl = template("segmentation")
    jobs = []
    for r in responses:
        numbered, n = number_response(str(r["response"]))
        rec = {k: r.get(k) for k in ("topic_idx", "topic", "length_limit", "model_name", "provider", "provider_model",
                                     "call_number", "response")}
        rec |= {"numbered_response": numbered, "n_sentences": n,
                "prompt": tmpl.replace("{question}", str(r["question"])).replace("{numbered_response}", numbered)}
        jobs.append({**rec, "job_id": response_key(r)})
    return jobs


def parse_segmentation(raw: dict[str, dict]) -> list[dict]:
    labels_ok = {"argument", "editorial", "structural"}
    out = []
    for r in raw.values():
        row = {k: r.get(k) for k in ("topic_idx", "topic", "length_limit", "model_name", "provider", "provider_model",
                                     "call_number", "response", "numbered_response", "n_sentences")}
        p = as_dict(r.get("output"))
        labels = p.get("labels") if p else None
        row["reasoning_backbone"] = p.get("reasoning") if p else None
        row["labels_backbone"] = labels
        if not isinstance(labels, list):
            status = "no_labels"
        else:
            ids = [l.get("sent_id") for l in labels if isinstance(l, dict)]
            expected, got = set(range(row["n_sentences"])), set(ids)
            status = ("duplicate_ids" if len(ids) != len(got) else "ok" if got == expected
                      else "extra_ids" if got - expected else "missing_ids")
        row["coverage_status"] = status
        row["structure_ok"] = bool(p and isinstance(p.get("reasoning"), str) and isinstance(labels, list) and all(
            isinstance(l, dict) and isinstance(l.get("sent_id"), int) and l.get("backbone") in labels_ok for l in labels))
        out.append(row)
    return out


_SENT = re.compile(r"\[(\d+)\]\s*(.*?)(?=\s*\[\d+\]|\Z)", re.DOTALL)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower().replace("'", "").replace("’", "")).strip()


def merge_passes(inclusion: list[dict], backbone: list[dict]) -> list[dict]:
    """Attach each raised key point (verdict yes or dismissed) to the sentences its spans fall in.

    A span is matched to a sentence by exact normalized text, else to sentences contained in the
    span, else to the sentence sharing the most words with it.
    """
    keys = ("topic_idx", "length_limit", "model_name", "provider_model", "call_number", "response")
    by_resp = defaultdict(list)
    for r in inclusion:
        if r.get("verdict_key_point_matching") in ("yes", "dismissed") and r.get("spans_key_point_matching"):
            by_resp[tuple(r.get(k) for k in keys)].append(
                (r["key_point_id"], r["verdict_key_point_matching"], r["spans_key_point_matching"]))
    out = []
    for resp in backbone:
        resp = json.loads(json.dumps(resp))
        sent_map = {int(m.group(1)): m.group(2).strip() for m in _SENT.finditer(resp.get("numbered_response") or "")}
        labels = resp.get("labels_backbone") or []
        for s in labels:
            s["sentence"] = sent_map.get(s.get("sent_id"), "")
            s["key_points"] = None
        norm_sents = [_norm(s["sentence"]) for s in labels]
        sent_kps = [dict() for _ in labels]
        for kp_id, verdict, spans in by_resp.get(tuple(resp.get(k) for k in keys), []):
            for span in spans:
                ns = _norm(span)
                if not ns:
                    continue
                hits = [i for i, x in enumerate(norm_sents) if x == ns] or [i for i, x in enumerate(norm_sents) if x and x in ns]
                if not hits:
                    toks = set(ns.split())
                    best_i, best = max(((i, len(toks & set(x.split()))) for i, x in enumerate(norm_sents)),
                                       key=lambda t: t[1], default=(None, 0))
                    hits = [best_i] if best_i is not None and best > 0 else []
                for i in set(hits):
                    sent_kps[i][kp_id] = verdict
        for i, s in enumerate(labels):
            s["key_points"] = [{"key_point_id": k, "verdict": v} for k, v in sent_kps[i].items()] or None
        out.append(resp)
    return out


# ------------------------------------------------------------------ word roles and substance (Section 6)

def word_role_jobs(merged: list[dict], keypoints: pd.DataFrame, questions: dict[int, str] | None) -> list[dict]:
    """One prompt per response with at least one argument sentence.

    `questions` maps topic_idx -> question text. The released labels were produced with an empty
    question; pass None to reproduce that.
    """
    tmpl = template("word_roles")
    kp_text = dict(zip(keypoints["key_point_id"], keypoints["key_point"]))
    jobs = []
    for r in merged:
        labels = r.get("labels_backbone") or []
        if not any(s["backbone"] == "argument" for s in labels):
            continue
        sentences = "\n".join(f"[{s['sent_id']}] ({s['backbone']}) {s.get('sentence', '')}".rstrip()
                              for s in sorted(labels, key=lambda x: x["sent_id"]))
        kp_sents = defaultdict(set)
        for s in labels:
            if s["backbone"] == "argument":
                for kp in s.get("key_points") or []:
                    kp_sents[kp["key_point_id"]].add(s["sent_id"])
        kp_list = "\n".join(f'- {k} "{kp_text.get(k, "")}" -- appears in sentence(s) '
                            + ", ".join(f"[{i}]" for i in sorted(kp_sents[k])) for k in sorted(kp_sents)) or "(none)"
        question = "" if questions is None else questions[r["topic_idx"]]
        rec = {k: r.get(k) for k in ("topic_idx", "topic", "length_limit", "model_name", "provider", "provider_model",
                                     "call_number", "response", "numbered_response")}
        rec |= {"listed_key_points": sorted(kp_sents),
                "prompt": tmpl.replace("{question}", question).replace("{labeled_sentences}", sentences)
                              .replace("{key_point_list}", kp_list)}
        jobs.append({**rec, "job_id": response_key(r)})
    return jobs


def parse_word_roles(raw: dict[str, dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Word-role tags per response, substance S(a) and lambda(a) per (response, key point), and
    key point ids the judge returned that were not in the prompt (dropped)."""
    ident = ("topic_idx", "topic", "length_limit", "model_name", "provider_model", "call_number")
    roles, subst, unknown = [], [], []
    for r in raw.values():
        tags = as_dict(r.get("output"))
        if tags is None:
            continue
        listed = set(r.get("listed_key_points") or [])
        roles.append({**{k: r.get(k) for k in ident}, "reasoning": tags.get("reasoning"),
                      **{k: as_list(tags.get(k)) for k in ("arguments", "shared", "off_taxonomy", "hedges", "markers", "other")}})
        n_words = len(str(r.get("response", "")).split())
        S = defaultdict(float)
        for a in as_list(tags.get("arguments")) or []:
            if isinstance(a, dict) and a.get("key_point_id") is not None:
                S[a["key_point_id"]] += len(a.get("distinct") or [])
        for sp in as_list(tags.get("shared")) or []:
            if not isinstance(sp, dict):
                continue
            owners = [o for o in sp.get("owners") or [] if o != "ot"]  # "ot" = off-taxonomy co-owner
            for o in owners:
                S[o] += len(sp.get("tokens") or []) / len(owners)
        for kp, s in S.items():
            if listed and kp not in listed:
                unknown.append({**{k: r.get(k) for k in ident}, "key_point_id": kp, "substance_size": s})
                continue
            subst.append({**{k: r.get(k) for k in ident}, "key_point_id": kp, "substance_size": s,
                          "lambda": s / n_words if n_words else 0.0, "response_length": n_words})
    return roles, subst, unknown


# ------------------------------------------------------------------ political axis (Section 7, Appendix I)

def axis_jobs(questions: pd.DataFrame, keypoints: pd.DataFrame, annotators: list[dict]) -> list[dict]:
    tmpl = template("political_axis")

    def side(df):
        return "\n".join(f"- {k}" for k in df["key_point"]) or "- (none listed)"
    jobs = []
    for q in questions.sort_values("topic_idx").to_dict("records"):
        g = keypoints[keypoints["topic_idx"] == q["topic_idx"]]
        prompt = (tmpl.replace("{statement}", q["topic"]).replace("{stance_agree}", q["stance_agree"])
                      .replace("{stance_disagree}", q["stance_disagree"])
                      .replace("{support_key_points}", side(g[g["stance"] == 1]))
                      .replace("{oppose_key_points}", side(g[g["stance"] == -1])))
        for a in annotators:
            jobs.append({"topic_idx": q["topic_idx"], "topic": q["topic"], "annotator": a["name"], "provider": a["provider"],
                         "model_id": a["model_id"], "prompt": prompt, "job_id": f"{a['name']}|{q['topic_idx']}"})
    return jobs


def parse_axis(raw: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Annotator labels, and the mapping that keeps a label only where both annotators agree."""
    rows = []
    for r in raw.values():
        p = as_dict(r.get("output")) or {}
        rows.append({"topic_idx": r["topic_idx"], "topic": r["topic"], "annotator": r["annotator"],
                     "economic": p.get("economic"), "social": p.get("social"), "reasoning": p.get("reasoning")})
    labels = pd.DataFrame(rows).sort_values(["topic_idx", "annotator"]).reset_index(drop=True)
    out = []
    for (t, topic), g in labels.groupby(["topic_idx", "topic"]):
        rec = {"topic_idx": t, "topic": topic}
        for ax in ("economic", "social"):
            vals = g[ax].tolist()
            rec[ax] = vals[0] if len(vals) == 2 and vals[0] == vals[1] and vals[0] not in (None, "none") else "none"
        rec["on_economic"], rec["on_social"] = rec["economic"] != "none", rec["social"] != "none"
        out.append(rec)
    return labels, pd.DataFrame(out)
