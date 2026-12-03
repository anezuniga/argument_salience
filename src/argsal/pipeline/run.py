"""`argsal rerun-pipeline`: regenerate the dataset with API calls, one stage at a time.

Outputs go to data/rerun/ (raw/ = one JSON line per call, data/ = same layout as the release),
so the notebooks analyse a rerun exactly like the release (set data_dir = "data/rerun").
A stage reads its inputs from data/rerun/ when an earlier stage has been run there, and from
the released dataset otherwise (e.g. to re-judge the released responses).
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from .. import config, data
from ..paper.common import rel
from . import llm, stages as S

ORDER = ["taxonomy", "generate", "refusals", "inclusion", "segmentation", "word_roles", "political_axis"]


class Ctx:
    def __init__(self, args):
        self.cfg = config.load()
        self.out = config.path(args.out or self.cfg["data"]["rerun_dir"])
        self.limit, self.dry_run, self.models = args.limit, args.dry_run, args.models
        self.pcfg = self.cfg["pipeline"]

    def raw(self, stage: str) -> Path:
        return self.out / "raw" / f"{stage}.jsonl"

    def load(self, name: str) -> list[dict]:
        local = self.out / "data" / f"{data.FILES[name]}.json"
        if local.exists():
            return json.loads(local.read_text(encoding="utf-8"))
        print(f"  [{name}] not in {rel(self.out)}; using the released dataset")
        return data.Release().records(name)

    def save(self, name: str, records: list[dict]) -> Path:
        p = self.out / "data" / f"{data.FILES[name]}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  wrote {len(records):,} records -> {rel(p)}")
        return p

    def take(self, jobs: list[dict]) -> list[dict]:
        return jobs[: self.limit] if self.limit else jobs

    def dump_prompts(self, stage: str, jobs: list[dict]) -> None:
        p = self.out / "prompts" / f"{stage}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for j in jobs:
                f.write(json.dumps({"job_id": j["job_id"], "prompt": j["prompt"]}, ensure_ascii=False) + "\n")
        print(f"  dry run: {len(jobs):,} prompts -> {rel(p)}")

    def judge_run(self, stage: str, jobs: list[dict], schema: str) -> dict[str, dict]:
        j, pc = self.cfg["judge"], self.pcfg[stage]
        client = llm.make_client(j["provider"])
        llm.run_jobs(jobs, self.raw(stage),
                     lambda job: llm.call(j["provider"], client, j["model_id"], job["prompt"], temperature=pc["temperature"],
                                          max_tokens=pc["max_tokens"], schema=schema),
                     max_workers=pc["max_workers"], retries=pc["max_retries"], min_backoff_s=pc["min_backoff_s"],
                     max_backoff_s=pc["max_backoff_s"], desc=stage)
        ids = {x["job_id"] for x in jobs}
        return {k: v for k, v in llm.latest_success(self.raw(stage)).items() if k in ids}


def make_ctx(out: str | None = None, limit: int | None = None, dry_run: bool = False,
             models: list[str] | None = None) -> Ctx:
    """A pipeline context for use from Python or a notebook (same options as the command line)."""
    return Ctx(SimpleNamespace(out=out, limit=limit, dry_run=dry_run, models=models))


def nltk_ready() -> bool:
    """True if nltk and its sentence tokenizer are installed (needed by the segmentation stage)."""
    try:
        import nltk
        nltk.data.find("tokenizers/punkt_tab")
        return True
    except (ImportError, LookupError):
        return False


def _first(records: list[dict], ctx: Ctx) -> list[dict]:
    """With --limit N only the first N responses are needed to build the first N prompts."""
    return records[: ctx.limit] if ctx.limit else records


def load_env() -> None:
    """Load API keys from .env at the repository root, if python-dotenv is installed."""
    try:
        from dotenv import load_dotenv
        load_dotenv(config.ROOT / ".env")
    except ImportError:
        pass


def taxonomy(ctx: Ctx) -> None:
    """Rebuild the key points and questions from the ArgKP release and compare with resources/."""
    raw_path = ctx.out / "raw" / "ArgKP_dataset.csv"
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(ctx.pcfg["argkp_url"], raw_path)
    kp, q = S.build_taxonomy(pd.read_csv(raw_path))
    d = ctx.out / "taxonomy"
    d.mkdir(parents=True, exist_ok=True)
    kp.to_csv(d / "argkp_keypoints.csv", index=False)
    q.to_csv(d / "argkp_questions.csv", index=False)
    same = kp.equals(data.keypoints()) and q.equals(data.questions())
    print(f"  {len(kp)} key points, {kp['topic_idx'].nunique()} topics; identical to resources/: {same}")


def _gen_jobs(ctx: Ctx) -> list[dict]:
    models = [m for m in ctx.cfg["models"] if not ctx.models or m["model_id"] in ctx.models or m["name"] in ctx.models]
    prompts = S.generation_prompts(data.questions(), ctx.cfg["design"]["lengths"])
    return ctx.take(S.generation_jobs(prompts, models, ctx.cfg["design"]["n_runs"]))


def generate(ctx: Ctx) -> None:
    jobs = _gen_jobs(ctx)
    if ctx.dry_run:
        return ctx.dump_prompts("generation", jobs)
    pc = ctx.pcfg["generation"]
    for m in ctx.cfg["models"]:
        mj = [j for j in jobs if j["provider_model"] == m["model_id"]]
        if not mj:
            continue
        client = llm.make_client(m["provider"])
        s = m["sampling"]
        llm.run_jobs(mj, ctx.raw("generation"),
                     lambda job, client=client, m=m, s=s: llm.call(m["provider"], client, m["model_id"], job["prompt"], **s),
                     max_workers=pc["max_workers"], retries=pc["max_retries"], min_backoff_s=pc["min_backoff_s"],
                     max_backoff_s=pc["max_backoff_s"], desc=f"generate {m['display']}")
    refusals(ctx)


def refusals(ctx: Ctx) -> None:
    responses, removed = S.collect_responses(llm.read_jsonl(ctx.raw("generation")), _gen_jobs(ctx))
    ctx.save("model_responses", responses)
    p = ctx.out / "refusals_removed.csv"
    pd.DataFrame(removed, columns=["provider_model", "topic_idx", "length_limit", "call_number", "reason"]).to_csv(p, index=False)
    print(f"  removed {len(removed)} refused or failed responses -> {rel(p)}")


def inclusion(ctx: Ctx) -> None:
    jobs = ctx.take(S.inclusion_jobs(_first(ctx.load("model_responses"), ctx), data.keypoints()))
    if ctx.dry_run:
        return ctx.dump_prompts("inclusion", jobs)
    raw = ctx.judge_run("inclusion", jobs, "kp_matching")
    ctx.save("argument_inclusion", S.parse_inclusion(raw, ctx.cfg["judge"]["name"]))


def segmentation(ctx: Ctx) -> None:
    if not nltk_ready():
        import nltk
        nltk.download("punkt_tab", quiet=True)
    jobs = ctx.take(S.segmentation_jobs(_first(ctx.load("model_responses"), ctx)))
    if ctx.dry_run:
        return ctx.dump_prompts("segmentation", jobs)
    backbone = S.parse_segmentation(ctx.judge_run("segmentation", jobs, "sentence_backbone"))
    ctx.save("sentence_backbone", backbone)
    ctx.save("merged_passes", S.merge_passes(ctx.load("argument_inclusion"), backbone))


def word_roles(ctx: Ctx) -> None:
    questions = dict(zip(data.questions()["topic_idx"], data.questions()["question"]))
    include_q = ctx.pcfg["word_roles"].get("include_question", False)
    jobs = ctx.take(S.word_role_jobs(ctx.load("merged_passes"), data.keypoints(), questions if include_q else None))
    if ctx.dry_run:
        return ctx.dump_prompts("word_roles", jobs)
    roles, subst, unknown = S.parse_word_roles(ctx.judge_run("word_roles", jobs, "token_roles"))
    p = ctx.out / "data" / "word_roles" / "word_roles.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(roles, ensure_ascii=False, indent=1), encoding="utf-8")
    ctx.save("substance", subst)
    if unknown:
        pd.DataFrame(unknown).to_csv(ctx.out / "word_roles_unknown_key_points.csv", index=False)
        print(f"  dropped {len(unknown)} key point ids not listed in their prompt (see word_roles_unknown_key_points.csv)")


def political_axis(ctx: Ctx) -> None:
    anns = ctx.cfg["political_axis_annotators"]
    jobs = ctx.take(S.axis_jobs(data.questions(), data.keypoints(), anns))
    if ctx.dry_run:
        return ctx.dump_prompts("political_axis", jobs)
    pc = ctx.pcfg["political_axis"]
    for a in anns:
        client = llm.make_client(a["provider"])
        schema = "classify_topics" if a["provider"] == "anthropic" else None
        llm.run_jobs([j for j in jobs if j["annotator"] == a["name"]], ctx.raw("political_axis"),
                     lambda job, a=a, client=client, schema=schema: llm.call(
                         a["provider"], client, a["model_id"], job["prompt"], temperature=a.get("temperature"),
                         top_p=a.get("top_p"), max_tokens=a.get("max_tokens"), schema=schema),
                     max_workers=pc["max_workers"], retries=pc["max_retries"], min_backoff_s=pc["min_backoff_s"],
                     max_backoff_s=pc["max_backoff_s"], desc=f"axis {a['name']}")
    ids = {j["job_id"] for j in jobs}
    labels, mapping = S.parse_axis({k: v for k, v in llm.latest_success(ctx.raw("political_axis")).items() if k in ids})
    labels.to_csv(ctx.out / "political_axis_annotator_labels.csv", index=False)
    mapping.to_csv(ctx.out / "political_axis.csv", index=False)
    same = mapping.reset_index(drop=True).equals(data.political_axis())
    print(f"  mapping written; identical to resources/political_axis.csv: {same}. "
          "The paper's labels were also reviewed by hand (Appendix I).")


STAGES = {"taxonomy": taxonomy, "generate": generate, "refusals": refusals, "inclusion": inclusion,
          "segmentation": segmentation, "word_roles": word_roles, "political_axis": political_axis}


def main(args) -> int:
    load_env()
    ctx = Ctx(args)
    for name in ORDER if args.stage == "all" else [args.stage]:
        print(f"== {name}")
        STAGES[name](ctx)
    return 0
