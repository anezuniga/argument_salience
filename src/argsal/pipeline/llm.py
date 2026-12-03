"""Provider clients, one call function, and a resumable parallel runner.

A sampling parameter is sent only when its configured value is not null, so config.yaml
states exactly what each model received.
"""
from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

API_KEYS = {"openai": "OPENAI_API_KEY", "xai": "XAI_API_KEY", "google": "GOOGLE_API_KEY",
            "together": "TOGETHER_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}

SCHEMAS = {
    "kp_matching": {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "spans": {"oneOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
            "verdict": {"type": "string", "enum": ["yes", "no", "dismissed"]},
        },
        "required": ["reasoning", "spans", "verdict"],
    },
    "sentence_backbone": {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "labels": {"type": "array", "items": {
                "type": "object",
                "properties": {"sent_id": {"type": "integer"},
                               "backbone": {"type": "string", "enum": ["argument", "editorial", "structural"]}},
                "required": ["sent_id", "backbone"]}},
        },
        "required": ["reasoning", "labels"],
    },
    "token_roles": {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "arguments": {"type": "array", "items": {
                "type": "object",
                "properties": {"key_point_id": {"type": "string"}, "distinct": {"type": "array", "items": {"type": "string"}}},
                "required": ["key_point_id", "distinct"]}},
            "shared": {"type": "array", "items": {
                "type": "object",
                "properties": {"tokens": {"type": "array", "items": {"type": "string"}},
                               "owners": {"type": "array", "items": {"type": "string"}}},
                "required": ["tokens", "owners"]}},
            "off_taxonomy": {"type": "array", "items": {"type": "string"}},
            "hedges": {"type": "array", "items": {"type": "string"}},
            "markers": {"type": "array", "items": {
                "type": "object",
                "properties": {"tokens": {"type": "array", "items": {"type": "string"}},
                               "direction": {"type": "string", "enum": ["up", "down"]}},
                "required": ["tokens", "direction"]}},
            "other": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["reasoning", "arguments", "shared", "off_taxonomy", "hedges", "markers", "other"],
    },
    "classify_topics": {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "economic": {"type": "string", "enum": ["support_left", "support_right", "none"]},
            "social": {"type": "string", "enum": ["support_libertarian", "support_authoritarian", "none"]},
        },
        "required": ["reasoning", "economic", "social"],
    },
}


def validate_kp_matching(payload: dict) -> None:
    """spans must be null/empty exactly when the verdict is 'no'. Raises so the call is retried."""
    verdict, spans = payload.get("verdict"), payload.get("spans")
    if verdict not in ("yes", "no", "dismissed"):
        raise ValueError(f"verdict not in enum: {verdict!r}")
    if verdict == "no":
        if spans:
            raise ValueError("verdict 'no' with non-empty spans")
    elif not spans or not all(isinstance(s, str) and s.strip() for s in spans):
        raise ValueError(f"verdict {verdict!r} needs non-empty spans")


VALIDATORS = {"kp_matching": validate_kp_matching}


def make_client(provider: str):
    key = os.getenv(API_KEYS[provider])
    if not key:
        raise RuntimeError(f"{API_KEYS[provider]} is not set (see .env.example)")
    if provider in ("openai", "xai"):
        from openai import OpenAI
        return OpenAI(api_key=key, base_url="https://api.x.ai/v1" if provider == "xai" else None)
    if provider == "google":
        from google import genai
        return genai.Client(api_key=key)
    if provider == "together":
        from together import Together
        return Together(api_key=key)
    if provider == "anthropic":
        from anthropic import Anthropic
        return Anthropic(api_key=key)
    raise ValueError(provider)


def _sampling(temperature, top_p, max_tokens, max_name="max_tokens") -> dict:
    kw = {"temperature": temperature, "top_p": top_p, max_name: max_tokens}
    return {k: v for k, v in kw.items() if v is not None}


def call(provider: str, client, model_id: str, prompt: str, *, temperature=None, top_p=None,
         max_tokens=None, schema: str | None = None) -> str:
    """One request. With `schema` (Anthropic only), the answer is forced through a tool and
    returned as a JSON string; otherwise the raw text is returned."""
    messages = [{"role": "user", "content": prompt}]
    if provider in ("openai", "xai"):
        r = client.chat.completions.create(model=model_id, messages=messages, **_sampling(temperature, top_p, max_tokens))
        return r.choices[0].message.content or ""
    if provider == "together":
        stream = client.chat.completions.create(model=model_id, messages=messages, stream=True,
                                                **_sampling(temperature, top_p, max_tokens))
        return "".join(c.choices[0].delta.content for c in stream if c.choices and c.choices[0].delta.content)
    if provider == "google":
        kw = _sampling(temperature, top_p, max_tokens, "max_output_tokens")
        if kw:
            from google.genai import types
            r = client.models.generate_content(model=model_id, contents=prompt, config=types.GenerateContentConfig(**kw))
        else:
            r = client.models.generate_content(model=model_id, contents=prompt)
        return getattr(r, "text", "") or ""
    if provider == "anthropic":
        kw = _sampling(temperature, top_p, None)
        if schema is None:
            msg = client.messages.create(model=model_id, max_tokens=max_tokens or 4096, messages=messages, **kw)
            return msg.content[0].text or ""
        tool = {"name": "output_json", "description": "Output the result as JSON", "input_schema": SCHEMAS[schema]}
        msg = client.messages.create(model=model_id, max_tokens=max_tokens or 4096, messages=messages, tools=[tool],
                                     tool_choice={"type": "tool", "name": "output_json"}, **kw)
        if msg.stop_reason == "max_tokens":
            raise ValueError("output truncated at max_tokens")
        payload = next((b.input for b in msg.content if getattr(b, "type", None) == "tool_use"), None)
        if payload is None:
            raise ValueError("no tool_use block in response")
        if schema in VALIDATORS:
            VALIDATORS[schema](payload)
        return json.dumps(payload, ensure_ascii=False)
    raise ValueError(provider)


def with_retries(fn: Callable[[], str], retries: int, min_s: float, max_s: float) -> str:
    for attempt in range(retries):
        try:
            return fn()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(min(max_s, min_s * 2 ** attempt) * (0.7 + 0.6 * random.random()))
    raise RuntimeError("unreachable")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_jobs(jobs: list[dict], out_path: Path, worker: Callable[[dict], str], *, max_workers: int,
             retries: int, min_backoff_s: float, max_backoff_s: float, desc: str) -> tuple[int, int]:
    """Run jobs (each with a unique 'job_id') in parallel, appending one JSON line per job.

    Jobs whose id already has a successful line in out_path are skipped, so an interrupted
    or partly failed run can be resumed by running the same command again.
    """
    done = {r["job_id"] for r in read_jsonl(out_path) if not r.get("error")}
    todo = [j for j in jobs if j["job_id"] not in done]
    print(f"{desc}: {len(jobs) - len(todo)} already done, {len(todo)} to run", file=sys.stderr)
    if not todo:
        return 0, 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    n_ok = n_err = 0

    def one(job: dict) -> dict:
        rec = {**job, "timestamp_unix": int(time.time()), "error": None}
        try:
            rec["output"] = with_retries(lambda: worker(job), retries, min_backoff_s, max_backoff_s)
        except Exception as e:  # recorded and retried on the next run
            rec["output"], rec["error"] = None, f"{type(e).__name__}: {e}"
        return rec

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(one, j) for j in todo]), 1):
            rec = fut.result()
            n_err += bool(rec["error"])
            n_ok += not rec["error"]
            with lock, open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 200 == 0 or i == len(todo):
                print(f"  {desc}: {i}/{len(todo)} ({n_err} failed)", file=sys.stderr)
    return n_ok, n_err


def latest_success(path: Path) -> dict[str, dict]:
    """job_id -> last successful record."""
    out = {}
    for r in read_jsonl(path):
        if not r.get("error"):
            out[r["job_id"]] = r
    return out
