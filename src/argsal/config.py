"""Load config.yaml and expose the model registry."""
from __future__ import annotations

import functools
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"
RESOURCES = ROOT / "resources"
PROMPTS = ROOT / "prompts"


@functools.lru_cache(maxsize=None)
def load() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(rel: str | Path) -> Path:
    """Resolve a config path relative to the repository root."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def models() -> list[dict]:
    return load()["models"]


def model_order() -> list[str]:
    """provider_model ids in paper order."""
    return [m["model_id"] for m in models()]


def display(model_id: str) -> str:
    for m in models():
        if m["model_id"] == model_id:
            return m["display"]
    return model_id.split("/")[-1]


def colors() -> dict[str, str]:
    return {m["model_id"]: m["color"] for m in models()}


def markers() -> dict[str, str]:
    return {m["model_id"]: m["marker"] for m in models()}
