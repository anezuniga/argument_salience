"""Command line: argsal {download, rerun-pipeline}."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="argsal", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download the released dataset (pinned revision) to data/hf")
    d.add_argument("--dest", type=Path)

    rp =sub.add_parser("rerun-pipeline", help="regenerate the data with LLM API calls (needs API keys)")
    rp.add_argument("--stage", required=True,
                    choices=["taxonomy", "generate", "refusals", "inclusion", "segmentation", "word_roles",
                             "political_axis", "all"])
    rp.add_argument("--out", type=Path, help="pipeline directory (default: data/rerun)")
    rp.add_argument("--limit", type=int, help="only the first N prompts per stage (smoke test)")
    rp.add_argument("--models", nargs="+", help="restrict generation to these model ids")
    rp.add_argument("--dry-run", action="store_true", help="build and save prompts, make no API calls")

    a = p.parse_args(argv)
    if a.cmd == "download":
        from . import data
        print(f"Downloaded to {data.download(a.dest)}")
        return 0
    if a.cmd == "rerun-pipeline":
        from .pipeline import run as pipeline_run
        return pipeline_run.main(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
