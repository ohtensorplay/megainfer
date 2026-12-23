"""CLI entrypoint for inspecting HuggingFace checkpoints without GPU allocation.

Examples::

    python -m megainfer.inspect /path/to/checkpoint
    python -m megainfer.inspect /path/to/checkpoint --json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from megainfer.adapters.inspector import format_inspection_report, inspect_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect a HuggingFace checkpoint for MegaInfer compatibility."
    )
    parser.add_argument(
        "model_path",
        help="Path to a checkpoint directory or config.json file",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of a formatted table",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = inspect_checkpoint(args.model_path)
    if args.json:
        print(json.dumps(report.as_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_inspection_report(report))
    return 0 if report.status == "supported" else 1


if __name__ == "__main__":
    raise SystemExit(main())
