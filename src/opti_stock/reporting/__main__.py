"""CLI entry point: `python -m opti_stock.reporting [output_dir ...]`."""
from __future__ import annotations

import argparse
from pathlib import Path

from opti_stock.reporting.builders import generate_experiment_artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Auto-generate standalone SvgFlow HTML reports and slide decks from OptiStock output directories."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=["data/output"],
        help="One or more experiment output directories (or root data/output directory).",
    )
    parser.add_argument(
        "--no-slides",
        action="store_true",
        help="Generate only interactive HTML reports and skip 16:9 HTML slide presentations.",
    )
    args = parser.parse_args(argv)

    for raw in args.targets:
        target = Path(raw)
        written = generate_experiment_artifacts(target, generate_slides=not args.no_slides)
        for p in written:
            print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
