"""Generate standalone SvgFlow HTML reports and 16:9 slide decks for M5 experiments.

Examples
--------
Build the master M5 Benchmark Suite report (`data/output/m5_report.html`) and
executive slide presentation (`data/output/m5_slides.html`):
    python scripts/build_m5_report.py

Build a custom report path:
    python scripts/build_m5_report.py data/output/m5_report.html

Auto-generate per-experiment HTML reports & slide decks across existing output folders:
    python scripts/build_m5_report.py --all-dirs
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

try:
    import opti_stock  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opti_stock.reporting import build_m5_suite_report, generate_experiment_artifacts

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "output"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build SvgFlow interactive HTML reports and slide decks from OptiStock M5 outputs."
    )
    parser.add_argument(
        "dest",
        nargs="?",
        default=None,
        help="Optional output .html path (or experiment directory). Defaults to data/output/m5_report.html.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"Root directory containing M5 experiment folders (default: {DEFAULT_ROOT}).",
    )
    parser.add_argument(
        "--slides-dest",
        type=Path,
        default=None,
        help="Optional output .html path for the 16:9 slide presentation (default: alongside report).",
    )
    parser.add_argument(
        "--no-slides",
        action="store_true",
        help="Skip generating the companion 16:9 HTML slide deck.",
    )
    parser.add_argument(
        "--all-dirs",
        action="store_true",
        help="Also auto-generate individual HTML reports and slide decks inside every subdirectory of --output-root.",
    )
    parser.add_argument(
        "--export-pdf",
        action="store_true",
        help="Also export PDF copies of the master report and slide deck (requires optional svgflow[playwright]).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    gen_slides = not args.no_slides

    if args.dest is not None and Path(args.dest).is_dir():
        written = generate_experiment_artifacts(Path(args.dest), generate_slides=gen_slides)
        for p in written:
            print(f"wrote {p}")
        return 0

    report_path = Path(args.dest) if args.dest else args.output_root / "m5_report.html"
    slides_path = args.slides_dest or report_path.with_name(f"{report_path.stem.removesuffix('_report')}_slides.html")

    rep, sld = build_m5_suite_report(
        args.output_root,
        report_path=report_path,
        slides_path=slides_path,
        generate_slides=gen_slides,
        export_pdf=args.export_pdf,
    )
    print(f"wrote {rep}")
    if sld is not None:
        print(f"wrote {sld}")

    if args.all_dirs and args.output_root.is_dir():
        for subdir in sorted(p for p in args.output_root.iterdir() if p.is_dir()):
            for p in generate_experiment_artifacts(subdir, generate_slides=gen_slides):
                print(f"wrote {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
