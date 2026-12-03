"""
Generate synthetic retail unit-economics scenarios and causal store budgets on M5 data.

Example usage
-------------
Generate all 5 scenarios (3 seeds each) on ``CA_1`` using pre-holdout training days ``<= 1913``:

    python scripts/generate_m5_economic_scenarios.py --stores CA_1 --train-end-day 1913

Generate across all 10 M5 stores:

    python scripts/generate_m5_economic_scenarios.py --stores all --train-end-day 1913
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

try:
    import probabilistic_modeling  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probabilistic_modeling.inventory.economics import _prepare_causal_inputs
from probabilistic_modeling import (
    DEFAULT_BUDGET_TIGHTNESS_GRID,
    ECONOMIC_SCENARIOS,
    generate_economic_scenario,
    setup_logging,
)
from scripts.run_m5_experiments import (
    ALL_M5_STORES,
    DEFAULT_LEAD_TIME_PROFILES,
    build_lead_time_map_for_profile,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic unit-economic scenarios and causal store budgets for M5 inventory experiments."
    )
    parser.add_argument(
        "--stores",
        type=str,
        nargs="+",
        default=["CA_1"],
        help="M5 store IDs to include (e.g. CA_1 TX_1 WI_1 or 'all').",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        nargs="+",
        default=list(ECONOMIC_SCENARIOS),
        choices=[*ECONOMIC_SCENARIOS, "all"],
        help="Economic scenarios to generate (default: all 5 scenarios).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Random seeds per stochastic scenario (default: 42 43 44; homogeneous_control uses first seed only).",
    )
    parser.add_argument(
        "--train-end-day",
        type=int,
        default=1913,
        help="Causal training cutoff day (default: 1913, leaving M5 evaluation days 1914..1941 out-of-sample).",
    )
    parser.add_argument(
        "--cycle-time",
        type=int,
        default=1,
        help="Replenishment review period R in days (default: 1).",
    )
    parser.add_argument(
        "--lead-time-profile",
        type=str,
        default="short_concentrated",
        choices=list(DEFAULT_LEAD_TIME_PROFILES.keys()),
        help="Lead-time profile used to calibrate causal reference store budgets (default: short_concentrated).",
    )
    parser.add_argument(
        "--budget-window",
        type=int,
        default=56,
        help="Trailing training days used to calibrate causal reference store budgets (default: 56).",
    )
    parser.add_argument(
        "--budget-tightness",
        type=float,
        nargs="+",
        default=list(DEFAULT_BUDGET_TIGHTNESS_GRID),
        help="Budget tightness multipliers beta (default: inf 0.95 0.80 0.65).",
    )
    parser.add_argument(
        "--sample-skus",
        type=int,
        default=None,
        help="Optional number of SKUs to sample per store for rapid testing.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Random seed when --sample-skus is set (default: 42).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/m5-forecasting-accuracy/partitioned_data"),
        help="Directory containing partitioned M5 parquet files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/synthetic_data/economic_scenarios"),
        help="Output directory for generated parquet and CSV summary files.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(level=args.log_level, log_file=out_dir / "generate_economics.log")
    t0 = time.perf_counter()

    stores = list(ALL_M5_STORES) if "all" in [s.lower() for s in args.stores] else list(dict.fromkeys(args.stores))
    scenarios = list(ECONOMIC_SCENARIOS) if "all" in args.scenarios else list(dict.fromkeys(args.scenarios))
    seeds = list(dict.fromkeys(int(sd) for sd in args.seeds))

    logger.info("Loading M5 sales and price panels for stores %s...", stores)
    prices_df = pd.read_parquet(args.data_dir / "price.parquet", filters=[("store_id", "in", stores)])

    sales_frames: list[pd.DataFrame] = []
    for st in stores:
        sp = args.data_dir / f"sales_data_{st}.parquet"
        if not sp.exists():
            raise FileNotFoundError(f"Missing store file {sp}. Run `python scripts/process_m5_dataset.py` first.")
        sdf = pd.read_parquet(sp)
        if args.sample_skus is not None and args.sample_skus > 0:
            uniq_items = sorted(sdf["item_id"].unique())
            rng_s = np.random.default_rng(int(args.sample_seed))
            keep = sorted(rng_s.choice(uniq_items, size=min(int(args.sample_skus), len(uniq_items)), replace=False).tolist())
            sdf = sdf[sdf["item_id"].isin(keep)].reset_index(drop=True)
        sales_frames.append(sdf)

    sales_all = pd.concat(sales_frames, ignore_index=True)
    lt_map = build_lead_time_map_for_profile(args.lead_time_profile)
    precomputed = _prepare_causal_inputs(
        sales_df=sales_all,
        prices_df=prices_df,
        train_end_day=args.train_end_day,
        budget_window=args.budget_window,
        price_is_log1p=False,
        period_col="day",
        var_col="demand",
    )

    summary_frames: list[pd.DataFrame] = []
    budget_frames: list[pd.DataFrame] = []

    for scen in scenarios:
        scen_seeds = [seeds[0]] if scen == "homogeneous_control" else seeds
        for sd in scen_seeds:
            bundle = generate_economic_scenario(
                sales_df=sales_all,
                prices_df=prices_df,
                scenario=scen,
                seed=sd,
                train_end_day=args.train_end_day,
                cycle_time=args.cycle_time,
                lead_time=lt_map,
                lead_time_keys=["store_id", "cat_id"],
                budget_window=args.budget_window,
                budget_tightness_grid=args.budget_tightness,
                _precomputed_inputs=precomputed,
            )
            sku_path = out_dir / f"sku_economics_{scen}_seed{sd}.parquet"
            bud_path = out_dir / f"store_budgets_{scen}_seed{sd}.parquet"
            bundle.sku_economics_df.to_parquet(sku_path, index=False)
            bundle.store_budgets_df.to_parquet(bud_path, index=False)
            summary_frames.append(bundle.summary_df)
            budget_frames.append(bundle.store_budgets_df.assign(lead_time_profile=args.lead_time_profile))

    all_summary = pd.concat(summary_frames, ignore_index=True)
    all_budgets = pd.concat(budget_frames, ignore_index=True)
    all_summary.to_csv(out_dir / "all_scenarios_summary.csv", index=False)
    all_budgets.to_csv(out_dir / "all_store_budgets.csv", index=False)

    overall_tbl = all_summary[all_summary["group_type"] == "overall"][
        [
            "economic_scenario",
            "econ_seed",
            "n_sku_stores",
            "gross_margin_mean",
            "daily_holding_rate_mean",
            "shortage_penalty_mean",
            "crit_fractile_p05",
            "crit_fractile_median",
            "crit_fractile_p95",
        ]
    ]
    logger.info("Overall Scenario Diagnostics:\n%s", overall_tbl.to_string(index=False))
    logger.info("Saved all synthetic economic tables to %s in %.2fs.", out_dir, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
