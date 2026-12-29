"""Unit & end-to-end tests for the Hive-partitioned out-of-core execution framework."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from opti_stock import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    GLMForecaster,
    HiveDataset,
    LocalStorageBackend,
    PartitionContext,
    PartitionedPipelineRunner,
    PartitionedWorkspace,
    StorageBackend,
    compute_lead_time_demand,
    register_storage_backend,
    resolve_storage_backend,
    resolve_target_inventory,
    shard_partitions,
    simulate_inventory,
)


def _make_synthetic_multi_store_data(
    stores: tuple[str, ...] = ("STORE_A", "STORE_B"),
    cats: tuple[str, ...] = ("FOODS", "HOBBIES"),
    items_per_cat: int = 4,
    n_days: int = 90,
    seed: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, DiscreteDistribution]]:
    """Build a small, realistic intermittent/zero-inflated multi-store retail panel."""
    rng = np.random.default_rng(seed)
    days = np.arange(1, n_days + 1, dtype=int)
    calendar_df = pd.DataFrame(
        {
            "day": days,
            "wday": ((days - 1) % 7) + 1,
        }
    )

    sales_rows = []
    econ_rows = []
    for s_idx, store in enumerate(stores):
        for c_idx, cat in enumerate(cats):
            for i_idx in range(items_per_cat):
                item_id = f"{cat}_{i_idx + 1}"
                row_id = f"{item_id}_{store}"
                # Zero-inflated / intermittent count demand so Hurdle GLM is genuinely exercised
                p_pos = 0.45 + 0.1 * c_idx
                lam = 1.5 + 0.8 * (i_idx + 1) + 0.3 * s_idx
                is_pos = rng.random(n_days) < p_pos
                pos_cnt = rng.poisson(lam, size=n_days) + 1
                demand = np.where(is_pos, pos_cnt, 0).astype(int)

                for d, y in zip(days, demand):
                    sales_rows.append(
                        {
                            "id": row_id,
                            "item_id": item_id,
                            "cat_id": cat,
                            "store_id": store,
                            "day": int(d),
                            "demand": int(y),
                        }
                    )

                unit_cost = round(3.0 + 1.5 * i_idx + 0.5 * c_idx, 2)
                selling_price = round(unit_cost * 1.8, 2)
                shortage_cost = round(unit_cost * 0.4, 2)
                salvage_value = round(unit_cost * 0.6, 2)
                econ_rows.append(
                    {
                        "store_id": store,
                        "item_id": item_id,
                        "sell_price": selling_price,
                        "purchase_cost": unit_cost,
                        "shortage_cost": shortage_cost,
                        "salvage_value": salvage_value,
                    }
                )

    sales_df = pd.DataFrame(sales_rows)
    econ_df = pd.DataFrame(econ_rows)
    lead_time_distr = {
        "STORE_A": DiscreteDistribution(pmf=np.array([0.5, 0.5]), min_value=2),
        "STORE_B": DiscreteDistribution(pmf=np.array([0.3, 0.5, 0.2]), min_value=1),
    }
    return sales_df, calendar_df, econ_df, lead_time_distr


# ---------------------------------------------------------------------------
# 1. StorageBackend extensibility tests (ready for future GCS backend)
# ---------------------------------------------------------------------------


def test_storage_backend_resolution_and_cloud_extensibility(tmp_path: Path):
    local = resolve_storage_backend(tmp_path)
    assert isinstance(local, LocalStorageBackend)
    assert local.scheme == "file"

    # Unregistered cloud URI raises a helpful NotImplementedError
    with pytest.raises(NotImplementedError, match="No StorageBackend registered"):
        resolve_storage_backend("gs://my-optistock-bucket/runs/exp1")

    # Verify a custom backend subclass can be registered for a custom scheme
    class _MemoryLikeMockGCSBackend(LocalStorageBackend):
        scheme = "mockgs"

        def normalize_path(self, uri_or_path: str | Path) -> str:
            raw = str(uri_or_path)
            if raw.startswith("mockgs://"):
                rel = raw[len("mockgs://") :]
                return str((tmp_path / "mock_gcs_root" / rel).resolve())
            return super().normalize_path(uri_or_path)

    register_storage_backend("mockgs", _MemoryLikeMockGCSBackend)
    resolved = resolve_storage_backend("mockgs://bucket/run_01")
    assert isinstance(resolved, _MemoryLikeMockGCSBackend)

    # Confirm HiveDataset works transparently over the custom scheme backend
    df = pd.DataFrame({"store_id": ["S1", "S2"], "val": [10, 20]})
    ds_mock = HiveDataset("mockgs://bucket/run_01/sales", partition_cols=["store_id"])
    ds_mock.write_dataframe(df)
    assert ds_mock.list_partitions() == [(("store_id", "S1"),), (("store_id", "S2"),)]
    s1 = ds_mock.read_partition("S1")
    assert list(s1["val"]) == [10]
    assert list(s1["store_id"]) == ["S1"]


# ---------------------------------------------------------------------------
# 2. HiveDataset: DataFrame, streaming Parquet, streaming CSV, projection
# ---------------------------------------------------------------------------


def test_hive_dataset_dataframe_and_streaming_parquet_csv(tmp_path: Path):
    sales_df, _, _, _ = _make_synthetic_multi_store_data(n_days=20, items_per_cat=2)

    # Multi-column Hive partitioning from DataFrame
    hive_df = HiveDataset(tmp_path / "from_df", partition_cols=["store_id", "cat_id"])
    keys = hive_df.write_dataframe(sales_df)
    assert len(keys) == 4
    assert hive_df.list_partitions() == [
        (("store_id", "STORE_A"), ("cat_id", "FOODS")),
        (("store_id", "STORE_A"), ("cat_id", "HOBBIES")),
        (("store_id", "STORE_B"), ("cat_id", "FOODS")),
        (("store_id", "STORE_B"), ("cat_id", "HOBBIES")),
    ]
    # Verify physical Hive folder naming on disk
    assert (tmp_path / "from_df" / "store_id=STORE_A" / "cat_id=FOODS" / "part-00000.parquet").exists()

    # Single-partition read + column projection
    sub = hive_df.read_partition({"store_id": "STORE_A", "cat_id": "FOODS"}, columns=["store_id", "day", "demand"])
    assert list(sub.columns) == ["store_id", "day", "demand"]
    expected_sub = sales_df[(sales_df["store_id"] == "STORE_A") & (sales_df["cat_id"] == "FOODS")]
    assert len(sub) == len(expected_sub)
    assert sub["demand"].sum() == expected_sub["demand"].sum()

    # Streaming Parquet -> Hive (force multiple batches with tiny batch_size)
    raw_parquet = tmp_path / "raw_sales.parquet"
    sales_df.to_parquet(raw_parquet, index=False)
    hive_pq = HiveDataset(tmp_path / "from_pq", partition_cols=["store_id"])
    hive_pq.partition_from_parquet(raw_parquet, batch_size=50)
    rebuilt_pq = hive_pq.read_all().sort_values(["id", "day"]).reset_index(drop=True)
    orig_sorted = sales_df.sort_values(["id", "day"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(rebuilt_pq[orig_sorted.columns], orig_sorted)

    # Streaming CSV -> Hive (force multiple chunks with tiny chunksize)
    raw_csv = tmp_path / "raw_sales.csv"
    sales_df.to_csv(raw_csv, index=False)
    hive_csv = HiveDataset(tmp_path / "from_csv", partition_cols=["store_id"])
    hive_csv.partition_from_csv(raw_csv, chunksize=50)
    rebuilt_csv = hive_csv.read_all().sort_values(["id", "day"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(rebuilt_csv[orig_sorted.columns], orig_sorted)


# ---------------------------------------------------------------------------
# 3. End-to-End Hurdle GLM: Train -> Inference/DDLT -> Newsvendor -> Simulation
# ---------------------------------------------------------------------------


def _build_ts_for_partition(ctx: PartitionContext) -> DiscreteTimeSeries:
    ts = DiscreteTimeSeries(
        ctx.sales,
        ts_id_cols=["id", "item_id", "cat_id", "store_id"],
        period_col="day",
        var_col="demand",
        num_future_targets=5,
        num_test_periods=10,
        lags=(1, 7),
        rolling_windows=(7, 14),
        use_one_hot_encoding=True,
        fit_historical_distributions=True,
    )
    ts.add_calendar_features(ctx.broadcasts["calendar"], "wday")
    return ts


def _attach_partition_economics(ddlt_df: pd.DataFrame, ctx: PartitionContext) -> pd.DataFrame:
    return ddlt_df.merge(ctx.tables["economics"], on=["store_id", "item_id"], how="left")


def test_end_to_end_hurdle_glm_partitioned_matches_monolithic(tmp_path: Path):
    sales_df, calendar_df, econ_df, lead_time_distr = _make_synthetic_multi_store_data()
    budget_per_store = 120.0

    # --- A. Prepare Hive-partitioned workspace (partitioned by store_id) ---
    ws = PartitionedWorkspace(tmp_path / "run_hurdle_glm", partition_cols=["store_id"])
    ws.write_manifest({"model": "glm_hurdle"})
    ws.write_broadcast("calendar", calendar_df)
    ws.input_dataset("sales").write_dataframe(sales_df)
    ws.input_dataset("economics").write_dataframe(econ_df)

    runner = PartitionedPipelineRunner(
        workspace=ws,
        ts_builder=_build_ts_for_partition,
        forecaster_factory=lambda key: GLMForecaster(train_groups=["store_id", "cat_id"], hurdle=True),
        auxiliary_tables=("economics",),
        model_name="glm_hurdle",
        lead_time=lead_time_distr,
        lead_time_keys=["store_id"],
        cycle_time=1,
        economics_preparer=_attach_partition_economics,
        policy="newsvendor",
        policy_kwargs={
            "budget": budget_per_store,
            "group_cols": ["store_id", "day"],
        },
        simulation_kwargs={
            "lead_time_mode": "mean",
            "group_cols": ["store_id"],
        },
        kpi_group_cols=["store_id"],
    )

    # 1. Run fused end-to-end (Train -> DDLT -> Newsvendor -> Simulation)
    summary = runner.run_all(resume=True)
    assert len(summary.completed) == 2
    assert len(summary.failed) == 0

    # Verify idempotent checkpoint resume skips both partitions on re-run
    summary_resume = runner.run_all(resume=True)
    assert len(summary_resume.skipped) == 2
    assert len(summary_resume.completed) == 0

    # Load Hive-partitioned outputs
    part_forecasts = summary.load_forecasts().sort_values(["store_id", "item_id", "day"]).reset_index(drop=True)
    part_targets = summary.load_targets().sort_values(["store_id", "item_id", "day"]).reset_index(drop=True)
    part_kpis = summary.load_kpis().sort_values(["store_id"]).reset_index(drop=True)

    assert "target_t_plus_0_pi" in part_forecasts.columns
    assert "target_t_plus_0_mu" in part_forecasts.columns
    assert "demand_distribution" not in part_forecasts.columns
    assert "target_inventory" in part_targets.columns
    assert len(part_kpis) == 2

    # --- B. Run the exact same Hurdle GLM pipeline monolithically per store in memory ---
    mono_targets_list = []
    mono_kpis_list = []
    for store_id in ("STORE_A", "STORE_B"):
        s_sales = sales_df[sales_df["store_id"] == store_id].copy()
        s_econ = econ_df[econ_df["store_id"] == store_id].copy()
        ts = _build_ts_for_partition(
            PartitionContext(
                key=(("store_id", store_id),),
                sales=s_sales,
                tables={"economics": s_econ},
                broadcasts={"calendar": calendar_df},
            )
        )
        fc = GLMForecaster(train_groups=["store_id", "cat_id"], hurdle=True)
        fc.fit(ts)
        ddlt_df = compute_lead_time_demand(
            ts,
            fc,
            lead_time_distr,
            ["store_id"],
            cycle_time=1,
            return_distribution=True,
            pred_first_day=False,
        )
        ddlt_econ = ddlt_df.merge(s_econ, on=["store_id", "item_id"], how="left")
        decided = resolve_target_inventory(
            ddlt_econ,
            policy="newsvendor",
            budget=budget_per_store,
            group_cols=["store_id", "day"],
        ).drop(columns=["demand_distribution"], errors="ignore")
        sim_res = simulate_inventory(
            decided,
            lead_time=lead_time_distr,
            lead_time_keys=["store_id"],
            cycle_time=1,
            policy="precomputed",
            lead_time_mode="mean",
            group_cols=["store_id"],
        )
        mono_targets_list.append(decided)
        mono_kpis_list.append(sim_res.summarize(group_cols=["store_id"]))

    mono_targets = pd.concat(mono_targets_list, ignore_index=True).sort_values(["store_id", "item_id", "day"]).reset_index(drop=True)
    mono_kpis = pd.concat(mono_kpis_list, ignore_index=True).sort_values(["store_id"]).reset_index(drop=True)

    # Exact numerical parity between partitioned out-of-core run and monolithic in-memory run
    np.testing.assert_allclose(part_targets["target_inventory"].to_numpy(), mono_targets["target_inventory"].to_numpy(), atol=0.0)
    np.testing.assert_allclose(part_targets["target_t_plus_0_mu"].to_numpy(), mono_targets["target_t_plus_0_mu"].to_numpy(), rtol=1e-10, atol=1e-10)
    for kpi_col in ("fill_rate", "avg_inventory", "total_net_profit"):
        if kpi_col in mono_kpis.columns:
            np.testing.assert_allclose(part_kpis[kpi_col].to_numpy(), mono_kpis[kpi_col].to_numpy(), rtol=1e-10, atol=1e-10)


def test_staged_execution_and_cloud_batch_sharding(tmp_path: Path):
    sales_df, calendar_df, econ_df, lead_time_distr = _make_synthetic_multi_store_data()
    ws = PartitionedWorkspace(tmp_path / "run_staged", partition_cols=["store_id"])
    ws.write_broadcast("calendar", calendar_df)
    ws.input_dataset("sales").write_dataframe(sales_df)
    ws.input_dataset("economics").write_dataframe(econ_df)

    runner = PartitionedPipelineRunner(
        workspace=ws,
        ts_builder=_build_ts_for_partition,
        forecaster_factory=lambda key: GLMForecaster(train_groups=["store_id", "cat_id"], hurdle=True),
        auxiliary_tables=("economics",),
        model_name="glm_hurdle_staged",
        lead_time=lead_time_distr,
        lead_time_keys=["store_id"],
        cycle_time=1,
        economics_preparer=_attach_partition_economics,
        policy="newsvendor",
        policy_kwargs={"budget": 120.0, "group_cols": ["store_id", "day"]},
        simulation_kwargs={"lead_time_mode": "mean", "group_cols": ["store_id"]},
        kpi_group_cols=["store_id"],
    )

    # Simulate 2 Cloud Batch workers sharding the 2 stores
    all_parts = runner.discover_partitions()
    assert shard_partitions(all_parts, task_index=0, task_count=2) == [(("store_id", "STORE_A"),)]
    assert shard_partitions(all_parts, task_index=1, task_count=2) == [(("store_id", "STORE_B"),)]

    # Stage 1: Train across 2 sharded workers
    t0 = runner.run_train(task_index=0, task_count=2)
    t1 = runner.run_train(task_index=1, task_count=2)
    assert len(t0.completed) == 1 and len(t1.completed) == 1

    # Stage 2: Load saved models -> DDLT -> Newsvendor (no simulation yet)
    inf = runner.run_inference(run_newsvendor=True, run_simulation=False)
    assert len(inf.completed) == 2

    # Stage 3: Standalone simulation from persisted Hive targets
    sim = runner.run_simulation()
    assert len(sim.completed) == 2

    kpis = sim.load_kpis()
    assert set(kpis["store_id"]) == {"STORE_A", "STORE_B"}
    assert (kpis["fill_rate"] >= 0.0).all() and (kpis["fill_rate"] <= 1.0).all()
