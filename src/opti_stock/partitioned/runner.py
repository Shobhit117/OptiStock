"""
Out-of-core Hive-partitioned pipeline runner (`opti_stock.partitioned.runner`).

Executes OptiStock workflows—**training**, **inference & DDLT**, **constrained newsvendor
(or any replenishment policy)**, and **inventory simulation**—loading **only one partition
at a time** into memory, writing Hive-partitioned Parquet outputs, and recording atomic
per-partition checkpoints for idempotent resume.

The same ``task_index`` / ``task_count`` sharding interface runs sequentially on a laptop,
across local cores, or inside GCP Cloud Batch array jobs (``BATCH_TASK_INDEX`` /
``BATCH_TASK_COUNT``).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import gc
import logging
import time
from typing import Any

import pandas as pd

from opti_stock.distributions.discrete import DiscreteDistribution
from opti_stock.inventory.policies import ReplenishmentPolicy
from opti_stock.inventory.simulation import resolve_target_inventory, simulate_inventory
from opti_stock.models.base import BaseForecaster, ProbabilisticForecaster
from opti_stock.partitioned.hive import (
    PartitionKey,
    normalize_partition_key,
    partition_key_to_dict,
    partition_key_to_slug,
)
from opti_stock.partitioned.workspace import PartitionedWorkspace
from opti_stock.time_series import DiscreteTimeSeries, compute_lead_time_demand

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PartitionContext:
    """
    In-memory data loaded for **one** partition.

    Attributes
    ----------
    key : PartitionKey
        Canonical Hive partition key, e.g. ``(("store_id", "CA_1"),)``.
    sales : pd.DataFrame
        Partition slice of the primary ``sales`` input table.
    tables : dict[str, pd.DataFrame]
        Partition slices of any auxiliary Hive-partitioned input tables (e.g. ``prices``,
        ``economics``) that exist for this partition.
    broadcasts : dict[str, pd.DataFrame]
        Small shared broadcast tables (e.g. ``calendar``, ``lead_time``).
    """

    key: PartitionKey
    sales: pd.DataFrame
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    broadcasts: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def key_dict(self) -> dict[str, str]:
        return partition_key_to_dict(self.key)


@dataclass
class PartitionResult:
    """Execution telemetry for a single partition."""

    key: PartitionKey
    stage: str
    status: str  # "completed" | "skipped" | "failed"
    elapsed_sec: float = 0.0
    n_sales_rows: int = 0
    n_forecast_rows: int = 0
    n_target_rows: int = 0
    n_trajectory_rows: int = 0
    error: str | None = None


@dataclass
class PartitionedRunSummary:
    """Aggregated summary of a partitioned pipeline run."""

    stage: str
    workspace: PartitionedWorkspace
    results: list[PartitionResult] = field(default_factory=list)
    total_elapsed_sec: float = 0.0

    @property
    def completed(self) -> list[PartitionResult]:
        return [r for r in self.results if r.status == "completed"]

    @property
    def skipped(self) -> list[PartitionResult]:
        return [r for r in self.results if r.status == "skipped"]

    @property
    def failed(self) -> list[PartitionResult]:
        return [r for r in self.results if r.status == "failed"]

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for r in self.results:
            row: dict[str, Any] = {
                **partition_key_to_dict(r.key),
                "stage": r.stage,
                "status": r.status,
                "elapsed_sec": round(r.elapsed_sec, 4),
                "n_sales_rows": r.n_sales_rows,
                "n_forecast_rows": r.n_forecast_rows,
                "n_target_rows": r.n_target_rows,
                "n_trajectory_rows": r.n_trajectory_rows,
                "error": r.error,
            }
            rows.append(row)
        return pd.DataFrame(rows)

    def load_kpis(self, partitions: Sequence[PartitionKey] | None = None) -> pd.DataFrame:
        return self.workspace.output_dataset("kpis").read_all(partitions=partitions)

    def load_targets(self, partitions: Sequence[PartitionKey] | None = None) -> pd.DataFrame:
        return self.workspace.output_dataset("targets").read_all(partitions=partitions)

    def load_forecasts(self, partitions: Sequence[PartitionKey] | None = None) -> pd.DataFrame:
        return self.workspace.output_dataset("forecasts").read_all(partitions=partitions)

    def load_trajectories(self, partitions: Sequence[PartitionKey] | None = None) -> pd.DataFrame:
        return self.workspace.output_dataset("trajectories").read_all(partitions=partitions)


def _strip_object_distributions(df: pd.DataFrame) -> pd.DataFrame:
    """Drop non-Parquet Python distribution object columns (e.g. ``demand_distribution``)."""
    drop_cols = [
        c
        for c in ("demand_distribution", "shelf_life_distribution")
        if c in df.columns
    ]
    return df.drop(columns=drop_cols) if drop_cols else df


def _attach_partition_cols(df: pd.DataFrame, key: PartitionKey) -> pd.DataFrame:
    out = df.copy()
    for col, val in key:
        if col not in out.columns:
            out[col] = val
    return out


def shard_partitions(
    partitions: Sequence[PartitionKey],
    task_index: int = 0,
    task_count: int = 1,
) -> list[PartitionKey]:
    """
    Deterministically assign partitions to worker ``task_index`` out of ``task_count``
    workers (matching GCP Cloud Batch ``BATCH_TASK_INDEX`` / ``BATCH_TASK_COUNT``).
    """
    if task_count < 1:
        raise ValueError(f"task_count must be >= 1, got {task_count}.")
    if not (0 <= task_index < task_count):
        raise ValueError(f"task_index must be in [0, {task_count - 1}], got {task_index}.")
    ordered = sorted(partitions)
    return [p for idx, p in enumerate(ordered) if idx % task_count == task_index]


class PartitionedPipelineRunner:
    """
    Out-of-core orchestrator that runs OptiStock stages partition-by-partition.

    Only **one partition** (e.g., one store or one training group) is loaded into RAM at a
    time. When running fused inference -> DDLT -> Newsvendor -> simulation, transient
    :class:`DiscreteDistribution` objects stay strictly in RAM for the active partition and
    are never serialized to Parquet; only clean tabular outputs (forecasts, targets,
    trajectories, KPIs) and standard model bundles are persisted.
    """

    def __init__(
        self,
        workspace: PartitionedWorkspace,
        ts_builder: Callable[[PartitionContext], DiscreteTimeSeries],
        forecaster_factory: Callable[[PartitionKey], BaseForecaster],
        *,
        sales_table: str = "sales",
        auxiliary_tables: Sequence[str] = (),
        broadcast_tables: Sequence[str] | None = None,
        model_name: str = "default",
        lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | Callable[[PartitionContext], Any] | None = None,
        lead_time_keys: Sequence[str] | None = None,
        cycle_time: int = 1,
        ddlt_kwargs: Mapping[str, Any] | None = None,
        economics_preparer: Callable[[pd.DataFrame, PartitionContext], pd.DataFrame] | None = None,
        policy: str | ReplenishmentPolicy = "newsvendor",
        policy_kwargs: Mapping[str, Any] | None = None,
        simulation_kwargs: Mapping[str, Any] | None = None,
        kpi_group_cols: Sequence[str] | None = None,
        save_forecasts: bool = True,
        save_targets: bool = True,
        save_trajectories: bool = True,
        save_kpis: bool = True,
    ) -> None:
        self.workspace = workspace
        self.ts_builder = ts_builder
        self.forecaster_factory = forecaster_factory
        self.sales_table = sales_table
        self.auxiliary_tables = tuple(auxiliary_tables)
        self.broadcast_tables = tuple(broadcast_tables) if broadcast_tables is not None else None
        self.model_name = model_name
        self.lead_time = lead_time
        self.lead_time_keys = list(lead_time_keys) if lead_time_keys is not None else None
        self.cycle_time = int(cycle_time)
        self.ddlt_kwargs = dict(ddlt_kwargs or {})
        self.economics_preparer = economics_preparer
        self.policy = policy
        self.policy_kwargs = dict(policy_kwargs or {})
        self.simulation_kwargs = dict(simulation_kwargs or {})
        self.kpi_group_cols = list(kpi_group_cols) if kpi_group_cols is not None else None
        self.save_forecasts = save_forecasts
        self.save_targets = save_targets
        self.save_trajectories = save_trajectories
        self.save_kpis = save_kpis
        self._broadcast_cache: dict[str, pd.DataFrame] | None = None

    # ------------------------------------------------------------------
    # Partition discovery & loading (1 partition in RAM at a time)
    # ------------------------------------------------------------------

    def discover_partitions(self) -> list[PartitionKey]:
        """Discover all available partition keys from the primary ``sales`` HiveDataset."""
        return self.workspace.input_dataset(self.sales_table).list_partitions()

    def _load_broadcasts(self) -> dict[str, pd.DataFrame]:
        if self._broadcast_cache is not None:
            return self._broadcast_cache
        names = (
            list(self.broadcast_tables)
            if self.broadcast_tables is not None
            else self.workspace.list_broadcasts()
        )
        self._broadcast_cache = {name: self.workspace.read_broadcast(name) for name in names}
        return self._broadcast_cache

    def load_partition_context(self, key: PartitionKey) -> PartitionContext:
        """Load **only** ``key``'s sales & auxiliary slices plus cached broadcast tables."""
        sales_ds = self.workspace.input_dataset(self.sales_table)
        sales_df = sales_ds.read_partition(key)

        aux: dict[str, pd.DataFrame] = {}
        for tbl_name in self.auxiliary_tables:
            tbl_ds = self.workspace.input_dataset(tbl_name)
            if tbl_ds.exists():
                try:
                    aux[tbl_name] = tbl_ds.read_partition(key)
                except FileNotFoundError:
                    pass

        broadcasts = self._load_broadcasts()
        return PartitionContext(key=key, sales=sales_df, tables=aux, broadcasts=broadcasts)

    def _resolve_lead_time(self, ctx: PartitionContext) -> tuple[Any, list[str] | None]:
        if callable(self.lead_time):
            lt = self.lead_time(ctx)
            if isinstance(lt, tuple) and len(lt) == 2:
                return lt[0], list(lt[1]) if lt[1] is not None else None
            return lt, self.lead_time_keys
        return self.lead_time, self.lead_time_keys

    # ------------------------------------------------------------------
    # Single-partition stage executors
    # ------------------------------------------------------------------

    def _run_train_one(self, key: PartitionKey, resume: bool) -> PartitionResult:
        t0 = time.perf_counter()
        if resume and self.workspace.is_done("train", key):
            return PartitionResult(key=key, stage="train", status="skipped")

        ctx = self.load_partition_context(key)
        n_sales = len(ctx.sales)
        ts = self.ts_builder(ctx)
        forecaster = self.forecaster_factory(key)
        forecaster.fit(ts)
        self.workspace.save_forecaster(key, forecaster, model_name=self.model_name)

        elapsed = time.perf_counter() - t0
        self.workspace.mark_done(
            "train",
            key,
            metadata={"elapsed_sec": elapsed, "n_sales_rows": n_sales, "model_name": self.model_name},
        )
        del ts, forecaster, ctx
        gc.collect()
        return PartitionResult(
            key=key,
            stage="train",
            status="completed",
            elapsed_sec=elapsed,
            n_sales_rows=n_sales,
        )

    def _run_decisions_for_fitted(
        self,
        ctx: PartitionContext,
        ts: DiscreteTimeSeries,
        forecaster: BaseForecaster,
        *,
        run_newsvendor: bool,
        run_simulation: bool,
    ) -> tuple[int, int, int]:
        """Run inference/DDLT -> policy/newsvendor -> simulation in memory for one partition."""
        lt_distr, lt_keys = self._resolve_lead_time(ctx)
        if lt_distr is None:
            raise ValueError(
                "lead_time must be provided to PartitionedPipelineRunner for DDLT inference and simulation."
            )
        if not isinstance(forecaster, ProbabilisticForecaster):
            raise TypeError(
                f"Expected a ProbabilisticForecaster for DDLT computation, got {type(forecaster).__name__}."
            )

        ddlt_opts = {
            "cycle_time": self.cycle_time,
            "return_distribution": True,
            "pred_first_day": False,
            **self.ddlt_kwargs,
        }
        ddlt_df = compute_lead_time_demand(
            ts,
            forecaster,
            lt_distr,
            lt_keys,
            **ddlt_opts,
        )
        n_forecast = len(ddlt_df)

        if self.save_forecasts:
            self.workspace.output_dataset("forecasts").write_partition(
                ctx.key, _attach_partition_cols(_strip_object_distributions(ddlt_df), ctx.key)
            )

        n_targets = 0
        n_traj = 0
        if not run_newsvendor and not run_simulation:
            return n_forecast, n_targets, n_traj

        decision_input = (
            self.economics_preparer(ddlt_df, ctx)
            if self.economics_preparer is not None
            else ddlt_df
        )

        decided_df = resolve_target_inventory(
            decision_input,
            policy=self.policy,
            **self.policy_kwargs,
        )
        decided_clean = _attach_partition_cols(_strip_object_distributions(decided_df), ctx.key)
        n_targets = len(decided_clean)

        if self.save_targets:
            self.workspace.output_dataset("targets").write_partition(ctx.key, decided_clean)

        if run_simulation:
            sim_opts = {
                "lead_time": lt_distr,
                "lead_time_keys": lt_keys,
                "cycle_time": self.cycle_time,
                "policy": "precomputed",
                **self.simulation_kwargs,
            }
            sim_res = simulate_inventory(decided_clean, **sim_opts)
            n_traj = len(sim_res.trajectory_df)

            if self.save_trajectories:
                self.workspace.output_dataset("trajectories").write_partition(
                    ctx.key, _attach_partition_cols(sim_res.trajectory_df, ctx.key)
                )
            if self.save_kpis:
                if self.kpi_group_cols:
                    kpi_df = sim_res.summarize(group_cols=self.kpi_group_cols)
                else:
                    kpi_df = sim_res.summary_df.copy()
                self.workspace.output_dataset("kpis").write_partition(
                    ctx.key, _attach_partition_cols(kpi_df, ctx.key)
                )

        return n_forecast, n_targets, n_traj

    def _run_inference_one(
        self,
        key: PartitionKey,
        *,
        run_newsvendor: bool,
        run_simulation: bool,
        stage_name: str,
        resume: bool,
    ) -> PartitionResult:
        t0 = time.perf_counter()
        if resume and self.workspace.is_done(stage_name, key):
            return PartitionResult(key=key, stage=stage_name, status="skipped")

        ctx = self.load_partition_context(key)
        n_sales = len(ctx.sales)
        ts = self.ts_builder(ctx)
        forecaster = self.workspace.load_forecaster(key, model_name=self.model_name)

        n_fc, n_tgt, n_traj = self._run_decisions_for_fitted(
            ctx,
            ts,
            forecaster,
            run_newsvendor=run_newsvendor,
            run_simulation=run_simulation,
        )
        elapsed = time.perf_counter() - t0
        self.workspace.mark_done(
            stage_name,
            key,
            metadata={
                "elapsed_sec": elapsed,
                "n_sales_rows": n_sales,
                "n_forecast_rows": n_fc,
                "n_target_rows": n_tgt,
                "n_trajectory_rows": n_traj,
            },
        )
        del ts, forecaster, ctx
        gc.collect()
        return PartitionResult(
            key=key,
            stage=stage_name,
            status="completed",
            elapsed_sec=elapsed,
            n_sales_rows=n_sales,
            n_forecast_rows=n_fc,
            n_target_rows=n_tgt,
            n_trajectory_rows=n_traj,
        )

    def _run_simulation_only_one(self, key: PartitionKey, resume: bool) -> PartitionResult:
        t0 = time.perf_counter()
        if resume and self.workspace.is_done("simulate", key):
            return PartitionResult(key=key, stage="simulate", status="skipped")

        ctx = PartitionContext(key=key, sales=pd.DataFrame(), broadcasts=self._load_broadcasts())
        targets_df = self.workspace.output_dataset("targets").read_partition(key)
        lt_distr, lt_keys = self._resolve_lead_time(ctx)
        if lt_distr is None:
            raise ValueError("lead_time must be provided to run standalone simulation.")

        sim_opts = {
            "lead_time": lt_distr,
            "lead_time_keys": lt_keys,
            "cycle_time": self.cycle_time,
            "policy": "precomputed",
            **self.simulation_kwargs,
        }
        sim_res = simulate_inventory(targets_df, **sim_opts)
        n_traj = len(sim_res.trajectory_df)
        if self.save_trajectories:
            self.workspace.output_dataset("trajectories").write_partition(
                key, _attach_partition_cols(sim_res.trajectory_df, key)
            )
        if self.save_kpis:
            kpi_df = (
                sim_res.summarize(group_cols=self.kpi_group_cols)
                if self.kpi_group_cols
                else sim_res.summary_df.copy()
            )
            self.workspace.output_dataset("kpis").write_partition(
                key, _attach_partition_cols(kpi_df, key)
            )
        elapsed = time.perf_counter() - t0
        self.workspace.mark_done(
            "simulate",
            key,
            metadata={"elapsed_sec": elapsed, "n_target_rows": len(targets_df), "n_trajectory_rows": n_traj},
        )
        del targets_df, sim_res
        gc.collect()
        return PartitionResult(
            key=key,
            stage="simulate",
            status="completed",
            elapsed_sec=elapsed,
            n_target_rows=0,
            n_trajectory_rows=n_traj,
        )

    def _run_all_one(self, key: PartitionKey, resume: bool) -> PartitionResult:
        t0 = time.perf_counter()
        if resume and self.workspace.is_done("all", key):
            return PartitionResult(key=key, stage="all", status="skipped")

        ctx = self.load_partition_context(key)
        n_sales = len(ctx.sales)
        ts = self.ts_builder(ctx)

        forecaster = self.forecaster_factory(key)
        forecaster.fit(ts)
        self.workspace.save_forecaster(key, forecaster, model_name=self.model_name)

        n_fc, n_tgt, n_traj = self._run_decisions_for_fitted(
            ctx,
            ts,
            forecaster,
            run_newsvendor=True,
            run_simulation=True,
        )
        elapsed = time.perf_counter() - t0
        self.workspace.mark_done(
            "all",
            key,
            metadata={
                "elapsed_sec": elapsed,
                "n_sales_rows": n_sales,
                "n_forecast_rows": n_fc,
                "n_target_rows": n_tgt,
                "n_trajectory_rows": n_traj,
                "model_name": self.model_name,
            },
        )
        del ts, forecaster, ctx
        gc.collect()
        return PartitionResult(
            key=key,
            stage="all",
            status="completed",
            elapsed_sec=elapsed,
            n_sales_rows=n_sales,
            n_forecast_rows=n_fc,
            n_target_rows=n_tgt,
            n_trajectory_rows=n_traj,
        )

    # ------------------------------------------------------------------
    # Multi-partition dispatchers
    # ------------------------------------------------------------------

    def _resolve_target_partitions(
        self,
        partitions: Sequence[PartitionKey | Mapping[str, Any] | Any] | None,
        task_index: int,
        task_count: int,
    ) -> list[PartitionKey]:
        if partitions is None:
            all_keys = self.discover_partitions()
        else:
            all_keys = [normalize_partition_key(k, self.workspace.partition_cols) for k in partitions]
        return shard_partitions(all_keys, task_index=task_index, task_count=task_count)

    def _execute_over_partitions(
        self,
        stage: str,
        worker_fn: Callable[[PartitionKey], PartitionResult],
        partitions: Sequence[PartitionKey | Mapping[str, Any] | Any] | None = None,
        *,
        task_index: int = 0,
        task_count: int = 1,
        max_workers: int = 1,
        fail_fast: bool = True,
    ) -> PartitionedRunSummary:
        t0 = time.perf_counter()
        keys = self._resolve_target_partitions(partitions, task_index=task_index, task_count=task_count)
        logger.info(
            "PartitionedPipelineRunner[stage=%s]: processing %d partition(s) (task %d/%d, max_workers=%d)",
            stage,
            len(keys),
            task_index,
            task_count,
            max_workers,
        )
        results: list[PartitionResult] = []
        if max_workers <= 1 or len(keys) <= 1:
            for key in keys:
                try:
                    res = worker_fn(key)
                    results.append(res)
                except Exception as exc:
                    if fail_fast:
                        raise
                    logger.exception("Partition %s failed in stage %s", partition_key_to_slug(key), stage)
                    results.append(PartitionResult(key=key, stage=stage, status="failed", error=str(exc)))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                fut_map = {pool.submit(worker_fn, key): key for key in keys}
                for fut in as_completed(fut_map):
                    key = fut_map[fut]
                    try:
                        results.append(fut.result())
                    except Exception as exc:
                        if fail_fast:
                            raise
                        logger.exception("Partition %s failed in stage %s", partition_key_to_slug(key), stage)
                        results.append(PartitionResult(key=key, stage=stage, status="failed", error=str(exc)))
            order = {k: i for i, k in enumerate(keys)}
            results.sort(key=lambda r: order[r.key])

        return PartitionedRunSummary(
            stage=stage,
            workspace=self.workspace,
            results=results,
            total_elapsed_sec=time.perf_counter() - t0,
        )

    def run_train(
        self,
        partitions: Sequence[PartitionKey | Mapping[str, Any] | Any] | None = None,
        *,
        resume: bool = True,
        task_index: int = 0,
        task_count: int = 1,
        max_workers: int = 1,
        fail_fast: bool = True,
    ) -> PartitionedRunSummary:
        """Fit and persist one forecaster bundle per partition (1 partition in RAM at a time)."""
        return self._execute_over_partitions(
            "train",
            lambda key: self._run_train_one(key, resume=resume),
            partitions=partitions,
            task_index=task_index,
            task_count=task_count,
            max_workers=max_workers,
            fail_fast=fail_fast,
        )

    def run_inference(
        self,
        partitions: Sequence[PartitionKey | Mapping[str, Any] | Any] | None = None,
        *,
        run_newsvendor: bool = True,
        run_simulation: bool = True,
        resume: bool = True,
        task_index: int = 0,
        task_count: int = 1,
        max_workers: int = 1,
        fail_fast: bool = True,
    ) -> PartitionedRunSummary:
        """
        Load each partition's fitted forecaster and run inference/DDLT (plus optional
        Newsvendor target resolution and inventory simulation) out-of-core.
        """
        stage_name = (
            "infer_decide_simulate"
            if (run_newsvendor and run_simulation)
            else ("infer_decide" if run_newsvendor else "infer")
        )
        return self._execute_over_partitions(
            stage_name,
            lambda key: self._run_inference_one(
                key,
                run_newsvendor=run_newsvendor,
                run_simulation=run_simulation,
                stage_name=stage_name,
                resume=resume,
            ),
            partitions=partitions,
            task_index=task_index,
            task_count=task_count,
            max_workers=max_workers,
            fail_fast=fail_fast,
        )

    def run_simulation(
        self,
        partitions: Sequence[PartitionKey | Mapping[str, Any] | Any] | None = None,
        *,
        resume: bool = True,
        task_index: int = 0,
        task_count: int = 1,
        max_workers: int = 1,
        fail_fast: bool = True,
    ) -> PartitionedRunSummary:
        """Run standalone inventory simulation from persisted ``outputs/targets/`` partitions."""
        return self._execute_over_partitions(
            "simulate",
            lambda key: self._run_simulation_only_one(key, resume=resume),
            partitions=partitions,
            task_index=task_index,
            task_count=task_count,
            max_workers=max_workers,
            fail_fast=fail_fast,
        )

    def run_all(
        self,
        partitions: Sequence[PartitionKey | Mapping[str, Any] | Any] | None = None,
        *,
        resume: bool = True,
        task_index: int = 0,
        task_count: int = 1,
        max_workers: int = 1,
        fail_fast: bool = True,
    ) -> PartitionedRunSummary:
        """
        Fused single-pass out-of-core execution per partition:
        ``load partition -> train & save -> DDLT -> Newsvendor -> simulate -> write Parquet -> gc``.
        """
        return self._execute_over_partitions(
            "all",
            lambda key: self._run_all_one(key, resume=resume),
            partitions=partitions,
            task_index=task_index,
            task_count=task_count,
            max_workers=max_workers,
            fail_fast=fail_fast,
        )
