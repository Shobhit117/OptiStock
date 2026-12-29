"""High-level `InventorySimulator` class and `simulate_inventory` entry point."""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable
import warnings

import numpy as np
import pandas as pd
from numba.typed import List as NumbaList

from opti_stock.distributions.discrete import DiscreteDistribution
from opti_stock.inventory.policies import (
    FIFODepletionPolicy,
    ReplenishmentPolicy,
    ShelfLifeDepletionPolicy,
    coerce_shelf_life_policy,
)
from opti_stock.inventory.simulation.custom_shelf import (
    _simulate_trajectory_custom_shelf_policy,
)
from opti_stock.inventory.simulation.kernels import (
    _parse_case_pack_rounding,
    _parse_moq_mode,
    _sample_lead_times_numba,
    _simulate_inventory_mc_ext_numba,
    _simulate_inventory_mc_numba,
    _simulate_inventory_trajectory_ext_numba,
    _simulate_inventory_trajectory_numba,
)
from opti_stock.inventory.simulation.kpis import (
    InventorySimulationResult,
    compute_simulation_kpis,
)
from opti_stock.inventory.simulation.targets import (
    _normalize_economic_aliases,
    _resolve_quantity_dtype,
    resolve_target_inventory,
)
from opti_stock.time_granularity import parse_time_granularity

logger = logging.getLogger(__name__)


def _resolve_case_pack_alias(
    order_multiple: int | float | str | None,
    case_pack: int | float | str | None,
) -> int | float | str | None:
    """Resolve ergonomic ``case_pack`` alias alongside ``order_multiple`` without silent conflict."""
    if case_pack is None:
        return order_multiple
    if order_multiple is None:
        return case_pack
    if not isinstance(order_multiple, str) and float(order_multiple) == 0.0:
        return case_pack
    if not isinstance(case_pack, str) and float(case_pack) == 0.0:
        return order_multiple
    if order_multiple == case_pack:
        return case_pack
    raise ValueError(
        f"Conflicting 'case_pack' ({case_pack!r}) and 'order_multiple' ({order_multiple!r}); specify only one."
    )

def _parse_warmup_spec(val: int | str) -> int | str:
    """Validate `warmup_periods` (`int >= 0` or `'auto'`)."""
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm == "auto":
            return "auto"
        raise ValueError(
            f"Unsupported warmup_periods={val!r}. Expected a non-negative integer or 'auto'."
        )
    if isinstance(val, (bool, np.bool_)):
        raise TypeError("'warmup_periods' must be a non-negative integer or 'auto', not bool.")
    ival = int(val)
    if ival < 0:
        raise ValueError("'warmup_periods' ('warmup_days') must be >= 0.")
    return ival

class InventorySimulator:
    """
    Numba-accelerated multi-period inventory replenishment simulator.

    Parameters
    ----------
    lead_time : DiscreteDistribution | dict[Any, DiscreteDistribution] | int
        Store/item lead-time distribution(s) or a fixed integer lead time.
    lead_time_keys : list[str], optional
        Columns mapping each item to its corresponding distribution when `lead_time` is a dict.
    cycle_time : int, default 1
        Review period `R` in periods (orders are placed when `period_idx % cycle_time == 0`).
    lead_time_mode : str, default "sample"
        How lead times are generated on each order period:
        - `"sample"`: drawn stochastically from `lead_time` using `random_seed`.
        - `"mean"`: deterministic rounded expected value `round(E[L])`.
        - `"median"`: deterministic median `L.quantile(0.5)`.
    initial_inventory : str | int | np.ndarray, default "target_period_0"
        Initial on-hand stock at the start of the first simulated period (period 0 of warm-up
        when `warmup_periods > 0`):
        - `"target_period_0"` (or legacy alias `"target_day_0"`): starts at period 0's `target_inventory`.
        - `"zero"` or `int` (e.g. `0`): starts every item at that fixed integer quantity.
        - 1D `np.ndarray`: custom initial inventory per item.
    warmup_periods : int | str, default 0
        Number of leading simulated periods used purely to populate the in-transit pipeline
        and steady-state on-hand inventory before scoring KPIs (`warmup_days` is accepted as a
        backward-compatible keyword alias):
        - `int >= 0` (e.g. `0`, `14`, `24`): fixed number of transient burn-in periods.
        - `"auto"`: automatically sets the transient warm-up length to the worst-case protection
          window `max(lead_time) + cycle_time` across simulated items.
        Warm-up periods are simulated with full replenishment physics and excluded from
        `trajectory_df`, `summary_df`, `item_summary_df`, `group_summary_df`, and `mc_summary_df`
        (saved separately on `warmup_trajectory_df`).
    allow_backlog : bool, default False
        If `False`, unfulfilled demand is lost (standard retail lost-sales assumption).
        If `True`, unfulfilled demand is backordered and fulfilled from future arrivals.
    holding_cost_per_unit : float | str, default 0.0
        Per-period holding cost per unit of closing inventory (or column name in `df`, or
        fraction of `purchase_cost` via `holding_cost_rate`; scaled by `periods_per_day` when
        `holding_cost_rate_unit="day"`).
    holding_cost_rate : float, default 0.0
        If `> 0` and `purchase_cost` is present, holding cost is
        `holding_cost_rate * purchase_cost` per unit of closing inventory per period (or per day
        when `holding_cost_rate_unit="day"`).
    random_seed : int, default 42
        Seed for reproducible lead-time sampling.
    """

    def __init__(
        self,
        lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int = 1,
        lead_time_keys: list[str] | None = None,
        cycle_time: int = 1,
        lead_time_mode: str = "sample",
        initial_inventory: str | int | float | np.ndarray = "target_period_0",
        warmup_periods: int | str = 0,
        allow_backlog: bool = False,
        holding_cost_per_unit: float | str = 0.0,
        holding_cost_rate: float = 0.0,
        random_seed: int = 42,
        random_state: int | None = None,
        item_id_cols: list[str] | None = None,
        ts_id_cols: list[str] | None = None,
        period_col: str = "day",
        demand_col: str = "target_t_plus_0",
        target_col: str = "target_inventory",
        policy: str | ReplenishmentPolicy = "auto",
        service_level: float | dict[Any, float] | None = 0.95,
        budget: float | dict[Any, float] | None = None,
        group_cols: list[str] | None = None,
        freq: str | Any = "D",
        holding_cost_rate_unit: str = "period",
        quantity_dtype: str = "int",
        min_order_qty: int | float | str = 0,
        order_multiple: int | float | str = 0,
        reorder_point: int | float | str | None = None,
        *,
        moq_mode: str = "top_up",
        case_pack: int | float | str | None = None,
        case_pack_rounding: str = "ceil",
        shelf_life: int | str | None = None,
        shelf_life_policy: str | ShelfLifeDepletionPolicy | Callable[[np.ndarray, int | float], int | float] | None = "fifo",
        warmup_days: int | str | None = None,
    ):
        if cycle_time < 1:
            raise ValueError("'cycle_time' must be >= 1.")
        if lead_time_mode not in ("sample", "mean", "median"):
            raise ValueError("'lead_time_mode' must be 'sample', 'mean', or 'median'.")
        q_norm = str(quantity_dtype).strip().lower()
        if q_norm not in ("int", "int64", "integer", "discrete", "float", "float64", "continuous", "auto"):
            raise ValueError(
                f"Unsupported quantity_dtype={quantity_dtype!r}. Choose from 'int', 'float', or 'auto'."
            )
        _parse_moq_mode(moq_mode)
        _parse_case_pack_rounding(case_pack_rounding)
        resolved_mult = _resolve_case_pack_alias(order_multiple, case_pack)
        resolved_sl_policy = coerce_shelf_life_policy(shelf_life_policy)
        raw_warmup = warmup_days if warmup_days is not None else warmup_periods
        eff_warmup = _parse_warmup_spec(raw_warmup)
        rate_unit_norm = str(holding_cost_rate_unit).strip().lower()
        if rate_unit_norm not in ("period", "day"):
            raise ValueError("'holding_cost_rate_unit' must be 'period' or 'day'.")
        self.granularity = parse_time_granularity(freq)
        self.freq = self.granularity.freq
        self.holding_cost_rate_unit = rate_unit_norm
        self.quantity_dtype = q_norm
        self.min_order_qty = min_order_qty
        self.moq_mode = moq_mode
        self.order_multiple = 0 if resolved_mult is None else resolved_mult
        self.case_pack = self.order_multiple
        self.case_pack_rounding = case_pack_rounding
        self.shelf_life = shelf_life
        self.shelf_life_policy: ShelfLifeDepletionPolicy = resolved_sl_policy
        self.reorder_point = reorder_point
        self.lead_time = lead_time
        self.lead_time_keys = list(lead_time_keys) if lead_time_keys else []
        self.cycle_time = int(cycle_time)
        self.lead_time_mode = lead_time_mode
        self.initial_inventory = initial_inventory
        self.warmup_periods = eff_warmup
        self.warmup_days = eff_warmup
        self.allow_backlog = bool(allow_backlog)
        if isinstance(holding_cost_per_unit, str):
            col_hc = holding_cost_per_unit.strip()
            if not col_hc:
                raise ValueError("'holding_cost_per_unit' column name cannot be empty.")
            self.holding_cost_per_unit: float | str = col_hc
        else:
            self.holding_cost_per_unit = float(holding_cost_per_unit)
        self.holding_cost_rate = float(holding_cost_rate)
        self.random_seed = int(random_state if random_state is not None else random_seed)
        self.default_item_id_cols = list(item_id_cols or ts_id_cols) if (item_id_cols or ts_id_cols) else None
        self.default_period_col = period_col
        self.default_demand_col = demand_col
        self.default_target_col = target_col
        self.default_policy: str | ReplenishmentPolicy = policy
        self.default_service_level = service_level
        self.default_budget = budget
        self.default_group_cols = list(group_cols) if group_cols else None

    def _prepare_lead_time_lookup(
        self,
        items_df: pd.DataFrame,
    ) -> tuple[NumbaList, np.ndarray, np.ndarray, np.ndarray]:
        """
        Packs the lead-time distribution(s) into Numba-compatible arrays `(pmfs, mins, bin_sizes)`
        and an integer index array `item_lt_idx` mapping each item `0 .. n_items-1` to its
        corresponding lead-time distribution.

        Why it is needed
        ----------------
        Numba `@njit` kernels cannot access Python dictionaries of `DiscreteDistribution`
        objects directly. Packing the unique lead-time PMFs into a `NumbaList` and resolving
        each item's dictionary key once into `item_lt_idx[i]` lets `_sample_lead_times_numba`
        and `_simulate_inventory_mc_numba` index lead-time distributions in `O(1)` time.
        """
        pmfs = NumbaList()
        mins_list: list[int] = []
        bins_list: list[int] = []

        if isinstance(self.lead_time, (int, np.integer)):
            pmfs.append(np.ones(1, dtype=np.float64))
            mins_list.append(int(self.lead_time))
            bins_list.append(1)
            item_lt_idx = np.zeros(len(items_df), dtype=np.int64)
        elif isinstance(self.lead_time, DiscreteDistribution) or not self.lead_time_keys:
            d = (
                self.lead_time
                if isinstance(self.lead_time, DiscreteDistribution)
                else next(iter(self.lead_time.values()))
            )
            pmfs.append(np.ascontiguousarray(d.pmf, dtype=np.float64))
            mins_list.append(int(d.min))
            bins_list.append(int(d.bin_size))
            item_lt_idx = np.zeros(len(items_df), dtype=np.int64)
        else:
            key_to_idx: dict[Any, int] = {}
            for k, d in self.lead_time.items():
                idx = len(mins_list)
                key_to_idx[k] = idx
                key_to_idx[str(k)] = idx
                pmfs.append(np.ascontiguousarray(d.pmf, dtype=np.float64))
                mins_list.append(int(d.min))
                bins_list.append(int(d.bin_size))

            item_lt_idx = np.zeros(len(items_df), dtype=np.int64)
            if len(self.lead_time_keys) == 1:
                col = self.lead_time_keys[0]
                for i, val in enumerate(items_df[col].to_numpy()):
                    item_lt_idx[i] = key_to_idx.get(val, key_to_idx.get(str(val), 0))
            else:
                for i, row_vals in enumerate(items_df[self.lead_time_keys].itertuples(index=False, name=None)):
                    item_lt_idx[i] = key_to_idx.get(row_vals, key_to_idx.get(str(row_vals), 0))

        return (
            pmfs,
            np.asarray(mins_list, dtype=np.int64),
            np.asarray(bins_list, dtype=np.int64),
            item_lt_idx,
        )

    _prepare_lead_time_Lookup = _prepare_lead_time_lookup

    def _generate_lead_times_matrix(
        self,
        pmfs: NumbaList,
        mins: np.ndarray,
        bin_sizes: np.ndarray,
        item_lt_idx: np.ndarray,
        n_periods: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Generates a ``(n_items, n_periods)`` integer lead-time matrix according to ``lead_time_mode``."""
        n_items = len(item_lt_idx)
        if self.lead_time_mode == "sample":
            u_mat = rng.random((n_items, n_periods), dtype=np.float64)
            return _sample_lead_times_numba(pmfs, mins, bin_sizes, item_lt_idx, u_mat)
        if self.lead_time_mode == "median":
            u_mat = np.full((n_items, n_periods), 0.5, dtype=np.float64)
            return _sample_lead_times_numba(pmfs, mins, bin_sizes, item_lt_idx, u_mat)
        lt_means = np.empty(len(pmfs), dtype=np.int64)
        for k in range(len(pmfs)):
            p = pmfs[k]
            sup = mins[k] + bin_sizes[k] * np.arange(len(p))
            lt_means[k] = int(np.round(np.dot(sup, p)))
        return np.repeat(lt_means[item_lt_idx][:, None], n_periods, axis=1)

    def _resolve_auto_warmup_periods(
        self,
        pmfs: NumbaList,
        mins: np.ndarray,
        bin_sizes: np.ndarray,
        item_lt_idx: np.ndarray,
    ) -> int:
        """Resolve `warmup_periods='auto'` as `max(lead_time) + cycle_time` across simulated items."""
        if len(item_lt_idx) == 0 or len(pmfs) == 0:
            return int(self.cycle_time)
        used_k = np.unique(item_lt_idx)
        max_lt = 0
        for k in used_k:
            ki = int(k)
            hi = int(mins[ki]) + int(bin_sizes[ki]) * (len(pmfs[ki]) - 1)
            if hi > max_lt:
                max_lt = hi
        return max(0, int(max_lt) + int(self.cycle_time))

    def sample_lead_times(
        self,
        items_or_panel_df: pd.DataFrame,
        n_periods: int | None = None,
        item_id_cols: list[str] | None = None,
        *,
        n_days: int | None = None,
    ) -> np.ndarray:
        """
        Pre-samples a canonical ``(n_items, n_periods)`` integer lead-time matrix sorted by
        ``item_id_cols`` so multiple policies can be simulated under identical item-by-period
        lead-time realizations via ``lead_times=...``.
        """
        eff_periods = int(n_days) if n_days is not None else (int(n_periods) if n_periods is not None else 0)
        if eff_periods < 1:
            raise ValueError("'n_periods' must be >= 1.")
        id_cols = item_id_cols or self.default_item_id_cols
        if id_cols is None:
            id_cols = [c for c in ("store_id", "item_id") if c in items_or_panel_df.columns]
            if not id_cols and "id" in items_or_panel_df.columns:
                id_cols = ["id"]
            if not id_cols:
                raise ValueError("Could not infer 'item_id_cols'; please specify explicitly.")
        meta_cols = list(id_cols)
        for k_col in self.lead_time_keys:
            if k_col not in meta_cols and k_col in items_or_panel_df.columns:
                meta_cols.append(k_col)
        items_df = items_or_panel_df[meta_cols].drop_duplicates(subset=id_cols).copy()
        for c in id_cols:
            if isinstance(items_df[c].dtype, pd.CategoricalDtype):
                items_df[c] = items_df[c].astype(items_df[c].cat.categories.dtype)
        items_df = items_df.sort_values(by=list(id_cols), ignore_index=True)
        pmfs, mins, bin_sizes, item_lt_idx = self._prepare_lead_time_lookup(items_df)
        rng = np.random.default_rng(self.random_seed)
        return self._generate_lead_times_matrix(pmfs, mins, bin_sizes, item_lt_idx, eff_periods, rng)

    @staticmethod
    def _resolve_item_param_vector(
        spec: int | float | str | None,
        items_df: pd.DataFrame,
        np_dtype: Any,
        param_name: str,
        allow_negative: bool = False,
    ) -> tuple[np.ndarray, bool]:
        n_items = len(items_df)
        if spec is None:
            return np.zeros(n_items, dtype=np_dtype), False
        if isinstance(spec, str):
            col = spec.strip()
            if col not in items_df.columns:
                raise ValueError(f"Column {col!r} specified for '{param_name}' was not found on DataFrame.")
            vals = items_df[col].fillna(0.0).to_numpy(dtype=np.float64)
            if not allow_negative and np.any(vals < 0.0):
                raise ValueError(f"'{param_name}' column {col!r} cannot contain negative values.")
            arr = np.rint(vals).astype(np.int64) if np_dtype == np.int64 else vals.astype(np.float64)
            return np.ascontiguousarray(arr), True
        fval = float(spec)
        if not allow_negative and fval < 0.0:
            raise ValueError(f"'{param_name}' must be >= 0, got {spec!r}.")
        sval = int(round(fval)) if np_dtype == np.int64 else fval
        return np.full(n_items, sval, dtype=np_dtype), (allow_negative or fval > 0.0)

    @staticmethod
    def _resolve_shelf_life_vector(
        spec: int | float | str | None,
        items_df: pd.DataFrame,
    ) -> np.ndarray:
        """
        Resolve per-item integer ``shelf_life`` in periods (`0` = non-perishable / infinite shelf life;
        ``>= 1`` = expires after ``L`` periods).
        """
        n_items = len(items_df)
        if spec is None:
            return np.zeros(n_items, dtype=np.int64)
        if isinstance(spec, str):
            col = spec.strip()
            if col not in items_df.columns:
                raise ValueError(f"Column {col!r} specified for 'shelf_life' was not found on DataFrame.")
            raw = pd.to_numeric(items_df[col], errors="coerce").to_numpy(dtype=np.float64)
            out = np.zeros(n_items, dtype=np.int64)
            for idx in range(n_items):
                v = raw[idx]
                if not np.isfinite(v) or v == 0.0:
                    out[idx] = 0
                elif v < 0.0:
                    raise ValueError(f"'shelf_life' column {col!r} cannot contain negative values (got {v}).")
                else:
                    out[idx] = max(1, int(round(v)))
            return out
        fval = float(spec)
        if not np.isfinite(fval) or fval == 0.0:
            return np.zeros(n_items, dtype=np.int64)
        if fval < 0.0:
            raise ValueError(f"'shelf_life' must be >= 1 (or None / 0 / inf for non-perishable), got {spec!r}.")
        return np.full(n_items, max(1, int(round(fval))), dtype=np.int64)

    def run(
        self,
        predictions_df: pd.DataFrame,
        item_id_cols: list[str] | None = None,
        ts_id_cols: list[str] | None = None,
        period_col: str | None = None,
        demand_col: str | None = None,
        target_col: str | None = None,
        policy: str | ReplenishmentPolicy | None = None,
        service_level: float | dict[Any, float] | None = None,
        budget: float | dict[Any, float] | None = None,
        group_cols: list[str] | None = None,
        n_mc_simulations: int = 0,
        quantile_rounding: str | dict[Any, str] | None = None,
        history: pd.DataFrame | None = None,
        kings_window: int = 56,
        kings_method: str = "trailing",
        kings_rounding: str | dict[Any, str] | None = None,
        forecast_cols: list[str] | tuple[str, ...] | None = None,
        forecast_prefix: str = "target_t_plus_",
        forecast_suffix: str = "_mu",
        warmup_periods: int | str | None = None,
        lead_times: np.ndarray | None = None,
        seasonal_period: int | None = None,
        quantity_dtype: str | None = None,
        min_order_qty: int | float | str | None = None,
        order_multiple: int | float | str | None = None,
        reorder_point: int | float | str | None = None,
        *,
        moq_mode: str | None = None,
        case_pack: int | float | str | None = None,
        case_pack_rounding: str | None = None,
        shelf_life: int | str | None = None,
        shelf_life_policy: str | ShelfLifeDepletionPolicy | Callable[[np.ndarray, int | float], int | float] | None = None,
        warmup_days: int | str | None = None,
    ) -> InventorySimulationResult:
        """
        Runs the multi-period inventory simulation over `predictions_df`.

        Step-by-step execution
        ----------------------
        1. Resolves `target_inventory` on `predictions_df` via `resolve_target_inventory`
           and drops the heavy `demand_distribution` object column to save memory.
        2. Sorts `df` into deterministic `(item_id_cols, period_col)` order (pivoting onto
           a balanced `n_items x n_periods` grid if any item-period pairs are missing) and reshapes
           `demand_mat` and `target_mat` into contiguous `(n_items, n_periods)` `int64` matrices.
        3. Initializes `init_oh` (`"target_period_0"`, `"zero"`, scalar `int`, or custom 1D array).
        4. Uses explicit `lead_times` if supplied, or generates the `(n_items, n_periods)` matrix
           of lead times according to `lead_time_mode` (`"sample"`, `"median"`, or `"mean"`).
        5. Executes `_simulate_inventory_trajectory_numba` across all `n_periods` (warm-up +
           evaluation) and attaches all trajectory state and financial columns.
        6. Slices off any leading `warmup_periods` transient burn-in periods before computing
           `summary_df`, `item_summary_df`, `group_summary_df`, and optional `mc_summary_df`.
        """
        t0 = time.perf_counter()
        item_id_cols = item_id_cols or ts_id_cols or self.default_item_id_cols
        period_col = period_col or self.default_period_col
        demand_col = demand_col or self.default_demand_col
        target_col = target_col or self.default_target_col
        policy = self.default_policy if policy is None else policy
        service_level = self.default_service_level if service_level is None else service_level
        budget = self.default_budget if budget is None else budget
        group_cols = group_cols or self.default_group_cols
        eff_qdtype_spec = self.quantity_dtype if quantity_dtype is None else quantity_dtype
        resolved_qdtype = _resolve_quantity_dtype(
            eff_qdtype_spec,
            predictions_df,
            demand_col=demand_col,
            target_col=target_col,
        )
        np_qdtype = np.float64 if resolved_qdtype == "float" else np.int64
        stockout_eps = 1e-9 if resolved_qdtype == "float" else 0.0
        eff_moq = self.min_order_qty if min_order_qty is None else min_order_qty
        eff_moq_mode_code = _parse_moq_mode(self.moq_mode if moq_mode is None else moq_mode)
        if order_multiple is None and case_pack is None:
            eff_mult: int | float | str = self.order_multiple
        else:
            resolved_run_mult = _resolve_case_pack_alias(order_multiple, case_pack)
            eff_mult = self.order_multiple if resolved_run_mult is None else resolved_run_mult
        eff_pack_round_code = _parse_case_pack_rounding(
            self.case_pack_rounding if case_pack_rounding is None else case_pack_rounding
        )
        eff_shelf_life = self.shelf_life if shelf_life is None else shelf_life
        eff_sl_policy = (
            self.shelf_life_policy if shelf_life_policy is None else coerce_shelf_life_policy(shelf_life_policy)
        )
        eff_rop = self.reorder_point if reorder_point is None else reorder_point
        eff_warmup_arg = warmup_days if warmup_days is not None else warmup_periods
        warmup_spec = self.warmup_periods if eff_warmup_arg is None else _parse_warmup_spec(eff_warmup_arg)
        if item_id_cols is None:
            item_id_cols = [c for c in ("store_id", "item_id") if c in predictions_df.columns]
            if not item_id_cols and "id" in predictions_df.columns:
                item_id_cols = ["id"]
            if not item_id_cols:
                raise ValueError("Could not infer 'item_id_cols'; please specify explicitly.")

        nv_group_cols = (
            ([item_id_cols[0], period_col] if len(item_id_cols) > 1 else [period_col])
            if (group_cols is None or period_col not in group_cols)
            else group_cols
        )
        df = resolve_target_inventory(
            predictions_df,
            policy=policy,
            service_level=service_level,
            budget=budget,
            target_col=target_col,
            group_cols=nv_group_cols,
            quantile_rounding=quantile_rounding,
            lead_time=self.lead_time,
            lead_time_keys=self.lead_time_keys,
            cycle_time=self.cycle_time,
            history=history,
            ts_id_cols=item_id_cols,
            period_col=period_col,
            kings_window=kings_window,
            kings_method=kings_method,
            kings_rounding=kings_rounding,
            forecast_cols=forecast_cols,
            forecast_prefix=forecast_prefix,
            forecast_suffix=forecast_suffix,
            seasonal_period=seasonal_period,
            freq=self.freq,
            quantity_dtype=resolved_qdtype,
        )
        drop_dist_cols = [c for c in ("demand_distribution", "shelf_life_distribution") if c in df.columns]
        if drop_dist_cols:
            df = df.drop(columns=drop_dist_cols)

        if demand_col not in df.columns:
            if "actual" in df.columns:
                demand_col = "actual"
            else:
                raise ValueError(f"Demand column '{demand_col}' not found in DataFrame.")

        # Sort panel in deterministic canonical (item_id_cols, period_col) order:
        df = df.copy()
        for c in [*item_id_cols, period_col]:
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype(df[c].cat.categories.dtype)
        df = df.sort_values(by=item_id_cols + [period_col], ignore_index=True)

        periods = sorted(df[period_col].unique())
        n_periods = len(periods)
        item_meta_cols = list(item_id_cols)
        if self.lead_time_keys is not None:
            for k_col in self.lead_time_keys:
                if k_col not in item_meta_cols and k_col in df.columns:
                    item_meta_cols.append(k_col)
        for extra_meta in ("demand_regime", "demand_regime_name", "velocity_tier", "cat_id", "dept_id", "store_id", "state_id"):
            if extra_meta not in item_meta_cols and extra_meta in df.columns:
                item_meta_cols.append(extra_meta)
        for p_spec in (eff_moq, eff_mult, eff_rop, eff_shelf_life):
            if isinstance(p_spec, str) and p_spec.strip() in df.columns and p_spec.strip() not in item_meta_cols:
                item_meta_cols.append(p_spec.strip())
        items_df = df[item_meta_cols].drop_duplicates(subset=item_id_cols).reset_index(drop=True)
        n_items = len(items_df)

        if len(df) != n_items * n_periods:
            # Pivot onto complete balanced (item x period) grid if needed:
            grid = pd.merge(items_df, pd.DataFrame({period_col: periods}), how="cross")
            df = pd.merge(grid, df, on=item_id_cols + [period_col], how="left")
            df = df.sort_values(by=item_id_cols + [period_col], ignore_index=True)

        demand_mat = np.ascontiguousarray(
            df[demand_col].fillna(0).to_numpy(dtype=np_qdtype).reshape(n_items, n_periods)
        )
        target_mat = np.ascontiguousarray(
            df[target_col].fillna(0).to_numpy(dtype=np_qdtype).reshape(n_items, n_periods)
        )

        # Resolve initial on-hand inventory per item:
        if isinstance(self.initial_inventory, str):
            if self.initial_inventory in ("target_period_0", "target_day_0"):
                init_oh = np.ascontiguousarray(target_mat[:, 0], dtype=np_qdtype)
            elif self.initial_inventory == "zero":
                init_oh = np.zeros(n_items, dtype=np_qdtype)
            else:
                raise ValueError(
                    f"Unsupported initial_inventory string '{self.initial_inventory}'. "
                    "Use 'target_period_0' (or 'target_day_0'), 'zero', a scalar, or a 1D array."
                )
        elif isinstance(self.initial_inventory, (int, float, np.integer, np.floating)):
            s_init = int(self.initial_inventory) if np_qdtype == np.int64 else float(self.initial_inventory)
            init_oh = np.full(n_items, s_init, dtype=np_qdtype)
        else:
            init_oh = np.ascontiguousarray(np.asarray(self.initial_inventory, dtype=np_qdtype))
            if len(init_oh) != n_items:
                raise ValueError(f"Expected initial_inventory of length {n_items}, got {len(init_oh)}.")

        moq_vec, _ = self._resolve_item_param_vector(eff_moq, items_df, np_qdtype, "min_order_qty")
        mult_vec, _ = self._resolve_item_param_vector(eff_mult, items_df, np_qdtype, "order_multiple")
        rop_vec, has_rop = self._resolve_item_param_vector(
            eff_rop, items_df, np_qdtype, "reorder_point", allow_negative=True
        )
        if eff_rop is None:
            has_rop = False
        shelf_life_vec = self._resolve_shelf_life_vector(eff_shelf_life, items_df)
        max_shelf_life = int(np.max(shelf_life_vec)) if len(shelf_life_vec) > 0 else 0
        use_custom_sl_policy = max_shelf_life > 0 and not isinstance(eff_sl_policy, FIFODepletionPolicy)

        pmfs, mins, bin_sizes, item_lt_idx = self._prepare_lead_time_lookup(items_df)
        w_periods = (
            self._resolve_auto_warmup_periods(pmfs, mins, bin_sizes, item_lt_idx)
            if warmup_spec == "auto"
            else int(warmup_spec)
        )
        if n_periods > 0 and w_periods >= n_periods:
            if warmup_spec == "auto":
                raise ValueError(
                    f"warmup_periods='auto' resolved to {w_periods} (max(lead_time) + cycle_time), "
                    f"which must be strictly less than total simulated periods ({n_periods})."
                )
            raise ValueError(
                f"'warmup_periods' ({w_periods}) must be strictly less than total simulated periods ({n_periods})."
            )
        rng = np.random.default_rng(self.random_seed)

        if lead_times is not None:
            lead_times_mat = np.ascontiguousarray(lead_times, dtype=np.int64)
            if lead_times_mat.shape != (n_items, n_periods):
                raise ValueError(
                    f"Expected 'lead_times' of shape ({n_items}, {n_periods}), got {lead_times_mat.shape}."
                )
            # Advance rng identically if n_mc_simulations > 1 is also requested:
            if n_mc_simulations > 1 and self.lead_time_mode == "sample":
                _ = rng.random((n_items, n_periods), dtype=np.float64)
        else:
            lead_times_mat = self._generate_lead_times_matrix(
                pmfs, mins, bin_sizes, item_lt_idx, n_periods, rng
            )

        logger.info(
            "Running Numba inventory simulation for %d items across %d periods (freq=%s, warmup=%d, eval=%d, cycle_time=%d, mode=%s, init=%s)...",
            n_items,
            n_periods,
            self.freq,
            w_periods,
            n_periods - w_periods,
            self.cycle_time,
            "shared_array" if lead_times is not None else self.lead_time_mode,
            self.initial_inventory if not isinstance(self.initial_inventory, np.ndarray) else "custom_array",
        )

        if use_custom_sl_policy:
            (
                opening_inv,
                arrivals_out,
                on_hand_before_demand,
                in_transit_before_order,
                inv_pos_out,
                order_placed,
                sold,
                lost_sales,
                expired_mat,
                closing_inv,
                in_transit_end,
            ) = _simulate_trajectory_custom_shelf_policy(
                demand_mat,
                target_mat,
                lead_times_mat,
                init_oh,
                self.cycle_time,
                self.allow_backlog,
                moq_vec,
                mult_vec,
                rop_vec,
                has_rop,
                eff_moq_mode_code,
                eff_pack_round_code,
                shelf_life_vec,
                max_shelf_life,
                stockout_eps,
                eff_sl_policy,
            )
        else:
            (
                opening_inv,
                arrivals_out,
                on_hand_before_demand,
                in_transit_before_order,
                inv_pos_out,
                order_placed,
                sold,
                lost_sales,
                expired_mat,
                closing_inv,
                in_transit_end,
            ) = _simulate_inventory_trajectory_ext_numba(
                demand_mat,
                target_mat,
                lead_times_mat,
                init_oh,
                self.cycle_time,
                self.allow_backlog,
                moq_vec,
                mult_vec,
                rop_vec,
                has_rop,
                eff_moq_mode_code,
                eff_pack_round_code,
                shelf_life_vec,
                max_shelf_life,
                stockout_eps,
            )

        immediate_sold = demand_mat - np.minimum(demand_mat, lost_sales)
        df["opening_inv"] = opening_inv.ravel()
        df["arrivals"] = arrivals_out.ravel()
        df["on_hand_before_demand"] = on_hand_before_demand.ravel()
        df["in_transit_before_order"] = in_transit_before_order.ravel()
        df["inventory_position"] = inv_pos_out.ravel()
        df["target_inventory"] = target_mat.ravel()
        df["order_placed"] = order_placed.ravel()
        df["lead_time_drawn"] = lead_times_mat.ravel()
        df["demand"] = demand_mat.ravel()
        df["sold"] = sold.ravel()
        df["immediate_sold"] = immediate_sold.ravel()
        df["lost_sales"] = lost_sales.ravel()
        df["expired"] = expired_mat.ravel()
        df["closing_inv"] = closing_inv.ravel()
        df["in_transit_end"] = in_transit_end.ravel()

        # Compute economic P&L columns when price/cost/holding inputs exist:
        has_price = "sell_price" in df.columns
        has_cost = "purchase_cost" in df.columns
        has_custom_hc_col = isinstance(self.holding_cost_per_unit, str)
        if has_custom_hc_col and self.holding_cost_per_unit not in df.columns:
            raise ValueError(
                f"Holding cost column {self.holding_cost_per_unit!r} specified in "
                "'holding_cost_per_unit' was not found in DataFrame."
            )
        has_any_econ = (
            has_price
            or has_cost
            or has_custom_hc_col
            or "unit_holding_cost" in df.columns
            or "holding_cost" in df.columns
            or "shortage_penalty" in df.columns
            or (not has_custom_hc_col and float(self.holding_cost_per_unit) > 0.0)
        )
        if has_any_econ:
            sell_p = df["sell_price"].fillna(0.0).to_numpy(dtype=np.float64) if has_price else np.zeros(len(df))
            purch_c = df["purchase_cost"].fillna(0.0).to_numpy(dtype=np.float64) if has_cost else np.zeros(len(df))
            short_p = (
                df["shortage_penalty"].fillna(0.0).to_numpy(dtype=np.float64)
                if "shortage_penalty" in df.columns
                else np.zeros(len(df))
            )
            rate_scale = (
                (1.0 / self.granularity.periods_per_day)
                if (self.holding_cost_rate_unit == "day" and not self.granularity.is_step)
                else 1.0
            )
            if has_custom_hc_col:
                unit_hold = df[str(self.holding_cost_per_unit)].fillna(0.0).to_numpy(dtype=np.float64) * rate_scale
            elif "unit_holding_cost" in df.columns:
                unit_hold = df["unit_holding_cost"].fillna(0.0).to_numpy(dtype=np.float64) * rate_scale
            elif "holding_cost" in df.columns:
                unit_hold = df["holding_cost"].fillna(0.0).to_numpy(dtype=np.float64) * rate_scale
            elif self.holding_cost_rate > 0.0 and has_cost:
                unit_hold = (self.holding_cost_rate * rate_scale) * purch_c
            else:
                unit_hold = np.full(len(df), float(self.holding_cost_per_unit) * rate_scale, dtype=np.float64)

            sold_f = df["sold"].to_numpy(dtype=np.float64)
            lost_f = df["lost_sales"].to_numpy(dtype=np.float64)
            ord_f = df["order_placed"].to_numpy(dtype=np.float64)
            exp_f = df["expired"].to_numpy(dtype=np.float64)
            close_f = df["closing_inv"].to_numpy(dtype=np.float64)
            salv_v = (
                df["salvage_value"].fillna(0.0).to_numpy(dtype=np.float64)
                if "salvage_value" in df.columns
                else np.zeros(len(df), dtype=np.float64)
            )
            if has_cost:
                oh_bd_f = df["on_hand_before_demand"].to_numpy(dtype=np.float64)
                it_end_f = df["in_transit_end"].to_numpy(dtype=np.float64)
                df["pipeline_value"] = np.round((oh_bd_f + it_end_f) * purch_c, 4)

            df["unit_holding_cost"] = np.round(unit_hold, 6)
            df["revenue"] = np.round(sold_f * sell_p, 4)
            df["purchase_spend"] = np.round(ord_f * purch_c, 4)
            df["cogs_sold"] = np.round(sold_f * purch_c, 4)
            df["holding_cost"] = np.round(close_f * unit_hold, 4)
            df["shortage_cost"] = np.round(lost_f * short_p, 4)
            df["spoilage_cost"] = np.round(exp_f * np.maximum(0.0, purch_c - salv_v), 4)
            salvage_rev = np.round(exp_f * salv_v, 4)
            lost_margin = (
                np.zeros(len(df), dtype=np.float64)
                if self.allow_backlog
                else np.round(lost_f * np.maximum(0.0, sell_p - purch_c), 4)
            )
            df["lost_margin_cost"] = lost_margin
            df["underage_cost"] = np.round(lost_margin + df["shortage_cost"].to_numpy(dtype=np.float64), 4)
            df["operational_cost"] = np.round(
                df["holding_cost"].to_numpy(dtype=np.float64)
                + df["underage_cost"].to_numpy(dtype=np.float64)
                + df["spoilage_cost"].to_numpy(dtype=np.float64),
                4,
            )
            df["net_profit"] = np.round(
                df["revenue"] + salvage_rev - df["purchase_spend"] - df["holding_cost"] - df["shortage_cost"], 4
            )
            df["accrual_profit"] = np.round(
                df["revenue"]
                - df["cogs_sold"]
                - df["holding_cost"]
                - df["shortage_cost"]
                - df["spoilage_cost"],
                4,
            )

        if w_periods > 0 and n_periods > 0:
            eval_start_period = periods[w_periods]
            is_warmup_row = (df[period_col] < eval_start_period).to_numpy()
            warmup_df: pd.DataFrame | None = df.loc[is_warmup_row].reset_index(drop=True)
            eval_df = df.loc[~is_warmup_row].reset_index(drop=True)
            d_eval = demand_mat[:, w_periods:]
            s_eval = sold[:, w_periods:]
            imm_s_eval = immediate_sold[:, w_periods:]
            l_eval = lost_sales[:, w_periods:]
            o_eval = order_placed[:, w_periods:]
            a_eval = arrivals_out[:, w_periods:]
            t_eval = target_mat[:, w_periods:]
            e_eval = expired_mat[:, w_periods:]
            c_eval = closing_inv[:, w_periods:]
            oh_eval = on_hand_before_demand[:, w_periods:]
            it_eval = in_transit_end[:, w_periods:]
            n_eval_periods = n_periods - w_periods
        else:
            warmup_df = None
            eval_df = df
            d_eval = demand_mat
            s_eval = sold
            imm_s_eval = immediate_sold
            l_eval = lost_sales
            o_eval = order_placed
            a_eval = arrivals_out
            t_eval = target_mat
            e_eval = expired_mat
            c_eval = closing_inv
            oh_eval = on_hand_before_demand
            it_eval = in_transit_end
            n_eval_periods = n_periods

        summary_df = compute_simulation_kpis(
            eval_df, group_cols=None, item_id_cols=item_id_cols, period_col=period_col
        )
        # Fast vectorized per-item KPI summary directly from the (n_items, n_eval_periods) trajectory matrices:
        has_econ = all(
            c in eval_df.columns
            for c in ("revenue", "purchase_spend", "holding_cost", "shortage_cost", "net_profit")
        )
        tot_d_item = d_eval.sum(axis=1)
        tot_s_item = s_eval.sum(axis=1)
        tot_imm_s_item = imm_s_eval.sum(axis=1)
        tot_l_item = l_eval.sum(axis=1)
        tot_o_item = o_eval.sum(axis=1)
        tot_a_item = a_eval.sum(axis=1)
        tot_e_item = e_eval.sum(axis=1)
        waste_denom_item = tot_s_item.astype(np.float64) + tot_e_item.astype(np.float64)
        waste_item = np.where(waste_denom_item > 0.0, tot_e_item.astype(np.float64) / np.where(waste_denom_item > 0.0, waste_denom_item, 1.0), 0.0)
        fr_item = np.where(tot_d_item > 0, tot_imm_s_item / np.where(tot_d_item > 0, tot_d_item, 1.0), 1.0)
        so_item = (l_eval > stockout_eps).mean(axis=1) if n_eval_periods > 0 else np.zeros(n_items, dtype=np.float64)
        csl_item = 1.0 - so_item
        avg_t_item = t_eval.mean(axis=1) if n_eval_periods > 0 else np.zeros(n_items, dtype=np.float64)
        avg_c_item = c_eval.mean(axis=1) if n_eval_periods > 0 else np.zeros(n_items, dtype=np.float64)
        avg_oh_item = oh_eval.mean(axis=1) if n_eval_periods > 0 else np.zeros(n_items, dtype=np.float64)
        avg_it_item = it_eval.mean(axis=1) if n_eval_periods > 0 else np.zeros(n_items, dtype=np.float64)
        turn_item = np.where(avg_c_item > 0.0, tot_s_item / np.where(avg_c_item > 0.0, avg_c_item, 1.0), np.nan)

        summary_cols_keep = list(
            dict.fromkeys(
                [
                    *item_id_cols,
                    *[
                        c
                        for c in ("demand_regime", "demand_regime_name", "velocity_tier", "cat_id")
                        if c in items_df.columns
                    ],
                ]
            )
        )
        item_summary_df = items_df[summary_cols_keep].copy()
        item_summary_df["n_items"] = 1
        item_summary_df["n_periods"] = int(n_eval_periods)
        item_summary_df["n_item_periods"] = int(n_eval_periods)
        item_summary_df["n_days"] = int(n_eval_periods)
        item_summary_df["n_item_days"] = int(n_eval_periods)
        if resolved_qdtype == "float":
            item_summary_df["total_demand"] = np.round(tot_d_item.astype(np.float64), 4)
            item_summary_df["total_sold"] = np.round(tot_s_item.astype(np.float64), 4)
            item_summary_df["total_immediate_sold"] = np.round(tot_imm_s_item.astype(np.float64), 4)
            item_summary_df["total_lost_sales"] = np.round(tot_l_item.astype(np.float64), 4)
            item_summary_df["total_ordered"] = np.round(tot_o_item.astype(np.float64), 4)
            item_summary_df["total_arrivals"] = np.round(tot_a_item.astype(np.float64), 4)
            item_summary_df["total_expired"] = np.round(tot_e_item.astype(np.float64), 4)
        else:
            item_summary_df["total_demand"] = tot_d_item.astype(np.int64)
            item_summary_df["total_sold"] = tot_s_item.astype(np.int64)
            item_summary_df["total_immediate_sold"] = tot_imm_s_item.astype(np.int64)
            item_summary_df["total_lost_sales"] = tot_l_item.astype(np.int64)
            item_summary_df["total_ordered"] = tot_o_item.astype(np.int64)
            item_summary_df["total_arrivals"] = tot_a_item.astype(np.int64)
            item_summary_df["total_expired"] = tot_e_item.astype(np.int64)
        item_summary_df["waste_rate"] = np.round(waste_item, 4)
        item_summary_df["fill_rate"] = np.round(fr_item, 4)
        item_summary_df["cycle_service_level"] = np.round(csl_item, 4)
        item_summary_df["stockout_frequency"] = np.round(so_item, 4)
        item_summary_df["avg_target_inventory"] = np.round(avg_t_item, 2)
        item_summary_df["avg_closing_inv"] = np.round(avg_c_item, 2)
        item_summary_df["avg_on_hand"] = np.round(avg_oh_item, 2)
        item_summary_df["avg_in_transit"] = np.round(avg_it_item, 2)
        item_summary_df["inventory_turnover"] = np.round(turn_item, 4)
        if has_econ:
            rev_item = eval_df["revenue"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
            pur_item = eval_df["purchase_spend"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
            hld_item = eval_df["holding_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
            sht_item = eval_df["shortage_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
            spl_item = (
                eval_df["spoilage_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                if "spoilage_cost" in eval_df.columns
                else np.zeros(n_items, dtype=np.float64)
            )
            prf_item = eval_df["net_profit"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
            item_summary_df["total_revenue"] = np.round(rev_item, 2)
            item_summary_df["total_purchase_cost"] = np.round(pur_item, 2)
            item_summary_df["total_holding_cost"] = np.round(hld_item, 2)
            item_summary_df["total_shortage_cost"] = np.round(sht_item, 2)
            item_summary_df["total_spoilage_cost"] = np.round(spl_item, 2)
            item_summary_df["total_profit"] = np.round(prf_item, 2)
            item_summary_df["profit_margin_pct"] = np.round(
                np.where(rev_item > 0.0, 100.0 * prf_item / np.where(rev_item > 0.0, rev_item, 1.0), np.nan), 2
            )
            if "operational_cost" in eval_df.columns:
                cogs_item = eval_df["cogs_sold"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                lmc_item = eval_df["lost_margin_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                und_item = eval_df["underage_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                opc_item = eval_df["operational_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                aprf_item = eval_df["accrual_profit"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                item_summary_df["total_cogs_sold"] = np.round(cogs_item, 2)
                item_summary_df["total_lost_margin_cost"] = np.round(lmc_item, 2)
                item_summary_df["total_underage_cost"] = np.round(und_item, 2)
                item_summary_df["total_operational_cost"] = np.round(opc_item, 2)
                item_summary_df["total_accrual_profit"] = np.round(aprf_item, 2)
        group_summary_df = (
            compute_simulation_kpis(eval_df, group_cols=group_cols, item_id_cols=item_id_cols, period_col=period_col)
            if group_cols
            else None
        )

        mc_summary_df = None
        if n_mc_simulations > 1:
            u_cube = rng.random((int(n_mc_simulations), n_items, n_periods), dtype=np.float64)
            if use_custom_sl_policy:
                n_s = int(n_mc_simulations)
                tot_s = np.empty((n_s, n_items), dtype=np_qdtype)
                tot_imm_s = np.empty((n_s, n_items), dtype=np_qdtype)
                tot_l = np.empty((n_s, n_items), dtype=np_qdtype)
                tot_o = np.empty((n_s, n_items), dtype=np_qdtype)
                tot_e = np.empty((n_s, n_items), dtype=np_qdtype)
                sum_c = np.empty((n_s, n_items), dtype=np_qdtype)
                so_periods = np.empty((n_s, n_items), dtype=np.int64)
                for s_idx in range(n_s):
                    lt_sim = _sample_lead_times_numba(pmfs, mins, bin_sizes, item_lt_idx, u_cube[s_idx])
                    (
                        _op,
                        _ar,
                        _ohb,
                        _itb,
                        _ip,
                        o_sim,
                        s_sim,
                        l_sim,
                        e_sim,
                        c_sim,
                        _ite,
                    ) = _simulate_trajectory_custom_shelf_policy(
                        demand_mat,
                        target_mat,
                        lt_sim,
                        init_oh,
                        self.cycle_time,
                        self.allow_backlog,
                        moq_vec,
                        mult_vec,
                        rop_vec,
                        has_rop,
                        eff_moq_mode_code,
                        eff_pack_round_code,
                        shelf_life_vec,
                        max_shelf_life,
                        stockout_eps,
                        eff_sl_policy,
                    )
                    tot_s[s_idx] = s_sim[:, w_periods:].sum(axis=1)
                    imm_sim = d_eval - np.minimum(d_eval, l_sim[:, w_periods:])
                    tot_imm_s[s_idx] = imm_sim.sum(axis=1)
                    tot_l[s_idx] = l_sim[:, w_periods:].sum(axis=1)
                    tot_o[s_idx] = o_sim[:, w_periods:].sum(axis=1)
                    tot_e[s_idx] = e_sim[:, w_periods:].sum(axis=1)
                    sum_c[s_idx] = c_sim[:, w_periods:].sum(axis=1)
                    so_periods[s_idx] = (l_sim[:, w_periods:] > stockout_eps).sum(axis=1)
            else:
                tot_s, tot_imm_s, tot_l, tot_o, tot_e, sum_c, so_periods = _simulate_inventory_mc_ext_numba(
                    demand_mat,
                    target_mat,
                    pmfs,
                    mins,
                    bin_sizes,
                    item_lt_idx,
                    init_oh,
                    u_cube,
                    self.cycle_time,
                    self.allow_backlog,
                    w_periods,
                    moq_vec,
                    mult_vec,
                    rop_vec,
                    has_rop,
                    eff_moq_mode_code,
                    eff_pack_round_code,
                    shelf_life_vec,
                    max_shelf_life,
                    stockout_eps,
                )
            total_dem_all = float(d_eval.sum())
            sim_fill_rates = (
                tot_imm_s.sum(axis=1) / total_dem_all
                if total_dem_all > 0.0
                else np.ones(int(n_mc_simulations), dtype=np.float64)
            )
            sim_stockout_freq = so_periods.sum(axis=1) / float(max(1, n_items * n_eval_periods))
            sim_avg_inv = sum_c.sum(axis=1) / float(max(1, n_items * n_eval_periods))
            sim_tot_ordered = tot_o.sum(axis=1)
            sim_tot_expired = tot_e.sum(axis=1)
            mc_metrics = [
                ("fill_rate", sim_fill_rates),
                ("cycle_service_level", 1.0 - sim_stockout_freq),
                ("stockout_frequency", sim_stockout_freq),
                ("avg_closing_inv", sim_avg_inv),
                ("total_ordered", sim_tot_ordered),
            ]
            if max_shelf_life > 0:
                mc_metrics.append(("total_expired", sim_tot_expired))
            mc_summary_df = pd.DataFrame({
                "metric": [m_name for m_name, _ in mc_metrics],
                "mean": [float(np.mean(arr)) for _, arr in mc_metrics],
                "std": [float(np.std(arr)) for _, arr in mc_metrics],
                "p05": [float(np.quantile(arr, 0.05)) for _, arr in mc_metrics],
                "p95": [float(np.quantile(arr, 0.95)) for _, arr in mc_metrics],
            })

        logger.info(
            "Inventory simulation finished in %.2fs | Fill Rate=%.2f%%, Stockout Freq=%.2f%%, Avg Closing Inv=%.2f",
            time.perf_counter() - t0,
            100.0 * float(summary_df["fill_rate"].iloc[0]),
            100.0 * float(summary_df["stockout_frequency"].iloc[0]),
            float(summary_df["avg_closing_inv"].iloc[0]),
        )
        return InventorySimulationResult(
            trajectory_df=eval_df,
            summary_df=summary_df,
            item_summary_df=item_summary_df,
            group_summary_df=group_summary_df,
            mc_summary_df=mc_summary_df,
            item_id_cols=item_id_cols,
            period_col=period_col,
            warmup_trajectory_df=warmup_df,
            warmup_periods=w_periods,
            quantity_dtype=resolved_qdtype,
        )

def simulate_inventory(
    predictions_df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int = 1,
    lead_time_keys: list[str] | None = None,
    cycle_time: int = 1,
    policy: str | ReplenishmentPolicy = "auto",
    service_level: float | dict[Any, float] | None = 0.95,
    budget: float | dict[Any, float] | None = None,
    initial_inventory: str | int | float | np.ndarray = "target_period_0",
    warmup_periods: int | str = 0,
    lead_times: np.ndarray | None = None,
    lead_time_mode: str = "sample",
    allow_backlog: bool = False,
    holding_cost_per_unit: float | str = 0.0,
    holding_cost_rate: float = 0.0,
    item_id_cols: list[str] | None = None,
    ts_id_cols: list[str] | None = None,
    period_col: str = "day",
    demand_col: str = "target_t_plus_0",
    target_col: str = "target_inventory",
    group_cols: list[str] | None = None,
    n_mc_simulations: int = 0,
    random_seed: int = 42,
    random_state: int | None = None,
    quantile_rounding: str | dict[Any, str] | None = None,
    history: pd.DataFrame | None = None,
    kings_window: int = 56,
    kings_method: str = "trailing",
    kings_rounding: str | dict[Any, str] | None = None,
    forecast_cols: list[str] | tuple[str, ...] | None = None,
    forecast_prefix: str = "target_t_plus_",
    forecast_suffix: str = "_mu",
    freq: str | Any = "D",
    holding_cost_rate_unit: str = "period",
    seasonal_period: int | None = None,
    quantity_dtype: str = "int",
    min_order_qty: int | float | str = 0,
    order_multiple: int | float | str = 0,
    reorder_point: int | float | str | None = None,
    *,
    moq_mode: str = "top_up",
    case_pack: int | float | str | None = None,
    case_pack_rounding: str = "ceil",
    shelf_life: int | str | None = None,
    shelf_life_policy: str | ShelfLifeDepletionPolicy | Callable[[np.ndarray, int | float], int | float] | None = "fifo",
    warmup_days: int | str | None = None,
) -> InventorySimulationResult:
    """
    Functional convenience wrapper around `InventorySimulator(...).run(predictions_df, ...)`.

    Accepts either a composable :class:`ReplenishmentPolicy` object (`policy=QuantilePolicy(...)`,
    `policy=ForecastKingsPolicy(...)`, `policy=NewsvendorPolicy(...)`) or a legacy string name,
    and supports both integer (`quantity_dtype="int"`) and continuous (`quantity_dtype="float"`
    or `"auto"`) simulation physics, order-quantity MOQ (`moq_mode`), case packs (`case_pack` /
    `order_multiple`), and finite shelf life (`shelf_life` with default FIFO depletion and pluggable
    `shelf_life_policy`).
    """
    eff_warmup = _parse_warmup_spec(warmup_days if warmup_days is not None else warmup_periods)
    simulator = InventorySimulator(
        lead_time=lead_time,
        lead_time_keys=lead_time_keys,
        cycle_time=cycle_time,
        lead_time_mode=lead_time_mode,
        initial_inventory=initial_inventory,
        warmup_periods=eff_warmup,
        allow_backlog=allow_backlog,
        holding_cost_per_unit=holding_cost_per_unit,
        holding_cost_rate=holding_cost_rate,
        random_seed=random_seed,
        random_state=random_state,
        freq=freq,
        holding_cost_rate_unit=holding_cost_rate_unit,
        quantity_dtype=quantity_dtype,
        min_order_qty=min_order_qty,
        order_multiple=order_multiple,
        reorder_point=reorder_point,
        moq_mode=moq_mode,
        case_pack=case_pack,
        case_pack_rounding=case_pack_rounding,
        shelf_life=shelf_life,
        shelf_life_policy=shelf_life_policy,
    )
    return simulator.run(
        predictions_df=predictions_df,
        item_id_cols=item_id_cols or ts_id_cols,
        period_col=period_col,
        demand_col=demand_col,
        target_col=target_col,
        policy=policy,
        service_level=service_level,
        budget=budget,
        group_cols=group_cols,
        n_mc_simulations=n_mc_simulations,
        quantile_rounding=quantile_rounding,
        history=history,
        kings_window=kings_window,
        kings_method=kings_method,
        kings_rounding=kings_rounding,
        forecast_cols=forecast_cols,
        forecast_prefix=forecast_prefix,
        forecast_suffix=forecast_suffix,
        warmup_periods=eff_warmup,
        lead_times=lead_times,
        seasonal_period=seasonal_period,
        quantity_dtype=quantity_dtype,
        min_order_qty=min_order_qty,
        order_multiple=order_multiple,
        reorder_point=reorder_point,
        moq_mode=moq_mode,
        case_pack=case_pack,
        case_pack_rounding=case_pack_rounding,
        shelf_life=shelf_life,
        shelf_life_policy=shelf_life_policy,
    )
