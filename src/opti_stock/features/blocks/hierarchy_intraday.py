"""Hierarchy aggregation and sub-daily intraday feature blocks."""
from __future__ import annotations

from typing import Any, ClassVar, Sequence

import numpy as np
import pandas as pd

from opti_stock.features.blocks.grid import (
    FeatureBlock,
    PanelGrid,
    PeriodGrid,
    _attach,
    _unwrap,
    register_block,
)
from opti_stock.time_granularity import parse_time_granularity


@register_block
class HierarchyBlock(FeatureBlock):
    """
    Hierarchy-level demand features at the origin (trailing windows ``[t - w, t - 1]``).

    For each ``level_col`` (must be one of ``ts_id_cols``, e.g. ``cat_id`` / ``dept_id``) and window ``w``:
    ``<level>_rolling_mean_<w>`` (``log1p`` mean demand per series in the group),
    ``<level>_share_<w>`` (series demand / group demand) and, for consecutive windows,
    ``<level>_growth_<s>_<l>`` (``log1p(mean_s) - log1p(mean_l)``).
    """

    kind: ClassVar[str] = "hierarchy"
    grid_resolution: ClassVar[str] = "period"

    def __init__(self, level_cols: Sequence[str] = ("cat_id",), windows: Sequence[int] = (28,), **kwargs: Any):
        super().__init__(**kwargs)
        self.level_cols = list(level_cols)
        self.windows = [int(w) for w in windows]

    def params(self) -> dict[str, Any]:
        return {"level_cols": list(self.level_cols), "windows": list(self.windows)}

    def compute(self, ts: Any, grid: PanelGrid) -> list[str]:
        created: list[str] = []
        for level in self.level_cols:
            if level not in grid.series_keys.columns:
                raise KeyError(f"Hierarchy level '{level}' must be one of ts_id_cols {list(grid.series_keys.columns)}")
            _, g_idx = np.unique(grid.series_keys[level].astype(str).to_numpy(), return_inverse=True)
            n_groups = int(g_idx.max()) + 1
            g_size = np.bincount(g_idx, minlength=n_groups).astype(np.float64)
            g_prefix = np.zeros((n_groups, grid.n_dates + 1))
            np.add.at(g_prefix, g_idx, grid.prefix)
            means: dict[int, np.ndarray] = {}
            for w in self.windows:
                lo, hi = grid.trailing(w)
                cnt = np.maximum(hi - lo, 1)
                g_sum = g_prefix[:, hi] - g_prefix[:, lo]
                s_sum = grid.prefix[:, hi] - grid.prefix[:, lo]
                g_mean = g_sum / cnt[None, :] / g_size[:, None]
                means[w] = g_mean
                created += _attach(ts, grid, f"{level}_rolling_mean_{w}", np.log1p(g_mean), g_idx[grid.row_series], False, False)
                share = np.divide(s_sum, g_sum[g_idx], out=np.zeros_like(s_sum), where=g_sum[g_idx] > 0)
                created += _attach(ts, grid, f"{level}_share_{w}", share, grid.row_series, False, False)
            ws = sorted(set(self.windows))
            for a, b in zip(ws[:-1], ws[1:]):
                growth = np.log1p(means[a]) - np.log1p(means[b])
                created += _attach(ts, grid, f"{level}_growth_{a}_{b}", growth, g_idx[grid.row_series], False, False)
        return created

def _attach_strided_slot_means(
    ts: Any,
    grid: PeriodGrid,
    stride: int,
    windows: list[int],
    prefix_name: str,
    unit_suffix: str,
    align: bool,
    log1p: bool,
) -> list[str]:
    """
    Attach leak-free trailing same-slot means across ``windows`` cycles of ``stride`` periods.

    For row ``i`` at origin tick ``c0`` targeting horizon ``h`` (tick ``c0 + h``), averages up to
    ``w`` past observed occurrences ``last_tick - m * stride`` where
    ``last_tick = c0 + (h % stride) - stride <= c0 - 1`` is strictly prior to ``c0`` and matches
    ``(c0 + h) % stride``.
    """
    if not windows or stride < 1:
        return []
    n_series = grid.n_series
    n_ticks = grid.n_dates
    n_cycles = (n_ticks + stride - 1) // stride
    padded_len = n_cycles * stride

    obs_mask = grid.observed & (np.arange(n_ticks) <= grid.last_observed)
    dem_pad = np.zeros((n_series, padded_len), dtype=np.float64)
    dem_pad[:, :n_ticks] = np.where(obs_mask[None, :], grid.demand, 0.0)
    obs_pad = np.zeros(padded_len, dtype=np.float64)
    obs_pad[:n_ticks] = obs_mask.astype(np.float64)

    dem_csum = np.zeros((n_series, n_cycles + 1, stride), dtype=np.float64)
    np.cumsum(dem_pad.reshape(n_series, n_cycles, stride), axis=1, out=dem_csum[:, 1:, :])
    obs_csum = np.zeros((n_cycles + 1, stride), dtype=np.float64)
    np.cumsum(obs_pad.reshape(n_cycles, stride), axis=0, out=obs_csum[1:, :])

    horizons = list(range(grid.horizon)) if (align and grid.horizon > 0) else [0]
    row_s = grid.row_series
    c0 = grid.row_date
    new_cols: dict[str, np.ndarray] = {}
    created: list[str] = []

    for w in windows:
        w_int = int(w)
        base = f"{prefix_name}_{w_int}{unit_suffix}"
        for h in horizons:
            last_tick = c0 + (int(h) % stride) - stride
            valid = last_tick >= 0
            safe_tick = np.where(valid, last_tick, 0)
            slot = safe_tick % stride
            cyc_hi = np.where(valid, np.minimum((safe_tick // stride) + 1, n_cycles), 0)
            cyc_lo = np.where(valid, np.maximum(cyc_hi - w_int, 0), 0)

            tot = dem_csum[row_s, cyc_hi, slot] - dem_csum[row_s, cyc_lo, slot]
            cnt = obs_csum[cyc_hi, slot] - obs_csum[cyc_lo, slot]
            arr = np.divide(tot, cnt, out=np.zeros_like(tot), where=cnt > 0.0)
            if log1p:
                arr = np.log1p(np.maximum(arr, 0.0))

            col = base if h == 0 else f"{base}_lag_minus_{h}"
            new_cols[col] = arr.astype(np.float32)
            ts.feature_cols.append(col)
            if align:
                ts.target_horizon_map[col] = h
                if h > 0:
                    ts.future_lead_horizon_map[col] = h
            created.append(col)

    drop = [c for c in new_cols if c in ts.df.columns]
    if drop:
        ts.df = ts.df.drop(columns=drop)
    if new_cols:
        ts.df = pd.concat([ts.df, pd.DataFrame(new_cols, index=ts.df.index)], axis=1)
    return created

@register_block
class IntradayFeatureBlock(FeatureBlock):
    """
    Intraday calendar, cyclical Fourier, operating-hours, and target-slot-aligned historical
    profile features for sub-daily panels (e.g. ``freq="h"``, ``"30min"``, ``"15min"``).

    Complements the daily calendar / annual-lag / festival-lift blocks so models jointly see:
    - **Daily level & event context** (:class:`CalendarFeatureBlock`, :class:`AnnualLagBlock`,
      :class:`EventLiftBlock`), and
    - **Diurnal shape & same-slot baselines** (:class:`IntradayFeatureBlock`):
      ``hour_of_day`` (and ``minute_of_hour`` when step < 1h), diurnal harmonics ``tod_sin_k`` /
      ``tod_cos_k``, weekly diurnal harmonics ``tow_sin_k`` / ``tow_cos_k``, optional
      ``is_active_hour``, trailing ``w``-day same-slot-of-day means ``slot_mean_<w>d``, and
      trailing ``m``-week same-weekday-and-slot means ``weekslot_mean_<m>w``.
    """

    kind: ClassVar[str] = "intraday"
    grid_resolution: ClassVar[str] = "period"

    def __init__(
        self,
        fourier_order: int = 2,
        weekly_fourier_order: int = 1,
        include_hour: bool = True,
        categorical_hour: bool = True,
        include_slot: bool = False,
        active_hours: Sequence[int] | None = None,
        same_slot_windows: Sequence[int] = (7, 28),
        same_weekslot_weeks: Sequence[int] = (4,),
        align_to_target_horizon: bool = True,
        log1p: bool = True,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if active_hours is not None and len(active_hours) != 2:
            raise ValueError("'active_hours' must be a (start_hour, end_hour) pair in 0..24.")
        self.fourier_order = int(fourier_order)
        self.weekly_fourier_order = int(weekly_fourier_order)
        self.include_hour = bool(include_hour)
        self.categorical_hour = bool(categorical_hour)
        self.include_slot = bool(include_slot)
        self.active_hours = [int(active_hours[0]), int(active_hours[1])] if active_hours is not None else None
        self.same_slot_windows = [int(w) for w in same_slot_windows]
        self.same_weekslot_weeks = [int(w) for w in same_weekslot_weeks]
        self.align_to_target_horizon = bool(align_to_target_horizon)
        self.log1p = bool(log1p)

    def params(self) -> dict[str, Any]:
        return {
            "fourier_order": self.fourier_order,
            "weekly_fourier_order": self.weekly_fourier_order,
            "include_hour": self.include_hour,
            "categorical_hour": self.categorical_hour,
            "include_slot": self.include_slot,
            "active_hours": list(self.active_hours) if self.active_hours is not None else None,
            "same_slot_windows": list(self.same_slot_windows),
            "same_weekslot_weeks": list(self.same_weekslot_weeks),
            "align_to_target_horizon": self.align_to_target_horizon,
            "log1p": self.log1p,
        }

    def compute(self, ts: Any, grid: PeriodGrid) -> list[str]:
        if not isinstance(grid, PeriodGrid) or not grid.granularity.is_subdaily:
            raise ValueError(
                f"IntradayFeatureBlock requires a sub-daily panel frequency (e.g. freq='h' or '30min'), "
                f"got freq={getattr(ts, 'freq', 'D')!r}."
            )
        align = self.align_to_target_horizon
        ts_idx = grid.timestamps
        sec = grid.epoch_seconds
        step_s = int(grid.step_seconds or 3600)
        steps_day = grid.granularity.steps_per_day_int
        created: list[str] = []

        hour = ts_idx.hour.to_numpy()
        if self.include_hour:
            h_mat = (hour.astype(object) if self.categorical_hour else hour.astype(np.float64))[None, :]
            created += _attach(ts, grid, "hour_of_day", h_mat, None, align, self.categorical_hour)

        if step_s < 3600:
            minute = ts_idx.minute.to_numpy().astype(np.float64)[None, :]
            created += _attach(ts, grid, "minute_of_hour", minute, None, align, False)

        if self.include_slot:
            slot = ((sec % 86400) // step_s)
            s_mat = (slot.astype(object) if self.categorical_hour else slot.astype(np.float64))[None, :]
            created += _attach(ts, grid, "slot_of_day", s_mat, None, align, self.categorical_hour)

        if self.active_hours is not None:
            h_lo, h_hi = self.active_hours
            if h_lo <= h_hi:
                is_act = ((hour >= h_lo) & (hour < h_hi)).astype(np.float64)
            else:
                is_act = ((hour >= h_lo) | (hour < h_hi)).astype(np.float64)
            created += _attach(ts, grid, "is_active_hour", is_act[None, :], None, align, False)

        sec_of_day = (sec % 86400).astype(np.float64)
        for k in range(1, self.fourier_order + 1):
            ang = 2.0 * np.pi * float(k) * sec_of_day / 86400.0
            created += _attach(ts, grid, f"tod_sin_{k}", np.sin(ang)[None, :], None, align, False)
            created += _attach(ts, grid, f"tod_cos_{k}", np.cos(ang)[None, :], None, align, False)

        dow = ts_idx.day_of_week.to_numpy().astype(np.float64)
        sec_of_week = dow * 86400.0 + sec_of_day
        for k in range(1, self.weekly_fourier_order + 1):
            w_ang = 2.0 * np.pi * float(k) * sec_of_week / (7.0 * 86400.0)
            created += _attach(ts, grid, f"tow_sin_{k}", np.sin(w_ang)[None, :], None, align, False)
            created += _attach(ts, grid, f"tow_cos_{k}", np.cos(w_ang)[None, :], None, align, False)

        if self.same_slot_windows:
            created += _attach_strided_slot_means(
                ts, grid, steps_day, self.same_slot_windows, "slot_mean", "d", align, self.log1p
            )
        if self.same_weekslot_weeks:
            created += _attach_strided_slot_means(
                ts, grid, 7 * steps_day, self.same_weekslot_weeks, "weekslot_mean", "w", align, self.log1p
            )
        return created
