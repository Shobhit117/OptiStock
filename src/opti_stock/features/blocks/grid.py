"""FeatureBlock ABC, block registry, and dense PanelGrid / PeriodGrid helpers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Sequence

import numpy as np
import pandas as pd

from opti_stock.features.calendar_dimension import (
    ANCHOR_CONTEXT_CATEGORICAL,
    CalendarDimension,
)
from opti_stock.time_granularity import TimeGranularity, parse_time_granularity


_BLOCK_REGISTRY: dict[str, type["FeatureBlock"]] = {}

def register_block(cls: type["FeatureBlock"]) -> type["FeatureBlock"]:
    _BLOCK_REGISTRY[cls.kind] = cls
    return cls

def feature_block_from_config(config: dict[str, Any]) -> "FeatureBlock":
    """Rebuilds a feature block from :meth:`FeatureBlock.to_config` output."""
    kind = config["kind"]
    if kind not in _BLOCK_REGISTRY:
        raise KeyError(f"Unknown feature block kind '{kind}'. Registered: {sorted(_BLOCK_REGISTRY)}")
    return _BLOCK_REGISTRY[kind].from_config(config)

def _unwrap(series: pd.Series) -> pd.Series:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.astype(series.cat.categories.dtype)
    return series

class PeriodDateMapper:
    """
    Maps panel periods to calendar dates and (for sub-daily / multi-day frequencies) exact timestamps.

    Datetime periods map to themselves. Integer periods (e.g. M5 ``day`` or hourly ``hour_id``) are
    mapped through a linear relation learned once from a calendar table containing both the period
    column and a date/timestamp column, so inference does not need the calendar table to extend into
    the future.
    """

    def __init__(
        self,
        is_datetime: bool,
        origin_period: int | None = None,
        origin_date: str | None = None,
        freq: str = "D",
        origin_timestamp: str | None = None,
        step_seconds: int | None = None,
    ):
        self.is_datetime = bool(is_datetime)
        self.origin_period = origin_period
        self.origin_date = origin_date
        self.freq = parse_time_granularity(freq).freq
        self.origin_timestamp = origin_timestamp
        self.step_seconds = int(step_seconds) if step_seconds is not None else None

    @classmethod
    def fit(cls, ts: Any, calendar_df: pd.DataFrame | None, date_col: str = "date") -> "PeriodDateMapper":
        gran: TimeGranularity = getattr(ts, "granularity", None) or parse_time_granularity(getattr(ts, "freq", "D"))
        periods = _unwrap(ts.raw_df[ts.period_col])
        if pd.api.types.is_datetime64_any_dtype(periods):
            return cls(True, freq=gran.freq)
        if gran.is_step and calendar_df is None:
            p0 = int(pd.to_numeric(periods, errors="coerce").min())
            return cls(False, p0, "1970-01-01", freq="step", origin_timestamp="1970-01-01T00:00:00", step_seconds=86400)
        if calendar_df is None or date_col not in calendar_df.columns or ts.period_col not in calendar_df.columns:
            raise ValueError(
                f"Integer periods need a calendar_df with '{ts.period_col}' and '{date_col}' columns to map periods to dates"
            )
        cal = calendar_df[[ts.period_col, date_col]].dropna().drop_duplicates().sort_values(ts.period_col)
        p = cal[ts.period_col].to_numpy(dtype=np.int64)
        if gran.is_daily:
            d = pd.to_datetime(cal[date_col]).dt.normalize().to_numpy(dtype="datetime64[D]").astype(np.int64)
            offset = d - p
            if len(np.unique(offset)) != 1:
                raise ValueError("Period -> date mapping is not a daily linear relation (date = origin + period)")
            p0 = int(p.min())
            d0 = pd.Timestamp(int(offset[0]) + p0, unit="D").strftime("%Y-%m-%d")
            return cls(False, p0, d0)

        ts_dt = pd.to_datetime(cal[date_col])
        sec = ts_dt.to_numpy(dtype="datetime64[s]").astype(np.int64)
        if len(p) >= 2:
            dp = np.diff(p)
            dsec = np.diff(sec)
            if (dp > 0).all() and (dsec > 0).all() and (dsec % dp == 0).all():
                steps = dsec // dp
                if len(np.unique(steps)) == 1:
                    step_s = int(steps[0])
                    p0 = int(p[0])
                    ts0 = pd.Timestamp(int(sec[0]), unit="s").isoformat()
                    d0 = pd.Timestamp(int(sec[0]), unit="s").strftime("%Y-%m-%d")
                    return cls(False, p0, d0, freq=gran.freq, origin_timestamp=ts0, step_seconds=step_s)

        if gran.step_seconds is not None:
            step_s = int(gran.step_seconds)
            p0 = int(p.min())
            d_norm = ts_dt.dt.normalize().to_numpy(dtype="datetime64[D]").astype(np.int64)
            d0_int = int(d_norm[np.argmin(p)])
            s0 = d0_int * 86400
            implied_days = np.floor_divide(s0 + (p - p0) * step_s, 86400)
            if np.array_equal(implied_days, d_norm):
                ts0 = pd.Timestamp(s0, unit="s").isoformat()
                d0 = pd.Timestamp(d0_int, unit="D").strftime("%Y-%m-%d")
                return cls(False, p0, d0, freq=gran.freq, origin_timestamp=ts0, step_seconds=step_s)

        raise ValueError(f"Period -> timestamp mapping in calendar_df is not linear for freq={gran.freq!r}")

    def to_epoch_seconds(self, periods: pd.Series | np.ndarray) -> np.ndarray:
        values = _unwrap(pd.Series(periods)) if not isinstance(periods, pd.Series) else _unwrap(periods)
        if self.is_datetime:
            return pd.DatetimeIndex(values).to_numpy(dtype="datetime64[s]").astype(np.int64)
        if self.origin_timestamp is not None and self.step_seconds is not None:
            s0 = int(pd.Timestamp(self.origin_timestamp).to_datetime64().astype("datetime64[s]").astype(np.int64))
            return s0 + (values.to_numpy(dtype=np.int64) - int(self.origin_period)) * int(self.step_seconds)
        return self.to_day_int(values) * 86400

    def to_day_int(self, periods: pd.Series | np.ndarray) -> np.ndarray:
        values = _unwrap(pd.Series(periods)) if not isinstance(periods, pd.Series) else _unwrap(periods)
        if self.is_datetime:
            return pd.DatetimeIndex(values).normalize().to_numpy(dtype="datetime64[D]").astype(np.int64)
        if self.origin_timestamp is not None and self.step_seconds is not None:
            return np.floor_divide(self.to_epoch_seconds(values), 86400)
        d0 = pd.Timestamp(self.origin_date).to_datetime64().astype("datetime64[D]").astype(np.int64)
        return values.to_numpy(dtype=np.int64) - int(self.origin_period) + int(d0)

    def to_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "is_datetime": self.is_datetime,
            "origin_period": self.origin_period,
            "origin_date": self.origin_date,
        }
        if self.freq != "D":
            cfg["freq"] = self.freq
        if self.origin_timestamp is not None:
            cfg["origin_timestamp"] = self.origin_timestamp
        if self.step_seconds is not None:
            cfg["step_seconds"] = self.step_seconds
        return cfg

class PeriodGrid:
    """
    Dense ``series x period`` view at the panel's native time unit (e.g. hourly, 15-min, daily, weekly).

    Used by short-term / native-resolution blocks (:class:`DemandStatsBlock`, :class:`HierarchyBlock`,
    :class:`IntradayFeatureBlock`) so ``shift(1)`` and trailing windows operate in native periods.
    """

    def __init__(self, ts: Any, mapper: PeriodDateMapper, gran: TimeGranularity | None = None):
        self.granularity = gran or getattr(ts, "granularity", None) or parse_time_granularity(getattr(ts, "freq", mapper.freq))
        id_cols = list(ts.ts_id_cols)
        raw = ts.raw_df
        raw_keys = pd.DataFrame({c: _unwrap(raw[c]) for c in id_cols})
        self.series_keys = raw_keys.drop_duplicates().reset_index(drop=True)
        mi = pd.MultiIndex.from_frame(self.series_keys)
        raw_series = mi.get_indexer(pd.MultiIndex.from_frame(raw_keys))
        row_keys = pd.DataFrame({c: _unwrap(ts.df[c]) for c in id_cols})
        self.row_series = mi.get_indexer(pd.MultiIndex.from_frame(row_keys))
        if (self.row_series < 0).any():
            raise ValueError("Panel rows reference series missing from the raw history")

        self.horizon = int(ts.num_future_targets)
        self.n_series = len(self.series_keys)

        step_s = mapper.step_seconds if mapper.step_seconds is not None else self.granularity.step_seconds
        if step_s is not None and not self.granularity.is_step:
            self.step_seconds: int | None = int(step_s)
            raw_sec = mapper.to_epoch_seconds(raw[ts.period_col])
            row_sec = mapper.to_epoch_seconds(ts.df[ts.period_col])
            self.start_sec: int | None = int(raw_sec.min())
            raw_tick = (raw_sec - self.start_sec) // self.step_seconds
            row_tick = (row_sec - self.start_sec) // self.step_seconds
            self.start = 0
            self.last_observed = int(raw_tick.max())
            end_tick = int(max(raw_tick.max(), row_tick.max())) + max(self.horizon - 1, 0)
            self.n_dates = end_tick + 1
            self.row_date = row_tick
            self._epoch_seconds: np.ndarray | None = self.start_sec + np.arange(self.n_dates, dtype=np.int64) * self.step_seconds
        else:
            self.step_seconds = None
            self.start_sec = None
            base_periods = list(ts.periods)
            raw_p = _unwrap(raw[ts.period_col]).to_numpy()
            row_p = _unwrap(ts.df[ts.period_col]).to_numpy()
            raw_tick = np.searchsorted(np.asarray(base_periods), raw_p)
            row_tick = np.searchsorted(np.asarray(base_periods), row_p)
            self.start = 0
            self.last_observed = int(raw_tick.max())
            end_tick = int(max(raw_tick.max(), row_tick.max())) + max(self.horizon - 1, 0)
            self.n_dates = end_tick + 1
            self.row_date = row_tick
            if mapper.is_datetime and self.granularity.pandas_freq is not None and len(base_periods) > 0:
                extra = max(0, self.n_dates - len(base_periods))
                fut = (
                    list(pd.date_range(start=pd.Timestamp(base_periods[-1]), periods=extra + 1, freq=self.granularity.pandas_freq)[1:])
                    if extra > 0
                    else []
                )
                all_dt = pd.DatetimeIndex(list(base_periods) + fut)
                self._epoch_seconds = all_dt.to_numpy(dtype="datetime64[s]").astype(np.int64)
            else:
                self._epoch_seconds = None

        self.demand = np.zeros((self.n_series, self.n_dates), dtype=np.float64)
        dec_raw_col = f"{ts.var_col}_decensored"
        src_var_col = dec_raw_col if dec_raw_col in raw.columns else ts.var_col
        vals = pd.to_numeric(raw[src_var_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        np.add.at(self.demand, (raw_series, raw_tick), vals)
        self.observed = np.zeros(self.n_dates, dtype=bool)
        self.observed[np.unique(raw_tick)] = True
        self.prefix = np.zeros((self.n_series, self.n_dates + 1), dtype=np.float64)
        np.cumsum(self.demand, axis=1, out=self.prefix[:, 1:])

    @property
    def epoch_seconds(self) -> np.ndarray:
        if self._epoch_seconds is None:
            raise ValueError("PeriodGrid has no calendar timestamps (freq='step')")
        return self._epoch_seconds

    @property
    def timestamps(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime(self.epoch_seconds, unit="s"))

    def cols_for_horizon(self, h: int) -> np.ndarray:
        return np.clip(self.row_date + int(h), 0, self.n_dates - 1)

    def window_sum(self, lo: np.ndarray, hi: np.ndarray, weights_prefix: np.ndarray | None = None) -> np.ndarray:
        p = self.prefix if weights_prefix is None else weights_prefix
        lo_c = np.clip(lo, 0, self.n_dates)
        hi_c = np.clip(hi, 0, self.n_dates)
        return p[:, hi_c] - p[:, lo_c]

    def trailing(self, window: int) -> tuple[np.ndarray, np.ndarray]:
        hi = np.arange(self.n_dates)
        return np.maximum(hi - window, 0), hi

class PanelGrid:
    """
    Dense ``series x date`` (daily calendar resolution) view of a :class:`DiscreteTimeSeries`.

    Used by calendar, annual-anchor, and festival-lift blocks (:class:`CalendarFeatureBlock`,
    :class:`AnnualLagBlock`, :class:`EventLiftBlock`). Regardless of whether the panel's native
    step is sub-daily (``"h"``, ``"15min"``), daily (``"D"``), or super-daily (``"W"``, ``"MS"``),
    this grid always indexes contiguous calendar days ``[start, start + n_dates - 1]`` and maps
    each panel row + forecast horizon ``(row, h)`` onto its corresponding target calendar day(s).
    """

    def __init__(self, ts: Any, mapper: PeriodDateMapper, gran: TimeGranularity | None = None):
        self.granularity = gran or getattr(ts, "granularity", None) or parse_time_granularity(getattr(ts, "freq", mapper.freq))
        if self.granularity.is_step:
            raise ValueError("Calendar-based feature blocks cannot be used with unitless freq='step'.")
        id_cols = list(ts.ts_id_cols)
        raw = ts.raw_df
        raw_keys = pd.DataFrame({c: _unwrap(raw[c]) for c in id_cols})
        self.series_keys = raw_keys.drop_duplicates().reset_index(drop=True)
        mi = pd.MultiIndex.from_frame(self.series_keys)
        raw_series = mi.get_indexer(pd.MultiIndex.from_frame(raw_keys))
        row_keys = pd.DataFrame({c: _unwrap(ts.df[c]) for c in id_cols})
        self.row_series = mi.get_indexer(pd.MultiIndex.from_frame(row_keys))
        if (self.row_series < 0).any():
            raise ValueError("Panel rows reference series missing from the raw history")

        self.horizon = int(ts.num_future_targets)
        self.n_series = len(self.series_keys)
        self._target_day_cols: list[np.ndarray] | None = None
        self._superdaily_spans: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        dec_raw_col = f"{ts.var_col}_decensored"
        src_var_col = dec_raw_col if dec_raw_col in raw.columns else ts.var_col
        vals = pd.to_numeric(raw[src_var_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        if self.granularity.is_daily:
            raw_day = mapper.to_day_int(raw[ts.period_col])
            row_day = mapper.to_day_int(ts.df[ts.period_col])
            self.start = int(raw_day.min())
            self.last_observed = int(raw_day.max())
            end = int(max(raw_day.max(), row_day.max())) + max(self.horizon - 1, 0)
            self.n_dates = end - self.start + 1
            self.row_date = row_day - self.start
            self.max_horizon_day_offset = max(self.horizon - 1, 0)
            self.horizon_days_span = self.horizon
            self.demand = np.zeros((self.n_series, self.n_dates), dtype=np.float64)
            np.add.at(self.demand, (raw_series, raw_day - self.start), vals)
            self.observed = np.zeros(self.n_dates, dtype=bool)
            self.observed[np.unique(raw_day - self.start)] = True
        elif self.granularity.is_subdaily:
            step_s = int(mapper.step_seconds if mapper.step_seconds is not None else (self.granularity.step_seconds or 3600))
            raw_sec = mapper.to_epoch_seconds(raw[ts.period_col])
            row_sec = mapper.to_epoch_seconds(ts.df[ts.period_col])
            raw_day = np.floor_divide(raw_sec, 86400)
            row_day = np.floor_divide(row_sec, 86400)
            max_h = max(self.horizon - 1, 0)
            max_target_day = int(np.floor_divide(int(row_sec.max()) + max_h * step_s, 86400)) if len(row_sec) else int(raw_day.max())
            self.start = int(raw_day.min())
            self.last_observed = int(raw_day.max())
            end = int(max(raw_day.max(), max_target_day))
            self.n_dates = end - self.start + 1
            self.row_date = row_day - self.start

            n_h_slots = max(self.horizon, 1)
            self._target_day_cols = [
                np.clip(np.floor_divide(row_sec + h * step_s, 86400) - self.start, 0, self.n_dates - 1)
                for h in range(n_h_slots)
            ]
            max_day_off = (
                int(np.max(self._target_day_cols[-1] - self.row_date))
                if (self.horizon > 0 and len(self.row_date) > 0)
                else 0
            )
            self.max_horizon_day_offset = max(max_day_off, 0)
            self.horizon_days_span = self.max_horizon_day_offset + 1

            self.demand = np.zeros((self.n_series, self.n_dates), dtype=np.float64)
            raw_day_col = raw_day - self.start
            np.add.at(self.demand, (raw_series, raw_day_col), vals)

            # Exclude incomplete boundary days (e.g. mid-day cutoff on the final day) so daily totals are unbiased:
            uniq_pairs = np.unique(raw_sec)
            ticks_per_day = np.bincount(np.floor_divide(uniq_pairs, 86400) - self.start, minlength=self.n_dates)
            full_ticks = int(ticks_per_day.max()) if len(ticks_per_day) else 1
            obs_days = np.unique(raw_day_col)
            self.observed = np.zeros(self.n_dates, dtype=bool)
            self.observed[obs_days] = True
            for b_col in (int(obs_days[0]), int(obs_days[-1])) if len(obs_days) else ():
                if full_ticks > 1 and 0 <= b_col < self.n_dates and ticks_per_day[b_col] < full_ticks:
                    self.observed[b_col] = False
                    self.demand[:, b_col] = 0.0
        else:
            # Super-daily (e.g. weekly 'W', multi-day '2D', monthly 'MS'):
            pgrid = PeriodGrid(ts, mapper, self.granularity)
            p_sec = pgrid.epoch_seconds
            p_start_days = np.floor_divide(p_sec, 86400)
            if pgrid.step_seconds is not None:
                span_days = max(1, pgrid.step_seconds // 86400)
                p_end_days = p_start_days + span_days
            elif len(p_start_days) >= 2:
                diffs = np.diff(p_start_days)
                last_span = int(diffs[-1])
                p_end_days = np.concatenate([p_start_days[1:], [p_start_days[-1] + last_span]])
            else:
                span_days = max(1, int(round(1.0 / self.granularity.periods_per_day)))
                p_end_days = p_start_days + span_days

            self.start = int(p_start_days[0])
            end = int(p_end_days[-1]) - 1
            self.n_dates = max(1, end - self.start + 1)
            p_lo = np.clip(p_start_days - self.start, 0, self.n_dates)
            p_hi = np.clip(p_end_days - self.start, 0, self.n_dates)
            self._superdaily_spans = (p_lo, p_hi, pgrid.row_date)
            self.row_date = p_lo[np.clip(pgrid.row_date, 0, len(p_lo) - 1)]
            max_h = max(self.horizon - 1, 0)
            max_p_idx = np.clip(pgrid.row_date + max_h, 0, len(p_hi) - 1)
            self.max_horizon_day_offset = (
                int(np.max(p_hi[max_p_idx] - 1 - self.row_date)) if len(self.row_date) > 0 else 0
            )
            self.horizon_days_span = self.max_horizon_day_offset + 1

            self.demand = np.zeros((self.n_series, self.n_dates), dtype=np.float64)
            self.observed = np.zeros(self.n_dates, dtype=bool)
            for k_idx in range(len(p_lo)):
                if not pgrid.observed[k_idx]:
                    continue
                lo_k, hi_k = int(p_lo[k_idx]), int(p_hi[k_idx])
                span_k = max(1, hi_k - lo_k)
                self.demand[:, lo_k:hi_k] = (pgrid.demand[:, k_idx] / float(span_k))[:, None]
                self.observed[lo_k:hi_k] = True
            self.last_observed = int(self.start + np.flatnonzero(self.observed)[-1]) if self.observed.any() else self.start

        self.prefix = np.zeros((self.n_series, self.n_dates + 1), dtype=np.float64)
        np.cumsum(self.demand, axis=1, out=self.prefix[:, 1:])

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime(np.arange(self.start, self.start + self.n_dates), unit="D"))

    def cols_for_horizon(self, h: int) -> np.ndarray:
        if self._target_day_cols is not None:
            return self._target_day_cols[min(int(h), len(self._target_day_cols) - 1)]
        return np.clip(self.row_date + int(h), 0, self.n_dates - 1)

    def window_sum(self, lo: np.ndarray, hi: np.ndarray, weights_prefix: np.ndarray | None = None) -> np.ndarray:
        """Sum over grid columns ``[lo, hi)`` (date-level vectors) for every series -> ``(n_series, len(lo))``."""
        p = self.prefix if weights_prefix is None else weights_prefix
        lo_c = np.clip(lo, 0, self.n_dates)
        hi_c = np.clip(hi, 0, self.n_dates)
        return p[:, hi_c] - p[:, lo_c]

    def trailing(self, window: int) -> tuple[np.ndarray, np.ndarray]:
        """``lo, hi`` column bounds for trailing windows ``[d - w, d)`` for every grid date ``d``."""
        hi = np.arange(self.n_dates)
        return np.maximum(hi - window, 0), hi

def _reduce_daily_to_superdaily_periods(
    matrix: np.ndarray,
    p_lo: np.ndarray,
    p_hi: np.ndarray,
    name: str,
    categorical: bool,
) -> np.ndarray:
    """Aggregate a daily ``(n_entities, n_dates)`` feature matrix onto super-daily period spans ``[p_lo, p_hi)``."""
    n_ent = matrix.shape[0]
    n_per = len(p_lo)
    if categorical:
        out_c = np.empty((n_ent, n_per), dtype=object)
        is_ev_cat = "event" in name
        for k in range(n_per):
            lo, hi = int(p_lo[k]), int(p_hi[k])
            if hi <= lo:
                out_c[:, k] = "none"
                continue
            sl = matrix[:, lo:hi]
            if is_ev_cat:
                for e in range(n_ent):
                    vals = sl[e]
                    picked = "none"
                    for v in vals:
                        sv = str(v)
                        if sv not in ("none", "", "nan", "None"):
                            picked = sv
                            break
                    out_c[e, k] = picked
            else:
                out_c[:, k] = sl[:, 0]
        return out_c

    arr = np.asarray(matrix, dtype=np.float64)
    out = np.zeros((n_ent, n_per), dtype=np.float64)
    is_avail = name.endswith("_available")
    is_bin_max = (not is_avail) and (
        name.startswith("is_")
        or name.endswith(
            (
                "_is_event",
                "_is_event_affected",
                "_event_match",
                "_event_new",
                "_event_lost",
                "_weekday_match",
                "_payday_match",
                "_matched",
            )
        )
    )
    is_dist = name.startswith(("days_to_", "days_since_"))
    is_sum = name == "event_count"

    for k in range(n_per):
        lo, hi = int(p_lo[k]), int(p_hi[k])
        if hi <= lo:
            continue
        sl = arr[:, lo:hi]
        if is_avail:
            out[:, k] = np.min(sl, axis=1)
        elif is_bin_max:
            out[:, k] = np.max(sl, axis=1)
        elif is_dist:
            if np.nanmin(sl) < 0.0:
                idx_min = np.argmin(np.abs(sl), axis=1)
                out[:, k] = sl[np.arange(n_ent), idx_min]
            else:
                out[:, k] = np.min(sl, axis=1)
        elif is_sum:
            out[:, k] = np.sum(sl, axis=1)
        else:
            out[:, k] = np.mean(sl, axis=1)
    return out

def _attach(
    ts: Any,
    grid: PanelGrid | PeriodGrid,
    name: str,
    matrix: np.ndarray,
    entity_of_row: np.ndarray | None,
    align: bool,
    categorical: bool,
    fill_value: Any = 0.0,
) -> list[str]:
    """
    Attach an ``(n_entities, n_cols)`` feature matrix to ``ts.df``.

    ``entity_of_row`` maps each panel row to a matrix row (``None`` = single date-level row).
    With ``align=True`` columns for every horizon ``h`` are created and registered in
    ``ts.target_horizon_map`` / ``ts.future_lead_horizon_map``; otherwise only the origin value is attached.
    """
    ent = np.zeros(len(ts.df), dtype=np.int64) if entity_of_row is None else entity_of_row
    horizons = list(range(grid.horizon)) if (align and grid.horizon > 0) else [0]
    created: list[str] = []

    superdaily_spans = getattr(grid, "_superdaily_spans", None)
    if superdaily_spans is not None:
        p_lo, p_hi, p_row_idx = superdaily_spans
        matrix = _reduce_daily_to_superdaily_periods(matrix, p_lo, p_hi, name, categorical)
        max_col = matrix.shape[1] - 1
        col_for_h = lambda h: np.clip(p_row_idx + int(h), 0, max_col)
    else:
        col_for_h = grid.cols_for_horizon

    def _col(base: str, h: int) -> str:
        return base if h == 0 else f"{base}_lag_minus_{h}"

    def _gather(h: int) -> np.ndarray:
        cols = col_for_h(h)
        return matrix[ent, cols]

    def _register(col: str, h: int, is_cat: bool) -> None:
        (ts.categorical_feature_cols if is_cat else ts.feature_cols).append(col)
        if align:
            ts.target_horizon_map[col] = h
            if h > 0:
                ts.future_lead_horizon_map[col] = h
        created.append(col)

    new_cols: dict[str, Any] = {}
    if categorical:
        levels, codes = np.unique(np.asarray(matrix).astype(str), return_inverse=True)
        codes = codes.reshape(np.shape(matrix)).astype(np.int32)
        matrix_codes = codes
    if categorical and ts.use_one_hot_encoding:
        for li in range(1, len(levels)):  # drop_first reference level
            for h in horizons:
                col = _col(f"{name}_{levels[li]}", h)
                new_cols[col] = (matrix_codes[ent, col_for_h(h)] == li).astype(np.int8)
                _register(col, h, False)
    else:
        for h in horizons:
            col = _col(name, h)
            if categorical:
                row_codes = matrix_codes[ent, col_for_h(h)]
                new_cols[col] = pd.Categorical.from_codes(row_codes, categories=pd.Index(levels.astype(object)))
            else:
                arr = _gather(h).astype(np.float32)
                if np.isnan(arr).any():
                    arr = np.where(np.isnan(arr), np.float32(fill_value), arr)
                new_cols[col] = arr
            _register(col, h, categorical)
    drop = [c for c in new_cols if c in ts.df.columns]
    if drop:
        ts.df = ts.df.drop(columns=drop)
    ts.df = pd.concat([ts.df, pd.DataFrame(new_cols, index=ts.df.index)], axis=1)
    return created

def _dedupe_registrations(ts: Any) -> None:
    ts.feature_cols[:] = list(dict.fromkeys(ts.feature_cols))
    ts.categorical_feature_cols[:] = list(dict.fromkeys(ts.categorical_feature_cols))

def _dimension_on_grid(dimension: CalendarDimension, grid: PanelGrid) -> pd.DataFrame:
    """Dimension table reindexed so row ``j`` corresponds to grid column ``j`` (built with full lookback)."""
    start = pd.Timestamp(grid.start, unit="D")
    end = pd.Timestamp(grid.start + grid.n_dates - 1, unit="D")
    table = dimension.build(start - pd.Timedelta(days=dimension.max_lookback_days()), end)
    table = table[table["date"] >= start].reset_index(drop=True)
    if len(table) != grid.n_dates:  # pragma: no cover - defensive
        raise RuntimeError("Calendar dimension does not align with the panel grid")
    return table

class FeatureBlock(ABC):
    """
    Base class of all feature blocks.

    Subclasses implement :meth:`compute` (returning the created column names) and
    :meth:`params` (JSON-serializable constructor arguments). The period -> date mapping learned
    on first application is stored so the block can be replayed without a calendar table.
    """

    kind: ClassVar[str] = "base"
    grid_resolution: ClassVar[str] = "daily"  # "daily" (PanelGrid) or "period" (PeriodGrid)

    def __init__(self, date_col: str = "date", period_mapping: dict[str, Any] | None = None):
        self.date_col = date_col
        self.period_mapping = period_mapping
        self.created_columns: list[str] = []

    @abstractmethod
    def compute(self, ts: Any, grid: Any) -> list[str]:
        """Computes and attaches features to ``ts.df``; returns created column names."""

    @abstractmethod
    def params(self) -> dict[str, Any]:
        """JSON-serializable block-specific constructor arguments."""

    def apply(self, ts: Any, calendar_df: pd.DataFrame | None = None) -> list[str]:
        if self.period_mapping is None:
            mapper = PeriodDateMapper.fit(ts, calendar_df, self.date_col)
            self.period_mapping = mapper.to_config()
        else:
            mapper = PeriodDateMapper(**self.period_mapping)
        gran = getattr(ts, "granularity", None) or parse_time_granularity(getattr(ts, "freq", mapper.freq))
        if self.grid_resolution == "period" and not gran.is_daily:
            grid: Any = PeriodGrid(ts, mapper, gran)
        else:
            grid = PanelGrid(ts, mapper, gran)
        self.created_columns = self.compute(ts, grid)
        _dedupe_registrations(ts)
        return self.created_columns

    def to_config(self) -> dict[str, Any]:
        return {"kind": self.kind, "date_col": self.date_col, "period_mapping": self.period_mapping, **self.params()}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FeatureBlock":
        cfg = {k: v for k, v in config.items() if k != "kind"}
        if "dimension" in cfg and isinstance(cfg["dimension"], dict):
            cfg["dimension"] = CalendarDimension.from_config(cfg["dimension"])
        return cls(**cfg)
