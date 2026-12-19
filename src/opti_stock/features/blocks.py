"""
Pluggable, serializable feature blocks for :class:`~opti_stock.time_series.DiscreteTimeSeries`.

What this module does
---------------------
A :class:`FeatureBlock` is a self-contained unit of feature engineering that

1. reads the panel (``ts.df``) and the balanced raw demand history (``ts.raw_df``),
2. computes features on a dense ``entity x date`` grid with NumPy (no row-wise Pandas loops),
3. attaches them to ``ts.df`` either at the **origin** day ``t`` or **aligned to every target
   day** ``t + h`` (columns ``<name>`` for ``h = 0`` and ``<name>_lag_minus_<h>`` for ``h > 0``,
   registered in ``target_horizon_map`` so per-horizon GLMs and stacked CatBoost models pick the
   right column automatically), and
4. serializes to a JSON dictionary (``to_config``) that is stored in
   ``TimeSeriesFeatureSpec.block_specs`` and replayed by ``TimeSeriesFeatureSpec.transform`` at
   inference time.

Blocks
------
| Block | Feature group | Alignment |
|---|---|---|
| :class:`CalendarFeatureBlock` | Gregorian / Hindu / event calendar columns of a :class:`CalendarDimension` | target day |
| :class:`DemandStatsBlock` | extra short-term demand dynamics (median, max, EWMA, non-zero mean, mean ratio, CV) | origin |
| :class:`AnnualLagBlock` | multi-calendar annual lags (weekday / Gregorian / Hindu / festival-aligned) with window means, event-excluded *normal-day* means and historical event context | target day |
| :class:`EventLiftBlock` | event-adjusted history: smoothed historical festival lift per SKU, shrunk towards a hierarchy level | target day |
| :class:`HierarchyBlock` | category / department level demand, growth and SKU share | origin |

Leakage guarantees
------------------
- Origin features for day ``t`` only use demand up to ``t - 1``.
- Target-day features for ``t + h`` only use (a) calendar information, which is known in advance,
  or (b) demand at dates ``<= t - 1``; :class:`AnnualLagBlock` and :class:`EventLiftBlock` raise if
  the configuration could violate this (e.g. a horizon longer than the annual lag).
"""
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


# ---------------------------------------------------------------------------
# Panel <-> dense grid helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Feature block base class
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Calendar features
# ---------------------------------------------------------------------------


@register_block
class CalendarFeatureBlock(FeatureBlock):
    """
    Attaches calendar-dimension columns (Gregorian, Hindu, events, anchor context).

    Parameters
    ----------
    dimension : CalendarDimension
    columns : sequence of str, optional
        Columns to attach (default: every source column, i.e. excluding anchor context).
    categorical_columns : sequence of str, optional
        Override which columns are categorical (default: as declared by the sources).
    align_to_target_horizon : bool
        ``True`` (default): attach the value of target day ``t + h`` for every horizon. ``False``:
        attach the origin-day value only.
    """

    kind: ClassVar[str] = "calendar"

    def __init__(
        self,
        dimension: CalendarDimension,
        columns: Sequence[str] | None = None,
        categorical_columns: Sequence[str] | None = None,
        align_to_target_horizon: bool = True,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.dimension = dimension
        self.columns = list(columns) if columns is not None else None
        self.categorical_columns = list(categorical_columns) if categorical_columns is not None else None
        self.align_to_target_horizon = bool(align_to_target_horizon)

    def params(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension.to_config(),
            "columns": self.columns,
            "categorical_columns": self.categorical_columns,
            "align_to_target_horizon": self.align_to_target_horizon,
        }

    def _default_columns(self, table: pd.DataFrame) -> list[str]:
        anchor_prefixes = tuple(f"{p}_" for _, _, p in self.dimension.anchor_prefixes())
        skip = {"date", "year", "hindu_year"}
        return [c for c in table.columns if c not in skip and not c.startswith(anchor_prefixes)]

    def compute(self, ts: Any, grid: PanelGrid) -> list[str]:
        table = _dimension_on_grid(self.dimension, grid)
        cols = self.columns if self.columns is not None else self._default_columns(table)
        missing = [c for c in cols if c not in table.columns]
        if missing:
            raise KeyError(f"Calendar dimension has no columns {missing}")
        cats = set(self.categorical_columns if self.categorical_columns is not None else self.dimension.categorical_columns())
        created: list[str] = []
        for c in cols:
            is_cat = c in cats
            vals = table[c].to_numpy()
            matrix = (vals.astype(object) if is_cat else pd.to_numeric(pd.Series(vals), errors="coerce").to_numpy(np.float64))[None, :]
            created += _attach(ts, grid, c, matrix, None, self.align_to_target_horizon, is_cat)
        return created


# ---------------------------------------------------------------------------
# Short-term demand dynamics
# ---------------------------------------------------------------------------


@register_block
class DemandStatsBlock(FeatureBlock):
    """
    Additional short-term demand dynamics on the 1-step-shifted demand (window ``[t - w, t - 1]``).

    ``stats`` may contain: ``"median"``, ``"max"``, ``"ewm"`` (EWMA with ``span = w``), ``"nonzero_mean"``
    (mean of positive demand, i.e. conditional magnitude for hurdle models), ``"cv"`` (std / mean),
    ``"zero_freq"`` and ``"mean_ratio"`` (``log1p(mean_short) - log1p(mean_long)`` for consecutive
    sorted windows). Level statistics are ``log1p``-transformed when ``log1p=True``. Columns are named
    ``rolling_<stat>_<w>`` (``ewma_<w>``, ``nonzero_mean_<w>``, ``mean_ratio_<s>_<l>``).
    """

    kind: ClassVar[str] = "demand_stats"
    grid_resolution: ClassVar[str] = "period"
    _LEVEL = {"median", "max", "ewm", "nonzero_mean"}

    def __init__(
        self,
        windows: Sequence[int] = (7, 28),
        stats: Sequence[str] = ("median", "max", "ewm", "nonzero_mean", "mean_ratio"),
        log1p: bool = True,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.windows = [int(w) for w in windows]
        self.stats = list(stats)
        self.log1p = bool(log1p)

    def params(self) -> dict[str, Any]:
        return {"windows": list(self.windows), "stats": list(self.stats), "log1p": self.log1p}

    def compute(self, ts: Any, grid: PanelGrid) -> list[str]:
        wide = pd.DataFrame(grid.demand.T).shift(1)  # dates x series, shifted so day d sees [.., d-1]
        created: list[str] = []
        tr = (lambda x: np.log1p(np.maximum(x, 0.0))) if self.log1p else (lambda x: x)
        means: dict[int, np.ndarray] = {}
        for w in self.windows:
            roll = wide.rolling(w, min_periods=1)
            if "median" in self.stats:
                created += _attach(ts, grid, f"rolling_median_{w}", tr(roll.median().to_numpy().T), grid.row_series, False, False)
            if "max" in self.stats:
                created += _attach(ts, grid, f"rolling_max_{w}", tr(roll.max().to_numpy().T), grid.row_series, False, False)
            if "ewm" in self.stats:
                ewm = wide.ewm(span=w, adjust=False, ignore_na=True).mean().to_numpy().T
                created += _attach(ts, grid, f"ewma_{w}", tr(ewm), grid.row_series, False, False)
            if "nonzero_mean" in self.stats:
                pos = (wide > 0).astype(np.float64)
                s = wide.where(wide > 0, 0.0).rolling(w, min_periods=1).sum().to_numpy().T
                n = pos.rolling(w, min_periods=1).sum().to_numpy().T
                nz = np.divide(s, n, out=np.zeros_like(s), where=n > 0)
                created += _attach(ts, grid, f"nonzero_mean_{w}", tr(nz), grid.row_series, False, False)
            if "zero_freq" in self.stats:
                zf = (wide == 0).astype(np.float64).where(wide.notna()).rolling(w, min_periods=1).mean().to_numpy().T
                created += _attach(ts, grid, f"zero_freq_ext_{w}", zf, grid.row_series, False, False)
            if "cv" in self.stats:
                m = roll.mean().to_numpy().T
                sd = roll.std().to_numpy().T
                cv = np.divide(sd, m, out=np.zeros_like(m), where=(m > 0) & np.isfinite(sd))
                created += _attach(ts, grid, f"rolling_cv_{w}", cv, grid.row_series, False, False)
            means[w] = roll.mean().to_numpy().T
        if "mean_ratio" in self.stats and len(self.windows) >= 2:
            ws = sorted(set(self.windows))
            for a, b in zip(ws[:-1], ws[1:]):
                ratio = np.log1p(np.nan_to_num(means[a])) - np.log1p(np.nan_to_num(means[b]))
                created += _attach(ts, grid, f"mean_ratio_{a}_{b}", ratio, grid.row_series, False, False)
        return created


# ---------------------------------------------------------------------------
# Multi-calendar annual lags with historical event context
# ---------------------------------------------------------------------------


@register_block
class AnnualLagBlock(FeatureBlock):
    """
    Multi-calendar annual lag features for every target day ``d = t + h``.

    For each anchor prefix ``p = <anchor>_y<k>`` of the dimension (see :class:`CalendarDimension`):

    | Column | Meaning |
    |---|---|
    | ``lag_<p>`` | demand on the anchor date ``a`` (e.g. ``lag_weekday_y1`` = ``lag_364``) |
    | ``lag_<p>_mean_<w>`` | mean demand in the ``w``-day window centred on ``a`` |
    | ``lag_<p>_normal_mean_<w>`` | same window, **excluding event-affected days** (falls back to the plain mean if none remain) |
    | ``lag_<p>_zero_freq_<w>`` | fraction of zero-demand days in the window |
    | ``lag_<p>_event_frac_<w>`` | fraction of event-affected days in the window (contamination) |
    | ``<p>_<context>`` | historical event context of the anchor (``is_event``, ``event_new``, ``event_lost``, ...) |

    ``lag_*`` level features are ``log1p``-transformed when ``log1p=True``; unavailable anchors
    (insufficient history) are filled with ``0`` and flagged by ``<p>_available = 0``.

    Parameters
    ----------
    dimension : CalendarDimension
    windows : sequence of int
        Centred window lengths ``w``.
    stats : sequence of str
        Any of ``"lag"``, ``"mean"``, ``"normal_mean"``, ``"zero_freq"``, ``"event_frac"``.
    context : sequence of str
        Anchor context columns to attach (see :data:`ANCHOR_CONTEXT_NUMERIC` /
        :data:`ANCHOR_CONTEXT_CATEGORICAL`). Default: the two-flag event representation plus mismatch indicators.
    anchors : sequence of str, optional
        Restrict to a subset of the dimension's anchors.
    """

    kind: ClassVar[str] = "annual_lags"

    def __init__(
        self,
        dimension: CalendarDimension,
        windows: Sequence[int] = (7,),
        stats: Sequence[str] = ("lag", "mean", "normal_mean", "zero_freq"),
        context: Sequence[str] = ("available", "is_event", "event_new", "event_lost", "event_match", "weekday_match"),
        anchors: Sequence[str] | None = None,
        log1p: bool = True,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.dimension = dimension
        self.windows = [int(w) for w in windows]
        self.stats = list(stats)
        self.context = list(context)
        self.anchors = list(anchors) if anchors is not None else None
        self.log1p = bool(log1p)

    def params(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension.to_config(),
            "windows": list(self.windows),
            "stats": list(self.stats),
            "context": list(self.context),
            "anchors": self.anchors,
            "log1p": self.log1p,
        }

    def compute(self, ts: Any, grid: PanelGrid) -> list[str]:
        table = _dimension_on_grid(self.dimension, grid)
        has_events = "is_event_affected" in table.columns
        normal = (table["is_event_affected"].to_numpy() == 0) if has_events else np.ones(grid.n_dates, dtype=bool)
        normal_f = normal.astype(np.float64)
        normal_prefix_dates = np.concatenate([[0.0], np.cumsum(normal_f)])
        normal_prefix = np.zeros_like(grid.prefix)
        np.cumsum(grid.demand * normal_f[None, :], axis=1, out=normal_prefix[:, 1:])
        observed_prefix = np.concatenate([[0], np.cumsum(grid.observed.astype(np.int64))])
        zero_prefix = np.zeros_like(grid.prefix)
        np.cumsum((grid.demand == 0).astype(np.float64), axis=1, out=zero_prefix[:, 1:])
        tr = (lambda x: np.log1p(np.maximum(x, 0.0))) if self.log1p else (lambda x: x)
        cols = np.arange(grid.n_dates)
        created: list[str] = []

        for anchor, _k, p in self.dimension.anchor_prefixes():
            if self.anchors is not None and anchor not in self.anchors:
                continue
            a_avail = table[f"{p}_available"].to_numpy() == 1
            lag_days = table[f"{p}_lag_days"].to_numpy()
            a_col = np.where(a_avail, cols - lag_days, 0)
            in_hist = a_avail & (a_col >= 0) & grid.observed[np.clip(a_col, 0, grid.n_dates - 1)]
            # Leakage guard: anchor windows must end before every origin day that targets this date.
            max_half = max([w - w // 2 - 1 for w in self.windows] + [0])
            used = lag_days[in_hist]
            max_h_days = getattr(grid, "max_horizon_day_offset", grid.horizon - 1)
            if used.size and used.min() - max_half - max_h_days < 1:
                raise ValueError(
                    f"Anchor '{p}' is too close to the target date (min lag {used.min()} days) for horizon "
                    f"{grid.horizon} and windows {self.windows}: annual features would leak future demand"
                )
            if "lag" in self.stats:
                vals = np.where(in_hist[None, :], grid.demand[:, np.clip(a_col, 0, grid.n_dates - 1)], 0.0)
                created += _attach(ts, grid, f"lag_{p}", tr(vals), grid.row_series, True, False)
            for w in self.windows:
                lo = a_col - w // 2
                hi = lo + w
                ok = in_hist & (lo >= 0) & (hi <= grid.n_dates)
                lo_c, hi_c = np.clip(lo, 0, grid.n_dates), np.clip(hi, 0, grid.n_dates)
                ok &= (observed_prefix[hi_c] - observed_prefix[lo_c]) == w
                total = grid.window_sum(lo_c, hi_c)
                if "mean" in self.stats:
                    created += _attach(ts, grid, f"lag_{p}_mean_{w}", tr(np.where(ok, total / w, 0.0)), grid.row_series, True, False)
                if "normal_mean" in self.stats and has_events:
                    n_norm = normal_prefix_dates[hi_c] - normal_prefix_dates[lo_c]
                    s_norm = grid.window_sum(lo_c, hi_c, normal_prefix)
                    nm = np.where(n_norm > 0, s_norm / np.maximum(n_norm, 1.0), total / w)
                    created += _attach(ts, grid, f"lag_{p}_normal_mean_{w}", tr(np.where(ok, nm, 0.0)), grid.row_series, True, False)
                if "zero_freq" in self.stats:
                    zf = grid.window_sum(lo_c, hi_c, zero_prefix) / w
                    created += _attach(ts, grid, f"lag_{p}_zero_freq_{w}", np.where(ok, zf, 0.0), grid.row_series, True, False)
                if "event_frac" in self.stats and has_events:
                    ef = 1.0 - (normal_prefix_dates[hi_c] - normal_prefix_dates[lo_c]) / w
                    created += _attach(ts, grid, f"lag_{p}_event_frac_{w}", np.where(ok, ef, 0.0)[None, :], None, True, False)
            for c in self.context:
                col = f"{p}_{c}"
                if col not in table.columns:
                    continue
                is_cat = c in ANCHOR_CONTEXT_CATEGORICAL
                vals = table[col].to_numpy()
                if c == "available":
                    vals = in_hist.astype(np.int64)
                matrix = (vals.astype(object) if is_cat else vals.astype(np.float64))[None, :]
                created += _attach(ts, grid, col, matrix, None, True, is_cat)
        return created


# ---------------------------------------------------------------------------
# Event-adjusted historical demand: smoothed festival lifts
# ---------------------------------------------------------------------------


@register_block
class EventLiftBlock(FeatureBlock):
    """
    Historical, SKU-specific event response (pre-event, event-day and post-event lifts).

    For every event occurrence ``j`` and phase ``P`` in ``{pre, event, post}`` the per-series lift is

    .. math:: L_{i,j,P} = \\log\\frac{\\bar y^{P}_{i,j} + \\alpha}{\\bar y^{normal}_{i,j} + \\alpha}

    where the normal baseline is the mean demand over the non-event-affected days of the
    ``baseline_days`` before the pre-event window. For a target day in phase ``P`` of occurrence ``j``,
    the feature averages the lifts of the **previous** occurrences of the same event (strictly
    completed before any origin forecasting the target) and shrinks them towards the hierarchy-level
    lift (or towards 0 without ``hierarchy_col``):

    .. math:: \\tilde L_i = \\frac{n \\bar L_i + \\kappa \\bar L_{g(i)}}{n + \\kappa}

    Columns: ``hist_event_lift`` (shrunk lift), ``hist_event_n`` (number of previous occurrences),
    ``hist_event_mean`` (``log1p`` mean demand in the same phase of previous occurrences) and
    ``hist_event_zero_freq``. Days outside every event window get ``0``.
    """

    kind: ClassVar[str] = "event_lift"

    def __init__(
        self,
        dimension: CalendarDimension,
        alpha: float = 1.0,
        shrinkage: float = 2.0,
        hierarchy_col: str | None = None,
        baseline_days: int = 28,
        events: Sequence[str] | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.dimension = dimension
        self.alpha = float(alpha)
        self.shrinkage = float(shrinkage)
        self.hierarchy_col = hierarchy_col
        self.baseline_days = int(baseline_days)
        self.events = list(events) if events is not None else None

    def params(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension.to_config(),
            "alpha": self.alpha,
            "shrinkage": self.shrinkage,
            "hierarchy_col": self.hierarchy_col,
            "baseline_days": self.baseline_days,
            "events": self.events,
        }

    def compute(self, ts: Any, grid: PanelGrid) -> list[str]:
        ev = self.dimension.event_source
        if ev is None:
            raise ValueError("EventLiftBlock requires an EventCalendar in the calendar dimension")
        table = _dimension_on_grid(self.dimension, grid)
        normal_f = (table["is_event_affected"].to_numpy() == 0).astype(np.float64)
        normal_prefix_dates = np.concatenate([[0.0], np.cumsum(normal_f)])
        normal_prefix = np.zeros_like(grid.prefix)
        np.cumsum(grid.demand * normal_f[None, :], axis=1, out=normal_prefix[:, 1:])
        zero_prefix = np.zeros_like(grid.prefix)
        np.cumsum((grid.demand == 0).astype(np.float64), axis=1, out=zero_prefix[:, 1:])
        observed_prefix = np.concatenate([[0], np.cumsum(grid.observed.astype(np.int64))])

        if self.hierarchy_col is not None:
            groups, group_idx = np.unique(grid.series_keys[self.hierarchy_col].astype(str).to_numpy(), return_inverse=True)
        else:
            groups, group_idx = np.array(["all"]), np.zeros(grid.n_series, dtype=np.int64)
        n_groups = len(groups)
        group_size = np.bincount(group_idx, minlength=n_groups).astype(np.float64)

        start = pd.Timestamp(grid.start, unit="D")
        inst = ev.instances(start, start + pd.Timedelta(days=grid.n_dates - 1))
        if self.events is not None:
            inst = inst[inst["event_name"].isin(self.events)]
        s_col = (inst["start"].to_numpy(dtype="datetime64[D]").astype(np.int64) - grid.start) if len(inst) else np.array([], dtype=np.int64)
        e_col = (inst["end"].to_numpy(dtype="datetime64[D]").astype(np.int64) - grid.start) if len(inst) else np.array([], dtype=np.int64)
        phases = {
            "pre": (s_col - ev.pre_window, s_col),
            "event": (s_col, e_col + 1),
            "post": (e_col + 1, e_col + 1 + ev.post_window),
        }

        def _mean(lo: int, hi: int, prefix: np.ndarray) -> tuple[np.ndarray, bool]:
            if lo < 0 or hi > grid.n_dates or hi <= lo or observed_prefix[hi] - observed_prefix[lo] != hi - lo:
                return np.full(grid.n_series, np.nan), False
            return (prefix[:, hi] - prefix[:, lo]) / (hi - lo), True

        # Per-occurrence lifts (series and group level) for each phase.
        lifts: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for j in range(len(inst)):
            b_hi = int(s_col[j] - ev.pre_window)
            b_lo = b_hi - self.baseline_days
            if b_lo < 0 or b_hi > grid.n_dates or observed_prefix[b_hi] - observed_prefix[b_lo] != self.baseline_days:
                continue
            n_norm = normal_prefix_dates[b_hi] - normal_prefix_dates[b_lo]
            if n_norm > 0:
                base = (normal_prefix[:, b_hi] - normal_prefix[:, b_lo]) / n_norm
            else:
                base = (grid.prefix[:, b_hi] - grid.prefix[:, b_lo]) / self.baseline_days
            g_base = np.bincount(group_idx, weights=base, minlength=n_groups) / group_size
            for ph, (lo_arr, hi_arr) in phases.items():
                m, ok = _mean(int(lo_arr[j]), int(hi_arr[j]), grid.prefix)
                if not ok:
                    continue
                zf, _ = _mean(int(lo_arr[j]), int(hi_arr[j]), zero_prefix)
                g_m = np.bincount(group_idx, weights=m, minlength=n_groups) / group_size
                lift = np.log((m + self.alpha) / (base + self.alpha))
                g_lift = np.log((g_m + self.alpha) / (g_base + self.alpha))
                lifts[(j, ph)] = (lift, g_lift[group_idx], m, zf)

        out_lift = np.zeros((grid.n_series, grid.n_dates))
        out_n = np.zeros((1, grid.n_dates))
        out_mean = np.zeros((grid.n_series, grid.n_dates))
        out_zf = np.zeros((grid.n_series, grid.n_dates))
        best = np.full(grid.n_dates, np.iinfo(np.int64).max)
        names = inst["event_name"].to_numpy() if len(inst) else np.array([])
        h_days_span = getattr(grid, "horizon_days_span", grid.horizon)
        for j in range(len(inst)):
            prev = [
                q
                for q in range(len(inst))
                if names[q] == names[j] and e_col[q] + ev.post_window + h_days_span < s_col[j] - ev.pre_window
            ]
            for ph, (lo_arr, hi_arr) in phases.items():
                lo, hi = max(int(lo_arr[j]), 0), min(int(hi_arr[j]), grid.n_dates)
                if hi <= lo:
                    continue
                d_idx = np.arange(lo, hi)
                dist = np.abs(d_idx - s_col[j])
                take = dist < best[d_idx]
                d_idx = d_idx[take]
                if d_idx.size == 0:
                    continue
                best[d_idx] = dist[take]
                hist = [lifts[(q, ph)] for q in prev if (q, ph) in lifts]
                n = len(hist)
                out_n[0, d_idx] = n
                if n == 0:
                    out_lift[:, d_idx] = 0.0
                    out_mean[:, d_idx] = 0.0
                    out_zf[:, d_idx] = 0.0
                    continue
                l_i = np.mean([h[0] for h in hist], axis=0)
                l_g = np.mean([h[1] for h in hist], axis=0) if self.hierarchy_col is not None else 0.0
                shrunk = (n * l_i + self.shrinkage * l_g) / (n + self.shrinkage)
                out_lift[:, d_idx] = shrunk[:, None]
                out_mean[:, d_idx] = np.log1p(np.mean([h[2] for h in hist], axis=0))[:, None]
                out_zf[:, d_idx] = np.mean([h[3] for h in hist], axis=0)[:, None]

        created: list[str] = []
        created += _attach(ts, grid, "hist_event_lift", out_lift, grid.row_series, True, False)
        created += _attach(ts, grid, "hist_event_n", out_n, None, True, False)
        created += _attach(ts, grid, "hist_event_mean", out_mean, grid.row_series, True, False)
        created += _attach(ts, grid, "hist_event_zero_freq", out_zf, grid.row_series, True, False)
        return created


# ---------------------------------------------------------------------------
# Hierarchical demand
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Sub-daily (intraday) calendar & target-slot historical profile features
# ---------------------------------------------------------------------------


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
