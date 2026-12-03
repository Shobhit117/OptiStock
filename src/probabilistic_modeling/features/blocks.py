"""
Pluggable, serializable feature blocks for :class:`~probabilistic_modeling.time_series.DiscreteTimeSeries`.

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

from probabilistic_modeling.features.calendar_dimension import (
    ANCHOR_CONTEXT_CATEGORICAL,
    CalendarDimension,
)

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
    Maps panel periods to calendar dates.

    Datetime periods map to themselves. Integer periods (e.g. M5 ``day``) are mapped through a
    daily linear relation ``date = origin_date + (period - origin_period)`` learned once from a
    calendar table containing both the period column and a date column, so inference does not
    need the calendar table to extend into the future.
    """

    def __init__(self, is_datetime: bool, origin_period: int | None = None, origin_date: str | None = None):
        self.is_datetime = bool(is_datetime)
        self.origin_period = origin_period
        self.origin_date = origin_date

    @classmethod
    def fit(cls, ts: Any, calendar_df: pd.DataFrame | None, date_col: str = "date") -> "PeriodDateMapper":
        periods = _unwrap(ts.raw_df[ts.period_col])
        if pd.api.types.is_datetime64_any_dtype(periods):
            return cls(True)
        if calendar_df is None or date_col not in calendar_df.columns or ts.period_col not in calendar_df.columns:
            raise ValueError(
                f"Integer periods need a calendar_df with '{ts.period_col}' and '{date_col}' columns to map periods to dates"
            )
        cal = calendar_df[[ts.period_col, date_col]].dropna().drop_duplicates()
        p = cal[ts.period_col].to_numpy(dtype=np.int64)
        d = pd.to_datetime(cal[date_col]).dt.normalize().to_numpy(dtype="datetime64[D]").astype(np.int64)
        offset = d - p
        if len(np.unique(offset)) != 1:
            raise ValueError("Period -> date mapping is not a daily linear relation (date = origin + period)")
        p0 = int(p.min())
        d0 = pd.Timestamp(int(offset[0]) + p0, unit="D").strftime("%Y-%m-%d")
        return cls(False, p0, d0)

    def to_day_int(self, periods: pd.Series | np.ndarray) -> np.ndarray:
        values = _unwrap(pd.Series(periods)) if not isinstance(periods, pd.Series) else _unwrap(periods)
        if self.is_datetime:
            return pd.DatetimeIndex(values).normalize().to_numpy(dtype="datetime64[D]").astype(np.int64)
        d0 = pd.Timestamp(self.origin_date).to_datetime64().astype("datetime64[D]").astype(np.int64)
        return values.to_numpy(dtype=np.int64) - int(self.origin_period) + int(d0)

    def to_config(self) -> dict[str, Any]:
        return {"is_datetime": self.is_datetime, "origin_period": self.origin_period, "origin_date": self.origin_date}


class PanelGrid:
    """
    Dense ``series x date`` view of a :class:`DiscreteTimeSeries` used by all blocks.

    Attributes
    ----------
    start : int
        Day number (days since 1970-01-01) of grid column 0 (the first raw-history date).
    n_dates : int
        Number of grid columns; covers raw history plus ``num_future_targets`` days past the last panel date.
    demand : np.ndarray ``(n_series, n_dates)``
        Raw demand (0 outside observed history), ``observed`` marks columns with real history.
    row_series, row_date : np.ndarray
        For every row of ``ts.df``: series index and grid column of its origin period.
    series_keys : pd.DataFrame
        One row per series (``ts_id_cols``) in grid row order.
    """

    def __init__(self, ts: Any, mapper: PeriodDateMapper):
        id_cols = list(ts.ts_id_cols)
        raw = ts.raw_df
        raw_keys = pd.DataFrame({c: _unwrap(raw[c]) for c in id_cols})
        self.series_keys = raw_keys.drop_duplicates().reset_index(drop=True)
        mi = pd.MultiIndex.from_frame(self.series_keys)
        raw_series = mi.get_indexer(pd.MultiIndex.from_frame(raw_keys))
        raw_day = mapper.to_day_int(raw[ts.period_col])
        row_keys = pd.DataFrame({c: _unwrap(ts.df[c]) for c in id_cols})
        self.row_series = mi.get_indexer(pd.MultiIndex.from_frame(row_keys))
        if (self.row_series < 0).any():
            raise ValueError("Panel rows reference series missing from the raw history")
        row_day = mapper.to_day_int(ts.df[ts.period_col])
        self.horizon = int(ts.num_future_targets)
        self.start = int(raw_day.min())
        self.last_observed = int(raw_day.max())
        end = int(max(raw_day.max(), row_day.max())) + max(self.horizon - 1, 0)
        self.n_dates = end - self.start + 1
        self.n_series = len(self.series_keys)
        self.row_date = row_day - self.start
        self.demand = np.zeros((self.n_series, self.n_dates), dtype=np.float64)
        vals = pd.to_numeric(raw[ts.var_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        np.add.at(self.demand, (raw_series, raw_day - self.start), vals)
        self.observed = np.zeros(self.n_dates, dtype=bool)
        self.observed[np.unique(raw_day - self.start)] = True
        self.prefix = np.zeros((self.n_series, self.n_dates + 1), dtype=np.float64)
        np.cumsum(self.demand, axis=1, out=self.prefix[:, 1:])

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime(np.arange(self.start, self.start + self.n_dates), unit="D"))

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


def _attach(
    ts: Any,
    grid: PanelGrid,
    name: str,
    matrix: np.ndarray,
    entity_of_row: np.ndarray | None,
    align: bool,
    categorical: bool,
    fill_value: Any = 0.0,
) -> list[str]:
    """
    Attach an ``(n_entities, n_dates)`` feature matrix to ``ts.df``.

    ``entity_of_row`` maps each panel row to a matrix row (``None`` = single date-level row).
    With ``align=True`` columns for every horizon ``h`` are created and registered in
    ``ts.target_horizon_map`` / ``ts.future_lead_horizon_map``; otherwise only the origin value is attached.
    """
    ent = np.zeros(len(ts.df), dtype=np.int64) if entity_of_row is None else entity_of_row
    horizons = list(range(grid.horizon)) if (align and grid.horizon > 0) else [0]
    created: list[str] = []

    def _col(base: str, h: int) -> str:
        return base if h == 0 else f"{base}_lag_minus_{h}"

    def _gather(h: int) -> np.ndarray:
        cols = np.clip(grid.row_date + h, 0, grid.n_dates - 1)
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
                new_cols[col] = (matrix_codes[ent, np.clip(grid.row_date + h, 0, grid.n_dates - 1)] == li).astype(np.int8)
                _register(col, h, False)
    else:
        for h in horizons:
            col = _col(name, h)
            if categorical:
                row_codes = matrix_codes[ent, np.clip(grid.row_date + h, 0, grid.n_dates - 1)]
                new_cols[col] = pd.Categorical.from_codes(row_codes, categories=pd.Index(levels.astype(object)))
            else:
                arr = _gather(h).astype(np.float32)
                if np.isnan(arr).any():
                    arr = np.where(np.isnan(arr), np.float32(fill_value), arr)
                new_cols[col] = arr
            _register(col, h, categorical)
    drop = [c for c in new_cols if c in ts.df.columns]
    if drop:
        ts.df.drop(columns=drop, inplace=True)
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

    def __init__(self, date_col: str = "date", period_mapping: dict[str, Any] | None = None):
        self.date_col = date_col
        self.period_mapping = period_mapping
        self.created_columns: list[str] = []

    @abstractmethod
    def compute(self, ts: Any, grid: PanelGrid) -> list[str]:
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
        grid = PanelGrid(ts, mapper)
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
            # Leakage guard: anchor windows must end before every origin that targets this date.
            max_half = max([w - w // 2 - 1 for w in self.windows] + [0])
            used = lag_days[in_hist]
            if used.size and used.min() - max_half - (grid.horizon - 1) < 1:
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
        for j in range(len(inst)):
            prev = [
                q
                for q in range(len(inst))
                if names[q] == names[j] and e_col[q] + ev.post_window + grid.horizon < s_col[j] - ev.pre_window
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
