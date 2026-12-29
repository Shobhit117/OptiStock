"""Calendar, demand stats, annual lag, and event lift feature blocks."""
from __future__ import annotations

from typing import Any, ClassVar, Sequence

import numpy as np
import pandas as pd

from opti_stock.features.blocks.grid import (
    FeatureBlock,
    PanelGrid,
    _attach,
    _dedupe_registrations,
    _dimension_on_grid,
    _reduce_daily_to_superdaily_periods,
    register_block,
)
from opti_stock.features.calendar_dimension import (
    ANCHOR_CONTEXT_CATEGORICAL,
    CalendarDimension,
)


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
