"""
Time-unit / frequency specification (`time_granularity.py`).

Decouples the panel's native **period step** (e.g. ``"15min"``, ``"h"``, ``"D"``, ``"W"``,
``"MS"``, or unitless ``"step"``) from the **daily calendar axis** used by
:class:`~probabilistic_modeling.features.CalendarDimension` and the calendar / annual-lag /
event-lift feature blocks.

Defaults everywhere to ``freq="D"`` so daily pipelines remain bit-for-bit unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np
import pandas as pd

_HOUR_RE = re.compile(r"^(\d*)H$")
_MIN_RE = re.compile(r"^(\d*)T$")
_SEC_RE = re.compile(r"^(\d*)S$")


def _normalize_freq_alias(freq: str | None) -> str:
    if freq is None:
        return "D"
    raw = str(freq).strip()
    if not raw:
        return "D"
    low = raw.lower()
    if low in ("d", "1d", "day", "days", "daily"):
        return "D"
    if low in ("step", "steps", "tick", "ticks", "unit"):
        return "step"
    if low in ("h", "1h", "hr", "hrs", "hour", "hours", "hourly"):
        return "h"
    if low in ("min", "1min", "minute", "minutes", "t", "1t"):
        return "min"
    if low in ("w", "1w", "week", "weeks", "weekly"):
        return "W"
    if low in ("m", "month", "months", "monthly", "ms", "1ms"):
        return "MS"
    if low in ("me", "1me"):
        return "ME"

    m_h = _HOUR_RE.match(raw)
    if m_h is not None:
        prefix = m_h.group(1)
        return "h" if prefix in ("", "1") else f"{int(prefix)}h"

    m_t = _MIN_RE.match(raw)
    if m_t is not None:
        prefix = m_t.group(1)
        return "min" if prefix in ("", "1") else f"{int(prefix)}min"

    m_s = _SEC_RE.match(raw)
    if m_s is not None:
        prefix = m_s.group(1)
        return "s" if prefix in ("", "1") else f"{int(prefix)}s"

    return raw


@dataclass(frozen=True)
class TimeGranularity:
    """
    Immutable descriptor of a panel's discrete time step.

    Attributes
    ----------
    freq : str
        Canonical frequency string (``"D"`` for daily, ``"h"`` for hourly, ``"30min"``,
        ``"W"``, ``"MS"``, or ``"step"`` for abstract unitless integer periods).
    pandas_freq : str | None
        Pandas offset alias when calendar-backed, or ``None`` for ``"step"``.
    periods_per_day : float
        Number of panel periods in one 24-hour calendar day (``1.0`` for ``"D"``,
        ``24.0`` for ``"h"``, ``48.0`` for ``"30min"``, ``1/7`` for ``"W"``).
    step_seconds : int | None
        Exact fixed duration of one period in seconds when uniform (e.g. ``3600`` for
        ``"h"``, ``86400`` for ``"D"``, ``604800`` for ``"W"``), else ``None`` (e.g. ``"MS"``).
    seasonal_periods : tuple[int, ...]
        Natural seasonal cycle lengths in periods (e.g. ``(7,)`` for ``"D"``,
        ``(24, 168)`` for ``"h"``, ``(52,)`` for ``"W"``, ``(12,)`` for ``"MS"``).
    primary_seasonal_period : int
        Default cycle length used by ``method="seasonal"`` baselines and King's formula
        (``7`` for ``"D"``, ``168`` for ``"h"`` [same hour of same weekday], ``52`` for ``"W"``).
    """

    freq: str = "D"
    pandas_freq: str | None = "D"
    periods_per_day: float = 1.0
    step_seconds: int | None = 86400
    seasonal_periods: tuple[int, ...] = (7,)
    primary_seasonal_period: int = 7

    @property
    def is_daily(self) -> bool:
        return self.freq == "D"

    @property
    def is_step(self) -> bool:
        return self.freq == "step"

    @property
    def is_subdaily(self) -> bool:
        return (not self.is_step) and self.periods_per_day > 1.0 + 1e-9

    @property
    def is_superdaily(self) -> bool:
        return (not self.is_step) and self.periods_per_day < 1.0 - 1e-9

    @property
    def steps_per_day_int(self) -> int:
        return max(1, int(round(self.periods_per_day)))

    def max_day_offset_for_horizon(self, max_h_offset: int) -> int:
        """
        Conservative upper bound on ``day(t + h) - day(t)`` across any origin ``t``
        and period offset ``0 <= h <= max_h_offset``.
        """
        if max_h_offset <= 0:
            return 0
        if self.is_daily or self.is_step:
            return int(max_h_offset)
        if self.is_subdaily:
            return int(math.ceil(float(max_h_offset) / self.periods_per_day))
        # Super-daily (e.g. weekly): one step advances ~1/periods_per_day days
        return int(math.ceil(float(max_h_offset + 1) / self.periods_per_day))

    def build_complete_periods(self, raw_periods: pd.Series) -> list[Any]:
        """
        Build a sorted, gap-free list of period values spanning ``[min(raw_periods), max(raw_periods)]``.

        Preserves exact dtype compatibility with ``raw_periods`` (including Pandas 3.x
        ``datetime64[s/us/ns]`` resolutions) and unions with observed values so off-grid
        timestamps are never dropped.
        """
        s = raw_periods
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(s.cat.categories.dtype)
        uniq = sorted(s.dropna().unique())
        if len(uniq) <= 1 or self.is_step:
            return uniq

        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            p_min = pd.Timestamp(uniq[0])
            p_max = pd.Timestamp(uniq[-1])
            if self.step_seconds is not None:
                gen = pd.date_range(start=p_min, end=p_max, freq=pd.Timedelta(seconds=self.step_seconds))
            elif self.pandas_freq is not None:
                gen = pd.date_range(start=p_min, end=p_max, freq=self.pandas_freq)
            else:
                return uniq
            obs_idx = pd.DatetimeIndex(uniq)
            combined = pd.DatetimeIndex(gen).union(obs_idx).sort_values()
            return list(combined.astype(s.dtype))

        if pd.api.types.is_integer_dtype(s.dtype):
            lo, hi = int(uniq[0]), int(uniq[-1])
            return list(range(lo, hi + 1))

        return uniq


DAILY_GRANULARITY = TimeGranularity()


def parse_time_granularity(freq: str | TimeGranularity | None = "D") -> TimeGranularity:
    """Parse a frequency string (or pass through an existing :class:`TimeGranularity`)."""
    if isinstance(freq, TimeGranularity):
        return freq
    norm = _normalize_freq_alias(freq)
    if norm == "D":
        return DAILY_GRANULARITY
    if norm == "step":
        return TimeGranularity(
            freq="step",
            pandas_freq=None,
            periods_per_day=1.0,
            step_seconds=None,
            seasonal_periods=(),
            primary_seasonal_period=1,
        )

    try:
        off = pd.tseries.frequencies.to_offset(norm)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported time frequency {freq!r}. Examples: 'D', 'h', '30min', '15min', 'W', 'MS', 'step'."
        ) from exc

    if isinstance(off, pd.offsets.Day):
        n = int(off.n)
        if n <= 0:
            raise ValueError(f"Day frequency multiplier must be positive, got {freq!r}.")
        if n == 1:
            return DAILY_GRANULARITY
        sp = (7 // n,) if (7 % n == 0 and 7 // n >= 2) else (max(2, int(round(364.0 / n))),)
        return TimeGranularity(
            freq=f"{n}D",
            pandas_freq=f"{n}D",
            periods_per_day=1.0 / float(n),
            step_seconds=86400 * n,
            seasonal_periods=sp,
            primary_seasonal_period=sp[-1],
        )

    if isinstance(off, pd.offsets.Tick):
        td = pd.Timedelta(off)
        sec_f = float(td.total_seconds())
        if sec_f <= 0.0:
            raise ValueError(f"Tick frequency duration must be positive, got {freq!r}.")
        if abs(sec_f - 86400.0) < 1e-6:
            return DAILY_GRANULARITY
        sec_i = int(round(sec_f))
        if abs(sec_f - sec_i) > 1e-6 or sec_i < 1:
            raise ValueError(f"Sub-second frequencies are not supported, got {freq!r}.")
        ppd = 86400.0 / sec_f
        if sec_i < 86400:
            if 86400 % sec_i != 0:
                raise ValueError(
                    f"Sub-daily frequency {freq!r} ({sec_i}s) must divide a 24-hour day (86400s) evenly."
                )
            s_day = 86400 // sec_i
            canon = (
                "h"
                if sec_i == 3600
                else (
                    f"{sec_i // 3600}h"
                    if sec_i % 3600 == 0
                    else (
                        "min"
                        if sec_i == 60
                        else (f"{sec_i // 60}min" if sec_i % 60 == 0 else f"{sec_i}s")
                    )
                )
            )
            return TimeGranularity(
                freq=canon,
                pandas_freq=canon,
                periods_per_day=float(s_day),
                step_seconds=sec_i,
                seasonal_periods=(s_day, 7 * s_day),
                primary_seasonal_period=7 * s_day,
            )
        days = sec_f / 86400.0
        sp_val = max(2, int(round(364.0 / days)))
        return TimeGranularity(
            freq=off.freqstr,
            pandas_freq=off.freqstr,
            periods_per_day=ppd,
            step_seconds=sec_i,
            seasonal_periods=(sp_val,),
            primary_seasonal_period=sp_val,
        )

    if isinstance(off, pd.offsets.Week):
        n = int(off.n)
        if n <= 0:
            raise ValueError(f"Week frequency multiplier must be positive, got {freq!r}.")
        days = 7.0 * n
        sp_val = max(2, int(round(52.0 / n)))
        canon = "W" if (n == 1 and norm == "W") else off.freqstr
        return TimeGranularity(
            freq=canon,
            pandas_freq=off.freqstr,
            periods_per_day=1.0 / days,
            step_seconds=7 * 86400 * n,
            seasonal_periods=(sp_val,),
            primary_seasonal_period=sp_val,
        )

    if isinstance(off, (pd.offsets.MonthBegin, pd.offsets.MonthEnd)):
        n = int(off.n)
        if n <= 0:
            raise ValueError(f"Month frequency multiplier must be positive, got {freq!r}.")
        sp_val = max(2, int(round(12.0 / n)))
        return TimeGranularity(
            freq=off.freqstr,
            pandas_freq=off.freqstr,
            periods_per_day=1.0 / (30.4375 * n),
            step_seconds=None,
            seasonal_periods=(sp_val,),
            primary_seasonal_period=sp_val,
        )

    raise ValueError(
        f"Unsupported frequency offset {off!r} (from {freq!r}). "
        "Supported: sub-daily ticks ('15min', '30min', 'h', '6h', ...), 'D', multi-day ('2D'), weekly ('W'), monthly ('MS', 'ME'), or 'step'."
    )
