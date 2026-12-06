"""
Gregorian (civil) calendar features (`GregorianCalendar`).

Produces, for every date:

| Column | Meaning |
|---|---|
| ``day_of_week`` | 0 = Monday ... 6 = Sunday (categorical) |
| ``is_weekend`` | 1 if ``day_of_week`` in ``weekend_days`` |
| ``day_of_month``, ``month``, ``quarter``, ``year``, ``week_of_year``, ``day_of_year`` | civil date parts |
| ``doy_sin_<k>``, ``doy_cos_<k>`` | Fourier harmonics ``k = 1..fourier_order`` of the annual cycle |
| ``days_since_month_start``, ``days_to_month_end`` | intra-month position |
| ``is_month_start``, ``is_month_end`` | month boundary flags |
| ``days_to_payday``, ``days_since_payday``, ``is_payday`` | salary-cycle position (``paydays`` day-of-month, ``-1`` = last day) |
| ``is_public_holiday`` | 1 on user-supplied ``holidays`` (and/or ``holidays`` package dates for ``holiday_country``) |
"""
from __future__ import annotations

from typing import Any, ClassVar, Sequence

import numpy as np
import pandas as pd

from probabilistic_modeling.features.calendars.base import CalendarSource, register_source


def _payday_dates(dates: pd.DatetimeIndex, paydays: Sequence[int]) -> pd.DatetimeIndex:
    """All payday dates in the months spanning ``dates`` (plus one month either side)."""
    months = pd.period_range(dates.min() - pd.offsets.MonthBegin(2), dates.max() + pd.offsets.MonthEnd(2), freq="M")
    out = []
    for p in months:
        n_days = p.days_in_month
        for d in paydays:
            day = n_days if int(d) in (0, -1) else min(int(d), n_days)
            out.append(pd.Timestamp(year=p.year, month=p.month, day=day))
    return pd.DatetimeIndex(sorted(set(out)))


@register_source
class GregorianCalendar(CalendarSource):
    """
    Civil-calendar seasonality features.

    Parameters
    ----------
    weekend_days : sequence of int
        Weekday numbers (Monday = 0) treated as weekend. Default ``(5, 6)``.
    fourier_order : int
        Number of annual Fourier harmonic pairs (``doy_sin_k`` / ``doy_cos_k``). Smooth
        alternative to month dummies for GLMs. ``0`` disables them.
    paydays : sequence of int
        Days of the month on which salaries are paid (``-1`` = last day of month). Default ``(1,)``.
    holidays : sequence of date-like, optional
        Explicit list of public holiday dates.
    holiday_country : str, optional
        If set and the optional ``holidays`` package is installed, its public holidays for this
        ISO country code (e.g. ``"IN"``, ``"US"``) are added to ``holidays``.
    holiday_subdiv : str, optional
        Sub-division (state) code forwarded to the ``holidays`` package.
    """

    kind: ClassVar[str] = "gregorian"

    def __init__(
        self,
        weekend_days: Sequence[int] = (5, 6),
        fourier_order: int = 2,
        paydays: Sequence[int] = (1,),
        holidays: Sequence[Any] | None = None,
        holiday_country: str | None = None,
        holiday_subdiv: str | None = None,
    ):
        self.weekend_days = [int(d) for d in weekend_days]
        self.fourier_order = int(fourier_order)
        self.paydays = [int(d) for d in paydays]
        self.holidays = [pd.Timestamp(h).strftime("%Y-%m-%d") for h in holidays] if holidays is not None else None
        self.holiday_country = holiday_country
        self.holiday_subdiv = holiday_subdiv

    def params(self) -> dict[str, Any]:
        return {
            "weekend_days": list(self.weekend_days),
            "fourier_order": self.fourier_order,
            "paydays": list(self.paydays),
            "holidays": list(self.holidays) if self.holidays is not None else None,
            "holiday_country": self.holiday_country,
            "holiday_subdiv": self.holiday_subdiv,
        }

    def categorical_columns(self) -> list[str]:
        return ["day_of_week"]

    def _holiday_set(self, dates: pd.DatetimeIndex) -> set[pd.Timestamp] | None:
        hol: set[pd.Timestamp] = set()
        has_any = False
        if self.holidays is not None:
            has_any = True
            hol.update(pd.Timestamp(h).normalize() for h in self.holidays)
        if self.holiday_country:
            has_any = True
            try:
                import holidays as holidays_pkg  # optional dependency
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise ImportError(
                    "holiday_country requires the optional 'holidays' package (pip install holidays)"
                ) from exc
            years = list(range(dates.min().year, dates.max().year + 1))
            country = holidays_pkg.country_holidays(self.holiday_country, subdiv=self.holiday_subdiv, years=years)
            hol.update(pd.Timestamp(d).normalize() for d in country.keys())
        return hol if has_any else None

    def build(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        dates = pd.DatetimeIndex(dates).normalize()
        out = pd.DataFrame({"date": dates})
        dow = dates.day_of_week.to_numpy()
        out["day_of_week"] = dow.astype(np.int64)
        out["is_weekend"] = np.isin(dow, self.weekend_days).astype(np.int64)
        dom = dates.day.to_numpy()
        out["day_of_month"] = dom.astype(np.int64)
        out["month"] = dates.month.to_numpy().astype(np.int64)
        out["quarter"] = dates.quarter.to_numpy().astype(np.int64)
        out["year"] = dates.year.to_numpy().astype(np.int64)
        out["week_of_year"] = dates.isocalendar().week.to_numpy().astype(np.int64)
        doy = dates.day_of_year.to_numpy().astype(np.float64)
        out["day_of_year"] = doy.astype(np.int64)
        year_len = np.where(dates.is_leap_year, 366.0, 365.0)
        for k in range(1, self.fourier_order + 1):
            ang = 2.0 * np.pi * k * (doy - 1.0) / year_len
            out[f"doy_sin_{k}"] = np.sin(ang)
            out[f"doy_cos_{k}"] = np.cos(ang)
        dim = dates.days_in_month.to_numpy()
        out["days_since_month_start"] = (dom - 1).astype(np.int64)
        out["days_to_month_end"] = (dim - dom).astype(np.int64)
        out["is_month_start"] = (dom == 1).astype(np.int64)
        out["is_month_end"] = (dom == dim).astype(np.int64)

        if self.paydays:
            pays = _payday_dates(dates, self.paydays).to_numpy(dtype="datetime64[D]").astype(np.int64)
            d_int = dates.to_numpy(dtype="datetime64[D]").astype(np.int64)
            nxt = np.searchsorted(pays, d_int, side="left")
            prv = np.searchsorted(pays, d_int, side="right") - 1
            out["days_to_payday"] = (pays[np.clip(nxt, 0, len(pays) - 1)] - d_int).astype(np.int64)
            out["days_since_payday"] = (d_int - pays[np.clip(prv, 0, len(pays) - 1)]).astype(np.int64)
            out["is_payday"] = (out["days_to_payday"] == 0).astype(np.int64)

        hol = self._holiday_set(dates)
        if hol is not None:
            out["is_public_holiday"] = dates.isin(pd.DatetimeIndex(sorted(hol))).astype(np.int64)
        return out
