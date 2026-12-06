"""
Calendar dimension table: combines calendar sources and adds multi-calendar annual anchors.

What this module does
---------------------
:class:`CalendarDimension` is the hub of the feature architecture::

    GregorianCalendar   HinduCalendar   EventCalendar      (CalendarSource implementations)
              \\              |              /
               +------ CalendarDimension ---+              (date mappings + event context)
                     /                    \\
      historical demand blocks       event-aware matching blocks
                     \\                    /
                SKU x location x date features  ->  hurdle / count / quantile models

For every date ``d`` it returns all source columns plus, for each *annual anchor* ``a`` and
year offset ``k``, the date in the past that is "comparable" to ``d``:

| Anchor | Definition of the comparable date ``a_k(d)`` |
|---|---|
| ``weekday`` | ``d - 364 k`` (same weekday, ~same season) |
| ``gregorian`` | same civil date ``k`` years earlier (Feb 29 -> Feb 28) |
| ``hindu`` | same (amanta masa, tithi) ``k`` lunisolar years earlier (needs :class:`HinduCalendar`) |
| ``festival`` | same offset relative to the same festival ``k`` occurrences earlier when ``d`` lies in a festival's pre / event / post window; otherwise falls back to ``weekday`` (needs :class:`EventCalendar`) |

and the **historical event context** of that anchor (prefix ``<a>_y<k>_``):

| Column | Meaning |
|---|---|
| ``available`` | 1 if the anchor date is inside the table |
| ``lag_days`` | ``d - a_k(d)`` in days |
| ``is_event`` | 1 if the anchor date was an event day (the "flag 2" of the event-mismatch problem) |
| ``is_event_affected`` | 1 if the anchor date was in any event pre / event / post window |
| ``event_name`` | event active on the anchor date (categorical) |
| ``event_match`` | 1 if ``d`` and the anchor are both event days of the same event |
| ``event_new`` | 1 if ``d`` is an event day but the anchor was not (event this year only) |
| ``event_lost`` | 1 if the anchor was an event day but ``d`` is not (event last year only) |
| ``event_transition`` | categorical: ``none`` / ``same`` / ``new`` / ``lost`` / ``changed`` |
| ``weekday_match`` | 1 if both dates fall on the same weekday |
| ``payday_match`` | 1 if both dates have the same ``days_to_payday`` (needs :class:`GregorianCalendar`) |
| ``matched`` | ``festival`` anchor only: 1 if a festival-relative match was found (0 = weekday fallback) |
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from probabilistic_modeling.features.calendars.base import CalendarSource, daily_range, source_from_config
from probabilistic_modeling.features.calendars.events import NO_EVENT, EventCalendar
from probabilistic_modeling.features.calendars.hindu import HinduCalendar

ANCHORS: tuple[str, ...] = ("weekday", "gregorian", "hindu", "festival")
ANCHOR_CONTEXT_NUMERIC: tuple[str, ...] = (
    "available",
    "lag_days",
    "is_event",
    "is_event_affected",
    "event_match",
    "event_new",
    "event_lost",
    "weekday_match",
    "payday_match",
    "matched",
)
ANCHOR_CONTEXT_CATEGORICAL: tuple[str, ...] = ("event_name", "event_transition")
_NAT_INT = np.iinfo(np.int64).min


def _to_day_int(values: Any) -> np.ndarray:
    return pd.DatetimeIndex(values).to_numpy(dtype="datetime64[D]").astype(np.int64)


class CalendarDimension:
    """
    Combines :class:`CalendarSource` objects into one date-keyed dimension table with annual anchors.

    Parameters
    ----------
    sources : sequence of CalendarSource
        E.g. ``[GregorianCalendar(), HinduCalendar(), EventCalendar(...)]``. Column names must not clash.
    anchors : sequence of str
        Subset of ``("weekday", "gregorian", "hindu", "festival")``. Anchors whose required source is
        missing (``hindu`` needs a HinduCalendar, ``festival`` an EventCalendar) are skipped.
    anchor_years : sequence of int
        Year offsets ``k`` (e.g. ``(1, 2)`` for last year and two years ago).
    festival_anchor_events : sequence of str, optional
        Restrict festival-relative matching to these event names (default: all events).
    """

    def __init__(
        self,
        sources: Sequence[CalendarSource],
        anchors: Sequence[str] = ANCHORS,
        anchor_years: Sequence[int] = (1,),
        festival_anchor_events: Sequence[str] | None = None,
    ):
        self.sources = list(sources)
        unknown = set(anchors) - set(ANCHORS)
        if unknown:
            raise ValueError(f"Unknown anchors {sorted(unknown)}; valid: {ANCHORS}")
        self.anchor_years = [int(k) for k in anchor_years]
        self.festival_anchor_events = list(festival_anchor_events) if festival_anchor_events is not None else None
        self.requested_anchors = list(anchors)
        self.anchors = [
            a
            for a in anchors
            if not (a == "hindu" and self.hindu_source is None) and not (a == "festival" and self.event_source is None)
        ]

    # -- accessors -----------------------------------------------------------
    @property
    def event_source(self) -> EventCalendar | None:
        return next((s for s in self.sources if isinstance(s, EventCalendar)), None)

    @property
    def hindu_source(self) -> HinduCalendar | None:
        return next((s for s in self.sources if isinstance(s, HinduCalendar)), None)

    def anchor_prefixes(self) -> list[tuple[str, int, str]]:
        """``[(anchor, k, "<anchor>_y<k>"), ...]`` for all configured anchors and year offsets."""
        return [(a, k, f"{a}_y{k}") for a in self.anchors for k in self.anchor_years]

    def max_lookback_days(self) -> int:
        """Conservative number of days of history needed before the first date to resolve all anchors."""
        return 400 * max(self.anchor_years, default=1) + 70

    def categorical_columns(self) -> list[str]:
        cats: list[str] = []
        for s in self.sources:
            cats.extend(s.categorical_columns())
        for _, _, p in self.anchor_prefixes():
            cats.extend(f"{p}_{c}" for c in ANCHOR_CONTEXT_CATEGORICAL)
        return cats

    # -- serialization -------------------------------------------------------
    def to_config(self) -> dict[str, Any]:
        return {
            "sources": [s.to_config() for s in self.sources],
            "anchors": list(self.requested_anchors),
            "anchor_years": list(self.anchor_years),
            "festival_anchor_events": self.festival_anchor_events,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CalendarDimension":
        return cls(
            sources=[source_from_config(c) for c in config["sources"]],
            anchors=config.get("anchors", ANCHORS),
            anchor_years=config.get("anchor_years", (1,)),
            festival_anchor_events=config.get("festival_anchor_events"),
        )

    # -- build ---------------------------------------------------------------
    def build(self, start: Any, end: Any) -> pd.DataFrame:
        """
        Builds the dimension table for every day in ``[start, end]``.

        Anchors pointing before ``start`` are reported with ``available = 0``; to get complete
        context for a period of interest, start the table :meth:`max_lookback_days` earlier.
        """
        dates = daily_range(start, end)
        table = pd.DataFrame({"date": dates})
        for src in self.sources:
            part = src.build(dates)
            dup = (set(part.columns) - {"date"}) & set(table.columns)
            if dup:
                raise ValueError(f"Calendar source {src.kind!r} produces duplicate columns {sorted(dup)}")
            table = table.merge(part, on="date", how="left")

        d_int = _to_day_int(dates)
        base = int(d_int[0])
        context: dict[str, Any] = {}
        for anchor, k, prefix in self.anchor_prefixes():
            a_int, matched = self._anchor_dates(table, anchor, k)
            context.update(self._anchor_context(table, prefix, a_int, base, d_int, matched if anchor == "festival" else None))
        if context:
            table = pd.concat([table, pd.DataFrame(context, index=table.index)], axis=1)
        return table

    # -- anchors ---------------------------------------------------------------
    def _anchor_dates(self, table: pd.DataFrame, anchor: str, k: int) -> tuple[np.ndarray, np.ndarray | None]:
        dates = pd.DatetimeIndex(table["date"])
        d_int = _to_day_int(dates)
        if anchor == "weekday":
            return d_int - 364 * k, None
        if anchor == "gregorian":
            return _to_day_int(dates - pd.DateOffset(years=k)), None
        if anchor == "hindu":
            return self._hindu_anchor(table, k), None
        if anchor == "festival":
            return self._festival_anchor(table, k)
        raise ValueError(anchor)

    def _hindu_anchor(self, table: pd.DataFrame, k: int) -> np.ndarray:
        d_int = _to_day_int(table["date"])
        cand = table.loc[table["is_adhika_masa"] == 0, ["date", "hindu_year", "masa_amanta", "tithi"]]
        first = cand.groupby(["hindu_year", "masa_amanta", "tithi"], sort=False)["date"].min()
        lookup = {key: int(v) for key, v in zip(first.index, _to_day_int(first.to_numpy()))}
        hy = table["hindu_year"].to_numpy() - k
        masa = table["masa_amanta"].to_numpy()
        tithi = table["tithi"].to_numpy()
        out = np.full(len(table), _NAT_INT, dtype=np.int64)
        for i in range(len(table)):
            key = (int(hy[i]), int(masa[i]), int(tithi[i]))
            v = lookup.get(key)
            if v is None:  # kshaya tithi last year: nearest neighbouring tithi of the same month
                v = lookup.get((key[0], key[1], key[2] - 1))
                if v is not None:
                    v += 1
                else:
                    v = lookup.get((key[0], key[1], key[2] + 1))
                    if v is not None:
                        v -= 1
            if v is not None and v < d_int[i]:
                out[i] = v
        return out

    def _festival_anchor(self, table: pd.DataFrame, k: int) -> tuple[np.ndarray, np.ndarray]:
        ev = self.event_source
        d_int = _to_day_int(table["date"])
        fallback = d_int - 364 * k
        out = fallback.copy()
        matched = np.zeros(len(d_int), dtype=np.int64)
        if ev is None:
            return out, matched
        inst = ev.instances(table["date"].min(), table["date"].max())
        if self.festival_anchor_events is not None:
            inst = inst[inst["event_name"].isin(self.festival_anchor_events)]
        if inst.empty:
            return out, matched
        best_dist = np.full(len(d_int), np.iinfo(np.int64).max, dtype=np.int64)
        for _, grp in inst.groupby("event_name", sort=False):
            grp = grp.sort_values("start")
            s = _to_day_int(grp["start"])
            e = _to_day_int(grp["end"])
            for j in range(len(grp)):
                lo, hi = s[j] - ev.pre_window, e[j] + ev.post_window
                i_lo = np.searchsorted(d_int, lo, side="left")
                i_hi = np.searchsorted(d_int, hi, side="right")
                if i_hi <= i_lo:
                    continue
                # k-th previous occurrence of the same event, required to be ~k years earlier
                prev_j = j - k
                if prev_j < 0 or not (300 * k <= s[j] - s[prev_j] <= 430 * k):
                    continue
                idx = np.arange(i_lo, i_hi)
                dist = np.abs(d_int[idx] - s[j])
                better = dist < best_dist[idx]
                idx = idx[better]
                best_dist[idx] = dist[better]
                out[idx] = s[prev_j] + (d_int[idx] - s[j])
                matched[idx] = 1
        return out, matched

    def _anchor_context(
        self,
        table: pd.DataFrame,
        prefix: str,
        a_int: np.ndarray,
        base: int,
        d_int: np.ndarray,
        matched: np.ndarray | None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        n = len(table)
        pos = a_int - base
        avail = (a_int != _NAT_INT) & (pos >= 0) & (pos < n)
        safe = np.where(avail, pos, 0)
        out[f"{prefix}_available"] = avail.astype(np.int64)
        out[f"{prefix}_lag_days"] = np.where(avail, d_int - a_int, 0).astype(np.int64)
        has_anchor = a_int != _NAT_INT
        anchor_dates = pd.Series(pd.to_datetime(np.where(has_anchor, a_int, 0).astype("datetime64[D]")))
        out[f"{prefix}_date"] = anchor_dates.where(has_anchor).to_numpy()
        if matched is not None:
            out[f"{prefix}_matched"] = matched
        dow = pd.DatetimeIndex(table["date"]).day_of_week.to_numpy()
        a_dow = (np.where(a_int != _NAT_INT, a_int, 0) + 3) % 7  # 1970-01-01 was a Thursday (dayofweek 3)
        out[f"{prefix}_weekday_match"] = ((dow == a_dow) & (a_int != _NAT_INT)).astype(np.int64)
        if "days_to_payday" in table.columns:
            dtp = table["days_to_payday"].to_numpy()
            out[f"{prefix}_payday_match"] = (avail & (dtp == dtp[safe])).astype(np.int64)
        if "is_event_day" in table.columns:
            cur = table["is_event_day"].to_numpy() == 1
            hist = avail & (table["is_event_day"].to_numpy()[safe] == 1)
            cur_name = table["event_name"].to_numpy()
            hist_name = np.where(avail, cur_name[safe], NO_EVENT)
            same = cur & hist & (cur_name == hist_name)
            out[f"{prefix}_is_event"] = hist.astype(np.int64)
            out[f"{prefix}_is_event_affected"] = (avail & (table["is_event_affected"].to_numpy()[safe] == 1)).astype(
                np.int64
            )
            out[f"{prefix}_event_name"] = np.where(hist, hist_name, NO_EVENT)
            out[f"{prefix}_event_match"] = same.astype(np.int64)
            out[f"{prefix}_event_new"] = (cur & ~hist).astype(np.int64)
            out[f"{prefix}_event_lost"] = (~cur & hist).astype(np.int64)
            out[f"{prefix}_event_transition"] = np.select(
                [same, cur & ~hist, ~cur & hist, cur & hist], ["same", "new", "lost", "changed"], default="none"
            )
        return out
