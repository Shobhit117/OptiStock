"""
Event / festival calendar features (`EventCalendar`).

What this module does
---------------------
Turns a list of event occurrences (holidays, festivals, sporting events, commercial sales
such as Big Billion Days, ...) into rich date-level event-context features instead of a
single ``is_event`` flag:

| Column | Meaning |
|---|---|
| ``is_event_day`` | 1 on any day covered by an event |
| ``event_name`` / ``event_type`` | primary active event (``"none"`` otherwise) — categorical |
| ``event_count`` | number of overlapping events on the day |
| ``event_duration`` / ``event_day_index`` | length of the primary event and 1-based position within it |
| ``days_to_event`` / ``days_since_event`` | days until the next event start / since the last event end (capped at ``max_distance``) |
| ``next_event_name`` | the next upcoming event within ``pre_window`` days (categorical) |
| ``is_pre_event_window`` / ``is_post_event_window`` | festival preparation / post-festival periods |
| ``event_phase`` | ``"pre"``, ``"event"``, ``"post"`` or ``"none"`` (categorical) |
| ``is_event_affected`` | 1 if the day is in any event's pre / event / post window (used to build *normal-day* baselines) |
| ``is_commercial_event`` | 1 if an active event is flagged ``is_commercial`` |
| ``days_to_<event>`` | signed distance to the nearest occurrence of each tracked event, clipped to ``+-max_distance`` (negative = after) — lets models learn event-specific response curves |
| ``event_frac_trailing_<w>`` | fraction of the previous ``w`` days that were event days (contamination of trailing rolling windows) |

Events can come from an explicit table and/or be derived from the Hindu calendar
(``hindu_festivals=HinduCalendar(...)``).
"""
from __future__ import annotations

import re
from typing import Any, ClassVar, Sequence

import numpy as np
import pandas as pd

from probabilistic_modeling.features.calendars.base import CalendarSource, register_source, source_from_config

NO_EVENT = "none"


def _slug(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_").lower()


def _normalize_events(events: Any) -> list[dict[str, Any]]:
    if events is None:
        return []
    df = pd.DataFrame(events).copy()
    if df.empty:
        return []
    if "date" not in df.columns or "event_name" not in df.columns:
        raise ValueError("events must contain 'date' and 'event_name' columns")
    df = df[df["event_name"].notna() & (df["event_name"].astype(str) != "") & (df["event_name"].astype(str) != NO_EVENT)]
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["event_name"] = df["event_name"].astype(str)
    df["event_type"] = df["event_type"].fillna("event").astype(str) if "event_type" in df.columns else "event"
    df["duration_days"] = (
        pd.to_numeric(df["duration_days"], errors="coerce").fillna(1).astype(int).clip(lower=1)
        if "duration_days" in df.columns
        else 1
    )
    df["is_commercial"] = (
        pd.to_numeric(df["is_commercial"], errors="coerce").fillna(0).astype(int) if "is_commercial" in df.columns else 0
    )
    cols = ["date", "event_name", "event_type", "duration_days", "is_commercial"]
    df = df[cols].drop_duplicates(["date", "event_name"]).sort_values(["date", "event_name"])
    return [{k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in r.items()} for r in df.to_dict("records")]


@register_source
class EventCalendar(CalendarSource):
    """
    Event-context calendar source.

    Parameters
    ----------
    events : DataFrame or list of dict, optional
        Columns ``date``, ``event_name`` and optionally ``event_type``, ``duration_days`` (>= 1,
        consecutive days starting at ``date``) and ``is_commercial`` (0/1).
    hindu_festivals : HinduCalendar or dict, optional
        If given, festivals derived via :meth:`HinduCalendar.festival_events` are added for the
        requested date range (explicit ``events`` with the same name and date win).
    pre_window, post_window : int
        Size (days) of the preparation and post-event windows.
    max_distance : int
        Cap for ``days_to_event`` / ``days_since_event`` / ``days_to_<event>``.
    track_events : sequence of str, optional
        Event names for which signed ``days_to_<event>`` proximity columns are produced.
    trailing_windows : sequence of int
        Windows ``w`` for ``event_frac_trailing_<w>``.
    """

    kind: ClassVar[str] = "events"

    def __init__(
        self,
        events: Any = None,
        hindu_festivals: Any = None,
        pre_window: int = 7,
        post_window: int = 3,
        max_distance: int = 60,
        track_events: Sequence[str] | None = None,
        trailing_windows: Sequence[int] = (28,),
    ):
        self.events = _normalize_events(events)
        if hindu_festivals is not None and not isinstance(hindu_festivals, dict):
            hindu_festivals = hindu_festivals.to_config()
        self.hindu_festivals = hindu_festivals
        self.pre_window = int(pre_window)
        self.post_window = int(post_window)
        self.max_distance = int(max_distance)
        self.track_events = list(track_events) if track_events is not None else []
        self.trailing_windows = [int(w) for w in trailing_windows]

    def params(self) -> dict[str, Any]:
        return {
            "events": list(self.events),
            "hindu_festivals": self.hindu_festivals,
            "pre_window": self.pre_window,
            "post_window": self.post_window,
            "max_distance": self.max_distance,
            "track_events": list(self.track_events),
            "trailing_windows": list(self.trailing_windows),
        }

    def categorical_columns(self) -> list[str]:
        return ["event_name", "event_type", "next_event_name", "event_phase"]

    @classmethod
    def from_wide_calendar(
        cls,
        calendar_df: pd.DataFrame,
        date_col: str = "date",
        name_cols: Sequence[str] = ("event_name_1", "event_name_2"),
        type_cols: Sequence[str] | None = ("event_type_1", "event_type_2"),
        **kwargs: Any,
    ) -> "EventCalendar":
        """
        Builds an :class:`EventCalendar` from a wide calendar table (e.g. M5 ``calendar.csv`` with
        ``event_name_1`` / ``event_type_1`` / ``event_name_2`` / ``event_type_2``). Missing columns are skipped.
        """
        parts = []
        type_cols = list(type_cols) if type_cols is not None else [None] * len(name_cols)
        for n_col, t_col in zip(name_cols, type_cols):
            if n_col not in calendar_df.columns:
                continue
            part = pd.DataFrame({"date": calendar_df[date_col], "event_name": calendar_df[n_col]})
            part["event_type"] = calendar_df[t_col] if (t_col is not None and t_col in calendar_df.columns) else "event"
            parts.append(part)
        events = pd.concat(parts, ignore_index=True) if parts else None
        return cls(events=events, **kwargs)

    # ------------------------------------------------------------------
    def instances(self, start: Any, end: Any) -> pd.DataFrame:
        """
        Event occurrences overlapping ``[start, end]`` (with explicit and Hindu-derived events merged).

        Returns columns ``event_name, event_type, start, end, duration_days, is_commercial`` where
        ``end`` is the inclusive last day.
        """
        start_ts, end_ts = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        frames = []
        if self.events:
            frames.append(pd.DataFrame(self.events))
        if self.hindu_festivals is not None:
            hindu = source_from_config(self.hindu_festivals)
            fest = hindu.festival_events(start_ts - pd.Timedelta(days=60), end_ts + pd.Timedelta(days=60))
            if not fest.empty:
                fest = fest.assign(is_commercial=0, date=fest["date"].dt.strftime("%Y-%m-%d"))
                frames.append(fest)
        if not frames:
            return pd.DataFrame(columns=["event_name", "event_type", "start", "end", "duration_days", "is_commercial"])
        ev = pd.concat(frames, ignore_index=True).drop_duplicates(["date", "event_name"], keep="first")
        ev["start"] = pd.to_datetime(ev["date"]).dt.normalize()
        ev["duration_days"] = ev["duration_days"].fillna(1).astype(int)
        ev["is_commercial"] = ev["is_commercial"].fillna(0).astype(int)
        ev["end"] = ev["start"] + pd.to_timedelta(ev["duration_days"] - 1, unit="D")
        ev = ev[(ev["end"] >= start_ts - pd.Timedelta(days=self.max_distance)) & (ev["start"] <= end_ts + pd.Timedelta(days=self.max_distance))]
        cols = ["event_name", "event_type", "start", "end", "duration_days", "is_commercial"]
        return ev[cols].sort_values(["start", "event_name"]).reset_index(drop=True)

    def build(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        dates = pd.DatetimeIndex(dates).normalize()
        n = len(dates)
        d_int = dates.to_numpy(dtype="datetime64[D]").astype(np.int64)
        inst = self.instances(dates.min(), dates.max())
        cap = self.max_distance

        out = pd.DataFrame({"date": dates})
        event_count = np.zeros(n, dtype=np.int64)
        primary_dur = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
        primary_name = np.full(n, NO_EVENT, dtype=object)
        primary_type = np.full(n, NO_EVENT, dtype=object)
        day_index = np.zeros(n, dtype=np.int64)
        commercial = np.zeros(n, dtype=np.int64)

        if len(inst):
            s_int = inst["start"].to_numpy(dtype="datetime64[D]").astype(np.int64)
            e_int = inst["end"].to_numpy(dtype="datetime64[D]").astype(np.int64)
            for k in range(len(inst)):
                lo = np.searchsorted(d_int, s_int[k], side="left")
                hi = np.searchsorted(d_int, e_int[k], side="right")
                if hi <= lo:
                    continue
                sl = slice(lo, hi)
                event_count[sl] += 1
                dur = int(inst["duration_days"].iat[k])
                if inst["is_commercial"].iat[k]:
                    commercial[sl] = 1
                better = dur < primary_dur[sl]
                idx = np.arange(lo, hi)[better]
                primary_dur[idx] = dur
                primary_name[idx] = inst["event_name"].iat[k]
                primary_type[idx] = inst["event_type"].iat[k]
                day_index[idx] = d_int[idx] - s_int[k] + 1
            order_s = np.argsort(s_int, kind="stable")
            s_sorted = s_int[order_s]
            nxt = np.searchsorted(s_sorted, d_int, side="left")
            has_next = nxt < len(s_sorted)
            days_to = np.where(has_next, s_sorted[np.clip(nxt, 0, len(s_sorted) - 1)] - d_int, cap)
            next_name = np.where(
                has_next, inst["event_name"].to_numpy()[order_s][np.clip(nxt, 0, len(s_sorted) - 1)], NO_EVENT
            )
            e_sorted = np.sort(e_int)
            prv = np.searchsorted(e_sorted, d_int, side="left") - 1  # last end strictly before d
            has_prev = prv >= 0
            days_since = np.where(has_prev, d_int - e_sorted[np.clip(prv, 0, len(e_sorted) - 1)], cap)
        else:
            days_to = np.full(n, cap, dtype=np.int64)
            days_since = np.full(n, cap, dtype=np.int64)
            next_name = np.full(n, NO_EVENT, dtype=object)

        is_event = event_count > 0
        days_to = np.minimum(days_to, cap).astype(np.int64)
        days_since = np.where(is_event, 0, np.minimum(days_since, cap)).astype(np.int64)
        pre = (~is_event) & (days_to >= 1) & (days_to <= self.pre_window)
        post = (~is_event) & (days_since >= 1) & (days_since <= self.post_window)

        out["is_event_day"] = is_event.astype(np.int64)
        out["event_name"] = primary_name
        out["event_type"] = primary_type
        out["event_count"] = event_count
        out["event_duration"] = np.where(is_event, primary_dur, 0).astype(np.int64)
        out["event_day_index"] = day_index
        out["days_to_event"] = days_to
        out["days_since_event"] = days_since
        out["next_event_name"] = np.where((days_to >= 1) & (days_to <= self.pre_window), next_name, NO_EVENT)
        out["is_pre_event_window"] = pre.astype(np.int64)
        out["is_post_event_window"] = post.astype(np.int64)
        out["event_phase"] = np.select([is_event, pre, post], ["event", "pre", "post"], default=NO_EVENT)
        out["is_event_affected"] = (is_event | pre | post).astype(np.int64)
        out["is_commercial_event"] = commercial

        for name in self.track_events:
            col = f"days_to_{_slug(name)}"
            sub = inst[inst["event_name"] == name] if len(inst) else inst
            if len(sub) == 0:
                out[col] = cap
                continue
            starts = np.sort(sub["start"].to_numpy(dtype="datetime64[D]").astype(np.int64))
            j = np.searchsorted(starts, d_int)
            fwd = np.where(j < len(starts), starts[np.clip(j, 0, len(starts) - 1)] - d_int, 10**6)
            bwd = np.where(j > 0, starts[np.clip(j - 1, 0, len(starts) - 1)] - d_int, -(10**6))
            signed = np.where(np.abs(bwd) < np.abs(fwd), bwd, fwd)
            out[col] = np.clip(signed, -cap, cap).astype(np.int64)

        ev_f = is_event.astype(np.float64)
        csum = np.concatenate([[0.0], np.cumsum(ev_f)])
        for w in self.trailing_windows:
            hi = np.arange(n)
            lo = np.maximum(hi - w, 0)
            cnt = np.maximum(hi - lo, 1)
            out[f"event_frac_trailing_{w}"] = (csum[hi] - csum[lo]) / cnt
        return out
