"""
Abstract base class and registry for date-level calendar sources.

What this module does
---------------------
Defines :class:`CalendarSource`, the contract every calendar (Gregorian, Hindu lunisolar,
event/festival, ...) implements: given a contiguous daily date range, return one row per
date with calendar attributes. Sources are pure functions of their (JSON-serializable)
configuration, so a fitted forecaster can rebuild exactly the same calendar at inference
time from the saved feature specification.

Where it is used
----------------
- Implemented by :class:`GregorianCalendar`, :class:`HinduCalendar` and :class:`EventCalendar`.
- Combined into one table by :class:`probabilistic_modeling.features.CalendarDimension`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import pandas as pd

_SOURCE_REGISTRY: dict[str, type["CalendarSource"]] = {}


def register_source(cls: type["CalendarSource"]) -> type["CalendarSource"]:
    """Class decorator registering a :class:`CalendarSource` subclass for config round-tripping."""
    _SOURCE_REGISTRY[cls.kind] = cls
    return cls


def source_from_config(config: dict[str, Any]) -> "CalendarSource":
    """Rebuilds a calendar source from the dictionary produced by :meth:`CalendarSource.to_config`."""
    kind = config["kind"]
    if kind not in _SOURCE_REGISTRY:
        raise KeyError(f"Unknown calendar source kind '{kind}'. Registered: {sorted(_SOURCE_REGISTRY)}")
    return _SOURCE_REGISTRY[kind].from_config(config)


def daily_range(start: Any, end: Any) -> pd.DatetimeIndex:
    """Normalized inclusive daily ``DatetimeIndex`` between ``start`` and ``end``."""
    return pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")


class CalendarSource(ABC):
    """
    A deterministic, serializable generator of date-level calendar attributes.

    Subclasses must define ``kind`` (registry key), implement :meth:`build` and
    :meth:`params`, and are expected to be cheap to rebuild (vectorized NumPy / Pandas).

    Contract of :meth:`build`
    -------------------------
    Returns a DataFrame with a ``date`` column (``datetime64[ns]``, normalized, one row per
    day of ``dates``) plus the source's attribute columns. Column names must be unique across
    the sources combined in one :class:`CalendarDimension`.
    """

    kind: ClassVar[str] = "base"

    @abstractmethod
    def build(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Returns one row per date in ``dates`` with this source's calendar attributes."""

    @abstractmethod
    def params(self) -> dict[str, Any]:
        """JSON-serializable constructor keyword arguments."""

    def categorical_columns(self) -> list[str]:
        """Columns of :meth:`build` that should be treated as categorical features."""
        return []

    def to_config(self) -> dict[str, Any]:
        return {"kind": self.kind, **self.params()}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CalendarSource":
        cfg = {k: v for k, v in config.items() if k != "kind"}
        return cls(**cfg)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}({self.params()})"
