"""Rolling temporal train/test section builders (`M5Section`, `PanelSection`)."""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd


@dataclass(frozen=True, init=False)
class M5Section:
    """
    Specification of a single train/test temporal section on an integer-indexed panel.

    Period-generic properties and keyword arguments (`train_start_period`, `train_end_period`,
    `test_start_period`, `test_end_period`, `warmup_periods`, `eval_start_period`, `train_periods`,
    `test_periods`, `eval_periods`) are exposed alongside the legacy M5 `*_day` / `*_days`
    attributes. `PanelSection` is provided as the canonical granularity-neutral type alias.

    Attributes
    ----------
    section_id : int
        1-based section index.
    name : str
        Human-readable identifier (e.g. ``"sec_01_p1_379"`` or ``"sec_01_d1_379"``).
    train_start_day : int
        First inclusive training period in the section.
    train_end_day : int
        Last inclusive training period in the section (`train_start_day + train_days - 1`).
    test_start_day : int
        First inclusive out-of-sample test period (`train_end_day + 1`).
    test_end_day : int
        Last inclusive out-of-sample test period (`test_start_day + test_days - 1`).
    warmup_periods : int, default 0
        Optional simulation warm-up (transient) periods at the start of the test window before
        scored evaluation begins (`0 <= warmup_periods < test_periods`).
    """

    section_id: int
    name: str
    train_start_day: int
    train_end_day: int
    test_start_day: int
    test_end_day: int
    warmup_periods: int = 0

    def __init__(
        self,
        section_id: int,
        name: str,
        train_start_day: int | None = None,
        train_end_day: int | None = None,
        test_start_day: int | None = None,
        test_end_day: int | None = None,
        warmup_periods: int = 0,
        *,
        train_start_period: int | None = None,
        train_end_period: int | None = None,
        test_start_period: int | None = None,
        test_end_period: int | None = None,
        warmup_days: int | None = None,
    ) -> None:
        tr_s = train_start_period if train_start_period is not None else train_start_day
        tr_e = train_end_period if train_end_period is not None else train_end_day
        te_s = test_start_period if test_start_period is not None else test_start_day
        te_e = test_end_period if test_end_period is not None else test_end_day
        if tr_s is None or tr_e is None or te_s is None or te_e is None:
            raise TypeError(
                "M5Section / PanelSection requires train_start, train_end, test_start, and test_end "
                "(via *_period or *_day arguments)."
            )
        w_per = int(warmup_days) if warmup_days is not None else int(warmup_periods)
        n_test = int(te_e) - int(te_s) + 1
        if w_per < 0 or w_per >= n_test:
            raise ValueError(
                f"'warmup_periods' ({w_per}) must satisfy 0 <= warmup_periods < test_periods ({n_test})."
            )
        object.__setattr__(self, "section_id", int(section_id))
        object.__setattr__(self, "name", str(name))
        object.__setattr__(self, "train_start_day", int(tr_s))
        object.__setattr__(self, "train_end_day", int(tr_e))
        object.__setattr__(self, "test_start_day", int(te_s))
        object.__setattr__(self, "test_end_day", int(te_e))
        object.__setattr__(self, "warmup_periods", w_per)

    @property
    def train_start_period(self) -> int:
        """First inclusive training period in the section."""
        return self.train_start_day

    @property
    def train_end_period(self) -> int:
        """Last inclusive training period in the section."""
        return self.train_end_day

    @property
    def test_start_period(self) -> int:
        """First inclusive test period in the section (includes any simulation warm-up window)."""
        return self.test_start_day

    @property
    def test_end_period(self) -> int:
        """Last inclusive test period in the section."""
        return self.test_end_day

    @property
    def warmup_days(self) -> int:
        """Backward-compatible alias for :attr:`warmup_periods`."""
        return self.warmup_periods

    @property
    def eval_start_period(self) -> int:
        """First inclusive scored evaluation period after `warmup_periods` (`test_start_period + warmup_periods`)."""
        return self.test_start_day + self.warmup_periods

    @property
    def eval_start_day(self) -> int:
        """Backward-compatible alias for :attr:`eval_start_period`."""
        return self.eval_start_period

    @property
    def train_periods(self) -> int:
        """Number of periods in the training window."""
        return self.train_end_day - self.train_start_day + 1

    @property
    def test_periods(self) -> int:
        """Total number of periods in the out-of-sample test window (including `warmup_periods`)."""
        return self.test_end_day - self.test_start_day + 1

    @property
    def eval_periods(self) -> int:
        """Number of scored evaluation periods after excluding `warmup_periods`."""
        return self.test_periods - self.warmup_periods

    @property
    def train_days(self) -> int:
        """Number of days/periods in the training window (alias for `train_periods`)."""
        return self.train_periods

    @property
    def test_days(self) -> int:
        """Number of days/periods in the test window (alias for `test_periods`)."""
        return self.test_periods

    @property
    def eval_days(self) -> int:
        """Number of scored evaluation days/periods (alias for `eval_periods`)."""
        return self.eval_periods

PanelSection = M5Section

def build_panel_sections(
    min_period: int = 1,
    max_period: int = 1941,
    train_periods: int = 365,
    test_periods: int = 14,
    step_periods: int | None = None,
    max_sections: int | None = None,
    start_period: int | None = None,
    warmup_periods: int = 0,
    *,
    prefix: str = "p",
    warmup_days: int | None = None,
) -> list[PanelSection]:
    """
    Partition the integer period range ``[min_period, max_period]`` into ``PanelSection``
    windows, each with ``train_periods`` of training data followed by ``test_periods`` of
    out-of-sample evaluation (whose first ``warmup_periods`` periods are reserved as optional
    simulation warm-up).
    """
    if train_periods < 1 or test_periods < 1:
        raise ValueError("'train_periods' and 'test_periods' must be >= 1.")
    w_per = int(warmup_days) if warmup_days is not None else int(warmup_periods)
    if w_per < 0 or w_per >= int(test_periods):
        raise ValueError(f"'warmup_periods' ({w_per}) must satisfy 0 <= warmup_periods < test_periods ({test_periods}).")
    stride = int(step_periods) if step_periods is not None else int(train_periods)
    if stride < 1:
        raise ValueError("'step_periods' must be >= 1.")

    cur_start = int(start_period) if start_period is not None else int(min_period)
    if cur_start < min_period:
        raise ValueError(f"'start_period' ({cur_start}) cannot be less than 'min_period' ({min_period}).")

    sections: list[PanelSection] = []
    sec_id = 1
    while cur_start + train_periods + test_periods - 1 <= max_period:
        train_end = cur_start + train_periods - 1
        test_start = train_end + 1
        test_end = test_start + test_periods - 1
        sections.append(
            M5Section(
                section_id=sec_id,
                name=f"sec_{sec_id:02d}_{prefix}{cur_start}_{test_end}",
                train_start_period=cur_start,
                train_end_period=train_end,
                test_start_period=test_start,
                test_end_period=test_end,
                warmup_periods=w_per,
            )
        )
        if max_sections is not None and len(sections) >= int(max_sections):
            break
        cur_start += stride
        sec_id += 1

    if not sections:
        raise ValueError(
            f"Cannot build any section with train_periods={train_periods}, test_periods={test_periods} "
            f"within [{cur_start}, {max_period}]."
        )
    return sections

def build_m5_sections(
    min_day: int = 1,
    max_day: int = 1941,
    train_days: int = 365,
    test_days: int = 14,
    step_days: int | None = None,
    max_sections: int | None = None,
    start_day: int | None = None,
    warmup_days: int = 0,
    *,
    warmup_periods: int | None = None,
) -> list[M5Section]:
    """
    Partition the day range ``[min_day, max_day]`` into ``M5Section`` windows, each with
    ``train_days`` (default 365, ~1 year) of training data followed by ``test_days``
    (default 14) days of forecast evaluation.

    Parameters
    ----------
    min_day : int, default 1
        Earliest day available in the dataset.
    max_day : int, default 1941
        Latest day available in the dataset.
    train_days : int, default 365
        Number of training days per section (~1 year).
    test_days : int, default 14
        Number of test/evaluation days immediately following the training window.
    step_days : int, optional
        Stride (in days) between consecutive sections. Defaults to ``train_days`` (365) so
        sections cover consecutive 1-year training blocks across the dataset; pass a smaller
        value (e.g. ``90`` or ``180``) for overlapping rolling windows.
    max_sections : int, optional
        Maximum number of sections to return.
    start_day : int, optional
        Explicit starting day for the first section (defaults to ``min_day``).
    warmup_days : int, default 0
        Optional simulation warm-up days at the start of each test window (`warmup_periods` alias
        is also accepted).
    """
    w_per = int(warmup_periods) if warmup_periods is not None else int(warmup_days)
    if train_days < 1 or test_days < 1:
        raise ValueError("'train_days' and 'test_days' must be >= 1.")
    if w_per < 0 or w_per >= int(test_days):
        raise ValueError(f"'warmup_days' ({w_per}) must satisfy 0 <= warmup_days < test_days ({test_days}).")
    stride = int(step_days) if step_days is not None else int(train_days)
    if stride < 1:
        raise ValueError("'step_days' must be >= 1.")

    cur_start = int(start_day) if start_day is not None else int(min_day)
    if cur_start < min_day:
        raise ValueError(f"'start_day' ({cur_start}) cannot be less than 'min_day' ({min_day}).")

    sections: list[M5Section] = []
    sec_id = 1
    while cur_start + train_days + test_days - 1 <= max_day:
        train_end = cur_start + train_days - 1
        test_start = train_end + 1
        test_end = test_start + test_days - 1
        sections.append(
            M5Section(
                section_id=sec_id,
                name=f"sec_{sec_id:02d}_d{cur_start}_{test_end}",
                train_start_day=cur_start,
                train_end_day=train_end,
                test_start_day=test_start,
                test_end_day=test_end,
                warmup_periods=w_per,
            )
        )
        if max_sections is not None and len(sections) >= int(max_sections):
            break
        cur_start += stride
        sec_id += 1

    if not sections:
        raise ValueError(
            f"Cannot build any section with train_days={train_days}, test_days={test_days} "
            f"within [{cur_start}, {max_day}]."
        )
    return sections
