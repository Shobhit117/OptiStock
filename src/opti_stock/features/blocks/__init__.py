"""
Pluggable, serializable feature blocks for :class:`~opti_stock.time_series.DiscreteTimeSeries` (`opti_stock.features.blocks`).
"""
from opti_stock.features.blocks.calendar_blocks import (
    AnnualLagBlock,
    CalendarFeatureBlock,
    DemandStatsBlock,
    EventLiftBlock,
)
from opti_stock.features.blocks.grid import (
    FeatureBlock,
    PanelGrid,
    PeriodDateMapper,
    PeriodGrid,
    _BLOCK_REGISTRY,
    _attach,
    _dedupe_registrations,
    _dimension_on_grid,
    _reduce_daily_to_superdaily_periods,
    _unwrap,
    feature_block_from_config,
    register_block,
)
from opti_stock.features.blocks.hierarchy_intraday import (
    HierarchyBlock,
    IntradayFeatureBlock,
    _attach_strided_slot_means,
)

__all__ = [
    "AnnualLagBlock",
    "CalendarFeatureBlock",
    "DemandStatsBlock",
    "EventLiftBlock",
    "FeatureBlock",
    "HierarchyBlock",
    "IntradayFeatureBlock",
    "PanelGrid",
    "PeriodDateMapper",
    "PeriodGrid",
    "feature_block_from_config",
    "register_block",
]
