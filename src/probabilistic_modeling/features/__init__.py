"""
Feature engineering building blocks.

Architecture (mirrors ``docs/guides/feature-engineering.md``)::

    GregorianCalendar   HinduCalendar   EventCalendar        <- calendar sources
                 \\           |           /
                   CalendarDimension                          <- date mappings, annual anchors, event context
                  /                     \\
    DemandStatsBlock / HierarchyBlock    AnnualLagBlock / EventLiftBlock / CalendarFeatureBlock
                  \\                     /
          DiscreteTimeSeries.add_feature_block(...)           <- SKU x location x date features
                            |
          GLM / hurdle GLM / CatBoost count & quantile models
"""
from probabilistic_modeling.features.blocks import (
    AnnualLagBlock,
    CalendarFeatureBlock,
    DemandStatsBlock,
    EventLiftBlock,
    FeatureBlock,
    HierarchyBlock,
    IntradayFeatureBlock,
    PeriodDateMapper,
    PeriodGrid,
    feature_block_from_config,
    register_block,
)
from probabilistic_modeling.features.calendar_dimension import (
    ANCHOR_CONTEXT_CATEGORICAL,
    ANCHOR_CONTEXT_NUMERIC,
    ANCHORS,
    CalendarDimension,
)
from probabilistic_modeling.features.calendars import (
    DEFAULT_FESTIVAL_RULES,
    MASA_NAMES,
    CalendarSource,
    EventCalendar,
    FestivalRule,
    GregorianCalendar,
    HinduCalendar,
    register_source,
    source_from_config,
)

__all__ = [
    "ANCHORS",
    "ANCHOR_CONTEXT_CATEGORICAL",
    "ANCHOR_CONTEXT_NUMERIC",
    "AnnualLagBlock",
    "CalendarDimension",
    "CalendarFeatureBlock",
    "CalendarSource",
    "DEFAULT_FESTIVAL_RULES",
    "DemandStatsBlock",
    "EventCalendar",
    "EventLiftBlock",
    "FeatureBlock",
    "FestivalRule",
    "GregorianCalendar",
    "HierarchyBlock",
    "HinduCalendar",
    "IntradayFeatureBlock",
    "MASA_NAMES",
    "PeriodDateMapper",
    "PeriodGrid",
    "feature_block_from_config",
    "register_block",
    "register_source",
    "source_from_config",
]
