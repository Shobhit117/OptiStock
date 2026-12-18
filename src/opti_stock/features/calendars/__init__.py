"""Date-level calendar sources: Gregorian, Hindu lunisolar and event/festival calendars."""
from opti_stock.features.calendars.base import CalendarSource, daily_range, register_source, source_from_config
from opti_stock.features.calendars.events import EventCalendar
from opti_stock.features.calendars.gregorian import GregorianCalendar
from opti_stock.features.calendars.hindu import (
    DEFAULT_FESTIVAL_RULES,
    MASA_NAMES,
    FestivalRule,
    HinduCalendar,
)

__all__ = [
    "CalendarSource",
    "DEFAULT_FESTIVAL_RULES",
    "EventCalendar",
    "FestivalRule",
    "GregorianCalendar",
    "HinduCalendar",
    "MASA_NAMES",
    "daily_range",
    "register_source",
    "source_from_config",
]
