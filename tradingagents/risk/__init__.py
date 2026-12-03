"""Plain-code risk management between a TradeProposal and any execution."""

from .limits import DEFAULT_LIMITS_PATH, Group, RiskLimits, load_limits
from .manager import (
    CalendarEvent,
    MarketContext,
    PaperLedger,
    RiskDecision,
    RiskManager,
    RiskStatus,
    load_calendar,
    set_kill_switch,
)

__all__ = [
    "CalendarEvent", "DEFAULT_LIMITS_PATH", "Group", "MarketContext", "PaperLedger", "RiskDecision", "RiskLimits",
    "RiskManager", "RiskStatus", "load_calendar", "load_limits", "set_kill_switch",
]
