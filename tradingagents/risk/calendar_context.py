"""The next high-impact events, written out with their dates for every agent to read.

Agents guessed at event timing ("a binary Fed decision is hours away" a week before the meeting). This gives them
the real next three events from the news calendar, each with its date, how many days after the analysis date it
falls, and the window in which the risk manager will not start a trade.
"""

from __future__ import annotations

import logging
from datetime import datetime

from tradingagents.risk.limits import RiskLimits
from tradingagents.risk.manager import CALENDAR_TZ, CalendarEvent, load_calendar
from tradingagents.risk.node import decision_time

logger = logging.getLogger(__name__)

HOW_MANY = 3


def next_events(events: list[CalendarEvent], after: datetime, count: int = HOW_MANY) -> list[CalendarEvent]:
    """The ``count`` earliest events that start after ``after``."""
    return sorted((e for e in events if e.start_utc > after), key=lambda e: e.start_utc)[:count]


def build_calendar_context(events: list[CalendarEvent], trade_date: str, now: datetime) -> str:
    """The paragraph for the agents. ``now`` is when the decision is taken (see ``decision_time``)."""
    upcoming = next_events(events, now)
    if not upcoming:
        return ("Upcoming high-impact US events: none listed after this date in the news calendar. Do not assume "
                "one is imminent.")
    analysed = now.astimezone(CALENDAR_TZ).date()
    lines = [f"Next {len(upcoming)} high-impact US events after {trade_date} (America/New_York; from the official "
             "Fed and BLS schedules):"]
    for number, event in enumerate(upcoming, 1):
        local = event.start_utc.astimezone(CALENDAR_TZ)
        days = (local.date() - analysed).days
        start, end = (t.astimezone(CALENDAR_TZ) for t in event.window)
        when = "later the same day" if days == 0 else "the next day" if days == 1 else f"{days} days later"
        lines.append(f"{number}. {local:%a %Y-%m-%d %H:%M} ET: {event.name} ({when}; no new trade starts "
                     f"{start:%H:%M} to {end:%H:%M} ET)")
    lines.append("Use these dates. Do not call an event imminent unless it is listed here as close, and do not "
                 "invent others.")
    return "\n".join(lines)


def calendar_for_run(limits: RiskLimits, trade_date: str, now: datetime | None = None) -> str:
    """The calendar paragraph for a run. Never raises: an unreadable calendar is reported as such."""
    try:
        events = load_calendar(limits.calendar_path, limits.blackout_minutes)
    except Exception as exc:
        logger.warning("calendar context: the news calendar is unreadable: %s", exc)
        return ("Upcoming high-impact US events: the news calendar could not be read, so event dates are unknown. "
                "Do not guess them.")
    return build_calendar_context(events, trade_date, now or decision_time(trade_date))
