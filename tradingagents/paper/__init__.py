"""Simulated paper trading: fills, exits, and the account report. No broker connection."""

from .account import render, summarize, unrealized
from .bars import BarProvider, yahoo_bars
from .executor import PaperExecutor, UpdateReport, bar_close_time, completed_through
from .rules import Bar
from .track_record import (
           agent_stats,
           extract_agent_calls,
           render as render_track_record,
           settle_on_close,
)

__all__ = ["Bar", "BarProvider", "PaperExecutor", "UpdateReport", "agent_stats", "bar_close_time", "completed_through",
           "extract_agent_calls", "render", "render_track_record", "settle_on_close", "summarize", "unrealized",
           "yahoo_bars"]
