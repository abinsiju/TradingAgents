"""Daily bars for the paper executor."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import date

from tradingagents.paper.rules import Bar

# (ticker, after, until) -> bars with after < date <= until, oldest first.
BarProvider = Callable[[str, date, date], list[Bar]]


def yahoo_bars(ticker: str, after: date, until: date) -> list[Bar]:
    """Daily bars from the same Yahoo-backed cache the analysts read, as reported (no gap filling)."""
    from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv

    frame = load_ohlcv(ticker, until.isoformat(), fill_gaps=False)
    bars = []
    for row in frame.itertuples(index=False):
        day = row.Date.date() if hasattr(row.Date, "date") else date.fromisoformat(str(row.Date)[:10])
        values = (row.Open, row.High, row.Low, row.Close)
        if not after < day <= until or not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0
                                                for v in values):
            continue
        bars.append(Bar(day, float(row.Open), float(row.High), float(row.Low), float(row.Close)))
    return sorted(bars, key=lambda b: b.date)
