"""The fill and exit rules for paper trades, as pure functions of one daily bar.

Daily bars hide the order of events inside a day, so every rule picks the pessimistic reading:

* A market entry fills at the bar's open, slipped against the trader.
* A limit entry fills only if the bar trades *through* the limit (a long needs a low strictly below it, a short
  a high strictly above it). It fills at the limit, or at the open when the open is already better.
* A stop that was gapped through closes at the open; otherwise it closes at the stop.
* A take-profit closes at the take-profit price, gap or not.
* When a bar reaches both the stop and the take-profit, the stop is assumed to have been hit first.
* On the bar where a limit order fills, only the stop is checked: the take-profit may have been reached before the
  fill, so it is not counted until the next bar.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Bar:
    date: date
    open: float
    high: float
    low: float
    close: float


STOP = "stop"
STOP_GAP = "stop_gap"
TAKE_PROFIT = "take_profit"


def market_fill(direction: str, bar: Bar, slippage_bps: float) -> float:
    """The next bar's open, moved against the trader by the slippage."""
    slip = slippage_bps / 10_000
    return bar.open * (1 + slip) if direction == "long" else bar.open * (1 - slip)


def limit_fill(direction: str, limit: float, bar: Bar) -> float | None:
    """The fill price if ``bar`` trades through ``limit``, else None."""
    if direction == "long":
        return min(limit, bar.open) if bar.low < limit else None
    return max(limit, bar.open) if bar.high > limit else None


def exit_check(direction: str, stop: float, target: float, bar: Bar, check_target: bool = True):
    """``(price, reason)`` if the bar closes the position, else None. The stop is checked first."""
    if direction == "long":
        if bar.open < stop:
            return bar.open, STOP_GAP
        if bar.low <= stop:
            return stop, STOP
        if check_target and bar.high >= target:
            return target, TAKE_PROFIT
    else:
        if bar.open > stop:
            return bar.open, STOP_GAP
        if bar.high >= stop:
            return stop, STOP
        if check_target and bar.low <= target:
            return target, TAKE_PROFIT
    return None
