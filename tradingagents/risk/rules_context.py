"""The trade rules, written out for the agents that propose trades, with the numbers worked out.

The risk manager rejects a proposal that breaks a limit, so an agent that does not know the limits keeps writing
trades that cannot pass (five flat runs in a row had stops inside one ATR). This builds the paragraph the Trader and
the Portfolio Manager read: the current ATR and last close, the limits from the limits file, and the stop and target
prices those limits imply, so they propose trades that can pass.
"""

from __future__ import annotations

import math

from tradingagents.risk.limits import RiskLimits
from tradingagents.risk.manager import MarketContext, PaperLedger


def _price(value: float) -> str:
    return f"{value:,.2f}" if abs(value) >= 1 else f"{value:.4f}"


def _ticks(price: float) -> int:
    """How many price steps make one unit: cents at a dollar and above, hundredths of a cent below."""
    return 100 if price >= 1 else 10_000


def _up(value: float, ticks: int) -> float:
    return math.ceil(value * ticks - 1e-9) / ticks


def _down(value: float, ticks: int) -> float:
    return math.floor(value * ticks + 1e-9) / ticks


def minimum_levels(limits: RiskLimits, last: float, atr: float) -> dict[str, float]:
    """The nearest stop and target prices that pass the risk manager for an entry at ``last``.

    Prices are in whole price steps, and every one is rounded in the safe direction: a stop away from entry, a
    target away from entry, an entry band inward. Rounded to the nearest step instead, the stated minimum could
    fall a hair short (a stop of 343.12 and target of 323.85 on an entry of 335.41 is 1.4994, not 1.5) and an
    agent that used the numbers exactly would be rejected. The target is worked out from the rounded stop, since
    that is the distance the risk manager will measure.
    """
    t = _ticks(last)
    gap = limits.min_stop_atr * atr
    long_stop = _down(last - gap, t)
    short_stop = _up(last + gap, t)
    band = limits.max_entry_distance_atr * atr
    return {
        "long_stop": long_stop,
        "short_stop": short_stop,
        "long_target": _up(last + limits.min_reward_risk * (last - long_stop), t),
        "short_target": _down(last - limits.min_reward_risk * (short_stop - last), t),
        "stop_gap": _up(gap, t),
        "entry_low": _up(last - band, t),
        "entry_high": _down(last + band, t),
    }


def build_trade_rules_context(
    limits: RiskLimits, market: MarketContext | None, trade_date: str, equity: float | None = None,
) -> str:
    """The rules paragraph. Without a usable ATR it says so and gives the rules without the worked prices."""
    equity = limits.equity if equity is None else equity
    risk_money = equity * limits.max_risk_pct / 100
    lines = [
        "Trade rules. Code checks every proposal after you decide and rejects one that breaks them, so propose "
        "a trade that can pass or choose flat:",
    ]
    atr = market.atr if market else None
    last = market.last_price if market else None
    usable = isinstance(atr, (int, float)) and isinstance(last, (int, float)) and math.isfinite(atr) \
        and math.isfinite(last) and atr > 0 and last > 0
    if usable:
        lines.append(f"- Volatility: ATR(14) is {_price(atr)} and the last close ({trade_date}) is {_price(last)}.")
    else:
        lines.append("- Volatility: the ATR is unavailable this run, so the risk manager will reject any trade it "
                     "cannot size. Prefer flat.")
    lines.append(f"- Stop: at least {limits.min_stop_atr:g} ATR from entry, on the losing side "
                 "(below entry for a long, above entry for a short).")
    levels = minimum_levels(limits, last, atr) if usable else None
    if usable:
        lines.append(
            f"  For an entry at the last close that means a long stop at or below {_price(levels['long_stop'])} and a "
            f"short stop at or above {_price(levels['short_stop'])}. A stop closer than {_price(levels['stop_gap'])} "
            "to entry is rejected.")
    lines.append(f"- Reward: take-profit at least {limits.min_reward_risk:g} times the stop distance, on the "
                 "winning side of entry.")
    if usable:
        short_target = (f"a short take-profit at or below {_price(levels['short_target'])}"
                        if levels["short_target"] > 0 else
                        "no short is possible (its minimum take-profit would be below zero at this volatility)")
        lines.append(
            f"  With those stops that is a long take-profit at or above {_price(levels['long_target'])} and "
            f"{short_target}. These are the limits, rounded so that they pass; a stop or target a little further "
            "out is safer than one exactly on them.")
        lines.append(
            f"- Entry: within {limits.max_entry_distance_atr:g} ATR of the last close, that is between "
            f"{_price(levels['entry_low'])} and {_price(levels['entry_high'])}.")
    lines.append(
        f"- Risk: at most {limits.max_risk_pct:g}% of equity per trade (about {risk_money:,.0f} of {equity:,.0f}). "
        "Code sizes the position from your stop distance, so a wider stop means fewer shares; you give "
        "risk_percent and code does the rest.")
    lines.append("- Shorts are allowed (stop above entry)." if limits.allow_shorts
                 else "- Shorts are NOT allowed: a short proposal is rejected. Choose long or flat.")
    lines.append(f"- Losses are capped at {limits.daily_loss_pct:g}% a day and {limits.weekly_loss_pct:g}% a week, "
                 "and no new trade starts inside a high-impact news window.")
    return "\n".join(lines)


def trade_rules_for_run(limits: RiskLimits, ticker: str, trade_date: str, loader=None) -> str:
    """The rules paragraph for a run: market data loaded now, equity read from the paper ledger. Never raises."""
    import logging

    from tradingagents.risk.node import load_market_context

    logger = logging.getLogger(__name__)
    market = None
    try:
        market = (loader or load_market_context)(ticker, trade_date)
    except Exception as exc:  # no data must not stop the run; the paragraph says so
        logger.warning("trade rules: no market data for %s on %s: %s", ticker, trade_date, exc)
    try:
        equity = limits.equity + PaperLedger.load(limits.ledger_path).total_pnl()
    except Exception as exc:
        logger.warning("trade rules: paper ledger unreadable (%s); using the configured equity", exc)
        equity = None
    return build_trade_rules_context(limits, market, trade_date, equity)
