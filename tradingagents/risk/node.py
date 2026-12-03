"""The risk manager as a graph node: after the Portfolio Manager, before the run ends. No model calls."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, date, datetime, time

from tradingagents.agents.schemas import TradeDirection, TradeProposal
from tradingagents.risk.limits import RiskLimits
from tradingagents.risk.manager import MarketContext, RiskManager, RiskStatus
from tradingagents.trade import flat_proposal

logger = logging.getLogger(__name__)

ATR_PERIOD_NOTE = "ATR is stockstats' 14-period average true range, the same one the Market Analyst reads"


def load_market_context(ticker: str, trade_date: str) -> MarketContext:
    """ATR and last close for ``ticker`` as of ``trade_date``, from the same price data the analysts use."""
    from stockstats import wrap

    from tradingagents.dataflows.vendors.yahoo.snapshot import _verified_rows

    rows = _verified_rows(ticker, trade_date)
    atr = float(wrap(rows.copy())["atr"].iloc[-1])
    last = float(rows["Close"].iloc[-1])
    return MarketContext(atr=atr if atr == atr else None, last_price=last if last == last else None)


def decision_time(trade_date: str, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> datetime:
    """When the trade would be taken: now for today's run, else after the close of the analysis date."""
    current = now()
    try:
        analysed = date.fromisoformat(trade_date)
    except ValueError:
        return current
    if analysed >= current.date():
        return current
    return datetime.combine(analysed, time(21, 0), tzinfo=UTC)


def create_risk_manager_node(
    limits: RiskLimits,
    market_loader: Callable[[str, str], MarketContext] = load_market_context,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
):
    manager = RiskManager(limits)

    def risk_manager_node(state) -> dict:
        ticker = state["company_of_interest"]
        trade_date = state.get("trade_date", "")
        try:
            proposal = TradeProposal.model_validate(state.get("trade_proposal") or {})
        except Exception as exc:
            proposal = flat_proposal(ticker, f"the trade proposal in state was unreadable: {exc}")

        market = None
        if proposal.direction != TradeDirection.FLAT:
            try:
                market = market_loader(ticker, trade_date)
            except Exception as exc:  # no market data closes the gate; the manager reports it
                logger.warning("risk manager could not load market data for %s: %s", ticker, exc)

        decision = manager.evaluate(proposal, market, decision_time(trade_date, now))
        if decision.status == RiskStatus.REJECT:
            logger.warning("risk manager rejected the %s trade for %s: %s",
                           proposal.direction.value, ticker, "; ".join(decision.reasons))
        return {"risk_decision": decision.to_dict()}

    return risk_manager_node
