"""The paper account as the PortfolioContext the decision agents read: what is really held, and the free cash."""

from __future__ import annotations

from tradingagents.portfolio import PortfolioContext, Position
from tradingagents.risk.limits import RiskLimits
from tradingagents.risk.manager import PaperLedger


def paper_portfolio(limits: RiskLimits, ledger: PaperLedger | None = None) -> PortfolioContext:
    """The paper ledger's open positions (long positive, short negative) and cash.

    Cash is equity (the starting equity plus realized P&L) less the notional of the open positions, never below
    zero. Orders still waiting to fill are not holdings. An empty ledger is a flat book, which is a true fact
    about the paper account, so the agents may rely on it.
    """
    ledger = ledger if ledger is not None else PaperLedger.load(limits.ledger_path)
    open_positions = [p for p in ledger.positions if p.get("id")]
    equity = limits.equity + ledger.total_pnl()
    notional = sum(p["notional"] for p in ledger.positions)
    return PortfolioContext(
        cash=max(equity - notional, 0.0),
        currency="USD",
        positions=[Position(ticker=p["ticker"], quantity=p["units"] * (1 if p["direction"] == "long" else -1),
                            average_price=p["entry"]) for p in open_positions],
    )
