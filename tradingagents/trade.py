"""Checking the Portfolio Manager's TradeProposal in plain code.

The model writes the proposal; this decides whether it is usable. An invalid
proposal never reaches the risk manager as written: it becomes a flat proposal
that carries the reason, and the reason is logged. Nothing here calls a model.
"""

from __future__ import annotations

import logging
import math
import re
from datetime import date, datetime, timedelta

from tradingagents.agents.schemas import PortfolioRating, TradeDirection, TradeProposal

logger = logging.getLogger(__name__)

# A proposal is a plan for the next few sessions, not a standing order.
MAX_VALID_DAYS = 30

_LONG_RATINGS = {PortfolioRating.BUY.value, PortfolioRating.OVERWEIGHT.value}
_SHORT_RATINGS = {PortfolioRating.SELL.value, PortfolioRating.UNDERWEIGHT.value}


def flat_proposal(ticker: str, reason: str) -> TradeProposal:
    """A proposal to stay out, with the reason it is flat."""
    return TradeProposal(ticker=ticker, direction=TradeDirection.FLAT, rationale=reason)


def _positive(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _parse_date(value) -> date | None:
    try:
        return datetime.strptime(str(value), "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def trade_problems(proposal: TradeProposal, trade_date: str, rating: str | None = None) -> list[str]:
    """Every reason this proposal is unusable; empty when it is fine. Flat is always fine."""
    if proposal.direction == TradeDirection.FLAT:
        return []

    problems: list[str] = []
    entry, stop, target = proposal.entry, proposal.stop_loss, proposal.take_profit
    levels = {"entry": entry, "stop_loss": stop, "take_profit": target}
    for name, value in levels.items():
        if value is None:
            problems.append(f"{name} is missing")
        elif not _positive(value):
            problems.append(f"{name} must be a positive price, got {value}")

    if all(_positive(v) for v in levels.values()):
        if proposal.direction == TradeDirection.LONG and not stop < entry < target:
            problems.append(
                f"a long needs stop_loss < entry < take_profit, got {stop} / {entry} / {target}")
        if proposal.direction == TradeDirection.SHORT and not target < entry < stop:
            problems.append(
                f"a short needs take_profit < entry < stop_loss, got {target} / {entry} / {stop}")

    risk = proposal.risk_percent
    if not _positive(risk):
        problems.append(f"risk_percent must be positive, got {risk}")
    elif risk > 100:
        problems.append(f"risk_percent cannot exceed 100, got {risk}")

    analysed = _parse_date(trade_date)
    until = _parse_date(proposal.valid_until)
    if until is None:
        problems.append(f"valid_until must be a YYYY-MM-DD date, got {proposal.valid_until!r}")
    elif analysed is not None:
        if until < analysed:
            problems.append(f"valid_until {until} is before the analysis date {analysed}")
        elif until > analysed + timedelta(days=MAX_VALID_DAYS):
            problems.append(f"valid_until {until} is more than {MAX_VALID_DAYS} days after {analysed}")

    if rating:
        if proposal.direction == TradeDirection.LONG and rating in _SHORT_RATINGS:
            problems.append(f"a long contradicts the {rating} rating")
        if proposal.direction == TradeDirection.SHORT and rating in _LONG_RATINGS:
            problems.append(f"a short contradicts the {rating} rating")
        if rating == PortfolioRating.HOLD.value:
            problems.append("a Hold rating allows no new trade")
    return problems


def validate_trade_proposal(
    proposal: TradeProposal | None,
    *,
    ticker: str,
    trade_date: str,
    rating: str | None = None,
    missing_reason: str = "the Portfolio Manager gave no trade proposal",
) -> tuple[TradeProposal, list[str]]:
    """The proposal to use, and why it is not the one the model wrote.

    The ticker is always the run's own, whatever the model wrote. An invalid or
    absent proposal becomes flat; the reasons come back and are logged.
    """
    if proposal is None:
        logger.warning("Trade proposal for %s on %s is flat: %s", ticker, trade_date, missing_reason)
        return flat_proposal(ticker, missing_reason), [missing_reason]

    proposal = proposal.model_copy(update={"ticker": ticker})
    problems = trade_problems(proposal, trade_date, rating)
    if not problems:
        return proposal, []

    reason = "invalid trade proposal made flat: " + "; ".join(problems)
    logger.warning("Trade proposal for %s on %s is flat: %s", ticker, trade_date, reason)
    return flat_proposal(ticker, reason), problems


_HOLDING_TALK = re.compile(
    r"\b(?:trim(?:ming)?|(?:your|existing|current)\s+(?:holding|position|long)s?|reduc(?:e|ing)\s+(?:your\s+)?exposure)\b",
    re.IGNORECASE)


def phantom_holding_notes(proposal: TradeProposal, held_units: float | None) -> list[str]:
    """A note when a flat trade is explained by a holding the paper account does not have.

    With the book known and empty, a Sell or Underweight view is a new short or flat; "trim an existing
    holding" invents a position. The trade stays flat (nothing is lost by that), but the note and a warning
    record that the reasoning was wrong, so it cannot pass as sound.
    """
    if held_units is None or held_units != 0 or proposal.direction != TradeDirection.FLAT:
        return []
    if not _HOLDING_TALK.search(proposal.rationale or ""):
        return []
    note = "the rationale speaks of trimming or an existing holding, but the paper account holds none of this instrument"
    logger.warning("Trade proposal for %s: %s", proposal.ticker, note)
    return [note]


def render_trade_proposal(proposal: TradeProposal, problems: list[str] | None = None) -> str:
    """The proposal as markdown, for the decision text the memory log and reports carry."""
    lines = ["**Trade Proposal**", "", f"- Ticker: {proposal.ticker}", f"- Direction: {proposal.direction.value}"]
    if proposal.direction != TradeDirection.FLAT:
        lines += [
            f"- Entry: {proposal.entry}",
            f"- Stop loss: {proposal.stop_loss}",
            f"- Take profit: {proposal.take_profit}",
            f"- Risk percent of equity: {proposal.risk_percent}",
            f"- Valid until: {proposal.valid_until}",
        ]
    if proposal.rationale:
        lines.append(f"- Rationale: {proposal.rationale}")
    if problems:
        lines.append("- Validation: " + "; ".join(problems))
    return "\n".join(lines)
