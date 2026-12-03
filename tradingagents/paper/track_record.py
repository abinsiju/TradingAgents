"""Each agent's call from a run, settled against the paper trade that run produced.

When a position closes, every agent that made a call in that run gets a row. There are two kinds of call:

* A direction (long, short or flat) with an optional 1-5 confidence: the analysts' STANCE line, the Research Manager's
  recommendation, the Trader's action, the Portfolio Manager's rating and trade. It is scored right or wrong against
  the entry-to-exit move, and given the R of taking its side.
* A probability that an event happens: the Bull's chance that the price rises and the Bear's chance that it falls
  (their "my side is right"), and the chance that the trade loses, from the three risk debaters and, once it exists,
  the Devil's Advocate. It is scored
  with a Brier score, (probability - outcome) squared, so being confidently wrong costs more than being cautious.
  A coin-flip forecast scores 0.25; lower is better.

Nothing here calls a model. The stance and probability lines are written by the agents in the same call as their
prose and read back by regular expression (``agents/stance.py``). A call with no readable line is recorded and left
unscored.
"""

from __future__ import annotations

import logging
import re
from collections import OrderedDict

from tradingagents.agents.stance import parse_stance

logger = logging.getLogger(__name__)

LONG, SHORT, FLAT = "long", "short", "flat"

# Events a probability can be about, and how a closed trade settles each.
MARKET_UP, MARKET_DOWN, TRADE_LOSES = "market_up", "market_down", "trade_loses"

_RATING_DIRECTION = {"buy": LONG, "overweight": LONG, "hold": FLAT, "underweight": SHORT, "sell": SHORT}
_SENTIMENT_DIRECTION = {"bullish": LONG, "mildly bullish": LONG, "neutral": FLAT, "mixed": FLAT,
                        "mildly bearish": SHORT, "bearish": SHORT}
_STANCE_DIRECTION = {"bullish": LONG, "bearish": SHORT, "neutral": FLAT}

# (state key, agent) for the four analysts, each ending its report with a STANCE line.
ANALYST_REPORTS = (("market_report", "Market Analyst"), ("sentiment_report", "Sentiment Analyst"),
                   ("news_report", "News Analyst"), ("fundamentals_report", "Fundamentals Analyst"))


def _labelled(text: str | None, label: str) -> str | None:
    match = re.search(rf"\*\*{re.escape(label)}\*\*\s*:?\s*\**\s*([A-Za-z ]+?)\s*\**\s*(?:\(|\n|$)", text or "")
    return match.group(1).strip() if match else None


def extract_agent_calls(state: dict) -> list[dict]:
    """The calls in a run's state (or its saved state log), one dict per agent."""
    calls = []

    def direction_call(agent, direction, raw, confidence=None):
        calls.append({"agent": agent, "call": direction, "raw": raw, "confidence": confidence})

    def probability_call(agent, percent, event, matches_trader=False):
        calls.append({"agent": agent, "call": None, "event": event, "matches_trader": matches_trader,
                      "probability": None if percent is None else float(percent) / 100,
                      "raw": None if percent is None else f"{percent:g}%"})

    for key, agent in ANALYST_REPORTS:
        stance = parse_stance(state.get(key))
        if stance:
            direction_call(agent, _STANCE_DIRECTION[stance[0]], f"{stance[0]} ({stance[1]}/5)", stance[1])
        elif agent == "Sentiment Analyst":      # a log from before the STANCE line: use the band
            band = _labelled(state.get(key), "Overall Sentiment:")
            direction_call(agent, _SENTIMENT_DIRECTION.get((band or "").lower()), band)
        else:
            direction_call(agent, None, "no STANCE line in the report")

    debate = state.get("investment_debate_state") or {}
    probability_call("Bull Researcher", debate.get("bull_probability"), MARKET_UP)
    probability_call("Bear Researcher", debate.get("bear_probability"), MARKET_DOWN)

    risk = state.get("risk_debate_state") or {}
    for key, agent in (("aggressive", "Aggressive Analyst"), ("conservative", "Conservative Analyst"),
                       ("neutral", "Neutral Analyst")):
        probability_call(agent, risk.get(f"{key}_probability"), TRADE_LOSES, matches_trader=True)

    plan = _labelled(state.get("investment_plan"), "Recommendation")
    direction_call("Research Manager", _RATING_DIRECTION.get((plan or "").lower()), plan)
    action = _labelled(state.get("trader_investment_plan"), "Action")
    direction_call("Trader", _RATING_DIRECTION.get((action or "").lower()), action)
    rating = state.get("final_rating")
    direction_call("Portfolio Manager", _RATING_DIRECTION.get((rating or "").lower()), rating)
    trade = (state.get("trade_proposal") or {}).get("direction")
    direction_call("Portfolio Manager (trade)", trade if trade in (LONG, SHORT, FLAT) else None, trade)
    return calls


def _outcome(event: str | None, trade: dict) -> int | None:
    """1 if ``event`` happened over the life of ``trade``, 0 if not, None if it cannot be told."""
    if event == MARKET_UP:
        return None if trade["move"] == "flat" else int(trade["move"] == "up")
    if event == MARKET_DOWN:
        return None if trade["move"] == "flat" else int(trade["move"] == "down")
    if event == TRADE_LOSES:
        return int(trade["pnl"] < 0)
    return None


def _trader_mismatch(call: dict, trade: dict) -> str | None:
    """Why a risk debater's probability cannot be scored against ``trade``, or None if it can."""
    if not call.get("matches_trader") or call.get("probability") is None:
        return None
    traders = [c.get("call") for c in trade.get("agent_calls") or [] if c["agent"] == "Trader"]
    proposed = traders[0] if traders else None
    if proposed not in (LONG, SHORT, FLAT):
        return "the Trader's direction is unreadable, so it cannot be matched to the executed trade"
    if proposed != trade["direction"]:
        return (f"the Trader proposed {proposed} but the executed trade is {trade['direction']}: "
                "the probability was about a different trade")
    return None


def settle_on_close(ledger, trade: dict) -> None:
    """Append one track-record row per agent call in ``trade``'s run. Safe to call twice."""
    done = {(r["position_id"], r["agent"]) for r in ledger.track_record}
    for call in trade.get("agent_calls") or []:
        if (trade["id"], call["agent"]) in done:
            continue
        row = {
            "run_id": trade["run_id"], "position_id": trade["id"], "ticker": trade["ticker"],
            "agent": call["agent"], "call": call.get("call"), "raw": call.get("raw"),
            "confidence": call.get("confidence"), "event": call.get("event"),
            "probability": call.get("probability"), "outcome": None, "brier": None,
            "trade_direction": trade["direction"], "move": trade["move"], "exit_reason": trade["exit_reason"],
            "closed_at": trade["closed_at"], "trade_r": trade["r_multiple"], "correct": None, "r_multiple": None,
            "unscored_reason": None,
        }
        direction = call.get("call")
        if direction in (LONG, SHORT) and trade["move"] in ("up", "down"):
            row["correct"] = (direction == LONG) == (trade["move"] == "up")
            # Following the call means taking its side of the same trade: the same R if it agreed with the
            # trade, the mirror of it if it disagreed. Gross of costs.
            row["r_multiple"] = (1 if direction == trade["direction"] else -1) * trade["gross_r"]
        probability = call.get("probability")
        # The risk debaters weigh the Trader's proposal. They are scored on the executed trade only when it
        # has the Trader's direction; otherwise their probability was about a different trade.
        mismatch = _trader_mismatch(call, trade)
        if mismatch:
            row["unscored_reason"] = mismatch
            logger.info("%s on %s left unscored: %s", call["agent"], trade["run_id"], mismatch)
        elif probability is not None:
            outcome = _outcome(call.get("event"), trade)
            if outcome is not None:
                row["outcome"], row["correct"] = outcome, bool(outcome)
                row["brier"] = (probability - outcome) ** 2
        ledger.track_record.append(row)


def agent_stats(ledger) -> OrderedDict:
    """Per agent: calls, scored calls, right calls, hit rate, mean and total R, and mean Brier score.

    The leaderboard's raw data. A direction caller has R and a hit rate; a probability caller has a Brier score.
    """
    stats: OrderedDict = OrderedDict()
    for row in ledger.track_record:
        s = stats.setdefault(row["agent"], {"calls": 0, "scored": 0, "right": 0, "r_n": 0, "total_r": 0.0,
                                            "brier_n": 0, "total_brier": 0.0})
        s["calls"] += 1
        if row["correct"] is not None:
            s["scored"] += 1
            s["right"] += bool(row["correct"])
        if row.get("r_multiple") is not None:
            s["r_n"] += 1
            s["total_r"] += row["r_multiple"]
        if row.get("brier") is not None:
            s["brier_n"] += 1
            s["total_brier"] += row["brier"]
    for s in stats.values():
        s["hit_rate"] = s["right"] / s["scored"] if s["scored"] else None
        s["mean_r"] = s["total_r"] / s["r_n"] if s["r_n"] else None
        s["mean_brier"] = s["total_brier"] / s["brier_n"] if s["brier_n"] else None
    return stats


def render(ledger) -> str:
    stats = agent_stats(ledger)
    if not stats:
        return ""
    lines = ["AGENT TRACK RECORD (settled when each trade closes; R is gross of costs; Brier 0.25 = coin flip, lower is better)"]
    for agent, s in stats.items():
        if not s["scored"]:
            why = sorted({r["unscored_reason"] for r in ledger.track_record
                          if r["agent"] == agent and r.get("unscored_reason")})
            note = "the trade differs from the Trader's proposal" if why else "no readable call to score"
            lines.append(f"  {agent:<27} scored 0/{s['calls']}  ({note})")
            continue
        text = f"  {agent:<27} scored {s['scored']}/{s['calls']}  right {s['right']} ({s['hit_rate']:.0%})"
        if s["mean_r"] is not None:
            text += f"  mean R {s['mean_r']:+.2f}  total R {s['total_r']:+.2f}"
        if s["mean_brier"] is not None:
            text += f"  mean Brier {s['mean_brier']:.3f}"
        lines.append(text)
    return "\n".join(lines)
