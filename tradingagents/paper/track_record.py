"""Each agent's call from a run, settled against the paper trade that run produced.

When a position closes, every agent that made a directional call in that run gets a row: was its direction right
about the move from entry to exit, and what R-multiple would following it have made. These rows are the data a
leaderboard will be built from.

Only agents that make a structured call are scored. The Market, News and Fundamentals analysts write free text with
no stance, so they get an unscored row, and the Bull, Bear and three risk debaters argue assigned sides, so they
make no call of their own. Reading a stance out of their prose would need a model, or a guess.
"""

from __future__ import annotations

import re
from collections import OrderedDict

LONG, SHORT, FLAT = "long", "short", "flat"

_RATING_DIRECTION = {"buy": LONG, "overweight": LONG, "hold": FLAT, "underweight": SHORT, "sell": SHORT}
_SENTIMENT_DIRECTION = {"bullish": LONG, "mildly bullish": LONG, "neutral": FLAT, "mixed": FLAT,
                        "mildly bearish": SHORT, "bearish": SHORT}

UNSCORED_ANALYSTS = ("Market Analyst", "News Analyst", "Fundamentals Analyst")


def _labelled(text: str | None, label: str) -> str | None:
    match = re.search(rf"\*\*{re.escape(label)}\*\*\s*:?\s*\**\s*([A-Za-z ]+?)\s*\**\s*(?:\(|\n|$)", text or "")
    return match.group(1).strip() if match else None


def extract_agent_calls(state: dict) -> list[dict]:
    """The structured calls in a run's state (or its saved state log), one dict per agent."""
    calls = []

    def add(agent: str, direction: str | None, raw: str | None) -> None:
        calls.append({"agent": agent, "call": direction, "raw": raw})

    sentiment = _labelled(state.get("sentiment_report"), "Overall Sentiment:")
    add("Sentiment Analyst", _SENTIMENT_DIRECTION.get((sentiment or "").lower()), sentiment)
    plan = _labelled(state.get("investment_plan"), "Recommendation")
    add("Research Manager", _RATING_DIRECTION.get((plan or "").lower()), plan)
    action = _labelled(state.get("trader_investment_plan"), "Action")
    add("Trader", _RATING_DIRECTION.get((action or "").lower()), action)
    rating = state.get("final_rating")
    add("Portfolio Manager", _RATING_DIRECTION.get((rating or "").lower()), rating)
    trade = (state.get("trade_proposal") or {}).get("direction")
    add("Portfolio Manager (trade)", trade if trade in (LONG, SHORT, FLAT) else None, trade)
    for agent in UNSCORED_ANALYSTS:
        add(agent, None, "free-text report, no structured call")
    return calls


def settle_on_close(ledger, trade: dict) -> None:
    """Append one track-record row per agent call in ``trade``'s run. Safe to call twice."""
    done = {(r["position_id"], r["agent"]) for r in ledger.track_record}
    for call in trade.get("agent_calls") or []:
        if (trade["id"], call["agent"]) in done:
            continue
        direction = call.get("call")
        scored = direction in (LONG, SHORT) and trade["move"] in ("up", "down")
        correct = (direction == LONG) == (trade["move"] == "up") if scored else None
        # Following the call means taking its side of the same trade: the same R if it agreed with the trade,
        # the mirror of it if it disagreed. Gross of costs.
        r = (1 if direction == trade["direction"] else -1) * trade["gross_r"] if scored else None
        ledger.track_record.append({
            "run_id": trade["run_id"], "position_id": trade["id"], "ticker": trade["ticker"],
            "agent": call["agent"], "call": direction, "raw": call.get("raw"),
            "trade_direction": trade["direction"], "move": trade["move"], "exit_reason": trade["exit_reason"],
            "closed_at": trade["closed_at"], "trade_r": trade["r_multiple"], "correct": correct, "r_multiple": r,
        })


def agent_stats(ledger) -> OrderedDict:
    """Per agent: calls, scored calls, right calls, hit rate, mean and total R. The leaderboard's raw data."""
    stats: OrderedDict = OrderedDict()
    for row in ledger.track_record:
        s = stats.setdefault(row["agent"], {"calls": 0, "scored": 0, "right": 0, "total_r": 0.0})
        s["calls"] += 1
        if row["correct"] is not None:
            s["scored"] += 1
            s["right"] += bool(row["correct"])
            s["total_r"] += row["r_multiple"]
    for s in stats.values():
        s["hit_rate"] = s["right"] / s["scored"] if s["scored"] else None
        s["mean_r"] = s["total_r"] / s["scored"] if s["scored"] else None
    return stats


def render(ledger) -> str:
    stats = agent_stats(ledger)
    if not stats:
        return ""
    lines = ["AGENT TRACK RECORD (settled when each trade closes; R is gross of costs)"]
    for agent, s in stats.items():
        if s["scored"]:
            lines.append(f"  {agent:<27} scored {s['scored']}/{s['calls']}  right {s['right']} "
                         f"({s['hit_rate']:.0%})  mean R {s['mean_r']:+.2f}  total R {s['total_r']:+.2f}")
        else:
            lines.append(f"  {agent:<27} scored 0/{s['calls']}  (no directional call to score)")
    return "\n".join(lines)
