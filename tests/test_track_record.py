"""Settling each agent's call against the paper trade its run produced."""

from datetime import date

import pytest

from tradingagents.paper import Bar, PaperExecutor, agent_stats, extract_agent_calls, render_track_record
from tradingagents.paper.track_record import settle_on_close
from tradingagents.risk import PaperLedger, RiskDecision, RiskLimits, RiskStatus
from tradingagents.agents.schemas import TradeProposal

STATE = {
    "market_report": "technicals...\n\nSTANCE: direction=bearish; confidence=4",
    "news_report": "news...\n\nSTANCE: direction=bullish; confidence=2",
    "fundamentals_report": "filings...\n\nSTANCE: direction=neutral; confidence=3",
    "investment_debate_state": {"bull_probability": 35.0, "bear_probability": 65.0},
    "risk_debate_state": {"aggressive_probability": 20.0, "conservative_probability": 70.0,
                          "neutral_probability": 45.0},
    "sentiment_report": "**Overall Sentiment:** **Mildly Bearish** (Score: 3.5/10)\n**Confidence:** Low\n\nnarrative\n\n"
                        "STANCE: direction=bearish; confidence=2",
    "investment_plan": "**Recommendation**: Underweight\n\n**Rationale**: r\n\n**Strategic Actions**: a",
    "trader_investment_plan": "**Action**: Sell\n\n**Reasoning**: r\n\nFINAL TRANSACTION PROPOSAL: **SELL**",
    "final_rating": "Underweight",
    "trade_proposal": {"ticker": "GLD", "direction": "short"},
}


def calls_by_agent(state):
    return {c["agent"]: c for c in extract_agent_calls(state)}


@pytest.mark.unit
class TestExtract:
    def test_each_structured_call_is_read_into_a_direction(self):
        c = calls_by_agent(STATE)
        assert c["Sentiment Analyst"]["call"] == "short" and c["Sentiment Analyst"]["raw"] == "bearish (2/5)"
        assert c["Research Manager"]["call"] == "short" and c["Trader"]["call"] == "short"
        assert c["Portfolio Manager"]["call"] == "short" and c["Portfolio Manager (trade)"]["call"] == "short"

    @pytest.mark.parametrize("band, direction", [("Bullish", "long"), ("Mildly Bullish", "long"),
                                                 ("Neutral", "flat"), ("Mixed", "flat"),
                                                 ("Mildly Bearish", "short"), ("Bearish", "short")])
    def test_every_sentiment_band_maps_to_a_direction(self, band, direction):
        state = {"sentiment_report": f"**Overall Sentiment:** **{band}** (Score: 5.0/10)\n"}
        assert calls_by_agent(state)["Sentiment Analyst"]["call"] == direction

    @pytest.mark.parametrize("rating, direction", [("Buy", "long"), ("Overweight", "long"), ("Hold", "flat"),
                                                   ("Underweight", "short"), ("Sell", "short")])
    def test_every_rating_maps_to_a_direction(self, rating, direction):
        state = {"final_rating": rating, "investment_plan": f"**Recommendation**: {rating}\n",
                 "trader_investment_plan": f"**Action**: {rating}\n"}
        c = calls_by_agent(state)
        assert c["Portfolio Manager"]["call"] == c["Research Manager"]["call"] == direction

    def test_every_analyst_is_scored_from_its_stance_line(self):
        c = calls_by_agent(STATE)
        assert (c["Market Analyst"]["call"], c["Market Analyst"]["confidence"]) == ("short", 4)
        assert (c["News Analyst"]["call"], c["News Analyst"]["confidence"]) == ("long", 2)
        assert (c["Fundamentals Analyst"]["call"], c["Fundamentals Analyst"]["confidence"]) == ("flat", 3)
        assert (c["Sentiment Analyst"]["call"], c["Sentiment Analyst"]["confidence"]) == ("short", 2)

    def test_the_stance_line_wins_over_the_sentiment_band(self):
        state = {"sentiment_report": "**Overall Sentiment:** **Bullish** (Score: 8/10)\n\nSTANCE: direction=bearish; confidence=5"}
        assert calls_by_agent(state)["Sentiment Analyst"]["call"] == "short"

    def test_an_analyst_without_a_stance_line_is_recorded_but_not_guessed(self):
        c = calls_by_agent({"market_report": "a long report that never says"})
        assert c["Market Analyst"]["call"] is None and "no STANCE line" in c["Market Analyst"]["raw"]

    def test_bull_and_bear_give_a_probability_for_their_event(self):
        c = calls_by_agent(STATE)
        assert (c["Bull Researcher"]["probability"], c["Bull Researcher"]["event"]) == (0.35, "market_up")
        assert (c["Bear Researcher"]["probability"], c["Bear Researcher"]["event"]) == (0.65, "market_down")
        assert c["Bull Researcher"]["call"] is None

    def test_a_missing_probability_is_recorded_unscored(self):
        c = calls_by_agent({"investment_debate_state": {"bull_probability": None}})
        assert c["Bull Researcher"]["probability"] is None and c["Bear Researcher"]["probability"] is None

    def test_a_missing_or_unreadable_section_is_no_call_not_a_guess(self):
        c = calls_by_agent({"investment_plan": "no label here", "final_rating": "REVIEW"})
        assert c["Research Manager"]["call"] is None and c["Portfolio Manager"]["call"] is None
        assert c["Sentiment Analyst"]["call"] is None

    def test_each_risk_debater_gives_a_probability_that_the_trade_loses(self):
        c = calls_by_agent(STATE)
        for agent, p in (("Aggressive Analyst", 0.2), ("Conservative Analyst", 0.7), ("Neutral Analyst", 0.45)):
            assert (c[agent]["probability"], c[agent]["event"], c[agent]["call"]) == (p, "trade_loses", None)

    def test_a_missing_risk_probability_is_recorded_unscored(self):
        assert calls_by_agent({"risk_debate_state": {}})["Neutral Analyst"]["probability"] is None


def trade(direction="long", move="up", gross_r=2.0, **kw):
    base = {"id": "P0001", "run_id": "GLD:2026-12-02", "ticker": "GLD", "direction": direction, "move": move,
            "gross_r": gross_r, "r_multiple": gross_r - 0.1, "exit_reason": "take_profit",
            "closed_at": "2026-12-04", "agent_calls": [
                {"agent": "Bull-ish", "call": "long", "raw": "Buy"}, {"agent": "Bear-ish", "call": "short", "raw": "Sell"},
                {"agent": "Fence", "call": "flat", "raw": "Hold"}, {"agent": "Free text", "call": None, "raw": "x"}]}
    base.update(kw)
    return base


def settled(t):
    ledger = PaperLedger()
    settle_on_close(ledger, t)
    return {r["agent"]: r for r in ledger.track_record}


@pytest.mark.unit
class TestSettlement:
    def test_a_winning_long_rewards_the_long_call_and_punishes_the_short_call(self):
        rows = settled(trade("long", "up", 2.0))
        assert rows["Bull-ish"]["correct"] is True and rows["Bull-ish"]["r_multiple"] == 2.0
        assert rows["Bear-ish"]["correct"] is False and rows["Bear-ish"]["r_multiple"] == -2.0

    def test_a_stopped_out_long_punishes_the_long_call(self):
        rows = settled(trade("long", "down", -1.0, exit_reason="stop"))
        assert rows["Bull-ish"]["correct"] is False and rows["Bull-ish"]["r_multiple"] == -1.0
        assert rows["Bear-ish"]["correct"] is True and rows["Bear-ish"]["r_multiple"] == 1.0

    def test_a_winning_short_rewards_the_short_call(self):
        rows = settled(trade("short", "down", 1.5))
        assert rows["Bear-ish"]["correct"] is True and rows["Bear-ish"]["r_multiple"] == 1.5
        assert rows["Bull-ish"]["correct"] is False and rows["Bull-ish"]["r_multiple"] == -1.5

    def test_a_gap_loss_counts_its_full_r(self):
        rows = settled(trade("long", "down", -1.6, exit_reason="stop_gap"))
        assert rows["Bull-ish"]["r_multiple"] == -1.6

    def test_a_flat_or_missing_call_is_recorded_but_not_scored(self):
        rows = settled(trade())
        for name in ("Fence", "Free text"):
            assert rows[name]["correct"] is None and rows[name]["r_multiple"] is None

    def test_a_move_of_exactly_zero_scores_nobody(self):
        rows = settled(trade("long", "flat", 0.0))
        assert rows["Bull-ish"]["correct"] is None

    def test_rows_carry_the_run_trade_and_outcome(self):
        row = settled(trade())["Bull-ish"]
        assert (row["run_id"], row["position_id"], row["ticker"]) == ("GLD:2026-12-02", "P0001", "GLD")
        assert (row["trade_direction"], row["move"], row["closed_at"]) == ("long", "up", "2026-12-04")
        assert row["trade_r"] == pytest.approx(1.9) and row["exit_reason"] == "take_profit"

    def test_settling_twice_adds_nothing(self):
        ledger = PaperLedger()
        t = trade()
        settle_on_close(ledger, t)
        settle_on_close(ledger, t)
        assert len(ledger.track_record) == 4

    def test_a_trade_without_calls_adds_no_rows(self):
        ledger = PaperLedger()
        settle_on_close(ledger, trade(agent_calls=[]))
        assert ledger.track_record == []


@pytest.mark.unit
class TestStatsAndReport:
    def _ledger(self):
        ledger = PaperLedger()
        settle_on_close(ledger, trade("long", "up", 2.0))
        settle_on_close(ledger, trade("long", "down", -1.0, id="P0002", run_id="GLD:2"))
        return ledger

    def test_stats_accumulate_per_agent(self):
        stats = agent_stats(self._ledger())
        assert stats["Bull-ish"] == {"calls": 2, "scored": 2, "right": 1, "r_n": 2, "total_r": 1.0, "hit_rate": 0.5,
                                     "mean_r": 0.5, "brier_n": 0, "total_brier": 0.0, "mean_brier": None}
        assert stats["Bear-ish"]["right"] == 1 and stats["Bear-ish"]["total_r"] == -1.0
        assert stats["Fence"]["scored"] == 0 and stats["Fence"]["hit_rate"] is None

    def test_the_report_lists_every_agent(self):
        text = render_track_record(self._ledger())
        assert "AGENT TRACK RECORD" in text and "Bull-ish" in text and "right 1 (50%)" in text
        assert "no readable call to score" in text

    def test_no_closed_trades_no_report(self):
        assert render_track_record(PaperLedger()) == ""


def bar(d, o, h, l, c):  # noqa: E741
    return Bar(d, o, h, l, c)


@pytest.mark.unit
def test_the_executor_settles_a_run_when_its_position_closes(tmp_path):
    limits = RiskLimits(risk_dir=tmp_path, slippage_bps=0.0)
    bars = [bar(date(2026, 12, 3), 101.0, 103.0, 99.0, 102.0), bar(date(2026, 12, 4), 100.0, 101.0, 94.0, 96.0)]
    ex = PaperExecutor(limits, PaperLedger(), bars=lambda t, a, u: [b for b in bars if a < b.date <= u],
                       on_close=settle_on_close)
    decision = RiskDecision(status=RiskStatus.APPROVE, ticker="GLD", direction="short", units=20.0,
                            risk_amount=100.0, risk_pct=1.0)
    state = {**STATE, "trade_proposal": {"ticker": "GLD", "direction": "long"}, "final_rating": "Buy",
             "investment_plan": "**Recommendation**: Buy\n", "trader_investment_plan": "**Action**: Buy\n"}
    ex.submit(TradeProposal(ticker="GLD", direction="long", entry=100.0, stop_loss=95.0, take_profit=110.0,
                            risk_percent=1.0, valid_until="2026-12-08"), decision, run_id="GLD:2026-12-02",
              trade_date="2026-12-02", agent_calls=extract_agent_calls(state))
    ex.update(date(2026, 12, 4))

    rows = {r["agent"]: r for r in ex.ledger.track_record}
    assert len(rows) == 13 and ex.ledger.closed[0]["exit_reason"] == "stop"
    assert rows["Portfolio Manager"]["correct"] is False and rows["Portfolio Manager"]["r_multiple"] == pytest.approx(-1.0)
    assert rows["Sentiment Analyst"]["correct"] is True and rows["Sentiment Analyst"]["r_multiple"] == pytest.approx(1.0)
    # The stopped-out long fell: the bearish Market Analyst and the Bear were right, the News Analyst and Bull wrong.
    assert rows["Market Analyst"]["correct"] is True and rows["Market Analyst"]["confidence"] == 4
    assert rows["News Analyst"]["correct"] is False and rows["Fundamentals Analyst"]["correct"] is None
    # The long was stopped out, so the trade lost: the cautious Conservative was right, the Aggressive was not.
    assert rows["Conservative Analyst"]["outcome"] == 1 and rows["Conservative Analyst"]["brier"] == pytest.approx(0.09)
    assert rows["Aggressive Analyst"]["outcome"] == 1 and rows["Aggressive Analyst"]["brier"] == pytest.approx(0.64)
    assert rows["Bear Researcher"]["brier"] == pytest.approx((0.65 - 1) ** 2)
    assert rows["Bull Researcher"]["brier"] == pytest.approx((0.35 - 0) ** 2)


def prob_trade(**kw):
    base = trade("long", "up", 2.0, pnl=190.0, agent_calls=[
        {"agent": "Bull", "call": None, "event": "market_up", "probability": 0.8, "raw": "80%"},
        {"agent": "Bear", "call": None, "event": "market_down", "probability": 0.8, "raw": "80%"},
        {"agent": "Devil", "call": None, "event": "trade_loses", "probability": 0.3, "raw": "30%"},
        {"agent": "Silent", "call": None, "event": "market_up", "probability": None, "raw": None}])
    base.update(kw)
    return base


@pytest.mark.unit
class TestBrierScoring:
    def test_a_confident_right_call_scores_low_and_a_confident_wrong_one_high(self):
        rows = settled(prob_trade())
        assert rows["Bull"]["brier"] == pytest.approx(0.04) and rows["Bull"]["outcome"] == 1
        assert rows["Bull"]["correct"] is True and rows["Bull"]["r_multiple"] is None
        assert rows["Bear"]["brier"] == pytest.approx(0.64) and rows["Bear"]["outcome"] == 0
        assert rows["Bear"]["correct"] is False

    def test_being_confidently_wrong_costs_more_than_being_cautiously_wrong(self):
        def brier(p):
            t = prob_trade(agent_calls=[{"agent": "A", "call": None, "event": "market_down", "probability": p}])
            return settled(t)["A"]["brier"]
        assert brier(0.95) > brier(0.6) > brier(0.5) - 1e-9 or brier(0.95) > brier(0.6)
        assert brier(0.95) == pytest.approx(0.9025) and brier(0.6) == pytest.approx(0.36)
        assert brier(0.5) == pytest.approx(0.25)

    def test_the_bears_event_is_a_fall(self):
        rows = settled(prob_trade(direction="short", move="down", gross_r=2.0, pnl=190.0))
        assert rows["Bear"]["outcome"] == 1 and rows["Bull"]["outcome"] == 0

    def test_the_devils_advocate_is_scored_on_whether_the_trade_lost(self):
        win = settled(prob_trade(pnl=190.0))["Devil"]
        loss = settled(prob_trade(pnl=-102.0, move="down", gross_r=-1.0))["Devil"]
        assert win["outcome"] == 0 and win["brier"] == pytest.approx(0.09) and win["correct"] is False
        assert loss["outcome"] == 1 and loss["brier"] == pytest.approx(0.49) and loss["correct"] is True

    def test_a_trade_that_loses_only_to_costs_still_counts_as_a_loss(self):
        row = settled(prob_trade(pnl=-2.0, gross_r=0.0, move="up"))["Devil"]
        assert row["outcome"] == 1

    def test_a_flat_move_leaves_the_market_probabilities_unscored(self):
        rows = settled(prob_trade(move="flat", pnl=-2.0))
        assert rows["Bull"]["brier"] is None and rows["Bear"]["brier"] is None
        assert rows["Devil"]["brier"] is not None

    def test_a_missing_probability_is_recorded_and_unscored(self):
        row = settled(prob_trade())["Silent"]
        assert row["probability"] is None and row["brier"] is None and row["correct"] is None

    def test_stats_report_the_mean_brier_score(self):
        ledger = PaperLedger()
        settle_on_close(ledger, prob_trade())
        settle_on_close(ledger, prob_trade(id="P0002", run_id="GLD:2", move="down", gross_r=-1.0, pnl=-102.0))
        stats = agent_stats(ledger)
        assert stats["Bull"]["brier_n"] == 2 and stats["Bull"]["mean_brier"] == pytest.approx((0.04 + 0.64) / 2)
        assert stats["Bull"]["mean_r"] is None and stats["Bull"]["right"] == 1
        text = render_track_record(ledger)
        assert "mean Brier 0.340" in text and "Brier 0.25 = coin flip" in text


def risk_trade(trader_call, direction="long", **kw):
    calls = [{"agent": "Trader", "call": trader_call, "raw": "x"},
             {"agent": "Aggressive Analyst", "call": None, "event": "trade_loses", "probability": 0.2,
              "raw": "20%", "matches_trader": True},
             {"agent": "Devil", "call": None, "event": "trade_loses", "probability": 0.3, "raw": "30%"}]
    return trade(direction, "up" if direction == "long" else "down", 2.0, pnl=190.0, agent_calls=calls, **kw)


@pytest.mark.unit
class TestRiskDebatersNeedTheSameTrade:
    def test_they_are_scored_when_the_executed_trade_matches_the_traders_proposal(self):
        row = settled(risk_trade("long", "long"))["Aggressive Analyst"]
        assert row["brier"] == pytest.approx(0.04) and row["unscored_reason"] is None

    def test_they_are_scored_for_a_matching_short_too(self):
        row = settled(risk_trade("short", "short"))["Aggressive Analyst"]
        assert row["brier"] is not None

    @pytest.mark.parametrize("trader, executed", [("short", "long"), ("long", "short"), ("flat", "long"),
                                                  ("flat", "short")])
    def test_they_are_unscored_when_the_trade_differs_from_the_traders_proposal(self, trader, executed):
        row = settled(risk_trade(trader, executed))["Aggressive Analyst"]
        assert row["brier"] is None and row["correct"] is None and row["outcome"] is None
        assert f"Trader proposed {trader} but the executed trade is {executed}" in row["unscored_reason"]
        assert row["probability"] == 0.2                       # still recorded

    def test_an_unreadable_trader_call_cannot_be_matched(self):
        row = settled(risk_trade(None, "long"))["Aggressive Analyst"]
        assert row["brier"] is None and "unreadable" in row["unscored_reason"]

    def test_the_reason_is_logged(self, caplog):
        with caplog.at_level("INFO", logger="tradingagents.paper.track_record"):
            settled(risk_trade("short", "long"))
        assert "Aggressive Analyst" in caplog.text and "left unscored" in caplog.text
        assert "different trade" in caplog.text

    def test_other_probability_callers_are_not_held_to_the_match(self):
        row = settled(risk_trade("short", "long"))["Devil"]
        assert row["brier"] is not None and row["unscored_reason"] is None

    def test_the_report_says_why_they_are_unscored(self):
        ledger = PaperLedger()
        settle_on_close(ledger, risk_trade("short", "long"))
        text = render_track_record(ledger)
        assert "Aggressive Analyst" in text and "the trade differs from the Trader's proposal" in text

    def test_extraction_marks_exactly_the_three_risk_debaters(self):
        marked = {c["agent"] for c in extract_agent_calls(STATE) if c.get("matches_trader")}
        assert marked == {"Aggressive Analyst", "Conservative Analyst", "Neutral Analyst"}
