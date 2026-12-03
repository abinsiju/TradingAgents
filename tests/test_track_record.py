"""Settling each agent's call against the paper trade its run produced."""

from datetime import date

import pytest

from tradingagents.paper import Bar, PaperExecutor, agent_stats, extract_agent_calls, render_track_record
from tradingagents.paper.track_record import settle_on_close
from tradingagents.risk import PaperLedger, RiskDecision, RiskLimits, RiskStatus
from tradingagents.agents.schemas import TradeProposal

STATE = {
    "sentiment_report": "**Overall Sentiment:** **Mildly Bearish** (Score: 3.5/10)\n**Confidence:** Low\n\nnarrative",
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
        assert c["Sentiment Analyst"]["call"] == "short" and c["Sentiment Analyst"]["raw"] == "Mildly Bearish"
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

    def test_the_free_text_analysts_get_an_unscored_row(self):
        c = calls_by_agent(STATE)
        for name in ("Market Analyst", "News Analyst", "Fundamentals Analyst"):
            assert c[name]["call"] is None

    def test_a_missing_or_unreadable_section_is_no_call_not_a_guess(self):
        c = calls_by_agent({"investment_plan": "no label here", "final_rating": "REVIEW"})
        assert c["Research Manager"]["call"] is None and c["Portfolio Manager"]["call"] is None
        assert c["Sentiment Analyst"]["call"] is None

    def test_the_fixed_advocates_make_no_call_of_their_own(self):
        names = {c["agent"] for c in extract_agent_calls(STATE)}
        assert not names & {"Bull Researcher", "Bear Researcher", "Aggressive Analyst",
                            "Conservative Analyst", "Neutral Analyst"}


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
        assert stats["Bull-ish"] == {"calls": 2, "scored": 2, "right": 1, "total_r": 1.0,
                                     "hit_rate": 0.5, "mean_r": 0.5}
        assert stats["Bear-ish"]["right"] == 1 and stats["Bear-ish"]["total_r"] == -1.0
        assert stats["Fence"]["scored"] == 0 and stats["Fence"]["hit_rate"] is None

    def test_the_report_lists_every_agent(self):
        text = render_track_record(self._ledger())
        assert "AGENT TRACK RECORD" in text and "Bull-ish" in text and "right 1 (50%)" in text
        assert "no directional call to score" in text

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
    assert len(rows) == 8 and ex.ledger.closed[0]["exit_reason"] == "stop"
    assert rows["Portfolio Manager"]["correct"] is False and rows["Portfolio Manager"]["r_multiple"] == pytest.approx(-1.0)
    assert rows["Sentiment Analyst"]["correct"] is True and rows["Sentiment Analyst"]["r_multiple"] == pytest.approx(1.0)
    assert rows["Market Analyst"]["correct"] is None
