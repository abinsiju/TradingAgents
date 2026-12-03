"""The final TradeProposal: its schema, the plain-code validation, and the Portfolio Manager's use of it."""

from unittest.mock import MagicMock

import pytest

from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.schemas import (
    PortfolioDecision,
    PortfolioRating,
    TradeDirection,
    TradeProposal,
)
from tradingagents.trade import (
    MAX_VALID_DAYS,
    flat_proposal,
    render_trade_proposal,
    trade_problems,
    validate_trade_proposal,
)

DATE = "2026-12-02"


def _long(**kw):
    base = dict(ticker="GLD", direction=TradeDirection.LONG, entry=100.0, stop_loss=95.0,
                take_profit=112.0, risk_percent=0.5, rationale="r", valid_until="2026-12-04")
    base.update(kw)
    return TradeProposal(**base)


def _short(**kw):
    base = dict(ticker="GLD", direction=TradeDirection.SHORT, entry=100.0, stop_loss=105.0,
                take_profit=88.0, risk_percent=0.5, rationale="r", valid_until="2026-12-04")
    base.update(kw)
    return TradeProposal(**base)


@pytest.mark.unit
class TestSchema:
    def test_every_field_is_present(self):
        assert set(TradeProposal.model_fields) == {
            "ticker", "direction", "entry", "stop_loss", "take_profit",
            "risk_percent", "rationale", "valid_until"}

    def test_direction_is_long_short_or_flat(self):
        assert {d.value for d in TradeDirection} == {"long", "short", "flat"}

    def test_a_flat_proposal_needs_no_levels(self):
        p = TradeProposal(ticker="GLD", direction="flat")
        assert p.entry is None and p.risk_percent == 0.0

    def test_placeholder_and_percentage_prices_become_none(self):
        p = TradeProposal(ticker="GLD", direction="long", entry="N/A", stop_loss="5%", take_profit="$1,234.50")
        assert p.entry is None and p.stop_loss is None and p.take_profit == 1234.5

    def test_the_portfolio_decision_carries_a_trade(self):
        d = PortfolioDecision(rating="Buy", executive_summary="s", investment_thesis="t", trade=_long())
        assert d.trade.direction == TradeDirection.LONG


@pytest.mark.unit
class TestValidation:
    def test_a_good_long_stands(self):
        p, notes = validate_trade_proposal(_long(), ticker="GLD", trade_date=DATE, rating="Buy")
        assert notes == [] and p.direction == TradeDirection.LONG

    def test_a_good_short_stands(self):
        p, notes = validate_trade_proposal(_short(), ticker="GLD", trade_date=DATE, rating="Sell")
        assert notes == [] and p.direction == TradeDirection.SHORT

    @pytest.mark.parametrize("stop", [100.0, 101.0])
    def test_a_long_stop_must_be_below_entry(self, stop):
        assert any("long needs" in n for n in trade_problems(_long(stop_loss=stop), DATE))

    @pytest.mark.parametrize("target", [100.0, 99.0])
    def test_a_long_target_must_be_above_entry(self, target):
        assert any("long needs" in n for n in trade_problems(_long(take_profit=target), DATE))

    @pytest.mark.parametrize("stop", [100.0, 99.0])
    def test_a_short_stop_must_be_above_entry(self, stop):
        assert any("short needs" in n for n in trade_problems(_short(stop_loss=stop), DATE))

    @pytest.mark.parametrize("target", [100.0, 101.0])
    def test_a_short_target_must_be_below_entry(self, target):
        assert any("short needs" in n for n in trade_problems(_short(take_profit=target), DATE))

    @pytest.mark.parametrize("field", ["entry", "stop_loss", "take_profit"])
    @pytest.mark.parametrize("value", [0.0, -5.0, float("inf"), float("nan")])
    def test_prices_must_be_positive_and_finite(self, field, value):
        assert any(field in n for n in trade_problems(_long(**{field: value}), DATE))

    @pytest.mark.parametrize("field", ["entry", "stop_loss", "take_profit"])
    def test_a_trade_needs_every_level(self, field):
        assert any(f"{field} is missing" in n for n in trade_problems(_long(**{field: None}), DATE))

    @pytest.mark.parametrize("risk", [0.0, -1.0, None, 101.0])
    def test_risk_percent_must_be_positive_and_sane(self, risk):
        assert any("risk_percent" in n for n in trade_problems(_long(risk_percent=risk), DATE))

    @pytest.mark.parametrize("until", [None, "tomorrow", "2026-12-01", "2027-02-01"])
    def test_valid_until_must_be_a_date_in_range(self, until):
        assert any("valid_until" in n for n in trade_problems(_long(valid_until=until), DATE))

    def test_valid_until_on_the_last_allowed_day_is_fine(self):
        assert trade_problems(_long(valid_until="2027-01-01"), DATE) == []
        assert MAX_VALID_DAYS == 30

    def test_a_long_contradicting_a_sell_rating_is_invalid(self):
        assert any("contradicts" in n for n in trade_problems(_long(), DATE, rating="Underweight"))

    def test_a_short_contradicting_a_buy_rating_is_invalid(self):
        assert any("contradicts" in n for n in trade_problems(_short(), DATE, rating="Overweight"))

    def test_a_hold_rating_allows_no_new_trade(self):
        assert any("Hold" in n for n in trade_problems(_long(), DATE, rating="Hold"))

    def test_flat_is_always_fine(self):
        assert trade_problems(flat_proposal("GLD", "no edge"), DATE, rating="Hold") == []

    def test_an_invalid_proposal_becomes_flat_with_the_reason_logged(self, caplog):
        with caplog.at_level("WARNING"):
            p, notes = validate_trade_proposal(
                _long(stop_loss=101.0), ticker="GLD", trade_date=DATE, rating="Buy")
        assert p.direction == TradeDirection.FLAT and p.entry is None
        assert "invalid trade proposal made flat" in p.rationale and "long needs" in p.rationale
        assert notes and "is flat" in caplog.text

    def test_a_missing_proposal_becomes_flat(self):
        p, notes = validate_trade_proposal(None, ticker="GLD", trade_date=DATE)
        assert p.direction == TradeDirection.FLAT and notes

    def test_the_ticker_is_always_the_runs_own(self):
        p, _ = validate_trade_proposal(_long(ticker="HALLUCINATED"), ticker="GLD", trade_date=DATE)
        assert p.ticker == "GLD"

    def test_render_names_the_levels_and_any_validation_note(self):
        text = render_trade_proposal(_long(), ["some note"])
        assert "Direction: long" in text and "Stop loss: 95.0" in text and "Validation: some note" in text
        assert "Entry" not in render_trade_proposal(flat_proposal("GLD", "x"))


def _state():
    return {
        "company_of_interest": "GLD", "trade_date": DATE, "past_context": "", "investment_plan": "plan",
        "trader_investment_plan": "**Action**: Sell\n**Entry Price**: 335.8\n**Stop Loss**: 337.5",
        "risk_debate_state": {
            "history": "debate", "aggressive_history": "", "conservative_history": "",
            "neutral_history": "", "latest_speaker": "Neutral", "current_aggressive_response": "",
            "current_conservative_response": "", "current_neutral_response": "", "count": 3},
    }


def _decision(rating="Buy", trade=None):
    return PortfolioDecision(rating=rating, executive_summary="s", investment_thesis="t", trade=trade)


def _llm(*results):
    """An LLM whose structured binding returns or raises each result in turn."""
    structured = MagicMock()
    structured.invoke.side_effect = list(results)
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    llm.invoke.return_value = MagicMock(content="**Rating**: Buy\n\nfree text")
    return llm, structured


@pytest.mark.unit
class TestPortfolioManagerTrade:
    def test_the_valid_trade_is_the_final_trade_and_is_in_the_decision_text(self):
        llm, _ = _llm(_decision("Buy", _long()))
        out = create_portfolio_manager(llm)(_state())
        assert out["trade_proposal"]["direction"] == "long" and out["trade_notes"] == []
        assert out["final_rating"] == "Buy"
        assert "**Trade Proposal**" in out["final_trade_decision"]
        assert out["final_trade_decision"].startswith("**Rating**: Buy")

    def test_the_prompt_hands_over_the_traders_proposal_and_the_trade_rules(self):
        llm, structured = _llm(_decision("Buy", _long()))
        create_portfolio_manager(llm)(_state())
        prompt = structured.invoke.call_args[0][0]
        assert "**Stop Loss**: 337.5" in prompt and "source of truth" in prompt
        assert "stop_loss < entry < take_profit" in prompt

    def test_an_invalid_trade_becomes_flat_and_the_reason_is_kept(self):
        llm, _ = _llm(_decision("Buy", _long(stop_loss=101.0)))
        out = create_portfolio_manager(llm)(_state())
        assert out["trade_proposal"]["direction"] == "flat"
        assert out["trade_notes"] and "Validation:" in out["final_trade_decision"]

    def test_a_trade_contradicting_the_rating_becomes_flat(self):
        llm, _ = _llm(_decision("Underweight", _long()))
        out = create_portfolio_manager(llm)(_state())
        assert out["trade_proposal"]["direction"] == "flat" and out["final_rating"] == "Underweight"

    def test_no_trade_in_the_decision_is_flat(self):
        llm, _ = _llm(_decision("Buy", None))
        assert create_portfolio_manager(llm)(_state())["trade_proposal"]["direction"] == "flat"

    def test_one_failure_is_retried_and_the_second_answer_is_used(self):
        llm, structured = _llm(RuntimeError("tool call not generated"), _decision("Buy", _long()))
        out = create_portfolio_manager(llm)(_state())
        assert structured.invoke.call_count == 2
        assert out["trade_proposal"]["direction"] == "long"
        llm.invoke.assert_not_called()

    def test_two_failures_fall_back_to_flat_and_free_text(self):
        llm, structured = _llm(RuntimeError("a"), RuntimeError("b"))
        out = create_portfolio_manager(llm)(_state())
        assert structured.invoke.call_count == 2          # one try and one retry, no more
        assert out["trade_proposal"]["direction"] == "flat"
        assert "failed twice" in out["trade_notes"][0]
        assert out["final_rating"] == "Buy"                # the rating still comes from the text

    def test_an_unparsed_answer_counts_as_a_failure_and_is_retried(self):
        llm, structured = _llm(None, _decision("Buy", _long()))
        assert create_portfolio_manager(llm)(_state())["trade_proposal"]["direction"] == "long"
        assert structured.invoke.call_count == 2

    def test_a_provider_without_structured_output_is_flat(self):
        llm = MagicMock()
        llm.with_structured_output.side_effect = NotImplementedError("no")
        llm.invoke.return_value = MagicMock(content="**Rating**: Sell\n\ntext")
        out = create_portfolio_manager(llm)(_state())
        assert out["trade_proposal"]["direction"] == "flat" and "unavailable" in out["trade_notes"][0]
