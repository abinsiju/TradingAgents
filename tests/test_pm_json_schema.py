"""The Portfolio Manager asks Anthropic for JSON-schema output, not the forced tool call Sonnet 5.5 lacks."""

import json
import warnings
from unittest.mock import MagicMock

import pytest

from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.schemas import PortfolioDecision
from tradingagents.agents.structured import bind_structured


def anthropic_like():
    llm = MagicMock()
    llm._llm_type = "anthropic-chat"
    return llm


def other_provider():
    llm = MagicMock()
    llm._llm_type = "openai-chat"
    return llm


@pytest.mark.unit
class TestBindStructured:
    def test_an_anthropic_model_is_asked_for_the_requested_method(self):
        llm = anthropic_like()
        bind_structured(llm, PortfolioDecision, "PM", method="json_schema")
        llm.with_structured_output.assert_called_once_with(PortfolioDecision, method="json_schema")

    def test_another_provider_keeps_its_default_and_is_not_sent_the_method(self):
        llm = other_provider()
        bind_structured(llm, PortfolioDecision, "PM", method="json_schema")
        llm.with_structured_output.assert_called_once_with(PortfolioDecision)

    def test_with_no_method_nothing_changes_for_anyone(self):
        llm = anthropic_like()
        bind_structured(llm, PortfolioDecision, "PM")
        llm.with_structured_output.assert_called_once_with(PortfolioDecision)

    @pytest.mark.parametrize("error", [NotImplementedError("no"), TypeError("unexpected keyword 'method'"),
                                       AttributeError("none")])
    def test_a_provider_that_cannot_do_it_falls_back_to_free_text_with_a_warning(self, error, caplog):
        llm = anthropic_like()
        llm.with_structured_output.side_effect = error
        with caplog.at_level("WARNING"):
            assert bind_structured(llm, PortfolioDecision, "PM", method="json_schema") is None
        assert "falling back to free-text generation" in caplog.text


@pytest.mark.unit
class TestPortfolioManagerUsesIt:
    def _state(self):
        return {"company_of_interest": "GLD", "trade_date": "2026-12-02", "past_context": "",
                "investment_plan": "p", "trader_investment_plan": "t",
                "risk_debate_state": {"history": "", "aggressive_history": "", "conservative_history": "",
                                      "neutral_history": "", "latest_speaker": "", "count": 3,
                                      "current_aggressive_response": "", "current_conservative_response": "",
                                      "current_neutral_response": ""}}

    def test_the_manager_binds_with_json_schema_on_anthropic(self):
        llm = anthropic_like()
        create_portfolio_manager(llm)
        llm.with_structured_output.assert_called_once_with(PortfolioDecision, method="json_schema")

    def test_the_manager_does_not_send_that_method_to_other_providers(self):
        llm = other_provider()
        create_portfolio_manager(llm)
        llm.with_structured_output.assert_called_once_with(PortfolioDecision)

    def test_the_research_manager_and_trader_are_unchanged(self):
        from tradingagents.agents.managers.research_manager import create_research_manager
        from tradingagents.agents.trader.trader import create_trader
        for factory in (create_research_manager, create_trader):
            llm = anthropic_like()
            factory(llm)
            assert "method" not in llm.with_structured_output.call_args.kwargs


@pytest.mark.unit
class TestRealAnthropicBinding:
    """Built offline with a dummy key: nothing is sent."""

    def _model(self):
        from tradingagents.llm_clients.anthropic_client import NormalizedChatAnthropic
        return NormalizedChatAnthropic(model="claude-sonnet-5-5", api_key="not-a-real-key")

    def test_json_schema_binds_without_the_forced_tool_call_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            structured = bind_structured(self._model(), PortfolioDecision, "PM", method="json_schema")
        assert structured is not None
        assert not [w for w in caught if "forced tool calling" in str(w.message)]
        bound = structured.first
        assert "output_config" in bound.kwargs and bound.kwargs["output_config"]["format"]["type"] == "json_schema"
        assert "tools" not in bound.kwargs                      # no tool is forced

    def test_the_default_method_is_the_one_that_warns_on_sonnet_5_5(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bind_structured(self._model(), PortfolioDecision, "PM")
        assert [w for w in caught if "forced tool calling" in str(w.message)]

    def test_the_schema_sent_includes_the_nested_trade_and_nullable_prices(self):
        schema = bind_structured(self._model(), PortfolioDecision, "PM",
                                 method="json_schema").first.kwargs["output_config"]["format"]["schema"]
        text = json.dumps(schema)
        for field in ("rating", "executive_summary", "investment_thesis", "trade", "direction", "stop_loss",
                      "take_profit", "risk_percent", "valid_until"):
            assert field in text

    def test_a_json_answer_parses_into_the_decision_with_its_trade(self):
        structured = bind_structured(self._model(), PortfolioDecision, "PM", method="json_schema")
        parser = structured.last
        answer = json.dumps({
            "rating": "Underweight", "executive_summary": "s", "investment_thesis": "t", "price_target": None,
            "time_horizon": "1-3 months",
            "trade": {"ticker": "GLD", "direction": "short", "entry": 336.0, "stop_loss": 344.0,
                      "take_profit": 321.0, "risk_percent": 1.0, "rationale": "r", "valid_until": "2026-12-04"}})
        decision = parser.parse(answer)
        assert decision.rating.value == "Underweight" and decision.trade.direction.value == "short"
        assert decision.trade.stop_loss == 344.0 and decision.price_target is None

    def test_a_flat_answer_with_null_levels_parses(self):
        parser = bind_structured(self._model(), PortfolioDecision, "PM", method="json_schema").last
        answer = json.dumps({"rating": "Hold", "executive_summary": "s", "investment_thesis": "t",
                             "trade": {"ticker": "GLD", "direction": "flat", "entry": None, "stop_loss": None,
                                       "take_profit": None, "risk_percent": 0, "rationale": "no edge",
                                       "valid_until": None}})
        assert parser.parse(answer).trade.direction.value == "flat"
