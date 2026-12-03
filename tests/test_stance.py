"""The stance and probability lines, and the agents that write them."""

from unittest.mock import MagicMock

import pytest

from tradingagents.agents.analysts import fundamentals_analyst, market_analyst, news_analyst, sentiment_analyst
from tradingagents.agents.researchers.bear_researcher import create_bear_researcher
from tradingagents.agents.researchers.bull_researcher import create_bull_researcher
from tradingagents.agents.schemas import SentimentBand, SentimentReport, render_sentiment_report
from tradingagents.agents.risk_mgmt.aggressive_debator import create_aggressive_debator
from tradingagents.agents.risk_mgmt.conservative_debator import create_conservative_debator
from tradingagents.agents.risk_mgmt.neutral_debator import create_neutral_debator
from tradingagents.agents.stance import (
    LOSS_PROBABILITY_INSTRUCTION,
    PROBABILITY_INSTRUCTION,
    STANCE_INSTRUCTION,
    parse_probability,
    parse_stance,
    strip_probability,
)


@pytest.mark.unit
class TestParseStance:
    @pytest.mark.parametrize("text, expected", [
        ("report\n\nSTANCE: direction=bullish; confidence=4", ("bullish", 4)),
        ("STANCE: direction=Bearish; confidence=1", ("bearish", 1)),
        ("STANCE:  direction = neutral ;  confidence = 5", ("neutral", 5)),
        ("x\nSTANCE: direction=bullish; confidence=2\nSTANCE: direction=bearish; confidence=3", ("bearish", 3)),
        ("... stance: direction=bullish; confidence=3 trailing", ("bullish", 3)),
    ])
    def test_it_reads_the_last_stance_line(self, text, expected):
        assert parse_stance(text) == expected

    @pytest.mark.parametrize("text", ["", None, "no stance here", "STANCE: direction=up; confidence=3",
                                      "STANCE: direction=bullish; confidence=6",
                                      "STANCE: direction=bullish; confidence=0", "STANCE: bullish 4"])
    def test_anything_else_is_no_stance(self, text):
        assert parse_stance(text) is None

    def test_the_instruction_names_the_exact_form(self):
        assert "STANCE: direction=<bullish|bearish|neutral>; confidence=<1-5>" in STANCE_INSTRUCTION
        assert "written report above" in STANCE_INSTRUCTION


@pytest.mark.unit
class TestProbability:
    @pytest.mark.parametrize("text, expected", [
        ("argument\n\nPROBABILITY: 62", 62.0), ("a\nPROBABILITY: 62.5", 62.5), ("a\nPROBABILITY: 70%", 70.0),
        ("a\n**PROBABILITY: 0**", 0.0), ("a\nPROBABILITY: 100", 100.0),
        ("a\nPROBABILITY: 30\nPROBABILITY: 45", 45.0), ("a\n> probability: 55", 55.0)])
    def test_it_reads_the_last_probability_line(self, text, expected):
        assert parse_probability(text) == expected

    @pytest.mark.parametrize("text", ["", None, "no line", "PROBABILITY: 101", "PROBABILITY: high",
                                      "the PROBABILITY: 60 is mentioned mid-sentence in prose"])
    def test_anything_else_is_none(self, text):
        assert parse_probability(text) is None

    def test_the_line_is_stripped_from_the_argument(self):
        assert strip_probability("My case.\n\nPROBABILITY: 62") == "My case."
        assert strip_probability("no line") == "no line"
        assert "PROBABILITY" not in strip_probability("a\nPROBABILITY: 30\nb\nPROBABILITY: 45")

    def test_the_instruction_asks_for_calibration(self):
        assert "PROBABILITY: <0-100>" in PROBABILITY_INSTRUCTION and "calibrated" in PROBABILITY_INSTRUCTION


def _debate_state(**extra):
    base = {"company_of_interest": "GLD", "market_report": "m", "sentiment_report": "s", "news_report": "n",
            "fundamentals_report": "f",
            "investment_debate_state": {"history": "", "bull_history": "", "bear_history": "",
                                        "current_response": "", "count": 0, "bull_probability": None,
                                        "bear_probability": None}}
    base.update(extra)
    return base


def _llm(text):
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=text)
    return llm


@pytest.mark.unit
class TestBullAndBear:
    def test_the_bull_prompt_asks_for_a_probability(self):
        llm = _llm("Up.\n\nPROBABILITY: 70")
        create_bull_researcher(llm)(_debate_state())
        assert "PROBABILITY: <0-100>" in llm.invoke.call_args[0][0]

    def test_the_bear_prompt_asks_for_a_probability(self):
        llm = _llm("Down.\n\nPROBABILITY: 40")
        create_bear_researcher(llm)(_debate_state())
        assert "PROBABILITY: <0-100>" in llm.invoke.call_args[0][0]

    def test_the_bulls_probability_is_stored_and_kept_out_of_the_argument(self):
        out = create_bull_researcher(_llm("Strong case.\n\nPROBABILITY: 70"))(_debate_state())
        debate = out["investment_debate_state"]
        assert debate["bull_probability"] == 70.0 and debate["bear_probability"] is None
        assert "PROBABILITY" not in debate["current_response"] and "PROBABILITY" not in debate["history"]
        assert debate["current_response"] == "Bull Analyst: Strong case." and debate["count"] == 1

    def test_the_bears_probability_is_stored_and_the_bulls_is_kept(self):
        state = _debate_state()
        state["investment_debate_state"]["bull_probability"] = 70.0
        out = create_bear_researcher(_llm("Weak case for the bulls.\n\nPROBABILITY: 45"))(state)
        debate = out["investment_debate_state"]
        assert debate["bear_probability"] == 45.0 and debate["bull_probability"] == 70.0
        assert "PROBABILITY" not in debate["bear_history"]

    def test_a_later_round_without_a_line_keeps_the_earlier_probability(self):
        state = _debate_state()
        state["investment_debate_state"]["bull_probability"] = 60.0
        out = create_bull_researcher(_llm("Round two, no line."))(state)
        assert out["investment_debate_state"]["bull_probability"] == 60.0

    def test_an_out_of_range_probability_is_ignored_not_stored(self):
        out = create_bull_researcher(_llm("Argument.\n\nPROBABILITY: 250"))(_debate_state())
        assert out["investment_debate_state"]["bull_probability"] is None

    def test_the_opponent_sees_the_case_but_not_the_odds(self):
        bull = create_bull_researcher(_llm("Bull case.\n\nPROBABILITY: 80"))(_debate_state())
        state = _debate_state(investment_debate_state=bull["investment_debate_state"])
        llm = _llm("Bear reply.\n\nPROBABILITY: 30")
        create_bear_researcher(llm)(state)
        prompt = llm.invoke.call_args[0][0]
        assert "Bull case." in prompt and "PROBABILITY: 80" not in prompt


@pytest.mark.unit
class TestAnalystsEndWithAStance:
    def _prompt(self, module, factory, state, monkeypatch):
        captured = {}

        def fake_turn(prompt, llm, tools, messages):
            captured["system"] = prompt.format_messages(messages=[])[0].content
            return MagicMock(content="report", tool_calls=[]), "report"

        monkeypatch.setattr(module, "take_turn", fake_turn)
        factory(MagicMock())(state)
        return captured["system"]

    def _state(self):
        return {"company_of_interest": "GLD", "trade_date": "2026-12-02", "messages": [], "asset_type": "stock"}

    @pytest.mark.parametrize("module, factory_name", [
        (market_analyst, "create_market_analyst"), (news_analyst, "create_news_analyst"),
        (fundamentals_analyst, "create_fundamentals_analyst")])
    def test_the_tool_using_analysts_are_told_to_end_with_the_stance_line(self, module, factory_name, monkeypatch):
        system = self._prompt(module, getattr(module, factory_name), self._state(), monkeypatch)
        assert system.rstrip().endswith(STANCE_INSTRUCTION.strip())

    def test_the_sentiment_prompt_asks_for_the_stance_fields_and_the_text_fallback_line(self):
        text = sentiment_analyst._build_system_message(
            ticker="GLD", start_date="2026-11-25", end_date="2026-12-02", news_block="n", stocktwits_block="s",
            reddit_block="r")
        assert "stance_direction" in text and "stance_confidence" in text
        assert "STANCE: direction=<bullish|bearish|neutral>; confidence=<1-5>" in text


@pytest.mark.unit
class TestSentimentStance:
    def _report(self, **kw):
        base = dict(overall_band=SentimentBand.MILDLY_BEARISH, overall_score=3.5, confidence="medium",
                    narrative="Body of the report.")
        base.update(kw)
        return SentimentReport(**base)

    def test_the_report_ends_with_its_stance_line_and_keeps_the_text_above(self):
        text = render_sentiment_report(self._report(stance_direction="bearish", stance_confidence=4))
        assert text.rstrip().endswith("STANCE: direction=bearish; confidence=4")
        assert "Body of the report." in text and parse_stance(text) == ("bearish", 4)

    @pytest.mark.parametrize("band, direction", [
        (SentimentBand.BULLISH, "bullish"), (SentimentBand.MILDLY_BULLISH, "bullish"),
        (SentimentBand.NEUTRAL, "neutral"), (SentimentBand.MIXED, "neutral"),
        (SentimentBand.MILDLY_BEARISH, "bearish"), (SentimentBand.BEARISH, "bearish")])
    def test_without_a_stance_the_band_decides_the_direction(self, band, direction):
        assert parse_stance(render_sentiment_report(self._report(overall_band=band)))[0] == direction

    @pytest.mark.parametrize("label, score", [("low", 2), ("medium", 3), ("high", 4)])
    def test_without_a_confidence_the_label_decides_it(self, label, score):
        assert parse_stance(render_sentiment_report(self._report(confidence=label)))[1] == score

    def test_a_confidence_outside_one_to_five_is_refused(self):
        with pytest.raises(ValueError):
            self._report(stance_confidence=6)


def _risk_state(**probabilities):
    state = _debate_state(trader_investment_plan="**Action**: Sell")
    state["risk_debate_state"] = {
        "history": "", "aggressive_history": "", "conservative_history": "", "neutral_history": "",
        "latest_speaker": "", "current_aggressive_response": "", "current_conservative_response": "",
        "current_neutral_response": "", "count": 0, "aggressive_probability": None,
        "conservative_probability": None, "neutral_probability": None, **probabilities}
    return state


RISK = (("aggressive", create_aggressive_debator), ("conservative", create_conservative_debator),
        ("neutral", create_neutral_debator))


@pytest.mark.unit
class TestRiskDebaters:
    def test_the_instruction_is_about_the_trade_losing(self):
        assert "PROBABILITY: <0-100>" in LOSS_PROBABILITY_INSTRUCTION
        assert "loses money" in LOSS_PROBABILITY_INSTRUCTION and "whatever side you were arguing" in LOSS_PROBABILITY_INSTRUCTION

    @pytest.mark.parametrize("key, factory", RISK)
    def test_each_debater_is_asked_for_the_probability_the_trade_loses(self, key, factory):
        llm = _llm("Argument.\n\nPROBABILITY: 40")
        factory(llm)(_risk_state())
        prompt = llm.invoke.call_args[0][0]
        assert "PROBABILITY: <0-100>" in prompt and "loses money" in prompt

    @pytest.mark.parametrize("key, factory", RISK)
    def test_the_probability_is_stored_and_kept_out_of_the_argument(self, key, factory):
        out = factory(_llm("My view of the trade.\n\nPROBABILITY: 35"))(_risk_state())
        debate = out["risk_debate_state"]
        assert debate[f"{key}_probability"] == 35.0 and debate["count"] == 1
        assert "PROBABILITY" not in debate["history"] and "PROBABILITY" not in debate[f"{key}_history"]
        assert "PROBABILITY" not in debate[f"current_{key}_response"]

    @pytest.mark.parametrize("key, factory", RISK)
    def test_the_other_debaters_probabilities_are_carried_over(self, key, factory):
        others = {f"{k}_probability": 11.0 for k, _ in RISK if k != key}
        out = factory(_llm("Argument.\n\nPROBABILITY: 35"))(_risk_state(**others))
        assert {k: v for k, v in out["risk_debate_state"].items() if k.endswith("_probability") and k != f"{key}_probability"} == others

    @pytest.mark.parametrize("key, factory", RISK)
    def test_a_later_round_without_a_line_keeps_the_earlier_one(self, key, factory):
        out = factory(_llm("Round two, no line."))(_risk_state(**{f"{key}_probability": 60.0}))
        assert out["risk_debate_state"][f"{key}_probability"] == 60.0

    @pytest.mark.parametrize("key, factory", RISK)
    def test_an_out_of_range_probability_is_ignored(self, key, factory):
        out = factory(_llm("Argument.\n\nPROBABILITY: 400"))(_risk_state())
        assert out["risk_debate_state"][f"{key}_probability"] is None

    def test_the_next_debater_sees_the_case_but_not_the_odds(self):
        first = create_aggressive_debator(_llm("Bold case.\n\nPROBABILITY: 15"))(_risk_state())
        state = _risk_state()
        state["risk_debate_state"] = first["risk_debate_state"]
        llm = _llm("Careful reply.\n\nPROBABILITY: 70")
        create_conservative_debator(llm)(state)
        prompt = llm.invoke.call_args[0][0]
        assert "Bold case." in prompt and "PROBABILITY: 15" not in prompt

    def test_the_portfolio_manager_passes_the_probabilities_through(self):
        from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
        state = {"company_of_interest": "GLD", "trade_date": "2026-12-02", "past_context": "",
                 "investment_plan": "p", "trader_investment_plan": "t",
                 "risk_debate_state": _risk_state(aggressive_probability=20.0, conservative_probability=70.0,
                                                  neutral_probability=45.0)["risk_debate_state"]}
        llm = MagicMock()
        llm.with_structured_output.side_effect = NotImplementedError
        llm.invoke.return_value = MagicMock(content="**Rating**: Hold")
        debate = create_portfolio_manager(llm)(state)["risk_debate_state"]
        assert (debate["aggressive_probability"], debate["conservative_probability"],
                debate["neutral_probability"]) == (20.0, 70.0, 45.0)
