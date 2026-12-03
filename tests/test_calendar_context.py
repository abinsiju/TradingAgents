"""The next three high-impact events, with their dates, in every agent's context."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tradingagents.agents.analysts import (
    fundamentals_analyst,
    market_analyst,
    news_analyst,
    sentiment_analyst,
)
from tradingagents.agents.context import get_instrument_context_from_state
from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.managers.research_manager import create_research_manager
from tradingagents.agents.researchers.bear_researcher import create_bear_researcher
from tradingagents.agents.researchers.bull_researcher import create_bull_researcher
from tradingagents.agents.risk_mgmt.aggressive_debator import create_aggressive_debator
from tradingagents.agents.risk_mgmt.conservative_debator import create_conservative_debator
from tradingagents.agents.risk_mgmt.neutral_debator import create_neutral_debator
from tradingagents.agents.trader.trader import create_trader
from tradingagents.risk import DEFAULT_LIMITS_PATH, CalendarEvent, RiskLimits, load_calendar
from tradingagents.risk.calendar_context import (
    build_calendar_context,
    calendar_for_run,
    next_events,
)

SHIPPED = load_calendar(DEFAULT_LIMITS_PATH.with_name("high_impact_events.csv"))
AFTER_CLOSE = datetime(2026, 12, 2, 21, 0, tzinfo=UTC)          # the decision time of a 2026-12-02 run


def event(when, name="Event", before=30, after=30):
    from zoneinfo import ZoneInfo
    local = datetime.fromisoformat(when).replace(tzinfo=ZoneInfo("America/New_York"))
    return CalendarEvent(local.astimezone(UTC), name, "https://x", before, after)


@pytest.mark.unit
class TestNextEvents:
    def test_the_next_three_after_the_decision_in_date_order(self):
        events = next_events(SHIPPED, AFTER_CLOSE)
        assert [e.name for e in events] == ["US jobs report (Employment Situation)", "FOMC rate decision",
                                            "US CPI release"]
        assert [e.start_utc.strftime("%Y-%m-%d") for e in events] == ["2026-12-04", "2026-12-09", "2026-12-10"]

    def test_events_already_past_are_left_out_and_the_order_does_not_depend_on_the_file(self):
        mixed = [event("2026-12-10 08:30", "C"), event("2026-12-01 08:30", "past"), event("2026-12-04 08:30", "A"),
                 event("2026-12-09 14:00", "B"), event("2026-12-11 08:30", "D")]
        assert [e.name for e in next_events(mixed, AFTER_CLOSE)] == ["A", "B", "C"]

    def test_an_event_later_the_same_day_counts_and_one_that_has_started_does_not(self):
        events = [event("2026-12-02 14:00", "same day"), event("2026-12-02 08:30", "this morning")]
        assert [e.name for e in next_events(events, datetime(2026, 12, 2, 16, 0, tzinfo=UTC))] == ["same day"]

    def test_fewer_than_three_are_just_fewer(self):
        assert len(next_events(SHIPPED, datetime(2027, 12, 5, tzinfo=UTC))) == 1


@pytest.mark.unit
class TestParagraph:
    def test_it_gives_each_date_the_days_after_and_the_blackout_window(self):
        text = build_calendar_context(SHIPPED, "2026-12-02", AFTER_CLOSE)
        assert "Next 3 high-impact US events after 2026-12-02" in text
        assert "1. Fri 2026-12-04 08:30 ET: US jobs report (Employment Situation) (2 days later; " \
               "no new trade starts 08:00 to 09:00 ET)" in text
        assert "2. Wed 2026-12-09 14:00 ET: FOMC rate decision (7 days later; no new trade starts " \
               "13:30 to 16:00 ET)" in text
        assert "3. Thu 2026-12-10 08:30 ET: US CPI release (8 days later" in text

    def test_it_warns_against_inventing_dates_or_calling_a_distant_event_imminent(self):
        text = build_calendar_context(SHIPPED, "2026-12-02", AFTER_CLOSE)
        assert "Do not call an event imminent unless it is listed here as close" in text

    def test_the_same_day_and_next_day_read_naturally(self):
        events = [event("2026-12-02 14:00", "Today"), event("2026-12-03 08:30", "Tomorrow")]
        text = build_calendar_context(events, "2026-12-02", datetime(2026, 12, 2, 15, 0, tzinfo=UTC))
        assert "(later the same day;" in text and "(the next day;" in text

    def test_the_wall_clock_times_follow_daylight_saving(self):
        events = [event("2027-06-09 14:00", "FOMC")]
        text = build_calendar_context(events, "2027-06-08", datetime(2027, 6, 8, 21, 0, tzinfo=UTC))
        assert "Wed 2027-06-09 14:00 ET" in text and "13:30 to 16:00" not in text   # this row has 30/30
        assert "13:30 to 14:30 ET" in text

    def test_no_upcoming_events_says_so_without_inventing_one(self):
        text = build_calendar_context(SHIPPED, "2028-01-01", datetime(2028, 1, 1, 21, 0, tzinfo=UTC))
        assert "none listed after this date" in text and "Do not assume one is imminent" in text

    def test_the_run_reads_the_shipped_calendar_for_its_decision_time(self):
        text = calendar_for_run(RiskLimits(calendar_path=DEFAULT_LIMITS_PATH.with_name("high_impact_events.csv")),
                                "2026-12-02")
        assert "2026-12-04" in text and "2026-12-09" in text and "2026-12-10" in text

    @pytest.mark.parametrize("path", [None, "missing.csv"])
    def test_an_unreadable_calendar_is_reported_not_raised(self, path, tmp_path):
        limits = RiskLimits(calendar_path=None if path is None else tmp_path / path)
        text = calendar_for_run(limits, "2026-12-02")
        assert "could not be read" in text and "Do not guess" in text


@pytest.mark.unit
def test_the_helper_every_agent_uses_appends_the_calendar_to_the_instrument_context():
    plain = get_instrument_context_from_state({"company_of_interest": "GLD", "instrument_context": "GLD context"})
    both = get_instrument_context_from_state({"company_of_interest": "GLD", "instrument_context": "GLD context",
                                              "calendar_context": "CAL-MARKER"})
    assert plain == "GLD context" and both == "GLD context\nCAL-MARKER"
    bare = get_instrument_context_from_state({"company_of_interest": "GLD", "calendar_context": "CAL-MARKER"})
    assert bare.endswith("CAL-MARKER")


def _state():
    risk = {"history": "", "aggressive_history": "", "conservative_history": "", "neutral_history": "",
            "latest_speaker": "", "count": 3, "current_aggressive_response": "",
            "current_conservative_response": "", "current_neutral_response": "",
            "aggressive_probability": None, "conservative_probability": None, "neutral_probability": None}
    debate = {"history": "", "bull_history": "", "bear_history": "", "current_response": "", "count": 1,
              "bull_probability": None, "bear_probability": None}
    return {"company_of_interest": "GLD", "trade_date": "2026-12-02", "asset_type": "stock", "messages": [],
            "instrument_context": "GLD context", "calendar_context": "CAL-MARKER next events",
            "market_report": "m", "sentiment_report": "s", "news_report": "n", "fundamentals_report": "f",
            "investment_plan": "plan", "trader_investment_plan": "trade", "past_context": "",
            "investment_debate_state": debate, "risk_debate_state": risk}


def _text_llm(captured):
    llm = MagicMock()
    llm.invoke.side_effect = lambda prompt: captured.append(str(prompt)) or MagicMock(content="ok")
    llm.with_structured_output.side_effect = NotImplementedError
    return llm


@pytest.mark.unit
class TestEveryAgentSeesIt:
    @pytest.mark.parametrize("factory", [
        create_bull_researcher, create_bear_researcher, create_aggressive_debator, create_conservative_debator,
        create_neutral_debator, create_research_manager, create_portfolio_manager])
    def test_the_debaters_and_managers(self, factory):
        captured = []
        factory(_text_llm(captured))(_state())
        assert any("CAL-MARKER" in c for c in captured)

    def test_the_trader(self):
        captured = []
        create_trader(_text_llm(captured))(_state())
        assert any("CAL-MARKER" in c for c in captured)

    @pytest.mark.parametrize("module, factory", [
        (market_analyst, "create_market_analyst"), (news_analyst, "create_news_analyst"),
        (fundamentals_analyst, "create_fundamentals_analyst")])
    def test_the_tool_using_analysts(self, module, factory, monkeypatch):
        seen = []

        def fake_turn(prompt, llm, tools, messages):
            seen.append(prompt.format_messages(messages=[])[0].content)
            return MagicMock(content="r", tool_calls=[]), "r"

        monkeypatch.setattr(module, "take_turn", fake_turn)
        getattr(module, factory)(MagicMock())(_state())
        assert "CAL-MARKER" in seen[0]

    def test_the_sentiment_analyst(self, monkeypatch):
        monkeypatch.setattr(sentiment_analyst, "get_news", SimpleNamespace(func=lambda *a: "news"))
        monkeypatch.setattr(sentiment_analyst, "fetch_stocktwits_messages", lambda *a, **k: "st")
        monkeypatch.setattr(sentiment_analyst, "fetch_reddit_posts", lambda *a, **k: "rd")
        monkeypatch.setattr(sentiment_analyst, "jev_screen", lambda *a, **k: None)
        captured = []
        sentiment_analyst.create_sentiment_analyst(_text_llm(captured))(_state())
        assert any("CAL-MARKER" in c for c in captured)


@pytest.mark.unit
def test_a_run_puts_the_calendar_in_its_initial_state(tmp_path, monkeypatch):
    from tradingagents.graph import trading_graph
    graph = object.__new__(trading_graph.TradingAgentsGraph)
    graph.config = {"paper_portfolio_context": False}
    graph.risk_limits = RiskLimits(risk_dir=tmp_path, calendar_path=DEFAULT_LIMITS_PATH.with_name("high_impact_events.csv"))
    graph.propagator = trading_graph.Propagator()
    graph.resolve_instrument_context = lambda *a, **k: "ctx"
    monkeypatch.setattr(trading_graph, "trade_rules_for_run", lambda *a: "rules")
    state = graph.create_run_state("GLD", "2026-12-02")
    assert "2026-12-09 14:00 ET: FOMC rate decision" in state["calendar_context"]
