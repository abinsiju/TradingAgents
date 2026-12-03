"""The agents are told what the paper account really holds, so a view against a holding that is not there
becomes a new short or flat, never "trim an existing holding"."""

from unittest.mock import MagicMock

import pytest

from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.schemas import PortfolioDecision, TradeProposal
from tradingagents.paper.portfolio import paper_portfolio
from tradingagents.portfolio import PortfolioContext, Position
from tradingagents.risk import PaperLedger, RiskLimits
from tradingagents.trade import phantom_holding_notes


def ledger_with(*positions, realized=0.0):
    ledger = PaperLedger()
    for ticker, direction, units, entry in positions:
        ledger.positions.append({"id": f"P{len(ledger.positions)}", "ticker": ticker, "direction": direction,
                                 "units": units, "entry": entry, "notional": units * entry})
    if realized:
        from datetime import UTC, datetime
        ledger.record_pnl(datetime(2026, 11, 2, tzinfo=UTC), realized)
    return ledger


@pytest.mark.unit
class TestPaperPortfolio:
    def test_an_empty_ledger_is_a_flat_book_with_all_the_cash(self):
        book = paper_portfolio(RiskLimits(), PaperLedger())
        assert book.positions == [] and book.cash == 10_000.0 and book.currency == "USD"
        assert "No current position in GLD" in book.render("GLD")

    def test_open_positions_become_signed_holdings_at_their_entry(self):
        book = paper_portfolio(RiskLimits(), ledger_with(("GLD", "long", 20, 100.0), ("SLV", "short", 50, 40.0)))
        held = {p.ticker: (p.quantity, p.average_price) for p in book.positions}
        assert held == {"GLD": (20, 100.0), "SLV": (-50, 40.0)}

    def test_cash_is_equity_less_the_open_notional_and_never_negative(self):
        book = paper_portfolio(RiskLimits(), ledger_with(("GLD", "long", 20, 100.0), realized=-500.0))
        assert book.cash == 9_500.0 - 2_000.0
        assert paper_portfolio(RiskLimits(equity=1_000.0), ledger_with(("GLD", "long", 20, 100.0))).cash == 0.0

    def test_orders_still_waiting_to_fill_are_not_holdings(self):
        ledger = PaperLedger()
        ledger.orders.append({"id": "O1", "ticker": "GLD", "notional": 3000.0})
        assert paper_portfolio(RiskLimits(), ledger).positions == []

    def test_the_old_bare_position_shape_is_ignored_not_misread(self):
        ledger = PaperLedger()
        ledger.open_position("GLD", 5000.0)                 # no id: written before the executor existed
        assert paper_portfolio(RiskLimits(), ledger).positions == []

    def test_it_reads_the_ledger_file_by_default(self, tmp_path):
        lim = RiskLimits(risk_dir=tmp_path)
        ledger = ledger_with(("GLD", "long", 10, 100.0))
        ledger.path = lim.ledger_path
        ledger.save()
        assert paper_portfolio(lim).positions[0].ticker == "GLD"


@pytest.mark.unit
class TestRenderSaysWhatTheBookMeans:
    def test_with_no_position_a_bearish_view_is_a_short_or_flat(self):
        text = PortfolioContext(cash=10_000.0, currency="USD").render("GLD")
        assert "You hold none of GLD, so there is nothing to trim or reduce" in text
        assert "new short or staying flat" in text and "new long or staying flat" in text

    def test_with_a_long_a_bearish_view_may_trim_it(self):
        book = PortfolioContext(cash=0.0, positions=[Position(ticker="GLD", quantity=20, average_price=100.0)])
        text = book.render("GLD")
        assert "You hold GLD long" in text and "trimming it" in text and "nothing to trim" not in text

    def test_with_a_short_neither_line_claims_a_long(self):
        book = PortfolioContext(cash=0.0, positions=[Position(ticker="GLD", quantity=-20, average_price=100.0)])
        text = book.render("GLD")
        assert "nothing to trim" not in text and "hold GLD long" not in text


@pytest.mark.unit
class TestPhantomHoldingNote:
    def flat(self, why):
        return TradeProposal(ticker="GLD", direction="flat", rationale=why)

    @pytest.mark.parametrize("why", [
        "This is a trim of existing exposure, not a new short.",
        "The decision is to trim an existing holding into the bounce.",
        "Reduce your exposure into strength.", "Keep your position small and manage the current long."])
    def test_a_flat_rationale_that_assumes_a_holding_is_noted_when_the_book_is_empty(self, why, caplog):
        with caplog.at_level("WARNING"):
            notes = phantom_holding_notes(self.flat(why), 0.0)
        assert notes and "holds none of this instrument" in notes[0] and "trimming or an existing holding" in notes[0]
        assert "holds none" in caplog.text

    @pytest.mark.parametrize("why", [
        "No edge: the evidence is balanced and no stop can satisfy the rules.",
        "A long here has poor asymmetry before the FOMC.", "A short needs a stop inside the squeeze zone."])
    def test_honest_flat_reasoning_is_not_noted(self, why):
        assert phantom_holding_notes(self.flat(why), 0.0) == []

    def test_it_is_silent_when_something_is_held_or_the_book_is_unknown(self):
        why = "Trim the existing holding."
        assert phantom_holding_notes(self.flat(why), 20.0) == []
        assert phantom_holding_notes(self.flat(why), None) == []

    def test_it_is_silent_for_a_real_trade(self):
        trade = TradeProposal(ticker="GLD", direction="short", entry=100.0, stop_loss=110.0, take_profit=80.0,
                              risk_percent=1.0, rationale="trim talk", valid_until="2026-12-04")
        assert phantom_holding_notes(trade, 0.0) == []


def _pm_state(held, portfolio="Portfolio at the analysis date:\n- No current position in GLD"):
    return {"company_of_interest": "GLD", "trade_date": "2026-12-02", "past_context": "",
            "investment_plan": "p", "trader_investment_plan": "t", "portfolio_context": portfolio,
            "held_units": held,
            "risk_debate_state": {"history": "", "aggressive_history": "", "conservative_history": "",
                                  "neutral_history": "", "latest_speaker": "", "count": 3,
                                  "current_aggressive_response": "", "current_conservative_response": "",
                                  "current_neutral_response": ""}}


@pytest.mark.unit
class TestPortfolioManager:
    def _llm(self, decision):
        structured = MagicMock()
        structured.invoke.return_value = decision
        llm = MagicMock()
        llm.with_structured_output.return_value = structured
        return llm, structured

    def test_the_prompt_shows_the_real_book_and_forbids_trimming_what_is_not_held(self):
        llm, structured = self._llm(None)
        llm.invoke.return_value = MagicMock(content="**Rating**: Hold")
        create_portfolio_manager(llm)(_pm_state(0.0))
        prompt = structured.invoke.call_args[0][0]
        assert "No current position in GLD" in prompt
        assert 'never "trim' in prompt and "an existing holding" in prompt
        assert "Trimming applies only to a position the portfolio actually shows" in prompt
        assert "for example when you would only trim" not in prompt

    def test_a_flat_trade_that_trims_a_phantom_holding_is_flagged_in_the_decision(self):
        decision = PortfolioDecision(rating="Underweight", executive_summary="s", investment_thesis="t",
                                     trade=TradeProposal(ticker="GLD", direction="flat",
                                                         rationale="A trim of existing exposure, not a short."))
        llm, _ = self._llm(decision)
        out = create_portfolio_manager(llm)(_pm_state(0.0))
        assert out["trade_proposal"]["direction"] == "flat"
        assert "paper account holds none" in out["final_trade_decision"]

    def test_a_new_short_on_its_own_reasoning_is_not_flagged(self):
        decision = PortfolioDecision(rating="Underweight", executive_summary="s", investment_thesis="t",
                                     trade=TradeProposal(ticker="GLD", direction="short", entry=100.0,
                                                         stop_loss=110.0, take_profit=80.0, risk_percent=1.0,
                                                         rationale="Downtrend with room to run.",
                                                         valid_until="2026-12-04"))
        llm, _ = self._llm(decision)
        out = create_portfolio_manager(llm)(_pm_state(0.0))
        assert out["trade_proposal"]["direction"] == "short" and "holds none" not in out["final_trade_decision"]


@pytest.mark.unit
class TestRunWiring:
    def _graph(self, tmp_path, monkeypatch, **config):
        from tradingagents.graph import trading_graph
        graph = object.__new__(trading_graph.TradingAgentsGraph)
        graph.config = {"paper_portfolio_context": True, **config}
        graph.risk_limits = RiskLimits(risk_dir=tmp_path)
        graph.propagator = trading_graph.Propagator()
        graph.resolve_instrument_context = lambda *a, **k: "ctx"
        monkeypatch.setattr(trading_graph, "trade_rules_for_run", lambda *a: "rules")
        return graph

    def _ledger(self, tmp_path):
        ledger = ledger_with(("GLD", "long", 20, 100.0))
        ledger.path = RiskLimits(risk_dir=tmp_path).ledger_path
        ledger.save()

    def test_a_run_with_no_book_given_reads_the_paper_ledger(self, tmp_path, monkeypatch):
        self._ledger(tmp_path)
        state = self._graph(tmp_path, monkeypatch).create_run_state("GLD", "2026-12-02")
        assert "Current position in GLD: 20 units, average price 100.00" in state["portfolio_context"]
        assert state["held_units"] == 20

    def test_an_empty_paper_account_is_a_flat_book_the_agents_may_rely_on(self, tmp_path, monkeypatch):
        state = self._graph(tmp_path, monkeypatch).create_run_state("GLD", "2026-12-02")
        assert "No current position in GLD" in state["portfolio_context"]
        assert "nothing to trim or reduce" in state["portfolio_context"] and state["held_units"] == 0

    def test_a_book_the_caller_gives_wins_over_the_ledger(self, tmp_path, monkeypatch):
        self._ledger(tmp_path)
        mine = PortfolioContext(cash=500.0, positions=[Position(ticker="GLD", quantity=3, average_price=90.0)])
        state = self._graph(tmp_path, monkeypatch).create_run_state("GLD", "2026-12-02", portfolio=mine)
        assert "3 units, average price 90.00" in state["portfolio_context"] and state["held_units"] == 3

    def test_with_the_setting_off_no_book_is_claimed(self, tmp_path, monkeypatch):
        self._ledger(tmp_path)
        graph = self._graph(tmp_path, monkeypatch, paper_portfolio_context=False)
        state = graph.create_run_state("GLD", "2026-12-02")
        assert state["portfolio_context"] == "" and state["held_units"] is None

    def test_an_unreadable_ledger_means_no_book_is_claimed_not_a_flat_one(self, tmp_path, monkeypatch):
        limits = RiskLimits(risk_dir=tmp_path)
        limits.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        limits.ledger_path.write_text("{broken")
        state = self._graph(tmp_path, monkeypatch).create_run_state("GLD", "2026-12-02")
        assert state["portfolio_context"] == "" and state["held_units"] is None

    def test_a_backtest_never_reads_todays_paper_positions(self, tmp_path, monkeypatch):
        from tradingagents import backtest
        seen = {}

        class FakeGraph:
            def __init__(self, analysts, config):
                seen["config"] = config
                self.memory_log = type("M", (), {"load_entries": lambda self: []})()

            def propagate(self, *a, **k):
                pass

            def settle_pending(self, ticker):
                return type("S", (), {"failed": []})()

        monkeypatch.setattr(backtest, "TradingAgentsGraph", FakeGraph)
        backtest.run_backtest(["GLD"], ["2026-12-02"], {"results_dir": str(tmp_path), "paper_portfolio_context": True})
        assert seen["config"]["paper_portfolio_context"] is False
