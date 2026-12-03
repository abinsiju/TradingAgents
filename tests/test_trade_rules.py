"""The trade rules the Trader and the Portfolio Manager are given, with the numbers worked out."""

from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from tradingagents.agents.context import get_trade_rules_from_state
from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.trader.trader import create_trader
from tradingagents.risk import MarketContext, PaperLedger, RiskLimits
from tradingagents.risk.rules_context import build_trade_rules_context, trade_rules_for_run

MARKET = MarketContext(atr=7.709, last_price=335.41)      # GLD on 2026-12-02


@pytest.mark.unit
class TestBuild:
    def test_it_gives_the_atr_the_limits_and_the_worked_out_prices(self):
        text = build_trade_rules_context(RiskLimits(), MARKET, "2026-12-02")
        assert "ATR(14) is 7.71" in text and "last close (2026-12-02) is 335.41" in text
        assert "at least 1 ATR from entry" in text and "at least 1.5 times the stop distance" in text
        assert "at most 1% of equity per trade (about 100 of 10,000)" in text
        # 335.41 -/+ 7.709 for the stops, rounded away from entry; the target is 1.5 times the ROUNDED stop
        # distance (7.71), also rounded away; 2 ATR either way for the entry, rounded inward.
        assert "long stop at or below 327.70" in text and "short stop at or above 343.12" in text
        assert "long take-profit at or above 346.98" in text and "short take-profit at or below 323.84" in text
        assert "between 320.00 and 350.82" in text
        assert "a little further out is safer than one exactly on them" in text

    def test_the_minimum_stop_prices_pass_the_risk_managers_own_rule(self):
        from tradingagents.agents.schemas import TradeProposal
        from tradingagents.risk import RiskManager, RiskStatus
        lim = RiskLimits(calendar_path=None, risk_dir="/nonexistent")
        text = build_trade_rules_context(lim, MARKET, "2026-12-02")
        assert "343.12" in text
        # A short at the last close with exactly the stated minimum stop and target is not rejected for them.
        proposal = TradeProposal(ticker="XOM", direction="short", entry=335.41, stop_loss=343.12,
                                 take_profit=323.84, risk_percent=1.0, valid_until="2026-12-04")
        decision = RiskManager(lim, PaperLedger(), log=False).evaluate(
            proposal, MARKET, datetime(2026, 12, 2, 21, 0, tzinfo=UTC))
        assert "min_stop_distance" not in decision.checks or decision.checks["min_stop_distance"] == "pass"
        assert decision.checks.get("min_reward_risk") == "pass"
        assert decision.status in (RiskStatus.APPROVE, RiskStatus.SHRINK, RiskStatus.REJECT)

    def test_the_limits_come_from_the_limits_file_not_from_the_text(self):
        text = build_trade_rules_context(
            RiskLimits(min_stop_atr=1.5, min_reward_risk=2.0, max_risk_pct=0.5, equity=20_000.0), MARKET, "d")
        assert "at least 1.5 ATR from entry" in text and "at least 2 times the stop distance" in text
        assert "at most 0.5% of equity per trade (about 100 of 20,000)" in text
        assert "long stop at or below 323.84" in text      # 335.41 - 1.5 * 7.709 = 323.846, rounded away

    def test_shorts_allowed_or_not_is_stated(self):
        assert "Shorts are allowed (stop above entry)" in build_trade_rules_context(RiskLimits(), MARKET, "d")
        text = build_trade_rules_context(RiskLimits(allow_shorts=False), MARKET, "d")
        assert "Shorts are NOT allowed" in text and "Choose long or flat" in text

    @pytest.mark.parametrize("market", [None, MarketContext(None, 100.0), MarketContext(0.0, 100.0),
                                        MarketContext(float("nan"), 100.0)])
    def test_without_a_usable_atr_it_says_so_and_gives_no_invented_prices(self, market):
        text = build_trade_rules_context(RiskLimits(), market, "d")
        assert "ATR is unavailable" in text and "Prefer flat" in text
        assert "at or below" not in text and "at or above" not in text

    def test_the_equity_can_be_the_ledgers_not_the_configured_one(self):
        text = build_trade_rules_context(RiskLimits(), MARKET, "d", equity=9_500.0)
        assert "about 95 of 9,500" in text

    def test_it_mentions_the_loss_caps(self):
        text = build_trade_rules_context(RiskLimits(), MARKET, "d")
        assert "2% a day and 5% a week" in text and "news window" in text


@pytest.mark.unit
class TestTheStatedLevelsActuallyPass:
    """The first live proposal was rejected at 1.4994 against a 1.5 minimum because the stated prices had been
    rounded to the nearest cent. Every stated level must pass the risk manager exactly as written."""

    LASTS = (0.5, 3.17, 12.34, 100.0, 335.41, 666.26, 2_450.55)
    ATRS = (0.0123, 0.5, 1.07, 2.37, 7.709, 19.99)

    def _manager(self, tmp_path):
        from tradingagents.risk import RiskManager
        calendar = tmp_path / "events.csv"
        calendar.write_text("datetime_et,name,source,minutes_before,minutes_after\n", encoding="utf-8")
        limits = RiskLimits(risk_dir=tmp_path, calendar_path=calendar, groups=(), max_position_notional_pct=10_000.0)
        return limits, RiskManager(limits, PaperLedger(), log=False)

    @pytest.mark.parametrize("direction", ["long", "short"])
    def test_the_stated_stops_and_targets_pass_the_stop_and_reward_rules(self, tmp_path, direction):
        from datetime import UTC, datetime

        from tradingagents.agents.schemas import TradeProposal
        from tradingagents.risk.rules_context import minimum_levels
        limits, manager = self._manager(tmp_path)
        for last in self.LASTS:
            for atr in self.ATRS:
                if atr >= last:
                    continue
                levels = minimum_levels(limits, last, atr)
                stop, target = levels[f"{direction}_stop"], levels[f"{direction}_target"]
                if target <= 0:        # a short cannot reach below zero: the paragraph says so instead
                    continue
                proposal = TradeProposal(ticker="XOM", direction=direction, entry=last, stop_loss=stop,
                                         take_profit=target, risk_percent=1.0, valid_until="2026-12-04")
                decision = manager.evaluate(proposal, MarketContext(atr, last), datetime(2026, 12, 2, 21, 0, tzinfo=UTC))
                for rule in ("min_stop_distance", "min_reward_risk", "entry_near_price"):
                    assert decision.checks.get(rule) == "pass", (direction, last, atr, stop, target, decision.checks)

    def test_the_levels_are_rounded_away_from_entry_not_to_the_nearest_cent(self):
        from tradingagents.risk.rules_context import minimum_levels
        levels = minimum_levels(RiskLimits(), 335.41, 7.709106994269794)
        assert (levels["short_stop"], levels["short_target"]) == (343.12, 323.84)     # 323.85 would be 1.4994
        assert (levels["long_stop"], levels["long_target"]) == (327.70, 346.98)
        assert levels["stop_gap"] == 7.71 and (levels["entry_low"], levels["entry_high"]) == (320.00, 350.82)

    def test_the_exact_gld_numbers_that_failed_still_fail_and_the_new_ones_pass(self, tmp_path):
        from datetime import UTC, datetime

        from tradingagents.agents.schemas import TradeProposal
        limits, manager = self._manager(tmp_path)
        market, when = MarketContext(7.709106994269794, 335.41), datetime(2026, 12, 2, 21, 0, tzinfo=UTC)

        def short(target):
            return TradeProposal(ticker="XOM", direction="short", entry=335.41, stop_loss=343.12,
                                 take_profit=target, risk_percent=0.5, valid_until="2026-12-04")
        assert manager.evaluate(short(323.85), market, when).checks["min_reward_risk"].startswith("fail")
        assert manager.evaluate(short(323.84), market, when).checks["min_reward_risk"] == "pass"

    def test_a_short_that_could_never_reach_its_target_is_ruled_out_in_words(self):
        # An ATR of 2.37 on a 3.17 stock: a short's minimum target is below zero.
        text = build_trade_rules_context(RiskLimits(), MarketContext(atr=2.37, last_price=3.17), "d")
        assert "no short is possible" in text and "below zero" in text
        assert "short take-profit at or below" not in text

    def test_sub_dollar_prices_use_hundredths_of_a_cent(self):
        from tradingagents.risk.rules_context import minimum_levels
        levels = minimum_levels(RiskLimits(), 0.5, 0.0123)
        assert levels["short_stop"] == 0.5123 and levels["long_stop"] == 0.4877


@pytest.mark.unit
class TestForARun:
    def test_it_loads_the_market_and_reads_the_equity_from_the_paper_ledger(self, tmp_path):
        lim = RiskLimits(risk_dir=tmp_path)
        ledger = PaperLedger(lim.ledger_path)
        ledger.record_pnl(datetime(2026, 11, 1, tzinfo=UTC), -500.0)
        ledger.save()
        text = trade_rules_for_run(lim, "GLD", "2026-12-02", loader=lambda t, d: MARKET)
        assert "ATR(14) is 7.71" in text and "about 95 of 9,500" in text

    def test_a_failing_market_load_never_stops_the_run(self, tmp_path):
        def broken(*a):
            raise RuntimeError("vendor down")
        text = trade_rules_for_run(RiskLimits(risk_dir=tmp_path), "GLD", "2026-12-02", loader=broken)
        assert "ATR is unavailable" in text

    def test_an_unreadable_ledger_falls_back_to_the_configured_equity(self, tmp_path):
        lim = RiskLimits(risk_dir=tmp_path)
        lim.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        lim.ledger_path.write_text("{broken")
        assert "about 100 of 10,000" in trade_rules_for_run(lim, "GLD", "d", loader=lambda t, d: MARKET)


@pytest.mark.unit
class TestAgentsReadThem:
    RULES = "Trade rules. UNIQUE-RULES-MARKER ATR(14) is 7.71"

    def test_the_helper_returns_the_rules_or_a_conservative_notice(self):
        assert get_trade_rules_from_state({"trade_rules_context": self.RULES}) == self.RULES
        notice = get_trade_rules_from_state({})
        assert "not provided" in notice and "one ATR" in notice and "1.5" in notice

    def test_the_trader_prompt_carries_the_rules(self):
        structured = MagicMock()
        structured.invoke.return_value = None            # the prompt is what is under test
        llm = MagicMock()
        llm.with_structured_output.return_value = structured
        llm.invoke.return_value = MagicMock(content="**Action**: Hold")
        state = {"company_of_interest": "GLD", "investment_plan": "plan", "market_report": "m",
                 "trade_rules_context": self.RULES}
        create_trader(llm)(state)
        prompt = structured.invoke.call_args[0][0]
        user = prompt[1]["content"]
        assert "UNIQUE-RULES-MARKER" in user and "where the trade rules above let" in user

    def test_the_portfolio_manager_prompt_carries_the_rules(self):
        structured = MagicMock()
        structured.invoke.return_value = None
        llm = MagicMock()
        llm.with_structured_output.return_value = structured
        llm.invoke.return_value = MagicMock(content="**Rating**: Hold")
        state = {"company_of_interest": "GLD", "trade_date": "2026-12-02", "past_context": "",
                 "investment_plan": "p", "trader_investment_plan": "t", "trade_rules_context": self.RULES,
                 "risk_debate_state": {"history": "", "aggressive_history": "", "conservative_history": "",
                                       "neutral_history": "", "latest_speaker": "", "count": 3,
                                       "current_aggressive_response": "", "current_conservative_response": "",
                                       "current_neutral_response": ""}}
        create_portfolio_manager(llm)(state)
        prompt = structured.invoke.call_args[0][0]
        assert "UNIQUE-RULES-MARKER" in prompt and "Use the trade rules above" in prompt

    def test_a_run_puts_the_rules_in_its_initial_state(self, tmp_path, monkeypatch):
        from tradingagents.graph import trading_graph
        graph = object.__new__(trading_graph.TradingAgentsGraph)
        graph.risk_limits = RiskLimits(risk_dir=tmp_path)
        graph.propagator = MagicMock()
        graph.resolve_instrument_context = lambda *a, **k: "ctx"
        monkeypatch.setattr(trading_graph, "trade_rules_for_run", lambda lim, t, d: f"RULES {t} {d}")
        graph.create_run_state("GLD", "2026-12-02")
        assert graph.propagator.create_initial_state.call_args.kwargs["trade_rules_context"] == "RULES GLD 2026-12-02"
