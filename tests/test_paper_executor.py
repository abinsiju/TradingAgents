"""The paper executor: submitting, filling, exiting, booking P&L, and the account report."""

import json
from datetime import UTC, date, datetime

import pytest

from tradingagents.agents.schemas import TradeDirection, TradeProposal
from tradingagents.paper import Bar, PaperExecutor, render, summarize
from tradingagents.risk import MarketContext, PaperLedger, RiskDecision, RiskLimits, RiskManager, RiskStatus

TRADE_DATE = "2026-12-02"          # the run; the next bar is Thursday 12-03
D3, D4, D7, D8 = date(2026, 12, 3), date(2026, 12, 4), date(2026, 12, 7), date(2026, 12, 8)


def bar(d, o, h, l, c):  # noqa: E741
    return Bar(d, o, h, l, c)


class FakeBars:
    """A bar provider over a fixed history; counts how it was asked."""

    def __init__(self, **by_ticker):
        self.by_ticker = by_ticker
        self.calls = 0

    def __call__(self, ticker, after, until):
        self.calls += 1
        if ticker not in self.by_ticker:
            raise RuntimeError(f"no data for {ticker}")
        return [b for b in self.by_ticker[ticker] if after < b.date <= until]


def proposal(direction="long", **kw):
    base = {"long": dict(entry=100.0, stop_loss=95.0, take_profit=110.0),
            "short": dict(entry=100.0, stop_loss=105.0, take_profit=90.0)}[direction]
    base.update(kw)
    return TradeProposal(ticker=base.pop("ticker", "GLD"), direction=direction, risk_percent=1.0,
                         rationale="r", valid_until=base.pop("valid_until", "2026-12-08"), **base)


def decision(status="approve", units=20.0, **kw):
    return RiskDecision(status=RiskStatus(status), ticker="GLD", direction="long", units=units,
                        risk_amount=units * 5, risk_pct=1.0, evaluated_at="2026-12-02T21:00:00+00:00",
                        reasons=["all limits satisfied"], **kw)


@pytest.fixture
def limits(tmp_path):
    calendar = tmp_path / "events.csv"
    calendar.write_text("datetime_et,name,source,minutes_before,minutes_after\n", encoding="utf-8")
    # Costs off, so the fill and exit tests read as plain arithmetic; the cost tests turn them on.
    return RiskLimits(risk_dir=tmp_path / "risk", slippage_bps=0.0, commission_per_order=0.0,
                      calendar_path=calendar)


def executor(limits, bars, ledger=None, **kw):
    return PaperExecutor(limits, ledger or PaperLedger(), bars=bars, **kw)


def submit(ex, prop=None, dec=None, order_type="limit", run_id="GLD:2026-12-02"):
    return ex.submit(prop or proposal(), dec or decision(), run_id=run_id, trade_date=TRADE_DATE,
                     order_type=order_type, links={"state_log": "x.json"})


@pytest.mark.unit
class TestSubmit:
    def test_an_approved_proposal_becomes_a_pending_order_with_its_links(self, limits):
        ex = executor(limits, FakeBars())
        order = submit(ex)
        assert ex.ledger.orders == [order]
        assert (order["direction"], order["units"], order["entry"]) == ("long", 20.0, 100.0)
        assert (order["stop_loss"], order["take_profit"], order["valid_until"]) == (95.0, 110.0, "2026-12-08")
        assert order["run_id"] == "GLD:2026-12-02" and order["links"] == {"state_log": "x.json"}
        assert order["risk_decision"]["status"] == "approve" and order["risk_decision"]["evaluated_at"]

    def test_a_shrunk_proposal_is_accepted_too(self, limits):
        assert submit(executor(limits, FakeBars()), dec=decision("shrink", units=10.0))["units"] == 10.0

    def test_a_decision_may_be_the_dict_a_state_log_holds(self, limits):
        assert submit(executor(limits, FakeBars()), dec=decision().to_dict())["units"] == 20.0

    @pytest.mark.parametrize("status", ["reject", "no_trade"])
    def test_rejected_and_no_trade_decisions_are_refused(self, limits, status):
        with pytest.raises(ValueError, match="only approved or shrunk"):
            submit(executor(limits, FakeBars()), dec=decision(status, units=0.0))

    def test_a_flat_proposal_is_refused(self, limits):
        with pytest.raises(ValueError, match="flat"):
            submit(executor(limits, FakeBars()), prop=TradeProposal(ticker="GLD", direction=TradeDirection.FLAT))

    def test_an_unknown_order_type_is_refused(self, limits):
        with pytest.raises(ValueError, match="order_type"):
            submit(executor(limits, FakeBars()), order_type="stop")

    def test_the_kill_switch_stops_new_orders(self, limits):
        with pytest.raises(ValueError, match="kill switch"):
            submit(executor(limits.with_changes(kill_switch=True), FakeBars()))

    def test_a_run_is_submitted_once(self, limits):
        ex = executor(limits, FakeBars())
        submit(ex)
        with pytest.raises(ValueError, match="already submitted"):
            submit(ex)

    def test_a_waiting_order_counts_against_the_group_cap(self, limits):
        from tradingagents.risk import Group
        lim = limits.with_changes(groups=(Group("gold", 50.0, ("GLD", "SLV")),))
        ex = executor(lim, FakeBars())
        submit(ex, dec=decision(units=50.0))                       # 5,000 notional pending: the whole cap
        assert [e["ticker"] for e in ex.ledger.exposures()] == ["GLD"]
        assert ex.ledger.exposures()[0]["notional"] == 5000.0


@pytest.mark.unit
class TestMarketEntries:
    def test_it_fills_at_the_next_bars_open_plus_slippage(self, limits):
        bars = FakeBars(GLD=[bar(D3, 101.0, 103.0, 100.0, 102.0)])
        ex = executor(limits.with_changes(slippage_bps=10.0), bars)
        submit(ex, order_type="market")
        report = ex.update(D3)
        position = ex.ledger.positions[0]
        assert position["entry"] == pytest.approx(101.0 * 1.001)
        assert position["opened_at"] == "2026-12-03" and report.filled == [position["id"]]
        assert ex.ledger.orders == []

    def test_a_short_slips_the_other_way(self, limits):
        bars = FakeBars(GLD=[bar(D3, 100.0, 101.0, 99.0, 100.0)])
        ex = executor(limits.with_changes(slippage_bps=10.0), bars)
        submit(ex, prop=proposal("short"), order_type="market")
        ex.update(D3)
        assert ex.ledger.positions[0]["entry"] == pytest.approx(100.0 * 0.999)

    def test_the_position_records_everything_it_was_made_from(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 100.0, 103.0, 99.0, 102.0)]))
        order = submit(ex, order_type="market")
        ex.update(D3)
        p = ex.ledger.positions[0]
        assert (p["ticker"], p["direction"], p["units"]) == ("GLD", "long", 20.0)
        assert (p["stop_loss"], p["take_profit"], p["opened_at"]) == (95.0, 110.0, "2026-12-03")
        assert p["run_id"] == "GLD:2026-12-02" and p["order_id"] == order["id"]
        assert p["risk_decision"]["status"] == "approve" and p["links"] == {"state_log": "x.json"}
        assert p["initial_risk"] == pytest.approx(20 * 5)

    def test_it_waits_while_there_is_no_next_bar(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(date(2026, 12, 2), 99, 100, 98, 99)]))   # only the run's own day
        submit(ex, order_type="market")
        report = ex.update(date(2026, 12, 2))
        assert report.pending and not report.filled and ex.ledger.positions == []

    def test_a_market_order_does_not_expire_with_valid_until(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D8, 100.0, 103.0, 99.0, 102.0)]))
        submit(ex, order_type="market", prop=proposal(valid_until="2026-12-04"))
        ex.update(D8)
        assert len(ex.ledger.positions) == 1

    def test_an_open_already_past_the_target_cancels_the_order(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 112.0, 113.0, 111.0, 112.0)]))
        submit(ex, order_type="market")
        report = ex.update(D3)
        assert ex.ledger.positions == [] and report.expired
        assert "past the target" in ex.ledger.expired[0]["reason"]

    def test_the_fill_bar_can_stop_the_trade_out_at_once(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 100.0, 101.0, 94.0, 96.0)]))
        submit(ex, order_type="market")
        report = ex.update(D3)
        assert ex.ledger.positions == [] and ex.ledger.closed[0]["exit"] == 95.0 and report.closed

    def test_the_fill_bar_with_both_levels_stops_first(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 100.0, 112.0, 93.0, 100.0)]))
        submit(ex, order_type="market")
        ex.update(D3)
        assert ex.ledger.closed[0]["exit_reason"] == "stop"


@pytest.mark.unit
class TestLimitEntries:
    def test_it_fills_when_price_trades_through_the_limit(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 102.0, 103.0, 99.0, 101.0)]))
        submit(ex)
        ex.update(D3)
        p = ex.ledger.positions[0]
        assert p["entry"] == 100.0 and p["opened_at"] == "2026-12-03" and p["order_type"] == "limit"

    def test_a_better_open_fills_at_the_open(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 99.0, 101.0, 98.0, 100.0)]))
        submit(ex)
        ex.update(D3)
        assert ex.ledger.positions[0]["entry"] == 99.0

    def test_there_is_no_slippage_on_a_limit_fill(self, limits):
        ex = executor(limits.with_changes(slippage_bps=50.0), FakeBars(GLD=[bar(D3, 102.0, 103.0, 99.0, 101.0)]))
        submit(ex)
        ex.update(D3)
        assert ex.ledger.positions[0]["entry"] == 100.0

    def test_a_touch_is_not_a_fill(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 102.0, 103.0, 100.0, 101.0)]))
        submit(ex)
        ex.update(D3)
        assert ex.ledger.positions == [] and len(ex.ledger.orders) == 1

    def test_it_waits_while_still_valid(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 103.0, 105.0, 102.0, 104.0)]))
        submit(ex)
        report = ex.update(D3)
        assert report.pending and not report.expired

    def test_it_fills_on_a_later_valid_bar(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 103.0, 105.0, 102.0, 104.0), bar(D4, 103.0, 104.0, 99.0, 100.0)]))
        submit(ex)
        ex.update(D4)
        assert ex.ledger.positions[0]["opened_at"] == "2026-12-04"

    def test_it_expires_when_valid_until_passes_untouched(self, limits):
        bars = FakeBars(GLD=[bar(D3, 103.0, 105.0, 102.0, 104.0), bar(D4, 104.0, 106.0, 103.0, 105.0)])
        ex = executor(limits, bars)
        submit(ex, prop=proposal(valid_until="2026-12-04"))
        report = ex.update(D4)
        assert ex.ledger.orders == [] and ex.ledger.positions == [] and report.expired
        assert "not traded through by 2026-12-04" in ex.ledger.expired[0]["reason"]

    def test_a_bar_after_valid_until_cannot_fill_it(self, limits):
        bars = FakeBars(GLD=[bar(D3, 103.0, 105.0, 102.0, 104.0), bar(D7, 102.0, 103.0, 98.0, 99.0)])
        ex = executor(limits, bars)
        submit(ex, prop=proposal(valid_until="2026-12-04"))
        report = ex.update(D7)
        assert ex.ledger.positions == [] and report.expired

    def test_it_expires_when_the_date_passes_even_with_no_newer_bar(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 103.0, 105.0, 102.0, 104.0)]))
        submit(ex, prop=proposal(valid_until="2026-12-04"))
        assert ex.update(D4).pending                       # the 4th itself is still valid
        assert ex.update(D7).expired                        # the 7th is past it

    def test_a_short_limit_fills_when_the_high_trades_through(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 98.0, 101.0, 97.0, 99.0)]))
        submit(ex, prop=proposal("short"))
        ex.update(D3)
        assert ex.ledger.positions[0]["entry"] == 100.0

    def test_only_the_stop_counts_on_the_limit_fill_bar(self, limits):
        # Down through the limit, and the high also reached the target: the target may have come first.
        ex = executor(limits, FakeBars(GLD=[bar(D3, 111.0, 112.0, 99.0, 105.0)]))
        submit(ex)
        ex.update(D3)
        assert len(ex.ledger.positions) == 1 and ex.ledger.closed == []

    def test_the_stop_does_count_on_the_limit_fill_bar(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 102.0, 103.0, 94.0, 96.0)]))
        submit(ex)
        ex.update(D3)
        assert ex.ledger.closed[0]["exit"] == 95.0 and ex.ledger.closed[0]["exit_reason"] == "stop"


def open_long(limits, later_bars, **kw):
    """A long filled at 100 on 12-03 (stop 95, target 110, 20 units), then ``later_bars``."""
    first = bar(D3, 101.0, 103.0, 99.0, 102.0)
    ex = executor(limits, FakeBars(GLD=[first, *later_bars]), **kw)
    submit(ex)
    return ex


@pytest.mark.unit
class TestExits:
    def test_a_stop_hit_closes_at_the_stop_and_books_the_loss(self, limits):
        ex = open_long(limits, [bar(D4, 100.0, 101.0, 94.0, 96.0)])
        ex.update(D4)
        t = ex.ledger.closed[0]
        assert (t["exit"], t["exit_reason"], t["closed_at"]) == (95.0, "stop", "2026-12-04")
        assert t["pnl"] == pytest.approx(-100.0) and t["r_multiple"] == pytest.approx(-1.0)
        assert ex.ledger.total_pnl() == pytest.approx(-100.0) and ex.ledger.positions == []

    def test_a_gap_through_the_stop_closes_at_the_open_with_a_bigger_loss(self, limits):
        ex = open_long(limits, [bar(D4, 92.0, 93.0, 90.0, 91.0)])
        ex.update(D4)
        t = ex.ledger.closed[0]
        assert (t["exit"], t["exit_reason"]) == (92.0, "stop_gap")
        assert t["pnl"] == pytest.approx(-160.0) and t["r_multiple"] == pytest.approx(-1.6)

    def test_a_take_profit_hit_closes_at_the_target(self, limits):
        ex = open_long(limits, [bar(D4, 104.0, 112.0, 103.0, 111.0)])
        ex.update(D4)
        t = ex.ledger.closed[0]
        assert (t["exit"], t["exit_reason"]) == (110.0, "take_profit")
        assert t["pnl"] == pytest.approx(200.0) and t["r_multiple"] == pytest.approx(2.0)

    def test_both_levels_in_one_bar_the_stop_is_assumed_first(self, limits):
        ex = open_long(limits, [bar(D4, 100.0, 112.0, 93.0, 100.0)])
        ex.update(D4)
        t = ex.ledger.closed[0]
        assert (t["exit"], t["exit_reason"]) == (95.0, "stop") and t["pnl"] < 0

    def test_a_short_stop_and_target_work_the_same_way(self, limits):
        first = bar(D3, 99.0, 101.0, 98.0, 99.0)
        for later, exit_price, reason, pnl in [
                (bar(D4, 99.0, 106.0, 98.0, 100.0), 105.0, "stop", -100.0),
                (bar(D4, 108.0, 109.0, 107.0, 108.0), 108.0, "stop_gap", -160.0),
                (bar(D4, 95.0, 96.0, 89.0, 91.0), 90.0, "take_profit", 200.0),
                (bar(D4, 99.0, 106.0, 88.0, 100.0), 105.0, "stop", -100.0)]:
            ex = executor(limits, FakeBars(GLD=[first, later]))
            submit(ex, prop=proposal("short"))
            ex.update(D4)
            t = ex.ledger.closed[0]
            assert (t["exit"], t["exit_reason"], round(t["pnl"], 6)) == (exit_price, reason, pnl)

    def test_a_quiet_bar_leaves_it_open_and_marks_it_to_the_close(self, limits):
        ex = open_long(limits, [bar(D4, 101.0, 106.0, 98.0, 104.0)])
        ex.update(D4)
        p = ex.ledger.positions[0]
        assert (p["mark"], p["mark_date"]) == (104.0, "2026-12-04") and ex.ledger.closed == []
        assert summarize(ex.ledger, limits)["unrealized_pnl"] == pytest.approx(80.0)    # (104 - 100) * 20

    def test_the_first_bar_after_the_fill_is_checked_too(self, limits):
        ex = open_long(limits, [bar(D4, 100.0, 101.0, 94.0, 96.0)])
        ex.update(D3)
        assert ex.ledger.closed == []
        ex.update(D4)
        assert len(ex.ledger.closed) == 1

    def test_commission_comes_off_both_legs(self, limits):
        lim = limits.with_changes(commission_per_unit=0.05, commission_pct=0.01, commission_per_order=0.0)
        ex = open_long(lim, [bar(D4, 104.0, 112.0, 103.0, 111.0)])
        ex.update(D4)
        # per unit: 0.05 * 20 each way; percent: 0.01% of 2,000 and of 2,200.
        commission = 2 * 0.05 * 20 + 0.0001 * (2000 + 2200)
        t = ex.ledger.closed[0]
        assert t["commission"] == pytest.approx(commission) and t["pnl"] == pytest.approx(200.0 - commission)

    def test_the_default_commission_is_one_dollar_per_order_so_a_round_trip_costs_two(self, limits):
        from tradingagents.risk import load_limits, DEFAULT_LIMITS_PATH
        assert RiskLimits().commission_per_order == 1.0
        assert load_limits(DEFAULT_LIMITS_PATH).commission_per_order == 1.0
        ex = open_long(limits.with_changes(commission_per_order=1.0), [bar(D4, 104.0, 112.0, 103.0, 111.0)])
        ex.update(D4)
        t = ex.ledger.closed[0]
        assert t["commission"] == pytest.approx(2.0) and t["gross_pnl"] == pytest.approx(200.0)
        assert t["pnl"] == pytest.approx(198.0) and t["r_multiple"] == pytest.approx(1.98)
        assert t["gross_r"] == pytest.approx(2.0) and ex.ledger.total_pnl() == pytest.approx(198.0)

    def test_a_losing_trade_pays_both_orders_too(self, limits):
        ex = open_long(limits.with_changes(commission_per_order=1.0), [bar(D4, 100.0, 101.0, 94.0, 96.0)])
        ex.update(D4)
        assert ex.ledger.closed[0]["pnl"] == pytest.approx(-102.0)

    def test_an_order_that_never_fills_costs_nothing(self, limits):
        ex = executor(limits.with_changes(commission_per_order=1.0),
                      FakeBars(GLD=[bar(D3, 103.0, 105.0, 102.0, 104.0)]))
        submit(ex, prop=proposal(valid_until="2026-12-03"))
        ex.update(D4)
        assert ex.ledger.expired and ex.ledger.total_pnl() == 0.0

    def test_an_update_with_no_new_bars_changes_nothing(self, limits):
        ex = open_long(limits, [bar(D4, 101.0, 106.0, 98.0, 104.0)])
        ex.update(D4)
        before = json.dumps([ex.ledger.positions, ex.ledger.closed, ex.ledger.realized], sort_keys=True)
        report = ex.update(D4)
        assert json.dumps([ex.ledger.positions, ex.ledger.closed, ex.ledger.realized], sort_keys=True) == before
        assert not report.filled and not report.closed

    def test_a_position_is_walked_over_every_bar_since_the_last_update(self, limits):
        ex = open_long(limits, [bar(D4, 101.0, 106.0, 98.0, 104.0), bar(D7, 104.0, 108.0, 103.0, 107.0),
                                bar(D8, 107.0, 111.0, 106.0, 110.0)])
        ex.update(D3)
        report = ex.update(D8)
        t = ex.ledger.closed[0]
        assert report.closed and t["closed_at"] == "2026-12-08" and t["exit"] == 110.0

    def test_a_ticker_with_no_data_is_reported_and_left_alone(self, limits):
        ex = executor(limits, FakeBars())
        submit(ex, order_type="market")
        report = ex.update(D3)
        assert report.no_data == ["GLD"] and len(ex.ledger.orders) == 1

    def test_the_executor_never_closes_a_position_it_has_no_id_for(self, limits):
        ledger = PaperLedger()
        ledger.open_position("GLD", 5000.0)                        # the old, bare shape
        ex = executor(limits, FakeBars(GLD=[bar(D3, 1.0, 200.0, 0.5, 100.0)]), ledger)
        ex.update(D3)
        assert ledger.positions == [{"ticker": "GLD", "notional": 5000.0}] and ledger.closed == []


@pytest.mark.unit
class TestLossCapsGoLive:
    def test_a_booked_loss_halts_new_trades_the_same_day(self, limits):
        # 5% stop on 40 units of a 100 stock: a 200 loss, exactly the 2% daily cap on 10,000.
        ex = open_long(limits, [bar(D4, 100.0, 101.0, 94.0, 96.0)])
        ex.ledger.orders[0]["units"] = 40.0
        ex.update(D4)
        assert ex.ledger.total_pnl() == pytest.approx(-200.0)
        manager = RiskManager(limits, ex.ledger, log=False)
        now = datetime(2026, 12, 4, 22, 0, tzinfo=UTC)
        verdict = manager.evaluate(proposal(valid_until="2026-12-08"), MarketContext(2.0, 100.0), now)
        assert verdict.status == RiskStatus.REJECT and "daily_loss_cap" in verdict.checks
        assert verdict.checks["daily_loss_cap"].startswith("fail")

    def test_the_loss_is_booked_on_the_day_the_trade_closed(self, limits):
        ex = open_long(limits, [bar(D4, 100.0, 101.0, 94.0, 96.0)])
        ex.update(D4)
        assert ex.ledger.realized[0]["time"].startswith("2026-12-04") and ex.ledger.realized[0]["position_id"]

    def test_open_positions_count_against_the_group_cap(self, limits):
        from tradingagents.risk import Group
        ex = open_long(limits, [])
        ex.update(D3)
        lim = limits.with_changes(groups=(Group("gold", 20.0, ("GLD", "SLV")),))
        # 2,000 open of GLD against a 2,000 cap: SLV has no room.
        verdict = RiskManager(lim, ex.ledger, log=False).evaluate(
            proposal(ticker="SLV"), MarketContext(2.0, 100.0), datetime(2026, 12, 3, 22, 0, tzinfo=UTC))
        assert verdict.checks["group_gold"].startswith("fail")


@pytest.mark.unit
class TestLedgerAndAccount:
    def test_the_full_ledger_round_trips_through_its_file(self, limits):
        ex = open_long(limits, [bar(D4, 100.0, 101.0, 94.0, 96.0)])
        submit(ex, run_id="GLD:other")
        ex.ledger.path = limits.ledger_path
        ex.update(D4)
        ex.ledger.save()
        again = PaperLedger.load(limits.ledger_path)
        assert again.closed == ex.ledger.closed and again.orders == ex.ledger.orders
        assert again.realized == ex.ledger.realized and again.seq == ex.ledger.seq

    def test_a_ledger_file_from_before_the_executor_still_loads(self, limits):
        limits.ledger_path.parent.mkdir(parents=True)
        limits.ledger_path.write_text(json.dumps({
            "realized": [{"time": "2026-12-01T21:00:00+00:00", "pnl": -50.0, "ticker": "GLD"}],
            "positions": [{"ticker": "SLV", "notional": 1000.0}]}))
        ledger = PaperLedger.load(limits.ledger_path)
        assert ledger.total_pnl() == -50.0 and ledger.orders == [] and ledger.closed == []

    def test_equity_is_start_plus_realized_and_marked_equity_adds_open_pnl(self, limits):
        ex = open_long(limits, [bar(D4, 101.0, 106.0, 98.0, 104.0)])
        ex.ledger.record_pnl(datetime(2026, 11, 30, 21, 0, tzinfo=UTC), 150.0)
        ex.update(D4)
        s = summarize(ex.ledger, limits)
        assert (s["equity"], s["unrealized_pnl"], s["marked_equity"]) == (10_150.0, pytest.approx(80.0),
                                                                          pytest.approx(10_230.0))
        assert (s["open"], s["pending"], s["closed"]) == (1, 0, 0)

    def test_the_report_lists_positions_closed_trades_and_pnl(self, limits):
        ex = open_long(limits, [bar(D4, 100.0, 101.0, 94.0, 96.0)])
        submit(ex, run_id="GLD:second", prop=proposal(ticker="SLV"))
        ex.update(D4)
        text = render(ex.ledger, limits)
        for needle in ("PAPER ACCOUNT", "Equity", "9,900.00", "OPEN POSITIONS (0)", "PENDING ORDERS (1)",
                       "CLOSED TRADES (1)", "stop", "-100.00", "R -1.00"):
            assert needle in text

    def test_win_rate_and_average_r(self, limits):
        ex = executor(limits, FakeBars(GLD=[bar(D3, 101.0, 103.0, 99.0, 102.0), bar(D4, 104.0, 112.0, 103.0, 111.0)],
                                       SLV=[bar(D3, 101.0, 103.0, 99.0, 102.0), bar(D4, 100.0, 101.0, 94.0, 96.0)]))
        submit(ex)
        submit(ex, prop=proposal(ticker="SLV"), run_id="SLV:2026-12-02")
        ex.update(D4)
        s = summarize(ex.ledger, limits)
        assert s["closed"] == 2 and s["win_rate"] == 0.5 and s["average_r"] == pytest.approx(0.5)


@pytest.mark.unit
class TestOnlyCompletedSessions:
    def test_the_last_completed_session_depends_on_the_new_york_clock(self):
        from tradingagents.paper import completed_through
        cases = [
            (datetime(2026, 12, 3, 15, 2, tzinfo=UTC), date(2026, 12, 2)),    # 10:02 ET: Thursday still trading
            (datetime(2026, 12, 3, 21, 29, tzinfo=UTC), date(2026, 12, 2)),   # 16:29 ET: not yet final
            (datetime(2026, 12, 3, 21, 30, tzinfo=UTC), date(2026, 12, 3)),   # 16:30 ET: final
            (datetime(2026, 12, 3, 4, 0, tzinfo=UTC), date(2026, 12, 2)),     # 23:00 ET the evening before
            (datetime(2027, 6, 9, 20, 29, tzinfo=UTC), date(2027, 6, 8)),     # 16:29 EDT
            (datetime(2027, 6, 9, 20, 30, tzinfo=UTC), date(2027, 6, 9)),     # 16:30 EDT
        ]
        for now, expected in cases:
            assert completed_through(now) == expected, now

    def test_the_default_update_ignores_a_bar_that_is_still_forming(self, limits):
        bars = FakeBars(GLD=[bar(D3, 101.0, 103.0, 99.0, 102.0)])
        morning = datetime(2026, 12, 3, 15, 2, tzinfo=UTC)
        ex = executor(limits, bars, now=lambda: morning)
        submit(ex, order_type="market")
        report = ex.update()                      # the 3rd is trading: nothing may fill on it
        assert not report.filled and ex.ledger.positions == [] and report.pending

    def test_the_default_update_uses_the_bar_once_the_session_is_final(self, limits):
        bars = FakeBars(GLD=[bar(D3, 101.0, 103.0, 99.0, 102.0)])
        evening = datetime(2026, 12, 3, 22, 0, tzinfo=UTC)
        ex = executor(limits, bars, now=lambda: evening)
        submit(ex, order_type="market")
        assert ex.update().filled

    def test_a_stop_is_not_hit_by_todays_unfinished_low(self, limits):
        bars = FakeBars(GLD=[bar(D3, 101.0, 103.0, 99.0, 102.0), bar(D4, 100.0, 101.0, 94.0, 96.0)])
        ex = executor(limits, bars, now=lambda: datetime(2026, 12, 4, 15, 0, tzinfo=UTC))   # Friday morning
        submit(ex)
        ex.update()
        assert len(ex.ledger.positions) == 1 and ex.ledger.closed == []      # Friday's low does not count yet

    def test_an_explicit_date_is_used_as_given(self, limits):
        bars = FakeBars(GLD=[bar(D3, 101.0, 103.0, 99.0, 102.0)])
        ex = executor(limits, bars, now=lambda: datetime(2026, 12, 3, 15, 2, tzinfo=UTC))
        submit(ex, order_type="market")
        assert ex.update(D3).filled


@pytest.mark.unit
class TestShortsFlag:
    def test_a_short_can_be_submitted_when_allowed(self, limits):
        order = submit(executor(limits, FakeBars()), prop=proposal("short"))
        assert order["direction"] == "short" and order["stop_loss"] == 105.0

    def test_a_short_is_refused_when_the_flag_is_off_but_a_long_is_not(self, limits):
        ex = executor(limits.with_changes(allow_shorts=False), FakeBars())
        with pytest.raises(ValueError, match="shorts are disabled"):
            submit(ex, prop=proposal("short"))
        assert submit(ex)["direction"] == "long"
