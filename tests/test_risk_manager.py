"""The plain-code risk manager: every rule, the log, the limits file, and the graph node."""

import json
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from tradingagents.agents.schemas import TradeDirection, TradeProposal
from tradingagents.risk import (
    DEFAULT_LIMITS_PATH,
    Group,
    MarketContext,
    PaperLedger,
    RiskLimits,
    RiskManager,
    RiskStatus,
    load_calendar,
    load_limits,
    set_kill_switch,
)
from tradingagents.risk.node import create_risk_manager_node, decision_time

NOW = datetime(2026, 12, 2, 15, 0, tzinfo=UTC)          # a Wednesday, 10:00 in New York
MARKET = MarketContext(atr=1.0, last_price=100.0)

GROUPS = (
    Group("gold_silver", 50.0, ("GLD", "SLV", "GC=F", "SI=F")),
    Group("nasdaq_tech", 50.0, ("QQQ", "NQ=F", "AAPL", "MSFT", "NVDA")),
)


@pytest.fixture
def limits(tmp_path):
    calendar = tmp_path / "events.csv"
    calendar.write_text("# no events\ndatetime_et,name,source,minutes_before,minutes_after\n", encoding="utf-8")
    return RiskLimits(calendar_path=calendar, groups=GROUPS, risk_dir=tmp_path / "risk")


def long(**kw):
    base = dict(ticker="GLD", direction=TradeDirection.LONG, entry=100.0, stop_loss=98.0, take_profit=104.0,
                risk_percent=1.0, rationale="r", valid_until="2026-12-04")
    base.update(kw)
    return TradeProposal(**base)


def short(**kw):
    base = dict(ticker="GLD", direction=TradeDirection.SHORT, entry=100.0, stop_loss=102.0, take_profit=96.0,
                risk_percent=1.0, rationale="r", valid_until="2026-12-04")
    base.update(kw)
    return TradeProposal(**base)


def evaluate(limits, proposal, market=MARKET, now=NOW, ledger=None, log=False):
    return RiskManager(limits, ledger or PaperLedger(), log=log).evaluate(proposal, market, now)


def failed(decision):
    return {name for name, result in decision.checks.items() if result.startswith("fail")}


@pytest.mark.unit
class TestSizing:
    def test_an_ordinary_trade_is_approved_and_sized_from_the_stop_distance(self, limits):
        d = evaluate(limits, long())
        # 1% of 10,000 is 100 at risk; the stop is 2 away, so 50 units.
        assert d.status == RiskStatus.APPROVE and d.units == 50
        assert d.risk_amount == pytest.approx(100.0) and d.risk_pct == pytest.approx(1.0)
        assert d.notional == pytest.approx(5000.0)

    def test_a_short_is_sized_the_same_way(self, limits):
        d = evaluate(limits, short())
        assert d.status == RiskStatus.APPROVE and d.units == 50

    def test_risk_above_the_cap_is_shrunk_to_one_percent(self, limits):
        d = evaluate(limits, long(risk_percent=3.0))
        assert d.status == RiskStatus.SHRINK and d.units == 50
        assert any("3% to the 1% per-trade cap" in a for a in d.adjustments)

    def test_risk_below_the_cap_is_never_sized_up(self, limits):
        d = evaluate(limits, long(risk_percent=0.25))
        assert d.status == RiskStatus.APPROVE and d.units == 12           # 25 / 2, floored
        assert d.risk_pct < 0.25 + 1e-9

    def test_the_cap_comes_from_the_limits_file(self, limits):
        d = evaluate(limits.with_changes(max_risk_pct=0.5), long(risk_percent=1.0))
        assert d.status == RiskStatus.SHRINK and d.units == 25

    def test_the_equity_comes_from_the_limits_and_recorded_pnl(self, limits):
        ledger = PaperLedger()
        ledger.record_pnl(NOW - timedelta(days=30), 1000.0)               # last month: not a loss cap matter
        d = evaluate(limits, long(), ledger=ledger)
        assert d.equity == 11_000.0 and d.units == 55

    def test_whole_units_unless_fractions_are_allowed(self, limits):
        wide = long(stop_loss=97.0, take_profit=106.0)                    # 100 / 3 = 33.3
        assert evaluate(limits, wide).units == 33
        assert evaluate(limits.with_changes(fractional_units=True), wide).units == pytest.approx(100 / 3)

    def test_a_position_too_small_for_one_unit_is_rejected(self, limits):
        d = evaluate(limits.with_changes(equity=100.0),
                     long(ticker="XOM", entry=100.0, stop_loss=90.0, take_profit=130.0),
                     market=MarketContext(atr=5.0, last_price=100.0))
        assert d.status == RiskStatus.REJECT and "below one unit" in " ".join(d.reasons)

    def test_a_position_is_never_bigger_than_the_account(self, limits):
        # 1 ATR is 0.5, so 100 / 0.5 = 200 units at 100 each is 20,000: twice the account.
        d = evaluate(limits, long(ticker="XOM", entry=100.0, stop_loss=99.5, take_profit=101.0),
                     market=MarketContext(atr=0.5, last_price=100.0))
        assert d.status == RiskStatus.SHRINK and d.notional <= 10_000 + 1e-9 and d.units == 100


@pytest.mark.unit
class TestStopAndReward:
    def test_todays_case_a_stop_of_0_2_atr_is_rejected(self, limits):
        """The GLD run: entry 335.8, stop 337.5, ATR 7.709, a short. The stop is 0.22 ATR away."""
        proposal = short(entry=335.8, stop_loss=337.5, take_profit=313.96)
        d = evaluate(limits, proposal, market=MarketContext(atr=7.709, last_price=335.41))
        assert d.status == RiskStatus.REJECT and d.units == 0
        assert "min_stop_distance" in failed(d)
        assert "0.221 ATR" in " ".join(d.reasons)

    def test_a_stop_exactly_one_atr_away_is_accepted(self, limits):
        d = evaluate(limits, long(ticker="XOM", stop_loss=99.0, take_profit=102.0, risk_percent=0.5))
        assert d.status == RiskStatus.APPROVE and "min_stop_distance" not in failed(d)

    def test_a_stop_just_inside_one_atr_is_rejected(self, limits):
        d = evaluate(limits, long(stop_loss=99.01, take_profit=102.0))
        assert "min_stop_distance" in failed(d)

    def test_the_minimum_stop_distance_is_configurable(self, limits):
        d = evaluate(limits.with_changes(min_stop_atr=2.5), long(stop_loss=98.0, take_profit=106.0))
        assert "min_stop_distance" in failed(d)

    def test_reward_to_risk_of_exactly_1_5_is_accepted(self, limits):
        assert evaluate(limits, long(stop_loss=98.0, take_profit=103.0)).status == RiskStatus.APPROVE

    def test_reward_to_risk_of_1_49_is_rejected(self, limits):
        d = evaluate(limits, long(stop_loss=98.0, take_profit=102.98))
        assert d.status == RiskStatus.REJECT and failed(d) == {"min_reward_risk"}

    def test_a_short_is_held_to_the_same_ratio(self, limits):
        d = evaluate(limits, short(stop_loss=102.0, take_profit=97.5))
        assert "min_reward_risk" in failed(d)

    def test_every_failed_rule_is_reported_not_only_the_first(self, limits):
        d = evaluate(limits, long(stop_loss=99.9, take_profit=100.1))
        assert {"min_stop_distance", "min_reward_risk"} <= failed(d)
        assert len(d.reasons) >= 2

    def test_an_entry_far_from_the_last_price_is_stale(self, limits):
        d = evaluate(limits, long(entry=105.0, stop_loss=103.0, take_profit=109.0))
        assert "entry_near_price" in failed(d)

    @pytest.mark.parametrize("market", [None, MarketContext(None, 100.0), MarketContext(1.0, None),
                                        MarketContext(0.0, 100.0), MarketContext(float("nan"), 100.0)])
    def test_missing_market_data_fails_closed(self, limits, market):
        d = evaluate(limits, long(), market=market)
        assert d.status == RiskStatus.REJECT and "market_data" in failed(d)


@pytest.mark.unit
class TestLossCaps:
    def _ledger(self, *entries):
        ledger = PaperLedger()
        for when, pnl in entries:
            ledger.record_pnl(when, pnl)
        return ledger

    def test_a_daily_loss_at_the_cap_halts_new_trades(self, limits):
        d = evaluate(limits, long(), ledger=self._ledger((NOW - timedelta(hours=2), -200.0)))
        assert d.status == RiskStatus.REJECT and failed(d) == {"daily_loss_cap"}

    def test_a_daily_loss_just_under_the_cap_does_not(self, limits):
        d = evaluate(limits, long(), ledger=self._ledger((NOW - timedelta(hours=2), -199.0)))
        assert d.status != RiskStatus.REJECT

    def test_yesterdays_loss_does_not_count_against_today(self, limits):
        d = evaluate(limits, long(), ledger=self._ledger((NOW - timedelta(days=1), -300.0)))
        assert "daily_loss_cap" not in failed(d)

    def test_the_day_is_the_new_york_day(self, limits):
        # 02:30 UTC on Dec 2 is 21:30 on Dec 1 in New York: yesterday for a trade at 15:00 UTC.
        d = evaluate(limits, long(), ledger=self._ledger((datetime(2026, 12, 2, 2, 30, tzinfo=UTC), -300.0)))
        assert "daily_loss_cap" not in failed(d)

    def test_gains_offset_losses_within_the_day(self, limits):
        d = evaluate(limits, long(), ledger=self._ledger(
            (NOW - timedelta(hours=3), -300.0), (NOW - timedelta(hours=1), 150.0)))
        assert "daily_loss_cap" not in failed(d)

    def test_the_cap_resets_the_next_day(self, limits):
        ledger = self._ledger((NOW, -200.0))
        assert "daily_loss_cap" in failed(evaluate(limits, long(), ledger=ledger))
        tomorrow = NOW + timedelta(days=1)
        d = evaluate(limits, long(valid_until="2026-12-05"), now=tomorrow, ledger=ledger)
        assert "daily_loss_cap" not in failed(d)

    def test_a_weekly_loss_at_the_cap_halts_new_trades(self, limits):
        # Mon, Tue and Wed morning: each day under 2%, the week at 5% of the week's starting equity.
        ledger = self._ledger((datetime(2026, 11, 30, 16, 0, tzinfo=UTC), -190.0),
                              (datetime(2026, 12, 1, 16, 0, tzinfo=UTC), -190.0),
                              (NOW - timedelta(hours=1), -130.0))
        d = evaluate(limits, long(), ledger=ledger)
        assert d.status == RiskStatus.REJECT and failed(d) == {"weekly_loss_cap"}

    def test_a_weekly_loss_just_under_the_cap_does_not(self, limits):
        ledger = self._ledger((datetime(2026, 11, 30, 16, 0, tzinfo=UTC), -190.0),
                              (datetime(2026, 12, 1, 16, 0, tzinfo=UTC), -190.0),
                              (NOW - timedelta(hours=1), -100.0))
        assert "weekly_loss_cap" not in failed(evaluate(limits, long(), ledger=ledger))

    def test_the_weekly_cap_resets_the_next_week(self, limits):
        ledger = self._ledger((datetime(2026, 11, 30, 16, 0, tzinfo=UTC), -520.0))
        next_week = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)
        assert "weekly_loss_cap" in failed(evaluate(limits, long(), ledger=ledger))
        d = evaluate(limits, long(valid_until="2026-12-09"), now=next_week, ledger=ledger)
        assert "weekly_loss_cap" not in failed(d)

    def test_the_caps_come_from_the_limits_file(self, limits):
        ledger = self._ledger((NOW, -100.0))
        assert evaluate(limits.with_changes(daily_loss_pct=1.0), long(), ledger=ledger).status == RiskStatus.REJECT

    def test_a_ledger_on_disk_is_read_and_a_bad_one_closes_the_gate(self, limits):
        ledger = PaperLedger(limits.ledger_path)
        ledger.record_pnl(NOW, -250.0)
        ledger.save()
        manager = RiskManager(limits, log=False)
        assert manager.evaluate(long(), MARKET, NOW).status == RiskStatus.REJECT
        limits.ledger_path.write_text("{not json", encoding="utf-8")
        d = manager.evaluate(long(), MARKET, NOW)
        assert d.status == RiskStatus.REJECT and "failing closed" in d.reasons[0]


@pytest.mark.unit
class TestGroupExposure:
    def _book(self, *positions):
        ledger = PaperLedger()
        for ticker, notional in positions:
            ledger.open_position(ticker, notional)
        return ledger

    def test_exposure_in_a_correlated_name_counts_against_the_group(self, limits):
        # GLD + SLV share a 5,000 cap. 3,000 of SLV is open, so GLD gets 2,000: 20 units, not 50.
        d = evaluate(limits, long(), ledger=self._book(("SLV", 3000.0)))
        assert d.status == RiskStatus.SHRINK and d.units == 20 and d.notional == 2000.0
        assert any("gold_silver" in a for a in d.adjustments)

    def test_a_full_group_rejects_a_new_trade(self, limits):
        d = evaluate(limits, long(), ledger=self._book(("SLV", 5000.0)))
        assert d.status == RiskStatus.REJECT and "group_gold_silver" in failed(d)

    def test_the_same_name_counts_too(self, limits):
        assert evaluate(limits, long(), ledger=self._book(("GLD", 5000.0))).status == RiskStatus.REJECT

    def test_futures_and_etfs_of_one_metal_share_the_cap(self, limits):
        d = evaluate(limits, long(), ledger=self._book(("GC=F", 4000.0)))
        assert d.units == 10

    def test_a_broker_spelling_maps_to_the_group(self, limits):
        d = evaluate(limits, long(ticker="XAUUSD"), ledger=self._book(("SLV", 5000.0)))
        assert "group_gold_silver" in failed(d)

    def test_the_nasdaq_group_covers_the_index_and_tech_shares(self, limits):
        d = evaluate(limits, long(ticker="QQQ"), ledger=self._book(("AAPL", 2000.0), ("NVDA", 1000.0)))
        assert d.status == RiskStatus.SHRINK and d.units == 20

    def test_a_name_outside_every_group_is_not_capped_by_them(self, limits):
        d = evaluate(limits, long(ticker="XOM"), ledger=self._book(("GLD", 5000.0), ("QQQ", 5000.0)))
        assert d.status == RiskStatus.APPROVE

    def test_other_groups_do_not_count(self, limits):
        assert evaluate(limits, long(), ledger=self._book(("QQQ", 5000.0))).status == RiskStatus.APPROVE

    def test_a_closed_position_stops_counting(self, limits):
        ledger = self._book(("SLV", 5000.0))
        ledger.close_position("SLV")
        assert evaluate(limits, long(), ledger=ledger).status == RiskStatus.APPROVE

    def test_the_group_cap_comes_from_the_limits_file(self, limits):
        tight = limits.with_changes(groups=(Group("gold_silver", 10.0, ("GLD", "SLV")),))
        d = evaluate(tight, long())
        assert d.status == RiskStatus.SHRINK and d.units == 10


HEADER = "datetime_et,name,source,minutes_before,minutes_after"
ET = ZoneInfo("America/New_York")


@pytest.mark.unit
class TestNewsBlackout:
    def _with_events(self, limits, tmp_path, *rows):
        path = tmp_path / "cal.csv"
        path.write_text("# events\n" + HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
        return limits.with_changes(calendar_path=path)

    @pytest.mark.parametrize("minutes, blocked", [(-31, False), (-30, True), (-1, True), (0, True),
                                                  (29, True), (30, True), (31, False)])
    def test_thirty_minutes_either_side_of_an_event(self, limits, tmp_path, minutes, blocked):
        # NOW is 10:00 in New York; the event is `minutes` before it.
        event = (NOW - timedelta(minutes=minutes)).astimezone(ET)
        lim = self._with_events(limits, tmp_path, f"{event:%Y-%m-%d %H:%M},CPI,https://x,30,30")
        d = evaluate(lim, long())
        assert ("news_blackout" in failed(d)) is blocked
        if blocked:
            assert "CPI" in " ".join(d.reasons)

    def test_each_event_has_its_own_window(self, limits, tmp_path):
        # 45 minutes before: blocked by a 60 before window, not by a 30 one; 45 after likewise.
        lim = self._with_events(limits, tmp_path,
                                "2026-12-02 10:45,Wide before,https://x,60,0",
                                "2026-12-02 09:15,Wide after,https://x,0,60")
        assert "news_blackout" in failed(evaluate(lim, long()))
        narrow = self._with_events(limits, tmp_path, "2026-12-02 10:45,Narrow,https://x,30,30")
        assert "news_blackout" not in failed(evaluate(narrow, long()))

    def test_a_zero_minute_window_blocks_only_the_exact_moment(self, limits, tmp_path):
        lim = self._with_events(limits, tmp_path, "2026-12-02 10:00,Instant,https://x,0,0")
        assert "news_blackout" in failed(evaluate(lim, long()))
        assert "news_blackout" not in failed(evaluate(lim, long(), now=NOW + timedelta(minutes=1)))

    def test_blank_minutes_use_the_default_from_the_limits(self, limits, tmp_path):
        lim = self._with_events(limits, tmp_path, "2026-12-02 10:50,Blank,https://x,,").with_changes(
            blackout_minutes=60)
        assert "news_blackout" in failed(evaluate(lim, long()))
        assert "news_blackout" not in failed(evaluate(lim.with_changes(blackout_minutes=30), long()))

    @pytest.mark.parametrize("now_utc, blocked", [
        # Winter (EST, UTC-5): 14:00 ET is 19:00Z, so 13:30 to 16:00 ET is 18:30Z to 21:00Z.
        (datetime(2026, 12, 9, 18, 29, tzinfo=UTC), False), (datetime(2026, 12, 9, 18, 30, tzinfo=UTC), True),
        (datetime(2026, 12, 9, 21, 0, tzinfo=UTC), True), (datetime(2026, 12, 9, 21, 1, tzinfo=UTC), False)])
    def test_an_fomc_day_is_blocked_from_1330_to_1600_eastern_in_winter(self, limits, tmp_path, now_utc, blocked):
        lim = self._with_events(limits, tmp_path, "2026-12-09 14:00,FOMC rate decision,https://x,30,120")
        d = evaluate(lim, long(valid_until="2026-12-11"), now=now_utc)
        assert ("news_blackout" in failed(d)) is blocked

    @pytest.mark.parametrize("now_utc, blocked", [
        # Summer (EDT, UTC-4): the same wall-clock window is an hour earlier in UTC: 17:30Z to 20:00Z.
        (datetime(2027, 6, 9, 17, 29, tzinfo=UTC), False), (datetime(2027, 6, 9, 17, 30, tzinfo=UTC), True),
        (datetime(2027, 6, 9, 20, 0, tzinfo=UTC), True), (datetime(2027, 6, 9, 20, 1, tzinfo=UTC), False)])
    def test_the_same_window_moves_an_hour_in_utc_in_summer(self, limits, tmp_path, now_utc, blocked):
        lim = self._with_events(limits, tmp_path, "2027-06-09 14:00,FOMC rate decision,https://x,30,120")
        d = evaluate(lim, long(valid_until="2027-06-11"), now=now_utc)
        assert ("news_blackout" in failed(d)) is blocked

    def test_the_clock_change_weekend_converts_each_side_correctly(self, tmp_path):
        path = tmp_path / "cal.csv"
        path.write_text(HEADER + "\n2027-03-12 08:30,Before change,https://x,30,30\n"
                        "2027-03-15 08:30,After change,https://x,30,30\n", encoding="utf-8")
        before, after = load_calendar(path)
        assert before.start_utc == datetime(2027, 3, 12, 13, 30, tzinfo=UTC)     # EST
        assert after.start_utc == datetime(2027, 3, 15, 12, 30, tzinfo=UTC)      # EDT, after Mar 14

    def test_an_event_hours_away_does_not_block(self, limits, tmp_path):
        lim = self._with_events(limits, tmp_path, "2026-12-02 14:00,FOMC,https://x,30,120")
        assert evaluate(lim, long()).status == RiskStatus.APPROVE

    def test_a_calendar_with_no_events_blocks_nothing(self, limits):
        assert evaluate(limits, long()).checks["news_blackout"] == "pass"

    def test_a_missing_calendar_closes_the_gate(self, limits, tmp_path):
        d = evaluate(limits.with_changes(calendar_path=tmp_path / "nope.csv"), long())
        assert d.status == RiskStatus.REJECT and "calendar unreadable" in " ".join(d.reasons)

    @pytest.mark.parametrize("row", ["not-a-time,CPI,https://x,30,30", "2026-12-02 10:00,CPI,https://x,-5,30",
                                     "2026-12-02 10:00,CPI,https://x,soon,30",
                                     "2027-03-14 02:30,Skipped hour,https://x,30,30"])
    def test_a_malformed_row_closes_the_gate(self, limits, tmp_path, row):
        d = evaluate(self._with_events(limits, tmp_path, row), long())
        assert d.status == RiskStatus.REJECT and "news_blackout" in failed(d)

    def test_a_wrong_header_closes_the_gate(self, limits, tmp_path):
        path = tmp_path / "old.csv"
        path.write_text("start_utc,name\n2026-12-02T15:00:00Z,CPI\n", encoding="utf-8")
        d = evaluate(limits.with_changes(calendar_path=path), long())
        assert d.status == RiskStatus.REJECT and "header" in " ".join(d.reasons)

    def test_comments_and_the_header_are_skipped_and_an_offset_is_honoured(self, tmp_path):
        path = tmp_path / "c.csv"
        path.write_text("# c\n" + HEADER + "\n2026-12-02T09:30:00-05:00,Open,https://x,15,45\n", encoding="utf-8")
        (event,) = load_calendar(path)
        assert event.start_utc == datetime(2026, 12, 2, 14, 30, tzinfo=UTC)
        assert (event.minutes_before, event.minutes_after, event.source) == (15, 45, "https://x")

    def test_an_empty_file_has_no_events(self, tmp_path):
        path = tmp_path / "e.csv"
        path.write_text("# nothing\n", encoding="utf-8")
        assert load_calendar(path) == []


@pytest.mark.unit
class TestShippedCalendar:
    EVENTS = load_calendar(DEFAULT_LIMITS_PATH.with_name("high_impact_events.csv"))

    def _of(self, word):
        return [e for e in self.EVENTS if word in e.name]

    def test_it_holds_the_checked_dates(self):
        dates = lambda word: [e.start_utc.astimezone(ET).strftime("%Y-%m-%d") for e in self._of(word)]  # noqa: E731
        assert dates("FOMC") == ["2026-12-09", "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09",
                                 "2027-07-28", "2027-09-15", "2027-11-17"]
        assert dates("CPI") == ["2026-12-10", "2027-01-13", "2027-02-11", "2027-03-10", "2027-04-13",
                                "2027-05-12", "2027-06-10", "2027-07-14", "2027-08-11", "2027-09-14",
                                "2027-10-14", "2027-11-10", "2027-12-10"]
        assert dates("jobs") == ["2026-12-04", "2027-01-08", "2027-02-05", "2027-03-05", "2027-04-02",
                                 "2027-05-07", "2027-06-04", "2027-07-02", "2027-08-06", "2027-09-03",
                                 "2027-10-08", "2027-11-05", "2027-12-03"]
        assert len(self.EVENTS) == 34

    def test_the_october_2027_strategy_meeting_is_not_a_decision(self):
        assert not [e for e in self._of("FOMC") if e.start_utc.astimezone(ET).strftime("%Y-%m") == "2027-10"]

    def test_every_fomc_day_is_blocked_from_1330_to_1600_eastern(self):
        for e in self._of("FOMC"):
            start, end = (t.astimezone(ET) for t in e.window)
            assert (start.strftime("%H:%M"), end.strftime("%H:%M")) == ("13:30", "16:00"), e
            assert e.start_utc.astimezone(ET).strftime("%H:%M") == "14:00"

    def test_bls_releases_are_at_0830_eastern_with_thirty_minutes_either_side(self):
        for e in [*self._of("CPI"), *self._of("jobs")]:
            assert e.start_utc.astimezone(ET).strftime("%H:%M") == "08:30"
            assert (e.minutes_before, e.minutes_after) == (30, 30)

    def test_utc_follows_daylight_saving(self):
        utc_hours = {e.start_utc.astimezone(ET).utcoffset(): e.start_utc.hour for e in self._of("CPI")}
        assert utc_hours == {timedelta(hours=-5): 13, timedelta(hours=-4): 12}

    def test_every_row_cites_an_official_page_on_the_right_site(self):
        for e in self.EVENTS:
            assert e.source.startswith(("https://www.federalreserve.gov/", "https://www.bls.gov/")), e
            assert ("federalreserve.gov" in e.source) == ("FOMC" in e.name), e

    def test_the_file_says_the_2027_fomc_dates_are_tentative(self):
        text = DEFAULT_LIMITS_PATH.with_name("high_impact_events.csv").read_text(encoding="utf-8")
        assert "TENTATIVE" in text and "2027-10-26/27" in text and "America/New_York" in text

    def test_the_shipped_limits_use_it(self):
        assert load_limits(DEFAULT_LIMITS_PATH).calendar_path.name == "high_impact_events.csv"


@pytest.mark.unit
class TestKillSwitch:
    def test_the_flag_halts_everything(self, limits):
        d = evaluate(limits.with_changes(kill_switch=True), long())
        assert d.status == RiskStatus.REJECT and "kill switch" in d.reasons[0]

    def test_the_flag_halts_a_flat_proposal_too(self, limits):
        d = evaluate(limits.with_changes(kill_switch=True), TradeProposal(ticker="GLD", direction="flat"))
        assert d.status == RiskStatus.REJECT

    def test_the_file_halts_everything_and_removing_it_resumes(self, limits):
        set_kill_switch(limits, True)
        assert evaluate(limits, long()).status == RiskStatus.REJECT
        set_kill_switch(limits, False)
        assert evaluate(limits, long()).status == RiskStatus.APPROVE

    def test_nothing_else_is_computed_while_halted(self, limits):
        d = evaluate(limits.with_changes(kill_switch=True), long())
        assert d.units == 0 and set(d.checks) == {"kill_switch"}


@pytest.mark.unit
class TestProposalChecks:
    def test_a_flat_proposal_is_no_trade(self, limits):
        d = evaluate(limits, TradeProposal(ticker="GLD", direction="flat", rationale="trim only"))
        assert d.status == RiskStatus.NO_TRADE and d.units == 0

    def test_an_expired_proposal_is_rejected(self, limits):
        d = evaluate(limits, long(valid_until="2026-12-01"))
        assert d.status == RiskStatus.REJECT and "proposal_valid" in failed(d)

    def test_the_gate_does_not_trust_its_input(self, limits):
        # A proposal that skipped validation: a long with its stop above entry.
        d = evaluate(limits, long(stop_loss=101.0))
        assert d.status == RiskStatus.REJECT and "long needs" in " ".join(d.reasons)

    def test_a_missing_level_is_rejected(self, limits):
        assert evaluate(limits, long(take_profit=None)).status == RiskStatus.REJECT


@pytest.mark.unit
class TestDecisionLog:
    def test_every_decision_is_logged_with_its_reasons(self, limits):
        manager = RiskManager(limits, PaperLedger())
        manager.evaluate(long(), MARKET, NOW)
        manager.evaluate(long(stop_loss=99.9, take_profit=100.1), MARKET, NOW)
        manager.evaluate(TradeProposal(ticker="GLD", direction="flat"), MARKET, NOW)
        lines = [json.loads(line) for line in limits.decision_log_path.read_text().splitlines()]
        assert [r["status"] for r in lines] == ["approve", "reject", "no_trade"]
        assert lines[0]["units"] == 50 and lines[0]["reasons"] == ["all limits satisfied"]
        assert len(lines[1]["reasons"]) >= 2 and lines[1]["checks"]["min_stop_distance"].startswith("fail")
        assert all(r["ticker"] == "GLD" and r["evaluated_at"] for r in lines)

    def test_a_rejection_is_logged_when_the_gate_itself_fails(self, limits):
        manager = RiskManager(limits, PaperLedger())
        manager._evaluate = lambda *a, **k: 1 / 0
        d = manager.evaluate(long(), MARKET, NOW)
        assert d.status == RiskStatus.REJECT and "failing closed" in d.reasons[0]
        assert json.loads(limits.decision_log_path.read_text())["status"] == "reject"


@pytest.mark.unit
class TestLimitsFile:
    def test_the_shipped_file_has_the_documented_limits(self):
        lim = load_limits(DEFAULT_LIMITS_PATH)
        assert (lim.equity, lim.max_risk_pct, lim.min_stop_atr, lim.min_reward_risk) == (10_000.0, 1.0, 1.0, 1.5)
        assert (lim.daily_loss_pct, lim.weekly_loss_pct, lim.blackout_minutes) == (2.0, 5.0, 30)
        assert not lim.kill_switch
        assert {g.name for g in lim.groups} == {"gold_silver", "nasdaq_tech"}
        gold = next(g for g in lim.groups if g.name == "gold_silver")
        assert {"GLD", "SLV"} <= set(gold.members)
        nasdaq = next(g for g in lim.groups if g.name == "nasdaq_tech")
        assert {"QQQ", "NQ=F", "AAPL", "MSFT", "NVDA"} <= set(nasdaq.members)
        assert lim.calendar_path.exists()

    def test_a_copy_can_change_every_limit(self, tmp_path):
        path = tmp_path / "mine.toml"
        path.write_text('[account]\nequity = 25000\n[per_trade]\nmax_risk_pct = 0.5\n'
                        '[loss_caps]\ndaily_pct = 1\nweekly_pct = 3\n[kill_switch]\nengaged = true\n',
                        encoding="utf-8")
        lim = load_limits(path)
        assert (lim.equity, lim.max_risk_pct, lim.daily_loss_pct, lim.weekly_loss_pct) == (25_000, 0.5, 1, 3)
        assert lim.kill_switch and lim.min_stop_atr == 1.0          # unset keys keep the defaults

    @pytest.mark.parametrize("text", ["[per_trade]\nmax_risk_pct = -1\n", "[account]\nequity = 0\n",
                                      "[account]\nequity = 'lots'\n", "[account]\ntimezone = 'Mars/Base'\n",
                                      "this is not toml ["])
    def test_an_invalid_file_raises_rather_than_running_on_bad_limits(self, tmp_path, text):
        path = tmp_path / "bad.toml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            load_limits(path)

    def test_a_missing_file_raises(self, tmp_path):
        with pytest.raises(ValueError, match="not usable"):
            load_limits(tmp_path / "nope.toml")

    def test_the_environment_can_point_at_a_file(self, tmp_path, monkeypatch):
        path = tmp_path / "env.toml"
        path.write_text("[account]\nequity = 777\n", encoding="utf-8")
        monkeypatch.setenv("TRADINGAGENTS_RISK_LIMITS", str(path))
        assert load_limits().equity == 777


@pytest.mark.unit
class TestGraphNode:
    STATE = {"company_of_interest": "GLD", "trade_date": "2026-12-02"}

    def _node(self, limits, loader):
        return create_risk_manager_node(limits, market_loader=loader, now=lambda: NOW)

    def test_it_rules_on_the_proposal_in_state(self, limits):
        node = self._node(limits, lambda t, d: MARKET)
        out = node({**self.STATE, "trade_proposal": long().model_dump(mode="json")})
        assert out["risk_decision"]["status"] == "approve" and out["risk_decision"]["units"] == 50

    def test_it_rejects_the_runs_stop_too_close_to_entry(self, limits):
        proposal = short(entry=335.8, stop_loss=337.5, take_profit=313.96)
        node = self._node(limits, lambda t, d: MarketContext(7.709, 335.41))
        out = node({**self.STATE, "trade_proposal": proposal.model_dump(mode="json")})
        assert out["risk_decision"]["status"] == "reject"

    def test_a_flat_proposal_loads_no_market_data(self, limits):
        def boom(*a):
            raise AssertionError("market data was requested for a flat trade")
        out = self._node(limits, boom)({**self.STATE, "trade_proposal": {"ticker": "GLD", "direction": "flat"}})
        assert out["risk_decision"]["status"] == "no_trade"

    def test_an_empty_or_unreadable_proposal_is_flat(self, limits):
        node = self._node(limits, lambda t, d: MARKET)
        assert node({**self.STATE, "trade_proposal": {}})["risk_decision"]["status"] == "no_trade"
        assert node({**self.STATE, "trade_proposal": {"direction": "sideways"}})["risk_decision"]["status"] == "no_trade"

    def test_market_data_that_cannot_be_loaded_rejects_the_trade(self, limits):
        def broken(*a):
            raise RuntimeError("vendor down")
        out = self._node(limits, broken)({**self.STATE, "trade_proposal": long().model_dump(mode="json")})
        assert out["risk_decision"]["status"] == "reject" and "market_data" in out["risk_decision"]["checks"]

    def test_a_past_analysis_date_is_judged_after_that_days_close(self):
        assert decision_time("2026-12-02", now=lambda: NOW + timedelta(days=1)) == datetime(
            2026, 12, 2, 21, 0, tzinfo=UTC)
        assert decision_time("2026-12-02", now=lambda: NOW) == NOW


@pytest.mark.unit
class TestShorts:
    def test_shorts_are_allowed_by_default_for_paper(self):
        assert RiskLimits().allow_shorts is True
        assert load_limits(DEFAULT_LIMITS_PATH).allow_shorts is True

    def test_a_short_with_its_stop_above_entry_is_approved_under_the_same_rules(self, limits):
        d = evaluate(limits, short(ticker="XOM"))
        assert d.status == RiskStatus.APPROVE and d.units == 50 and d.checks["shorts_allowed"] == "pass"
        assert d.risk_amount == pytest.approx(100.0)               # 1% over a stop 2 above entry

    def test_a_short_is_sized_shrunk_and_capped_like_a_long(self, limits):
        assert evaluate(limits, short(ticker="XOM", risk_percent=3.0)).status == RiskStatus.SHRINK
        assert evaluate(limits, short(ticker="XOM", risk_percent=0.25)).units == 12
        # the gold group cap applies to a short GLD just as to a long
        book = PaperLedger()
        book.open_position("SLV", 3000.0)
        d = evaluate(limits, short(), ledger=book)
        assert d.status == RiskStatus.SHRINK and d.units == 20

    @pytest.mark.parametrize("kwargs, rule", [
        (dict(stop_loss=100.5, take_profit=96.0), "min_stop_distance"),      # stop only 0.5 ATR above entry
        (dict(stop_loss=102.0, take_profit=98.0), "min_reward_risk")])        # reward 1.0 times the risk
    def test_a_short_is_held_to_the_stop_and_reward_rules(self, limits, kwargs, rule):
        d = evaluate(limits, short(**kwargs))
        assert d.status == RiskStatus.REJECT and rule in failed(d)

    def test_a_short_with_its_stop_below_entry_is_rejected(self, limits):
        d = evaluate(limits, short(stop_loss=98.0, take_profit=96.0))
        assert d.status == RiskStatus.REJECT and "short needs" in " ".join(d.reasons)

    def test_with_the_flag_off_a_short_is_rejected_and_a_long_is_not(self, limits):
        off = limits.with_changes(allow_shorts=False)
        d = evaluate(off, short(ticker="XOM"))
        assert d.status == RiskStatus.REJECT and failed(d) == {"shorts_allowed"} and d.units == 0
        assert "allow_shorts = false" in d.reasons[0]
        assert evaluate(off, long(ticker="XOM")).status == RiskStatus.APPROVE

    def test_the_flag_comes_from_the_limits_file(self, tmp_path):
        path = tmp_path / "mine.toml"
        path.write_text("[per_trade]\nallow_shorts = false\n", encoding="utf-8")
        assert load_limits(path).allow_shorts is False


@pytest.mark.unit
class TestReasonsAreNotRoundedIntoAPass:
    def test_a_ratio_just_under_the_minimum_is_shown_to_three_places(self, limits):
        # The GLD run: entry 335.41, stop 343.12, target 323.85 is a ratio of 1.4994, which used to print as 1.50.
        d = evaluate(limits, short(ticker="XOM", entry=335.41, stop_loss=343.12, take_profit=323.85),
                     market=MarketContext(atr=7.709, last_price=335.41))
        assert d.status == RiskStatus.REJECT and failed(d) == {"min_reward_risk"}
        assert "reward-to-risk is 1.499; at least 1.5 required" in " ".join(d.reasons)
