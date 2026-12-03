"""The fill and exit rules: one daily bar at a time, always the pessimistic reading."""

from datetime import date

import pytest

from tradingagents.paper.rules import STOP, STOP_GAP, TAKE_PROFIT, Bar, exit_check, limit_fill, market_fill


def bar(o, h, l, c):  # noqa: E741
    return Bar(date(2026, 12, 3), o, h, l, c)


@pytest.mark.unit
class TestMarketFill:
    def test_a_long_fills_above_the_open_by_the_slippage(self):
        assert market_fill("long", bar(100, 101, 99, 100), 2.0) == pytest.approx(100.02)

    def test_a_short_fills_below_the_open_by_the_slippage(self):
        assert market_fill("short", bar(100, 101, 99, 100), 2.0) == pytest.approx(99.98)

    def test_no_slippage_fills_at_the_open(self):
        assert market_fill("long", bar(100, 101, 99, 100), 0.0) == 100


@pytest.mark.unit
class TestLimitFill:
    def test_a_long_fills_at_the_limit_when_the_low_trades_through(self):
        assert limit_fill("long", 100.0, bar(101, 102, 99.5, 101)) == 100.0

    def test_a_long_touching_the_limit_is_not_through_it(self):
        assert limit_fill("long", 100.0, bar(101, 102, 100.0, 101)) is None

    def test_a_long_that_never_gets_down_to_the_limit_does_not_fill(self):
        assert limit_fill("long", 100.0, bar(103, 105, 101, 104)) is None

    def test_a_long_opening_below_the_limit_fills_at_the_better_open(self):
        assert limit_fill("long", 100.0, bar(99.0, 101, 98.5, 100)) == 99.0

    def test_a_short_fills_at_the_limit_when_the_high_trades_through(self):
        assert limit_fill("short", 100.0, bar(99, 100.5, 98, 99)) == 100.0

    def test_a_short_touching_the_limit_is_not_through_it(self):
        assert limit_fill("short", 100.0, bar(99, 100.0, 98, 99)) is None

    def test_a_short_opening_above_the_limit_fills_at_the_better_open(self):
        assert limit_fill("short", 100.0, bar(101.0, 102, 100.5, 101)) == 101.0

    def test_a_short_that_never_gets_up_to_the_limit_does_not_fill(self):
        assert limit_fill("short", 100.0, bar(97, 99, 96, 98)) is None


@pytest.mark.unit
class TestLongExits:
    STOP, TARGET = 95.0, 110.0

    def check(self, b, **kw):
        return exit_check("long", self.STOP, self.TARGET, b, **kw)

    def test_a_stop_hit_closes_at_the_stop(self):
        assert self.check(bar(100, 101, 94, 96)) == (95.0, STOP)

    def test_a_low_exactly_at_the_stop_is_a_hit(self):
        assert self.check(bar(100, 101, 95.0, 96)) == (95.0, STOP)

    def test_a_gap_down_through_the_stop_closes_at_the_open(self):
        assert self.check(bar(92, 94, 90, 93)) == (92, STOP_GAP)

    def test_an_open_exactly_at_the_stop_closes_at_the_stop(self):
        assert self.check(bar(95.0, 96, 94, 95)) == (95.0, STOP)

    def test_a_take_profit_hit_closes_at_the_target(self):
        assert self.check(bar(100, 111, 99, 108)) == (110.0, TAKE_PROFIT)

    def test_a_gap_up_through_the_target_still_closes_at_the_target(self):
        assert self.check(bar(115, 118, 114, 116)) == (110.0, TAKE_PROFIT)

    def test_a_quiet_bar_closes_nothing(self):
        assert self.check(bar(100, 105, 97, 102)) is None

    def test_both_levels_in_one_bar_stop_first(self):
        assert self.check(bar(100, 112, 93, 100)) == (95.0, STOP)

    def test_a_gap_through_the_stop_beats_a_target_in_the_same_bar(self):
        assert self.check(bar(92, 112, 90, 100)) == (92, STOP_GAP)

    def test_the_target_can_be_left_out_of_the_check(self):
        assert self.check(bar(100, 112, 99, 105), check_target=False) is None
        assert self.check(bar(100, 112, 93, 105), check_target=False) == (95.0, STOP)


@pytest.mark.unit
class TestShortExits:
    STOP, TARGET = 105.0, 90.0

    def check(self, b, **kw):
        return exit_check("short", self.STOP, self.TARGET, b, **kw)

    def test_a_stop_hit_closes_at_the_stop(self):
        assert self.check(bar(100, 106, 99, 104)) == (105.0, STOP)

    def test_a_gap_up_through_the_stop_closes_at_the_open(self):
        assert self.check(bar(108, 110, 107, 109)) == (108, STOP_GAP)

    def test_a_take_profit_hit_closes_at_the_target(self):
        assert self.check(bar(100, 101, 89, 92)) == (90.0, TAKE_PROFIT)

    def test_a_gap_down_through_the_target_still_closes_at_the_target(self):
        assert self.check(bar(85, 88, 84, 86)) == (90.0, TAKE_PROFIT)

    def test_both_levels_in_one_bar_stop_first(self):
        assert self.check(bar(100, 106, 88, 100)) == (105.0, STOP)

    def test_a_quiet_bar_closes_nothing(self):
        assert self.check(bar(100, 103, 95, 99)) is None
