"""Reddit is off by default, and the Market Analyst reads a short price table; indicators are untouched."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

import tradingagents.dataflows.vendors.yahoo.market as yfin
from tradingagents.agents.analysts import sentiment_analyst
from tradingagents.agents.schemas import SentimentBand, SentimentReport
from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG


@pytest.mark.unit
def test_the_defaults_turn_reddit_off_and_cap_the_table_at_thirty_rows():
    assert DEFAULT_CONFIG["reddit_enabled"] is False and DEFAULT_CONFIG["price_table_max_rows"] == 30


# --- Reddit ---------------------------------------------------------------------------------------------

def _run_node(monkeypatch, reddit_enabled, ticker="GLD", asset_type="stock"):
    fetched = []
    monkeypatch.setattr(sentiment_analyst, "get_config", lambda: {"reddit_enabled": reddit_enabled})
    monkeypatch.setattr(sentiment_analyst, "get_news", SimpleNamespace(func=lambda *a: "news"))
    monkeypatch.setattr(sentiment_analyst, "fetch_stocktwits_messages", lambda *a, **k: "st")
    monkeypatch.setattr(sentiment_analyst, "fetch_reddit_posts", lambda *a, **k: fetched.append(1) or "reddit-posts")
    monkeypatch.setattr(sentiment_analyst, "jev_screen", lambda *a, **k: None)
    captured = {}
    structured = MagicMock()
    structured.invoke.side_effect = lambda msgs: captured.__setitem__("text", " ".join(str(m.content) for m in msgs)) or \
        SentimentReport(overall_band=SentimentBand.NEUTRAL, overall_score=5.0, confidence="low", narrative="n")
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    sentiment_analyst.create_sentiment_analyst(llm)(
        {"company_of_interest": ticker, "trade_date": "2026-12-02", "asset_type": asset_type, "messages": []})
    return fetched, captured["text"]


@pytest.mark.unit
class TestRedditOff:
    def test_it_is_never_fetched_when_disabled(self, monkeypatch):
        fetched, _ = _run_node(monkeypatch, reddit_enabled=False)
        assert fetched == []

    def test_the_prompt_leaves_it_out_and_says_it_is_not_used(self, monkeypatch):
        _, text = _run_node(monkeypatch, reddit_enabled=False)
        assert "start_of_reddit" not in text and "reddit-posts" not in text and "r/wallstreetbets" not in text
        assert "two complementary data sources" in text
        assert "Reddit is not used in this run" in text and "rests on news and StockTwits only" in text
        assert "subreddit" not in text.lower().replace("reddit is not used", "")

    def test_enabled_it_is_fetched_and_in_the_prompt_as_before(self, monkeypatch):
        fetched, text = _run_node(monkeypatch, reddit_enabled=True)
        assert fetched == [1] and "start_of_reddit" in text and "reddit-posts" in text
        assert "three complementary data sources" in text and "Read Reddit posts for substance" in text
        assert "silent on a given subreddit" in text

    def test_the_crypto_subreddits_still_work_when_enabled(self, monkeypatch):
        _, text = _run_node(monkeypatch, reddit_enabled=True, ticker="BTC-USD", asset_type="crypto")
        assert "r/CryptoCurrency" in text


# --- the price table ------------------------------------------------------------------------------------

def _history(rows, extras=None):
    idx = pd.bdate_range("2026-06-01", periods=rows, name="Date")
    frame = pd.DataFrame({"Open": 100.0 + pd.Series(range(rows)).values, "High": 101.0 + pd.Series(range(rows)).values,
                          "Low": 99.0 + pd.Series(range(rows)).values, "Close": 100.5 + pd.Series(range(rows)).values,
                          "Volume": 1_000_000, "Dividends": 0.0, "Stock Splits": 0.0, "Capital Gains": 0.0},
                         index=idx)
    for col, (row, value) in (extras or {}).items():
        frame.iloc[row, frame.columns.get_loc(col)] = value
    return frame


def _table(monkeypatch, rows=129, extras=None, **config):
    frame = _history(rows, extras)
    monkeypatch.setattr(yfin.yf, "Ticker", lambda s: SimpleNamespace(history=lambda start, end: frame.copy()))
    monkeypatch.setattr(yfin, "_assert_ohlcv_not_stale", lambda *a, **k: None)
    set_config({**DEFAULT_CONFIG, **config})
    return yfin.get_YFin_data_online("GLD", "2026-06-01", frame.index[-1].strftime("%Y-%m-%d"))


def _data_rows(table):
    return [line for line in table.splitlines() if line[:2] == "20"]


@pytest.mark.unit
class TestPriceTable:
    def test_only_the_last_thirty_rows_are_shown_by_default(self, monkeypatch):
        table = _table(monkeypatch)
        rows = _data_rows(table)
        assert len(rows) == 30 and rows[-1].startswith(_history(129).index[-1].strftime("%Y-%m-%d"))
        assert rows[0].startswith(_history(129).index[-30].strftime("%Y-%m-%d"))

    def test_the_header_gives_the_full_count_and_says_indicators_use_the_full_history(self, monkeypatch):
        table = _table(monkeypatch)
        assert "# Total records: 129 (showing the last 30; the indicators are computed from the full history" in table

    def test_a_short_range_is_shown_whole_with_no_note(self, monkeypatch):
        table = _table(monkeypatch, rows=20)
        assert len(_data_rows(table)) == 20 and "showing the last" not in table

    def test_the_limit_comes_from_config_and_zero_means_every_row(self, monkeypatch):
        assert len(_data_rows(_table(monkeypatch, price_table_max_rows=10))) == 10
        assert len(_data_rows(_table(monkeypatch, price_table_max_rows=0))) == 129

    def test_all_zero_action_columns_are_dropped(self, monkeypatch):
        header = next(line for line in _table(monkeypatch).splitlines() if line.startswith("Date"))
        assert header == "Date,Open,High,Low,Close,Volume"

    def test_a_dividend_in_the_range_keeps_its_column(self, monkeypatch):
        table = _table(monkeypatch, extras={"Dividends": (120, 1.25)})
        header = next(line for line in table.splitlines() if line.startswith("Date"))
        assert "Dividends" in header and "Stock Splits" not in header and "Capital Gains" not in header

    def test_the_table_is_much_smaller(self, monkeypatch):
        full = _table(monkeypatch, price_table_max_rows=0, extras={"Dividends": (0, 0.0)})
        short = _table(monkeypatch)
        assert len(short) < len(full) / 3

    def test_prices_are_unchanged_in_the_rows_that_are_shown(self, monkeypatch):
        shown = _data_rows(_table(monkeypatch))
        everything = {r.split(",")[0]: r.split(",")[1:5] for r in _data_rows(_table(monkeypatch, price_table_max_rows=0))}
        for row in shown:
            day, *prices = row.split(",")
            assert prices[:4] == everything[day]


@pytest.mark.unit
def test_indicators_are_calculated_the_same_whatever_the_table_limit(monkeypatch):
    """The indicators read the full history through load_ohlcv; only the model's table is trimmed."""
    frame = _history(260).reset_index(names="Date")
    monkeypatch.setattr(yfin, "load_ohlcv", lambda *a, **k: frame.copy())
    results = {}
    for limit in (30, 0, 5):
        set_config({**DEFAULT_CONFIG, "price_table_max_rows": limit})
        results[limit] = {ind: yfin.get_stock_stats_indicators_window("GLD", ind, "2026-12-02", 10)
                          for ind in ("rsi", "macd", "close_200_sma", "atr", "boll_ub")}
    assert results[30] == results[0] == results[5]
    assert all(results[30].values())
