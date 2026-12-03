"""``tradingagents paper``: submit a run's trade, update the book, print the account."""

import json
from datetime import date

import pytest
from typer.testing import CliRunner

from cli import paper as paper_cli
from cli.main import app
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.paper import Bar, PaperExecutor
from tradingagents.risk import PaperLedger, RiskDecision, RiskStatus

runner = CliRunner()
TRADE = {"ticker": "GLD", "direction": "long", "entry": 100.0, "stop_loss": 95.0, "take_profit": 110.0,
         "risk_percent": 1.0, "rationale": "r", "valid_until": "2026-12-08"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    config = {**DEFAULT_CONFIG, "results_dir": str(tmp_path / "results"), "risk_dir": str(tmp_path / "risk"),
              "risk_limits_path": None}
    monkeypatch.setattr(paper_cli, "DEFAULT_CONFIG", config)
    bars = {"GLD": [Bar(date(2026, 12, 3), 101.0, 103.0, 99.0, 102.0),
                    Bar(date(2026, 12, 4), 104.0, 112.0, 103.0, 111.0)]}
    monkeypatch.setattr(paper_cli, "_executor", lambda limits, ledger, **kw: PaperExecutor(
        limits, ledger, bars=lambda t, a, u: [b for b in bars[t] if a < b.date <= u], **kw))
    return tmp_path


def write_log(tmp_path, status="approve", trade=TRADE):
    path = tmp_path / "results" / "GLD" / "TradingAgentsStrategy_logs" / "full_states_log_2026-12-02.json"
    path.parent.mkdir(parents=True)
    decision = RiskDecision(status=RiskStatus(status), ticker="GLD", direction=trade["direction"],
                            units=20.0 if status in ("approve", "shrink") else 0.0, risk_amount=100.0,
                            risk_pct=1.0, evaluated_at="2026-12-02T21:00:00+00:00")
    path.write_text(json.dumps({"company_of_interest": "GLD", "trade_proposal": trade,
                                "risk_decision": decision.to_dict()}))
    return path


@pytest.mark.unit
def test_submit_update_and_account_follow_a_trade_to_its_close(env):
    write_log(env)
    out = runner.invoke(app, ["paper", "submit", "GLD", "--date", "2026-12-02"])
    assert out.exit_code == 0 and "Queued O0001" in out.output

    out = runner.invoke(app, ["paper", "update", "--as-of", "2026-12-04"])
    assert out.exit_code == 0 and "filled ['P0002']" in out.output and "closed ['P0002']" in out.output

    out = runner.invoke(app, ["paper", "account"])
    assert out.exit_code == 0
    for needle in ("PAPER ACCOUNT", "10,200.00", "CLOSED TRADES (1)", "take_profit", "+200.00", "R +2.00",
                   "AGENT TRACK RECORD", "Portfolio Manager (trade)", "right 1 (100%)"):
        assert needle in out.output


@pytest.mark.unit
def test_a_rejected_run_cannot_be_submitted(env):
    write_log(env, status="reject")
    out = runner.invoke(app, ["paper", "submit", "GLD", "--date", "2026-12-02"])
    assert out.exit_code == 1 and "only approved or shrunk" in out.output
    assert not PaperLedger.load(paper_cli._limits().ledger_path).orders


@pytest.mark.unit
def test_a_run_is_not_submitted_twice(env):
    write_log(env)
    assert runner.invoke(app, ["paper", "submit", "GLD", "--date", "2026-12-02"]).exit_code == 0
    again = runner.invoke(app, ["paper", "submit", "GLD", "--date", "2026-12-02"])
    assert again.exit_code == 1 and "already submitted" in again.output


@pytest.mark.unit
def test_a_missing_run_is_a_clear_error(env):
    out = runner.invoke(app, ["paper", "submit", "GLD", "--date", "2026-12-02"])
    assert out.exit_code == 1 and "No usable run" in out.output


@pytest.mark.unit
def test_the_account_of_an_empty_book(env):
    out = runner.invoke(app, ["paper", "account"])
    assert out.exit_code == 0 and "10,000.00" in out.output and "OPEN POSITIONS (0)" in out.output
