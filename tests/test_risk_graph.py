"""The risk manager inside the whole graph: after the Portfolio Manager, with no model calls of its own."""

import json

import pytest

from tests.test_graph_end_to_end import (  # noqa: F401  (offline is a fixture)
    STRUCTURED,
    TRADE_DATE,
    ScriptedModel,
    _graph,
    offline,
)
from tradingagents.agents import schemas

GOOD_TRADE = schemas.TradeProposal(
    ticker="WRONG", direction="long", entry=100.5, stop_loss=98.0, take_profit=105.0,
    risk_percent=2.0, rationale="trend", valid_until="2026-01-11")


def _decisions(tmp_path):
    return [json.loads(line) for line in (tmp_path / "risk" / "decisions.jsonl").read_text().splitlines()]


@pytest.mark.unit
def test_the_risk_manager_runs_after_the_portfolio_manager(tmp_path, monkeypatch, offline):
    graph = _graph(tmp_path, monkeypatch, ScriptedModel(structured=True), risk_dir=str(tmp_path / "risk"))
    nodes = graph.graph.get_graph()
    edges = {(e.source, e.target) for e in nodes.edges}
    assert ("Portfolio Manager", "Risk Manager") in edges and ("Risk Manager", "__end__") in edges


@pytest.mark.unit
def test_a_flat_decision_is_no_trade_and_is_logged(tmp_path, monkeypatch, offline):
    graph = _graph(tmp_path, monkeypatch, ScriptedModel(structured=True), risk_dir=str(tmp_path / "risk"))
    state, _ = graph.propagate("NVDA", TRADE_DATE)
    assert state["trade_proposal"]["direction"] == "flat"
    assert state["risk_decision"]["status"] == "no_trade"
    assert [d["status"] for d in _decisions(tmp_path)] == ["no_trade"]


@pytest.mark.unit
def test_a_good_trade_is_sized_by_code_not_by_the_model(tmp_path, monkeypatch, offline):
    monkeypatch.setitem(STRUCTURED, schemas.PortfolioDecision, schemas.PortfolioDecision(
        rating=schemas.PortfolioRating.OVERWEIGHT, executive_summary="s", investment_thesis="t",
        trade=GOOD_TRADE))
    model = ScriptedModel(structured=True)
    graph = _graph(tmp_path, monkeypatch, model, risk_dir=str(tmp_path / "risk"))
    state, signal = graph.propagate("NVDA", TRADE_DATE)

    assert signal == "Overweight"
    assert state["trade_proposal"]["ticker"] == "NVDA"          # the run's ticker, not the model's
    assert state["trade_notes"] == []
    decision = state["risk_decision"]
    # The model asked to risk 2%; the code risks 1%: 100 over a 2.5 stop distance is 40 units.
    assert decision["status"] == "shrink" and decision["units"] == 40
    assert decision["risk_pct"] == pytest.approx(1.0)
    assert "**Trade Proposal**" in state["final_trade_decision"]


@pytest.mark.unit
def test_a_stop_too_close_is_rejected_in_the_run(tmp_path, monkeypatch, offline):
    tight = GOOD_TRADE.model_copy(update={"stop_loss": 100.0 - 0.1, "entry": 100.5, "take_profit": 101.0})
    monkeypatch.setitem(STRUCTURED, schemas.PortfolioDecision, schemas.PortfolioDecision(
        rating=schemas.PortfolioRating.OVERWEIGHT, executive_summary="s", investment_thesis="t", trade=tight))
    graph = _graph(tmp_path, monkeypatch, ScriptedModel(structured=True), risk_dir=str(tmp_path / "risk"))
    state, _ = graph.propagate("NVDA", TRADE_DATE)
    assert state["risk_decision"]["status"] == "reject"
    assert "min_stop_distance" in state["risk_decision"]["checks"]


@pytest.mark.unit
def test_the_risk_manager_makes_no_model_calls(tmp_path, monkeypatch, offline):
    with_trade = ScriptedModel(structured=True)
    _graph(tmp_path / "a", monkeypatch, with_trade, risk_dir=str(tmp_path / "ra")).propagate("NVDA", TRADE_DATE)
    monkeypatch.setitem(STRUCTURED, schemas.PortfolioDecision, schemas.PortfolioDecision(
        rating=schemas.PortfolioRating.OVERWEIGHT, executive_summary="s", investment_thesis="t",
        trade=GOOD_TRADE))
    traded = ScriptedModel(structured=True)
    _graph(tmp_path / "b", monkeypatch, traded, risk_dir=str(tmp_path / "rb")).propagate("NVDA", TRADE_DATE)
    assert len(traded.calls) == len(with_trade.calls)


@pytest.mark.unit
def test_the_kill_switch_halts_a_run(tmp_path, monkeypatch, offline):
    from tradingagents.risk import load_limits, set_kill_switch
    monkeypatch.setitem(STRUCTURED, schemas.PortfolioDecision, schemas.PortfolioDecision(
        rating=schemas.PortfolioRating.OVERWEIGHT, executive_summary="s", investment_thesis="t",
        trade=GOOD_TRADE))
    set_kill_switch(load_limits(risk_dir=tmp_path / "risk"), True)
    graph = _graph(tmp_path, monkeypatch, ScriptedModel(structured=True), risk_dir=str(tmp_path / "risk"))
    state, _ = graph.propagate("NVDA", TRADE_DATE)
    assert state["risk_decision"]["status"] == "reject" and "kill switch" in state["risk_decision"]["reasons"][0]
