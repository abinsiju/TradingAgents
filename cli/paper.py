"""``tradingagents paper``: submit a run's approved trade, update open positions, print the account.

Simulated and internal: nothing here talks to a broker.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import typer

from cli.display import console
from tradingagents.agents.schemas import TradeProposal
from tradingagents.dataflows.symbols import safe_ticker_component
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.paper import PaperExecutor, extract_agent_calls, render, render_track_record, settle_on_close
from tradingagents.risk import PaperLedger, load_limits

paper_app = typer.Typer(help="Paper trading: simulated fills and exits, no broker.", no_args_is_help=True)


def _limits(config=None):
    config = config or DEFAULT_CONFIG
    return load_limits(config.get("risk_limits_path"), risk_dir=config.get("risk_dir"))


def state_log_path(config: dict, ticker: str, trade_date: str) -> Path:
    directory = Path(config["results_dir"]) / safe_ticker_component(ticker) / "TradingAgentsStrategy_logs"
    return directory / f"full_states_log_{trade_date}.json"


def _executor(limits, ledger, **kwargs) -> PaperExecutor:
    return PaperExecutor(limits, ledger, **kwargs)


@paper_app.command("submit")
def submit(
    ticker: str = typer.Argument(..., help="The ticker of a finished run, e.g. GLD"),
    date_: str = typer.Option(..., "--date", help="That run's analysis date, YYYY-MM-DD"),
    order_type: str = typer.Option("limit", "--order-type", help="limit: fill only if price trades through the entry; market: fill at the next open"),
):
    """Queue a finished run's approved or shrunk trade as a paper order."""
    limits = _limits()
    path = state_log_path(DEFAULT_CONFIG, ticker, date_)
    try:
        log = json.loads(path.read_text(encoding="utf-8"))
        decision, proposal = log["risk_decision"], TradeProposal.model_validate(log["trade_proposal"])
    except (OSError, KeyError, ValueError) as exc:
        console.print(f"[red]No usable run at {path}: {exc}[/red]")
        raise typer.Exit(code=1) from None
    ledger = PaperLedger.load(limits.ledger_path)
    try:
        order = _executor(limits, ledger).submit(
            proposal, decision, run_id=f"{log['company_of_interest']}:{date_}", trade_date=date_,
            order_type=order_type, agent_calls=extract_agent_calls(log), links={"state_log": str(path), "risk_decision_log": str(limits.decision_log_path)})
    except ValueError as exc:
        console.print(f"[yellow]Not submitted: {exc}[/yellow]")
        raise typer.Exit(code=1) from None
    ledger.save()
    console.print(f"Queued {order['id']}: {order['direction']} {order['units']:g} {order['ticker']} "
                  f"{order['order_type']} @ {order['entry']}, stop {order['stop_loss']}, "
                  f"target {order['take_profit']}, valid until {order['valid_until']}")


@paper_app.command("update")
def update(as_of: str = typer.Option(None, "--as-of", help="Process bars up to this date, YYYY-MM-DD (default: the last completed session)")):
    """Fill pending orders and move every open position over the new bars."""
    limits = _limits()
    ledger = PaperLedger.load(limits.ledger_path)
    report = _executor(limits, ledger, on_close=settle_on_close).update(date.fromisoformat(as_of) if as_of else None)
    ledger.save()
    console.print(f"filled {report.filled or 'none'}, closed {report.closed or 'none'}, expired {report.expired or 'none'}")
    console.print(f"open {report.open or 'none'}, pending {report.pending or 'none'}")
    if report.no_data:
        console.print(f"[yellow]no price data for: {', '.join(report.no_data)}[/yellow]")


@paper_app.command("account")
def account():
    """Print the paper account: equity, open positions, closed trades and P&L."""
    limits = _limits()
    ledger = PaperLedger.load(limits.ledger_path)
    console.print(render(ledger, limits), markup=False, highlight=False)
    record = render_track_record(ledger)
    if record:
        console.print("\n" + record, markup=False, highlight=False)
