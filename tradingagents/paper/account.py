"""The paper account as a report: equity, open positions, closed trades and P&L."""

from __future__ import annotations

from tradingagents.risk.limits import RiskLimits
from tradingagents.risk.manager import PaperLedger


def unrealized(position: dict) -> float:
    """Open P&L marked to the last close the executor saw; zero before any mark."""
    mark = position.get("mark")
    if mark is None:
        return 0.0
    sign = 1 if position["direction"] == "long" else -1
    return sign * (mark - position["entry"]) * position["units"]


def summarize(ledger: PaperLedger, limits: RiskLimits) -> dict:
    """The account's numbers. Equity is realized (what the risk manager sizes from); marked adds open P&L."""
    realized = ledger.total_pnl()
    open_pnl = sum(unrealized(p) for p in ledger.positions if p.get("id"))
    closed = ledger.closed
    wins = [t for t in closed if t["pnl"] > 0]
    return {
        "starting_equity": limits.equity,
        "realized_pnl": realized,
        "unrealized_pnl": open_pnl,
        "equity": limits.equity + realized,
        "marked_equity": limits.equity + realized + open_pnl,
        "open": len([p for p in ledger.positions if p.get("id")]),
        "pending": len(ledger.orders),
        "closed": len(closed),
        "expired": len(ledger.expired),
        "win_rate": len(wins) / len(closed) if closed else None,
        "average_r": sum(t["r_multiple"] for t in closed) / len(closed) if closed else None,
    }


def render(ledger: PaperLedger, limits: RiskLimits) -> str:
    s = summarize(ledger, limits)
    lines = [
        "PAPER ACCOUNT (simulated, no broker)",
        f"  Starting equity   {s['starting_equity']:>12,.2f}",
        f"  Realized P&L      {s['realized_pnl']:>+12,.2f}",
        f"  Equity            {s['equity']:>12,.2f}   (what the risk manager sizes from)",
        f"  Unrealized P&L    {s['unrealized_pnl']:>+12,.2f}   (marked to the last close)",
        f"  Marked equity     {s['marked_equity']:>12,.2f}",
        "",
        f"OPEN POSITIONS ({s['open']})",
    ]
    for p in ledger.positions:
        if not p.get("id"):
            continue
        lines.append(
            f"  {p['id']} {p['ticker']:<6} {p['direction']:<5} {p['units']:g} @ {p['entry']:.2f}  "
            f"stop {p['stop_loss']:.2f}  target {p['take_profit']:.2f}  opened {p['opened_at']}  "
            f"mark {p.get('mark', float('nan')):.2f} ({p.get('mark_date', 'n/a')})  P&L {unrealized(p):+,.2f}")
    if not s["open"]:
        lines.append("  none")
    lines += ["", f"PENDING ORDERS ({s['pending']})"]
    for o in ledger.orders:
        lines.append(f"  {o['id']} {o['ticker']:<6} {o['direction']:<5} {o['order_type']} {o['units']:g} @ {o['entry']:.2f}  "
                     f"stop {o['stop_loss']:.2f}  target {o['take_profit']:.2f}  valid until {o['valid_until']}")
    if not s["pending"]:
        lines.append("  none")
    lines += ["", f"CLOSED TRADES ({s['closed']})" + (f"   win rate {s['win_rate']:.0%}, average R {s['average_r']:+.2f}"
                                                         if s["closed"] else "")]
    for t in ledger.closed:
        lines.append(f"  {t['id']} {t['ticker']:<6} {t['direction']:<5} {t['units']:g}  {t['entry']:.2f} -> {t['exit']:.2f} "
                     f"({t['exit_reason']})  {t['opened_at']} to {t['closed_at']}  P&L {t['pnl']:+,.2f}  R {t['r_multiple']:+.2f}")
    if not s["closed"]:
        lines.append("  none")
    if s["expired"]:
        lines += ["", f"EXPIRED OR CANCELLED ORDERS ({s['expired']})"]
        lines += [f"  {o['id']} {o['ticker']}: {o['reason']}" for o in ledger.expired]
    return "\n".join(lines)
