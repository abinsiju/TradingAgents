"""The paper executor: approved proposals become simulated positions, and bars move them.

Simulated and internal: there is no broker connection. Orders and positions live in the paper ledger the risk
manager reads, so realized P&L feeds the daily and weekly loss caps and open exposure feeds the group caps.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from tradingagents.agents.schemas import TradeDirection, TradeProposal
from tradingagents.paper import rules
from tradingagents.paper.bars import BarProvider, yahoo_bars
from tradingagents.risk.limits import RiskLimits
from tradingagents.risk.manager import PaperLedger, RiskDecision, RiskStatus

logger = logging.getLogger(__name__)

ORDER_TYPES = ("market", "limit")


@dataclass
class UpdateReport:
    filled: list[str] = field(default_factory=list)
    expired: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)
    open: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    no_data: list[str] = field(default_factory=list)


# A US session's bar is final only after the 16:00 New York close; the extra half hour lets vendors settle it.
SESSION_FINAL = time(16, 30)


def completed_through(now: datetime) -> date:
    """The last date whose daily bar is final at ``now``: today after 16:30 New York time, else yesterday.

    Vendors serve today's bar all day with the live price in it, so an update that took "today" would fill
    and stop trades on a half-finished bar.
    """
    local = now.astimezone(ZoneInfo("America/New_York"))
    return local.date() if local.time() >= SESSION_FINAL else local.date() - timedelta(days=1)


def bar_close_time(day: date) -> datetime:
    """When a daily bar's P&L is booked: after the US close, so the New York date is the bar's date."""
    return datetime.combine(day, time(21, 0), tzinfo=UTC)


def _decision_dict(decision) -> dict:
    return decision.to_dict() if isinstance(decision, RiskDecision) else dict(decision)


class PaperExecutor:
    def __init__(
        self,
        limits: RiskLimits,
        ledger: PaperLedger,
        bars: BarProvider = yahoo_bars,
        on_close: Callable[[PaperLedger, dict], None] | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.now = now
        self.limits = limits
        self.ledger = ledger
        self.bars = bars
        self.on_close = on_close

    # -- submitting -----------------------------------------------------

    def submit(
        self,
        proposal: TradeProposal,
        decision,
        *,
        run_id: str,
        trade_date: str,
        order_type: str = "limit",
        links: dict | None = None,
        agent_calls: list[dict] | None = None,
    ) -> dict:
        """Queue an approved or shrunk proposal as a paper order. Anything else raises."""
        info = _decision_dict(decision)
        if info["status"] not in (RiskStatus.APPROVE.value, RiskStatus.SHRINK.value) or not info.get("units"):
            raise ValueError(f"only approved or shrunk proposals can be submitted, got {info['status']}")
        if proposal.direction == TradeDirection.FLAT:
            raise ValueError("a flat proposal has nothing to execute")
        if proposal.direction == TradeDirection.SHORT and not self.limits.allow_shorts:
            raise ValueError("shorts are disabled in the risk limits (allow_shorts = false)")
        if order_type not in ORDER_TYPES:
            raise ValueError(f"order_type must be one of {ORDER_TYPES}, got {order_type!r}")
        if self.limits.kill_switch or self.limits.kill_switch_path.exists():
            raise ValueError("the kill switch is engaged; no new orders")
        taken = [row for row in (*self.ledger.orders, *self.ledger.positions, *self.ledger.closed,
                                 *self.ledger.expired) if row.get("run_id") == run_id]
        if taken:
            raise ValueError(f"run {run_id} was already submitted as {taken[0].get('id')}")

        units = float(info["units"])
        order = {
            "id": self.ledger.next_id("O"), "run_id": run_id, "ticker": proposal.ticker,
            "direction": proposal.direction.value, "order_type": order_type, "entry": proposal.entry,
            "stop_loss": proposal.stop_loss, "take_profit": proposal.take_profit, "units": units,
            "notional": units * proposal.entry, "created_at": datetime.now(UTC).isoformat(),
            "after_date": trade_date, "valid_until": proposal.valid_until,
            "risk_decision": {k: info.get(k) for k in ("status", "units", "risk_amount", "risk_pct", "evaluated_at",
                                                       "reasons", "adjustments")},
            "links": links or {}, "agent_calls": agent_calls or [],
        }
        self.ledger.orders.append(order)
        return order

    # -- updating -------------------------------------------------------

    def update(self, as_of: date | None = None) -> UpdateReport:
        """Walk every pending order and open position over the bars up to ``as_of``. Idempotent.

        By default ``as_of`` is the last completed session (see ``completed_through``), so a session still
        trading is never treated as a finished bar. A date you pass is used as given.
        """
        as_of = as_of or completed_through(self.now())
        report = UpdateReport()
        tickers = sorted({row["ticker"] for row in (*self.ledger.orders, *self.ledger.positions)})
        cache: dict[str, list[rules.Bar]] = {}
        for ticker in tickers:
            try:
                oldest = min([row.get("after_date") or row.get("last_bar") or "0001-01-01"
                              for row in (*self.ledger.orders, *self.ledger.positions) if row["ticker"] == ticker])
                cache[ticker] = self.bars(ticker, date.fromisoformat(oldest), as_of)
            except Exception as exc:  # no data for one ticker must not stop the rest
                logger.warning("paper executor has no bars for %s: %s", ticker, exc)
                report.no_data.append(ticker)

        for order in list(self.ledger.orders):
            if order["ticker"] in cache:
                self._work_order(order, cache[order["ticker"]], as_of, report)
        for position in list(self.ledger.positions):
            if position["ticker"] in cache and position.get("id"):
                self._work_position(position, cache[position["ticker"]], report)
        report.open = [p["id"] for p in self.ledger.positions if p.get("id")]
        report.pending = [o["id"] for o in self.ledger.orders]
        return report

    def _work_order(self, order: dict, bars: list[rules.Bar], as_of: date, report: UpdateReport) -> None:
        after = date.fromisoformat(order["after_date"])
        until = date.fromisoformat(order["valid_until"])
        usable = [b for b in bars if b.date > after]
        direction = order["direction"]

        if order["order_type"] == "market":
            if not usable:
                return
            bar = usable[0]
            price = rules.market_fill(direction, bar, self.limits.slippage_bps)
            if (price >= order["take_profit"]) if direction == "long" else (price <= order["take_profit"]):
                # Opened past its own target: the setup is gone, so the order is cancelled, not filled.
                self.ledger.orders.remove(order)
                self.ledger.expired.append({**order, "expired_on": bar.date.isoformat(),
                                            "reason": f"the next open {bar.open} was already past the target"})
                report.expired.append(order["id"])
                return
            self._fill(order, bar, price, usable, check_target_on_fill_bar=True, report=report)
            return

        window = [b for b in usable if b.date <= until]
        for bar in window:
            price = rules.limit_fill(direction, order["entry"], bar)
            if price is not None:
                self._fill(order, bar, price, usable, check_target_on_fill_bar=False, report=report)
                return
        if (window and window[-1].date >= until) or as_of > until:
            self.ledger.orders.remove(order)
            self.ledger.expired.append({**order, "expired_on": min(as_of, until).isoformat(),
                                        "reason": f"the limit {order['entry']} was not traded through by {order['valid_until']}"})
            report.expired.append(order["id"])

    def _fill(self, order, bar, price, bars, check_target_on_fill_bar, report) -> None:
        units = order["units"]
        commission = self._commission(price, units)
        position = {
            "id": self.ledger.next_id("P"), "order_id": order["id"], "run_id": order["run_id"],
            "ticker": order["ticker"], "direction": order["direction"], "order_type": order["order_type"],
            "units": units, "entry": price, "planned_entry": order["entry"], "stop_loss": order["stop_loss"],
            "take_profit": order["take_profit"], "notional": units * price,
            "opened_at": bar.date.isoformat(), "entry_commission": commission,
            "initial_risk": units * abs(order["entry"] - order["stop_loss"]),
            "risk_decision": order["risk_decision"], "links": order["links"],
            "agent_calls": order.get("agent_calls", []), "last_bar": bar.date.isoformat(),
            "mark": bar.close, "mark_date": bar.date.isoformat(),
        }
        self.ledger.orders.remove(order)
        self.ledger.positions.append(position)
        report.filled.append(position["id"])

        # The fill bar itself can already stop the trade out (and, for a market entry, reach the target).
        hit = rules.exit_check(position["direction"], position["stop_loss"], position["take_profit"], bar,
                               check_target=check_target_on_fill_bar)
        if hit:
            self._close(position, bar, *hit, report)
            return
        self._work_position(position, [b for b in bars if b.date > bar.date], report)

    def _work_position(self, position: dict, bars: list[rules.Bar], report: UpdateReport) -> None:
        last = date.fromisoformat(position["last_bar"])
        for bar in bars:
            if bar.date <= last:
                continue
            position["last_bar"] = bar.date.isoformat()
            hit = rules.exit_check(position["direction"], position["stop_loss"], position["take_profit"], bar)
            if hit:
                self._close(position, bar, *hit, report)
                return
            position["mark"], position["mark_date"] = bar.close, bar.date.isoformat()

    def _commission(self, price: float, units: float) -> float:
        lim = self.limits
        return lim.commission_per_order + lim.commission_per_unit * units + lim.commission_pct / 100 * price * units

    def _close(self, position: dict, bar: rules.Bar, price: float, reason: str, report: UpdateReport) -> None:
        sign = 1 if position["direction"] == "long" else -1
        units = position["units"]
        gross = sign * (price - position["entry"]) * units
        commission = position["entry_commission"] + self._commission(price, units)
        net = gross - commission
        risk = position["initial_risk"]
        move = "up" if price > position["entry"] else "down" if price < position["entry"] else "flat"
        trade = {
            **{k: v for k, v in position.items() if k not in ("mark", "mark_date", "last_bar")},
            "exit": price, "closed_at": bar.date.isoformat(), "exit_reason": reason,
            "gross_pnl": gross, "commission": commission, "pnl": net,
            "r_multiple": net / risk if risk else 0.0, "gross_r": gross / risk if risk else 0.0, "move": move,
        }
        self.ledger.positions.remove(position)
        self.ledger.closed.append(trade)
        self.ledger.record_pnl(bar_close_time(bar.date), net, position["ticker"], position["id"])
        report.closed.append(position["id"])
        if self.on_close:
            self.on_close(self.ledger, trade)
