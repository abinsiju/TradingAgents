"""The plain-code risk manager: the gate between a TradeProposal and any execution.

No model is involved. Given a validated proposal, the market's ATR and last price, the paper ledger and the
limits file, it approves, shrinks or rejects, and writes every decision with its reasons to a JSON-lines log.
It fails closed: missing market data, an unreadable ledger or an unreadable news calendar reject the trade.

It does not place orders and it does not change the ledger: P&L and positions are recorded by whatever
executes the paper trades.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from zoneinfo import ZoneInfo

from tradingagents.agents.schemas import TradeDirection, TradeProposal
from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.risk.limits import RiskLimits
from tradingagents.trade import trade_problems

logger = logging.getLogger(__name__)


class RiskStatus(StrEnum):
    APPROVE = "approve"      # taken as proposed, sized by the risk limit
    SHRINK = "shrink"        # taken, but smaller than proposed
    REJECT = "reject"        # not taken; reasons say why
    NO_TRADE = "no_trade"    # the proposal was flat: nothing to approve


@dataclass(frozen=True)
class MarketContext:
    """What the plain-code checks need to know about the market."""

    atr: float | None
    last_price: float | None


@dataclass
class RiskDecision:
    status: RiskStatus
    ticker: str
    direction: str
    units: float = 0.0
    entry: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    risk_amount: float = 0.0
    risk_pct: float = 0.0
    notional: float = 0.0
    equity: float = 0.0
    reasons: list[str] = field(default_factory=list)
    adjustments: list[str] = field(default_factory=list)
    checks: dict[str, str] = field(default_factory=dict)
    evaluated_at: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status.value
        return data


# ---------------------------------------------------------------------------
# The paper ledger: realized P&L and open positions, as recorded by the executor.
# ---------------------------------------------------------------------------


class PaperLedger:
    """The paper account's book: pending orders, open positions, closed trades and realized P&L.

    ``positions`` and ``orders`` are lists of dicts. The risk manager reads only ``ticker`` and ``notional``
    from them; the paper executor keeps the rest. A ledger file written before the executor existed
    (only ``realized`` and ``positions``) still loads.
    """

    def __init__(self, path: Path | None = None):
        self.path = Path(path).expanduser() if path else None
        self.realized: list[dict] = []
        self.positions: list[dict] = []     # open
        self.orders: list[dict] = []        # waiting for a fill
        self.closed: list[dict] = []        # finished trades
        self.expired: list[dict] = []       # limit orders that never filled
        self.track_record: list[dict] = []  # one row per agent call, settled when its trade closes
        self.seq = 0

    @classmethod
    def load(cls, path: Path | None) -> PaperLedger:
        ledger = cls(path)
        if ledger.path is None or not ledger.path.exists():
            return ledger
        try:
            data = json.loads(ledger.path.read_text(encoding="utf-8"))
            ledger.realized = [{**e, "time": str(e["time"]), "pnl": float(e["pnl"]), "ticker": str(e.get("ticker", ""))}
                               for e in data.get("realized", [])]
            for key in ("positions", "orders"):
                rows = [dict(p) for p in data.get(key, [])]
                for row in rows:
                    str(row["ticker"])
                    row["notional"] = float(row["notional"])
                setattr(ledger, key, rows)
            ledger.closed = [dict(t) for t in data.get("closed", [])]
            ledger.expired = [dict(t) for t in data.get("expired", [])]
            ledger.track_record = [dict(t) for t in data.get("track_record", [])]
            ledger.seq = int(data.get("seq", 0))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"paper ledger {ledger.path} is not usable: {exc}") from exc
        return ledger

    def next_id(self, prefix: str) -> str:
        self.seq += 1
        return f"{prefix}{self.seq:04d}"

    def record_pnl(self, when: datetime, pnl: float, ticker: str = "", position_id: str = "") -> None:
        row = {"time": _aware(when).isoformat(), "pnl": float(pnl), "ticker": ticker}
        if position_id:
            row["position_id"] = position_id
        self.realized.append(row)

    def open_position(self, ticker: str, notional: float) -> None:
        self.positions.append({"ticker": ticker, "notional": float(notional)})

    def close_position(self, ticker: str) -> None:
        symbol = normalize_symbol(ticker)
        self.positions = [p for p in self.positions if normalize_symbol(p["ticker"]) != symbol]

    def exposures(self) -> list[dict]:
        """What counts against the group caps: open positions and orders still waiting to fill."""
        return [*self.positions, *self.orders]

    def save(self) -> None:
        if self.path is None:
            raise ValueError("this ledger has no path to save to")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".ledger-")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"realized": self.realized, "positions": self.positions, "orders": self.orders,
                       "closed": self.closed, "expired": self.expired, "track_record": self.track_record,
                       "seq": self.seq}, handle, indent=1)
        os.replace(tmp, self.path)

    def total_pnl(self) -> float:
        return sum(e["pnl"] for e in self.realized)

    def pnl_since(self, tz: ZoneInfo, now: datetime, period: str) -> float:
        local_now = _aware(now).astimezone(tz)
        total = 0.0
        for entry in self.realized:
            when = _aware(datetime.fromisoformat(entry["time"])).astimezone(tz)
            same = (when.date() == local_now.date() if period == "day"
                    else when.isocalendar()[:2] == local_now.isocalendar()[:2])
            if same:
                total += entry["pnl"]
        return total


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


# ---------------------------------------------------------------------------
# The news calendar
# ---------------------------------------------------------------------------

CALENDAR_TZ = ZoneInfo("America/New_York")
CALENDAR_COLUMNS = ("datetime_et", "name", "source", "minutes_before", "minutes_after")


@dataclass(frozen=True)
class CalendarEvent:
    """A high-impact event and the window around it in which no new trade may start."""

    start_utc: datetime
    name: str
    source: str
    minutes_before: int
    minutes_after: int

    @property
    def window(self) -> tuple[datetime, datetime]:
        return (self.start_utc - timedelta(minutes=self.minutes_before),
                self.start_utc + timedelta(minutes=self.minutes_after))


def _minutes(cell: str, default: int, line: str) -> int:
    if not cell.strip():
        return default
    value = int(cell.strip())
    if value < 0:
        raise ValueError(f"negative blackout minutes in {line!r}")
    return value


def load_calendar(path: Path | None, default_minutes: int = 30) -> list[CalendarEvent]:
    """High-impact events from the calendar CSV. A missing or malformed file raises.

    Times are America/New_York wall-clock times and are converted to UTC here, so daylight saving is
    handled by the time zone database and not by whoever wrote the file. An offset written into a time is
    honoured. Blank before/after cells use ``default_minutes``.
    """
    if path is None:
        raise ValueError("no news calendar is configured")
    events = []
    with open(path, encoding="utf-8", newline="") as handle:
        rows = csv.reader(line for line in handle if line.strip() and not line.lstrip().startswith("#"))
        header = next(rows, None)
        if header is None:
            return events
        if tuple(c.strip() for c in header[:3]) != CALENDAR_COLUMNS[:3]:
            raise ValueError(f"calendar header must start with {', '.join(CALENDAR_COLUMNS[:3])}; got {header}")
        for row in rows:
            line = ",".join(row)
            local = datetime.fromisoformat(row[0].strip().replace(" ", "T"))
            if local.tzinfo is None:
                aware = local.replace(tzinfo=CALENDAR_TZ)
                if aware.astimezone(UTC).astimezone(CALENDAR_TZ).replace(tzinfo=None) != local:
                    raise ValueError(f"{row[0]!r} does not exist in America/New_York (clocks skip it)")
            else:
                aware = local
            cells = [*row, "", "", "", "", ""]
            events.append(CalendarEvent(
                start_utc=aware.astimezone(UTC), name=cells[1].strip() or "event", source=cells[2].strip(),
                minutes_before=_minutes(cells[3], default_minutes, line),
                minutes_after=_minutes(cells[4], default_minutes, line)))
    return events


# ---------------------------------------------------------------------------
# The manager
# ---------------------------------------------------------------------------


def _positive(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


class RiskManager:
    def __init__(self, limits: RiskLimits, ledger: PaperLedger | None = None, log: bool = True):
        self.limits = limits
        self._ledger = ledger
        self._log = log

    # -- public ---------------------------------------------------------

    def evaluate(self, proposal: TradeProposal, market: MarketContext | None, now: datetime) -> RiskDecision:
        """Approve, shrink or reject ``proposal``. Never raises; any failure is a rejection."""
        now = _aware(now)
        try:
            decision = self._evaluate(proposal, market or MarketContext(None, None), now)
        except Exception as exc:  # the gate must close, not crash the run
            logger.exception("risk evaluation failed for %s", proposal.ticker)
            decision = RiskDecision(
                status=RiskStatus.REJECT, ticker=proposal.ticker, direction=proposal.direction.value,
                reasons=[f"risk evaluation failed ({type(exc).__name__}: {exc}); failing closed"],
                evaluated_at=now.isoformat())
        self._record(decision)
        return decision

    # -- the rules ------------------------------------------------------

    def _evaluate(self, p: TradeProposal, market: MarketContext, now: datetime) -> RiskDecision:
        lim = self.limits
        tz = ZoneInfo(lim.timezone)
        decision = RiskDecision(
            status=RiskStatus.REJECT, ticker=p.ticker, direction=p.direction.value, entry=p.entry,
            stop_loss=p.stop_loss, take_profit=p.take_profit, evaluated_at=now.isoformat())
        reasons, checks = decision.reasons, decision.checks

        def check(name: str, ok: bool, reason: str = "") -> bool:
            checks[name] = "pass" if ok else f"fail: {reason}"
            if not ok:
                reasons.append(reason)
            return ok

        # Kill switch: halts everything, flat or not.
        engaged = lim.kill_switch or lim.kill_switch_path.exists()
        if not check("kill_switch", not engaged, "kill switch is engaged; all trading is halted"):
            return decision

        if p.direction == TradeDirection.FLAT:
            decision.status = RiskStatus.NO_TRADE
            decision.reasons.append("flat proposal: nothing to approve")
            return decision

        # Shorts follow the same rules as longs (stop above entry, same sizing and caps); this flag only
        # decides whether they are taken at all.
        if not check("shorts_allowed", lim.allow_shorts or p.direction != TradeDirection.SHORT,
                     "shorts are disabled in the risk limits (allow_shorts = false)"):
            return decision

        ledger = self._ledger if self._ledger is not None else PaperLedger.load(lim.ledger_path)
        equity = lim.equity + ledger.total_pnl()
        decision.equity = equity
        if not check("equity", equity > 0, f"account equity is {equity:.2f}; nothing may be risked"):
            return decision

        # The proposal is re-checked here: this gate does not trust its input.
        problems = trade_problems(p, now.astimezone(tz).date().isoformat())
        check("proposal_valid", not problems, "invalid proposal: " + "; ".join(problems))
        if problems:
            return decision

        # Loss caps: realized only, until the period rolls over.
        for period, label, pct in (("day", "daily", lim.daily_loss_pct), ("week", "weekly", lim.weekly_loss_pct)):
            pnl = ledger.pnl_since(tz, now, period)
            start_equity = equity - pnl
            limit = start_equity * pct / 100
            check(f"{label}_loss_cap", not pnl <= -limit + 1e-9,
                  f"{label} loss cap hit: realized {pnl:.2f} against a {pct:g}% cap ({limit:.2f}); "
                  f"new trades are halted until the next {period}")

        # News blackout. A calendar that cannot be read closes the gate.
        try:
            events = load_calendar(lim.calendar_path, lim.blackout_minutes)
        except (OSError, ValueError, IndexError) as exc:
            check("news_blackout", False, f"news calendar unreadable ({exc}); failing closed")
        else:
            near = [e for e in events if e.window[0] <= now <= e.window[1]]
            check("news_blackout", not near,
                  "inside the blackout window of high-impact news: "
                  + ", ".join(f"{e.name} at {e.start_utc.astimezone(tz):%Y-%m-%d %H:%M %Z} "
                              f"(window {e.window[0].astimezone(tz):%H:%M} to {e.window[1].astimezone(tz):%H:%M})"
                              for e in near))

        # Market-dependent rules need an ATR and a last price.
        atr, last = market.atr, market.last_price
        if not check("market_data", _positive(atr) and _positive(last),
                     f"no usable ATR or last price (atr={atr}, last={last}); failing closed"):
            return decision

        distance = abs(p.entry - p.stop_loss)
        reward = abs(p.take_profit - p.entry)
        check("min_stop_distance", distance >= lim.min_stop_atr * atr - 1e-9,
              f"stop is {distance / atr:.3f} ATR from entry (distance {distance:.4g}, ATR {atr:.4g}); "
              f"at least {lim.min_stop_atr:g} ATR required")
        check("min_reward_risk", reward / distance >= lim.min_reward_risk - 1e-9,
              f"reward-to-risk is {reward / distance:.3f}; at least {lim.min_reward_risk:g} required")
        away = abs(p.entry - last) / atr
        check("entry_near_price", away <= lim.max_entry_distance_atr + 1e-9,
              f"entry {p.entry} is {away:.2f} ATR from the last price {last}; "
              f"no more than {lim.max_entry_distance_atr:g} allowed")

        if any(v.startswith("fail") for v in checks.values()):
            return decision

        # Sizing: risk the lesser of what was asked and the cap, over the entry-to-stop distance.
        requested = float(p.risk_percent)
        used = min(requested, lim.max_risk_pct)
        if used < requested:
            decision.adjustments.append(
                f"risk reduced from {requested:g}% to the {lim.max_risk_pct:g}% per-trade cap")
        units = (used / 100 * equity) / distance
        units = units if lim.fractional_units else math.floor(units + 1e-9)
        requested_units = units

        max_notional = equity * lim.max_position_notional_pct / 100
        if units * p.entry > max_notional:
            units = self._floor(max_notional / p.entry)
            decision.adjustments.append(
                f"position capped at {lim.max_position_notional_pct:g}% of equity ({max_notional:.2f})")

        symbol = normalize_symbol(p.ticker)
        for group in lim.groups:
            members = {normalize_symbol(m) for m in group.members}
            if symbol not in members:
                continue
            existing = sum(pos["notional"] for pos in ledger.exposures() if normalize_symbol(pos["ticker"]) in members)
            room = equity * group.max_exposure_pct / 100 - existing
            if room < p.entry:
                check(f"group_{group.name}", False,
                      f"group {group.name} is full: {existing:.2f} open against a "
                      f"{group.max_exposure_pct:g}% cap ({equity * group.max_exposure_pct / 100:.2f})")
                return decision
            if units * p.entry > room:
                units = self._floor(room / p.entry)
                decision.adjustments.append(
                    f"size reduced to fit the {group.name} group cap of {group.max_exposure_pct:g}% "
                    f"({existing:.2f} already open)")
            checks[f"group_{group.name}"] = "pass"

        if not check("size", units >= (1 if not lim.fractional_units else 1e-9),
                     f"position size is below one unit at {used:g}% risk and a stop {distance:.4g} away"):
            return decision

        decision.units = units
        decision.notional = units * p.entry
        decision.risk_amount = units * distance
        decision.risk_pct = decision.risk_amount / equity * 100
        shrunk = used < requested or units < requested_units
        decision.status = RiskStatus.SHRINK if shrunk else RiskStatus.APPROVE
        if decision.status == RiskStatus.APPROVE:
            decision.reasons.append("all limits satisfied")
        else:
            decision.reasons.extend(decision.adjustments)
        return decision

    def _floor(self, units: float) -> float:
        return units if self.limits.fractional_units else math.floor(units + 1e-9)

    # -- the log --------------------------------------------------------

    def _record(self, decision: RiskDecision) -> None:
        if not self._log:
            return
        try:
            path = self.limits.decision_log_path
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(decision.to_dict(), ensure_ascii=False) + "\n")
        except OSError as exc:  # a full disk must not turn a rejection into an approval
            logger.error("could not write the risk decision log: %s", exc)
        logger.info("risk decision for %s: %s (%s)", decision.ticker, decision.status.value,
                    "; ".join(decision.reasons))


def set_kill_switch(limits: RiskLimits, engaged: bool) -> None:
    """Create or remove the KILL_SWITCH file that halts all trading."""
    path = limits.kill_switch_path
    if engaged:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("engaged\n", encoding="utf-8")
    else:
        path.unlink(missing_ok=True)
