"""The risk limits, read from one TOML file."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

DEFAULT_LIMITS_PATH = Path(__file__).with_name("risk_limits.toml")


@dataclass(frozen=True)
class Group:
    name: str
    max_exposure_pct: float
    members: tuple[str, ...]


@dataclass(frozen=True)
class RiskLimits:
    equity: float = 10_000.0
    timezone: str = "America/New_York"
    fractional_units: bool = False
    max_risk_pct: float = 1.0
    min_stop_atr: float = 1.0
    min_reward_risk: float = 1.5
    max_entry_distance_atr: float = 2.0
    max_position_notional_pct: float = 100.0
    allow_shorts: bool = True
    slippage_bps: float = 2.0
    commission_per_order: float = 1.0
    commission_per_unit: float = 0.0
    commission_pct: float = 0.0
    daily_loss_pct: float = 2.0
    weekly_loss_pct: float = 5.0
    blackout_minutes: int = 30
    calendar_path: Path | None = None
    kill_switch: bool = False
    groups: tuple[Group, ...] = field(default_factory=tuple)
    # Where the ledger, decision log and kill-switch file live.
    risk_dir: Path = Path("~/.tradingagents/risk")

    def with_changes(self, **changes) -> RiskLimits:
        return replace(self, **changes)

    @property
    def ledger_path(self) -> Path:
        return Path(self.risk_dir).expanduser() / "ledger.json"

    @property
    def decision_log_path(self) -> Path:
        return Path(self.risk_dir).expanduser() / "decisions.jsonl"

    @property
    def kill_switch_path(self) -> Path:
        return Path(self.risk_dir).expanduser() / "KILL_SWITCH"


def _positive(name: str, value, allow_zero: bool = False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"risk limit {name} must be a number, got {value!r}")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"risk limit {name} must be {'non-negative' if allow_zero else 'positive'}, got {value}")
    return value


def load_limits(path: str | Path | None = None, risk_dir: str | Path | None = None) -> RiskLimits:
    """The limits in ``path`` (default: the packaged file, or TRADINGAGENTS_RISK_LIMITS).

    An unreadable or invalid file raises: a risk manager must not run on limits nobody read.
    """
    chosen = path or os.environ.get("TRADINGAGENTS_RISK_LIMITS") or DEFAULT_LIMITS_PATH
    chosen = Path(chosen).expanduser()
    try:
        data = tomllib.loads(chosen.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"risk limits file {chosen} is not usable: {exc}") from exc

    account, trade = data.get("account", {}), data.get("per_trade", {})
    caps, news, kill = data.get("loss_caps", {}), data.get("news", {}), data.get("kill_switch", {})
    execution = data.get("execution", {})
    defaults = RiskLimits()

    calendar = news.get("calendar_file")
    calendar_path = (chosen.parent / calendar) if calendar else None
    groups = tuple(
        Group(name=name, max_exposure_pct=_positive(f"groups.{name}.max_exposure_pct",
                                                    spec.get("max_exposure_pct")),
              members=tuple(str(m) for m in spec.get("members", ())))
        for name, spec in data.get("groups", {}).items()
    )
    limits = RiskLimits(
        equity=_positive("account.equity", account.get("equity", defaults.equity)),
        timezone=str(account.get("timezone", defaults.timezone)),
        fractional_units=bool(account.get("fractional_units", defaults.fractional_units)),
        max_risk_pct=_positive("per_trade.max_risk_pct", trade.get("max_risk_pct", defaults.max_risk_pct)),
        min_stop_atr=_positive("per_trade.min_stop_atr", trade.get("min_stop_atr", defaults.min_stop_atr)),
        min_reward_risk=_positive("per_trade.min_reward_risk",
                                  trade.get("min_reward_risk", defaults.min_reward_risk)),
        max_entry_distance_atr=_positive("per_trade.max_entry_distance_atr",
                                         trade.get("max_entry_distance_atr", defaults.max_entry_distance_atr)),
        max_position_notional_pct=_positive("per_trade.max_position_notional_pct",
                                            trade.get("max_position_notional_pct",
                                                      defaults.max_position_notional_pct)),
        allow_shorts=bool(trade.get("allow_shorts", defaults.allow_shorts)),
        slippage_bps=_positive("execution.slippage_bps", execution.get("slippage_bps", defaults.slippage_bps),
                               allow_zero=True),
        commission_per_order=_positive("execution.commission_per_order",
                                       execution.get("commission_per_order", defaults.commission_per_order),
                                       allow_zero=True),
        commission_per_unit=_positive("execution.commission_per_unit",
                                      execution.get("commission_per_unit", defaults.commission_per_unit),
                                      allow_zero=True),
        commission_pct=_positive("execution.commission_pct",
                                 execution.get("commission_pct", defaults.commission_pct), allow_zero=True),
        daily_loss_pct=_positive("loss_caps.daily_pct", caps.get("daily_pct", defaults.daily_loss_pct)),
        weekly_loss_pct=_positive("loss_caps.weekly_pct", caps.get("weekly_pct", defaults.weekly_loss_pct)),
        blackout_minutes=int(_positive("news.blackout_minutes",
                                       news.get("blackout_minutes", defaults.blackout_minutes),
                                       allow_zero=True)),
        calendar_path=calendar_path,
        kill_switch=bool(kill.get("engaged", False)),
        groups=groups,
        risk_dir=Path(risk_dir) if risk_dir else defaults.risk_dir,
    )
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(limits.timezone)
    except Exception as exc:
        raise ValueError(f"risk limit account.timezone {limits.timezone!r} is not a time zone") from exc
    return limits
