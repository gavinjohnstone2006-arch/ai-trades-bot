"""AI sell agent for ai-trades-bot.

Decides whether to hold, partially sell, or fully sell an open position. Combines
deterministic exit rules (stop-loss, take-profit, trailing stop, time stop, RSI
overbought, momentum reversal) with an optional Claude-powered judgment call when
ANTHROPIC_API_KEY is set.

Run a demo:
    python -m agents.sell_agent
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Iterable, Literal, Sequence


Action = Literal["hold", "partial_sell", "sell"]


@dataclass
class SellConfig:
    stop_loss_pct: float = 0.02            # exit if drawdown >= 2%
    take_profit_pct: float = 0.05          # exit if gain >= 5%
    trailing_stop_pct: float = 0.015       # giveback from peak
    max_holding_minutes: int = 60 * 24     # 1 day
    rsi_overbought: float = 75.0
    momentum_reversal_pct: float = 0.008   # last-bar reversal vs prior trend
    partial_take_pct: float = 0.03         # scale out 50% at +3%
    partial_size: float = 0.5
    use_llm: bool = True                   # set False to force rules-only
    llm_model: str = "claude-opus-4-7"


@dataclass
class Position:
    symbol: str
    qty: float
    entry_price: float
    entry_time: datetime
    side: Literal["long", "short"] = "long"
    peak_price: float | None = None        # high-water mark for trailing stop
    partial_taken: bool = False


@dataclass
class MarketSnapshot:
    symbol: str
    price: float
    recent_closes: Sequence[float]         # most recent last; >= 15 points for RSI
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class SellDecision:
    action: Action
    size_fraction: float                   # of current position qty
    reason: str
    pnl_pct: float
    signals: dict
    source: Literal["rules", "llm"] = "rules"

    def as_dict(self) -> dict:
        d = asdict(self)
        return d


def _rsi(closes: Sequence[float], period: int = 14) -> float | None:
    if len(closes) < period + 1:
        return None
    gains = 0.0
    losses = 0.0
    for i in range(-period, 0):
        change = closes[i] - closes[i - 1]
        if change >= 0:
            gains += change
        else:
            losses -= change
    if losses == 0:
        return 100.0
    rs = (gains / period) / (losses / period)
    return 100.0 - (100.0 / (1.0 + rs))


def _pnl_pct(pos: Position, price: float) -> float:
    if pos.entry_price <= 0:
        return 0.0
    raw = (price - pos.entry_price) / pos.entry_price
    return raw if pos.side == "long" else -raw


def _holding_minutes(pos: Position, now: datetime) -> float:
    delta = now - pos.entry_time
    return delta.total_seconds() / 60.0


class SellAgent:
    def __init__(self, config: SellConfig | None = None):
        self.config = config or SellConfig()

    def decide(self, position: Position, market: MarketSnapshot) -> SellDecision:
        signals = self._compute_signals(position, market)
        rule_decision = self._apply_rules(position, market, signals)

        if rule_decision.action == "sell":
            return rule_decision

        if self.config.use_llm and os.environ.get("ANTHROPIC_API_KEY"):
            llm_decision = self._llm_judgment(position, market, signals, rule_decision)
            if llm_decision is not None:
                return llm_decision

        return rule_decision

    def update_peak(self, position: Position, price: float) -> None:
        if position.peak_price is None:
            position.peak_price = price
            return
        if position.side == "long":
            position.peak_price = max(position.peak_price, price)
        else:
            position.peak_price = min(position.peak_price, price)

    def _compute_signals(self, pos: Position, mkt: MarketSnapshot) -> dict:
        closes = list(mkt.recent_closes) or [mkt.price]
        rsi = _rsi(closes)
        last_change = (closes[-1] - closes[-2]) / closes[-2] if len(closes) >= 2 else 0.0
        prior_trend = (closes[-2] - closes[-5]) / closes[-5] if len(closes) >= 5 else 0.0
        reversal = prior_trend > 0 and last_change < -self.config.momentum_reversal_pct
        return {
            "rsi": rsi,
            "last_change_pct": last_change,
            "prior_trend_pct": prior_trend,
            "momentum_reversal": reversal,
            "peak_price": pos.peak_price,
        }

    def _apply_rules(
        self, pos: Position, mkt: MarketSnapshot, signals: dict
    ) -> SellDecision:
        cfg = self.config
        self.update_peak(pos, mkt.price)
        pnl = _pnl_pct(pos, mkt.price)
        held = _holding_minutes(pos, mkt.timestamp)

        if pnl <= -cfg.stop_loss_pct:
            return SellDecision("sell", 1.0, "stop_loss_hit", pnl, signals)

        if pnl >= cfg.take_profit_pct:
            return SellDecision("sell", 1.0, "take_profit_hit", pnl, signals)

        if pos.peak_price and pos.peak_price > 0:
            giveback = (pos.peak_price - mkt.price) / pos.peak_price
            if pos.side == "short":
                giveback = (mkt.price - pos.peak_price) / pos.peak_price
            if pnl > 0 and giveback >= cfg.trailing_stop_pct:
                return SellDecision(
                    "sell", 1.0, "trailing_stop_hit", pnl,
                    {**signals, "giveback_pct": giveback},
                )

        if held >= cfg.max_holding_minutes:
            return SellDecision("sell", 1.0, "time_stop_hit", pnl, signals)

        rsi = signals.get("rsi")
        if pos.side == "long" and rsi is not None and rsi >= cfg.rsi_overbought and pnl > 0:
            return SellDecision("sell", 1.0, "rsi_overbought", pnl, signals)

        if signals.get("momentum_reversal") and pnl > 0:
            return SellDecision("sell", 1.0, "momentum_reversal", pnl, signals)

        if not pos.partial_taken and pnl >= cfg.partial_take_pct:
            return SellDecision(
                "partial_sell", cfg.partial_size, "scale_out_at_target", pnl, signals,
            )

        return SellDecision("hold", 0.0, "no_exit_trigger", pnl, signals)

    def _llm_judgment(
        self,
        pos: Position,
        mkt: MarketSnapshot,
        signals: dict,
        baseline: SellDecision,
    ) -> SellDecision | None:
        try:
            import anthropic
        except ImportError:
            return None

        client = anthropic.Anthropic()
        prompt = self._build_llm_prompt(pos, mkt, signals, baseline)
        try:
            resp = client.messages.create(
                model=self.config.llm_model,
                max_tokens=400,
                system=(
                    "You are a disciplined risk manager for an intraday trading bot. "
                    "You decide whether to hold, scale out 50%, or fully exit an open "
                    "position. Reply ONLY with JSON: "
                    '{"action":"hold|partial_sell|sell","size_fraction":0..1,"reason":"..."}'
                ),
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            return SellDecision(
                baseline.action, baseline.size_fraction,
                f"llm_error:{type(exc).__name__}", baseline.pnl_pct, signals, "rules",
            )

        text = "".join(block.text for block in resp.content if getattr(block, "text", None))
        try:
            data = json.loads(text.strip().strip("`"))
            action = data["action"]
            if action not in ("hold", "partial_sell", "sell"):
                raise ValueError("bad action")
            size = float(data.get("size_fraction", 1.0 if action == "sell" else 0.0))
            size = max(0.0, min(1.0, size))
            reason = str(data.get("reason", "llm_decision"))[:200]
            return SellDecision(action, size, reason, baseline.pnl_pct, signals, "llm")
        except (json.JSONDecodeError, KeyError, ValueError):
            return None

    def _build_llm_prompt(
        self, pos: Position, mkt: MarketSnapshot, signals: dict, baseline: SellDecision
    ) -> str:
        return (
            f"Symbol: {pos.symbol} ({pos.side})\n"
            f"Entry: {pos.entry_price:.4f} at {pos.entry_time.isoformat()}\n"
            f"Current price: {mkt.price:.4f}\n"
            f"Unrealized P&L: {baseline.pnl_pct * 100:.2f}%\n"
            f"Held minutes: {_holding_minutes(pos, mkt.timestamp):.1f}\n"
            f"Peak price: {pos.peak_price}\n"
            f"Recent closes (oldest→newest): {list(mkt.recent_closes)[-15:]}\n"
            f"Signals: {signals}\n"
            f"Rule-based suggestion: {baseline.action} ({baseline.reason})\n\n"
            "Decide whether to override or confirm. Respond with JSON only."
        )

    def evaluate_portfolio(
        self, positions: Iterable[Position], snapshots: dict[str, MarketSnapshot]
    ) -> list[tuple[Position, SellDecision]]:
        out = []
        for p in positions:
            snap = snapshots.get(p.symbol)
            if snap is None:
                continue
            out.append((p, self.decide(p, snap)))
        return out


def _demo() -> None:
    now = datetime.now(timezone.utc)
    pos = Position(
        symbol="AAPL",
        qty=100,
        entry_price=190.0,
        entry_time=now.replace(minute=max(0, now.minute - 30)),
        peak_price=195.5,
    )
    snap = MarketSnapshot(
        symbol="AAPL",
        price=193.2,
        recent_closes=[188, 189, 190, 191, 192, 193, 194, 195, 195.5,
                       195.2, 194.9, 194.1, 193.8, 193.5, 193.2],
        timestamp=now,
    )
    agent = SellAgent(SellConfig(use_llm=False))
    decision = agent.decide(pos, snap)
    print(json.dumps(decision.as_dict(), default=str, indent=2))


if __name__ == "__main__":
    _demo()
