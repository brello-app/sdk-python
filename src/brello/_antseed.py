"""Read Antseed seller pricing and estimate streamed request costs in USD."""

from dataclasses import dataclass
from math import isfinite
import re
from typing import Any

from ._telemetry import text

_USD_AMOUNT = re.compile(r"[0-9]{1,10}(\.[0-9]{1,12})?")
_RATE = re.compile(r"[0-9]+(\.[0-9]+)?")


def _rate(headers: Any, name: str) -> float | None:
    raw = headers.get(name, "").strip()
    if _RATE.fullmatch(raw):
        value = float(raw)
        if isfinite(value):
            return value
    return None


@dataclass(frozen=True)
class AntseedPricing:
    cost_usd: str | None
    free: bool
    input_rate: float | None
    output_rate: float | None
    cached_input_rate: float | None
    peer_id: str | None
    request_id: str | None

    @classmethod
    def from_headers(cls, headers: Any) -> "AntseedPricing":
        cost = headers.get("x-antseed-estimated-cost-usd", "").strip()
        return cls(
            cost_usd=cost if _USD_AMOUNT.fullmatch(cost) else None,
            free=headers.get("x-antseed-free-tier", "").strip().lower() == "covered",
            input_rate=_rate(headers, "x-antseed-input-usd-per-million"),
            output_rate=_rate(headers, "x-antseed-output-usd-per-million"),
            cached_input_rate=_rate(headers, "x-antseed-cached-input-usd-per-million"),
            peer_id=text(headers.get("x-antseed-peer-id"), 128),
            request_id=text(headers.get("x-antseed-request-id"), 256),
        )

    def estimate(self, usage: dict[str, Any] | None, streamed: bool) -> dict[str, str] | None:
        source = "antseed_stream" if streamed else "antseed_response"
        amount = self.cost_usd
        if amount is not None:
            source = "antseed_response"
        elif self.free:
            amount = "0"
        elif streamed and usage and self.input_rate is not None and self.output_rate is not None:
            input_tokens = usage["inputTokens"]
            cached = min(usage.get("cacheReadInputTokens", 0), input_tokens)
            cached_rate = self.cached_input_rate if self.cached_input_rate is not None else self.input_rate
            cost = ((input_tokens - cached) * self.input_rate + cached * cached_rate
                    + usage["outputTokens"] * self.output_rate) / 1_000_000
            if isfinite(cost) and cost < 10_000_000_000:
                amount = f"{cost:.12f}".rstrip("0").rstrip(".")
        if amount is None or not _USD_AMOUNT.fullmatch(amount):
            return None
        return {"currency": "USD", "amount": amount, "source": source}
