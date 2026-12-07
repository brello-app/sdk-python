"""Observe the OpenRouter chat response fields shared by its client SDKs."""

from sys import float_info
from typing import Any, Literal

from ._google import GoogleProvider
from ._observation import Observation, Record
from ._telemetry import count, field, text

WrapProvider = GoogleProvider | Literal["openrouter", "antseed"]


class OpenRouterObservation(Observation):
    request_id_header = "x-request-id"

    def __init__(self, model: str | None, context: dict[str, Any], record: Record) -> None:
        self._routed_provider: str | None = None
        self._reported_cost: int | float | None = None

        super().__init__("chat", model, context, record, provider="openrouter")

    def _provider_metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {}
        if self._routed_provider is not None:
            metadata["routedProvider"] = self._routed_provider
        if self._reported_cost is not None:
            metadata["reportedCostCredits"] = self._reported_cost
        return metadata

    def _metadata(self, result: Any) -> None:
        super()._metadata(result)
        self._request_id = self._request_id or text(field(result, "id"), 256)
        self._routed_provider = text(field(result, "provider"), 128) or self._routed_provider
        cost = field(field(result, "usage"), "cost")
        if type(cost) in (int, float) and 0 <= cost <= float_info.max:
            self._reported_cost = cost

    def result(self, value: Any) -> None:
        if not self.done:
            self._metadata(value)
            error = field(value, "error")
            self.finish("error" if error is not None else "success", error, use_usage=True)

    def chunk(self, value: Any) -> None:
        if not self.done and (error := field(value, "error")) is not None:
            self._metadata(value)
            self.finish("error", error, use_usage=True)
        else:
            super().chunk(value)

    def _normalized_usage(self) -> dict[str, Any] | None:
        input_tokens = count(field(self._usage, "prompt_tokens"))
        output_tokens = count(field(self._usage, "completion_tokens"))
        if input_tokens is None or output_tokens is None:
            return None
        usage = {"inputTokens": input_tokens, "outputTokens": output_tokens}
        cached = count(field(field(self._usage, "prompt_tokens_details"), "cached_tokens"))
        if cached is not None and cached <= input_tokens:
            usage["cacheReadInputTokens"] = cached
        return usage

    def completed(self) -> None:
        self.finish("success", use_usage=True)
