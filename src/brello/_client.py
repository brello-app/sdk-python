"""Brello client and task-local event context."""

import asyncio
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import logging
import math
import os
import re
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit, urlunsplit
from zlib import crc32

from ._openrouter import WrapProvider
from ._telemetry import safe_context, text
from ._transport import Transport
from ._wrap import wrap_client

T = TypeVar("T")
AttemptKind = Literal["primary", "retry", "fallback"]
_DEFAULT_BASE_URL = "https://api.brello.app/v1"
_ISSUED = re.compile(r"(brl_(live|test)_|brello_)[A-Za-z0-9_-]{43}")
_CHECKSUM = re.compile(r"(brl_(live|test)_[A-Za-z0-9_-]{43})_([0-9a-f]{8})")
_LOG = logging.getLogger("brello")

try:
    _VERSION = version("brello-sdk")
except PackageNotFoundError:
    _VERSION = "0.0.3"


@dataclass(frozen=True)
class BrelloError:
    code: str
    message: str


def _key(value: str | None) -> tuple[str, str] | None:
    if not isinstance(value, str):
        return None
    if match := _ISSUED.fullmatch(value):
        return value, match[2] or "live"
    if match := _CHECKSUM.fullmatch(value):
        if format(crc32(match[1].encode("ascii")), "08x") == match[3]:
            return match[1], match[2]
    return None


def _api_url(value: str) -> str | None:
    try:
        url = urlsplit(value)
        local = url.hostname in ("localhost", "127.0.0.1", "::1")
        if (
            not url.hostname or not (url.scheme == "https" or (url.scheme == "http" and local))
            or url.username is not None or url.password is not None or url.query or url.fragment
            or any(char.isspace() for char in value)
        ):
            return None
        _ = url.port
        return urlunsplit((url.scheme, url.netloc, (url.path.rstrip("/") or "/v1") + "/", "", ""))
    except (TypeError, ValueError):
        return None


def _warn(message: str) -> None:
    try:
        _LOG.warning(message)
    except Exception:
        pass


def _context_fields(end_user: Mapping[str, str] | bool | None, feature: str | None,
                    attributes: Mapping[str, str | int | float | bool] | bool | None,
                    logical_request_id: str | None, attempt_index: int | None,
                    attempt_kind: AttemptKind | None) -> dict[str, Any]:
    fields = {
        "endUser": end_user, "feature": feature, "attributes": attributes,
        "logicalRequestId": logical_request_id, "attemptIndex": attempt_index, "attemptKind": attempt_kind,
    }
    return {key: value for key, value in fields.items() if value is not None}


class Brello:
    """Track usage from your server-side provider clients.

    Reuse one Brello instance per project key to share the event queue and
    configuration cache. Pass a Brello project ingestion key as `api_key`
    or set `BRELLO_API_KEY`.
    """

    def __init__(
        self, api_key: str | None = None, *, api_base_url: str | None = None,
        environment: str | None = None, service_name: str | None = None, enabled: bool | None = None,
        debug: bool | None = None, debug_include_context: bool = False, hash_end_user_id: bool = False,
    ) -> None:
        candidate = os.getenv("BRELLO_API_KEY") if api_key is None else api_key
        key = _key(candidate)
        self.mode = key[1] if key else None
        missing = candidate in (None, "")
        self.api_key_status = "valid" if key else "missing" if missing else "invalid"
        self.error = None if key else (
            BrelloError("API_KEY_MISSING", "Set BRELLO_API_KEY or pass api_key.") if missing
            else BrelloError("API_KEY_INVALID", "Use a Brello project ingestion key.")
        )
        self._context: ContextVar[dict[str, Any] | None] = ContextVar("brello_context", default=None)
        self._service_name = text(os.getenv("BRELLO_SERVICE_NAME") if service_name is None else service_name, 64)
        self._transport: Transport | None = None
        if enabled is False or (enabled is None and os.getenv("BRELLO_ENABLED", "").lower() in ("false", "0")):
            return
        if not key:
            if not missing:
                _warn("The Brello project key format is invalid. Event delivery is disabled.")
            return
        expected = os.getenv("BRELLO_ENV") if environment is None else environment
        expected = {"prod": "live", "staging": "test"}.get(expected, expected)
        if expected is not None and expected != self.mode:
            _warn("BRELLO_ENV does not match the Brello project key. Event delivery is disabled.")
            return
        configured = os.getenv("BRELLO_API_BASE_URL", "").strip() or _DEFAULT_BASE_URL
        url = _api_url(configured if api_base_url is None else api_base_url)
        if not url:
            _warn("The custom Brello API base URL is invalid. Event delivery is disabled.")
            return
        self._transport = Transport(
            key[0], url, debug=os.getenv("BRELLO_DEBUG", "").lower() in ("true", "1") if debug is None else debug,
            debug_include_context=debug_include_context, hash_end_user_id=hash_end_user_id, version=_VERSION,
        )

    def wrap(
        self, client: T, *, end_user: Mapping[str, str] | bool | None = None, feature: str | None = None,
        attributes: Mapping[str, str | int | float | bool] | bool | None = None,
        provider: WrapProvider | None = None,
        logical_request_id: str | None = None, attempt_index: int | None = None,
        attempt_kind: AttemptKind | None = None,
    ) -> T:
        """Wrap an existing provider client and keep using its normal methods.

        Pass `provider="google_ai_studio"` or `provider="google_vertex_ai"`
        for Google Gen AI. Set `provider="openrouter"` for an OpenRouter
        client or an OpenAI client configured to call OpenRouter. Set
        `provider="antseed"` for OpenAI or Anthropic clients routed to Antseed.

        Usage metadata is queued after calls finish and uploaded in the
        background. `with_context()` overrides these wrapper defaults.
        A wrapped method can raise `BudgetExceededError` before sending a new
        provider request when the project has a current budget block.
        """
        transport = self._transport
        if not transport:
            return client
        defaults = _context_fields(end_user, feature, attributes, logical_request_id, attempt_index, attempt_kind)

        def context() -> dict[str, Any]:
            values = {**defaults, **(self._context.get() or {})}
            tags = values.get("attributes")
            if self._service_name and tags is not False:
                values["attributes"] = {"serviceName": self._service_name, **(tags if isinstance(tags, Mapping) else {})}
            return safe_context(values)

        return wrap_client(client, context, transport.enqueue,
                           transport.before_provider_call, provider=provider)

    @contextmanager
    def with_context(
        self, *, end_user: Mapping[str, str] | bool | None = None, feature: str | None = None,
        attributes: Mapping[str, str | int | float | bool] | bool | None = None,
        logical_request_id: str | None = None, attempt_index: int | None = None,
        attempt_kind: AttemptKind | None = None,
    ) -> Iterator[None]:
        """Apply event metadata to calls started in this block.

        Use a regular `with` block around awaited provider calls. Nested blocks
        inherit omitted fields. Pass `end_user=False` or `attributes=False`
        to omit those values.

        To group retries and fallbacks, use the same opaque `logical_request_id`
        of up to 128 characters for every attempt. Use index 1 with
        `attempt_kind="primary"`. Use indexes 2 through 100 with `"retry"`
        or `"fallback"`.
        """
        fields = _context_fields(end_user, feature, attributes, logical_request_id, attempt_index, attempt_kind)
        token = self._context.set({**(self._context.get() or {}), **fields})
        try:
            yield
        finally:
            self._context.reset(token)

    def flush(self, timeout: float = 5.0) -> None:
        """Wait up to `timeout` seconds for buffered delivery.

        Call after the final response or stream completes and before a
        short-lived process exits. Use SDK activity in Brello to confirm receipt.
        """
        if self._transport and math.isfinite(timeout) and timeout > 0:
            self._transport.flush(min(timeout, 60))

    async def aflush(self, timeout: float = 5.0) -> None:
        """Wait for buffered delivery without blocking the asyncio event loop.

        Await this after your final async provider call or stream completes.
        `timeout` is in seconds, just as in `flush()`.
        """
        if self._transport:
            await asyncio.to_thread(self.flush, timeout)
