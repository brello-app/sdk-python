"""Interpret the server's bounded lease for blocking new provider calls."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
import re
from typing import Any

_UTC_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,3})?Z")


class BudgetExceededError(Exception):
    """A current Brello budget block prevented a new provider call.

    `expires_at` is when the cached block expires, as an ISO UTC timestamp.
    A refresh can update the decision before the next call.
    """

    code = "BRELLO_BUDGET_EXCEEDED"

    def __init__(self, expires_at: str, scope: str = "project") -> None:
        super().__init__("Brello has temporarily restricted this end user." if scope == "end_user" else "The Brello project daily budget has been exceeded.")
        self.scope = scope
        self.expires_at = expires_at


@dataclass(frozen=True)
class BudgetBlock:
    expires_at: str
    deadline: float


def _utc_time(value: Any) -> datetime:
    if not isinstance(value, str) or not _UTC_TIMESTAMP.fullmatch(value):
        raise ValueError("Expected a UTC timestamp")
    return datetime.fromisoformat(value[:-1] + "+00:00")


def read_budget(data: Mapping[str, Any], started: float) -> tuple[bool, BudgetBlock | None]:
    """Return whether the response can replace the currently cached decision."""
    if "budget" not in data:
        return True, None
    budget = data["budget"]
    if not isinstance(budget, Mapping):
        return False, None
    state = budget.get("state")
    if state in ("allowed", "unknown"):
        return True, None
    if state != "blocked" or budget.get("reason") != "daily_budget_exceeded":
        return False, None
    try:
        server_time = _utc_time(data.get("serverTime"))
        expiry = _utc_time(budget.get("expiresAt"))
        expires_at = expiry
        if expiry.date() > server_time.date():
            expires_at = server_time.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    except (ValueError, OverflowError):
        return False, None
    return True, BudgetBlock(
        expires_at.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        started + (expires_at - server_time).total_seconds(),
    )
