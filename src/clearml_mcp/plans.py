"""Previewed changes that wait for a go-ahead.

A plan freezes the exact ids it showed. Applying it needs the confirmation text, so that whoever approves the call sees what will happen instead of an opaque id.
"""

import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fastmcp.exceptions import ToolError

TTL_SECONDS = 1800
MAX_PLANS = 200


@dataclass
class Plan:
    """One previewed change."""

    confirm: str
    run: Callable[[], dict[str, Any]]
    destructive: bool
    id: str = field(default_factory=lambda: secrets.token_hex(4))
    created: float = field(default_factory=time.monotonic)

    def expired(self) -> bool:
        """Whether the preview is too old to act on."""
        return time.monotonic() - self.created > TTL_SECONDS


_plans: dict[str, Plan] = {}
_lock = threading.Lock()


def add(confirm: str, run: Callable[[], dict[str, Any]], *, destructive: bool) -> dict[str, str]:
    """Store a plan and return what the caller needs to apply it."""
    plan = Plan(confirm=confirm, run=run, destructive=destructive)
    with _lock:
        for old in [p.id for p in _plans.values() if p.expired()]:
            del _plans[old]
        while len(_plans) >= MAX_PLANS:
            del _plans[next(iter(_plans))]
        _plans[plan.id] = plan
    tool = "apply_destructive_plan" if destructive else "apply_plan"
    return {
        "plan_id": plan.id,
        "confirm": confirm,
        "next": f"Nothing has changed yet. Show this to the user and, once they agree, call {tool} with this plan_id and confirm text.",
    }


def apply(plan_id: str, confirm: str, *, destructive: bool) -> dict[str, Any]:
    """Run a plan once."""
    with _lock:
        plan = _plans.get(plan_id)
        if plan is None or plan.expired():
            raise ToolError(
                f"No plan {plan_id!r}: it was already applied, is older than {TTL_SECONDS // 60} minutes, or the server restarted. Make a new plan"
            )
        if plan.destructive != destructive:
            tool = "apply_destructive_plan" if plan.destructive else "apply_plan"
            raise ToolError(f"Plan {plan_id} must be applied with {tool}")
        if confirm.strip() != plan.confirm:
            raise ToolError(
                f"The confirm text does not match. This plan would: {plan.confirm!r}. Nothing was changed"
            )
        del _plans[plan_id]
    return plan.run()
