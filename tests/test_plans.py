"""Previews must be applied once, on time, by the right tool and with the exact confirmation."""

import pytest
from fastmcp.exceptions import ToolError

from clearml_mcp import plans


def _plan(destructive=True):
    ran = []
    ticket = plans.add(
        "delete 2 experiments", lambda: ran.append(1) or {"done": True}, destructive=destructive
    )
    return ticket, ran


def test_applies_once():
    """A plan runs exactly once."""
    ticket, ran = _plan()
    assert plans.apply(ticket["plan_id"], ticket["confirm"], destructive=True) == {"done": True}
    with pytest.raises(ToolError, match="already applied"):
        plans.apply(ticket["plan_id"], ticket["confirm"], destructive=True)
    assert ran == [1]


def test_wrong_confirmation_changes_nothing_and_keeps_the_plan():
    """A wrong confirmation is refused, naming what the plan would do."""
    ticket, ran = _plan()
    with pytest.raises(ToolError, match="delete 2 experiments"):
        plans.apply(ticket["plan_id"], "yes", destructive=True)
    assert not ran
    plans.apply(ticket["plan_id"], ticket["confirm"], destructive=True)
    assert ran


def test_deletion_cannot_go_through_the_harmless_tool():
    """apply_plan refuses a destructive plan."""
    ticket, ran = _plan(destructive=True)
    with pytest.raises(ToolError, match="apply_destructive_plan"):
        plans.apply(ticket["plan_id"], ticket["confirm"], destructive=False)
    assert not ran


def test_old_plans_expire(monkeypatch):
    """A preview that is too old no longer applies."""
    ticket, ran = _plan()
    monkeypatch.setattr(plans, "TTL_SECONDS", -1)
    with pytest.raises(ToolError, match="new plan"):
        plans.apply(ticket["plan_id"], ticket["confirm"], destructive=True)
    assert not ran
