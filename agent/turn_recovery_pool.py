"""Whether a classified failure may spend another provider call on a rotation.

The credential pool is several keys of the SAME account, and the fallback
chain is several models of the SAME plan. Rotating either is one more provider
call.

For a closed PLAN BALANCE that call cannot succeed: the plan is the plan, and
the provider itself names the remedy ("upgrade your plan or buy credits").
So the run ends on its FIRST call — the wall's cost is paid in calls, and the
fleet breaker (``hermes_cli.kanban_db_quota_wall``) is what keeps the fleet
from re-discovering the wall card by card.

Extracted from ``agent/turn_recovery.py`` so the recovery chain keeps its
branch budget (the code-health ratchet caps every function at the value it
had on main).
"""

from __future__ import annotations

from typing import Any


def pool_rotation_allowed(classified: Any) -> bool:
    """False for a closed plan balance: another key cannot buy more plan."""
    return not (getattr(classified, "error_context", None) or {}).get("closed_balance")


def rotate_pool(
    agent: Any,
    classified: Any,
    retry: Any,
    *,
    status_code: Any,
    error_context: Any,
) -> tuple[bool, bool]:
    """Rotate the credential pool — unless the plan is closed.

    Returns ``(recovered_with_pool, has_retried_429)``, the pair the recovery
    chain reads. With a closed plan balance the rotation is skipped entirely:
    every key in the pool sits on the same plan, so the rotation would be one
    more provider call against a wall no credential can pass.
    """
    if not pool_rotation_allowed(classified):
        return False, False
    return agent._recover_with_credential_pool(
        status_code=status_code,
        has_retried_429=retry.has_retried_429,
        classified_reason=classified.reason,
        error_context=error_context,
        billing_unverified=classified.billing_unverified,
    )
