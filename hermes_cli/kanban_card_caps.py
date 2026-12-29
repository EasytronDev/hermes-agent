"""Per-card worker ceilings: the card's own iteration and spend caps.

A card may declare its own ceiling (``tasks.max_iterations`` / ``tasks.max_cost_usd``).
The EFFECTIVE ceiling is ``min(card, profile)``: the card can TIGHTEN the profile's
bound, never raise it — the profile stays a protective ceiling (card t_32b4f1db).

The caps travel the way the card's other per-card values already travel: the board row
-> the worker's session context (``policy.kanban_json``, built in
``gateway/session_kanban.py::build_kanban_policy``) -> the agent. That is the same
carrier ``goal_max_turns`` uses, and it is deliberately NOT a new ``HERMES_*``
environment variable: a per-card value is card state, not a runtime setting, and the
repo's HX002 rule reserves new environment variables for settings.

Fails open: an unreadable or absent context yields "no ceiling of its own", so the
profile's bound still applies — a card can never widen its own budget by accident.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

#: Attribute the card's spend ceiling is bound to on the running agent.
COST_CAP_ATTR = "_card_max_cost_usd"

#: Exit reason a turn reports when a card's own SPEND ceiling stopped it. Distinct
#: from ``budget_exhausted`` (the turn ceiling) so the two causes never read alike.
COST_BUDGET_EXIT_REASON = "cost_budget_exhausted"


@dataclass(frozen=True)
class CardCaps:
    """The ceilings a card declares for its own worker (``None`` = no ceiling)."""

    max_iterations: Optional[int] = None
    max_cost_usd: Optional[float] = None


def _positive_int(value: Any) -> Optional[int]:
    """``int(value)`` when it is a positive whole number, else ``None`` (no ceiling)."""
    if value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _positive_float(value: Any) -> Optional[float]:
    """``float(value)`` when it is a positive amount, else ``None`` (no ceiling)."""
    if value is None:
        return None
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None
    return amount if amount > 0 else None


def card_caps_from_context(context: Any) -> CardCaps:
    """The ceilings carried by a worker context (the ``kanban_json`` payload)."""
    if not isinstance(context, dict):
        return CardCaps()
    return CardCaps(
        max_iterations=_positive_int(context.get("max_iterations")),
        max_cost_usd=_positive_float(context.get("max_cost_usd")),
    )


def card_caps_from_policy(policy: Any) -> CardCaps:
    """The ceilings carried by a session policy's ``kanban_json`` context."""
    raw = getattr(policy, "kanban_json", None)
    if not raw:
        return CardCaps()
    try:
        context = json.loads(raw)
    except (TypeError, ValueError):
        return CardCaps()
    return card_caps_from_context(context)


def effective_max_iterations(profile_cap: Any, card_cap: Any) -> int:
    """``min(card, profile)`` — the card may tighten the profile's bound, never raise it.

    No card ceiling (or a non-positive one) leaves the profile's bound untouched.
    """
    try:
        profile = int(profile_cap)
    except (TypeError, ValueError):
        profile = 0
    card = _positive_int(card_cap)
    if card is None:
        return profile
    return min(card, profile)


def apply_card_caps(agent: Any, caps: CardCaps) -> CardCaps:
    """Bind the card's ceilings to a running agent.

    Clamping ``agent.max_iterations`` to ``min(card, profile)`` is what makes the worker
    stop at the card's ceiling: the iteration budget, the budget warning and the failure
    copy all read that same effective number. The spend ceiling is stashed for the
    per-iteration check (the spend only becomes known as the turn runs).
    """
    if agent is None:
        return caps
    profile_cap = getattr(agent, "max_iterations", None)
    if profile_cap is not None:
        agent.max_iterations = effective_max_iterations(profile_cap, caps.max_iterations)
    setattr(agent, COST_CAP_ATTR, caps.max_cost_usd)
    return caps


def cost_cap_exceeded(spent_usd: Any, cap_usd: Any) -> bool:
    """True when the spend reached the card's spend ceiling (no ceiling -> never)."""
    cap = _positive_float(cap_usd)
    if cap is None:
        return False
    try:
        spent = float(spent_usd)
    except (TypeError, ValueError):
        spent = 0.0
    return spent >= cap


def cost_budget_message(spent_usd: Any, cap_usd: Any) -> str:
    """The spend-ceiling failure copy — distinguishable from the turn ceiling's."""
    try:
        spent = float(spent_usd)
    except (TypeError, ValueError):
        spent = 0.0
    try:
        cap = float(cap_usd)
    except (TypeError, ValueError):
        cap = 0.0
    return (
        f"Cost budget exhausted (US${spent:.4f}/US${cap:.4f}) — "
        "task could not complete within the allowed spend"
    )
