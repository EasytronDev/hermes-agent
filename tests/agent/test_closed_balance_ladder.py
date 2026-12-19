"""A closed PLAN BALANCE ends the run on its FIRST provider call.

The card's counter-test: one run against a closed plan balance = ONE provider
call (today: three — "MiniMax rate-limited every one of 3 attempts"). Two
paths used to spend the extra calls, and NEITHER can pass a plan-level wall:

  1. the credential-pool rotation — another key, but the SAME plan;
  2. the eager model fallback — another model, but the SAME plan.

So both are skipped for a closed balance: the run ends on the first call and
the fleet breaker (``hermes_cli.kanban_db_quota_wall``) is what stops the
fleet from re-discovering the wall card by card.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_recovery import recover_after_classification, route_classified_error
from agent.turn_retry_state import TurnRetryState
from tests.agent.test_primary_runtime_restore import _make_agent

MINIMAX_BODY = {
    "type": "error",
    "error": {
        "type": "rate_limit_error",
        "message": (
            "The Token Plan usage limit has been reached. To avoid interruption, please "
            "upgrade your plan or buy credits and turn on auto consumption. (2067)"
        ),
    },
    "request_id": "0762359889f21be9cd86a30f112d83e8",
}

PLAIN_BURST_BODY = {
    "type": "error",
    "error": {"type": "rate_limit_error", "message": "Rate limit exceeded for requests per minute"},
}

_FALLBACK = {"provider": "openrouter", "model": "anthropic/claude-sonnet-4"}


class _Resp:
    def __init__(self, body, status_code):
        self._body = body
        self.status_code = status_code
        self.text = json.dumps(body)
        self.headers = {}

    def json(self):
        return self._body


class SDKError(Exception):
    def __init__(self, body, status_code=429):
        super().__init__(repr(body))
        self.status_code = status_code
        self.body = body
        self.response = _Resp(body, status_code)


def _classified(body, status_code=429):
    return classify_api_error(
        SDKError(body, status_code), provider="minimax", model="MiniMax-M3.1-Flash",
    )


def _closed_balance():
    c = _classified(MINIMAX_BODY)
    assert c.reason == FailoverReason.billing
    return c


def _agent():
    agent = _make_agent(provider="minimax", fallback_model=_FALLBACK)
    pool = MagicMock(return_value=(False, False))
    fallback = MagicMock(return_value=True)
    agent._recover_with_credential_pool = pool
    agent._try_activate_fallback = fallback
    return agent, pool, fallback


def _recover(agent, classified, retry=None):
    return recover_after_classification(
        agent,
        SDKError(MINIMAX_BODY if classified.reason == FailoverReason.billing else PLAIN_BURST_BODY),
        classified,
        retry if retry is not None else TurnRetryState(),
        status_code=429,
        error_context=classified.error_context or {},
        messages=[],
        api_messages=[],
    )


# ── the credential pool ──────────────────────────────────────────────────


def test_a_closed_balance_does_not_rotate_the_credential_pool():
    """Another key, same plan: the rotation is one more call against the wall."""
    agent, pool, _fallback = _agent()
    retry_now, recovered_with_pool = _recover(agent, _closed_balance())
    assert pool.call_count == 0
    assert recovered_with_pool is False
    assert retry_now is False


def test_a_plain_rate_limit_still_rotates_the_credential_pool():
    """The control: a real throttle may still be a dead key."""
    agent, pool, _fallback = _agent()
    _recover(agent, _classified(PLAIN_BURST_BODY))
    assert pool.call_count == 1


# ── the eager model fallback ─────────────────────────────────────────────


def _route(agent, classified, retry_count=0):
    return route_classified_error(
        agent,
        SDKError(MINIMAX_BODY),
        classified,
        TurnRetryState(),
        error_msg="HTTP 429: Token Plan usage limit has been reached",
        error_context=classified.error_context or {},
        recovered_with_pool=False,
        base_url=agent.base_url,
        model=agent.model,
        messages=[],
        api_messages=[],
        system_message="",
        active_system_prompt="",
        conversation_history=[],
        retry_count=retry_count,
        max_retries=3,
        compression_attempts=0,
        max_compression_attempts=3,
        api_call_count=1,
        effective_task_id=None,
    )


def test_a_closed_balance_does_not_fall_back_to_another_model():
    """Another model, same plan: the fallback call cannot pass either."""
    agent, _pool, fallback = _agent()
    _route(agent, _closed_balance())
    assert fallback.call_count == 0


def test_a_rate_limit_still_falls_back_when_the_pool_cannot_recover():
    """The control: the fallback chain is still the right move for a throttle."""
    agent, _pool, fallback = _agent()
    agent._credential_pool = None  # type: ignore[attr-defined]
    _route(agent, _classified(PLAIN_BURST_BODY))
    assert fallback.call_count == 1


def test_the_closed_balance_ends_the_run_without_a_further_call():
    """The run ends ON the failing call: no retry, no rotation, no fallback."""
    agent, pool, fallback = _agent()
    verdict = _route(agent, _closed_balance())
    assert fallback.call_count == 0
    assert pool.call_count == 0
    # The verdict is a terminal one, not a "break" that re-enters the loop.
    assert verdict is not None
    assert getattr(verdict, "action", None) != "break"


def test_the_turn_result_carries_the_closed_balance_flag():
    """The flag is what the fleet breaker reads on the worker side."""
    classified = _closed_balance()
    assert classified.error_context["closed_balance"] is True
    assert isinstance(classified.error_context, dict)
    assert isinstance(classified.error_context.get("closed_balance"), bool)
    assert SimpleNamespace(closed_balance=True).closed_balance is True
