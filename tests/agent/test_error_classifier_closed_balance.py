"""The closed PLAN BALANCE: a 429 that names the remedy is not a throttle.

The MiniMax 429 body self-labels ``rate_limit_error`` while its message says
the token plan's balance is gone ("upgrade your plan or buy credits"). The
classifier used to believe the auto-label: the body's repr carries the token
``rate_limit``, so the quota-wall branch was demoted to a transient
``rate_limit`` and the run spent its whole retry ladder (3 provider calls) on
a wall that no call can pass.

These tests pin the verdict (``billing``, not ``rate_limit``), the flag the
fleet breaker reads (``closed_balance``), and the controls that must NOT move
(a plain burst 429, a 402 credit balance).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from agent.error_classifier import FailoverReason, classify_api_error


class _Resp:
    def __init__(self, body, status_code):
        self._body = body
        self.status_code = status_code
        self.text = json.dumps(body)
        self.headers = {}

    def json(self):
        return self._body


class SDKError(Exception):
    """Mimics the Anthropic SDK: ``str(error)`` is the repr of the whole body."""

    def __init__(self, body, status_code=429):
        super().__init__(repr(body))
        self.status_code = status_code
        self.body = body
        self.response = _Resp(body, status_code)

    def __str__(self):
        return repr(self.body)


MINIMAX_2067 = {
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

MINIMAX_2056 = {
    "type": "error",
    "error": {
        "type": "rate_limit_error",
        "message": (
            "Token Plan usage limit reached: Upgrade your Token Plan or purchase Credits "
            "for more usage. (2056)"
        ),
    },
    "request_id": "0762359889f21be9cd86a30f112d83e8",
}

PLAIN_BURST_429 = {
    "type": "error",
    "error": {"type": "rate_limit_error", "message": "Rate limit exceeded for requests per minute"},
    "request_id": "abc",
}

CREDIT_BALANCE_402 = {
    "type": "error",
    "error": {"type": "invalid_request_error", "message": "Your credit balance is too low."},
    "request_id": "abc",
}


def _classify(body, status_code=429, provider="minimax"):
    return classify_api_error(
        SDKError(body, status_code), provider=provider, model="MiniMax-M3.1-Flash",
    )


def test_minimax_2067_is_a_closed_balance():
    """The real body from production: billing, non-retryable, and flagged."""
    c = _classify(MINIMAX_2067)
    assert c.reason == FailoverReason.billing
    assert c.retryable is False
    assert (c.error_context or {}).get("closed_balance") is True


def test_minimax_2056_variant_is_a_closed_balance():
    """The second MiniMax wording ("purchase Credits") is the same wall."""
    c = _classify(MINIMAX_2056)
    assert c.reason == FailoverReason.billing
    assert c.retryable is False
    assert (c.error_context or {}).get("closed_balance") is True


def test_the_provider_auto_label_does_not_win():
    """The body still says ``rate_limit_error`` — the message is the evidence."""
    c = _classify(MINIMAX_2067)
    assert "rate_limit" in str(SDKError(MINIMAX_2067))
    assert c.reason != FailoverReason.rate_limit


def test_a_plain_burst_429_stays_a_rate_limit():
    """The control: a real throttle must keep its transient verdict."""
    c = _classify(PLAIN_BURST_429)
    assert c.reason == FailoverReason.rate_limit
    assert c.retryable is True
    assert not (c.error_context or {}).get("closed_balance")


def test_a_402_credit_balance_is_billing_but_not_a_closed_balance():
    """The control: an empty balance is billing, and it is NOT the plan wall."""
    c = _classify(CREDIT_BALANCE_402, status_code=402)
    assert c.reason == FailoverReason.billing
    assert c.retryable is False
    assert not (c.error_context or {}).get("closed_balance")


def test_a_closed_balance_wins_over_a_transient_signal():
    """The card's rule: the closed balance beats the transient signal."""
    body = {
        "type": "error",
        "error": {
            "type": "rate_limit_error",
            "message": (
                "The Token Plan usage limit has been reached. Please upgrade your plan or "
                "buy credits. Try again in 5 minutes."
            ),
        },
    }
    c = _classify(body)
    assert c.reason == FailoverReason.billing
    assert (c.error_context or {}).get("closed_balance") is True


def test_a_status_less_closed_balance_is_still_a_closed_balance():
    """No status attribute at all: the message alone names the closed plan."""
    err = SDKError(MINIMAX_2067, status_code=None)
    err.status_code = None
    c = classify_api_error(err, provider="minimax", model="MiniMax-M3.1-Flash")
    assert c.reason == FailoverReason.billing
    assert (c.error_context or {}).get("closed_balance") is True


def test_the_closed_balance_flag_is_absent_from_a_plain_rate_limit():
    """No flag without the message: the breaker keys on the wall, not the 429."""
    c = _classify(PLAIN_BURST_429)
    assert "closed_balance" not in (c.error_context or {})


def test_headers_carry_no_reset_signal_for_this_wall():
    """The wall has no reset window: the message names the remedy, not a clock."""
    err = SDKError(MINIMAX_2067, status_code=429)
    err.response.headers = {"Retry-After": "30"}
    c = classify_api_error(err, provider="minimax", model="MiniMax-M3.1-Flash")
    assert c.reason == FailoverReason.billing
    assert (c.error_context or {}).get("closed_balance") is True
    assert not isinstance(c.error_context, SimpleNamespace)
