"""Probe: does the classifier read the MiniMax closed balance as BILLING?

Runs the REAL classifier against the REAL 429 body captured from production
logs (33 493 occurrences), plus the controls that must NOT move.
"""
import json
import sys

sys.path.insert(0, "/opt/data/patches/hermes-agent-runtime-6feb3b1140/.worktrees/t_f2e15bfc")

from agent.error_classifier import classify_api_error  # noqa: E402


class _Resp:
    def __init__(self, body, status_code):
        self._body = body
        self.status_code = status_code
        self.text = json.dumps(body)
        self.headers = {}

    def json(self):
        return self._body


class FakeSDKError(Exception):
    """Mimics the Anthropic SDK: str(error) is the repr of the whole body dict."""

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

PLAIN_429 = {
    "type": "error",
    "error": {"type": "rate_limit_error", "message": "Rate limit exceeded for requests per minute"},
    "request_id": "abc",
}

CREDITS_402 = {
    "type": "error",
    "error": {"type": "invalid_request_error", "message": "Your credit balance is too low."},
    "request_id": "abc",
}

CASES = [
    ("MiniMax 2067 (closed plan)", MINIMAX_2067, 429, "billing", False),
    ("MiniMax 2056 (closed plan)", MINIMAX_2056, 429, "billing", False),
    ("plain 429 burst", PLAIN_429, 429, "rate_limit", True),
    ("402 credit balance", CREDITS_402, 402, "billing", False),
]

fails = 0
for label, body, status, want_reason, want_retryable in CASES:
    err = FakeSDKError(body, status)
    c = classify_api_error(err, provider="minimax", model="MiniMax-M3.1-Flash")
    ctx = c.error_context or {}
    ok = c.reason.value == want_reason and bool(c.retryable) == want_retryable
    closed = bool(ctx.get("closed_balance"))
    if not ok:
        fails += 1
    print(
        f"{'PASS' if ok else 'FAIL'} | {label}: reason={c.reason.value} "
        f"retryable={c.retryable} closed_balance={closed} status={c.status_code}"
    )
    if label.startswith("MiniMax") and not closed:
        fails += 1
        print("     FAIL | expected closed_balance=True on the MiniMax bodies")

print(f"\n{'ALL PASS' if fails == 0 else str(fails) + ' FAILURES'}")
sys.exit(1 if fails else 0)
