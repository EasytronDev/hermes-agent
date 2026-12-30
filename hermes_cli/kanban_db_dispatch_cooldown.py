"""Respawn guard, rate-limit cooldown and the per-card respawn jitter.

``kanban_db_dispatch.py`` owns the dispatch TICK; this sibling owns the
DECISION about whether a card may be (re)spawned: the respawn guard, the
rate-limit cooldown, and the spread the sweep applies when it requeues a
card whose worker died. They live together because they share one
chokepoint — the moment a worker dies is the moment the card's NEXT attempt
is scheduled.

WHY THE JITTER (measured 2026-12-17 on the fleet's own boards — every board,
eight days of ``task_events``):

* the cooldown was ONE number (``DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS``)
  applied to every card from the moment its worker died, so a card that died
  at second T came back at second T+300;
* the cards therefore came back TOGETHER: 1.79 rate-limited run-ends per
  second, 1.70 respawns per second, measured over 6 695 rate-limited runs,
  and 69% of the respawns landed in a second that another respawn also
  landed in;
* the community's answer to exactly this shape is the same one this module
  implements — ``RetryPolicy(..., jitter=True)``
  (https://docs.temporal.io): the offset exists precisely to SPREAD the
  retry.

WHAT THE JITTER DOES NOT DO (measured, and stated here so the next reader
does not inherit a false premise): the provider's 429 in this fleet is a
closed PLAN BUDGET ("The Token Plan usage limit has been reached ... buy
credits"), not a per-minute window, and the refusal follows the state of
the quota, not the rate of the starts — inside the hours whose quota had
room the refusal was 0% at every rate, and inside the hours whose quota was
gone it was high at every rate. Spreading the respawn therefore changes
WHEN the fleet discovers the wall, not WHETHER the wall exists; the waste
that remains (a worker boot plus three provider attempts per quota-wall
hit) is a separate concern.

The offset is drawn ONCE per card, at the moment the run that died is
recorded, and PERSISTED in that run's metadata (``respawn_jitter_seconds``).
Drawing it per tick would make the guard flap (a card eligible on one tick,
held on the next); drawing it per batch would give every card of the batch
the SAME offset and leave the herd intact.
"""

from __future__ import annotations

import logging
import random
import re
import sqlite3
import time
from typing import Any
from typing import Iterator
from typing import Optional

# The moved helpers keep their original logger channel: a log line that
# changes channel is a log line that silently disappears from the
# dashboard's filter.
_log = logging.getLogger("hermes_cli.kanban_db_dispatch")

# ---------------------------------------------------------------------------
# Patterns in last_failure_error that indicate a quota / auth blocker.
# These errors won't resolve by retrying immediately — auto-block instead.
# The auth family is a curated list, not an open `auth\w*` stem: that stem
# also matched ordinary English words like "author"/"authored"/"authoring"/
# "authoritative" in worker progress prose, parking a healthy card forever
# (#117009).
_RESPAWN_BLOCKER_RE = re.compile(
    r"\b(quota|rate[\s_\-]?limit|429|403|"
    r"auth|authenticat(?:e|es|ed|ing|ion)|authoriz(?:e|es|ed|ing|ation)|"
    r"authoris(?:e|es|ed|ing|ation)|authz|"
    r"unauthorized|forbidden|billing|subscription|"
    r"access[\s_]denied|permission[\s_]denied|"
    r"invalid[\s_]api[\s_]key)\b",
    re.IGNORECASE,
)

# Within this window a completed run counts as "recent proof"; don't re-spawn.
_RESPAWN_GUARD_SUCCESS_WINDOW = 3600  # 1 hour

# The WIDEST per-card offset added to the rate-limit cooldown. Every card that
# hit the same quota wall in the same second gets its OWN offset in
# ``[0, window]``, so the cards that died together do not come back together.
# 0 disables the jitter (the cooldown stays exact). Overridable via
# ``HERMES_KANBAN_RATE_LIMIT_COOLDOWN_JITTER_SECONDS``.
DEFAULT_RATE_LIMIT_COOLDOWN_JITTER_SECONDS = 120  # 2 minutes

# The same spread for the SWEEP's crash requeue: the sweep reclaims N dead
# workers at once, and without an offset every one of them became eligible in
# the same second — the next tick relaunched N workers into the same broken
# dependency at once. Smaller than the quota-wall window: a crash is usually
# one card's problem, so the spread only has to break the tie, not park the
# card. 0 disables it. Overridable via
# ``HERMES_KANBAN_CRASH_RESPAWN_JITTER_SECONDS``.
DEFAULT_CRASH_RESPAWN_JITTER_SECONDS = 30  # 30 seconds

# Within this window a GitHub PR URL in a comment blocks re-spawn.
_RESPAWN_GUARD_PR_WINDOW = 86400  # 24 hours

_RESPAWN_GUARD_PR_URL_RE = re.compile(
    r"https?://github\.com/[^/\s]+/[^/\s]+/pull/\d+",
    re.IGNORECASE,
)

# The run outcomes the SWEEP produces when a worker died. A card whose run
# ended this way is requeued and re-spawnable; the per-card offset decides
# when.
_RESPAWN_SPREAD_OUTCOMES = ("crashed",)

# The metadata key that carries the per-card offset from the run that died to
# the guard that schedules the next attempt.
RESPAWN_JITTER_METADATA_KEY = "respawn_jitter_seconds"


def resolve_rate_limit_cooldown_jitter_seconds() -> int:
    """``HERMES_KANBAN_RATE_LIMIT_COOLDOWN_JITTER_SECONDS`` (0 = no jitter) else default."""
    return _kb._env_int(
        "HERMES_KANBAN_RATE_LIMIT_COOLDOWN_JITTER_SECONDS",
        DEFAULT_RATE_LIMIT_COOLDOWN_JITTER_SECONDS,
    )


def resolve_crash_respawn_jitter_seconds() -> int:
    """``HERMES_KANBAN_CRASH_RESPAWN_JITTER_SECONDS`` (0 = no spread) else default."""
    return _kb._env_int(
        "HERMES_KANBAN_CRASH_RESPAWN_JITTER_SECONDS",
        DEFAULT_CRASH_RESPAWN_JITTER_SECONDS,
    )


def draw_respawn_jitter_seconds(window: int) -> int:
    """Draw this card's respawn offset: uniform over ``[0, window]``.

    ``window`` is the widest offset allowed (0 = no jitter, the card comes
    back exactly when its floor is up). The draw happens ONCE per card, when
    the run that died is recorded — never per tick (the guard would flap) and
    never per batch (every card of the batch would share one offset and the
    herd would survive).
    """
    if window <= 0:
        return 0
    return random.randint(0, window)


def jitter_offset_from_metadata(metadata: Any) -> int:
    """The offset persisted on the run that died; 0 when it carries none."""
    value = _kb._json_dict(metadata).get(RESPAWN_JITTER_METADATA_KEY)
    try:
        offset = int(value)
    except (TypeError, ValueError):
        return 0
    return max(offset, 0)


def respawn_deadline(run_row: Optional[sqlite3.Row], ended_at: Optional[int], base_delay: int) -> Optional[int]:
    """The epoch second before which this card must NOT be re-spawned.

    ``base_delay`` is the card's own floor — the rate-limit cooldown for a
    quota wall, 0 for a crash — and the card's persisted per-card offset is
    ADDED to it. Returns None when the run carries neither an end time nor an
    offset: the caller then falls back to the un-jittered floor.
    """
    if run_row is None or ended_at is None:
        return None
    offset = jitter_offset_from_metadata(run_row["metadata"])
    if offset <= 0:
        return None
    return int(ended_at) + int(base_delay) + offset


def _consecutive_rate_limited_runs(
    conn: sqlite3.Connection, task_id: str, *, limit: int = 32,
) -> int:
    """How many of the task's most recent finished runs were ``rate_limited``.

    Counts back from the newest finished run and stops at the first run with a
    different outcome (a crash or a completion supersedes the quota streak, so
    the next rate-limit starts a fresh backoff).

    ``limit`` bounds how many rows this scan EXAMINES — the streak stops at the
    first different outcome anyway, so it never walks the whole window. It does
    NOT bound the query's cost: the rows are ordered by ``ended_at`` while
    ``idx_runs_task`` indexes ``(task_id, started_at)``, so SQLite sorts that
    card's finished runs before the LIMIT applies. A card with thousands of
    runs therefore pays that sort on every tick. The query and this docstring
    must agree: what runs below is ``ORDER BY ended_at DESC LIMIT ?``.
    """
    rows = conn.execute(
        "SELECT outcome FROM task_runs "
        "WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY ended_at DESC LIMIT ?",
        (task_id, limit),
    ).fetchall()
    streak = 0
    for row in rows:
        if row["outcome"] == "rate_limited":
            streak += 1
            continue
        break
    return streak


def _effective_rate_limit_cooldown(
    conn: sqlite3.Connection, task_id: str, base_cooldown: int,
) -> int:
    """The cooldown this card must wait, given how long the quota wall has lasted.

    The base cooldown applies to the first rate-limited run. Each CONSECUTIVE
    rate-limited run of the same card doubles it (``base * 2**(streak-1)``),
    capped at ``kanban.rate_limit_backoff_cap_seconds``. A provider that states
    no reset window leaves the flat cooldown as the only spacing, and a flat
    cooldown probes a multi-hour wall every base interval for the whole wall;
    the backoff keeps the first probe prompt and stretches as the wall proves
    persistent.

    A cap of 0 disables the backoff (every retry waits the base cooldown), and
    so does a base cooldown of 0 (the whole path is disabled there).

    The cap is a CEILING, never a floor. An operator who raises the base
    cooldown above the cap (base=7200 with the default cap=3600) must never get
    a wait SHORTER than the base: that would make the retry MORE aggressive
    than the flat cooldown exactly when the quota wall persists — the opposite
    of what the backoff is for. The effective ceiling is therefore
    ``max(cap, base_cooldown)``, so with cap < base the series stays at the
    base (7200, 7200, ...) instead of collapsing to the cap (3600, 3600, ...).
    An operator who wants the wait to grow past the base raises the cap too.

    This is the FLOOR of the wait, not the whole wait: the card's persisted
    per-card jitter offset is ADDED on top of it (see ``respawn_deadline``).
    The two solve different problems and compose — the jitter breaks the HERD
    of cards that hit the wall together, the backoff stretches the wait of the
    ONE card that keeps hitting it.
    """
    if base_cooldown <= 0:
        return base_cooldown
    cap = _kb._resolve_rate_limit_backoff_cap_seconds()
    if cap <= 0:
        return base_cooldown
    streak = _consecutive_rate_limited_runs(conn, task_id)
    if streak <= 1:
        return base_cooldown
    # base * 2**(streak-1), saturating at the effective cap; the shift is
    # bounded so a long streak cannot build a huge integer. The ceiling is
    # max(cap, base): a cap below the base would otherwise SHORTEN the wait
    # below the flat cooldown the operator asked for.
    scaled = base_cooldown << min(streak - 1, 30)
    return min(scaled, max(cap, base_cooldown))


def check_respawn_guard(
    conn: sqlite3.Connection, task_id: str, *, lane: str = "ready",
    release_detail: Optional[dict] = None,
) -> Optional[str]:
    """Return a guard reason if ``task_id`` should NOT be re-spawned, else None.

    Called per ready/review row before any claim attempt. Priority order:
    ``"infrastructure_cooldown"`` (latest run is a ``spawn_failed`` the host
    refused — no restart-safe scope — within the cooldown; never counted),
    ``"rate_limit_cooldown"`` (latest run ``rate_limited`` within the cooldown
    PLUS this card's own offset; checked BEFORE ``blocker_auth`` because the
    requeue stamps a quota-flavored ``last_failure_error`` that would
    otherwise park the task forever — that path never increments
    ``consecutive_failures``), ``"crash_cooldown"`` (the sweep requeued this
    card and its own offset has not elapsed yet), ``"blocker_auth"``
    (quota/auth pattern; the breaker still trips eventually), then for the
    ready lane only ``"recent_success"`` (completed run within the window,
    unless a re-queue event arrived after it — a deliberate re-run) and
    ``"active_pr"`` (PR URL in a recent comment; re-spawning risks a
    duplicate PR — unless a handoff event followed the comment: the named
    profile must work on that PR, or the PR is already MERGED/CLOSED on
    GitHub, which means the work it carried is over and holding the card
    would park the next lane for the whole window). The review lane skips the
    last two: they are the *inputs* to a review handoff. Stale / dead claim
    locks are NOT a guard reason — the reclaim passes own those.

    ``release_detail`` is an optional dict the caller passes in; when the
    guard RELEASES a card because of a finished PR it is filled with
    ``{"reason": "pr_finished", "pr": "<owner/repo#number>"}`` so the
    dispatcher can record WHY the card was let go (the audit trail for a
    decision that otherwise looks like an unexplained spawn).
    """
    row = conn.execute(
        "SELECT last_failure_error FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    if row is None:
        return None

    now = int(time.time())

    # 1. Rate-limit cooldown — see docstring for why this precedes blocker_auth.
    #    LATEST run only: a newer crash/completion supersedes the rate-limit run.
    #    An infrastructure spawn refusal (#114720) shares the cooldown: the host
    #    condition is not the card's, so it retries forever, spaced, and never
    #    reaches the breaker.
    rl_cooldown = _kb._resolve_rate_limit_cooldown_seconds()
    latest_run = conn.execute(
        "SELECT outcome, ended_at, metadata FROM task_runs "
        "WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY ended_at DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    if latest_run is not None and latest_run["outcome"] == "spawn_failed":
        if rl_cooldown > 0 and _kb._json_dict(latest_run["metadata"]).get("infrastructure"):
            ended_at = _kb._to_epoch(latest_run["ended_at"])
            if ended_at is not None and (now - ended_at) < rl_cooldown:
                return "infrastructure_cooldown"
    if latest_run is not None and latest_run["outcome"] == "rate_limited":
        if rl_cooldown <= 0:
            # Cooldown disabled — respawn immediately, skipping blocker_auth so
            # the stamped rate-limit text doesn't re-trap the task.
            return None
        # Consecutive rate-limited runs of THIS card stretch the wait: the first
        # probe waits the base cooldown, each further one doubles it up to the
        # backoff cap. A provider that states no reset window (no reset_at /
        # resets_in / retry_after) otherwise leaves a flat cooldown probing a
        # multi-hour quota wall every base interval for the whole wall.
        #
        # The per-card jitter offset is ADDED on top of that stretched floor
        # (see ``respawn_deadline``): the backoff stretches the wait of the ONE
        # card that keeps hitting the wall, the jitter keeps the cards that hit
        # it together from coming back together. They compose, they do not
        # compete.
        effective = _effective_rate_limit_cooldown(conn, task_id, rl_cooldown)
        ended_at = _kb._to_epoch(latest_run["ended_at"])
        deadline = respawn_deadline(latest_run, ended_at, effective)
        if deadline is None and ended_at is not None:
            deadline = ended_at + effective
        if deadline is not None and now < deadline:
            return "rate_limit_cooldown"
        # Cooldown elapsed — return early so blocker_auth doesn't catch the
        # stamped rate-limit text; this path intentionally retries forever
        # (spaced by the cooldown) until quota returns or a real run supersedes it.
        return None

    # 1b. Sweep requeue spread. The sweep reclaims N dead workers in one go
    #     and requeues them all; the per-card offset the sweep drew when it
    #     recorded each crash keeps the next tick from relaunching all of
    #     them into the same broken dependency at once. Cards whose run
    #     carries no offset are unaffected.
    if latest_run is not None and latest_run["outcome"] in _RESPAWN_SPREAD_OUTCOMES:
        ended_at = _kb._to_epoch(latest_run["ended_at"])
        deadline = respawn_deadline(latest_run, ended_at, 0)
        if deadline is not None and now < deadline:
            return "crash_cooldown"

    # 2. Quota / auth blocker: retrying immediately will not help.  A plain
    # crash is different: its persisted error includes the worker's last
    # captured output, which is context rather than a diagnosis and may contain
    # benign commands such as ``claude auth status`` (#117097).
    err = _kb._lossy_text(row["last_failure_error"])
    latest_outcome = latest_run["outcome"] if latest_run is not None else None
    if err and latest_outcome != "crashed" and _RESPAWN_BLOCKER_RE.search(err):
        return "blocker_auth"

    # Review-lane spawns stop here: a recent completed run and a fresh PR URL
    # are the canonical *inputs* to a review handoff, not duplicate-work signals.
    if lane == "review":
        return None

    # 3. Completed run within guard window. Exception: an explicit re-queue
    #    AFTER that success (done→ready drag, re-promotion, unblock, reclaim) is
    #    a deliberate "run it again" — otherwise a manual done→ready would sit
    #    silently held until the window elapses.
    success = max((t for t, _ in _rows_since(
        conn, "task_runs", task_id, now - _RESPAWN_GUARD_SUCCESS_WINDOW, "AND outcome = 'completed'")), default=None)
    if success is not None and not any(_rows_since(
            conn, "task_events", task_id, success, "AND kind IN ('status', 'promoted', 'unblocked', 'reclaimed')")):
        return "recent_success"

    # 4. GitHub PR URL in a recent comment — prior worker already opened a PR.
    #    Exception: a handoff AFTER the newest PR comment (operator reassign,
    #    reviewer changes_requested, review reopen) names the profile that must
    #    now work on THAT PR — a closer or the implementer finishing it, not a
    #    duplicate implementation (#111910). A crash/reclaim is not a handoff,
    #    so the worker that opened the PR is still not re-spawned against it.
    pr_comments = [(t, _kb._lossy_text(c["body"]) or "") for t, c in _rows_since(
        conn, "task_comments", task_id, now - _RESPAWN_GUARD_PR_WINDOW,
        cols=", body", unreadable=now)  # duplicate-PR risk: fail closed
        if _RESPAWN_GUARD_PR_URL_RE.search(_kb._lossy_text(c["body"]) or "")]
    if pr_comments:
        # Strictly after: a same-second tie stays guarded (fail closed).
        if any(_is_handoff_event(e["kind"], e["payload"]) for _, e in _rows_since(
                conn, "task_events", task_id, max(t for t, _ in pr_comments),
                "AND kind IN ('assigned', 'changes_requested', 'review_reopened')", cols=", kind, payload", strict=True)):
            return None
        # The newest PR comment's PR decides: a PR that is already MERGED or
        # CLOSED carries no pending work, so holding the card for it parks the
        # next lane (QA) for the whole window on work that is already done.
        # GitHub is the authority on PR state — the board is not.
        finished_ref = _finished_pr_ref(pr_comments)
        if finished_ref is not None:
            if release_detail is not None:
                release_detail.update({
                    "reason": "pr_finished",
                    "pr": finished_ref,
                })
            return None
        return "active_pr"

    return None


def _finished_pr_ref(pr_comments: list[tuple[int, str]]) -> Optional[str]:
    """The slug of the newest PR in ``pr_comments`` when GitHub says it is
    finished (closed or merged); None when the guard must keep holding.

    The lookup is best-effort by design: with no credential, a private repo
    seen anonymously, a rate limit or a network error the answer is UNKNOWN
    and this returns None — the guard keeps holding, which is the fail-safe
    (the cost of a wrong "finished" is a duplicate worker; the cost of a
    wrong "not finished" is a card parked for the whole window).

    Only the newest comment's PR is consulted: it is the one the prior
    worker actually opened, and a second, older PR in the same thread is
    already covered by that newest one.
    """
    from hermes_cli import kanban_pr_state as prs

    newest = max(pr_comments, key=lambda pair: pair[0])[1]
    ref = prs.parse_pr_url(newest)
    if ref is None:
        return None
    try:
        state = prs.pull_request_state(ref)
    except Exception as exc:  # pragma: no cover - defensive  # health: allow BLE001 -- best-effort by design: an unknown state keeps the guard holding (fail-safe)
        _log.debug("PR state lookup raised for %s: %s", ref.slug, exc)
        return None
    return ref.slug if state == prs.PRState.CLOSED else None


_GUARD_TIME_COLS = {"task_runs": "ended_at", "task_events": "created_at", "task_comments": "created_at"}


def _rows_since(conn: sqlite3.Connection, table: str, task_id: str, since: int, where: str = "", *,
                cols: str = "", strict: bool = False, unreadable: Optional[int] = None) -> Iterator[tuple[int, Any]]:
    """``(epoch, row)`` for ``task_id``'s ``table`` rows timed at/after ``since`` (after, if ``strict``).
    SQLite sorts TEXT above every INTEGER, so the indexed range also returns every text stamp (written
    outside the mutators, #97455); those are decided on their parsed epoch. An unreadable time is
    dropped (never guards or lifts) unless the caller substitutes ``unreadable``."""
    col = _GUARD_TIME_COLS[table]
    sql = f"SELECT {col}{cols} FROM {table} WHERE task_id = ? {where} AND {col} {'>' if strict else '>='} ?"
    for row in conn.execute(sql, (task_id, since)):
        t = _kb._to_epoch(row[0])
        t = unreadable if t is None else t
        if t is not None and (t > since if strict else t >= since):
            yield t, row


def _is_handoff_event(kind: str, payload: Optional[str]) -> bool:
    """Only an ``assigned`` event that moves the card to a DIFFERENT profile is
    a handoff. A no-op re-assign (dev→dev via CLI/dashboard/``reassign
    --reclaim``), an unassign, or the dispatcher's own
    ``kanban.default_assignee`` write would otherwise lift ``active_pr`` for
    the very implementer that opened the PR. Events without ``from`` (written
    before it was recorded) are not trusted as handoffs — fail closed."""
    if kind != "assigned":
        return True
    data = _kb._json_or(payload, {})
    if not isinstance(data, dict) or data.get("source") == "kanban.default_assignee":
        return False
    to = data.get("assignee")
    return bool(to) and "from" in data and data["from"] != to


# Late binding: ``kanban_db`` imports ``kanban_db_dispatch`` at ITS bottom and
# that module imports this one, so the origin namespace is bound here too.
from hermes_cli import kanban_db as _kb
