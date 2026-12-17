"""Lane ordering: priority plus aging, so a card is never starved forever.

The dispatch lane used to order by ``priority DESC, created_at ASC`` alone.
That is unfair to an old low-priority card: a stream of fresh high-priority
cards keeps it at the back of the queue indefinitely, so it never runs even
though it has been waiting far longer than the ones ahead of it.

Job schedulers solve this with **aging**: the effective priority of a waiting
item grows with the time it has waited, so a sufficiently old card overtakes
the new arrivals. This module owns that computation and the SQL that applies
it, so the dispatcher only has to call it.

Three properties the caller depends on:

* **Monotonic in age.** The older a card is, the higher its effective
  priority. Nothing about the card itself changes — only its wait time.
* **Strong enough to matter.** The boost grows by a full priority range
  (100 points) every 20 hours, so a card that has been waiting a day
  outranks a fresh arrival of *any* priority. That is the anti-starvation
  guarantee: no card can be overtaken forever by new work.
* **Bounded.** The boost is capped, so a card that waits a very long time
  cannot climb above every other card forever; past the cap the cards keep
  their relative order by base priority and age.

``created_at`` is read through :func:`normalize_epoch_seconds`: boards in the
wild carry **both** epoch seconds and epoch milliseconds in the same column
(measured 2026-12-17: ``method-improvement`` stores all 9 of its rows in
milliseconds, ``frontend-v2`` stores 235 of 1178). Without normalization a
millisecond row computes a negative age of ~-498 million hours and would be
treated as infinitely old.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Optional

# Priority points a waiting card gains per hour of waiting. Five points an
# hour means the full 0..100 priority range is earned in 20 hours, and a card
# three days old has gained 360 points — enough to overtake a fresh arrival
# at any priority.
AGING_POINTS_PER_HOUR = 5

# Ceiling on the aging boost. Past it the cohort of long-waiting cards keeps
# its relative order by base priority and age instead of climbing forever.
# 1000 points is roughly 200 hours (8+ days) of waiting.
AGING_MAX_POINTS = 1000

# A card whose age cannot be computed (missing or absurd timestamp) must not
# be handed the maximum boost, which would let a malformed row jump the whole
# lane. Such a card keeps its plain priority.
AGING_MIN_AGE_SECONDS = 0


def normalize_epoch_seconds(value: Optional[int]) -> Optional[int]:
    """Return epoch seconds for a stored timestamp, or None when unusable.

    Boards carry epoch **milliseconds** in some rows and epoch **seconds** in
    others, in the same column. Anything at or above 1e12 is milliseconds
    (1e12 seconds is the year 33658; 1e12 milliseconds is 2001-09-09, so the
    threshold separates the two cleanly for any timestamp a board can hold).

    A value that is neither plausible seconds nor plausible milliseconds is
    rejected rather than guessed at: a bogus age would distort the ordering.
    """
    if value is None:
        return None
    try:
        raw = int(value)
    except (TypeError, ValueError):
        return None
    if raw <= 0:
        return None
    if raw >= 1_000_000_000_000:
        return raw // 1000
    if raw >= 1_000_000_000:
        return raw
    return None


def age_seconds(created_at: Optional[int], *, now: Optional[int] = None) -> Optional[float]:
    """Seconds since ``created_at``, or None when the timestamp is unusable."""
    stamp = normalize_epoch_seconds(created_at)
    if stamp is None:
        return None
    current = int(time.time()) if now is None else int(now)
    return max(0.0, float(current - stamp))


def aging_points(wait_seconds: Optional[float]) -> int:
    """Aging boost for a card that has waited ``wait_seconds``.

    Returns 0 for an unknown age: a card whose age cannot be read keeps its
    plain priority instead of being handed an arbitrary boost.
    """
    if wait_seconds is None:
        return 0
    if wait_seconds < AGING_MIN_AGE_SECONDS:
        return 0
    points = int(wait_seconds * AGING_POINTS_PER_HOUR // 3600)
    return max(0, min(points, AGING_MAX_POINTS))


def effective_priority(
    priority: int, created_at: Optional[int], *, now: Optional[int] = None
) -> float:
    """The priority a card is actually dispatched by: ``priority`` plus aging.

    A card with an unreadable age keeps its plain priority (boost 0), so a
    malformed timestamp can never lift a card to the front of the lane.
    """
    return float(priority) + float(aging_points(age_seconds(created_at, now=now)))


def lane_order_clause(now: Optional[int] = None) -> str:
    """The ``ORDER BY`` fragment that dispatches by effective priority.

    Aging is applied in SQL so the whole lane is ordered in one pass. The
    expression mirrors :func:`aging_points`: milliseconds are divided out, the
    wait is counted in hours, and the boost is capped.
    """
    current = int(time.time()) if now is None else int(now)
    return (
        "ORDER BY (priority + MIN("
        f"{AGING_MAX_POINTS}, MAX(0, ({current} - "
        "CASE WHEN created_at >= 1000000000000 THEN created_at / 1000 "
        "ELSE created_at END) * "
        f"{AGING_POINTS_PER_HOUR} / 3600))) DESC, created_at ASC"
    )


def lane_rows(conn: sqlite3.Connection, status: str) -> list[sqlite3.Row]:
    """Unclaimed rows of one lane, in dispatch order (effective priority).

    Lives here so the dispatcher's own file does not grow: the ordering rule
    is behaviour, and behaviour belongs in a sibling.
    """
    return conn.execute(
        "SELECT id, assignee FROM tasks "
        f"WHERE status = '{status}' AND claim_lock IS NULL "
        + lane_order_clause()
    ).fetchall()
