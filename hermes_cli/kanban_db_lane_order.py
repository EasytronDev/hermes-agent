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

The rule is implemented twice — once in Python, once in SQL — and the SQL is
the one that actually orders the lane, so the two must reject the same
band of timestamps: a row whose age cannot be read keeps its plain priority
and earns no boost. :func:`lane_priority_sql` is that SQL, and it is the
one to change when the rule changes.

The two sides must agree on what a timestamp *means*, not only on which
band it falls in. SQLite's ``CAST`` reads the numeric PREFIX of a string,
so ``'1700000000000abc'`` casts to a plausible millisecond stamp, while
Python's ``int()`` rejects the string outright — and a string that reads
as a plausible stamp is handed the maximum boost and dispatched first. The
clause therefore only reads a timestamp as a number when the whole of it
is one.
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

# Epoch MILLISECONDS and epoch SECONDS share the same column, so the two are
# told apart by magnitude: 1e12 milliseconds is 2001-09-09 while 1e12 seconds
# is the year 33658, so the threshold separates them cleanly for any
# timestamp a board can hold.
MILLISECOND_THRESHOLD = 1_000_000_000_000

# Anything below this is neither plausible seconds nor plausible milliseconds
# and is REJECTED rather than guessed at: 1e9 seconds is 2001-09-09 and 1e9
# milliseconds is 1970-01-12. A timestamp in this band carries no age at
# all, so the card that owns it keeps its plain priority.
MIN_PLAUSIBLE_EPOCH_SECONDS = 1_000_000_000

# What a ``created_at`` column can hold: the kernel writes an integer, but a
# board outside the kernel may write a float or the text of a number, and
# SQLite keeps a text timestamp as text. The helpers below read whatever
# they are given with ``int()``, which rejects what it cannot parse.
StoredTimestamp = Optional[int | float | str]


def normalize_epoch_seconds(value: StoredTimestamp) -> Optional[int]:
    """Return epoch seconds for a stored timestamp, or None when unusable.

    Boards carry epoch **milliseconds** in some rows and epoch **seconds** in
    others, in the same column. Anything at or above
    :data:`MILLISECOND_THRESHOLD` is milliseconds.

    A value that is neither plausible seconds nor plausible milliseconds is
    rejected rather than guessed at: a bogus age would distort the ordering.
    That band is everything below :data:`MIN_PLAUSIBLE_EPOCH_SECONDS`
    (zero, negative and absurdly small stamps included), plus a missing
    value. The SQL in :func:`lane_priority_sql` rejects the very same band,
    so the two never disagree about which rows have a readable age.

    The value is whatever the column holds — an integer, a float, or the
    text a board outside the kernel wrote — so it is read with ``int()``,
    which rejects what it cannot parse.
    """
    if value is None:
        return None
    try:
        raw = int(value)
    except (TypeError, ValueError):
        return None
    if raw < MIN_PLAUSIBLE_EPOCH_SECONDS:
        return None
    if raw >= MILLISECOND_THRESHOLD:
        return raw // 1000
    return raw


def age_seconds(created_at: StoredTimestamp, *, now: Optional[int] = None) -> Optional[float]:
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
    priority: int, created_at: StoredTimestamp, *, now: Optional[int] = None
) -> float:
    """The priority a card is actually dispatched by: ``priority`` plus aging.

    A card with an unreadable age keeps its plain priority (boost 0), so a
    malformed timestamp can never lift a card to the front of the lane.
    """
    return float(priority) + float(aging_points(age_seconds(created_at, now=now)))


def _stamp_text_sql() -> str:
    """The ``created_at`` column as text, trimmed of whitespace.

    The whitespace set is the one Python's ``int()`` strips, so a padded
    number reads the same on both sides.
    """
    whitespace = (9, 10, 11, 12, 13, 32, 133, 160, 5760, 8192, 8232, 8233,
                  8239, 8287, 12288)
    chars = " || ".join(f"char({code})" for code in whitespace)
    return f"TRIM(CAST(created_at AS TEXT), ' ' || {chars})"


def _stamp_body_sql() -> str:
    """The ``created_at`` column as text, without its optional sign."""
    text = _stamp_text_sql()
    return (
        f"CASE WHEN SUBSTR({text}, 1, 1) IN ('+', '-') "
        f"THEN SUBSTR({text}, 2) ELSE {text} END"
    )


def _readable_stamp_sql() -> str:
    """SQL predicate: can this ``created_at`` be read as a timestamp?

    Python reads the column through :func:`normalize_epoch_seconds`, which
    calls ``int()`` and rejects anything it cannot parse. SQLite's
    ``CAST`` is more forgiving — it takes the numeric PREFIX of a string,
    so ``'1700000000000abc'`` casts to a perfectly plausible millisecond
    stamp and would earn the maximum boost. The predicate therefore
    accepts a number, or a string that is a plain integer (an optional
    sign, then digits, with single underscores allowed BETWEEN digits —
    the one form ``int()`` takes that SQLite's own affinity does not).

    Every other text form is rejected, so both sides agree on which rows
    have a readable age.
    """
    body = _stamp_body_sql()
    plain = f"REPLACE({body}, '_', '')"
    return (
        "typeof(created_at) IN ('integer', 'real') OR "
        f"(typeof(created_at) = 'text' AND {plain} <> '' "
        f"AND {plain} NOT GLOB '*[^0-9]*' "
        f"AND {body} NOT GLOB '_*' AND {body} NOT GLOB '*_' "
        f"AND {body} NOT GLOB '*__*')"
    )


def _stamp_sql() -> str:
    """The ``created_at`` column as a raw epoch number.

    A text column loses its digit separators first, so the value matches
    what Python's ``int()`` would make of the same string. The sign is
    kept — ``int()`` reads one too.
    """
    return (
        "CASE WHEN typeof(created_at) = 'text' "
        f"THEN CAST(REPLACE({_stamp_text_sql()}, '_', '') AS INTEGER) "
        "ELSE CAST(created_at AS INTEGER) END"
    )


def lane_priority_sql(now: Optional[int] = None) -> str:
    """The SQL expression for a card's effective priority.

    This is the expression that actually orders the lane, so it has to
    apply the SAME rule as :func:`normalize_epoch_seconds`: the three
    timestamp bands are milliseconds, seconds, and the unusable band
    (missing, zero, negative or absurdly small), and a row in the unusable
    band has no age at all — it keeps its plain priority and earns no
    boost.

    The unusable band is the one that used to be wrong. The clause only
    normalized milliseconds and let everything else through, so a
    ``created_at`` of 0 computed an age of ~57 years, took the maximum
    boost and was dispatched FIRST — the opposite of what this module
    promises. Rejecting the band here, instead of normalizing it and
    letting the cap turn it into a huge age, is what keeps the SQL and
    the Python in agreement.
    """
    current = int(time.time()) if now is None else int(now)
    stamp = _stamp_sql()
    return (
        "CASE "
        f"WHEN NOT ({_readable_stamp_sql()}) "
        f"OR {stamp} < {MIN_PLAUSIBLE_EPOCH_SECONDS} "
        "THEN priority "
        f"WHEN {stamp} >= {MILLISECOND_THRESHOLD} "
        f"THEN priority + {_aging_boost_sql(f'({stamp}) / 1000', current)} "
        f"ELSE priority + {_aging_boost_sql(stamp, current)} "
        "END"
    )


def _aging_boost_sql(epoch_seconds: str, current: int) -> str:
    """The capped aging boost for a row whose age is ``current - epoch_seconds``."""
    return (
        f"MIN({AGING_MAX_POINTS}, MAX(0, ({current} - {epoch_seconds}) "
        f"* {AGING_POINTS_PER_HOUR} / 3600))"
    )


def lane_order_clause(now: Optional[int] = None) -> str:
    """The ``ORDER BY`` fragment that dispatches by effective priority.

    Aging is applied in SQL so the whole lane is ordered in one pass. The
    expression comes from :func:`lane_priority_sql`, which mirrors
    :func:`aging_points` and :func:`normalize_epoch_seconds`: milliseconds
    are divided out, the wait is counted in hours, the boost is capped, and
    a timestamp with no readable age earns no boost at all.
    """
    return "ORDER BY (" + lane_priority_sql(now) + ") DESC, created_at ASC"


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
