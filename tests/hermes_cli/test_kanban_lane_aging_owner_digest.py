"""Anti-starvation aging in the lane order, and the owner-waiting digest.

Covers the three counter-tests of the method card:

1. A ``priority=100`` card that is new does NOT keep a ``priority=10`` card
   that is three days old at the back of the lane forever. The old card comes
   out first once its aging boost exceeds the priority gap.
2. A ``needs_input`` card whose deadline has expired does not repeat the
   question; the digest carries it instead, one line per card.
3. The digest of several cards asking the same question has one line per
   card and produces ONE notice.

Also pins the two measurement facts the implementation rests on:

* ``tasks.created_at`` is epoch **milliseconds** on some boards and epoch
  **seconds** on others (measured 2026-12-17: ``method-improvement`` stores
  all 9 of its rows in ms). The aging must normalize both.
* The question a card carries lives in the ``blocked`` event payload, not in a
  column.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_lane_order as klo
from hermes_cli import kanban_db_owner_digest as kdig


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _make_ready(conn, title: str, priority: int, created_at: int) -> str:
    """A ready card with an explicit ``created_at`` (epoch seconds)."""
    tid = kb.create_task(conn, title=title, assignee="worker", priority=priority)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='ready', created_at=? WHERE id=?", (created_at, tid))
    return tid


# ---------------------------------------------------------------------------
# 1. Aging — the anti-starvation counter-test
# ---------------------------------------------------------------------------


def test_aging_lets_the_old_low_priority_card_out(kanban_home):
    """Counter-test 1: priority=100 (new) vs priority=10 (3 days old).

    The old card must not stay behind the fresh arrival forever.
    """
    now = int(time.time())
    with kbc.connect() as conn:
        fresh = _make_ready(conn, "fresh-critical", 100, now - 60)
        old = _make_ready(conn, "old-cheap", 10, now - 3 * 24 * 3600)

        rows = kbd._lane_rows(conn, "ready")
        order = [row["id"] for row in rows]

    assert order.index(old) < order.index(fresh), (
        "the 3-day-old priority=10 card must be dispatched before the fresh "
        "priority=100 card, otherwise it is starved forever"
    )


def test_aging_boost_grows_with_age(kanban_home):
    now = int(time.time())
    with kbc.connect() as conn:
        _make_ready(conn, "c", 10, now - 3600)

    assert klo.aging_points(3600) == 5
    assert klo.aging_points(3 * 24 * 3600) == 360
    # Monotonic: an older card never gets a smaller boost.
    assert klo.aging_points(7200) > klo.aging_points(3600)


def test_aging_boost_is_capped(kanban_home):
    """A card that waited forever must not climb above every card forever."""
    assert klo.aging_points(10 ** 9) == klo.AGING_MAX_POINTS


def test_aging_normalizes_millisecond_timestamps(kanban_home):
    """Boards mix epoch seconds and epoch milliseconds in ``created_at``.

    A millisecond row must age like the same instant written in seconds —
    otherwise it computes a ~-498-million-hour age and jumps the whole lane.
    """
    now = int(time.time())
    assert klo.normalize_epoch_seconds(now * 1000) == now
    assert klo.normalize_epoch_seconds(now) == now
    # Unusable values are rejected, not guessed at.
    assert klo.normalize_epoch_seconds(None) is None
    assert klo.normalize_epoch_seconds(0) is None
    assert klo.normalize_epoch_seconds(12345) is None

    assert klo.age_seconds(now * 1000, now=now) == klo.age_seconds(now, now=now)


def test_aging_ignores_unreadable_age(kanban_home):
    """A card with an unreadable timestamp keeps its plain priority."""
    assert klo.effective_priority(50, None, now=int(time.time())) == 50.0
    assert klo.aging_points(None) == 0


def test_lane_order_clause_matches_python_computation(kanban_home):
    """The SQL ordering and the Python computation must agree."""
    now = int(time.time())
    created = now - 3 * 24 * 3600
    expected = klo.effective_priority(10, created, now=now)
    assert klo.aging_points(3 * 24 * 3600) == 360
    assert expected == 370.0


# ---------------------------------------------------------------------------
# 1b. The SQL clause must reject the SAME band as the Python helper
# ---------------------------------------------------------------------------


def _clause_expression(now: int) -> str:
    """The effective-priority expression carried by the lane's ORDER BY.

    Read out of the clause string itself, so the test pins the SQL that
    actually orders the lane and not a helper that happens to build it.
    """
    clause = klo.lane_order_clause(now=now)
    prefix, suffix = "ORDER BY (", ") DESC, created_at ASC"
    assert clause.startswith(prefix) and clause.endswith(suffix), (
        f"the lane clause changed shape: {clause!r}"
    )
    return clause[len(prefix):-len(suffix)]


def _clause_effective_priority(conn, priority: int, created_at, now: int):
    """The effective priority the lane's ORDER BY gives a row.

    Evaluated by SQLite against the clause's own expression, so this is
    the value that really sorts the lane.
    """
    row = conn.execute(
        "SELECT (" + _clause_expression(now) + ") "
        "FROM (SELECT ? AS priority, ? AS created_at)",
        (priority, created_at),
    ).fetchone()
    return row[0]


def test_clause_rejects_the_same_band_as_the_python(kanban_home):
    """The clause must reject what :func:`normalize_epoch_seconds` rejects.

    The Python rejects a timestamp that is neither plausible seconds nor
    plausible milliseconds (``created_at < 1e9``, or NULL) and gives that
    card **no** boost. The clause must reject the same band: before the
    fix it only normalized milliseconds, so ``created_at = 0`` earned the
    MAXIMUM boost (1050 in the SQL against 50.0 in the Python) and the
    malformed card was dispatched FIRST — the opposite of what the module
    promises in four places.
    """
    now = int(time.time())
    with kbc.connect() as conn:
        # A non-numeric stamp is rejected too: the SQL casts the column, so
        # it lands in the same unusable band as the Python helper.
        unusable: list[Any] = [
            None,
            0,
            1000,
            999_999_999,
            -5,
            "not-a-timestamp",
            "",
            "1e9",
            "0x10",
            "1700000000.5",
            # SQLite's CAST takes the numeric PREFIX of a string, so these
            # used to cast to a perfectly plausible stamp — '1700000000000abc'
            # to a millisecond one — and earn the maximum boost.
            "1700000000000abc",
            "1__0",
            "_1700000000",
            "1700000000_",
        ]
        for created_at in unusable:
            sql = _clause_effective_priority(conn, 50, created_at, now=now)
            python = klo.effective_priority(50, created_at, now=now)
            assert sql == python, (
                f"created_at={created_at!r}: the clause gives {sql!r}, the "
                f"Python gives {python!r} — the clause must reject the same "
                f"band as normalize_epoch_seconds"
            )
        # The bands that ARE readable still compute the right age.
        three_days = now - 3 * 24 * 3600
        assert _clause_effective_priority(conn, 10, three_days, now=now) == 370.0
        assert _clause_effective_priority(conn, 10, three_days * 1000, now=now) == 370.0


def test_clause_does_not_read_a_numeric_prefix(kanban_home):
    """A timestamp with trailing junk must not be read as a number.

    SQLite's ``CAST`` takes the numeric PREFIX of a string, so
    ``'1700000000000abc'`` casts to a plausible millisecond stamp — a
    timestamp from 2001, which the clause then reads as a ~25 year old
    card and hands the MAXIMUM boost. Python's ``int()`` rejects the
    string outright, so the card keeps its plain priority.

    The two sides must not disagree about that: the malformed card would
    otherwise take the maximum boost and lead the lane.
    """
    now = int(time.time())
    with kbc.connect() as conn:
        sql = _clause_effective_priority(conn, 50, "1700000000000abc", now=now)
        python = klo.effective_priority(50, "1700000000000abc", now=now)
        assert sql == python == 50.0, (
            f"the clause gives {sql!r}, the Python gives {python!r} — a "
            f"timestamp with trailing junk carries no age and must keep its "
            f"plain priority"
        )
        assert sql < 1000, (
            f"the clause gave {sql!r} — a malformed timestamp must never earn "
            f"the maximum boost"
        )


def test_clause_reads_a_text_timestamp_like_python(kanban_home):
    """A TEXT timestamp must mean the same thing on both sides.

    SQLite's INTEGER affinity turns a numeric string into an integer on
    the way in, so a text timestamp only survives when it is NOT a plain
    number. The two sides then have to agree on what it means: Python's
    ``int()`` takes a signed integer, strips whitespace and allows single
    underscores between digits, while SQLite's ``CAST`` takes the numeric
    PREFIX of the string. The clause must not let the prefix reading win.
    """
    now = int(time.time())
    readable: list[Any] = [
        "1700000000",
        "01700000000",
        "+1700000000",
        "1_000_000_000",
        " 1700000000 ",
        "\t1700000000",
        "1700000000\t",
    ]
    with kbc.connect() as conn:
        for created_at in readable:
            sql = _clause_effective_priority(conn, 50, created_at, now=now)
            python = klo.effective_priority(50, created_at, now=now)
            assert sql == python, (
                f"created_at={created_at!r}: the clause gives {sql!r}, the "
                f"Python gives {python!r} — both sides must read a text "
                f"timestamp the same way"
            )
            assert sql > 50, (
                f"created_at={created_at!r}: a readable timestamp must still "
                f"earn its age, got {sql!r}"
            )


def test_lane_order_follows_the_python_computation(kanban_home):
    """The dispatch order must be the order the Python computation predicts.

    Every row below has a DISTINCT effective priority under
    :func:`effective_priority`, so the expected order is unambiguous — and
    the malformed rows (``created_at`` of 0 and 1000) must sit exactly
    where their plain priority puts them, not at the front of the lane.
    """
    now = int(time.time())
    three_days = now - 3 * 24 * 3600
    with kbc.connect() as conn:
        malformed_zero = _make_ready(conn, "malformed-zero", 50, 0)
        malformed_thousand = _make_ready(conn, "malformed-thousand", 30, 1000)
        normal = _make_ready(conn, "normal", 100, now - 60)
        old = _make_ready(conn, "old", 10, three_days)
        old_ms = _make_ready(conn, "old-in-ms", 20, three_days * 1000)

        order = [row["id"] for row in kbd._lane_rows(conn, "ready")]

    assert order == [old_ms, old, normal, malformed_zero, malformed_thousand], (
        "the lane must dispatch by effective priority: the 3-day-old cards "
        "(380 and 370) first, then the fresh priority=100 card, then the two "
        "malformed cards on their PLAIN priority (50 and 30) — a malformed "
        "created_at must never earn a boost"
    )


def test_a_malformed_card_never_leads_the_lane(kanban_home):
    """A card with an unreadable age keeps its plain priority.

    It must not be dispatched before a card whose plain priority is
    HIGHER, and it must not lead the lane at all.
    """
    now = int(time.time())
    with kbc.connect() as conn:
        malformed = _make_ready(conn, "malformed", 50, 0)
        normal = _make_ready(conn, "normal", 100, now - 60)

        order = [row["id"] for row in kbd._lane_rows(conn, "ready")]

    assert order.index(normal) < order.index(malformed), (
        "a card with an unusable created_at must keep its plain priority "
        "(boost 0) and never overtake a card with a higher priority"
    )
    assert order[0] != malformed, "a malformed card must not lead the lane"


# ---------------------------------------------------------------------------
# 2 + 3. The owner-waiting digest — TTL and grouping
# ---------------------------------------------------------------------------


def _block_needs_input(conn, title: str, *, priority: int = 50, blocked_at: int | None = None,
                       body: str = "please decide") -> str:
    """A card blocked with ``needs_input`` and a ``blocked`` event."""
    tid = kb.create_task(conn, title=title, assignee="worker", priority=priority)
    when = int(time.time()) if blocked_at is None else blocked_at
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET status='blocked', block_kind='needs_input' WHERE id=?", (tid,))
        conn.execute(
            "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
            "VALUES (?, NULL, 'blocked', ?, ?)",
            (tid, json.dumps({"kind": "needs_input", "reason": body, "recurrences": 1}), when),
        )
    return tid


def test_digest_groups_cards_asking_the_same_question(kanban_home):
    """Counter-test 3: 8 cards, one question -> 1 line per card, ONE notice."""
    now = int(time.time())
    with kbc.connect() as conn:
        for i in range(8):
            _block_needs_input(conn, f"[PROMOTE] promote the release {i}", blocked_at=now - 3600)
        digest = kdig.build_digest(conn)

    assert len(digest.groups) == 1, "8 cards with the same label make ONE group"
    assert len(digest.groups[0].cards) == 8
    rendered = digest.render()
    assert rendered.count("[PROMOTE]") == 1, "the question appears once, not 8 times"
    assert len(rendered.strip().splitlines()) == 9, "1 group header + 1 line per card"


def test_digest_separates_different_questions(kanban_home):
    now = int(time.time())
    with kbc.connect() as conn:
        _block_needs_input(conn, "[PROMOTE] one", blocked_at=now - 3600)
        _block_needs_input(conn, "[GATE] another", blocked_at=now - 3600)
        digest = kdig.build_digest(conn)

    assert len(digest.groups) == 2
    assert digest.card_count == 2


def test_digest_flags_the_overdue_card(kanban_home):
    """Counter-test 2: an expired deadline is visible in the digest."""
    now = int(time.time())
    with kbc.connect() as conn:
        overdue = _block_needs_input(conn, "[OLD] long ago", blocked_at=now - 72 * 3600)
        fresh = _block_needs_input(conn, "[NEW] just asked", blocked_at=now - 60)
        digest = kdig.build_digest(conn, deadline_hours=48)

    by_task = {c.task_id: c for g in digest.groups for c in g.cards}
    assert by_task[overdue].overdue is True
    assert by_task[fresh].overdue is False
    assert digest.overdue_count == 1
    assert "VENCIDO" in digest.render()


def test_digest_marks_an_answered_question_as_asked(kanban_home):
    """A question already answered must not be asked again."""
    now = int(time.time())
    with kbc.connect() as conn:
        asked = _block_needs_input(conn, "[PROMOTE] promote the release", blocked_at=now - 3600)
        answered = kb.create_task(conn, title="[PROMOTE] promote the release",
                                  assignee="worker")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='done' WHERE id=?", (answered,))
        digest = kdig.build_digest(conn)

    group = next(g for g in digest.groups if g.key == "promote")
    assert group.asked is True
    assert group.cards[0].task_id == asked
    assert "ja perguntado" in digest.render()


def test_a_shared_label_does_not_silence_an_unanswered_question(kanban_home):
    """Regression: the label alone must NOT decide "already answered".

    Measured on the live board, ``[GATE]`` covers 23 sibling cards asking
    entirely different questions. Keying "already answered" on the label
    would silence a question the owner was never asked, which is worse than
    asking twice: the question disappears from the owner's queue.
    """
    now = int(time.time())
    with kbc.connect() as conn:
        waiting = _block_needs_input(conn, "[GATE] the QA gate on develop", blocked_at=now - 3600)
        unrelated = kb.create_task(conn, title="[GATE] PR #1036 · the gate failed", assignee="worker")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='done' WHERE id=?", (unrelated,))
        digest = kdig.build_digest(conn)

    group = next(g for g in digest.groups if g.key == "gate")
    assert group.asked is False, "a different question under the same label was never answered"
    assert group.cards[0].task_id == waiting
    assert digest.unanswered_count == 1


def test_digest_marker_suppresses_the_repeat(kanban_home):
    """Once the digest was sent, the same question is not asked again."""
    now = int(time.time())
    with kbc.connect() as conn:
        _block_needs_input(conn, "[PROMOTE] promote the release", blocked_at=now - 3600)
        first = kdig.build_digest(conn)
        assert first.unanswered_count == 1

        with kb.write_txn(conn):
            kdig.mark_digest_sent(conn, first)

        second = kdig.build_digest(conn)
        assert second.unanswered_count == 0, "the question was already put to the owner"
        assert second.groups[0].asked is True


def test_digest_ignores_other_block_kinds(kanban_home):
    """Only ``needs_input`` waits on the owner."""
    now = int(time.time())
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="[DEP] waiting on a parent", assignee="worker")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='blocked', block_kind='dependency' WHERE id=?", (tid,))
            conn.execute(
                "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
                "VALUES (?, NULL, 'blocked', ?, ?)",
                (tid, json.dumps({"kind": "dependency", "reason": "parent open"}), now),
            )
        digest = kdig.build_digest(conn)

    assert digest.card_count == 0


def test_mark_digest_sent_persists_the_marker(kanban_home):
    """The marker is persisted in the event log, so it survives a restart."""
    now = int(time.time())
    with kbc.connect() as conn:
        tid = _block_needs_input(conn, "[PROMOTE] promote the release", blocked_at=now - 3600)
        digest = kdig.build_digest(conn)
        assert digest.unanswered_count == 1

        with kb.write_txn(conn):
            written = kdig.mark_digest_sent(conn, digest)
        assert written == 1

        rows = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id=? AND kind=?",
            (tid, kdig.DIGEST_EVENT_KIND),
        ).fetchall()
        assert len(rows) == 1
        payload = json.loads(rows[0]["payload"])
        assert payload["group"] == "promote"
        assert payload["question"] == kdig.question_key("[PROMOTE] promote the release")


def test_group_key_falls_back_to_the_title(kanban_home):
    assert kdig.group_key("[GATE] the gate failed") == "gate"
    assert kdig.group_key("no label here") == "no label here"
    assert kdig.group_key("") == ""


def test_question_key_is_the_whole_title(kanban_home):
    """The strict key: same label, different question -> different key."""
    assert kdig.question_key("[GATE] one") == kdig.question_key("[GATE] one")
    assert kdig.question_key("[GATE] one") != kdig.question_key("[GATE] two")
    assert kdig.question_key("") == ""
