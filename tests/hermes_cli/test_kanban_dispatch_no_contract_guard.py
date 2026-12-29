"""The dispatcher must not DISPATCH a card that carries no execution contract.

Incident class (measured 2026-11-10, board ``strategy-processor-sprint``):
a probe card was created with an empty ``body`` and an empty ``created_by``;
the script that created it died, and the card was left ``running`` with a
dead claim lock. 900 s later the TTL reclaim put it back in ``ready`` — and
the very next dispatcher tick CLAIMED it and SPAWNED a worker on it. Three
workers of the ``default`` profile (its whole 3/3 lane) burned on cards
whose empty body gave the worker nothing to execute.

The fix is NOT "stop reclaiming" — the reclaim is what stops a card from
staying stuck forever when its worker dies. The fix is:

    reclaim, but do not DISPATCH a card with no contract.

The discriminator is the CONJUNCTION: no body AND no provenance. The
provenance axis only holds because the CREATION path records one — a card
created through the public API without a body still carries its author, so
it is a card with a (short) contract, not a probe. These tests measure:

1. a REAL card whose worker dies is still reclaimed and returns to the queue
   with its body intact;
2. a PROBE card (body empty AND created_by empty) is reclaimed — its lock
   does not dangle — but never gains a worker, by ANY path (the dispatcher
   AND the manual claim);
3. a card created through the public API WITHOUT a body still gains a worker
   (the guard must not describe the API's default);
4. a LEGACY board (a reduced schema that predates the provenance column)
   keeps dispatching — the guard must not brick it.
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_contract as kbcn
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """An isolated board — never the live board (the incident came from
    creating probe cards on the live board).

    The isolation has to be explicit: a worker process inherits
    ``HERMES_KANBAN_DB`` (which pins the LIVE board) and
    ``HERMES_DELEGATED_CHILD_CONTEXT`` (which makes the kanban layer refuse
    every mutation). Both are unset here, so ``kb.init_db()`` creates a fresh
    board under the temporary ``HERMES_HOME`` and the test can never touch
    production.
    """
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_WORKSPACES_ROOT", raising=False)
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _make_probe_card(
    conn: sqlite3.Connection, *, title: str = "probe", assignee: str = "default",
) -> str:
    """Create a card with NO execution contract — body empty AND created_by empty.

    Inserted with raw SQL on purpose: that is how the incident card was made
    (a script writing straight into the board), and it is the case the
    dispatcher-side guard has to cover — a creation-time guard alone would not
    see it.
    """
    now = int(time.time())
    task_id = f"t_probe_{now}_{id(conn) % 100000}"
    conn.execute(
        "INSERT INTO tasks (id, title, body, assignee, status, priority, created_by, "
        "                    created_at, workspace_kind) "
        "VALUES (?, ?, '', ?, 'ready', 0, '', ?, 'scratch')",
        (task_id, title, assignee, now),
    )
    conn.commit()
    return task_id


def _expire_claim(conn: sqlite3.Connection, task_id: str) -> None:
    """Age the card's claim lock past the TTL, exactly as a dead worker would."""
    conn.execute(
        "UPDATE tasks SET claim_expires = ?, worker_pid = NULL WHERE id = ?",
        (int(time.time()) - 100, task_id),
    )
    conn.commit()


def _row(conn: sqlite3.Connection, task_id: str):
    return conn.execute(
        "SELECT status, claim_lock, claim_expires, body, created_by, worker_pid "
        "FROM tasks WHERE id = ?", (task_id,)).fetchone()


# ---------------------------------------------------------------- STEP 2.1
def test_real_card_with_dead_worker_is_still_reclaimed_and_requeued(
    kanban_home, all_assignees_spawnable,
):
    """(a) The reclaim machinery is NOT disabled by the no-contract guard.

    A REAL card (body present) whose worker dies is reclaimed by the TTL and
    goes back in ``ready`` with its body intact — and the next tick spawns it
    again. This is the behaviour the incident's reclaim saved, and the guard
    must not cost it.
    """
    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn, title="real work", body="do the actual thing",
            assignee="alice", created_by="operator",
        )
        assert kb.claim_task(conn, tid) is not None
        _expire_claim(conn, tid)

        # The reclaim: the dead lock is released, the card is back in the queue.
        assert kb.release_stale_claims(conn) == 1
        row = _row(conn, tid)
        assert row["status"] == "ready"
        assert row["claim_lock"] is None
        assert row["claim_expires"] is None
        # The contract survived the reclaim untouched.
        assert row["body"] == "do the actual thing"

        # And the card still gets a worker on the next tick.
        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 4242)
        assert any(r[0] == tid for r in result.spawned)
    finally:
        conn.close()


# ---------------------------------------------------------------- STEP 2.2
def test_probe_card_is_reclaimed_but_never_gains_a_worker(
    kanban_home, all_assignees_spawnable,
):
    """(b) A PROBE card is reclaimed (no dangling lock) but gains NO worker.

    This is the incident, reproduced end to end: create the card, leave it
    ``running`` with a dead lock, let the TTL expire, and let the dispatcher
    tick. The reclaim must happen — otherwise the card is a ghost that stays
    ``running`` forever — but the tick must not spawn a worker for it.
    """
    conn = kbc.connect()
    try:
        tid = _make_probe_card(conn)

        # --- the incident's own shape: the card is RUNNING with a dead lock ---
        conn.execute(
            "UPDATE tasks SET status = 'running', claim_lock = 'probehost:1', "
            "                   claim_expires = ?, worker_pid = NULL WHERE id = ?",
            (int(time.time()) + 900, tid),
        )
        conn.commit()

        # The lock ages out.
        _expire_claim(conn, tid)

        spawned: list = []
        result = kbd.dispatch_once(
            conn,
            spawn_fn=lambda task, *a, **k: (spawned.append(task.id), 4242)[1],
        )

        # (b1) NO worker was spawned for the probe card.
        assert spawned == []
        assert not any(r[0] == tid for r in result.spawned)

        # (b2) The reclaim DID happen: the lock is gone, so the card is not a
        # ghost stuck in 'running' forever.
        row = _row(conn, tid)
        assert row["claim_lock"] is None
        assert row["claim_expires"] is None
        assert row["status"] == "ready"

        # (b3) The dispatcher reports it in its own bucket and left an event.
        assert tid in result.skipped_no_contract
        events = conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ? AND kind = 'skipped_no_contract'",
            (tid,),
        ).fetchall()
        assert len(events) == 1
    finally:
        conn.close()


# ---------------------------------------------------------------- STEP 2.2b
def test_probe_card_is_never_claimed_even_on_the_first_tick(
    kanban_home, all_assignees_spawnable,
):
    """(b') The guard fires BEFORE the claim, so a probe card never even
    becomes ``running``.

    The barrier sits in front of the claim on purpose: an unclaimed card has
    no lock to dangle, so there is nothing for the reclaim to clean up and
    nothing for the kernel to block afterwards.
    """
    conn = kbc.connect()
    try:
        tid = _make_probe_card(conn)
        spawned: list = []
        result = kbd.dispatch_once(
            conn,
            spawn_fn=lambda task, *a, **k: (spawned.append(task.id), 4242)[1],
        )
        assert spawned == []
        assert tid in result.skipped_no_contract
        row = _row(conn, tid)
        assert row["status"] == "ready"
        assert row["claim_lock"] is None
        # No run was ever opened for it.
        runs = conn.execute(
            "SELECT COUNT(*) FROM task_runs WHERE task_id = ?", (tid,)).fetchone()[0]
        assert runs == 0
    finally:
        conn.close()


# ------------------------------------------------------- the manual claim
def test_the_manual_claim_refuses_a_card_with_no_contract(
    kanban_home, all_assignees_spawnable,
):
    """(c) ``hermes kanban claim`` is covered by the SAME guard.

    The dispatcher-side barrier sits in front of the dispatcher's own claim,
    but the manual claim path reaches ``claim_task`` directly. Without the
    guard there, "never becomes a worker" was FALSE: the card was refused by
    the dispatcher and claimable by hand.
    """
    conn = kbc.connect()
    try:
        tid = _make_probe_card(conn)
        assert kb.claim_task(conn, tid) is None
        row = _row(conn, tid)
        assert row["status"] == "ready"
        assert row["claim_lock"] is None
        # The refusal is on the board, with the reason.
        events = conn.execute(
            "SELECT kind, payload FROM task_events "
            "WHERE task_id = ? AND kind = 'claim_rejected'", (tid,)).fetchall()
        assert len(events) == 1
        assert "no_execution_contract" in events[0]["payload"]
    finally:
        conn.close()


def test_the_manual_claim_still_claims_a_card_with_a_contract(
    kanban_home, all_assignees_spawnable,
):
    """The control: the claim guard refuses the PROBE class, not every card."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="real work", assignee="alice")
        assert kb.claim_task(conn, tid) is not None
        assert _row(conn, tid)["status"] == "running"
    finally:
        conn.close()


# ---------------------------------------------------- the API's own default
def test_a_card_created_through_the_api_without_a_body_still_spawns(
    kanban_home, all_assignees_spawnable,
):
    """(d) A card created through the PUBLIC API without a body DISPATCHES.

    This is the regression the first round of this PR shipped: the
    discriminator described the API's default (``body`` and ``created_by``
    both default to ``None``), so every card created without a body sat in
    ``skipped_no_contract`` FOREVER — 17 ids of the repo's own suite failed
    on the head and passed on the base.

    The fix is that the API records the PROVENANCE of every card it creates,
    so "no body" is a short contract, not the absence of one.
    """
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="a", assignee="alice")
        assert _row(conn, tid)["body"] is None
        assert _row(conn, tid)["created_by"] == kbcn.DEFAULT_CREATOR

        spawned: list = []
        result = kbd.dispatch_once(
            conn,
            spawn_fn=lambda task, *a, **k: (spawned.append(task.id), 4242)[1],
        )
        assert spawned == [tid]
        assert tid not in result.skipped_no_contract
    finally:
        conn.close()


def test_a_card_created_through_the_api_always_carries_provenance(
    kanban_home, all_assignees_spawnable,
):
    """The API records the author even when the caller names none.

    ``created_by`` is the PROVENANCE axis of the discriminator: without it, a
    card with no body and no author is indistinguishable from a probe card
    written straight into the board by SQL.
    """
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="has a body", body="the spec", assignee="alice")
        assert _row(conn, tid)["created_by"] == kbcn.DEFAULT_CREATOR

        spawned: list = []
        result = kbd.dispatch_once(
            conn,
            spawn_fn=lambda task, *a, **k: (spawned.append(task.id), 4242)[1],
        )
        assert spawned == [tid]
        assert tid not in result.skipped_no_contract
    finally:
        conn.close()


# ---------------------------------------------------------------- STEP 2.3
def test_legacy_no_body_cards_still_spawn(
    kanban_home, all_assignees_spawnable,
):
    """(e) ZERO legacy cards are affected.

    The 74 no-body cards on the ``default`` board all carry a ``created_by``:
    they are legitimate cards whose body was never filled in. The guard must
    not touch them, or it would stop 74 real cards from ever running.
    """
    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn, title="legacy no-body card", body=None,
            assignee="alice", created_by="operator",
        )
        assert _row(conn, tid)["body"] is None
        assert _row(conn, tid)["created_by"] == "operator"

        spawned: list = []
        result = kbd.dispatch_once(
            conn,
            spawn_fn=lambda task, *a, **k: (spawned.append(task.id), 4242)[1],
        )
        assert spawned == [tid]
        assert tid not in result.skipped_no_contract
    finally:
        conn.close()


def test_a_legacy_reduced_schema_board_keeps_dispatching(
    kanban_home, all_assignees_spawnable,
):
    """(f) A LEGACY board (a reduced schema) must not be bricked.

    ``_migrate_add_optional_columns`` adds ``body``/``created_by`` to a board
    that an external harness seeded with a reduced schema — as NULL, for
    every row that already existed. Without the backfill, the guard would
    refuse EVERY row of that board: the whole board would be stuck.
    """
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="legacy row", assignee="alice")
        # Make the board look like a reduced-schema one: the provenance column
        # is gone, so the migration has to add it (and rescue the rows).
        conn.execute("ALTER TABLE tasks DROP COLUMN body")
        conn.execute("ALTER TABLE tasks DROP COLUMN created_by")
        conn.commit()
    finally:
        conn.close()

    kb.init_db()  # always re-runs the additive migration pass

    conn = kbc.connect()
    try:
        assert _row(conn, tid)["created_by"] == kbcn.LEGACY_CREATOR
        spawned: list = []
        result = kbd.dispatch_once(
            conn,
            spawn_fn=lambda task, *a, **k: (spawned.append(task.id), 4242)[1],
        )
        assert spawned == [tid]
        assert tid not in result.skipped_no_contract
    finally:
        conn.close()


# ---------------------------------------------------------------- telemetry
def test_the_refusal_is_visible_to_the_dispatcher_telemetry(
    kanban_home, all_assignees_spawnable,
):
    """The dispatcher REPORTS the refusal in its own result bucket.

    The telemetry route is the ``DispatchResult`` field, not
    ``describe_suppression`` — that function belongs to the memory-pressure
    gauge, which a sibling card is changing in this same file.
    """
    conn = kbc.connect()
    try:
        tid = _make_probe_card(conn)
        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 4242)
        assert tid in result.skipped_no_contract
        # The bucket is on the result object the daemon and the CLI both read.
        assert isinstance(result.skipped_no_contract, list)
    finally:
        conn.close()


def test_the_suppression_line_names_the_no_contract_hold(
    kanban_home, all_assignees_spawnable,
):
    """The "dispatcher stuck" warning must NAME the hold.

    A board whose only ready card is a probe used to report "spawnable" and
    raise a permanent warning that pointed at the venv/PATH/credentials of the
    host instead of at the card. The suppression line is what names the cause.
    """
    conn = kbc.connect()
    try:
        tid = _make_probe_card(conn)
        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 4242)
        line = kbd.describe_suppression([result])
        assert "skipped_no_contract=1" in line
        assert tid not in line  # the line counts, the board names the card
    finally:
        conn.close()


def test_the_cli_json_names_the_no_contract_hold(
    kanban_home, all_assignees_spawnable, capsys,
):
    """``hermes kanban dispatch --json`` must carry the bucket too.

    The dashboard receives the whole result object; the CLI did not, so the
    operator running the command by hand could not see WHY a card did not
    run.
    """
    from hermes_cli import kanban_ops

    conn = kbc.connect()
    try:
        tid = _make_probe_card(conn)
    finally:
        conn.close()

    args = argparse.Namespace(dry_run=True, max=None, failure_limit=3, json=True)
    assert kanban_ops._cmd_dispatch(args) == 0
    out = capsys.readouterr().out
    assert "skipped_no_contract" in out
    assert tid in out


def test_the_tick_hook_counts_the_refusal_as_work():
    """A tick that refused a card DID something — the hook must not say idle.

    ``_TICK_ACTIVITY_FIELDS`` is the list the tick hook reads to decide
    between "the tick did work" and "the tick was idle"; a bucket that is
    missing from it makes every refusing tick look idle to the observer.
    """
    assert "skipped_no_contract" in kb._TICK_ACTIVITY_FIELDS


def test_a_probe_only_board_does_not_report_spawnable_work(
    kanban_home, all_assignees_spawnable,
):
    """A card the dispatcher will never dispatch is not spawnable work.

    ``has_spawnable_ready`` feeds the "dispatcher stuck" detector: counting a
    probe card as spawnable produced a permanent warning on a board that was
    doing exactly what it was told.
    """
    conn = kbc.connect()
    try:
        assert kbd.has_spawnable_ready(conn) is False
        _make_probe_card(conn)
        assert kbd.has_spawnable_ready(conn) is False
        # The control: a card WITH a contract is spawnable work.
        kb.create_task(conn, title="real work", body="do it", assignee="alice")
        assert kbd.has_spawnable_ready(conn) is True
    finally:
        conn.close()


def test_a_missing_profile_wins_over_the_contract_check(
    kanban_home, monkeypatch,
):
    """(g) A card that is BOTH contract-less AND assigned to an unknown
    profile must get the missing-profile diagnostic.

    The contract check used to run FIRST, so such a card landed in
    ``skipped_no_contract`` and never received the ``skipped_nonspawnable``
    event — the #122422 diagnostic was lost, and the operator was told the
    card had no contract instead of that its assignee names no profile.
    """
    from hermes_cli import profiles

    monkeypatch.setattr(profiles, "profile_exists", lambda name: name == "alice")

    conn = kbc.connect()
    try:
        tid = _make_probe_card(conn, assignee="ghost")
        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 4242)
        assert tid in result.skipped_nonspawnable
        assert tid not in result.skipped_no_contract
        events = conn.execute(
            "SELECT kind FROM task_events "
            "WHERE task_id = ? AND kind = 'skipped_nonspawnable'", (tid,)).fetchall()
        assert len(events) == 1
    finally:
        conn.close()


def test_the_event_is_written_once_not_once_per_tick(
    kanban_home, all_assignees_spawnable,
):
    """The condition never resolves on its own, so the event must not spam the
    board: one event, then silence until something else happens on the card."""
    conn = kbc.connect()
    try:
        tid = _make_probe_card(conn)
        for _ in range(3):
            kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 4242)
        events = conn.execute(
            "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'skipped_no_contract'",
            (tid,)).fetchone()[0]
        assert events == 1
    finally:
        conn.close()
