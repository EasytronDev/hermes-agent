"""The per-card respawn jitter.

A quota wall is a HERD: the cards whose workers die in the same second used
to come back in the same second, because the cooldown was ONE number applied
to every card from the moment its worker died. These tests pin the three
properties that break the herd again:

1. the offset is drawn per CARD — never per tick (the guard would flap: a
   card eligible on one tick and held on the next) and never per batch (every
   card of the batch would share one offset and the herd would survive);
2. the offset is PERSISTED on the run that died, so the guard sees the same
   deadline on every tick;
3. with the jitter OFF the old, exact behaviour is back (the negative
   counter-test: the herd returns).

WHY EVERY RUNTIME IMPORT HERE IS FUNCTION-LOCAL: another test in this suite
(``test_kanban_per_profile_cap.py``) purges ``sys.modules`` of every
``hermes_cli*`` module mid-session. A module-level import in THIS file would
then be a STALE module object while a function-local import is the CURRENT
one — and the two disagree: the exit registry that records a worker's death
lives in the dispatcher's module globals, so the sweep would read a different
registry than the one the test wrote and would book the death as a plain
crash instead of a quota wall. Every helper here therefore imports what it
uses, inside the function.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB.

    The board pin (``HERMES_KANBAN_DB``) is REMOVED as well: ``kanban_db_path``
    resolves the pin BEFORE the home, so a suite running inside a dispatched
    worker would otherwise open — and write — the LIVE board of the deployment
    (the boards live under the deployment root, outside ``~/.hermes``, so the
    repo's ``_kanban_write_guard`` deny-list does not catch them).
    """
    from hermes_cli import kanban_db as kb

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _exited_status(code: int) -> int:
    """Raw wait-status for a WIFEXITED child with the given exit code."""
    return code << 8


def _seed_run(conn, tid, *, outcome: str, ended_at: int, metadata=None) -> None:
    """Put ``tid`` back in ``ready`` with one finished run in ``outcome``."""
    from hermes_cli import kanban_db as kb

    kb.claim_task(conn, tid)
    run_id = conn.execute(
        "SELECT current_run_id FROM tasks WHERE id=?", (tid,),
    ).fetchone()["current_run_id"]
    conn.execute(
        "UPDATE task_runs SET outcome=?, status=?, ended_at=?, metadata=? WHERE id=?",
        (outcome, outcome, ended_at, json.dumps(metadata) if metadata else None, run_id),
    )
    conn.execute(
        "UPDATE tasks SET status='ready', current_run_id=NULL, claim_lock=NULL, "
        "claim_expires=NULL, worker_pid=NULL WHERE id=?",
        (tid,),
    )
    conn.commit()


def _rate_limited_deadlines(conn, tids, cooldown: int) -> set[int]:
    """The epoch second at which each card becomes eligible again."""
    deadlines = set()
    for tid in tids:
        row = conn.execute(
            "SELECT ended_at, metadata FROM task_runs "
            "WHERE task_id=? AND outcome='rate_limited' ORDER BY id DESC LIMIT 1",
            (tid,),
        ).fetchone()
        offset = json.loads(row["metadata"])["respawn_jitter_seconds"]
        deadlines.add(int(row["ended_at"]) + cooldown + int(offset))
    return deadlines


def test_offset_draw_stays_inside_its_window(monkeypatch):
    """The draw is uniform over ``[0, window]``; a zero window means no jitter."""
    from hermes_cli import kanban_db_dispatch_cooldown as kbdc

    assert kbdc.draw_respawn_jitter_seconds(0) == 0
    drawn = {kbdc.draw_respawn_jitter_seconds(120) for _ in range(200)}
    assert all(0 <= offset <= 120 for offset in drawn)
    # Not a constant: 200 draws over 121 values cannot collapse to one.
    assert len(drawn) >= 40


def test_rate_limited_sweep_persists_a_per_card_offset(kanban_home, monkeypatch):
    """The sweep that requeues a quota-wall victim records THAT card's offset
    on the run it just closed — the guard reads it from there."""
    import hermes_cli.kanban_db as _kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as _kbd

    monkeypatch.setattr(_kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_JITTER_SECONDS", "120")

    with kbc.connect() as conn:
        host = _kb._claimer_id().split(":", 1)[0]
        tid = _kb.create_task(conn, title="rl", assignee="a")
        _kb.claim_task(conn, tid, claimer=f"{host}:w0")
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (70000, tid))
        conn.commit()
        _kbd._record_worker_exit(70000, _exited_status(_kb.KANBAN_RATE_LIMIT_EXIT_CODE))

        # ONE sweep reclaims it: the same second as the exit.
        _kbd.detect_crashed_workers(conn)

        row = conn.execute(
            "SELECT metadata FROM task_runs "
            "WHERE task_id=? AND outcome='rate_limited' ORDER BY id DESC LIMIT 1",
            (tid,),
        ).fetchone()
        assert row is not None
        assert "respawn_jitter_seconds" in json.loads(row["metadata"])


def test_eight_cards_that_died_together_do_not_come_back_together(kanban_home, monkeypatch):
    """The counter-test: eight workers die in ONE sweep (same second, same
    quota wall) and the eight cards must NOT share a single wake-up second."""
    import hermes_cli.kanban_db as _kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as _kbd

    monkeypatch.setattr(_kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_JITTER_SECONDS", "120")

    with kbc.connect() as conn:
        host = _kb._claimer_id().split(":", 1)[0]
        tids = []
        for i in range(8):
            tid = _kb.create_task(conn, title=f"herd-{i}", assignee="a")
            tids.append(tid)
            _kb.claim_task(conn, tid, claimer=f"{host}:w{i}")
            conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (70000 + i, tid))
            conn.commit()
            _kbd._record_worker_exit(70000 + i, _exited_status(_kb.KANBAN_RATE_LIMIT_EXIT_CODE))

        # ONE sweep reclaims all eight: they die in the same second.
        _kbd.detect_crashed_workers(conn)

        deadlines = _rate_limited_deadlines(conn, tids, cooldown=300)
        # Eight draws from 121 possible offsets landing on three or fewer
        # distinct values has probability < 1e-7 — the assertion cannot flake.
        assert len(deadlines) >= 4, deadlines
        assert max(deadlines) > min(deadlines)


def test_jitter_disabled_restores_the_exact_cooldown(kanban_home, monkeypatch):
    """The NEGATIVE counter-test: with the jitter off every card that died in
    the same second comes back in the same second again — the herd the
    jitter exists to break."""
    import hermes_cli.kanban_db as _kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as _kbd

    monkeypatch.setattr(_kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_JITTER_SECONDS", "0")

    with kbc.connect() as conn:
        host = _kb._claimer_id().split(":", 1)[0]
        tids = []
        for i in range(8):
            tid = _kb.create_task(conn, title=f"herd-{i}", assignee="a")
            tids.append(tid)
            _kb.claim_task(conn, tid, claimer=f"{host}:w{i}")
            conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (70000 + i, tid))
            conn.commit()
            _kbd._record_worker_exit(70000 + i, _exited_status(_kb.KANBAN_RATE_LIMIT_EXIT_CODE))

        _kbd.detect_crashed_workers(conn)

        deadlines = _rate_limited_deadlines(conn, tids, cooldown=300)
        assert len(deadlines) == 1, deadlines
        ended = conn.execute(
            "SELECT ended_at FROM task_runs WHERE task_id=? AND outcome='rate_limited'",
            (tids[0],),
        ).fetchone()["ended_at"]
        assert deadlines == {int(ended) + 300}


def test_guard_holds_the_card_until_its_own_offset_elapsed(kanban_home, monkeypatch):
    """The card comes back when the cooldown AND its own offset are up."""
    import hermes_cli.kanban_db as _kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as _kbd

    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_JITTER_SECONDS", "120")
    now = 5_000_000

    with kbc.connect() as conn:
        tid = _kb.create_task(conn, title="rl", assignee="a")
        _seed_run(conn, tid, outcome="rate_limited", ended_at=now,
                  metadata={"respawn_jitter_seconds": 90})

        monkeypatch.setattr(_kb.time, "time", lambda: now + 300 + 89)
        assert _kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"

        monkeypatch.setattr(_kb.time, "time", lambda: now + 300 + 90)
        assert _kbd.check_respawn_guard(conn, tid) is None


def test_cooldown_of_zero_still_respawns_immediately(kanban_home, monkeypatch):
    """The operator's escape hatch (``HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS=0``)
    keeps working: a persisted offset must not park the card behind it."""
    import hermes_cli.kanban_db as _kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as _kbd

    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    now = 5_000_000

    with kbc.connect() as conn:
        tid = _kb.create_task(conn, title="rl", assignee="a")
        _seed_run(conn, tid, outcome="rate_limited", ended_at=now,
                  metadata={"respawn_jitter_seconds": 90})

        monkeypatch.setattr(_kb.time, "time", lambda: now + 1)
        assert _kbd.check_respawn_guard(conn, tid) is None


def test_sweep_crash_requeue_is_spread_too(kanban_home, monkeypatch):
    """The sweep reclaims N dead workers at once; each crash carries its own
    offset so the next tick does not relaunch all of them at once."""
    import hermes_cli.kanban_db as _kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as _kbd

    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    now = 5_000_000

    with kbc.connect() as conn:
        tid = _kb.create_task(conn, title="crashed", assignee="a")
        _seed_run(conn, tid, outcome="crashed", ended_at=now,
                  metadata={"respawn_jitter_seconds": 25})

        monkeypatch.setattr(_kb.time, "time", lambda: now + 24)
        assert _kbd.check_respawn_guard(conn, tid) == "crash_cooldown"

        monkeypatch.setattr(_kb.time, "time", lambda: now + 25)
        assert _kbd.check_respawn_guard(conn, tid) is None


def test_crash_without_a_persisted_offset_is_not_held(kanban_home, monkeypatch):
    """A run recorded before the jitter existed carries no offset and must
    keep its old behaviour: eligible at once."""
    import hermes_cli.kanban_db as _kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as _kbd

    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    now = 5_000_000

    with kbc.connect() as conn:
        tid = _kb.create_task(conn, title="crashed", assignee="a")
        _seed_run(conn, tid, outcome="crashed", ended_at=now)

        monkeypatch.setattr(_kb.time, "time", lambda: now + 1)
        assert _kbd.check_respawn_guard(conn, tid) is None
