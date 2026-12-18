"""The per-profile concurrency cap must count CROSS-BOARD, not per board.

``kanban.max_in_progress_per_profile`` exists to stop one profile's local
model / API quota / browser pool from being overwhelmed by a fan-out. A
profile's workers consume that quota wherever they run, so counting only the
board the dispatcher happens to be ticking lets one profile hold up to
``cap x (number of active boards)`` workers — the cap stops containing the
fan-out exactly when there is more than one board.

The host-level cap (``kanban.max_in_progress``) already counts cross-board
(via the ``count_running_tasks_other_boards`` walk). The per-profile cap did
not: its ``GROUP BY assignee`` query ran on the LOCAL connection only.

Modelled on ``test_kanban_host_cap.py``, which is the existing cross-board
precedent for the host-level cap.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_spawn_factory(spawns: list):
    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42
    return fake_spawn


def _start_worker(conn: sqlite3.Connection, title: str, assignee: str) -> str:
    """Create a task and claim it so it counts as a RUNNING worker."""
    tid = kb.create_task(conn, title=title, assignee=assignee)
    assert kb.claim_task(conn, tid) is not None
    return tid


# ---------------------------------------------------------------------------
# 1. The cap counts workers running on OTHER boards (the defect)
# ---------------------------------------------------------------------------


def test_per_profile_cap_counts_running_workers_on_other_boards(
    kanban_home, all_assignees_spawnable,
):
    """3 alice running on board A + 3 on board B → the 7th alice must NOT spawn.

    Before the fix each board counted only its own 3, so both boards had
    headroom under a cap of 3 and a 7th alice worker was dispatched — 6
    running workers against a cap of 3.
    """
    kb.create_board("second")

    # 3 alice workers already running on board A (the default board).
    with kbc.connect() as conn:
        for i in range(3):
            _start_worker(conn, f"a-running-{i}", "alice")

    # 3 alice workers already running on board B.
    with kbc.connect(board="second") as conn:
        for i in range(3):
            _start_worker(conn, f"b-running-{i}", "alice")

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns),
            max_in_progress_per_profile=3,
        )

    # Cross-board count is 6 (3 + 3) ≥ cap 3 → nothing spawns.
    assert not spawns
    assert not res.spawned
    assert len(res.skipped_per_profile_capped) == 1
    # The reported count is the CROSS-BOARD count, not the board-local 3.
    assert res.skipped_per_profile_capped[0][2] == 6


def test_per_profile_cap_counts_running_workers_on_other_boards_reverse(
    kanban_home, all_assignees_spawnable,
):
    """The refusal must be symmetric: it holds whichever board is ticked.

    Ticking board B with 3 alice running there and 3 on board A must refuse
    the same way ticking board A does. A fix that only excluded "the board
    being ticked" from a board-local query would pass the first test and fail
    this one.
    """
    kb.create_board("second")

    with kbc.connect() as conn:
        for i in range(3):
            _start_worker(conn, f"a-running-{i}", "alice")

    with kbc.connect(board="second") as conn:
        for i in range(3):
            _start_worker(conn, f"b-running-{i}", "alice")
        kb.create_task(conn, title="wants-to-run", assignee="alice")

    spawns: list = []
    with kbc.connect(board="second") as conn:
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns),
            max_in_progress_per_profile=3,
        )

    assert not spawns
    assert not res.spawned
    assert len(res.skipped_per_profile_capped) == 1
    assert res.skipped_per_profile_capped[0][2] == 6


# ---------------------------------------------------------------------------
# 2. A SINGLE board's behaviour must not change (the cap still counts)
# ---------------------------------------------------------------------------


def test_per_profile_cap_on_single_board_is_unchanged(
    kanban_home, all_assignees_spawnable,
):
    """3 alice running on ONE board → the 4th is still deferred (cap = 3).

    The cross-board fix must not weaken the local cap: a board with no
    siblings still holds exactly ``cap`` workers of a profile.
    """
    spawns: list = []
    with kbc.connect() as conn:
        for i in range(3):
            _start_worker(conn, f"running-{i}", "alice")
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns),
            max_in_progress_per_profile=3,
        )

    assert not spawns
    assert len(res.skipped_per_profile_capped) == 1
    assert res.skipped_per_profile_capped[0][2] == 3


def test_per_profile_cap_on_single_board_still_spawns_below_cap(
    kanban_home, all_assignees_spawnable,
):
    """Below the cap on a single board → the worker still spawns.

    Guards against an over-correction: the cross-board count must not block
    a profile that is genuinely below its cap.
    """
    spawns: list = []
    with kbc.connect() as conn:
        for i in range(2):
            _start_worker(conn, f"running-{i}", "alice")
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns),
            max_in_progress_per_profile=3,
        )

    assert len(spawns) == 1
    assert len(res.spawned) == 1
    assert not res.skipped_per_profile_capped


def test_per_profile_cap_counts_only_the_capped_profile(
    kanban_home, all_assignees_spawnable,
):
    """Another profile's workers on another board must not cap this one.

    The cap is per PROFILE: bob's workers elsewhere must not consume alice's
    budget, or the cross-board fix would become a global cap wearing a
    per-profile hat.
    """
    kb.create_board("second")

    with kbc.connect(board="second") as conn:
        for i in range(5):
            _start_worker(conn, f"bob-running-{i}", "bob")

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="alice-wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns),
            max_in_progress_per_profile=3,
        )

    assert len(spawns) == 1
    assert len(res.spawned) == 1
    assert not res.skipped_per_profile_capped


# ---------------------------------------------------------------------------
# 3. The count must not double-count the current board
# ---------------------------------------------------------------------------


def test_cross_board_count_does_not_double_count_the_current_board(
    kanban_home, all_assignees_spawnable,
):
    """The current board must be excluded from the walk exactly once.

    If the walk included the current board, its workers would be counted
    twice (locally + as "another board") and the cap would bite below its
    real threshold — 2 alice on one board would look like 4 against a cap
    of 3.
    """
    with kbc.connect() as conn:
        for i in range(2):
            _start_worker(conn, f"running-{i}", "alice")

    total, counts = kbd.count_running_other_boards(
        current_path=kbd._connection_db_path(conn),
    )
    # Only the default board exists → nothing else to count.
    assert total == 0
    assert counts == {}

    # With a sibling board, the sibling's workers are counted ONCE.
    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        for i in range(2):
            _start_worker(conn, f"b-running-{i}", "alice")

    total, counts = kbd.count_running_other_boards(
        current_path=kbd._connection_db_path(conn),
    )
    assert total == 2
    assert counts == {"alice": 2}


# ---------------------------------------------------------------------------
# 4. The dispatcher log must name the profile and the cross-board count
# ---------------------------------------------------------------------------


def test_dispatcher_log_names_profile_and_cross_board_count(
    kanban_home, all_assignees_spawnable,
):
    """The suppression line names the profile AND the cross-board count.

    A cap that refuses silently is indistinguishable from a broken worker:
    the operator sees "0 spawned" with no reason. The line must carry the
    profile and the count it refused on — the CROSS-BOARD count, which is
    the number that actually tripped the cap.
    """
    kb.create_board("second")

    with kbc.connect() as conn:
        for i in range(3):
            _start_worker(conn, f"a-running-{i}", "alice")
    with kbc.connect(board="second") as conn:
        for i in range(3):
            _start_worker(conn, f"b-running-{i}", "alice")

    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory([]),
            max_in_progress_per_profile=3,
        )

    held = kbd.describe_suppression([res])
    assert "per_profile_capped=alice" in held
    # The count in the line is the cross-board one (6), not the board-local 3.
    assert "per_profile_capped=alice:6" in held


def test_dispatcher_log_counts_are_per_profile(
    kanban_home, all_assignees_spawnable,
):
    """Two capped profiles → two named entries, each with its own count."""
    kb.create_board("second")

    with kbc.connect() as conn:
        for i in range(3):
            _start_worker(conn, f"a-running-{i}", "alice")
    with kbc.connect(board="second") as conn:
        for i in range(3):
            _start_worker(conn, f"bob-running-{i}", "bob")

    with kbc.connect() as conn:
        kb.create_task(conn, title="alice-wants", assignee="alice")
        kb.create_task(conn, title="bob-wants", assignee="bob")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory([]),
            max_in_progress_per_profile=3,
        )

    held = kbd.describe_suppression([res])
    assert "per_profile_capped=alice:3" in held
    assert "per_profile_capped=bob:3" in held


# ---------------------------------------------------------------------------
# 5. The shared walk must not break the existing host-level cap
# ---------------------------------------------------------------------------


def test_host_cap_still_counts_cross_board(
    kanban_home, all_assignees_spawnable,
):
    """The host-level cap keeps its cross-board behaviour after the refactor.

    Both caps now read ONE shared walk, so a regression in the walk would
    silently weaken the host cap too.
    """
    kb.create_board("second")

    with kbc.connect(board="second") as conn:
        for title in ("busy-1", "busy-2"):
            _start_worker(conn, title, "alice")

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=2,
        )

    assert not spawns
    assert not res.spawned


def test_broken_board_enumeration_fails_open(
    kanban_home, monkeypatch,
):
    """A broken board enumeration must not brick the caps (returns 0/{})."""
    monkeypatch.setattr(
        kb, "list_boards",
        lambda **k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert kbd.count_running_tasks_other_boards() == 0
    assert kbd.count_running_other_boards() == (0, {})
