"""The per-profile concurrency cap must count CROSS-BOARD, not per board.

``kanban.max_in_progress_per_profile`` exists to stop one profile's local
model / API quota / browser pool from being overwhelmed by a fan-out. A
profile's workers consume that quota wherever they run, so counting only the
board the dispatcher happens to be ticking lets one profile hold up to
``cap x (number of active boards)`` workers — the cap stops containing the
fan-out exactly when there is more than one board.

The host-level cap (``kanban.max_in_progress``) already counts cross-board
(via the ``count_running_other_boards`` walk). The per-profile cap did
not: its ``GROUP BY assignee`` query ran on the LOCAL connection only.

The walk fails open PER BOARD — a corrupt board must not brick the caps of
the healthy ones — but a fail-open that says NOTHING is
indistinguishable from a cap that is not working: the unreadable board's
workers become invisible, the cap under-counts and dispatches an extra
worker. These tests pin the DECLARED reaction: fail open, and say so.

Modelled on ``test_kanban_host_cap.py``, which is the existing cross-board
precedent for the host-level cap.

NOTE on the imports: the tests that PATCH a module attribute import the
runtime INSIDE the test function. ``test_kanban_per_profile_cap.py`` purges
every ``hermes_cli*`` module from ``sys.modules`` in its fixture, so a
module-level binding is a STALE module object while the code under test
resolves the CURRENT one — a patch applied to the stale object silently
misses the code. Importing inside the function makes the patch and the code
read the same module.
"""

from __future__ import annotations

import logging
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

    report = kbd.count_running_other_boards(
        current_path=kbd._connection_db_path(conn),
    )
    # Only the default board exists → nothing else to count.
    assert report.total == 0
    assert report.per_assignee == {}

    # With a sibling board, the sibling's workers are counted ONCE.
    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        for i in range(2):
            _start_worker(conn, f"b-running-{i}", "alice")

    report = kbd.count_running_other_boards(
        current_path=kbd._connection_db_path(conn),
    )
    assert report.total == 2
    assert report.per_assignee == {"alice": 2}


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
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    from hermes_cli import kanban_db_dispatch_caps as caps

    monkeypatch.setattr(
        kb, "list_boards",
        lambda **k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    report = kbd.count_running_other_boards()
    assert report.total == 0
    assert report.per_assignee == {}
    # The enumeration failure is the same class of SHORT count: the walk saw
    # no sibling at all, so the cap was applied to this board only. It is
    # named, not swallowed.
    assert report.unreadable_boards == (caps.BOARD_LIST_UNREADABLE,)
    assert report.is_partial


# ---------------------------------------------------------------------------
# 6. A sibling board that cannot be READ must fail open VISIBLY
# ---------------------------------------------------------------------------


def _corrupt_board_db(board: str) -> None:
    """Replace a board's DB with bytes that are not a sqlite database.

    Corruption is an EXPECTED state, not an exotic one: the gateway has a
    quarantine path for boards whose DB is damaged.
    """
    kb.kanban_db_path(board=board).write_bytes(b"not a sqlite database" * 16)


def test_unreadable_sibling_board_is_named_not_swallowed(kanban_home, caplog):
    """A corrupt sibling board is reported as unreadable, not silently zero.

    The walk fails open per board — a corrupt board must not brick the caps
    of the healthy ones — but a fail-open that says NOTHING is
    indistinguishable from a cap that is not working: that board's workers
    become invisible and the cap is looser than it looks. The board must be
    NAMED, and the failure must be a WARNING (not a debug line).
    """
    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        _start_worker(conn, "b-running", "alice")
    _corrupt_board_db("second")

    with caplog.at_level(
        logging.WARNING, logger="hermes_cli.kanban_db_dispatch_caps",
    ):
        report = kbd.count_running_other_boards()

    # Declared behaviour: the unreadable board contributes NOTHING ...
    assert report.total == 0
    assert report.per_assignee == {}
    # ... but it is NAMED, and the report says the cap's input is partial.
    assert report.unreadable_boards == ("second",)
    assert report.is_partial
    warnings = [
        rec.getMessage() for rec in caplog.records
        if rec.levelno >= logging.WARNING
    ]
    assert any("second" in msg for msg in warnings), warnings


def test_unreadable_sibling_board_degrades_the_cap_visibly(
    kanban_home, all_assignees_spawnable,
):
    """The DECLARED reaction: the cap fails open, and says it did.

    3 alice workers running on a sibling board that cannot be read: the
    per-profile cap (3) does NOT see them, so alice's next worker DOES
    spawn. That is the declared fail-open — a corrupt board must not brick
    the healthy boards. What must ALSO happen: the tick reports that the cap
    was applied to a PARTIAL view of the fleet, in the result and in the
    suppression line.
    """
    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        for i in range(3):
            _start_worker(conn, f"b-running-{i}", "alice")
    _corrupt_board_db("second")

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns),
            max_in_progress_per_profile=3,
        )

    # The declared fail-open: the unreadable board's workers are invisible to
    # the cap, so the cap does not refuse this spawn.
    assert len(spawns) == 1
    # ... and the tick says the cap's input was partial.
    assert res.cap_partial is not None
    assert res.cap_partial.unreadable_boards == ("second",)
    held = kbd.describe_suppression([res])
    assert "cap_partial_boards=1" in held
    assert "cap_partial_board=second" in held


def test_unreadable_sibling_board_keeps_the_healthy_boards_capped(
    kanban_home, all_assignees_spawnable,
):
    """One unreadable board must not cost the HEALTHY ones their cap.

    The fail-open is per board: a corrupt sibling does not blind the walk to
    the other siblings, and the cap still refuses on their counts.
    """
    kb.create_board("second")
    kb.create_board("third")
    with kbc.connect(board="third") as conn:
        for i in range(3):
            _start_worker(conn, f"c-running-{i}", "alice")
    _corrupt_board_db("second")

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns),
            max_in_progress_per_profile=3,
        )

    # The HEALTHY sibling's 3 alice still count against the cap.
    assert not spawns
    assert len(res.skipped_per_profile_capped) == 1
    assert res.skipped_per_profile_capped[0][2] == 3
    # The unreadable one is still named.
    assert res.cap_partial is not None
    assert res.cap_partial.unreadable_boards == ("second",)


def test_cli_json_reports_the_partial_cap(kanban_home, capsys, monkeypatch):
    """``hermes kanban dispatch --json`` must carry the partial-cap state.

    The JSON is the machine-readable surface an operator (or a dashboard)
    reads to know WHY a cap behaved as it did. A cap that silently
    under-counts must not look identical to a cap that worked.
    """
    import argparse
    import json

    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        _start_worker(conn, "b-running", "alice")
    _corrupt_board_db("second")

    # A configured host cap is what makes the dispatcher walk the boards.
    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {"kanban": {"max_in_progress": 50}},
    )

    from hermes_cli import kanban_ops

    args = argparse.Namespace(
        dry_run=True, max=None, failure_limit=2, json=True,
    )
    kanban_ops._cmd_dispatch(args)
    payload = json.loads(capsys.readouterr().out)
    assert payload["cap_partial"] is not None
    assert payload["cap_partial"]["unreadable_boards"] == ["second"]
    assert payload["cap_partial"]["unscanned_boards"] == []


# ---------------------------------------------------------------------------
# 7. The walk is BOUNDED (an unbounded walk is N^2 connects per sweep)
# ---------------------------------------------------------------------------


def test_cross_board_walk_stops_at_its_ceiling(kanban_home, monkeypatch):
    """The walk stops opening boards at its ceiling and NAMES what it left out.

    The gateway ticks every board, so an unbounded walk opens one connection
    per sibling per tick — N^2 per sweep. The bound has to be visible: the
    boards left out are uncounted, so the cap is applied to a partial view.
    """
    from hermes_cli import kanban_db_dispatch_caps as caps

    for i in range(4):
        slug = f"b{i}"
        kb.create_board(slug)
        with kbc.connect(board=slug):
            pass
    monkeypatch.setattr(caps, "MAX_CROSS_BOARD_SCAN", 2)

    report = caps.count_running_other_boards()

    assert report.unscanned_boards == ("b2", "b3")
    assert report.is_partial


def test_cross_board_walk_stops_at_its_deadline(kanban_home, monkeypatch):
    """The walk is bounded in TIME too, and the bound is visible."""
    from hermes_cli import kanban_db_dispatch_caps as caps

    kb.create_board("second")
    with kbc.connect(board="second"):
        pass
    monkeypatch.setattr(caps, "CROSS_BOARD_SCAN_TIMEOUT_SECONDS", 0.0)

    report = caps.count_running_other_boards()

    assert report.unscanned_boards == ("second",)
    assert report.total == 0
    assert report.is_partial


# ---------------------------------------------------------------------------
# 8. The patch seam: the walk counts through the FACADE
# ---------------------------------------------------------------------------


def test_patching_the_facade_count_reaches_the_walk(kanban_home, monkeypatch):
    """A patch on ``kanban_db_dispatch.count_running_tasks`` must reach BOTH
    call sites — the facade's own and the walk's.

    ``count_running_tasks`` is defined in the sibling and used by the
    facade. If the walk read its own module's global, a patch on the facade
    would silently cover the facade's call site and MISS the walk: the seam
    would lie, and a test that patched the seam would prove nothing about
    the walk.
    """
    from hermes_cli import kanban_db_dispatch as kbd

    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        _start_worker(conn, "b-running", "alice")

    monkeypatch.setattr(kbd, "count_running_tasks", lambda conn: 42)
    report = kbd.count_running_other_boards()

    # The patched count is what the walk added up — the walk went through
    # the facade, not through the sibling's own globals.
    assert report.total == 42
    # The per-assignee bucket still comes from the board itself.
    assert report.per_assignee == {"alice": 1}
