"""The dispatcher's concurrency caps: what the host cap is, and how many
workers a cap counts across the whole fleet.

Split out of ``hermes_cli/kanban_db_dispatch`` (the facade). The facade keeps
the public names other packages import; this sibling owns the behaviour.

Every ``hermes_cli`` import here is LATE (inside the function), never at module
level: the facade and ``kanban_db`` import each other, so a module-level
import would close the cycle. Late-importing also keeps the facade the patch
seam — the conftest and the tests patch
``kanban_db_dispatch._system_memory_sample``, and a sibling that read its own
defining module would silently miss that patch (see root AGENTS.md). For the
same reason the cross-board walk counts through the FACADE's
``count_running_tasks``: a patch on the facade must reach the walk too, or the
patch silently covers one call site and misses the other.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
import time
from pathlib import Path
from typing import Iterable
from typing import NamedTuple
from typing import Optional

_log = logging.getLogger(__name__)

# The cross-board walk opens one sqlite connection per sibling board, and the
# gateway ticks EVERY board — an unbounded walk is N connections per tick and
# N^2 per sweep. The walk is bounded on both axes; whatever the bound leaves
# out is REPORTED as unscanned, never silently dropped from the cap's input.
MAX_CROSS_BOARD_SCAN = 32
CROSS_BOARD_SCAN_TIMEOUT_SECONDS = 2.0

# How many board names the suppression line names before it counts the rest.
CAP_PARTIAL_BOARDS_LISTED = 5

# The board LIST itself could not be read — the walk saw no sibling at all.
BOARD_LIST_UNREADABLE = "(board list)"


class CrossBoardRunning(NamedTuple):
    """The cross-board walk's result: what it counted, and what it could not.

    ``unreadable_boards`` are boards that could not be read at all (a corrupt
    or unreadable DB). Their running workers are INVISIBLE to the cap, so the
    counts below are an UNDER-count and the cap is looser than it looks.
    ``unscanned_boards`` are boards the walk never reached: its ceiling or its
    deadline tripped first.
    """

    total: int
    per_assignee: dict[str, int]
    unreadable_boards: tuple[str, ...] = ()
    unscanned_boards: tuple[str, ...] = ()

    @property
    def is_partial(self) -> bool:
        """True when the cap's input is missing boards."""
        return bool(self.unreadable_boards or self.unscanned_boards)


def configured_max_in_progress() -> Optional[int]:
    """Read ``kanban.max_in_progress`` from config, or None when unset/invalid.

    Shared so every dispatch entry point agrees on "explicitly configured": a
    positive integer wins, anything else falls through to the derived default.
    """
    try:
        from hermes_cli.config import load_config_readonly

        raw = (load_config_readonly() or {}).get("kanban", {}).get("max_in_progress")
    except Exception as exc:  # health: allow BLE001 -- an unreadable config means "no explicit cap", which is the fail-open reading
        _log.debug("cannot read kanban.max_in_progress from the config: %s", exc)
        return None
    if raw is None:
        return None
    try:
        ival = int(raw)
    except (TypeError, ValueError):
        return None
    return ival if ival >= 1 else None


def count_running_tasks(conn: sqlite3.Connection) -> int:
    """Number of tasks in ``status='running'``.

    Used by the multi-board sweep to count OTHER boards' workers against the
    host-level budget — the memory-derived cap bounds the machine, not the
    board.

    Fails open to 0, but LOUDLY: a board that cannot be counted makes the cap
    looser than it looks (the workers it hides are still running), so the
    failure is a WARNING, not a debug line. A silent 0 is exactly how the cap
    stops containing the fan-out.
    """
    try:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE status = 'running'"
            ).fetchone()[0]
        )
    except Exception as exc:  # health: allow BLE001 -- a board that cannot be counted must not brick dispatch on the healthy ones
        _log.warning(
            "kanban dispatch: cannot count a board's running tasks: %s — the "
            "concurrency cap cannot see that board's workers, so it is applied "
            "to a PARTIAL view of the fleet", exc,
        )
        return 0


def _connection_db_path(conn: sqlite3.Connection) -> Optional[str]:
    """Resolved path of the DB file ``conn`` is actually reading.

    The cross-board walk must exclude the DB the local rows came from, or the
    current board is counted twice (once locally, once as "another board").
    Re-deriving that path from ``board=`` can disagree with the live
    connection — an explicit ``db_path``, a scoped ``--board`` override, or a
    board whose slug was renamed mid-tick. ``PRAGMA database_list`` reports
    the file the connection really has open. ``None`` when it cannot (an
    in-memory DB, or a closed connection) — the caller then falls back to the
    slug-derived path.
    """
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
    except sqlite3.Error as exc:
        _log.debug("PRAGMA database_list failed: %s", exc)
        return None
    for row in rows:
        # (seq, name, file) — 'main' is the connection's primary database.
        try:
            name, file = row[1], row[2]
        except (IndexError, TypeError):
            continue
        if name == "main" and file:
            try:
                return str(Path(file).expanduser().resolve())
            except OSError as exc:
                _log.debug("cannot resolve the connection's DB path %s: %s", file, exc)
                return None
    return None


def count_running_other_boards(
    board: Optional[str] = None,
    current_path: Optional[str] = None,
) -> CrossBoardRunning:
    """``(total, per_assignee)`` ``running`` tasks across every board EXCEPT ``board``.

    Caps bound the HOST, but each board's tick only sees its own DB; without
    this a derived cap of N gets multiplied by the number of active boards.
    The per-profile cap needs the same walk as the host-level cap: a profile's
    quota is consumed by its workers wherever they run, so a board-local count
    multiplies that cap too. One walk serves both so they can never disagree
    about which boards exist.

    ``total`` counts every ``running`` task; ``per_assignee`` buckets the ones
    with a non-null assignee (a running task with no assignee belongs to no
    profile and cannot consume a profile's quota). ``current_path`` is the DB
    to exclude — the caller's live connection when known, else the slug's
    resolved path. Boards are matched by resolved DB path, so
    ``HERMES_KANBAN_DB`` (pins every board to one file) yields ``(0, {})``.

    Fails open PER BOARD, and says so: a board that cannot be read is
    reported in ``unreadable_boards`` and logged as a WARNING, because its
    workers are invisible to the cap. The walk is also bounded (see
    ``MAX_CROSS_BOARD_SCAN`` / ``CROSS_BOARD_SCAN_TIMEOUT_SECONDS``) and the
    boards it never reached are reported in ``unscanned_boards``.
    """
    # Late imports (see the module docstring): the board namespace is resolved
    # at call time, so a monkeypatched ``kanban_db`` is the one that is read
    # and no import cycle is closed.
    from hermes_cli import kanban_db as _kb
    from hermes_cli import kanban_db_connect as _kbc

    # The facade is the seam for the count: the walk must count through
    # ``kanban_db_dispatch.count_running_tasks`` so a patch on the facade
    # reaches the walk and not only the facade's own call site.
    from hermes_cli import kanban_db_dispatch as _kbd

    if current_path is None:
        try:
            current_path = str(_kb.kanban_db_path(board=board).expanduser().resolve())
        except Exception as exc:  # health: allow BLE001 -- an unresolvable board path leaves the exclusion empty, which only makes the cap stricter
            _log.debug("cannot resolve the current board's DB path: %s", exc)
            current_path = None
    try:
        boards = _kb.list_boards(include_archived=False)
    except Exception as exc:  # health: allow BLE001 -- a broken board enumeration fails open to "no other boards"
        _log.warning(
            "kanban dispatch: cannot enumerate the boards: %s — the concurrency "
            "cap is applied to this board only", exc,
        )
        return CrossBoardRunning(0, {}, unreadable_boards=(BOARD_LIST_UNREADABLE,))
    total = 0
    counts: dict[str, int] = {}
    seen_paths: set[str] = set()
    unreadable: list[str] = []
    unscanned: list[str] = []
    slugs = [meta.get("slug") or _kb.DEFAULT_BOARD for meta in boards]
    deadline = time.monotonic() + CROSS_BOARD_SCAN_TIMEOUT_SECONDS
    connected = 0
    for slug in slugs:
        # The board's DB path is resolved FIRST: the current board is
        # identified by its path, and a board whose path cannot even be
        # resolved cannot be counted — name it instead of losing it.
        try:
            path = _kb.kanban_db_path(board=slug).expanduser()
            resolved = str(path.resolve())
        except Exception as exc:  # health: allow BLE001 -- an unresolvable board path leaves the cap's input short, which has to be visible
            _log.warning(
                "kanban dispatch: cannot resolve the DB path of board %s: %s — "
                "its workers are INVISIBLE to the concurrency cap, which is "
                "applied to a PARTIAL view of the fleet", slug, exc,
            )
            unreadable.append(slug)
            continue
        if current_path is not None and resolved == current_path:
            continue
        try:
            if not path.exists():
                continue
            # Two slugs can resolve to the SAME file (a board dir plus the
            # default board under an env pin). Counting that file twice would
            # inflate the cap's input, so dedupe on the resolved path.
            if resolved in seen_paths:
                continue
            if connected >= MAX_CROSS_BOARD_SCAN or time.monotonic() >= deadline:
                unscanned.append(slug)
                continue
            connected += 1
            seen_paths.add(resolved)
            other = _kbc.connect(board=slug)
            try:
                # The per-assignee read runs FIRST: it touches the same rows
                # as the count, so a board that cannot be read fails HERE and
                # is reported as unreadable — the count's own fail-open must
                # not be able to hide it.
                rows = other.execute(
                    "SELECT assignee, COUNT(*) AS n FROM tasks "
                    "WHERE status = 'running' AND assignee IS NOT NULL "
                    "GROUP BY assignee"
                ).fetchall()
                total += _kbd.count_running_tasks(other)
                for prow in rows:
                    name = prow["assignee"]
                    counts[name] = counts.get(name, 0) + int(prow["n"])
            finally:
                with contextlib.suppress(Exception):
                    other.close()
        except Exception as exc:  # health: allow BLE001 -- one unreadable board must not brick the caps for the healthy ones
            _log.warning(
                "kanban dispatch: cannot count the running tasks of board %s: %s "
                "— its workers are INVISIBLE to the concurrency cap, which is "
                "applied to a PARTIAL view of the fleet", slug, exc,
            )
            unreadable.append(slug)
            continue
    if unscanned:
        _log.warning(
            "kanban dispatch: the cross-board walk stopped at its bound "
            "(%d boards / %.1fs) — %d board(s) were NOT counted; the "
            "concurrency cap is applied to a PARTIAL view of the fleet",
            MAX_CROSS_BOARD_SCAN, CROSS_BOARD_SCAN_TIMEOUT_SECONDS, len(unscanned),
        )
    return CrossBoardRunning(total, counts, tuple(unreadable), tuple(unscanned))


def format_cap_partial(reports: Iterable[CrossBoardRunning]) -> list[str]:
    """The suppression-line fragments naming the boards the cap could not see.

    ``cap_partial_boards=2, cap_partial_board=second, cap_partial_board=third``
    — the count first, then the boards (bounded, so a fleet-wide failure
    cannot flood the line).
    """
    unreadable: list[str] = []
    unscanned: list[str] = []
    for report in reports:
        unreadable.extend(report.unreadable_boards)
        unscanned.extend(report.unscanned_boards)
    boards = unreadable + unscanned
    if not boards:
        return []
    parts = [f"cap_partial_boards={len(boards)}"]
    parts.extend(
        f"cap_partial_board={slug}" for slug in boards[:CAP_PARTIAL_BOARDS_LISTED]
    )
    if len(boards) > CAP_PARTIAL_BOARDS_LISTED:
        parts.append(f"cap_partial_boards_more={len(boards) - CAP_PARTIAL_BOARDS_LISTED}")
    return parts
