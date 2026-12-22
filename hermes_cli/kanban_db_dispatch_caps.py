"""The dispatcher's concurrency caps: what the host cap is, and how many
workers a cap counts across the whole fleet.

Split out of ``hermes_cli/kanban_db_dispatch`` (the facade). The facade keeps
the public names other packages import; this sibling owns the behaviour.

Every ``hermes_cli`` import here is LATE (inside the function), never at module
level: the facade and ``kanban_db`` import each other, so a module-level
import would close the cycle. Late-importing also keeps the facade the patch
seam — the conftest and the tests patch
``kanban_db_dispatch._system_memory_sample``, and a sibling that read its own
defining module would silently miss that patch (see root AGENTS.md).
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from pathlib import Path
from typing import Optional

_log = logging.getLogger(__name__)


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
    board. Fails open to 0 so a broken board doesn't brick dispatch on healthy ones.
    """
    try:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE status = 'running'"
            ).fetchone()[0]
        )
    except Exception as exc:  # health: allow BLE001 -- a board that cannot be counted must not brick dispatch on the healthy ones
        _log.debug("cannot count the running tasks: %s", exc)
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
) -> tuple[int, dict[str, int]]:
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
    Fails open per board.
    """
    # Late imports (see the module docstring): the board namespace is resolved
    # at call time, so a monkeypatched ``kanban_db`` is the one that is read
    # and no import cycle is closed.
    from hermes_cli import kanban_db as _kb
    from hermes_cli import kanban_db_connect as _kbc

    if current_path is None:
        try:
            current_path = str(_kb.kanban_db_path(board=board).expanduser().resolve())
        except Exception as exc:  # health: allow BLE001 -- an unresolvable board path leaves the exclusion empty, which only makes the cap stricter
            _log.debug("cannot resolve the current board's DB path: %s", exc)
            current_path = None
    try:
        boards = _kb.list_boards(include_archived=False)
    except Exception as exc:  # health: allow BLE001 -- a broken board enumeration fails open to "no other boards"
        _log.debug("cannot enumerate the boards: %s", exc)
        return 0, {}
    total = 0
    counts: dict[str, int] = {}
    seen_paths: set[str] = set()
    for meta in boards:
        slug = meta.get("slug") or _kb.DEFAULT_BOARD
        try:
            path = _kb.kanban_db_path(board=slug).expanduser()
            resolved = str(path.resolve())
            if current_path is not None and resolved == current_path:
                continue
            if not path.exists():
                continue
            # Two slugs can resolve to the SAME file (a board dir plus the
            # default board under an env pin). Counting that file twice would
            # inflate the cap's input, so dedupe on the resolved path.
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            other = _kbc.connect(board=slug)
            try:
                total += count_running_tasks(other)
                for prow in other.execute(
                    "SELECT assignee, COUNT(*) AS n FROM tasks "
                    "WHERE status = 'running' AND assignee IS NOT NULL "
                    "GROUP BY assignee"
                ):
                    name = prow["assignee"]
                    counts[name] = counts.get(name, 0) + int(prow["n"])
            finally:
                with contextlib.suppress(Exception):
                    other.close()
        except Exception as exc:  # health: allow BLE001 -- one unreadable board must not brick the caps for the healthy ones
            _log.debug("cannot count the running tasks of board %s: %s", slug, exc)
            continue
    return total, counts


def count_running_tasks_other_boards(board: Optional[str] = None) -> int:
    """Total ``running`` tasks across every board EXCEPT ``board``.

    Caps bound the HOST, but each board's tick only sees its own DB; without
    this a derived cap of N gets multiplied by the number of active boards.
    Boards are matched by resolved DB path, so ``HERMES_KANBAN_DB`` (pins every
    board to one file) yields 0. Fails open per board.
    """
    total, _counts = count_running_other_boards(board)
    return total
