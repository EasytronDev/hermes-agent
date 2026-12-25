"""ADR-0118: the prior-attempt window is selected by CONTENT, not recency.

Two points, one file each:

  * ``hermes_cli.kanban_db_context`` — the SELECTION. The window is filled by
    the informative runs (a non-empty summary OR a ``metadata.worker_output``);
    the runs that carry nothing are aggregated into one line instead of taking
    slots, and the attempt numbering stays the run's real position.

  * ``hermes_cli.kanban_db_dispatch_capture`` — the CAPTURE. The worker's own
    last words, without the CLI chrome that used to sit at the end of the log.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_context as kctx
from hermes_cli import kanban_db_dispatch_capture as cap


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    # The board tree is pinned by HERMES_KANBAN_HOME, not HERMES_HOME
    # (kanban_db.kanban_home: the board is shared across profiles by design).
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _add_run(conn, task_id: str, *, summary=None, worker_output=None, error=None,
             outcome="crashed", profile="backend", at: int | None = None) -> int:
    """Insert a closed run directly, so the test controls every field."""
    now = int(time.time()) if at is None else at
    metadata = {"worker_output": worker_output} if worker_output is not None else {}
    cur = conn.execute(
        """
        INSERT INTO task_runs (
            task_id, profile, status, outcome, summary, error, metadata,
            started_at, ended_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            task_id, profile, outcome, outcome, summary, error,
            json.dumps(metadata), now, now,
        ),
    )
    return int(cur.lastrowid or 0)


def _new_task(conn, title: str = "t") -> str:
    return kb.create_task(conn, title=title, body="b", assignee="backend")


# ---------------------------------------------------------------------------
# PONTO 1 — the selection
# ---------------------------------------------------------------------------


def test_quota_wall_runs_do_not_occupy_window_slots(kanban_home):
    """A card whose recent attempts were all quota walls still shows its real work.

    Before ADR-0118 the window was the ten most RECENT runs, so a burst of
    empty requeues pushed every informative run out of the next worker's view.
    """
    with kbc.connect() as conn:
        tid = _new_task(conn)
        # 8 informative runs (older), then 14 empty ones (the quota wall).
        for i in range(8):
            _add_run(conn, tid, summary=f"real work {i}", at=1000 + i)
        for i in range(14):
            _add_run(conn, tid, error="exited rate-limited (quota wall)",
                     outcome="rate_limited", at=2000 + i)

        lines: list[str] = []
        kctx._ctx_prior_attempts(lines, conn, tid, int(time.time()))

    body = "\n".join(lines)
    # Every informative run is reachable: none was crowded out.
    for i in range(8):
        assert f"real work {i}" in body
    # The empty runs are aggregated, not rendered one by one.
    assert body.count("_ctx_note_") == 1
    assert "14" in body


def test_window_still_caps_at_ten_informative_attempts(kanban_home):
    """The cap is unchanged: 10 informative runs, not 10 runs of any kind."""
    with kbc.connect() as conn:
        tid = _new_task(conn)
        for i in range(25):
            _add_run(conn, tid, summary=f"work {i}", at=1000 + i)

        lines: list[str] = []
        kctx._ctx_prior_attempts(lines, conn, tid, int(time.time()))

    body = "\n".join(lines)
    assert body.count("### Attempt") == 10
    # The newest ten are the ones shown.
    assert "work 24" in body
    assert "work 15" in body
    assert "work 14" not in body


def test_attempt_numbering_keeps_the_real_position(kanban_home):
    """The header shows the run's REAL position in the history.

    The informative runs are not contiguous (empty runs sit between them), so
    renumbering them 1..N would make the window disagree with the board.
    """
    with kbc.connect() as conn:
        tid = _new_task(conn)
        _add_run(conn, tid, summary="first", at=1000)
        for i in range(5):
            _add_run(conn, tid, error="quota wall", outcome="rate_limited", at=2000 + i)
        _add_run(conn, tid, summary="sixth", at=3000)

        lines: list[str] = []
        kctx._ctx_prior_attempts(lines, conn, tid, int(time.time()))

    body = "\n".join(lines)
    assert "### Attempt 1" in body
    assert "### Attempt 7" in body
    assert "### Attempt 6" not in body


def test_run_with_worker_output_is_informative(kanban_home):
    """A dead worker leaves a ``metadata.worker_output`` — that IS content."""
    with kbc.connect() as conn:
        tid = _new_task(conn)
        _add_run(conn, tid, worker_output="measured: 12/12 tests pass", at=1000)
        for i in range(12):
            _add_run(conn, tid, error="quota wall", outcome="rate_limited", at=2000 + i)

        lines: list[str] = []
        kctx._ctx_prior_attempts(lines, conn, tid, int(time.time()))

    body = "\n".join(lines)
    assert "measured: 12/12 tests pass" in body


def test_error_alone_is_not_content(kanban_home):
    """A run whose only text is the quota-wall error carries no content."""
    with kbc.connect() as conn:
        tid = _new_task(conn)
        _add_run(conn, tid, error="exited rate-limited (quota wall)",
                 outcome="rate_limited", at=1000)

        lines: list[str] = []
        kctx._ctx_prior_attempts(lines, conn, tid, int(time.time()))

    body = "\n".join(lines)
    assert "exited rate-limited" not in body
    assert "_ctx_note_" in body


def test_a_card_with_ten_informative_runs_still_shows_ten(kanban_home):
    """The case that already worked must not regress (ADR-0118's counter-test)."""
    with kbc.connect() as conn:
        tid = _new_task(conn)
        _add_run(conn, tid, error="one quota wall", outcome="rate_limited", at=1000)
        for i in range(10):
            _add_run(conn, tid, summary=f"work {i}", at=2000 + i)

        lines: list[str] = []
        kctx._ctx_prior_attempts(lines, conn, tid, int(time.time()))

    body = "\n".join(lines)
    assert body.count("### Attempt") == 10
    for i in range(10):
        assert f"work {i}" in body


# ---------------------------------------------------------------------------
# PONTO 2 — the capture
# ---------------------------------------------------------------------------


def _write_log(home: Path, board: str, task_id: str, text: str) -> None:
    """Write a worker log where the runtime will look for it.

    ``kanban_db.worker_logs_dir`` resolves to
    ``<HERMES_KANBAN_HOME>/kanban/boards/<slug>/logs``.
    """
    logs = home / "kanban" / "boards" / board / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"{task_id}.log").write_text(text, encoding="utf-8")


def test_capture_keeps_the_measurement_not_the_chrome(kanban_home):
    """The measurement sits in the MIDDLE of the log; the chrome ends it.

    The old capture took the last 400 bytes of the tail, which was the CLI's
    own exit summary — the worker had already printed its finding.
    """
    board = "b1"
    tid = "t_capture"
    _write_log(kanban_home, board, tid, "\n".join([
        "Session: local-abc123",
        "veredict: 14 tests passed, 0 failed, build EXIT=0",
        "Kanban owner refused: Kanban execution unknown; retained by owner",
        "Session:        20260916_133949_00ba46",
        "Title:          Work kanban task t_capture",
        "Duration:       5m 6s",
        "Messages:       158 (1 user, 156 tool calls)",
        "Resume this session with: hermes --resume 20260916_133949_00ba46",
        "[kanban-worker-exit] rc=0",
    ]))

    out = cap.worker_final_output(tid, board=board)

    assert "14 tests passed" in out
    assert "Kanban owner refused" not in out
    assert "Session:" not in out
    assert "Messages:" not in out
    assert "Resume this session with" not in out
    assert "[kanban-worker-exit]" not in out


def test_capture_is_empty_when_the_log_holds_only_chrome(kanban_home):
    """A capture of pure chrome is worse than none: it makes an empty run look
    informative, and the window is selected by content."""
    board = "b1"
    tid = "t_empty"
    _write_log(kanban_home, board, tid, "\n".join([
        "Session: local-abc123",
        "[kanban-worker-exit] rc=75",
    ]))

    assert cap.worker_final_output(tid, board=board) == ""


def test_capture_keeps_a_warning_the_worker_wrote(kanban_home):
    """An unrecognized warning is the worker's own text, not runtime chrome."""
    board = "b1"
    tid = "t_warn"
    _write_log(kanban_home, board, tid, "\n".join([
        "⚠️ the migration 0042 has not been applied on prod yet",
        "[kanban-worker-exit] rc=1",
    ]))

    out = cap.worker_final_output(tid, board=board)
    assert "migration 0042" in out


def test_capture_respects_the_context_budget(kanban_home):
    """The capture must fit the metadata JSON the context renderer caps at 4 KB."""
    board = "b1"
    tid = "t_big"
    _write_log(kanban_home, board, tid, "x" * 50_000 + " 12/12 tests passed")

    out = cap.worker_final_output(tid, board=board)

    metadata = {"pid": 1, "claimer": "c:1", "exit_code": 75, "worker_output": out}
    assert len(json.dumps(metadata, ensure_ascii=False, sort_keys=True)) <= 4096


def test_capture_survives_a_missing_log(kanban_home):
    """A missing log is not an error: the capture returns empty."""
    assert cap.worker_final_output("t_does_not_exist", board="nope") == ""


def test_capture_never_raises_when_the_log_cannot_be_read(kanban_home, monkeypatch):
    """The capture's contract is "never raises" — and the log read can fail hard.

    ``read_worker_log`` resolves the log path BEFORE its own ``try`` block, so
    its ``except OSError`` covers only the read. The resolution reaches
    ``Path.home()``, which raises ``RuntimeError`` when HOME is unset and the
    uid has no /etc/passwd entry — an exception that is neither OSError nor
    ValueError.

    The capture runs inside ``_classify_dead_worker``, inside the reclaim
    sweep's ``write_txn``: an escaping exception aborts the whole sweep and
    leaves dead cards 'running'. So the capture must swallow it.
    """

    def _boom(*_args, **_kwargs):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(kb, "read_worker_log", _boom)

    assert cap.worker_final_output("t_raises", board="b1") == ""


def test_capture_never_raises_when_the_home_is_unresolvable(kanban_home, monkeypatch):
    """The real chain: an unresolvable home makes the log path resolution raise.

    This exercises the production path (no monkeypatch of ``read_worker_log``):
    ``read_worker_log`` -> ``worker_log_path`` -> ``worker_logs_dir`` ->
    ``board_dir`` -> ``boards_root`` -> ``kanban_home`` ->
    ``get_default_hermes_root`` -> ``Path.home()``.
    """
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(_raise_no_home))

    assert cap.worker_final_output("t_no_home", board="b1") == ""


def _raise_no_home() -> Path:
    raise RuntimeError("Could not determine home directory.")
