"""Tests for the board-slug near-miss guard on the board-IMPORT path.

``hermes_cli.kanban_transfer.import_board`` creates a board directory and
moves a live ``kanban.db`` into it WITHOUT going through ``create_board()``:
it resolves the target slug, mkdirs ``<boards_root>/<slug>/`` and moves the
staged DB there.  The near-miss guard therefore has to run on THIS path too —
a guard that covers one path does not close the others.

Without it, exporting ``orchestrator-workflow`` and importing it as
``orchestrator-workflw`` leaves a typo'd board directory with a live
``kanban.db`` in it, which the sweeps' ``<boards_root>/*/kanban.db`` glob picks
up like any other board.

Covered here:

* the library path: importing a near-miss is refused and leaves NO board
  directory and NO live ``kanban.db``;
* the CLI path (``hermes kanban boards import``): a clean message, not a
  traceback, and nothing on disk;
* the dashboard path (``POST /boards/import``): HTTP 400, not a 500;
* the escape hatch: ``--force`` on the CLI and ``force=true`` on the API
  create the board anyway;
* the delegated-child fence still fires BEFORE anything is written.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

# Ensure the worktree (not the stale global clone) is first on sys.path.
_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_transfer as kt

CANONICAL = "orchestrator-workflow"
TYPO = "orchestrator-workflw"


@pytest.fixture
def fresh_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with no prior kanban state."""
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in (
        "HERMES_KANBAN_DB",
        "HERMES_KANBAN_WORKSPACES_ROOT",
        "HERMES_KANBAN_HOME",
        "HERMES_KANBAN_BOARD",
        "HERMES_DELEGATED_CHILD",
        "HERMES_DELEGATED_CHILD_CONTEXT",
    ):
        monkeypatch.delenv(var, raising=False)
    try:
        import hermes_constants

        hermes_constants._default_root_cache = None  # type: ignore[attr-defined]
    except Exception:
        pass
    with kbc._INIT_LOCK:
        kbc._INITIALIZED_PATHS.clear()
    yield home
    with kbc._INIT_LOCK:
        kbc._INITIALIZED_PATHS.clear()


def _archive_of(board: str, tmp_path: Path) -> str:
    """An export archive of ``board`` in the current (fresh_home) root."""
    return kt.export_board(board, str(tmp_path / f"{board}.tar.gz"))["archive"]


def _live_boards(boards_root: Path) -> list[str]:
    """The boards the sweeps' ``*/kanban.db`` glob would pick up."""
    if not boards_root.is_dir():
        return []
    return sorted(p.parent.name for p in boards_root.glob("*/kanban.db"))


# ---------------------------------------------------------------------------
# The library path
# ---------------------------------------------------------------------------


class TestImportGuard:
    """``import_board`` refuses a near-miss BEFORE it writes anything."""

    def test_import_refuses_a_near_miss_slug(self, fresh_home, tmp_path):
        kb.create_board(CANONICAL)
        archive = _archive_of(CANONICAL, tmp_path)

        with pytest.raises(ValueError) as excinfo:
            kt.import_board(archive, TYPO)

        message = str(excinfo.value)
        assert TYPO in message
        assert CANONICAL in message

    def test_refusal_leaves_no_board_directory(self, fresh_home, tmp_path):
        """The typo must not become a directory the sweeps would glob."""
        kb.create_board(CANONICAL)
        archive = _archive_of(CANONICAL, tmp_path)

        with pytest.raises(ValueError):
            kt.import_board(archive, TYPO)

        assert not (kb.board_dir(TYPO)).exists()
        assert [b["slug"] for b in kb.list_boards()] == ["default", CANONICAL]

    def test_refusal_leaves_no_live_kanban_db(self, fresh_home, tmp_path):
        """No live ``kanban.db`` for the typo — the exact hazard the guard exists for."""
        kb.create_board(CANONICAL)
        archive = _archive_of(CANONICAL, tmp_path)
        boards_root = kb.boards_root()

        with pytest.raises(ValueError):
            kt.import_board(archive, TYPO)

        assert TYPO not in _live_boards(boards_root)
        assert _live_boards(boards_root) == [CANONICAL]

    def test_the_canonical_board_is_untouched(self, fresh_home, tmp_path):
        kb.create_board(CANONICAL)
        archive = _archive_of(CANONICAL, tmp_path)

        with pytest.raises(ValueError):
            kt.import_board(archive, TYPO)

        # The board that was already here still has its own DB and metadata.
        assert (kb.board_dir(CANONICAL) / "kanban.db").exists()
        assert (kb.board_dir(CANONICAL) / "board.json").exists()

    def test_the_auto_suffix_cannot_launder_the_typo(self, fresh_home, tmp_path):
        """``--as <typo>`` must be refused even when the typo name is TAKEN.

        The runtime renames a taken slug to ``<slug>-N``, so a typo whose
        name already exists would land as ``<typo>-N`` — a shape the token
        rule reads as the runtime's own counter extension.  The operator's
        ACTUAL typo is what gets refused.
        """
        kb.create_board(CANONICAL)
        # A typo board that was born BEFORE the guard existed (or via
        # --force): its name is taken, so the runtime would rename the
        # import to <typo>-N.
        kb.create_board(TYPO, force=True)
        archive = _archive_of(CANONICAL, tmp_path)
        boards_root = kb.boards_root()

        with pytest.raises(ValueError) as excinfo:
            kt.import_board(archive, TYPO)

        assert TYPO in str(excinfo.value)
        assert CANONICAL in str(excinfo.value)
        # No <typo>-2 board was born.
        assert not kb.board_dir(f"{TYPO}-2").exists()
        assert f"{TYPO}-2" not in _live_boards(boards_root)

    def test_a_valid_slug_still_imports(self, fresh_home, tmp_path):
        """The guard must not break the ordinary import."""
        kb.create_board(CANONICAL)
        archive = _archive_of(CANONICAL, tmp_path)

        result = kt.import_board(archive, "brand-new-board")

        assert result["board"] == "brand-new-board"
        assert kb.board_exists("brand-new-board")
        assert (kb.board_dir("brand-new-board") / "kanban.db").exists()

    def test_force_creates_the_near_miss_anyway(self, fresh_home, tmp_path):
        """The escape hatch: an operator who means it gets the board."""
        kb.create_board(CANONICAL)
        archive = _archive_of(CANONICAL, tmp_path)

        result = kt.import_board(archive, TYPO, force=True)

        assert result["board"] == TYPO
        assert kb.board_exists(TYPO)
        assert (kb.board_dir(TYPO) / "kanban.db").exists()

    def test_the_delegated_child_fence_fires_before_anything_is_written(
        self, fresh_home, tmp_path, monkeypatch
    ):
        """A delegated child must not leave a half-written board behind."""
        kb.create_board(CANONICAL)
        archive = _archive_of(CANONICAL, tmp_path)
        boards_root = kb.boards_root()
        monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", "1")

        with pytest.raises(PermissionError):
            kt.import_board(archive, "brand-new-board")

        assert not kb.board_dir("brand-new-board").exists()
        assert "brand-new-board" not in _live_boards(boards_root)


# ---------------------------------------------------------------------------
# The CLI path
# ---------------------------------------------------------------------------


class TestCliImportGuard:
    """``hermes kanban boards import`` reports the refusal as a message."""

    def _run(self, tmp_path, args, kanban_home: Path):
        env = dict(os.environ)
        for var in (
            "HERMES_KANBAN_DB",
            "HERMES_KANBAN_TASK",
            "HERMES_KANBAN_BOARD",
            "HERMES_DELEGATED_CHILD",
            "HERMES_DELEGATED_CHILD_CONTEXT",
        ):
            env.pop(var, None)
        env["PYTHONPATH"] = str(_WORKTREE)
        env["HERMES_KANBAN_HOME"] = str(kanban_home)
        env["HOME"] = str(tmp_path / "home")
        (tmp_path / "home").mkdir(exist_ok=True)
        env["HERMES_HOME"] = str(tmp_path / "home")
        return subprocess.run(
            [sys.executable, "-m", "hermes_cli.main", "kanban", *args],
            capture_output=True, text=True, env=env, timeout=180, cwd=str(_WORKTREE),
            check=False,
        )

    def _archive_for(self, tmp_path, kanban_home: Path) -> str:
        """Export ``CANONICAL`` from a board root the CLI subprocess will share."""
        old_home = os.environ.get("HERMES_KANBAN_HOME")
        os.environ["HERMES_KANBAN_HOME"] = str(kanban_home)
        try:
            with kbc._INIT_LOCK:
                kbc._INITIALIZED_PATHS.clear()
            kb.create_board(CANONICAL)
            archive = kt.export_board(CANONICAL, str(tmp_path / f"{CANONICAL}.tar.gz"))["archive"]
        finally:
            if old_home is None:
                os.environ.pop("HERMES_KANBAN_HOME", None)
            else:
                os.environ["HERMES_KANBAN_HOME"] = old_home
            with kbc._INIT_LOCK:
                kbc._INITIALIZED_PATHS.clear()
        return archive

    def test_cli_import_refuses_a_near_miss_with_a_message(self, tmp_path):
        kanban_home = tmp_path / "kanban_home"
        kanban_home.mkdir()
        archive = self._archive_for(tmp_path, kanban_home)

        result = self._run(
            tmp_path, ["boards", "import", archive, "--as", TYPO], kanban_home
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert TYPO in combined
        assert CANONICAL in combined
        assert not (kanban_home / "kanban" / "boards" / TYPO).exists()

    def test_cli_import_force_creates_the_board(self, tmp_path):
        kanban_home = tmp_path / "kanban_home"
        kanban_home.mkdir()
        archive = self._archive_for(tmp_path, kanban_home)

        result = self._run(
            tmp_path, ["boards", "import", archive, "--as", TYPO, "--force"], kanban_home
        )

        assert result.returncode == 0, result.stderr
        assert (kanban_home / "kanban" / "boards" / TYPO / "kanban.db").exists()

    def test_cli_import_of_a_valid_slug_still_works(self, tmp_path):
        kanban_home = tmp_path / "kanban_home"
        kanban_home.mkdir()
        archive = self._archive_for(tmp_path, kanban_home)

        result = self._run(
            tmp_path, ["boards", "import", archive, "--as", "brand-new-board"], kanban_home
        )

        assert result.returncode == 0, result.stderr
        assert (kanban_home / "kanban" / "boards" / "brand-new-board" / "kanban.db").exists()


# ---------------------------------------------------------------------------
# The dashboard path
# ---------------------------------------------------------------------------


class TestDashboardImportGuard:
    """``POST /boards/import`` reports the refusal as HTTP 400."""

    def _endpoint(self):
        from plugins.kanban.dashboard.plugin_api import import_board_endpoint

        return import_board_endpoint

    def test_dashboard_import_refusal_is_a_clean_400(self, fresh_home, tmp_path):
        from plugins.kanban.dashboard.plugin_api import ImportBoardBody

        kb.create_board(CANONICAL)
        archive = _archive_of(CANONICAL, tmp_path)
        endpoint = self._endpoint()

        with pytest.raises(HTTPException) as excinfo:
            asyncio.run(endpoint(ImportBoardBody(archive=archive, slug=TYPO)))

        assert excinfo.value.status_code == 400
        detail = str(excinfo.value.detail)
        assert TYPO in detail
        assert CANONICAL in detail
        assert not kb.board_dir(TYPO).exists()

    def test_dashboard_import_refusal_leaves_no_live_kanban_db(self, fresh_home, tmp_path):
        from plugins.kanban.dashboard.plugin_api import ImportBoardBody

        kb.create_board(CANONICAL)
        archive = _archive_of(CANONICAL, tmp_path)
        boards_root = kb.boards_root()
        endpoint = self._endpoint()

        with pytest.raises(HTTPException):
            asyncio.run(endpoint(ImportBoardBody(archive=archive, slug=TYPO)))

        assert TYPO not in _live_boards(boards_root)

    def test_dashboard_import_force_creates_the_board(self, fresh_home, tmp_path):
        from plugins.kanban.dashboard.plugin_api import ImportBoardBody

        kb.create_board(CANONICAL)
        archive = _archive_of(CANONICAL, tmp_path)
        endpoint = self._endpoint()

        result = asyncio.run(endpoint(ImportBoardBody(archive=archive, slug=TYPO, force=True)))

        assert result["board"] == TYPO
        assert kb.board_exists(TYPO)

    def test_dashboard_import_of_a_valid_slug_still_works(self, fresh_home, tmp_path):
        from plugins.kanban.dashboard.plugin_api import ImportBoardBody

        kb.create_board(CANONICAL)
        archive = _archive_of(CANONICAL, tmp_path)
        endpoint = self._endpoint()

        result = asyncio.run(endpoint(ImportBoardBody(archive=archive, slug="brand-new-board")))

        assert result["board"] == "brand-new-board"
        assert kb.board_exists("brand-new-board")
