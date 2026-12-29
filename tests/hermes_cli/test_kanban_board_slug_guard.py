"""Tests for the board-slug near-miss guard (``hermes_cli.kanban_db_slug``).

The guard is the *creation-time* half of the typo defence: a syntactically
legal slug that is one character away from an existing board (``orthestrator-
workflow`` beside ``orchestrator-workflow``) is refused before the board
directory is created, because the sweeps glob ``<boards_root>/*/kanban.db``
and would otherwise pick the typo up like any other board.

Covered here:

* the near-miss rule itself (typos flagged, legitimate extensions not);
* ``create_board`` refusing a near-miss slug *before* the directory exists;
* the happy path (a valid slug is accepted, an existing board is idempotent);
* the CLI surface: a clean message, not a traceback.
"""

from __future__ import annotations

import json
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
from hermes_cli import kanban_db_boards as kbb
from hermes_cli import kanban_db_slug as kbs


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
    ):
        monkeypatch.delenv(var, raising=False)
    try:
        import hermes_constants

        hermes_constants._default_root_cache = None  # type: ignore[attr-defined]
    except Exception:
        pass
    import hermes_cli.kanban_db_connect as kbc

    with kbc._INIT_LOCK:
        kbc._INITIALIZED_PATHS.clear()
    yield home
    with kbc._INIT_LOCK:
        kbc._INITIALIZED_PATHS.clear()


# ---------------------------------------------------------------------------
# The rule itself
# ---------------------------------------------------------------------------


class TestNearMissRule:
    """``near_miss_board``: which existing board a new slug resembles."""

    @pytest.mark.parametrize(
        "typo,canonical",
        [
            ("orthestrator-workflow", "orchestrator-workflow"),
            ("fronted-v2", "frontend-v2"),
            ("method-improvment", "method-improvement"),
            ("orchestrator-workflw", "orchestrator-workflow"),
            ("trading-live-validaton", "trading-live-validation"),
            ("account-xary", "account-xray"),
            ("orchestrato-workflow", "orchestrator-workflow"),
            ("orchestrato-workflw", "orchestrator-workflow"),
            ("trading-live-validdation", "trading-live-validation"),
            # TRUNCATION of the last character — the class a raw prefix test
            # swallowed (``existing.startswith(new_slug)``).
            ("orchestrator-workflo", "orchestrator-workflow"),
            ("method-improvemen", "method-improvement"),
            ("trading-live-validatio", "trading-live-validation"),
            ("account-xra", "account-xray"),
            ("backend-serve", "backend-server"),
            # DUPLICATION of the last character — the class the mirror of the
            # prefix test swallowed (``new_slug.startswith(existing)``).
            ("orchestrator-workfloww", "orchestrator-workflow"),
            ("method-improvementt", "method-improvement"),
            ("trading-live-validationn", "trading-live-validation"),
            ("account-xrayy", "account-xray"),
            ("backend-serverr", "backend-server"),
        ],
    )
    def test_flags_real_typos(self, typo, canonical):
        assert kbs.near_miss_board(typo, [canonical]) == canonical

    @pytest.mark.parametrize(
        "new,existing",
        [
            # A prefix-extension is a NEW board, not a typo.
            ("setup", "setups"),
            ("setups", "setup"),
            ("orchestrator-workflows", "orchestrator-workflow"),
            ("method-improvements", "method-improvement"),
            ("account-xrays", "account-xray"),
            # A version bump is a NEW board, not a typo.
            ("frontend-v3", "frontend-v2"),
            ("frontend-v2", "frontend-v3"),
            # The runtime's own ``<slug>-N`` counters.
            ("default-2", "default-3"),
            ("default-3", "default-2"),
            ("default-2", "default"),
        ],
    )
    def test_ignores_legitimate_extensions(self, new, existing):
        assert kbs.near_miss_board(new, [existing]) is None

    @pytest.mark.parametrize(
        "new,existing",
        [
            # Short names: one character is a large fraction of the name, so
            # genuinely distinct boards would collide.  The length floor is
            # what keeps them apart.
            ("proja", "projb"),
            ("proj-a", "proj-b"),
            ("alpha", "beta"),
            ("alpha", "gamma"),
            ("projx", "proj-board"),
            ("worker-own-board", "target-board"),
        ],
    )
    def test_short_names_are_not_near_misses(self, new, existing):
        assert kbs.near_miss_board(new, [existing]) is None

    @pytest.mark.parametrize(
        "new",
        [
            "brand-new-board",
            "trading",
            "my-workflow",
            "x",
            "validation",
            "sprints",
            "frontend-v4",
            "method-improvement-v2",
            "trading-live-validation-backtest",
        ],
    )
    def test_ignores_unrelated_slugs(self, new):
        existing = [
            "account-xray",
            "backtest-sprint",
            "frontend-v2",
            "method-improvement",
            "orchestrator-workflow",
            "setups",
            "strategy-processor-sprint",
            "trading-live-validation",
        ]
        assert kbs.near_miss_board(new, existing) is None

    def test_no_candidates_returns_none(self):
        assert kbs.near_miss_board("anything", []) is None

    def test_empty_slug_returns_none(self):
        assert kbs.near_miss_board("", ["orchestrator-workflow"]) is None

    def test_every_candidate_above_the_cutoff_is_examined(self):
        """A legitimate neighbour must not hide a real typo behind it.

        ``worker-pool-v2`` is a legitimate relative of ``worker-pool`` and
        scores HIGHER than the typo does, so a scan that only looked at the
        closest match would stop there and miss ``worker-pooll`` entirely.
        The scan has to walk the whole candidate list.
        """
        assert kbs.near_miss_board("worker-pooll", ["worker-pool-v2", "worker-pool"]) == "worker-pool"

    def test_a_duplicated_digit_is_a_typo_not_a_version_bump(self):
        """``worker-pool-1`` -> ``worker-pool-11`` is a mistyped key.

        Decided explicitly: the second number is the first one REPEATED, so
        it is a typo.  Two DIFFERENT numbers (``-1`` vs ``-2``) are a version
        bump and stay legitimate.
        """
        assert kbs.near_miss_board("worker-pool-11", ["worker-pool-1"]) == "worker-pool-1"
        assert kbs.near_miss_board("worker-pool-1", ["worker-pool-11"]) == "worker-pool-11"
        assert kbs.near_miss_board("worker-pool-2", ["worker-pool-1"]) is None


# ---------------------------------------------------------------------------
# create_board
# ---------------------------------------------------------------------------


class TestCreateBoardGuard:
    """The guard fires BEFORE the board directory is created."""

    def test_near_miss_slug_is_refused(self, fresh_home):
        kbb.create_board("orchestrator-workflow")
        with pytest.raises(ValueError) as excinfo:
            kbb.create_board("orthestrator-workflow")
        message = str(excinfo.value)
        assert "orthestrator-workflow" in message
        assert "orchestrator-workflow" in message

    def test_refusal_leaves_no_directory(self, fresh_home):
        """The typo must not become a directory the sweeps would glob."""
        kbb.create_board("orchestrator-workflow")
        boards_root = kb.boards_root()
        with pytest.raises(ValueError):
            kbb.create_board("orthestrator-workflow")
        assert not (boards_root / "orthestrator-workflow").exists()
        assert [b["slug"] for b in kbb.list_boards()] == ["default", "orchestrator-workflow"]

    def test_valid_slug_is_accepted(self, fresh_home):
        meta = kbb.create_board("brand-new-board")
        assert meta["slug"] == "brand-new-board"
        assert kb.board_exists("brand-new-board")

    def test_existing_board_is_idempotent(self, fresh_home):
        kbb.create_board("orchestrator-workflow")
        # Re-creating an existing board is the mkdir -p path, not a new one.
        meta = kbb.create_board("orchestrator-workflow")
        assert meta["slug"] == "orchestrator-workflow"

    def test_legitimate_extension_is_accepted(self, fresh_home):
        """``frontend-v3`` beside ``frontend-v2`` must not be blocked."""
        kbb.create_board("frontend-v2")
        kbb.create_board("frontend-v3")
        assert kb.board_exists("frontend-v3")

    def test_prefix_extension_is_accepted(self, fresh_home):
        kbb.create_board("setup")
        kbb.create_board("setups")
        assert kb.board_exists("setups")

    def test_force_creates_the_near_miss_anyway(self, fresh_home):
        """The escape hatch: a name that reads like a typo but is intended."""
        kbb.create_board("orchestrator-workflow")
        meta = kbb.create_board("orthestrator-workflow", force=True)
        assert meta["slug"] == "orthestrator-workflow"
        assert kb.board_exists("orthestrator-workflow")


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------


class TestCliGuard:
    """The CLI reports the refusal as a message, not a traceback."""

    def _run(self, tmp_path, monkeypatch, args):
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
        env["HERMES_KANBAN_HOME"] = str(tmp_path / "kanban_home")
        env["HOME"] = str(tmp_path / "home")
        (tmp_path / "home").mkdir(exist_ok=True)
        env["HERMES_HOME"] = str(tmp_path / "home")
        return subprocess.run(
            [sys.executable, "-m", "hermes_cli.main", "kanban", *args],
            capture_output=True, text=True, env=env, timeout=180, cwd=str(_WORKTREE),
            check=False,
        )

    def test_cli_refuses_near_miss_with_a_message(self, tmp_path, monkeypatch):
        first = self._run(tmp_path, monkeypatch, ["boards", "create", "orchestrator-workflow"])
        assert first.returncode == 0, first.stderr
        second = self._run(tmp_path, monkeypatch, ["boards", "create", "orthestrator-workflow"])
        assert second.returncode != 0
        combined = second.stdout + second.stderr
        assert "Traceback" not in combined
        assert "orthestrator-workflow" in combined
        assert "orchestrator-workflow" in combined
        assert not (tmp_path / "kanban_home" / "kanban" / "boards" / "orthestrator-workflow").exists()

    def test_cli_accepts_a_valid_slug(self, tmp_path, monkeypatch):
        result = self._run(tmp_path, monkeypatch, ["boards", "create", "brand-new-board"])
        assert result.returncode == 0, result.stderr
        board_dir = tmp_path / "kanban_home" / "kanban" / "boards" / "brand-new-board"
        assert (board_dir / "board.json").exists()
        assert (board_dir / "kanban.db").exists()

    def test_cli_list_is_unchanged_by_a_refused_create(self, tmp_path, monkeypatch):
        """A refused creation must not change what the system sees."""
        self._run(tmp_path, monkeypatch, ["boards", "create", "orchestrator-workflow"])
        before = self._run(tmp_path, monkeypatch, ["boards", "list", "--json"])
        self._run(tmp_path, monkeypatch, ["boards", "create", "orthestrator-workflow"])
        after = self._run(tmp_path, monkeypatch, ["boards", "list", "--json"])
        assert before.returncode == 0, before.stderr
        assert after.returncode == 0, after.stderr
        before_slugs = sorted(b["slug"] for b in json.loads(before.stdout))
        after_slugs = sorted(b["slug"] for b in json.loads(after.stdout))
        assert before_slugs == after_slugs
        assert "orthestrator-workflow" not in after_slugs


# ---------------------------------------------------------------------------
# Dashboard surface
# ---------------------------------------------------------------------------


class TestDashboardGuard:
    """The dashboard reports the refusal as HTTP 400, not a 500."""

    def test_dashboard_refusal_is_a_clean_400(self, fresh_home):
        from plugins.kanban.dashboard.plugin_api import CreateBoardBody
        from plugins.kanban.dashboard.plugin_api import create_board_endpoint

        create_board_endpoint(CreateBoardBody(slug="orchestrator-workflow"))
        with pytest.raises(HTTPException) as excinfo:
            create_board_endpoint(CreateBoardBody(slug="orthestrator-workflow"))
        assert excinfo.value.status_code == 400
        detail = str(excinfo.value.detail)
        assert "orthestrator-workflow" in detail
        assert "orchestrator-workflow" in detail

    def test_dashboard_still_accepts_a_valid_slug(self, fresh_home):
        from plugins.kanban.dashboard.plugin_api import CreateBoardBody
        from plugins.kanban.dashboard.plugin_api import create_board_endpoint

        create_board_endpoint(CreateBoardBody(slug="orchestrator-workflow"))
        result = create_board_endpoint(CreateBoardBody(slug="orchestrator-workflows"))
        assert result["board"]["slug"] == "orchestrator-workflows"
