"""Per-card worker ceilings (card t_32b4f1db).

A card may declare its own iteration / spend ceilings (``tasks.max_iterations`` /
``tasks.max_cost_usd``). The effective ceiling is ``min(card, profile)``: the card
TIGHTENS the profile's bound, never raises it, and the ceilings travel with the card's
context (``policy.kanban_json``) rather than a new environment variable.

The CT-1..CT-5 group is the card's own acceptance criterion: it is measured on the
RECORDED FAILURE (``last_failure_error``), not on the units — a card that stops for
money must never read as a card that stopped for turns.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_card_caps as caps
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


# ---------------------------------------------------------------------------
# min(card, profile)
# ---------------------------------------------------------------------------


def test_effective_max_iterations_is_the_minimum_of_card_and_profile():
    """The card tightens the profile's bound and can never raise it."""
    assert caps.effective_max_iterations(300, 50) == 50
    assert caps.effective_max_iterations(300, 500) == 300
    assert caps.effective_max_iterations(300, None) == 300
    assert caps.effective_max_iterations(300, 0) == 300


# ---------------------------------------------------------------------------
# The carrier: the card's context (policy.kanban_json)
# ---------------------------------------------------------------------------


def test_card_caps_from_context_reads_the_carrier():
    parsed = caps.card_caps_from_context({"max_iterations": "7", "max_cost_usd": "1.25"})
    assert parsed.max_iterations == 7
    assert parsed.max_cost_usd == 1.25
    assert caps.card_caps_from_context({}) == caps.CardCaps()
    assert caps.card_caps_from_context(None) == caps.CardCaps()


def test_card_caps_from_policy_reads_kanban_json():
    class _Policy:
        kanban_json = json.dumps({"max_iterations": 9, "max_cost_usd": 2.5})

    parsed = caps.card_caps_from_policy(_Policy())
    assert parsed.max_iterations == 9
    assert parsed.max_cost_usd == 2.5
    assert caps.card_caps_from_policy(None) == caps.CardCaps()


# ---------------------------------------------------------------------------
# Binding the ceilings to a running agent
# ---------------------------------------------------------------------------


def test_apply_card_caps_clamps_the_agent_and_binds_the_spend_cap():
    class _Agent:
        max_iterations = 300

    agent = _Agent()
    caps.apply_card_caps(agent, caps.CardCaps(max_iterations=12, max_cost_usd=1.5))
    assert agent.max_iterations == 12
    assert getattr(agent, caps.COST_CAP_ATTR) == 1.5


def test_apply_card_caps_leaves_the_profile_bound_alone_without_a_card_ceiling():
    class _Agent:
        max_iterations = 300

    agent = _Agent()
    caps.apply_card_caps(agent, caps.CardCaps())
    assert agent.max_iterations == 300
    assert getattr(agent, caps.COST_CAP_ATTR) is None


# ---------------------------------------------------------------------------
# The spend ceiling
# ---------------------------------------------------------------------------


def test_cost_cap_exceeded_only_fires_with_a_ceiling():
    assert caps.cost_cap_exceeded(2.0, 1.0) is True
    assert caps.cost_cap_exceeded(0.9, 1.0) is False
    assert caps.cost_cap_exceeded(9.0, None) is False


def test_cost_budget_message_names_the_spend_ceiling():
    message = caps.cost_budget_message(2.0, 1.0)
    assert "Cost budget exhausted" in message
    assert "US$1.0000" in message


# ---------------------------------------------------------------------------
# Persistence: the caps survive the round trip through the board
# ---------------------------------------------------------------------------


def test_create_task_persists_the_caps(kanban_home):
    with kbc.connect() as conn:
        task_id = kb.create_task(
            conn, title="capped", assignee="ops", max_iterations=7, max_cost_usd=1.25,
        )
    with kbc.connect() as conn:
        task = kb.get_task(conn, task_id)
    assert task.max_iterations == 7
    assert task.max_cost_usd == 1.25


def test_create_task_without_caps_leaves_them_null(kanban_home):
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="uncapped", assignee="ops")
    with kbc.connect() as conn:
        task = kb.get_task(conn, task_id)
    assert task.max_iterations is None
    assert task.max_cost_usd is None


# ===========================================================================
# CT-1..CT-5 — the card's acceptance criterion, measured on the RECORDED
# FAILURE. A card that stopped for money must never read as a card that
# stopped for turns, and a card without a ceiling must keep the profile's.
# ===========================================================================


class _Worker:
    """The slice of the agent the two exit paths read."""

    def __init__(self, *, max_iterations=300, spent_usd=0.0, cost_cap=None):
        self.max_iterations = max_iterations
        self.iteration_budget = SimpleNamespace(
            remaining=max_iterations, used=max_iterations, max_total=max_iterations,
        )
        self.session_estimated_cost_usd = spent_usd
        self.quiet_mode = True
        setattr(self, caps.COST_CAP_ATTR, cost_cap)
        self._safe_print = lambda *a, **k: None
        self._emit_diagnostic_status = lambda *a, **k: None
        self._handle_max_iterations = lambda messages, count: "summary"
        self._response_was_previewed = False
        self._reused_response_text = None
        self._pending_verification_response = None


def _finalize(worker, *, exit_reason="unknown", api_call_count=300):
    """Run the finalizer's budget/cost resolution over a worker."""
    from agent.turn_finalizer import _resolve_budget_fallback

    return _resolve_budget_fallback(
        worker,
        final_response=None,
        api_call_count=api_call_count,
        interrupted=False,
        failed=False,
        messages=[],
        _turn_exit_reason=exit_reason,
        _pending_verification_response=None,
        _pending_verification_response_previewed=False,
        logger=MagicMock(name="logger"),
    )


@pytest.fixture
def recorded_failure(monkeypatch):
    """Capture the failure the worker would record on the card."""
    record = MagicMock(name="record_task_failure")
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_card")
    monkeypatch.setattr("hermes_cli.kanban_db_connect.connect", lambda: conn)
    monkeypatch.setattr("hermes_cli.kanban_db_dispatch._record_task_failure", record)
    return record


def _error_text(record):
    """The ``last_failure_error`` the card would carry."""
    return record.call_args.kwargs["error"]


def test_ct1_the_recorded_failure_names_the_cards_own_iteration_ceiling(recorded_failure):
    """CT-1: a card with ``max_iterations`` stops at ITS number, not the profile's."""
    worker = _Worker(max_iterations=50)
    _finalize(worker, api_call_count=50)

    recorded_failure.assert_called_once()
    error = _error_text(recorded_failure)
    assert "50" in error
    assert "300" not in error


def test_ct2_a_card_without_a_ceiling_keeps_the_profile_ceiling(recorded_failure):
    """CT-2: no card ceiling -> the profile's cap still bounds the worker."""
    worker = _Worker(max_iterations=300)
    _finalize(worker, api_call_count=300)

    recorded_failure.assert_called_once()
    error = _error_text(recorded_failure)
    assert "300" in error
    assert "Iteration budget exhausted" in error


def test_ct3_the_recorded_failure_names_the_cost_ceiling_distinctly(recorded_failure):
    """CT-3: a card out of MONEY says so — and never reads like the turn ceiling."""
    worker = _Worker(max_iterations=300, spent_usd=2.0, cost_cap=1.0)
    _finalize(worker, exit_reason=caps.COST_BUDGET_EXIT_REASON, api_call_count=3)

    recorded_failure.assert_called_once()
    error = _error_text(recorded_failure)
    assert "Cost budget exhausted" in error
    assert "US$1.0000" in error
    assert "Iteration budget exhausted" not in error


def test_ct4_a_cost_ceiling_above_the_spend_does_not_stop_the_worker(recorded_failure):
    """CT-4: a generous cost ceiling never stops a worker that is still under it."""
    worker = _Worker(max_iterations=300, spent_usd=0.5, cost_cap=10.0)
    _finalize(worker, exit_reason="unknown", api_call_count=3)

    recorded_failure.assert_not_called()


def test_ct5_the_ceiling_is_the_minimum_of_card_and_profile(recorded_failure):
    """CT-5: a card asking for 500 under a 300-turn profile still stops at 300."""
    # The profile's bound is 300 and the card asks for 500: the effective bound is
    # min(card, profile) = 300, so the profile is never overridden upward.
    effective = caps.effective_max_iterations(300, 500)
    assert effective == 300

    worker = _Worker(max_iterations=effective)
    _finalize(worker, api_call_count=300)

    recorded_failure.assert_called_once()
    error = _error_text(recorded_failure)
    assert "300" in error
    assert "500" not in error


# ===========================================================================
# C1 — the DECLARATION SURFACE. A card declares its ceilings through a
# surface a human or a model actually uses (the CLI, the MCP tool), and the
# ceilings are read back from the board: a cap that dies at the boundary is
# a cap that never exists.
# ===========================================================================


def _cli_args(argv):
    """Parse 'hermes kanban create ...' through the REAL parser."""
    import argparse

    root = argparse.ArgumentParser(prog="hermes")
    kc.build_parser(root.add_subparsers())
    return root.parse_args(["kanban", "create", *argv])


def _cli_create(argv):
    """Run the REAL 'hermes kanban create' command line."""
    return kc._cmd_create(_cli_args(argv))


def test_the_cli_parser_exposes_both_ceiling_flags():
    """The flags exist on the surface that declares a card's ceilings."""
    args = _cli_args(["capped", "--max-iterations", "7", "--max-cost-usd", "1.25"])
    assert args.max_iterations == 7
    assert args.max_cost_usd == 1.25


def test_the_cli_surface_writes_the_ceilings_and_they_read_back(kanban_home, tmp_path):
    """'hermes kanban create --max-iterations/--max-cost-usd' persists both
    ceilings, and they come back off the board the command wrote to."""
    workspace = tmp_path / "ws"
    workspace.mkdir()

    rc = _cli_create([
        "capped-card", "--assignee", "default",
        "--max-iterations", "7", "--max-cost-usd", "1.25",
        "--workspace", f"dir:{workspace}",
    ])
    assert rc == 0

    with kbc.connect() as conn:
        cards = [t for t in kb.list_tasks(conn) if t.title == "capped-card"]
    assert len(cards) == 1
    card = cards[0]
    assert card.max_iterations == 7
    assert card.max_cost_usd == 1.25


def test_the_cli_surface_leaves_the_ceilings_unset_when_not_declared(kanban_home, tmp_path):
    """Omitting the flags means 'no ceiling of its own' — not a zero cap."""
    workspace = tmp_path / "ws"
    workspace.mkdir()

    rc = _cli_create([
        "plain-card", "--assignee", "default", "--workspace", f"dir:{workspace}",
    ])
    assert rc == 0

    with kbc.connect() as conn:
        card = next(t for t in kb.list_tasks(conn) if t.title == "plain-card")
    assert card.max_iterations is None
    assert card.max_cost_usd is None


def test_the_mcp_tool_surface_writes_the_ceilings_and_they_read_back(kanban_home):
    """The MCP 'kanban_create' tool carries the same two ceilings, and they
    survive the tool boundary too."""
    from tools import kanban_tools as kt

    payload = json.loads(kt._handle_create({
        "title": "mcp-capped", "assignee": "default",
        "max_iterations": 7, "max_cost_usd": 1.25,
    }))
    assert payload["ok"] is True

    with kbc.connect() as conn:
        card = kb.get_task(conn, payload["task_id"])
    assert card.max_iterations == 7
    assert card.max_cost_usd == 1.25


def test_the_mcp_schema_declares_both_ceilings():
    """The tool schema a model reads advertises the two ceilings."""
    from tools.kanban_tools_schemas import KANBAN_CREATE_SCHEMA

    properties = KANBAN_CREATE_SCHEMA["parameters"]["properties"]
    assert properties["max_iterations"]["type"] == "integer"
    assert properties["max_cost_usd"]["type"] == "number"
