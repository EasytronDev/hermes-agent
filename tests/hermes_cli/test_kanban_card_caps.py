"""Per-card worker ceilings (card t_32b4f1db).

A card may declare its own iteration / spend ceilings (``tasks.max_iterations`` /
``tasks.max_cost_usd``). The effective ceiling is ``min(card, profile)``: the card
TIGHTENS the profile's bound, never raises it, and the ceilings travel with the card's
context (``policy.kanban_json``) rather than a new environment variable.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
