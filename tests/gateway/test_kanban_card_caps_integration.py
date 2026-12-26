"""The per-card worker ceilings, END TO END (card t_79d274db — C2 of t_4a8d62c5).

The C1 suite (``tests/hermes_cli/test_kanban_card_caps.py``) proves the UNITS: a card's
ceiling is parsed, stored on the board and read back. It does not prove the WIRING — the
reviewer's B2 finding on PR #36: three real mutations of the diff (the enforcement, the
wiring, the carrier) left that suite GREEN. A cap that dies at the boundary is a cap that
never exists.

This file is the counter-test. It walks the three seams with the REAL functions — the
carrier (``gateway/session_kanban.py::build_kanban_policy``), the wiring
(``agent/managed_worker.py::execute``) and the enforcement
(``agent/turn_iteration_prep.py::begin_iteration``) — starting from a card DECLARED
through a real surface, so removing any one of the three seams turns this file RED:

  M1 (enforcement)  the cost comparison BEFORE the next provider call.
  M2 (wiring)       ``effective_max_iterations`` + ``apply_card_caps``.
  M3 (carrier)      the card's own numbers into ``policy.kanban_json``.

The three seams, as the review measured them:
  M1  agent/turn_iteration_prep.py:404-416  (inside ``begin_iteration``)
  M2  agent/managed_worker.py:367-371 and :396  (inside ``execute``)
  M3  gateway/session_kanban.py:62-70  (inside ``build_kanban_policy``)

The ceilings are DECLARED, never injected by hand: the card's numbers travel the carrier
the card's other values already travel, and the turn that stops is stopped by the real
enforcement reading the real agent's real spend — not by a hand-set exit reason.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.iteration_budget import IterationBudget
from hermes_cli import kanban as kc
from hermes_cli import kanban_card_caps as caps
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

from tests.gateway.test_managed_worker_route_key import _execute as _run_real_worker
from tests.hermes_cli.test_kanban_card_caps import _cli_args

#: The profile's own turn bound — the card may TIGHTEN it, never raise it.
PROFILE_MAX_TURNS = 300
#: The ceilings the declared card carries.
CARD_MAX_ITERATIONS = 7
CARD_MAX_COST_USD = 1.25
#: The fixture provider's credential (a fake; the route is resolved, never called).
KEY_ENV = 'KB_C2_FIXTURE_KEY'
BASE_URL = 'http://127.0.0.1:9/v1'


# ---------------------------------------------------------------------------
# The board the card is declared on, and the policy the worker is given
# ---------------------------------------------------------------------------


@pytest.fixture
def board(tmp_path, monkeypatch):
    """An isolated board (its own DB under a temp HERMES_HOME) — never a live one."""
    home = tmp_path / '.hermes'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.delenv('HERMES_KANBAN_HOME', raising=False)
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_KANBAN_BOARD', raising=False)
    monkeypatch.delenv('HERMES_KANBAN_TASK', raising=False)
    monkeypatch.delenv('HERMES_KANBAN_WORKSPACE', raising=False)
    monkeypatch.delenv('HERMES_KANBAN_WORKSPACES_ROOT', raising=False)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def worker_env(monkeypatch):
    """The environment the worker binds, and the cwd it chdir's into, restored after."""
    saved_env = dict(os.environ)
    saved_cwd = os.getcwd()
    monkeypatch.setenv(KEY_ENV, 'fake-fixture-key')
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        os.chdir(saved_cwd)


def _config():
    """The profile config the worker's policy is built from (the 300-turn profile bound)."""
    return {
        'model': {'default': 'loop-model', 'provider': 'custom:fixture', 'base_url': BASE_URL,
                  'api_mode': 'chat_completions'},
        'custom_providers': [{'name': 'fixture', 'base_url': BASE_URL, 'key_env': KEY_ENV,
                              'api_mode': 'chat_completions'}],
        'platform_toolsets': {'cli': ['terminal']},
        'agent': {'max_turns': PROFILE_MAX_TURNS},
    }


def _declare_card(title, workspace, *, max_iterations=None, max_cost_usd=None):
    """Declare a card through the REAL 'hermes kanban create' command line."""
    argv = [title, '--assignee', 'default', '--workspace', f'dir:{workspace}']
    if max_iterations is not None:
        argv += ['--max-iterations', str(max_iterations)]
    if max_cost_usd is not None:
        argv += ['--max-cost-usd', str(max_cost_usd)]
    assert kc._cmd_create(_cli_args(argv)) == 0
    with kbc.connect() as conn:
        card = next(t for t in kb.list_tasks(conn) if t.title == title)
    return card


def _declared_policy(tmp_path, monkeypatch, card, *, board='default'):
    """The REAL policy the owner's admission builds for a claimed card."""
    from gateway.session_contract import SessionActor
    from gateway.session_kanban import build_kanban_policy

    profile_home = str(tmp_path / 'profile')
    Path(profile_home).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env', lambda name: profile_home)
    with kbc.connect() as conn:
        claimed = kb.claim_task(conn, card.id)
    assert claimed is not None, 'the card never became claimable'
    actor = SessionActor('owner', profile_home, frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=profile_home),
                                 actor=actor, native_owner=True)
    params = {'board': board, 'task_id': claimed.id, 'run_id': claimed.current_run_id,
              'claim_lock': claimed.claim_lock}
    policy, _secrets = build_kanban_policy(connection, params, _config())
    return policy


def _frame(policy, home, *, route='kanban-c2'):
    """The frame the owner hands the managed worker."""
    return {
        'version': 1,
        'home': str(home),
        'scope': {'profile_id': str(home), 'session_id': 'sid-c2', 'execution_id': 'exec-c2',
                  'generation': 1, 'pid': os.getpid(), 'birth': 0, 'secret': 's', 'epoch': 1},
        'policy': asdict(policy),
        'api_key': None,
        'text': 'work the card',
        'route': route,
        'user_id': 'u', 'chat_id': 'c',
        'safe_mode': False, 'ignore_user_config': False,
    }


def _worker_run(frame, monkeypatch):
    """Run the REAL managed worker over a frame; return (constructor kwargs, the agent)."""
    made = []

    class _Agent:
        """The slice of the running agent the card's ceilings are bound to."""

        def __init__(self, **kwargs):
            made.append(self)
            self.max_iterations = kwargs.get('max_iterations')
            self.iteration_budget = IterationBudget(self.max_iterations or PROFILE_MAX_TURNS)
            self.session_estimated_cost_usd = 0.0
            self.session_id = kwargs.get('session_id')
            self.quiet_mode = True
            self._interrupt_requested = False
            self._budget_grace_call = False
            self._drain_pending_redirect = lambda: None
            self._checkpoint_mgr = SimpleNamespace(new_turn=lambda: None)
            self._safe_print = lambda *a, **k: None
            self._touch_activity = lambda *a, **k: None

    built = _run_real_worker(frame, monkeypatch, base=_Agent)
    assert made, 'the worker never built an agent'
    return built, made[0]


def _begin(agent, *, spent_usd):
    """One iteration of the REAL turn, with the spend the turn has reached so far."""
    from agent.turn_iteration_prep import begin_iteration

    agent.session_estimated_cost_usd = spent_usd
    return begin_iteration(agent, messages=[], conversation_history=[], original_user_message='hi',
                           api_call_count=0, interrupted=False, _turn_exit_reason='unknown')


# ===========================================================================
# M3 — the carrier: the card's own ceilings reach the worker's context
# ===========================================================================


def test_the_declared_card_ceilings_reach_the_workers_context(board, tmp_path, monkeypatch):
    """M3: 'hermes kanban create --max-iterations/--max-cost-usd' -> the policy's context."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('capped', workspace, max_iterations=CARD_MAX_ITERATIONS,
                          max_cost_usd=CARD_MAX_COST_USD)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    context = json.loads(policy.kanban_json)
    assert context['max_iterations'] == CARD_MAX_ITERATIONS
    assert context['max_cost_usd'] == CARD_MAX_COST_USD


def test_a_card_without_ceilings_carries_none_in_the_workers_context(board, tmp_path, monkeypatch):
    """M3 (control): no ceiling declared -> no ceiling carried (never a zero cap)."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('plain', workspace)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    context = json.loads(policy.kanban_json)
    assert context.get('max_iterations') is None
    assert context.get('max_cost_usd') is None


def test_each_card_carries_its_own_ceilings(board, tmp_path, monkeypatch):
    """M3: the carrier is per card — one card's ceiling is never another's."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    tight = _declare_card('tight', workspace, max_iterations=3, max_cost_usd=0.5)
    loose = _declare_card('loose', workspace, max_iterations=99, max_cost_usd=9.5)

    tight_context = json.loads(_declared_policy(tmp_path, monkeypatch, tight).kanban_json)
    loose_context = json.loads(_declared_policy(tmp_path, monkeypatch, loose).kanban_json)
    assert (tight_context['max_iterations'], tight_context['max_cost_usd']) == (3, 0.5)
    assert (loose_context['max_iterations'], loose_context['max_cost_usd']) == (99, 9.5)


def test_the_mcp_surface_ceilings_reach_the_workers_context(board, tmp_path, monkeypatch):
    """M3: the model-facing surface declares the ceilings and they travel the same way."""
    from tools import kanban_tools as kt

    workspace = tmp_path / 'ws'
    workspace.mkdir()
    payload = json.loads(kt._handle_create({
        'title': 'mcp-capped', 'assignee': 'default',
        'max_iterations': CARD_MAX_ITERATIONS, 'max_cost_usd': CARD_MAX_COST_USD,
        'workspace_kind': 'dir', 'workspace_path': str(workspace),
    }))
    assert payload['ok'] is True
    with kbc.connect() as conn:
        card = kb.get_task(conn, payload['task_id'])
    policy = _declared_policy(tmp_path, monkeypatch, card)

    context = json.loads(policy.kanban_json)
    assert context['max_iterations'] == CARD_MAX_ITERATIONS
    assert context['max_cost_usd'] == CARD_MAX_COST_USD


# ===========================================================================
# M2 — the wiring: the card's ceilings reach the RUNNING agent
# ===========================================================================


def test_the_real_worker_hands_the_cards_iteration_ceiling_to_the_agent(board, tmp_path, monkeypatch,
                                                                        worker_env):
    """M2: the agent the real worker builds gets min(card, profile) — 7, not the profile's 300."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('capped', workspace, max_iterations=CARD_MAX_ITERATIONS,
                          max_cost_usd=CARD_MAX_COST_USD)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    assert built['max_iterations'] == CARD_MAX_ITERATIONS
    assert agent.max_iterations == CARD_MAX_ITERATIONS


def test_a_card_asking_for_more_than_the_profile_keeps_the_profile_bound(board, tmp_path, monkeypatch,
                                                                        worker_env):
    """M2: the card may TIGHTEN the profile's bound, never raise it."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('greedy', workspace, max_iterations=500)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    assert built['max_iterations'] == PROFILE_MAX_TURNS
    assert agent.max_iterations == PROFILE_MAX_TURNS


def test_a_card_without_an_iteration_ceiling_keeps_the_profile_bound(board, tmp_path, monkeypatch,
                                                                      worker_env):
    """M2 (control): no card ceiling -> the profile's bound still bounds the worker."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('plain', workspace)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    assert built['max_iterations'] == PROFILE_MAX_TURNS
    assert agent.max_iterations == PROFILE_MAX_TURNS


def test_the_real_worker_binds_the_cards_spend_ceiling_to_the_agent(board, tmp_path, monkeypatch,
                                                                      worker_env):
    """M2: the SPEND ceiling is bound to the running agent, for the per-iteration check."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('capped', workspace, max_iterations=CARD_MAX_ITERATIONS,
                          max_cost_usd=CARD_MAX_COST_USD)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    _built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    assert getattr(agent, caps.COST_CAP_ATTR) == CARD_MAX_COST_USD


def test_a_card_without_a_spend_ceiling_binds_none(board, tmp_path, monkeypatch, worker_env):
    """M2 (control): no spend ceiling of its own -> the agent carries no cap."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('plain', workspace)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    _built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    assert getattr(agent, caps.COST_CAP_ATTR, None) is None


def test_the_cards_iteration_ceiling_reaches_the_agents_own_budget(board, tmp_path, monkeypatch,
                                                                     worker_env):
    """M2: the ceiling the agent runs on is the card's, not the profile's."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('capped', workspace, max_iterations=CARD_MAX_ITERATIONS)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    _built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    assert agent.iteration_budget.max_total == CARD_MAX_ITERATIONS
    assert agent.iteration_budget.remaining == CARD_MAX_ITERATIONS


def test_the_board_ceilings_are_the_ones_the_agent_runs_on(board, tmp_path, monkeypatch, worker_env):
    """M2: the numbers the worker runs on are the card's own, read back off the board."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('capped', workspace, max_iterations=CARD_MAX_ITERATIONS,
                          max_cost_usd=CARD_MAX_COST_USD)
    with kbc.connect() as conn:
        stored = kb.get_task(conn, card.id)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    _built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    assert agent.max_iterations == stored.max_iterations
    assert getattr(agent, caps.COST_CAP_ATTR) == stored.max_cost_usd


# ===========================================================================
# M1 — the enforcement: the real turn stops at the card's spend ceiling
# ===========================================================================


def test_the_real_turn_stops_at_the_cards_spend_ceiling(board, tmp_path, monkeypatch, worker_env):
    """M1: over the card's spend ceiling the real turn breaks with the SPEND reason."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('capped', workspace, max_iterations=CARD_MAX_ITERATIONS,
                          max_cost_usd=CARD_MAX_COST_USD)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    _built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    verdict = _begin(agent, spent_usd=CARD_MAX_COST_USD + 0.5)
    assert verdict.action == 'break'
    assert verdict._turn_exit_reason == caps.COST_BUDGET_EXIT_REASON


def test_a_worker_under_the_cards_spend_ceiling_keeps_running(board, tmp_path, monkeypatch, worker_env):
    """M1 (control): under the ceiling the turn is NOT stopped by the spend cap."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('capped', workspace, max_iterations=CARD_MAX_ITERATIONS,
                          max_cost_usd=CARD_MAX_COST_USD)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    _built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    verdict = _begin(agent, spent_usd=CARD_MAX_COST_USD - 0.5)
    assert verdict.action == 'fallthrough'
    assert verdict._turn_exit_reason != caps.COST_BUDGET_EXIT_REASON


def test_the_spend_ceiling_is_not_read_as_the_turn_ceiling(board, tmp_path, monkeypatch, worker_env):
    """M1: a card that stopped for MONEY never reads as a card that stopped for turns."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('capped', workspace, max_iterations=CARD_MAX_ITERATIONS,
                          max_cost_usd=CARD_MAX_COST_USD)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    _built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    verdict = _begin(agent, spent_usd=CARD_MAX_COST_USD + 0.5)
    assert verdict._turn_exit_reason == caps.COST_BUDGET_EXIT_REASON
    assert verdict._turn_exit_reason != 'budget_exhausted'


def test_the_spend_ceiling_is_checked_before_the_next_provider_call(board, tmp_path, monkeypatch,
                                                                     worker_env):
    """M1: the ceiling stops the turn BEFORE the next provider call (the call is not counted)."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('capped', workspace, max_iterations=CARD_MAX_ITERATIONS,
                          max_cost_usd=CARD_MAX_COST_USD)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    _built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    verdict = _begin(agent, spent_usd=CARD_MAX_COST_USD + 0.5)
    assert verdict.action == 'break'
    assert verdict.api_call_count == 0, 'the turn counted a provider call it never made'
    assert getattr(agent, '_api_call_count', 0) == 0


def test_a_card_without_a_spend_ceiling_is_never_stopped_for_money(board, tmp_path, monkeypatch,
                                                                    worker_env):
    """M1 (control): with no ceiling of its own, no spend stops the worker."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('plain', workspace)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    _built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    verdict = _begin(agent, spent_usd=999.0)
    assert verdict.action == 'fallthrough'
    assert verdict._turn_exit_reason != caps.COST_BUDGET_EXIT_REASON


# ===========================================================================
# The whole chain: a declared card -> the turn that stops
# ===========================================================================


def test_the_whole_chain_from_a_declared_card_to_the_turn_that_stops(board, tmp_path, monkeypatch,
                                                                       worker_env):
    """M1 + M2 + M3 at once: the card declares, the carrier carries, the wiring binds,
    and the real enforcement stops the worker that ran out of the card's money."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('capped', workspace, max_iterations=CARD_MAX_ITERATIONS,
                          max_cost_usd=CARD_MAX_COST_USD)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    context = json.loads(policy.kanban_json)
    assert context['max_iterations'] == CARD_MAX_ITERATIONS

    built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    assert built['max_iterations'] == CARD_MAX_ITERATIONS
    assert getattr(agent, caps.COST_CAP_ATTR) == CARD_MAX_COST_USD

    verdict = _begin(agent, spent_usd=CARD_MAX_COST_USD + 0.5)
    assert (verdict.action, verdict._turn_exit_reason) == ('break', caps.COST_BUDGET_EXIT_REASON)


def test_the_whole_chain_leaves_an_uncapped_card_on_the_profile_bound(board, tmp_path, monkeypatch,
                                                                       worker_env):
    """The chain's control: a card with no ceilings of its own runs on the profile's bound."""
    workspace = tmp_path / 'ws'
    workspace.mkdir()
    card = _declare_card('plain', workspace)
    policy = _declared_policy(tmp_path, monkeypatch, card)

    built, agent = _worker_run(_frame(policy, tmp_path), monkeypatch)
    assert built['max_iterations'] == PROFILE_MAX_TURNS
    assert getattr(agent, caps.COST_CAP_ATTR, None) is None

    verdict = _begin(agent, spent_usd=999.0)
    assert verdict.action == 'fallthrough'
