"""The fleet quota wall: one shared signal that a provider's PLAN is closed.

A provider's 429 is two walls wearing the same coat: a throttle (a burst; a
slower start rate passes it) and a closed plan balance (the plan is out of
credit; nothing passes it). The second one is FLEET-wide — every profile on
the host shares the plan — so the wall one card found is the wall every card
would find. Without a shared signal each card rediscovers the wall alone,
every few minutes, each time costing a worker boot and its provider calls.

These tests pin the breaker's contract: the wall holds the cards of THAT
provider, the fleet's ONE probe per interval still goes through (the probe is
what stops the breaker from being a deadlock), and a provider that answers
again lifts the wall by itself.
"""

from __future__ import annotations

import os
import sys
import time

import pytest


def _purge_home_modules() -> None:
    """Forget the modules that cached the real HERMES_HOME."""
    for mod in list(sys.modules):
        if mod.startswith("hermes_cli.kanban_db") or mod == "hermes_constants":
            del sys.modules[mod]


@pytest.fixture()
def wall_env(monkeypatch, tmp_path):
    """The wall state lives under the boards root, which follows HERMES_HOME.

    Pointing HERMES_HOME at a temp tree is what keeps the test off the
    host's real wall (and keeps the host's fleet out of the test).
    """
    home = tmp_path / "hermes"
    (home / "kanban" / "boards").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    _purge_home_modules()
    return home / "kanban" / "boards" / "provider_quota_walls.json"


@pytest.fixture()
def wall_module(wall_env):
    """The module, imported AFTER the fixture (the module purge below)."""
    from hermes_cli import kanban_db_quota_wall
    return kanban_db_quota_wall


@pytest.fixture()
def walled_board(monkeypatch, tmp_path):
    """A board with two profiles on two providers, and the fleet's wall."""
    home = tmp_path / "hermes"
    for prof, provider in (("alpha", "minimax"), ("beta", "minimax_backup")):
        profile_dir = home / "profiles" / prof
        profile_dir.mkdir(parents=True)
        # ``config.yaml`` is also the marker that makes the dir a profile.
        (profile_dir / "config.yaml").write_text(
            f"model:\n  provider: {provider}\n  model: some-model\n", encoding="utf-8"
        )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    # This process may itself be a delegated child (the marker fences
    # everything under its root, and TMPDIR lives there), which would make
    # every board mutation a PermissionError. The test is not a delegate
    # child, and the board it builds is its own temp one.
    from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER
    monkeypatch.delenv(DELEGATED_CHILD_ENV_MARKER, raising=False)
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    # The repo's own dispatch tests purge these modules so the board resolves
    # against the temp HERMES_HOME; the quota-wall module must be re-imported
    # with them (a module-level import would be stale).
    _purge_home_modules()
    from hermes_cli import kanban_db
    from hermes_cli import kanban_db_dispatch
    from hermes_cli import kanban_db_quota_wall
    # The module purge above discards the conftest's memory-sample neutralizer;
    # re-apply it so the host's live memory pressure cannot cap this tick.
    monkeypatch.setattr(kanban_db_dispatch, "_system_memory_sample", dict)
    yield kanban_db, kanban_db_dispatch, kanban_db_quota_wall


def _fake_spawn(*args, **kwargs):
    return 12345


# ── the wall itself ─────────────────────────────────────────────────────


def test_no_wall_means_no_wall(wall_module):
    assert wall_module.read_walls() == {}
    assert wall_module.wall_for("minimax") is None
    assert wall_module.wall_decision("minimax") == (False, False)


def test_an_open_wall_blocks_the_provider(wall_module):
    wall_module.open_wall("minimax")
    wall = wall_module.wall_for("minimax")
    assert wall is not None
    assert wall.provider == "minimax"
    assert wall_module.wall_decision("minimax") == (True, False)


def test_a_wall_does_not_touch_another_provider(wall_module):
    """The wall is keyed by provider: another provider's cards still run."""
    wall_module.open_wall("minimax")
    assert wall_module.wall_decision("minimax_backup") == (False, False)
    assert wall_module.wall_for("minimax_backup") is None


def test_the_probe_goes_through_once_per_interval(wall_module):
    """The probe is what stops the breaker from being a deadlock."""
    wall_module.open_wall("minimax", now=1000.0, ttl=1800.0, probe_interval=300.0)
    # Inside the interval: blocked.
    assert wall_module.wall_decision("minimax", now=1100.0) == (True, False)
    # The interval elapsed: this spawn is the probe.
    assert wall_module.wall_decision("minimax", now=1300.0) == (False, True)
    # The probe claimed the slot, so the NEXT card waits for the next interval.
    assert wall_module.consume_probe("minimax", now=1300.0, probe_interval=300.0) is True
    assert wall_module.wall_decision("minimax", now=1301.0) == (True, False)
    assert wall_module.wall_decision("minimax", now=1600.0) == (False, True)


def test_an_expired_wall_is_no_wall(wall_module):
    """A stale wall must never park the fleet forever."""
    wall_module.open_wall("minimax", now=1000.0, ttl=1800.0, probe_interval=300.0)
    assert wall_module.wall_for("minimax", now=2799.0) is not None
    assert wall_module.wall_for("minimax", now=2800.0) is None
    assert wall_module.wall_decision("minimax", now=2800.0) == (False, False)


def test_reopening_the_wall_counts_the_hits(wall_module):
    """One episode, counted: the fleet found it again."""
    wall_module.open_wall("minimax", now=1000.0, ttl=1800.0, probe_interval=300.0)
    again = wall_module.open_wall("minimax", now=1300.0, ttl=1800.0, probe_interval=300.0)
    assert again.hits == 2
    assert again.opened_at == 1000.0
    assert again.until == 3100.0


def test_closing_the_wall_lifts_it(wall_module):
    wall_module.open_wall("minimax")
    assert wall_module.close_wall("minimax") is True
    assert wall_module.wall_for("minimax") is None
    assert wall_module.close_wall("minimax") is False


def test_the_state_survives_a_new_read(wall_module):
    """The signal is shared state, not in-memory bookkeeping."""
    wall_module.open_wall("minimax", now=1000.0, ttl=1800.0, probe_interval=300.0)
    assert list(wall_module.read_walls()) == ["minimax"]


# ── the worker side: open the wall, lift it ─────────────────────────────


def test_a_worker_that_finds_the_wall_records_it_for_the_fleet(wall_module, monkeypatch):
    """The card that finds the wall did not find it for itself."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_somecard")
    wall_module.note_worker_outcome("minimax", {"closed_balance": True, "failed": True})
    assert wall_module.wall_for("minimax") is not None


def test_a_worker_whose_provider_answers_lifts_the_wall(wall_module, monkeypatch):
    """The probe: the plan works again, so the fleet resumes by itself."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_somecard")
    wall_module.open_wall("minimax")
    wall_module.note_worker_outcome("minimax", {"completed": True, "final_response": "ok"})
    assert wall_module.wall_for("minimax") is None


def test_a_plain_chat_does_not_park_the_board(wall_module, monkeypatch):
    """Only a fleet card writes the wall."""
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    wall_module.note_worker_outcome("minimax", {"closed_balance": True, "failed": True})
    assert wall_module.read_walls() == {}


def test_a_failed_turn_for_another_reason_does_not_lift_the_wall(wall_module, monkeypatch):
    """A tool-level failure is not proof that the plan works again."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_somecard")
    wall_module.open_wall("minimax")
    wall_module.note_worker_outcome("minimax", {"failed": True, "failure_reason": "tool_error"})
    assert wall_module.wall_for("minimax") is not None


# ── the provider a card would use ────────────────────────────────────────


def test_the_provider_is_read_from_the_profile_config(walled_board):
    _kb, _kbd, wall = walled_board
    assert wall.profile_provider("alpha") == "minimax"
    assert wall.profile_provider("beta") == "minimax_backup"


def test_an_unknown_profile_resolves_to_nothing(walled_board):
    """Fail OPEN: an unresolvable provider must never wedge the fleet."""
    _kb, _kbd, wall = walled_board
    assert wall.profile_provider("no-such-profile") is None
    assert wall.profile_provider("") is None


# ── the dispatcher: the counter-test ──────────────────────────────────────


def test_a_walled_provider_is_held_back(walled_board):
    """THE COUNTER-TEST: with the wall closed, the cards of that provider do
    not boot a worker. The card of the OTHER provider still does — the wall is
    keyed by provider, so it cannot park the whole board."""
    kb, kbd, wall = walled_board
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        alpha_id = kb.create_task(conn, title="a", assignee="alpha")
        beta_id = kb.create_task(conn, title="b", assignee="beta")
    wall.open_wall("minimax")
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=True)
    spawned_ids = [s[0] for s in res.spawned]
    assert alpha_id not in spawned_ids
    assert beta_id in spawned_ids
    assert [s[0] for s in res.skipped_quota_walled] == [alpha_id]
    assert res.skipped_quota_walled[0][1] == "minimax"


def test_the_probe_card_still_goes_through(walled_board):
    """The probe is the fleet's one call against the wall — without it the
    breaker would be a deadlock and the fleet would never come back."""
    kb, kbd, wall = walled_board
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        alpha_id = kb.create_task(conn, title="a", assignee="alpha")
        beta_id = kb.create_task(conn, title="b", assignee="beta")
    # The probe interval has elapsed, the wall itself is still up.
    wall.open_wall("minimax", now=time.time() - 400.0, ttl=1800.0, probe_interval=300.0)
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=True)
    spawned_ids = [s[0] for s in res.spawned]
    assert alpha_id in spawned_ids
    # The probe claimed the slot: the other card of that provider waits.
    assert beta_id in spawned_ids  # different provider — unaffected
    assert [s[0] for s in res.skipped_quota_walled] == []


def test_only_one_probe_per_interval_goes_through(walled_board):
    """One call against the wall per interval — not one per card."""
    kb, kbd, wall = walled_board
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        alpha_a = kb.create_task(conn, title="a", assignee="alpha")
        alpha_b = kb.create_task(conn, title="b", assignee="alpha")
    wall.open_wall("minimax", now=time.time() - 400.0, ttl=1800.0, probe_interval=300.0)
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=True)
    spawned_ids = [s[0] for s in res.spawned]
    assert len([i for i in spawned_ids if i in (alpha_a, alpha_b)]) == 1
    assert len(res.skipped_quota_walled) == 1


def test_without_a_wall_every_card_runs(walled_board):
    """The control: the breaker changes nothing while no wall is up."""
    kb, kbd, _wall = walled_board
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        kb.create_task(conn, title="a", assignee="alpha")
        kb.create_task(conn, title="b", assignee="beta")
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=True)
    assert len(res.spawned) == 2
    assert res.skipped_quota_walled == []


def test_the_wall_state_file_is_shared_by_the_profiles(walled_board):
    """One signal for the whole fleet: the file lives under the boards root,
    which every profile and every board shares (the plan is shared)."""
    _kb, _kbd, wall = walled_board
    wall.open_wall("minimax")
    assert wall.read_walls()
    path = wall.wall_state_path()
    assert path.exists()
    assert path.parent == wall._shared_boards_root()
    assert path.name == "provider_quota_walls.json"
    assert os.path.exists(path)
