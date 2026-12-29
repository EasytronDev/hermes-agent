"""The dispatcher hands the worker the write policy its profile declared.

A profile opts in with a ``write_policy.safe_root`` block in its ``config.yaml``; the
dispatcher resolves it for the worker it is about to spawn and injects it into the
worker's environment. A profile that declares nothing changes nothing.
"""

import os


def _profile(tmp_path, body):
    home = tmp_path / "profile"
    home.mkdir()
    (home / "config.yaml").write_text(body)
    return home


def test_the_declared_roots_reach_the_worker(tmp_path):
    from hermes_cli.kanban_db_write_policy import apply_profile_home_env

    home = _profile(tmp_path, "write_policy:\n"
                              "  safe_root: /opt/data/kanban/boards/<board>/workspaces/<task>\n")
    env = {}
    apply_profile_home_env(env, str(home), workspace="/ws", board="b", task_id="t1")

    assert env["HERMES_HOME"] == str(home)
    assert env["HERMES_PROFILE_WRITE_SAFE_ROOT"] == "/opt/data/kanban/boards/b/workspaces/t1"


def test_a_profile_without_a_policy_injects_nothing(tmp_path):
    from hermes_cli.kanban_db_write_policy import apply_profile_home_env

    home = _profile(tmp_path, "model:\n  provider: openai\n")
    env = {}
    apply_profile_home_env(env, str(home), workspace="/ws", board="b", task_id="t1")

    assert env["HERMES_HOME"] == str(home)
    assert "HERMES_PROFILE_WRITE_SAFE_ROOT" not in env


def test_a_list_of_roots_is_supported(tmp_path):
    from hermes_cli.kanban_db_write_policy import apply_profile_home_env

    home = _profile(tmp_path, "write_policy:\n"
                              "  safe_root:\n"
                              "    - /opt/data/kanban/boards/<board>/workspaces/<task>\n"
                              "    - /opt/data/profiles/backend/cache/scratch\n")
    env = {}
    apply_profile_home_env(env, str(home), workspace="/ws", board="b", task_id="t1")

    assert env["HERMES_PROFILE_WRITE_SAFE_ROOT"] == os.pathsep.join(
        ["/opt/data/kanban/boards/b/workspaces/t1", "/opt/data/profiles/backend/cache/scratch"])


def test_the_file_tools_channel_is_not_touched(tmp_path):
    """This card closes the TERMINAL only: the file tools keep today's behaviour.

    ``HERMES_WRITE_SAFE_ROOT`` is the file tools' channel (``agent/file_safety``) — it
    narrows the file tools too, and that is the profile-configuration card's lane
    (``t_62dd166b``).
    """
    from hermes_cli.kanban_db_write_policy import apply_profile_home_env

    home = _profile(tmp_path, "write_policy:\n"
                              "  safe_root: /opt/data/kanban/boards/<board>/workspaces/<task>\n")
    env = {}
    apply_profile_home_env(env, str(home), workspace="/ws", board="b", task_id="t1")

    assert "HERMES_WRITE_SAFE_ROOT" not in env


def test_the_board_is_resolved_from_the_workspace_when_it_is_not_given(tmp_path):
    """The ``board=None`` spawn path (``hermes kanban dispatch`` and the daemon loop) must
    still arm the declared policy: the workspace names the board it belongs to."""
    from hermes_cli.kanban_db_write_policy import apply_profile_home_env

    home = _profile(tmp_path, "write_policy:\n"
                              "  safe_root: /opt/data/kanban/boards/<board>/workspaces/<task>\n")
    env = {}
    workspace = "/opt/data/kanban/boards/method-improvement/workspaces/t_c3dd63ca"
    apply_profile_home_env(env, str(home), workspace=workspace, board=None, task_id="t_c3dd63ca")

    assert env["HERMES_PROFILE_WRITE_SAFE_ROOT"] == workspace


def test_a_root_whose_board_cannot_be_resolved_is_dropped(tmp_path):
    """No board and no workspace: the root stays unresolved and is dropped (today's
    behaviour) rather than pointing at a board that does not exist."""
    from hermes_cli.kanban_db_write_policy import apply_profile_home_env

    home = _profile(tmp_path, "write_policy:\n"
                              "  safe_root: /opt/data/kanban/boards/<board>/workspaces/<task>\n")
    env = {}
    apply_profile_home_env(env, str(home), workspace="", board=None, task_id="")

    assert "HERMES_PROFILE_WRITE_SAFE_ROOT" not in env


def test_the_task_id_is_resolved_from_the_workspace_when_it_is_not_given(tmp_path):
    from hermes_cli.kanban_db_write_policy import apply_profile_home_env

    home = _profile(tmp_path, "write_policy:\n"
                              "  safe_root: /opt/data/kanban/boards/<board>/workspaces/<task>\n")
    env = {}
    apply_profile_home_env(env, str(home), workspace="/opt/data/kanban/boards/b/workspaces/t9",
                           board="b", task_id="")

    assert env["HERMES_PROFILE_WRITE_SAFE_ROOT"] == "/opt/data/kanban/boards/b/workspaces/t9"
