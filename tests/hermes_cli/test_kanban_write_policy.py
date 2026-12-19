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
    assert env["HERMES_WRITE_SAFE_ROOT"] == "/opt/data/kanban/boards/b/workspaces/t1"


def test_a_profile_without_a_policy_injects_nothing(tmp_path):
    from hermes_cli.kanban_db_write_policy import apply_profile_home_env

    home = _profile(tmp_path, "model:\n  provider: openai\n")
    env = {}
    apply_profile_home_env(env, str(home), workspace="/ws", board="b", task_id="t1")

    assert env["HERMES_HOME"] == str(home)
    assert "HERMES_PROFILE_WRITE_SAFE_ROOT" not in env
    assert "HERMES_WRITE_SAFE_ROOT" not in env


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


def test_an_unresolved_placeholder_drops_the_root(tmp_path):
    from hermes_cli.kanban_db_write_policy import apply_profile_home_env

    home = _profile(tmp_path, "write_policy:\n"
                              "  safe_root: /opt/data/kanban/boards/<board>/workspaces/<task>\n")
    env = {}
    apply_profile_home_env(env, str(home), workspace="/ws", board="", task_id="")

    assert "HERMES_PROFILE_WRITE_SAFE_ROOT" not in env
    assert "HERMES_WRITE_SAFE_ROOT" not in env
