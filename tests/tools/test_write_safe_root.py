"""The terminal's write-safe-root guard.

The file tools refuse a write outside HERMES_WRITE_SAFE_ROOT; the terminal did not, so
``echo x > <repo>/f`` slipped through and the agent could write into the product checkout.
The guard reuses the command parser of ``tools/skill_lock.py`` and the roots the profile
declared (``write_policy.safe_root``).
"""

import json

import pytest


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """One declared root (the worker's workspace) and a product repo outside it.

    The system temp area is neutralized here: pytest's ``tmp_path`` lives under /tmp and
    the policy always allows the temp area (build tools write there constantly). That rule
    has its own test below; here the fixture must exercise the ROOT rule alone.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    repo = tmp_path / "product-repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_PROFILE_WRITE_SAFE_ROOT", str(workspace))
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    monkeypatch.setattr("tools.write_safe_root._TEMP_DIRS", ())
    monkeypatch.delenv("TMPDIR", raising=False)
    return workspace, repo


def _blocked(command, cwd):
    """The guard's verdict for *command*: the refusal text, or None when it may run."""
    from tools.terminal_tool_guards import write_safe_root_block

    payload = write_safe_root_block(command=command, cwd=str(cwd), workdir=None,
                                     session_key="write-safe-root-probe")
    return json.loads(payload)["error"] if payload else None


def test_a_write_outside_the_roots_is_blocked_and_names_the_path(roots):
    workspace, repo = roots
    error = _blocked(f"echo x > {repo}/x.txt", workspace)
    assert error is not None
    assert str(repo) in error
    assert "HERMES_WRITE_SAFE_ROOT" in error


def test_reading_outside_the_roots_is_allowed(roots):
    workspace, repo = roots
    assert _blocked(f"cat {repo}/README.md", workspace) is None
    assert _blocked(f"ls {repo}", workspace) is None
    assert _blocked(f"git -C {repo} status", workspace) is None
    assert _blocked("git diff develop", workspace) is None


def test_a_write_inside_the_roots_is_allowed(roots):
    workspace, _ = roots
    assert _blocked(f"echo x > {workspace}/x.txt", workspace) is None


def test_the_system_temp_dir_stays_writable(tmp_path, monkeypatch):
    """The temp area is always writable: build tools write there constantly, and the
    product checkout is not there."""
    monkeypatch.setenv("HERMES_PROFILE_WRITE_SAFE_ROOT", str(tmp_path / "workspace"))
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    assert _blocked("echo x > /tmp/x.txt", str(tmp_path)) is None


def test_a_profile_without_a_policy_keeps_todays_behaviour(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_PROFILE_WRITE_SAFE_ROOT", raising=False)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    monkeypatch.setattr("tools.write_safe_root._TEMP_DIRS", ())
    monkeypatch.delenv("TMPDIR", raising=False)
    repo = tmp_path / "product-repo"
    repo.mkdir()
    assert _blocked(f"echo x > {repo}/x.txt", str(tmp_path)) is None


@pytest.mark.parametrize("command", [
    "git -C {repo} checkout -- .",
    "git -C {repo} reset --hard",
    "git -C {repo} stash",
    "git -C {repo} rebase -i main",
    "git -C {repo} apply /tmp/p.patch",
    "install -m 644 /tmp/a {repo}/x.txt",
    "ln -sf /tmp/a {repo}/x.txt",
    "printf x > {repo}/x.txt",
    "python3 -c \"open('{repo}/x.py','w').write('z')\"",
    "python3 -c \"import shutil; shutil.copy('/tmp/a', '{repo}/x.py')\"",
])
def test_the_verbs_that_escaped_the_deny_rules_are_blocked(roots, command):
    workspace, repo = roots
    assert _blocked(command.format(repo=repo), workspace) is not None


def test_reading_inline_code_outside_the_roots_is_allowed(roots):
    workspace, repo = roots
    assert _blocked(f"python3 -c \"print(open('{repo}/x.py').read())\"", workspace) is None


@pytest.mark.parametrize("command", [
    "dd if=/etc/hostname of={repo}/x.bin",
    "npm install --prefix {repo}",
    "make -C {repo}",
    "curl -o {repo}/x.txt http://example.com",
])
def test_the_verbs_that_name_their_target_with_an_option_are_blocked(roots, command):
    """npm/make/dd/curl do not take their write target as a path OPERAND, so the operand
    tables miss them: each names its own target (``--prefix``, ``-C``, ``of=``, ``-o``)."""
    workspace, repo = roots
    assert _blocked(command.format(repo=repo), workspace) is not None


@pytest.mark.parametrize("command", [
    "curl -o - http://example.com",
    "curl -o /dev/null http://example.com",
    "npm view react",
    "make -n",
])
def test_the_read_only_forms_of_those_verbs_are_allowed(roots, command):
    """The verb is known but the command does not write a file: stdout, a device, a
    read-only subcommand, a dry run."""
    workspace, _ = roots
    assert _blocked(command, workspace) is None


def test_the_worker_is_never_locked_out_of_its_own_workspace(roots, monkeypatch):
    """A worker locked out of its own workspace is a functional break, not a policy: the
    declared root IS this workspace, so a root that failed to resolve must not lock the
    worker out of the place it works in."""
    workspace, repo = roots
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "a-board-that-is-not-this-one")
    assert _blocked(f"echo x > {workspace}/own.txt", workspace) is None
    # the product checkout is still refused
    assert _blocked(f"echo x > {repo}/x.txt", workspace) is not None
