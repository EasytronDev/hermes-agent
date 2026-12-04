"""The parallel runner must not leave orphan s6 gateway slots behind.

Setup
-----
Inside the container every profile has an s6 service slot under
``S6_DYNAMIC_SCANDIR`` (``/run/hermes-service``). The slot is registered by the
``profile create`` hook, and the slot's directory lives in a path the test
sandbox does NOT redirect — the sandbox moves ``HERMES_HOME`` to a tmpdir, but
the scandir is a module constant.

So a test that creates a profile registers a REAL slot in the production
container's scandir. If the runner does not unregister it, the slot outlives the
suite: each leftover slot is a supervised s6 service (a ``s6-supervise`` +
``s6-log`` pair), the nested ``s6-svscan`` keeps them all, and the profile
reconciler walks them on every rescan. Enough accumulated slots and the host
load average climbs into the hundreds until the production gateway is
SIGTERM'd mid-turn.

What is verified here
---------------------
Two invariants, both about BEHAVIOUR (no source reading):

1. A slot whose profile has NO home on disk is unregistered by the runner's
   cleanup.
2. A slot whose profile DOES have a home on disk is left alone — the cleanup
   must never touch a legitimate profile's slot.

The runner's cleanup is driven against a temporary scandir with a stub service
manager, so the test asserts the CONTRACT (which names get unregistered) and
not the s6 plumbing itself.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_runner_module():
    """Import scripts/run_tests_parallel.py as a module (it is a script, not a package)."""
    spec = importlib.util.spec_from_file_location(
        "run_tests_parallel_under_test", REPO_ROOT / "scripts" / "run_tests_parallel.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _RecordingManager:
    """Stub service manager: records the profiles it was asked to unregister."""

    def __init__(self):
        self.unregistered: list[str] = []

    def unregister_profile_gateway(self, profile: str) -> None:
        self.unregistered.append(profile)


@pytest.fixture
def runner_and_manager(monkeypatch, tmp_path):
    """A runner module wired to a temporary scandir and a recording manager."""
    module = _load_runner_module()

    scandir = tmp_path / "hermes-service"
    scandir.mkdir()

    home = tmp_path / "home"
    (home / "profiles").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))

    manager = _RecordingManager()

    monkeypatch.setattr(module, "_gateway_scandir", lambda: scandir)
    monkeypatch.setattr(
        "hermes_cli.service_manager.get_service_manager", lambda: manager
    )
    return module, manager, scandir, home


def _make_slot(scandir: Path, profile: str) -> None:
    slot = scandir / f"gateway-{profile}"
    slot.mkdir()
    (slot / "type").write_text("longrun\n", encoding="utf-8")


def test_orphan_slot_is_unregistered(runner_and_manager):
    """A slot with no profile on disk is removed by the cleanup."""
    module, manager, scandir, _home = runner_and_manager
    _make_slot(scandir, "ghost-profile")

    module._cleanup_orphan_gateway_slots()

    assert "ghost-profile" in manager.unregistered


def test_profile_slot_is_preserved(runner_and_manager):
    """A slot whose profile HAS a home on disk is never unregistered."""
    module, manager, scandir, home = runner_and_manager
    (home / "profiles" / "real-profile").mkdir()
    _make_slot(scandir, "real-profile")

    module._cleanup_orphan_gateway_slots()

    assert "real-profile" not in manager.unregistered


def test_root_slot_is_preserved(runner_and_manager):
    """``gateway-default`` maps to the home itself — it is never an orphan."""
    module, manager, scandir, _home = runner_and_manager
    _make_slot(scandir, "default")

    module._cleanup_orphan_gateway_slots()

    assert "default" not in manager.unregistered


def test_only_orphans_are_unregistered(runner_and_manager):
    """The cleanup removes the orphans and leaves every real profile alone."""
    module, manager, scandir, home = runner_and_manager
    for name in ("keep-a", "keep-b"):
        (home / "profiles" / name).mkdir()
        _make_slot(scandir, name)
    for name in ("orphan-a", "orphan-b"):
        _make_slot(scandir, name)

    module._cleanup_orphan_gateway_slots()

    assert sorted(manager.unregistered) == ["orphan-a", "orphan-b"]
    assert "keep-a" not in manager.unregistered
    assert "keep-b" not in manager.unregistered


def test_no_orphans_leaves_the_manager_untouched(runner_and_manager):
    """With nothing to clean, no profile is unregistered."""
    module, manager, scandir, home = runner_and_manager
    (home / "profiles" / "real-profile").mkdir()
    _make_slot(scandir, "real-profile")

    module._cleanup_orphan_gateway_slots()

    assert manager.unregistered == []
