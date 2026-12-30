"""The parallel runner must not leave orphan s6 gateway slots behind — and
must never unregister a LIVE one.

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
The cleanup decides which names are ORPHANS from the PRODUCTION homes only.
The run's own ``HERMES_HOME`` is a scratch dir and says nothing about which
gateways are running, so it must never decide what is legitimate:

1. A slot whose profile has NO home under a production root is unregistered.
2. A slot whose profile DOES have a home under a production root is left
   alone — the cleanup must never touch a legitimate profile's slot, NOT even
   when the run's own ``HERMES_HOME`` is a scratch dir that carries its own
   ``profiles/`` directory.
3. A slot whose name can never be a profile name (``ValueError`` from
   ``validate_profile_name``, which is NOT a ``RuntimeError``) is reported
   instead of crashing the runner — a crash there escapes ``main()`` and takes
   the run's failure report with it.
4. When no production root can be identified, nothing is touched at all.

The runner's cleanup is driven against a temporary scandir with a stub service
manager, so the test asserts the CONTRACT (which names get unregistered) and
not the s6 plumbing itself.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import pytest

from hermes_cli.service_manager import validate_profile_name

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
    """Stub service manager: records the profiles it was asked to unregister.

    It mirrors the real ``S6ServiceManager.unregister_profile_gateway``, which
    validates the profile name FIRST (``_service_dir`` →
    ``validate_profile_name``) and raises ``ValueError`` — not ``RuntimeError``
    — for a name it rejects.
    """

    def __init__(self):
        self.unregistered: list[str] = []

    def unregister_profile_gateway(self, profile: str) -> None:
        validate_profile_name(profile)
        self.unregistered.append(profile)


class _PartlyFailingManager(_RecordingManager):
    """A manager that fails for one name the way the real s6 manager can."""

    def __init__(self, failing_name: str, exc: Exception):
        super().__init__()
        self.failing_name = failing_name
        self.exc = exc

    def unregister_profile_gateway(self, profile: str) -> None:
        super().unregister_profile_gateway(profile)
        if profile == self.failing_name:
            raise self.exc


@pytest.fixture
def runner_and_manager(monkeypatch, tmp_path):
    """A runner module wired to a temporary scandir, production root and manager.

    The PRODUCTION root (``prod``) holds the profiles whose gateways are really
    running; the run's own home (``scratch``) is the test sandbox's tmpdir.
    """
    module = _load_runner_module()

    scandir = tmp_path / "hermes-service"
    scandir.mkdir()

    prod_home = tmp_path / "prod"
    (prod_home / "profiles").mkdir(parents=True)

    scratch = tmp_path / "scratch"
    scratch.mkdir()

    monkeypatch.setenv("HERMES_HOME", str(scratch))
    # raising=False so this file also runs against the pre-fix implementation,
    # where the production root was not a constant: the counter-tests below then
    # fail on their own assertions instead of on a missing attribute.
    monkeypatch.setattr(module, "_PRODUCTION_HERMES_ROOT", prod_home, raising=False)

    manager = _RecordingManager()

    monkeypatch.setattr(module, "_gateway_scandir", lambda: scandir)
    monkeypatch.setattr(
        "hermes_cli.service_manager.get_service_manager", lambda: manager
    )
    return module, manager, scandir, prod_home, scratch


def _make_slot(scandir: Path, profile: str) -> None:
    slot = scandir / f"gateway-{profile}"
    slot.mkdir()
    (slot / "type").write_text("longrun\n", encoding="utf-8")


def _make_profile(prod_home: Path, name: str) -> None:
    (prod_home / "profiles" / name).mkdir()


def test_orphan_slot_is_unregistered(runner_and_manager):
    """A slot with no profile on disk is removed by the cleanup."""
    module, manager, scandir, _prod_home, _scratch = runner_and_manager
    _make_slot(scandir, "ghost-profile")

    module._cleanup_orphan_gateway_slots()

    assert "ghost-profile" in manager.unregistered


def test_profile_slot_is_preserved(runner_and_manager):
    """A slot whose profile HAS a home on disk is never unregistered."""
    module, manager, scandir, prod_home, _scratch = runner_and_manager
    _make_profile(prod_home, "real-profile")
    _make_slot(scandir, "real-profile")

    module._cleanup_orphan_gateway_slots()

    assert "real-profile" not in manager.unregistered


def test_root_slot_is_preserved(runner_and_manager):
    """``gateway-default`` maps to the home itself — it is never an orphan."""
    module, manager, scandir, _prod_home, _scratch = runner_and_manager
    _make_slot(scandir, "default")

    module._cleanup_orphan_gateway_slots()

    assert "default" not in manager.unregistered


def test_only_orphans_are_unregistered(runner_and_manager):
    """The cleanup removes the orphans and leaves every real profile alone."""
    module, manager, scandir, prod_home, _scratch = runner_and_manager
    for name in ("keep-a", "keep-b"):
        _make_profile(prod_home, name)
        _make_slot(scandir, name)
    for name in ("orphan-a", "orphan-b"):
        _make_slot(scandir, name)

    module._cleanup_orphan_gateway_slots()

    assert sorted(manager.unregistered) == ["orphan-a", "orphan-b"]
    assert "keep-a" not in manager.unregistered
    assert "keep-b" not in manager.unregistered


def test_no_orphans_leaves_the_manager_untouched(runner_and_manager):
    """With nothing to clean, no profile is unregistered."""
    module, manager, scandir, prod_home, _scratch = runner_and_manager
    _make_profile(prod_home, "real-profile")
    _make_slot(scandir, "real-profile")

    module._cleanup_orphan_gateway_slots()

    assert manager.unregistered == []


def test_live_gateway_survives_a_scratch_home_with_profiles(runner_and_manager, monkeypatch):
    """The run's own HERMES_HOME never decides what is legitimate.

    A scratch home that carries its own ``profiles/`` directory is what the
    old home selection preferred: the real profiles then dropped out of the
    legitimate set and the cleanup unregistered the LIVE gateways' slots,
    SIGTERM-ing a production gateway mid-turn. The scratch's own profiles are
    not production profiles either, so their slots are orphans and go.
    """
    module, manager, scandir, prod_home, scratch = runner_and_manager
    (scratch / "profiles").mkdir()
    (scratch / "profiles" / "scratch-profile").mkdir()
    _make_profile(prod_home, "live-profile")
    _make_slot(scandir, "live-profile")
    _make_slot(scandir, "scratch-profile")

    module._cleanup_orphan_gateway_slots()

    assert "live-profile" not in manager.unregistered
    assert manager.unregistered == ["scratch-profile"]


def test_malformed_slot_name_is_reported_not_raised(runner_and_manager, capsys):
    """A slot whose name can never be a profile name must not crash the runner.

    ``unregister_profile_gateway`` validates the name first and raises
    ``ValueError`` — which is NOT a ``RuntimeError`` — so the exception used
    to escape the cleanup, escape ``main()``, and take the run's failure
    report with it. The slot is reported instead.
    """
    module, manager, scandir, _prod_home, _scratch = runner_and_manager
    _make_slot(scandir, "Bad Name")
    _make_slot(scandir, "ghost-profile")

    module._cleanup_orphan_gateway_slots()  # must not raise

    captured = capsys.readouterr()
    assert "not a valid profile name" in captured.err
    assert "Bad Name" not in manager.unregistered
    # The other orphan is still reclaimed — one stuck slot does not stop the rest.
    assert manager.unregistered == ["ghost-profile"]


def test_value_error_from_the_manager_does_not_escape(runner_and_manager, monkeypatch, capsys):
    """A ValueError raised by the manager is contained, like any other failure."""
    module, _manager, scandir, _prod_home, _scratch = runner_and_manager
    manager = _PartlyFailingManager("ghost-a", ValueError("profile name must match ..."))
    monkeypatch.setattr(
        "hermes_cli.service_manager.get_service_manager", lambda: manager
    )
    _make_slot(scandir, "ghost-a")
    _make_slot(scandir, "ghost-b")

    module._cleanup_orphan_gateway_slots()  # must not raise

    captured = capsys.readouterr()
    assert "could not unregister" in captured.err
    assert "ghost-b" in manager.unregistered


def test_without_a_production_root_nothing_is_touched(runner_and_manager, monkeypatch, tmp_path):
    """No production root means no way to tell a live profile from an orphan.

    Guessing wrong here unregisters a LIVE gateway, so the cleanup touches
    nothing at all instead.
    """
    module, manager, scandir, _prod_home, _scratch = runner_and_manager
    monkeypatch.setattr(module, "_PRODUCTION_HERMES_ROOT", tmp_path / "no-such-root")
    _make_slot(scandir, "ghost-profile")

    module._cleanup_orphan_gateway_slots()

    assert manager.unregistered == []


def test_the_start_of_run_pass_leaves_a_fresh_slot_alone(runner_and_manager):
    """The start-of-run pass spares the slots a CONCURRENT run is still using.

    A slot a concurrent run created seconds ago is not yet stale; one a
    previous run left behind is. Only the stale one is reclaimed.
    """
    module, manager, scandir, _prod_home, _scratch = runner_and_manager
    _make_slot(scandir, "fresh-slot")
    _make_slot(scandir, "stale-slot")
    stale = scandir / "gateway-stale-slot"
    old = time.time() - 7200
    os.utime(stale, (old, old))

    module._cleanup_orphan_gateway_slots(min_age_seconds=1800)

    assert manager.unregistered == ["stale-slot"]


def test_a_malformed_slot_does_not_cost_the_run_its_failure_report(
    runner_and_manager, monkeypatch, capsys, tmp_path
):
    """The run still prints its failure report when a malformed slot is present.

    The cleanup runs at the end of the run, right before the failure report.
    An exception there used to escape ``main()``: the run died with a
    traceback, no report, no exit code — every later run of the suite died the
    same way until the directory was removed by hand.
    """
    module, _manager, scandir, _prod_home, _scratch = runner_and_manager
    _make_slot(scandir, "Bad Name")

    failing = tmp_path / "test_failing.py"
    failing.write_text("def test_fails():\n    assert False\n", encoding="utf-8")

    def _fake_run_one_file(file, passthrough, repo_root, timeout, retries):
        return (file, 1, "1 failed in 0.01s\n", {"failed": 1}, 0.01)

    monkeypatch.setattr(module, "_run_one_file", _fake_run_one_file)
    monkeypatch.setattr(module, "_save_durations", lambda *a, **k: None)
    monkeypatch.setattr(module, "_sweep_killed_run_roots", lambda *a, **k: None)
    monkeypatch.setattr(module, "_runner_scratch_root", lambda: str(tmp_path / "run-root"))
    monkeypatch.setattr(sys, "argv", ["run_tests_parallel.py", "--paths", str(tmp_path)])

    rc = module.main()

    captured = capsys.readouterr()
    assert rc == 1
    assert "=== Failure output ===" in captured.out
    assert "not a valid profile name" in captured.err
    assert "Traceback" not in captured.err
