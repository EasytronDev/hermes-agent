"""The scratch guards: a size cap the idle rule cannot express, a disk alarm, and the reaper
of worker orphans — each proven in BOTH directions.

The incident these exist for: a producer that appends to its own output file grew it from
11,809 bytes to 998 GB over 2d22h, and the 24-hour idle prune never touched it, because a file
that is still being written has a fresh mtime and is therefore "active". The chain that filled
the disk was: the worker session died, its background command kept writing, the prune kept the
file because it looked alive, and nothing measured the volume. Each guard closes one link, and
each is proven here by the case it must catch AND by the case it must leave alone.

The reaper's proof is the REGISTRY, not the process tree: a process is a candidate only when
Hermes' own roster says it started it AND the owner the roster recorded is provably gone.
``ppid == 1`` is not evidence of anything — on this host PID 1 is the container's init, and
every detached job satisfies it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

import hermes_constants_scratch_guard as guard
from hermes_constants_scratch import prune_idle_entries
from tests.waiting import wait_until


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    """A Hermes home of its own, with the scratch tree inside it.

    The guard resolves the home that owns a scratch tree from the real configuration, so a
    test points ``HERMES_HOME`` at its temporary home instead of pretending that a directory
    called ``home`` is one.
    """
    home = tmp_path / "home"
    scratch = home / "cache" / "scratch"
    scratch.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return scratch


def _grow_file(path: Path, size: int) -> Path:
    """A file that looks like a runaway: fresh mtime, so the idle rule keeps it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    now = time.time()
    os.utime(path, (now, now))
    return path


def _holders(path: Path) -> list[psutil.Process]:
    """Live processes holding *path* open.

    The ``AssertionError`` is the home I/O guard's: it refuses file I/O against the real
    Hermes home, and a test that runs inside that home must not die of it.
    """
    found = []
    for proc in psutil.process_iter(["pid"]):
        try:
            handles = proc.open_files()
        except (psutil.Error, OSError, AssertionError):
            continue
        if any(handle.path == str(path) for handle in handles):
            found.append(proc)
    return found


def _register(home: Path, pid: int, spawner_pid: int, spawner_create: float) -> None:
    """Record *pid* in the checkpoint the way the session that started it does.

    The owner — the process that started the command — is what the roster reads. Without it
    the entry says only "a pid is running", and a background command of a dead worker session
    is indistinguishable from live work: that is how the reaper came to spare the very orphan
    it exists to kill.
    """
    from gateway.status import get_process_start_time

    path = home / "processes.json"
    entries = []
    if path.exists():
        entries = json.loads(path.read_text(encoding="utf-8-sig"))
    entries.append({
        "session_id": f"test-{pid}",
        "pid": pid,
        "pid_scope": "host",
        "host_start_time": get_process_start_time(pid),
        "spawner_pid": spawner_pid,
        "spawner_create": spawner_create,
    })
    path.write_text(json.dumps(entries), encoding="utf-8")


def _dead_owner() -> tuple[int, float]:
    """A pid that was alive and is gone: the worker session that died."""
    proc = subprocess.Popen(["sh", "-c", "exit 0"])
    birth = psutil.Process(proc.pid).create_time()
    proc.wait(timeout=30)
    return proc.pid, birth


def test_the_size_guard_removes_a_file_that_grows_past_the_cap(root):
    """The hole the idle rule leaves: a file that is still being written has a fresh mtime, so
    the 24-hour prune classifies it as active and keeps it, pass after pass. The size cap is the
    one judgement the idle rule cannot express — the file is removed even though it was written
    a second ago, and the pass says so."""
    runaway = _grow_file(root / "runaway" / "out.txt", 64 * 1024)
    cap = 8 * 1024

    removed = prune_idle_entries(root, 24, frozenset(), None, max_entry_bytes=cap)

    assert not runaway.exists(), "the growing file survived the size guard"
    assert removed >= 1
    state = guard.read_guard_state(guard.guard_state_file(root))
    assert state is not None and state.size == guard.ALERT
    assert any("out.txt" in path for path in state.oversize_files)


def test_the_size_guard_leaves_a_large_but_stopped_file_alone(root):
    """The other direction, and the one that keeps the guard from eating real work: a file that
    is big but UNDER the cap, and stopped, is not touched and not reported. The cap is a bound on
    runaway size, not a budget the user's own files have to fit in."""
    legitimate = _grow_file(root / "campaign" / "gate_env_capture.txt", 64 * 1024)
    cap = 1024 * 1024

    removed = prune_idle_entries(root, 24, frozenset(), None, max_entry_bytes=cap)

    assert legitimate.exists(), "a large legitimate file was removed"
    assert legitimate.stat().st_size == 64 * 1024
    assert removed == 0
    state = guard.read_guard_state(guard.guard_state_file(root))
    assert state is not None and state.size == guard.OK
    assert not state.oversize_files and not state.oversize_entries


def test_the_size_guard_fails_closed_when_the_size_cannot_be_measured(root, monkeypatch):
    """Fail closed: an entry this user cannot read is NOT "under the cap". The verdict is an
    alarm, so an unreadable tree is never reported as a pass."""
    entry = root / "locked"
    entry.mkdir()
    (entry / "big.bin").write_bytes(b"x" * 4096)
    real_lstat = os.lstat

    def _blind_lstat(path, *args, **kwargs):
        if str(path).startswith(str(entry)):
            raise PermissionError(13, "Permission denied")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _blind_lstat)
    scan = guard.scan_sizes([entry], 1024)

    assert scan.unmeasurable == (entry,), "an unreadable entry was not reported"
    assert not scan.ok, "an unmeasured entry was reported as OK"


def test_the_disk_guard_alerts_above_the_threshold_and_stays_quiet_below(root, monkeypatch):
    """Both directions of the volume guard: 94% used raises the alarm (a full disk is otherwise
    discovered by a failed write, which is too late to act on), and a healthy volume does not."""

    class _Usage:
        def __init__(self, used: int, total: int) -> None:
            self.used, self.total = used, total
            self.free = total - used

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(94 * 100, 100 * 100))
    assert guard.disk_state(root) == guard.ALERT
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(12 * 100, 100 * 100))
    assert guard.disk_state(root) == guard.OK
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(89 * 100, 100 * 100))
    assert guard.disk_state(root) == guard.OK
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(90 * 100, 100 * 100))
    assert guard.disk_state(root) == guard.ALERT


def test_the_disk_guard_fails_closed_when_the_volume_cannot_be_measured(root, monkeypatch):
    """A volume that cannot be read is "unknown", never "ok": the guard that reports silence
    when it could not look is the guard that let a 94% disk through."""

    def _boom(_path):
        raise OSError(16, "Device not ready")

    monkeypatch.setattr(shutil, "disk_usage", _boom)
    assert guard.disk_state(root) == guard.UNKNOWN
    assert not guard.GuardState(size=guard.OK, disk=guard.UNKNOWN).ok


def test_the_disk_alarm_is_written_into_the_guard_state(root, monkeypatch):
    """The alarm is not a log line nobody reads: the pass records it, and the state file is
    where ``hermes doctor`` looks for it."""

    class _Usage:
        used, total, free = 94, 100, 6

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage())
    prune_idle_entries(root, 24, frozenset(), None)

    state = guard.read_guard_state(guard.guard_state_file(root))
    assert state is not None
    assert state.disk == guard.ALERT and not state.ok
    assert state.disk_used_percent == 94.0


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass  # the reap must deliver a real SIGTERM to an orphan
def test_the_reaper_kills_an_orphan_of_a_dead_worker_session(root):
    """The missing link in the chain that filled the disk: the worker session died, its
    background command was reparented to init and kept writing into the scratch. The prune's own
    rule never saw it — that rule reaps a process that LIVES INSIDE the tree, and the runaway
    wrote into the tree from a cwd outside it. Here the orphan holds the scratch file open, the
    roster records the owner that died, and the orphan is killed."""
    held = _grow_file(root / "out.txt", 64)
    # A session that dies: the shell it launched is reparented to init, still holding the file.
    subprocess.run(["sh", "-c", f"sh -c 'exec 9<{held}; sleep 60' >/dev/null 2>&1 & exit 0"], check=True)
    wait_until(lambda: _holders(held), timeout=30, what="the orphan holding the scratch file")
    orphans = [proc for proc in _holders(held) if proc.ppid() == 1]
    assert orphans, "the orphan was not reparented to init on this host"
    orphan = orphans[0]
    # The roster's half of the proof: Hermes started this, and the process that started it is
    # gone. Without the owner, the entry is "registered" and the orphan is spared.
    owner_pid, owner_birth = _dead_owner()
    _register(root.parent.parent, orphan.pid, owner_pid, owner_birth)

    reaped = guard.reap_worker_orphans(root, min_age_s=0.0)

    assert orphan.pid in {r.pid for r in reaped}, "the orphan of the dead session was not reaped"
    wait_until(lambda: not psutil.pid_exists(orphan.pid), timeout=30, what="the orphan to die")
    assert not psutil.pid_exists(orphan.pid)
    # The orphan's own tree goes with it: a file that is still open keeps its blocks, so the
    # space only comes back when the last holder is gone.
    wait_until(lambda: not _holders(held), timeout=30, what="the scratch file to be released")
    assert not _holders(held)


@pytest.mark.platforms("linux")
def test_the_reaper_leaves_a_process_whose_owner_is_alive(root):
    """The other direction, and the one that keeps the reaper from killing live work: a
    background command whose owner is still running is not an orphan, however long it has been
    running and whatever it holds open."""
    held = _grow_file(root / "out.txt", 64)
    child = subprocess.Popen(
        ["sh", "-c", f"exec 9<{held}; sleep 60"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        wait_until(lambda: _holders(held), timeout=30, what="the child holding the scratch file")
        assert child.pid in {proc.pid for proc in _holders(held)}
        assert psutil.Process(child.pid).ppid() == os.getpid(), "the child's owner is not this process"
        # The roster knows the owner, and the owner is alive: the entry is protected.
        _register(root.parent.parent, child.pid, os.getpid(), psutil.Process().create_time())

        candidates = guard.orphan_candidates(root, min_age_s=0.0)
        assert child.pid not in {pid for pid, _name, _evidence in candidates}

        reaped = guard.reap_worker_orphans(root, min_age_s=0.0)
        assert child.pid not in {r.pid for r in reaped}
        assert child.poll() is None, "a process whose owner is alive was killed"
    finally:
        child.kill()
        child.wait(timeout=30)


@pytest.mark.platforms("linux")
def test_the_reaper_spares_a_process_that_holds_nothing_of_the_scratch(root):
    """An orphan that holds nothing of the scratch is not ours to kill: the reap exists to stop
    the scratch from filling up, not to tidy the process table. Here the process is a proven
    orphan (its owner died) and it still is not a candidate — it holds nothing."""
    launcher = subprocess.Popen(
        ["sh", "-c", "sh -c 'sleep 60' >/dev/null 2>&1 & echo $!; exit 0"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    assert launcher.stdout is not None
    pid = int(launcher.stdout.read().strip())
    launcher.wait(timeout=30)
    owner_pid, owner_birth = _dead_owner()
    _register(root.parent.parent, pid, owner_pid, owner_birth)

    candidates = guard.orphan_candidates(root, min_age_s=0.0)

    assert candidates == [], "an orphan holding nothing of the scratch was a candidate"


def test_the_prune_records_the_verdict_next_to_its_own_log(root):
    """The verdict lands where an operator looks for it: next to the prune log, in the home the
    scratch belongs to."""
    prune_idle_entries(root, 24, frozenset(), root.parent.parent / "logs" / "scratch-prune.log")

    state_file = guard.guard_state_file(root)
    assert state_file == root.parent.parent / "logs" / "scratch-guard.json"
    assert state_file.exists()
    state = guard.read_guard_state(state_file)
    assert state is not None and state.measured_at > 0


if __name__ == "__main__":  # pragma: no cover - manual run
    sys.exit(pytest.main([__file__, "-v"]))
