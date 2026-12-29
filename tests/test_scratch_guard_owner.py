"""The scratch guard's counter-tests: the cases that PROVE the guards do not kill live work.

The guards exist to stop a runaway from filling the disk. The first cut of them did that and
also deleted the files of running workers, spared the orphan they were built to kill, and read
a roster from a directory that owns nothing. Each test here is one of those failures, written
so that the mistake cannot come back:

* the size cap asks who holds a file before it takes it away;
* the reaper's proof is the roster, not ``ppid == 1``;
* the filter that spares the top-level candidates spares the descendants too;
* a tree no Hermes home owns is disarmed, not served by an empty roster;
* a malformed verdict is reported, not raised — ``hermes doctor`` must not die on it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

import hermes_constants_scratch_guard as guard
import hermes_constants_scratch_owner as owner
from hermes_constants_scratch import prune_idle_entries
from tests.waiting import wait_until


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    """A Hermes home of its own, with the scratch tree inside it."""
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
    """Live processes holding *path* open."""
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
    """Record *pid* in the checkpoint with the owner that started it."""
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


@pytest.mark.platforms("linux")
def test_the_size_cap_spares_a_file_a_live_process_still_holds(root):
    """The cap decides on SIZE; the OWNER decides whether the file may go.

    Unlinking a file a live process still holds frees nothing — an open file keeps its blocks
    until the last writer closes it — and it breaks the writer, which goes on writing into a
    descriptor with no name. So the cap asks who holds the file, and spares it when the answer
    is "a process that is still running"."""
    held = _grow_file(root / "runaway" / "out.txt", 64 * 1024)
    writer = subprocess.Popen(
        ["sh", "-c", f"exec 9>>{held}; sleep 60"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        wait_until(lambda: _holders(held), timeout=30, what="the writer holding the scratch file")
        assert writer.pid in {proc.pid for proc in _holders(held)}
        assert held.stat().st_size == 64 * 1024, "the writer truncated the file"

        removed = prune_idle_entries(root, 24, frozenset(), None, max_entry_bytes=8 * 1024)

        assert held.exists(), "the size cap deleted the file of a live writer"
        assert removed == 0
        state = guard.read_guard_state(guard.guard_state_file(root))
        assert state is not None and state.size == guard.ALERT, "the spared hog was not reported"
        assert any("out.txt" in path for path in state.oversize_files)
    finally:
        writer.kill()
        writer.wait(timeout=30)


@pytest.mark.platforms("linux")
def test_the_size_cap_spares_the_entry_of_a_file_a_live_process_still_holds(root):
    """The entry is not taken away either. Deleting the hog and then the directory that holds it
    is the same break: the writer is alive, and the cap exists for runaways, not for work in
    progress."""
    held = _grow_file(root / "runaway" / "out.txt", 64 * 1024)
    writer = subprocess.Popen(
        ["sh", "-c", f"exec 9>>{held}; sleep 60"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        wait_until(lambda: _holders(held), timeout=30, what="the writer holding the scratch file")

        prune_idle_entries(root, 24, frozenset(), None, max_entry_bytes=8 * 1024)

        assert (root / "runaway").exists(), "the entry of a live writer was removed"
    finally:
        writer.kill()
        writer.wait(timeout=30)


@pytest.mark.platforms("linux")
def test_the_reaper_does_not_kill_a_detached_job_whose_owner_is_alive(root):
    """``ppid == 1`` is not proof of a dead owner.

    On this host PID 1 is the container's init, not Hermes: every detached job whose launcher
    exited satisfies ``ppid == 1`` while its owner is still working. The roster's owner is the
    proof: alive owner, protected job."""
    held = _grow_file(root / "out.txt", 64)
    # The launcher exits and the job is reparented to init — while its owner (this process)
    # keeps running. Exactly the shape the old rule killed.
    subprocess.run(["sh", "-c", f"sh -c 'exec 9<{held}; sleep 60' >/dev/null 2>&1 & exit 0"], check=True)
    wait_until(lambda: _holders(held), timeout=30, what="the detached job holding the scratch file")
    detached = [proc for proc in _holders(held) if proc.ppid() == 1]
    assert detached, "the job was not reparented to init on this host"
    job = detached[0]
    _register(root.parent.parent, job.pid, os.getpid(), psutil.Process().create_time())

    reaped = guard.reap_worker_orphans(root, min_age_s=0.0)

    assert job.pid not in {r.pid for r in reaped}, "a detached job of a live owner was killed"
    assert psutil.pid_exists(job.pid), "a detached job of a live owner was killed"


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass  # the reap must deliver a real SIGTERM to the orphan
def test_the_reaper_does_not_kill_a_registered_live_descendant(root):
    """The filter that spares the top-level candidates spares the DESCENDANTS too.

    A killed orphan leaves its children reparented to init, still holding the file, so the tree
    is reaped with it. But a child that Hermes registered and still supervises is live work: it
    went through the same filter as every other candidate before it can be killed."""
    held = _grow_file(root / "out.txt", 64)
    subprocess.run(["sh", "-c", f"sh -c 'exec 9<{held}; sleep 60' >/dev/null 2>&1 & exit 0"], check=True)
    wait_until(lambda: _holders(held), timeout=30, what="the orphan holding the scratch file")
    orphans = [proc for proc in _holders(held) if proc.ppid() == 1]
    assert orphans, "the orphan was not reparented to init on this host"
    orphan = orphans[0]
    children = psutil.Process(orphan.pid).children(recursive=True)
    assert children, "the orphan has no child to protect"
    child = children[0]
    # The child is registered and its owner is alive: it is protected work, not a victim.
    _register(root.parent.parent, child.pid, os.getpid(), psutil.Process().create_time())
    owner_pid, owner_birth = _dead_owner()
    _register(root.parent.parent, orphan.pid, owner_pid, owner_birth)

    reaped = guard.reap_worker_orphans(root, min_age_s=0.0)

    assert orphan.pid in {r.pid for r in reaped}, "the orphan of the dead session was not reaped"
    assert child.pid not in {r.pid for r in reaped}, "a registered live descendant was killed"
    assert psutil.pid_exists(child.pid), "a registered live descendant was killed"
    if psutil.pid_exists(child.pid):
        psutil.Process(child.pid).kill()


def test_the_roster_splits_registered_processes_by_what_their_owner_proves(root):
    """The rule the reaper runs on, in one place: a registered process is protected only while
    its owner is alive (or unprovable). The background command of a dead worker session is
    registered too — sparing it for being registered is sparing the orphan the reaper exists to
    kill."""
    live = subprocess.Popen(["sh", "-c", "sleep 60"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    orphan = subprocess.Popen(["sh", "-c", "sleep 60"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        owner_pid, owner_birth = _dead_owner()
        _register(root.parent.parent, live.pid, os.getpid(), psutil.Process().create_time())
        _register(root.parent.parent, orphan.pid, owner_pid, owner_birth)

        roster = owner.read_roster(root.parent.parent)

        assert live.pid in roster.protected, "a process whose owner is alive was not protected"
        assert live.pid not in roster.orphaned
        assert orphan.pid in roster.orphaned, "the background command of a dead worker was spared"
        assert orphan.pid not in roster.protected, "a process whose owner is dead was protected"
    finally:
        for proc in (live, orphan):
            proc.kill()
            proc.wait(timeout=30)


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass  # the reap must deliver a real SIGTERM to the orphan
def test_a_tree_outside_the_layout_is_served_by_the_real_roster(tmp_path, monkeypatch):
    """A root outside the layout must not be served by a roster read from a directory that owns
    nothing.

    The old rule took ``parent.parent`` blindly: for ``/var/tmp/hermes-pytest`` that is
    ``/var``, the ledger came back empty, and the "registered" check was inert exactly where
    it was needed — the production reaper, armed over the test harness with no safety net.
    The roster now comes from the real configuration (the active home), so the same tree is
    served by the same registry as every other: an orphan of a dead session is reaped, and a
    live session's process is spared."""
    home = tmp_path / "home"
    (home / "cache" / "scratch").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    doomed_file = _grow_file(elsewhere / "doomed.txt", 64)
    spared_file = _grow_file(elsewhere / "spared.txt", 64)
    for held in (doomed_file, spared_file):
        subprocess.run(["sh", "-c", f"sh -c 'exec 9<{held}; sleep 60' >/dev/null 2>&1 & exit 0"], check=True)
    wait_until(lambda: _holders(doomed_file) and _holders(spared_file), timeout=30,
               what="the detached jobs holding the scratch files")
    doomed = [proc for proc in _holders(doomed_file) if proc.ppid() == 1]
    spared = [proc for proc in _holders(spared_file) if proc.ppid() == 1]
    assert doomed and spared, "the jobs were not reparented to init on this host"
    owner_pid, owner_birth = _dead_owner()
    _register(home, doomed[0].pid, owner_pid, owner_birth)
    _register(home, spared[0].pid, os.getpid(), psutil.Process().create_time())

    assert owner.layout_home(elsewhere) is None, "a tree outside the layout was given a home"
    assert owner.roster_home(elsewhere) == home, "the roster came from a guessed directory"
    reaped = guard.reap_worker_orphans(elsewhere, min_age_s=0.0)

    assert doomed[0].pid in {r.pid for r in reaped}, "the real roster did not reach the tree"
    assert spared[0].pid not in {r.pid for r in reaped}, "a live session's process was killed"
    assert psutil.pid_exists(spared[0].pid), "a live session's process was killed"
    # And the verdict does not land next to nothing.
    prune_idle_entries(elsewhere, 24, frozenset(), None)
    assert not guard.guard_state_file(elsewhere).exists()


def test_a_malformed_verdict_is_reported_and_never_raised(tmp_path):
    """``hermes doctor`` reads this file on every run. A truncated, hand-edited or half-written
    verdict must be reported, not raised: the conversions used to sit outside the guard, and a
    bad number took the doctor down with it."""
    from hermes_cli.doctor_state import _check_scratch_guard

    scratch = tmp_path / "home" / "cache" / "scratch"
    scratch.mkdir(parents=True)
    state_file = tmp_path / "home" / "logs" / "scratch-guard.json"
    state_file.parent.mkdir(parents=True)
    state_file.write_text(json.dumps({
        "size": "alert",
        "disk": "alert",
        "disk_used_percent": "not-a-number",
        "oversize_files": "not-a-list",
        "reaped_orphans": ["not-a-pid"],
        "measured_at": "soon",
    }), encoding="utf-8")

    state = guard.read_guard_state(state_file)

    assert state is not None, "a malformed verdict was not read at all"
    assert state.disk_used_percent is None
    assert state.reaped_orphans == ()
    assert state.measured_at == 0.0
    _check_scratch_guard(scratch, "")


def test_the_checkpoint_records_the_owner_of_a_background_command(tmp_path, monkeypatch):
    """Without the owner, a checkpoint entry says only "a pid is running" — and the background
    command of a dead worker session is then indistinguishable from live work. The checkpoint
    records the process that started the command, which is what the roster reads."""
    import threading

    from tools.process_registry import ProcessSession
    from tools.process_registry_checkpoint import ProcessCheckpointMixin

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    class _Registry(ProcessCheckpointMixin):
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._running: dict = {}
            self._finished: dict = {}

        def _safe_host_start_time(self, pid):
            return None

        def _detached_host_fate(self, pid, expected_start):
            return "running"

    registry = _Registry()
    registry._running["proc_1"] = ProcessSession(id="proc_1", command="sleep 60", pid=os.getpid())
    registry._write_checkpoint()

    entries = json.loads((home / "processes.json").read_text(encoding="utf-8"))
    assert len(entries) == 1, "the checkpoint did not record the running command"
    assert entries[0]["spawner_pid"] == os.getpid(), "the owner of the command was not recorded"
    assert entries[0]["spawner_create"], "the owner's identity was not recorded"


if __name__ == "__main__":  # pragma: no cover - manual run
    sys.exit(pytest.main([__file__, "-v"]))
