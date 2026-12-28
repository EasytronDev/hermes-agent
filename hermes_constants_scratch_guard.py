"""Guards for the scratch tree: what an idle-time prune cannot see.

The idle prune (:func:`hermes_constants_scratch.prune_idle_entries`) reaps what STOPPED — entries
with no write anywhere in their subtree for ``SCRATCH_MAX_IDLE_HOURS``. A file that is still being
written has a fresh mtime, so the prune classifies it as active and keeps it, pass after pass.
That is the hole a runaway producer walks through: a script that appends to its own output file
grows without bound while the prune watches it, and nothing measures the size, nothing measures
the volume, and nobody is told. A measured incident: one file grew from 11,809 bytes to 998 GB
over 2d22h at 4.15 MB/s, and the 24-hour prune never touched it — for the prune it was "active".

Three guards close the three gaps, and they run in this order, because each one feeds the next:

* **Orphans** — a worker session that dies leaves its background command running, reparented to
  init. The prune's own rule reaps a process that LIVES INSIDE the tree; the runaway that filled
  a terabyte wrote INTO the tree from a cwd outside it, so that rule never saw it. A process
  Hermes started whose owner is PROVABLY gone, and that still holds the tree open, is killed
  here. Killing the writer first is what makes the size guard effective: a deleted file that is
  still open keeps its blocks until the last writer closes it.
* **Size** — a file (or an entry) above ``SCRATCH_MAX_ENTRY_BYTES`` is an ALARM and is removed
  even when it was written a second ago. The cap is the one thing the idle rule cannot express:
  it is about how big something is, not when it was last touched. A file a LIVE process still
  holds open is not removed: unlinking it frees nothing and breaks the writer.
* **Disk** — the volume the scratch lives on is measured every pass; above
  ``SCRATCH_DISK_ALERT_PERCENT`` the pass says so out loud. A full disk is otherwise discovered
  by a failed write, which is too late to act on.

The reaper's proof is the REGISTRY, never the process tree: ``ppid == 1`` says nothing on a
host whose PID 1 is the container's init, where every detached job satisfies it. What says the
work is over is the owner the registry recorded — see ``hermes_constants_scratch_owner``.

Every guard fails CLOSED: a measurement that cannot be taken is an ALARM, never "OK". The state a
pass measured is written next to the prune log (``<home>/logs/scratch-guard.json``) so ``hermes
doctor`` and an operator can read the last verdict without waiting for the next incident.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import hermes_constants_scratch_owner as owner

logger = logging.getLogger(__name__)

# A reparented process is only an orphan once it is old enough that its owner is really gone:
# a command that lost its parent a second ago is still doing its work. The desktop reaper uses
# 180 s for the same reason (``hermes_cli.dashboard_procs._REAP_MIN_AGE_SECONDS``).
ORPHAN_MIN_AGE_SECONDS = 300.0
# How long a TERMed orphan gets before KILL.
_ORPHAN_GRACE_SECONDS = 3.0
# The state file name, next to ``scratch-prune.log``.
GUARD_STATE_NAME = "scratch-guard.json"

OK = "ok"
ALERT = "alert"
UNKNOWN = "unknown"


def max_entry_bytes() -> int:
    """The size cap in force: the largest scratch file the prune keeps."""
    from hermes_constants import SCRATCH_MAX_ENTRY_BYTES

    return int(SCRATCH_MAX_ENTRY_BYTES)


def disk_alert_percent() -> float:
    """The volume usage percent above which a pass raises the alarm."""
    from hermes_constants import SCRATCH_DISK_ALERT_PERCENT

    return float(SCRATCH_DISK_ALERT_PERCENT)


def _scan_entry(entry: Path, cap: int) -> tuple[list[tuple[Path, int]], int | None]:
    """``(files above *cap*, entry total)``; the total is ``None`` when it cannot be measured.

    The total is ``None`` for an entry this user cannot read. ``None`` is not "small": the caller
    reads it as "unknown", which is an alarm (see :func:`scan_sizes`).
    """
    try:
        st = os.lstat(entry)
    except OSError:
        return [], None
    if not stat.S_ISDIR(st.st_mode):
        return ([(entry, st.st_size)] if st.st_size > cap else []), st.st_size
    hogs: list[tuple[Path, int]] = []
    total = st.st_size
    stack = [str(entry)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for child in it:
                    try:
                        cst = child.stat(follow_symlinks=False)
                    except OSError:
                        return hogs, None
                    total += cst.st_size
                    if cst.st_size > cap and stat.S_ISREG(cst.st_mode):
                        hogs.append((Path(child.path), cst.st_size))
                    if child.is_dir(follow_symlinks=False):
                        stack.append(child.path)
        except OSError:
            return hogs, None
    return hogs, total


@dataclass(frozen=True)
class SizeScan:
    """What one pass measured about the size of the tree."""

    oversize_files: tuple[tuple[Path, int], ...] = ()
    oversize_entries: tuple[tuple[Path, int], ...] = ()
    entry_totals: tuple[tuple[Path, int], ...] = ()
    unmeasurable: tuple[Path, ...] = ()

    @property
    def ok(self) -> bool:
        """True only when nothing is over the cap AND nothing was left unmeasured."""
        return not self.oversize_files and not self.oversize_entries and not self.unmeasurable


def scan_sizes(entries: Iterable[Path], cap: int) -> SizeScan:
    """Measure *entries* (top-level scratch entries) against *cap*.

    An entry above the cap is reported twice: as the files above the cap inside it (the hogs
    that actually hold the blocks) and as the entry itself (an entry can be over the cap with no
    single file over it). An entry that cannot be measured is reported as unmeasurable — the
    fail-closed half of the guard: "I could not read it" is an alarm, never a pass.
    """
    files: list[tuple[Path, int]] = []
    over_entries: list[tuple[Path, int]] = []
    totals: list[tuple[Path, int]] = []
    unmeasurable: list[Path] = []
    for entry in entries:
        hogs, total = _scan_entry(entry, cap)
        files.extend(hogs)
        if total is None:
            unmeasurable.append(entry)
            continue
        totals.append((entry, total))
        if total > cap:
            over_entries.append((entry, total))
    return SizeScan(tuple(files), tuple(over_entries), tuple(totals), tuple(unmeasurable))


def disk_used_percent(path: Path) -> float | None:
    """Percent of the volume holding *path* that is used; ``None`` when it cannot be read."""
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return None
    if usage.total <= 0:
        return None
    return usage.used / usage.total * 100.0


def disk_state(path: Path, threshold: float | None = None) -> str:
    """``"alert"`` at or above *threshold* percent used, ``"ok"`` below it, ``"unknown"`` when
    the volume could not be measured — "could not read it" must never read as "fine"."""
    percent = disk_used_percent(path)
    if percent is None:
        return UNKNOWN
    limit = disk_alert_percent() if threshold is None else float(threshold)
    return ALERT if percent >= limit else OK


@dataclass(frozen=True)
class GuardState:
    """The verdict of the last pass, for a human (or ``hermes doctor``) to read."""

    size: str = OK
    disk: str = OK
    disk_used_percent: float | None = None
    oversize_files: tuple[str, ...] = ()
    oversize_entries: tuple[str, ...] = ()
    unmeasurable: tuple[str, ...] = ()
    reaped_orphans: tuple[int, ...] = ()
    measured_at: float = 0.0

    @property
    def ok(self) -> bool:
        """True when every guard passed and every measurement was readable."""
        return self.size == OK and self.disk == OK


def guard_state_file(root: Path) -> Path:
    """Where the verdict lands: ``<home>/logs/scratch-guard.json``, next to the prune log.

    The home is the one that OWNS this scratch tree — the tree's own layout
    (:func:`hermes_constants_scratch_owner.layout_home`), not a guess from ``parent.parent``:
    for a tree outside the layout that guess is a directory that owns nothing, and the
    verdict would land next to nothing.
    """
    home = owner.layout_home(root)
    base = Path(home) if home is not None else Path(root).parent.parent
    return base / "logs" / GUARD_STATE_NAME


def write_guard_state(state: GuardState, path: Path) -> bool:
    """Write the verdict; a failed write is logged, never raised (the prune must not die)."""
    payload = {
        "size": state.size,
        "disk": state.disk,
        "disk_used_percent": state.disk_used_percent,
        "oversize_files": list(state.oversize_files),
        "oversize_entries": list(state.oversize_entries),
        "unmeasurable": list(state.unmeasurable),
        "reaped_orphans": list(state.reaped_orphans),
        "measured_at": state.measured_at,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    except OSError as exc:
        logger.warning("scratch guard: could not write %s: %s", path, exc)
        return False
    return True


def read_guard_state(path: Path) -> GuardState | None:
    """The last verdict, or ``None`` when there is none (or it cannot be read).

    A malformed state is not a crash: ``hermes doctor`` reads this file on every run, and a
    hand-edited, truncated or half-written verdict must be reported, not raised. Every field
    is therefore coerced on its own — one bad value costs that value, never the read.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return GuardState(
        size=str(data.get("size", UNKNOWN)),
        disk=str(data.get("disk", UNKNOWN)),
        disk_used_percent=_as_float(data.get("disk_used_percent")),
        oversize_files=_as_str_tuple(data.get("oversize_files")),
        oversize_entries=_as_str_tuple(data.get("oversize_entries")),
        unmeasurable=_as_str_tuple(data.get("unmeasurable")),
        reaped_orphans=_as_int_tuple(data.get("reaped_orphans")),
        measured_at=_as_float(data.get("measured_at")) or 0.0,
    )


def _as_float(value: Any) -> float | None:
    """The number *value* holds, or ``None`` when it holds no number."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_str_tuple(value: Any) -> tuple[str, ...]:
    """The list of paths *value* holds, or nothing when it holds no list."""
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(item) for item in value)


def _as_int_tuple(value: Any) -> tuple[int, ...]:
    """The list of pids *value* holds, dropping the ones that are not pids."""
    if not isinstance(value, (list, tuple)):
        return ()
    pids: list[int] = []
    for item in value:
        try:
            pids.append(int(item))
        except (TypeError, ValueError):
            continue
    return tuple(pids)


@dataclass(frozen=True)
class ReapedOrphan:
    """One orphan of a dead worker session, killed: its pid, its name, and the evidence."""

    pid: int
    name: str
    evidence: str


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _scratch_descriptor(proc, root_real: str) -> str | None:
    """The scratch path *proc* holds open, or ``None``.

    A descriptor is the evidence, not the command line. The runaway's writer names no scratch
    path at all (its argv is ``sed s/^/  /``) — only the descriptor it writes through gives it
    away — and a process that merely mentions a path is not holding it.
    """
    try:
        opened = proc.open_files()
    except Exception:  # health: allow BLE001 -- psutil raises its own hierarchy; an unreadable proc is not a candidate
        return None
    for handle in opened:
        path = handle.path.removesuffix(" (deleted)")
        if path.startswith("/") and _under(path, root_real):
            return path
    return None


def _own_descendants_holding(proc, root_real: str) -> list[tuple[Any, str]]:
    """*proc*'s descendants that hold the scratch open.

    A killed orphan leaves its children reparented to init, still holding the file — and a file
    that is still open keeps its blocks. The tree is therefore reaped with the orphan.
    """
    try:
        children = proc.children(recursive=True)
    except Exception:  # health: allow BLE001 -- psutil raises its own hierarchy; an unreadable tree is not expanded
        return []
    found: list[tuple[Any, str]] = []
    for child in children:
        evidence = _scratch_descriptor(child, root_real)
        if evidence is not None:
            found.append((child, evidence))
    return found


def orphan_candidates(
    root: Path, *, min_age_s: float = ORPHAN_MIN_AGE_SECONDS, roster: owner.Roster | None = None,
) -> list[tuple[int, str, str]]:
    """``(pid, name, evidence)`` for the processes Hermes OWNS whose owner is provably gone.

    A candidate is a process for which ALL of these hold:

    * Hermes itself started it — it is in the spawn ledger or the process checkpoint, with
      the pid of the process that started it. That is POSITIVE evidence of possession: the
      guard never kills a process it cannot show it owns;
    * that owner is PROVABLY gone — the registry's own rule (a recorded spawner that is
      dead). An owner that is alive, or whose record cannot be read, protects the process;
    * it is this user, not PID 1, and not in the pruner's own lineage;
    * it is older than *min_age_s* (a command that lost its parent a moment ago is still working);
    * it holds the scratch tree open (see :func:`_scratch_descriptor`).

    ``ppid == 1`` is deliberately NOT one of the criteria. On a host whose PID 1 is the
    container's init, every detached job satisfies it — a background command whose launcher
    exited while its owner is still working would be killed for having been reparented. The
    owner recorded in the registry is what says the work is over.

    A tree no Hermes home owns yields no candidates at all: there is nothing there that is
    provably ours, so the guard stays disarmed there.
    """
    import psutil

    try:
        uid = os.getuid()
    except AttributeError:  # pragma: no cover - Windows has no getuid
        return []
    home = owner.roster_home(root)
    if home is None:
        return []
    if roster is None:
        try:
            roster = owner.read_roster(home)
        except Exception as exc:  # health: allow BLE001 -- an unreadable roster proves nothing
            logger.info("scratch guard: roster unreadable (%s: %r), nothing reaped this pass",
                        type(exc).__name__, str(exc))
            return []
    if not roster.orphaned:
        return []
    root_real = os.path.realpath(str(root))
    own = os.getpid()
    from hermes_constants_scratch import _own_lineage

    lineage = _own_lineage()
    if lineage is None:
        # The pruner's own ancestry is unknown: spare every process rather than guess.
        return []
    candidates: list[tuple[int, str, str]] = []
    for pid in sorted(roster.orphaned):
        try:
            proc = psutil.Process(pid)
            if proc.pid == own or proc.pid == 1 or proc.pid in lineage:
                continue
            if proc.uids().real != uid:
                continue
            try:
                age = time.time() - proc.create_time()
            except (psutil.Error, OSError):
                continue  # an undeterminable age must never widen the reap
            if age < min_age_s:
                continue
            evidence = _scratch_descriptor(proc, root_real)
            if evidence is None:
                continue
            try:
                name = proc.name()
            except (psutil.Error, OSError):
                name = "?"
            candidates.append((pid, name, evidence))
        except (psutil.Error, OSError):
            continue
    return candidates


def live_file_holders(paths: Iterable[str | Path]) -> dict[str, set[int]]:
    """The live pids holding each of *paths* open.

    A file that is still open keeps its blocks: unlinking it frees nothing, and the writer
    goes on writing into a descriptor with no name. The size cap therefore asks who holds
    the file before it takes it away — the one question the cap itself cannot answer.

    The map is keyed by the resolved path, so a holder that reached the file through a
    symlink is found under the same key as the file the cap is looking at.
    """
    import psutil

    wanted = {os.fspath(p) for p in paths}
    if not wanted:
        return {}
    resolved = {os.path.realpath(p) for p in wanted}
    holders: dict[str, set[int]] = {}
    for proc in psutil.process_iter(["pid"]):
        try:
            opened = proc.open_files()
        except Exception:  # health: allow BLE001 -- psutil raises its own hierarchy; an unreadable proc holds nothing we can prove
            continue
        for handle in opened:
            path = handle.path.removesuffix(" (deleted)")
            try:
                real = os.path.realpath(path)
            except (OSError, ValueError):
                continue
            if real in resolved:
                holders.setdefault(real, set()).add(proc.pid)
    return holders


def reap_worker_orphans(
    root: Path, *, min_age_s: float = ORPHAN_MIN_AGE_SECONDS, audit: logging.Logger | None = None,
) -> list[ReapedOrphan]:
    """Kill the background commands of worker sessions that died, still writing into *root*.

    This is the link the idle prune is missing between "the session died" and "the file grew to
    a terabyte": the prune only reaps a process that lives INSIDE the tree, and the runaway
    wrote into it from elsewhere. The orphan's own children are reaped with it — a killed
    orphan leaves them reparented to init, still holding the file open, and an open file keeps
    its blocks.

    Returns the orphans it killed. Never raises: a reaper that dies takes the prune with it.
    """
    import psutil

    log = audit if audit is not None else logger
    home = owner.roster_home(root)
    roster: owner.Roster | None = None
    try:
        roster = owner.read_roster(home) if home is not None else None
        candidates = orphan_candidates(root, min_age_s=min_age_s, roster=roster)
    except Exception as exc:  # health: allow BLE001 -- psutil raises its own hierarchy; a failed scan reaps nothing
        log.info("scratch guard: orphan scan failed (%s: %r), nothing reaped this pass",
                 type(exc).__name__, str(exc))
        return []
    if not candidates:
        return []
    from hermes_constants_scratch import _own_lineage

    lineage = _own_lineage()
    own = os.getpid()
    # The processes the roster PROTECTS: Hermes' own, whose owner is alive or unprovable.
    # They are spared as descendants too — the filter the top-level candidates go through
    # is the filter every candidate goes through.
    protected = set(roster.protected) if roster is not None else set()
    victims: list[tuple[psutil.Process, str, str]] = []
    seen: set[int] = set()
    for pid, name, evidence in candidates:
        try:
            proc = psutil.Process(pid)
        except (psutil.Error, OSError):
            continue
        victims.append((proc, name, evidence))
        seen.add(pid)
    for proc, _name, _evidence in list(victims):
        for child, evidence in _own_descendants_holding(proc, os.path.realpath(str(root))):
            if child.pid in seen:
                continue
            # The SAME safety filter the top-level candidates went through. It used to apply
            # to the top-level candidates only, so a descendant that Hermes registered and
            # still supervises was killed without ever passing it.
            if child.pid == own or child.pid == 1:
                continue
            if lineage is not None and child.pid in lineage:
                continue
            if child.pid in protected:
                continue
            seen.add(child.pid)
            try:
                child_name = child.name()
            except (psutil.Error, OSError):
                child_name = "?"
            victims.append((child, child_name, evidence))
    reaped: list[ReapedOrphan] = []
    for proc, name, evidence in victims:
        try:
            proc.terminate()
        except (psutil.Error, OSError):
            continue
        log.info("scratch guard: sent TERM pid=%d name=%r — orphan of a dead worker session, "
                 "holding %r", proc.pid, name, evidence)
        reaped.append(ReapedOrphan(proc.pid, name, evidence))
    if not reaped:
        return []
    try:
        _, alive = psutil.wait_procs([proc for proc, _n, _e in victims], timeout=_ORPHAN_GRACE_SECONDS)
    except (psutil.Error, OSError):
        alive = []
    for proc in alive:
        try:
            if proc.status() == psutil.STATUS_ZOMBIE:
                continue  # already exited; only its parent has not collected it yet
            proc.kill()
        except (psutil.Error, OSError):
            continue
        log.info("scratch guard: sent KILL pid=%d (still running after TERM)", proc.pid)
    logger.info("scratch guard: reaped %d orphaned worker process(es)", len(reaped))
    return reaped
