"""Who owns a process: the roster Hermes keeps, and what that roster proves.

The scratch guard kills processes. A kill that lands on work someone is still doing is
worse than the runaway it was meant to stop, so the guard needs PROOF before it kills
anything — not "its parent is gone" (on a host whose PID 1 is the container's init, every
detached job satisfies that) but "Hermes itself started this, and the process that started
it is provably gone".

Two registries hold that proof, and both record the OWNER of an entry:

* the machine spawn ledger (``<machine root>/spawn-ledger.json``) — every long-lived entry
  point and MCP helper, with the pid that spawned it;
* the process checkpoint (``<home>/processes.json``) — the background commands of the
  sessions, each with the pid of the process that started it.

The owner decides the entry's fate:

* owner alive, or unprovable → the entry is **protected**: never killed;
* owner provably dead → the entry is an **orphan**: exactly what the reaper exists to kill.

An entry with no recorded owner is protected. "Cannot prove" is never "prove", and an
unrecorded owner is the common case for the long-lived entry points (a gateway outliving
its launcher is not an orphan).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Roster:
    """What Hermes' own registries say about the processes on this host."""

    protected: frozenset[int] = frozenset()
    orphaned: frozenset[int] = frozenset()
    sources: tuple[Path, ...] = ()

    def __bool__(self) -> bool:
        """True when the registries said anything at all about this host."""
        return bool(self.protected or self.orphaned)


def layout_home(root: Path) -> Path | None:
    """The home of a Hermes-shaped scratch tree (``<home>/cache/scratch``), or ``None``.

    A tree outside that shape belongs to no home: ``/var/tmp/hermes-pytest`` — the test
    runner's — is not a Hermes scratch tree, and the directory two levels up from it owns
    nothing.
    """
    root = Path(root)
    if root.name != "scratch" or root.parent.name != "cache":
        return None
    return root.parent.parent


def roster_home(root: Path) -> Path | None:
    """The home whose registries speak for the processes behind *root*.

    A Hermes-shaped tree belongs to the home its own layout names — that is where its
    registries live. A tree outside the layout has no home of its own, so the REAL
    configuration answers: the active home (``HERMES_HOME``).

    Either way the roster is a real one. The old rule read ``parent.parent`` blindly, so for
    ``/var/tmp/hermes-pytest`` it looked for ``/var/spawn-ledger.json`` — an empty set, and a
    safety net that is inert exactly where it is needed.
    """
    home = layout_home(root)
    if home is not None:
        return home
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home())
    except Exception:  # health: allow BLE001 -- an unreadable home means no roster
        return None


def read_roster(home: Path) -> Roster:
    """The processes Hermes' own registries know about, split by what they prove.

    ``protected`` are the processes whose owner is alive — or whose owner cannot be proven
    gone: they are never killed, and the guard never touches their files. ``orphaned`` are
    the ones whose owner is PROVABLY gone: the reaper's candidates, and the only processes
    the size cap may delete the file out from under.
    """
    from hermes_cli.process_identity import entry_still_running, spawner_is_dead
    from hermes_constants import get_default_hermes_root

    try:
        machine = Path(get_default_hermes_root(home=home))
    except Exception:  # health: allow BLE001 -- the profile home is the fallback
        machine = Path(home)
    sources = [(machine / "spawn-ledger.json", "create_time")]
    for base in {Path(home), machine}:
        sources.append((base / "processes.json", "host_start_time"))
    protected: set[int] = set()
    orphaned: set[int] = set()
    read: list[Path] = []
    for path, stamp_key in sources:
        try:
            entries = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        read.append(path)
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            pid = entry.get("pid")
            if not isinstance(pid, int) or pid <= 0 or entry.get("pid_scope", "host") != "host":
                continue
            if not _still_running(entry, pid, stamp_key, entry_still_running):
                continue
            # The owner's fate decides the entry's: a recorded spawner that is provably gone
            # makes this an orphan (the mcp-helper rule, generalized to every purpose and to
            # both registries); an alive or unprovable owner protects it.
            if spawner_is_dead(entry) is True:
                orphaned.add(pid)
            else:
                protected.add(pid)
    return Roster(frozenset(protected), frozenset(orphaned), tuple(read))


def _still_running(entry: dict, pid: int, stamp_key: str, entry_still_running) -> bool:
    """Is the process this entry names still the same incarnation?"""
    import psutil

    stamp = entry.get(stamp_key)
    try:
        if stamp_key == "create_time":
            return bool(entry_still_running(entry))  # boot ticks survive a clock step
        if stamp is None:
            return psutil.pid_exists(pid)
        from gateway.status import get_process_start_time

        return get_process_start_time(pid) == stamp
    except (psutil.Error, OSError, TypeError, ValueError):
        return False
