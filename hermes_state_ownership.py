"""Who owns a profile's runtime store -- the only writer allowed to advance its epoch.

The runtime epoch is the store's fencing token: a write presents the epoch its
owner was handed, and the store refuses any write presenting a different one.
Whoever advances the epoch therefore invalidates the epoch the live owner holds,
and that owner's next write is refused -- which is exactly how a foreign peer
that bumps a live profile's epoch fences the profile out of its own store.

Ownership is the profile's own lock record (``gateway.lock`` beside the
profile's ``state.db``): the process holding the profile's lock publishes its
pid and process start time there.  The record names a process, not a string the
caller chooses, so a peer cannot pass its way in by quoting the owner's
``instance_id``.

This module reads that record as plain data and imports no gateway module, so
the state layer stays independent of the gateway (no import cycle either way).
Its liveness rules mirror the gateway's own: a holder that is gone, or whose pid
now belongs to a different process (the start time no longer matches), names no
live holder -- the profile is unowned and the next writer that takes the
profile's lock may take the epoch with it.
"""

import json
import os
from pathlib import Path

#: The profile's ownership lock, published beside the profile's ``state.db``.
OWNERSHIP_LOCK_NAME = 'gateway.lock'


def _lock_path(db_path) -> Path | None:
    """The ownership lock of the profile that owns *db_path*, or None when unknown."""
    if db_path is None:
        return None
    try:
        home = Path(os.path.expanduser(str(db_path))).parent.resolve()
    except (OSError, ValueError, RuntimeError):
        return None
    return home / OWNERSHIP_LOCK_NAME


def _read_record(lock_path: Path) -> dict | None:
    """The holder record published in *lock_path*, or None when it names nobody.

    A legacy record that is only a PID still names a holder.
    """
    try:
        raw = lock_path.read_text(encoding='utf-8-sig').strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = None
        try:
            payload = int(raw)
        except ValueError:
            return None
    if isinstance(payload, bool):
        return None
    if isinstance(payload, int):
        return {'pid': payload}
    return payload if isinstance(payload, dict) else None


def _record_pid(record: dict) -> int | None:
    """The pid the record names, or None when it names no usable pid."""
    try:
        pid = int(record['pid'])
    except (KeyError, TypeError, ValueError):
        return None
    return pid if pid > 0 else None


def _proc_stat(pid: int) -> tuple[str, int] | None:
    """``(state, start_ticks)`` from ``/proc/<pid>/stat``, or None when unreadable.

    ``start_ticks`` is field 22, the same field and the same units the gateway's
    lock record carries, so a record and a live process are comparable like with
    like.
    """
    try:
        with open(f'/proc/{pid}/stat', 'rb') as handle:
            fields = handle.read().rsplit(b')', 1)[1].split()
        return fields[0].decode('ascii', 'replace'), int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def process_start_time(pid: int) -> int | None:
    """The process's start fingerprint, in the units the lock record uses."""
    stat = _proc_stat(pid)
    if stat is not None:
        return stat[1]
    try:  # no /proc (macOS, Windows): the same fingerprint the gateway records
        import psutil  # type: ignore
        from hermes_cli.process_identity import process_birth
        return round(process_birth(psutil.Process(pid)) * 100)
    except Exception:
        return None


def _pid_alive(pid: int) -> bool:
    """True when *pid* is a live process; a zombie has already died."""
    stat = _proc_stat(pid)
    if stat is not None:
        return stat[0] != 'Z'
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True  # exists, but this process may not signal it
    except OSError:
        return False
    return True


def live_owner(db_path) -> dict | None:
    """The record of the profile's live owner, or None when nobody holds the profile.

    A record whose holder is gone, or whose pid now belongs to another process
    (the start time no longer matches), names no live holder: the profile is
    unowned, and the next writer that takes the profile's lock may take the
    epoch with it.
    """
    lock_path = _lock_path(db_path)
    if lock_path is None:
        return None
    record = _read_record(lock_path)
    if record is None:
        return None
    pid = _record_pid(record)
    if pid is None or not _pid_alive(pid):
        return None
    recorded = record.get('start_time')
    current = process_start_time(pid)
    if recorded is not None and current is not None and recorded != current:
        return None  # the pid was recycled: this record names no live holder
    return record


def describe_owner(record: dict) -> str:
    """The owner as one bounded clause: who holds the profile."""
    pid = _record_pid(record)
    kind = str(record.get('kind') or 'process')
    argv = record.get('argv')
    command = ''
    if isinstance(argv, list) and argv:
        command = ' ' + ' '.join(str(part)[:40] for part in argv[:2])
    return f'pid {pid} ({kind}{command})'


def owner_refusal(db_path) -> str | None:
    """Why this caller may not advance the profile's runtime epoch, or None when it may.

    The caller owns the profile when the profile's own lock record names this
    process.  A record naming another *live* process means somebody else holds
    the profile: advancing its epoch would fence that owner out of its own store,
    so the bump is refused and the refusal names the owner.

    No live holder means no owner: a fresh profile, a crashed owner's record, and
    an offline restore are all cases where the caller may take the epoch.
    """
    record = live_owner(db_path)
    if record is None:
        return None
    if _record_pid(record) == os.getpid():
        return None
    return (f'the profile is owned by {describe_owner(record)}; '
            'only its owner may advance the runtime epoch')
