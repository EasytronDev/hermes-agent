"""The fleet quota wall: one shared signal that a provider's PLAN is closed.

Why this exists
---------------
A provider's 429 is two different walls wearing the same coat:

* a **throttle** — a burst. A slower start rate passes it.
* a **closed plan balance** — the plan is out of credit. Nothing passes it
  until the owner recharges.

The second one is **fleet-wide**: every profile on the host shares the plan, so
the wall one card found is the wall every card would find. Without a shared
signal each card discovers the wall alone, every few minutes, and each
discovery costs a worker boot plus its provider calls — the fleet burns
against a wall it cannot pass, one card at a time.

This module is that shared signal. It is deliberately NOT a schema change and
NOT a per-card state: the state is one small JSON file under the boards root,
which every profile and every board on the host shares (the plan is shared; so
is the wall). Keyed by **provider**, so a wall on one provider never parks the
cards of another.

The probe — why this is not a deadlock
--------------------------------------
A breaker with no probe never comes back on its own: the owner recharges and
the fleet stays parked forever. So while the wall is up the dispatcher still
lets **exactly one** card through every ``probe_interval`` seconds. That probe
is the fleet's single call against the wall:

* the probe hits the wall again -> the worker re-opens it (the fleet stays
  parked, and the wall's clock is refreshed);
* the plan works again -> the wall is closed and the fleet resumes, with no
  intervention from the owner.

What this is NOT
----------------
Not a rate limiter and not a bigger cooldown. Lowering the global ceiling or
lengthening the cooldown only *delays* the queue; it does not stop the waste.
This stops the waste: the number of worker boots against the wall falls from
one per card per cooldown to one per probe interval.

Never raises into the dispatch path: a wall that cannot be read or written is
treated as "no wall" (fail open) — the breaker may delay the fleet, it may
never wedge it.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

WALL_STATE_FILENAME = "provider_quota_walls.json"

# How long a wall stands without being refreshed. The owner may recharge at any
# time; the probe is what notices, so the TTL is only a backstop for a fleet
# that never probes (a stale wall must not park the board forever).
DEFAULT_WALL_TTL_SECONDS = 1800.0

# How often the fleet is allowed ONE call against a closed wall.
DEFAULT_PROBE_INTERVAL_SECONDS = 300.0


@dataclass(frozen=True)
class QuotaWall:
    """One provider's closed plan balance, as the fleet sees it."""

    provider: str
    opened_at: float
    until: float
    probe_after: float
    hits: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "opened_at": self.opened_at,
            "until": self.until,
            "probe_after": self.probe_after,
            "hits": self.hits,
        }

    @classmethod
    def from_dict(cls, provider: str, data: Any) -> Optional["QuotaWall"]:
        """A wall from its stored form; None when the row is unusable."""
        if not isinstance(data, dict):
            return None
        try:
            return cls(
                provider=str(provider),
                opened_at=float(data["opened_at"]),
                until=float(data["until"]),
                probe_after=float(data["probe_after"]),
                hits=int(data.get("hits") or 1),
            )
        except (KeyError, TypeError, ValueError):
            return None


def _shared_boards_root() -> Path:
    """The boards root: shared by every profile AND every board on the host.

    Derived from the board DB path so the worker and the dispatcher agree
    without depending on ``HERMES_KANBAN_HOME`` (which is not exported to
    every worker). A named board's directory carries ``board.json`` and its
    parent is the root; the default board's DB sits directly in the root.
    """
    db = os.environ.get("HERMES_KANBAN_DB", "").strip()
    if db:
        board_dir = Path(db).expanduser().parent
        if (board_dir / "board.json").exists():
            return board_dir.parent
        return board_dir
    try:
        from hermes_cli.kanban_db import boards_root
        return boards_root()
    except Exception:
        return Path.home() / ".hermes" / "kanban" / "boards"


def wall_state_path() -> Path:
    """Where the fleet's wall state lives.

    ``HERMES_KANBAN_QUOTA_WALL_FILE`` overrides it (tests, and a host that
    wants the state somewhere else); otherwise it is the boards root, which
    every profile and board shares.
    """
    override = os.environ.get("HERMES_KANBAN_QUOTA_WALL_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    return _shared_boards_root() / WALL_STATE_FILENAME


def _write_state(state: dict[str, dict[str, Any]]) -> None:
    """Write the state file atomically (a torn read must not park the fleet)."""
    path = wall_state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        # Fail open: the wall is an optimisation of the fleet's spend, never a
        # reason to refuse work.
        pass


def read_walls() -> dict[str, QuotaWall]:
    """Every wall currently recorded; ``{}`` when the file is absent or torn."""
    try:
        raw = json.loads(wall_state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    walls: dict[str, QuotaWall] = {}
    for provider, data in raw.items():
        wall = QuotaWall.from_dict(str(provider), data)
        if wall is not None:
            walls[wall.provider] = wall
    return walls


def open_wall(
    provider: str,
    *,
    now: Optional[float] = None,
    ttl: float = DEFAULT_WALL_TTL_SECONDS,
    probe_interval: float = DEFAULT_PROBE_INTERVAL_SECONDS,
) -> Optional[QuotaWall]:
    """Record (or refresh) the wall for ``provider``.

    Refreshing keeps the first ``opened_at`` — the wall is one episode, and
    ``hits`` counts how many times the fleet has found it again. Returns the
    wall, or None when the provider name is empty.
    """
    name = (provider or "").strip()
    if not name:
        return None
    ts = time.time() if now is None else float(now)
    walls = read_walls()
    existing = walls.get(name)
    wall = QuotaWall(
        provider=name,
        opened_at=existing.opened_at if existing is not None else ts,
        until=ts + float(ttl),
        probe_after=ts + float(probe_interval),
        hits=(existing.hits + 1) if existing is not None else 1,
    )
    walls[name] = wall
    _write_state({p: w.to_dict() for p, w in walls.items()})
    return wall


def close_wall(provider: str) -> bool:
    """Lift the wall for ``provider`` (the plan works again). False when there
    was no wall to lift."""
    name = (provider or "").strip()
    walls = read_walls()
    if name not in walls:
        return False
    walls.pop(name)
    _write_state({p: w.to_dict() for p, w in walls.items()})
    return True


def wall_for(provider: str, *, now: Optional[float] = None) -> Optional[QuotaWall]:
    """The wall for ``provider``, if it is still up (an expired wall is no wall)."""
    name = (provider or "").strip()
    if not name:
        return None
    wall = read_walls().get(name)
    if wall is None:
        return None
    ts = time.time() if now is None else float(now)
    return wall if ts < wall.until else None


def wall_decision(provider: str, *, now: Optional[float] = None) -> tuple[bool, bool]:
    """``(blocked, is_probe)`` for a spawn that would use ``provider``.

    * ``blocked`` — the dispatcher must not spawn this card.
    * ``is_probe`` — the wall is up, but this spawn is the ONE probe allowed in
      the current interval: it may proceed, and must then call
      :func:`consume_probe` so the next card waits for the next interval.
    """
    wall = wall_for(provider, now=now)
    if wall is None:
        return False, False
    ts = time.time() if now is None else float(now)
    if ts >= wall.probe_after:
        return False, True
    return True, False


def consume_probe(
    provider: str,
    *,
    now: Optional[float] = None,
    probe_interval: float = DEFAULT_PROBE_INTERVAL_SECONDS,
) -> bool:
    """Claim the probe slot: the next probe is one interval away.

    False when there was no wall to probe (nothing to claim).
    """
    name = (provider or "").strip()
    walls = read_walls()
    wall = walls.get(name)
    if wall is None:
        return False
    ts = time.time() if now is None else float(now)
    walls[name] = QuotaWall(
        provider=wall.provider,
        opened_at=wall.opened_at,
        until=wall.until,
        probe_after=ts + float(probe_interval),
        hits=wall.hits,
    )
    _write_state({p: w.to_dict() for p, w in walls.items()})
    return True


def profile_provider(profile: str) -> Optional[str]:
    """The provider a profile's model calls, read from its ``config.yaml``.

    ``None`` when the profile or its config cannot be read. The caller then
    treats the card as un-walled: a breaker that cannot resolve a provider must
    fail OPEN — it may slow the fleet down, it may never wedge it.
    """
    name = (profile or "").strip()
    if not name:
        return None
    try:
        from hermes_cli.profiles import get_profile_dir
        config = Path(get_profile_dir(name)) / "config.yaml"
    except Exception:
        return None
    return _provider_from_config(config)


def note_worker_outcome(provider: str, result: Any) -> None:
    """Record what this worker's provider just did, for the fleet breaker.

    A closed plan balance -> open (or refresh) the wall: the plan is shared by
    every profile on the host, so the card that finds it records it for the
    whole fleet and the fleet stops spending against it.

    A turn that did not fail -> close the wall: the provider answered, so the
    plan works again. This is what lifts the breaker when the owner recharges
    — the board resumes dispatching with no intervention.

    Only a kanban worker writes the wall: a plain chat is not a fleet card and
    must not park the board.
    """
    try:
        from agent.kanban_turn_recovery import kanban_task_id
    except Exception:
        return
    try:
        if kanban_task_id() is None:
            return
    except Exception:
        return
    name = (provider or "").strip()
    if not name:
        return
    data = result if isinstance(result, dict) else {}
    if data.get("closed_balance"):
        open_wall(name)
        return
    failed = bool(data.get("failed") or data.get("partial") or data.get("completed") is False)
    if not failed:
        close_wall(name)


def _provider_from_config(config: Path) -> Optional[str]:
    """The ``provider:`` under the config's ``model:`` block.

    A line scan, not a YAML parse: the shape is fixed (the model block's
    two-space-indented ``provider`` key) and this must not fail on a config
    with a construct the YAML parser would choke on.
    """
    try:
        text = config.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    in_model = False
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            in_model = stripped == "model:"
            continue
        if in_model and indent == 2 and stripped.startswith("provider:"):
            value = stripped.split(":", 1)[1].strip().strip("'\"")
            return value or None
    return None
