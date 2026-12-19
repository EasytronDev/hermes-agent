"""The fleet quota wall, as the dispatcher sees it.

A provider's 429 is two different walls wearing the same coat:

* a **throttle** — a burst. A slower start rate passes it.
* a **closed plan balance** — the plan is out of credit. Nothing passes it
  until the owner recharges.

The second one is **fleet-wide**: every profile on the host shares the plan, so
the wall one card found is the wall every card would find. Without a shared
signal each card discovers the wall alone, every few minutes, and each
discovery costs a worker boot plus its provider calls — the fleet burns
against a wall it cannot pass, one card at a time.

This module is the dispatcher's side of that wall: it holds back the cards
whose provider's plan is closed instead of booting a worker against it. The
state itself lives in :mod:`hermes_cli.kanban_db_quota_wall` — one small JSON
file under the boards root, shared by every profile and every board.

The probe — why this is not a deadlock
--------------------------------------
A breaker with no probe never comes back on its own: the owner recharges and
the fleet stays parked forever. So while the wall is up the dispatcher still
lets **exactly one** card through every probe interval. That probe is the
fleet's single call against the wall:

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

Never raises into the dispatch path: a wall that cannot be read is treated as
"no wall" (fail open) — the breaker may delay the fleet, it may never wedge
it.
"""

from __future__ import annotations

from typing import Any, Optional

from hermes_cli.kanban_db_quota_wall import (
    consume_probe,
    profile_provider,
    read_walls,
    wall_decision,
)


def _record_skip(conn: Any, task_id: str, provider: str, *, dry_run: bool = False) -> None:
    """Write the per-card diagnostic, so ``show``/``tail`` name the wall.

    One event per card (not one per tick): the wall does not expire on its
    own, so a repeat would be one row per tick forever.
    """
    if conn is None or dry_run:
        return
    from hermes_cli import kanban_db as _kb
    with _kb.write_txn(conn):
        last = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1", (task_id,)).fetchone()
        if (last is None or last["kind"] != "skipped_quota_walled"
                or last["payload"] != _kb._json_or_null({"provider": provider})):
            _kb._append_event(conn, task_id, "skipped_quota_walled", {"provider": provider})


def _field(row: Any, name: str) -> Any:
    """A lane row's field, for both dict rows and ``sqlite3.Row`` rows."""
    try:
        return row[name]
    except (KeyError, IndexError, TypeError):
        return None


def filter_quota_walled(
    rows: list[Any], *, conn: Any = None, dry_run: bool = False,
) -> tuple[list[Any], list[tuple[str, str]]]:
    """Hold back the cards of a closed plan; keep the fleet's one probe.

    *rows* are lane rows (dicts carrying ``id`` and ``assignee``). Returns
    ``(rows_to_spawn, skipped)``, where ``skipped`` holds ``(task_id,
    provider)`` pairs.

    Fails OPEN: with no wall up — or a wall that cannot be read — every row is
    returned untouched. A breaker that cannot resolve a provider must never
    wedge the board.
    """
    walls = read_walls()
    if not walls:
        return list(rows), []
    kept: list[Any] = []
    skipped: list[tuple[str, str]] = []
    # One decision per provider per tick: the lane is read once, not per row.
    decisions: dict[str, tuple[bool, bool]] = {}
    for row in rows:
        task_id = _field(row, "id")
        provider = profile_provider(str(_field(row, "assignee") or ""))
        if not provider or provider not in walls:
            kept.append(row)
            continue
        if provider not in decisions:
            decisions[provider] = wall_decision(provider)
        blocked, is_probe = decisions[provider]
        if blocked:
            skipped.append((task_id, provider))
            _record_skip(conn, task_id, provider, dry_run=dry_run)
            continue
        if is_probe:
            # The fleet's one call against the wall. Claiming the slot moves
            # the next probe one interval away, so the rest of the lane stays
            # parked until then.
            decisions[provider] = (True, False)
            consume_probe(provider)
        kept.append(row)
    return kept, skipped


def provider_for_profile(profile: str) -> Optional[str]:
    """The provider a profile's model calls (``None`` when unresolvable)."""
    return profile_provider(profile)
