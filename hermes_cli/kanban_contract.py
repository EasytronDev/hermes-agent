"""The no-contract barrier: a card with nothing to execute never becomes a worker.

Incident class (measured 2026-11-10, board ``strategy-processor-sprint``):
a probe card was created with an empty ``body`` and an empty ``created_by``;
the script that created it died, leaving the card ``running`` with a dead
claim lock. 900 s later the TTL reclaim put it back in ``ready`` — and the very
next dispatcher tick CLAIMED it and SPAWNED a worker on it. Three workers of
the ``default`` profile (its whole 3/3 lane) burned on cards whose empty body
gave the worker nothing to execute. The kernel blocked those cards only AFTER
the worker slots were spent.

The fix is NOT "stop reclaiming" — the reclaim is what stops a card from
staying stuck forever when its worker dies. The fix is:

    reclaim, but do not DISPATCH a card with no contract.

This module holds the barrier, and it is deliberately NOT a dispatcher
internal: the same discriminator decides whether the CREATION path records
provenance and whether the MANUAL claim path (``hermes kanban claim``) may
turn a card into a worker. One discriminator, three call sites, one topic
module — so the guard cannot drift between them.
"""

from __future__ import annotations

import sqlite3
from typing import Any

# The provenance the public creation API records when the caller names no
# author. A card created through the API therefore ALWAYS carries provenance,
# even when it carries no body — so "no body" never silently means "no
# contract" for a card an operator or an agent asked for.
DEFAULT_CREATOR = "kanban-api"

# The provenance the legacy migration records on the rows that predate the
# ``created_by`` column: they were written before any provenance was kept, so
# their emptiness is an artefact of the schema, not a statement about the card.
LEGACY_CREATOR = "legacy"

# The markers that name NOBODY. They stand for "the author was not recorded",
# so the card-trust check must never read them as ownership: a card created
# through the API is not owned by a worker whose profile happens to share the
# marker's name (and it was not owned by anyone before the marker existed).
SYSTEM_PROVENANCE = frozenset({DEFAULT_CREATOR, LEGACY_CREATOR})


def _text(row: Any, name: str) -> str:
    """Read one text column from a ``sqlite3.Row`` OR a ``Task`` dataclass."""
    try:
        value = row[name]
    except (TypeError, KeyError, IndexError):
        value = getattr(row, name, None)
    return (value or "").strip()


def is_no_contract(row: Any) -> bool:
    """True when a card carries NO execution contract.

    A card's contract is its ``body`` (what the worker is asked to do) together
    with its ``created_by`` (who asked for it). When BOTH are empty there is
    nothing for a worker to execute: it gets no spec and no provenance, so the
    only thing a spawned worker can do is burn its slot and return an empty
    result — the kernel then blocks the card *after* the worker has already
    consumed the slot.

    The discriminator is deliberately the CONJUNCTION of both empties, not
    either one alone:

    * a card WITH a body is a contract even when nobody signed it (``body``
      is the contract; ``created_by`` only adds provenance);
    * a card with NO body but WITH provenance is a card somebody asked for
      whose body was never filled in — the 74 legacy no-body cards on the
      ``default`` board are all of this shape, and they must keep spawning.

    So only a card that is empty on BOTH axes is refused.

    The provenance axis only holds because the CREATION path records one: a
    card created through the public API without a body still carries
    ``DEFAULT_CREATOR``, so it is a card with a contract (a short one), not a
    probe. Without that, every card the API creates without a body would be
    permanently undispatchable — the discriminator would be describing the
    API's default, not the card.
    """
    return not _text(row, "body") and not _text(row, "created_by")


def event_payload(row: Any) -> dict:
    """Payload for the ``skipped_no_contract`` event — names what was empty."""
    return {
        "reason": "no_execution_contract",
        "body_empty": not _text(row, "body"),
        "created_by_empty": not _text(row, "created_by"),
    }


def reject_no_contract_claim(conn: sqlite3.Connection, task_id: str) -> bool:
    """Refuse a MANUAL claim of a card that carries no contract.

    The dispatcher-side barrier (:func:`refuse_no_contract_card`) fires before
    the claim, but the MANUAL claim path (``hermes kanban claim``) reaches
    ``claim_task`` directly — without it, a card the dispatcher refuses was
    still claimable by hand, and "never becomes a worker" was false.

    The refusal is recorded as a ``claim_rejected`` event, in the caller's
    transaction (the same event the undone-parent refusal writes), so the
    board shows WHY the card did not become a worker.

    Returns False for a card that does not exist: the caller's own "no such
    task" handling answers that case, and this guard must not mask it.
    """
    row = conn.execute(
        "SELECT body, created_by FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None or not is_no_contract(row):
        return False
    from hermes_cli import kanban_db as _kb

    _kb._append_event(
        conn, task_id, "claim_rejected", {"reason": "no_execution_contract"})
    return True


def record_skip_event_once(
    conn: sqlite3.Connection,
    task_id: str,
    kind: str,
    payload: dict,
    *,
    dry_run: bool,
) -> None:
    """Write a ``skipped_*`` event ONCE per card, not once per dispatcher tick.

    The condition behind these events never resolves on its own, so a repeat
    would only spam the board. The event is rewritten only when something else
    happened on the card since (an edit that filled the body, a reassign, a
    comment) — the payload then differs.
    """
    if dry_run:
        return
    from hermes_cli import kanban_db as _kb

    with _kb.write_txn(conn):
        last = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1", (task_id,)).fetchone()
        if (last is None or last["kind"] != kind
                or last["payload"] != _kb._json_or_null(payload)):
            _kb._append_event(conn, task_id, kind, payload)


def refuse_no_contract_card(
    conn: sqlite3.Connection,
    row: Any,
    result: Any,
    *,
    dry_run: bool,
) -> bool:
    """Refuse to dispatch a card that carries NO execution contract.

    A card with an empty ``body`` AND an empty ``created_by`` gives a worker
    nothing to execute: it burns a worker slot, returns an empty result, and
    the kernel blocks the card only AFTER the slot was spent. That is how three
    workers of the ``default`` profile (its whole 3/3 lane) were lost to probe
    cards on the live board.

    This barrier sits BEFORE the claim, so the card is left in ``ready`` with
    no claim lock: there is no lock to dangle and the reclaim machinery is
    untouched. A card WITH a contract whose worker dies is still reclaimed by
    ``release_stale_claims`` exactly as before — the reclaim is what stops a
    card from staying stuck forever, and this never disables it. The guard only
    refuses to DISPATCH a card that could not be executed.

    It lives in the dispatcher, not only at creation time, so it also covers
    cards written straight into the board by SQL.

    ``result`` is the dispatcher's ``DispatchResult``; the refusal is recorded
    in its ``skipped_no_contract`` bucket so telemetry can name the hold.

    Returns True when the card was refused (no spawn slot consumed).
    """
    if not is_no_contract(row):
        return False
    task_id = row["id"]
    result.skipped_no_contract.append(task_id)
    record_skip_event_once(
        conn, task_id, "skipped_no_contract", event_payload(row), dry_run=dry_run)
    return True
