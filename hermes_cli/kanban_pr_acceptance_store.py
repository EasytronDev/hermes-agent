"""Persist acceptance with the same ownership snapshot as the terminal write."""
from __future__ import annotations

import json

from hermes_cli.kanban_db_connect import write_txn
from hermes_cli.kanban_pr_acceptance import _PR, collect_acceptance, unverified_receipt


def _snapshot(conn, task_id):
    row = conn.execute("SELECT current_run_id, status, completion_contract FROM tasks WHERE id=?", (task_id,)).fetchone()
    return tuple(row) if row else None


def prepare_acceptance(conn, task_id, expected_run_id, metadata):
    snapshot = _snapshot(conn, task_id)
    if snapshot is None:
        return False
    run_id, status, contract = snapshot
    if not contract or contract == "local-only":
        return None
    if status not in {"running", "ready", "blocked", "review"} or (expected_run_id is not None and run_id != expected_run_id):
        return False
    published_pr = metadata.get("published_pr") if isinstance(metadata, dict) else None
    match = _PR.fullmatch(published_pr) if isinstance(published_pr, str) else None
    # Publication binds once. Retrying cannot replace the task's PR with a green sibling.
    if match and contract == match[1]:
        with write_txn(conn):
            if _snapshot(conn, task_id) != snapshot:
                return False
            conn.execute("UPDATE tasks SET completion_contract=? WHERE id=?", (published_pr, task_id))
        snapshot = (run_id, status, published_pr)
        contract = published_pr
    # The assignee profile's gh login owns the repo: acceptance must not run as
    # the ambient login of whichever process completes the card (#122689).
    assignee = conn.execute("SELECT assignee FROM tasks WHERE id=?", (task_id,)).fetchone()["assignee"]
    return snapshot, collect_acceptance(contract, published_pr, assignee=assignee)


def record_acceptance(conn, task_id, acceptance):
    """Called under complete_task's write_txn, before its terminal UPDATE."""
    from hermes_cli.kanban_db import _append_event
    snapshot, receipt = acceptance
    if _snapshot(conn, task_id) != snapshot:
        return False
    _append_event(conn, task_id, "pr_acceptance", receipt, run_id=snapshot[0])
    if not receipt["ok"]:
        detail = f"PR acceptance {receipt['classification']}: {receipt.get('detail', '')} {receipt['recovery']}"
        conn.execute("UPDATE tasks SET last_failure_error=? WHERE id=?", (detail, task_id))
    return receipt["ok"]


def _last_receipt(conn, task_id):
    """The card's most recent acceptance receipt, if it carries one."""
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance' ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    if row is None or not row["payload"]:
        return None
    try:
        payload = json.loads(row["payload"])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def prepare_close_acceptance(conn, task_id):
    """Prepare the acceptance verdict for a CLOSE path (archive, swarm root).

    The completion path's order is kept: the network read happens here, outside
    the caller's write txn, and the receipt is written inside it.

    Returns ``(receipt, acceptance)``:

    - ``(None, None)`` — no gate applies: the card has no contract, declares a
      local-only one, or does not exist.
    - ``(receipt, acceptance)`` — the receipt decides the close. ``acceptance``
      is the ``(snapshot, receipt)`` pair to persist under the caller's write
      txn, or None when the receipt was already recorded by the completion
      path that closed the card.

    A card that already carries a receipt is judged by that receipt: the
    completion path read its contract when it closed the card, and re-reading it
    here would re-litigate a verdict that was already reached (a PR that went
    red after a verified completion must not strand the card). A card that was
    never gated runs the gate now.
    """
    snapshot = _snapshot(conn, task_id)
    if snapshot is None:
        return None, None
    _run_id, _status, contract = snapshot
    if not contract or contract == "local-only":
        return None, None
    recorded = _last_receipt(conn, task_id)
    if recorded is not None:
        return recorded, None
    acceptance = prepare_acceptance(conn, task_id, None, {})
    if acceptance is False:
        # The card is closed and was never gated: nobody ever read its contract,
        # so nobody verified it. A contract that cannot be satisfied is a defect
        # of the card, not of the environment.
        return unverified_receipt(), None
    if acceptance is None:
        return None, None
    return acceptance[1], acceptance


def record_close_acceptance(conn, task_id, receipt, acceptance):
    """Persist a close path's receipt under the caller's write txn.

    Returns the receipt, or None when the card changed since it was prepared —
    the close must abort rather than act on a stale verdict.
    """
    if acceptance is not None:
        snapshot = acceptance[0]
        if _snapshot(conn, task_id) != snapshot:
            return None
        from hermes_cli.kanban_db import _append_event
        _append_event(conn, task_id, "pr_acceptance", receipt, run_id=snapshot[0])
    if not receipt["ok"]:
        detail = f"PR acceptance {receipt['classification']}: {receipt.get('detail', '')} {receipt['recovery']}"
        conn.execute("UPDATE tasks SET last_failure_error=? WHERE id=?", (detail, task_id))
    return receipt
