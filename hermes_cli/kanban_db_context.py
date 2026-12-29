"""Worker-context rendering for ``build_worker_context``: the capped markdown sections a spawned
worker reads about its task (header, attachments, prior attempts, parent handoffs, role
history, comments).

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound via
``_kb`` so monkeypatching ``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Attachment, Comment, Task

# build_worker_context() caps, sized for a ~100k-char prompt with headroom.
_CTX_MAX_PRIOR_ATTEMPTS = 10      # most recent N prior runs shown in full
_CTX_MAX_COMMENTS       = 30      # most recent N comments shown in full
_CTX_MAX_FIELD_BYTES    = 4 * 1024   # per summary/error/metadata/result
_CTX_MAX_BODY_BYTES     = 8 * 1024   # per task.body (opening post)
_CTX_MAX_COMMENT_BYTES  = 2 * 1024   # per comment


def _relative_age(ts: Optional[int], now: Optional[int] = None) -> str:
    """``just now`` / ``18h ago`` / ``3d ago``; "" for a missing/invalid ts. An LLM
    reads a bare absolute timestamp as current fact — the relative age is what
    prompts a worker to re-verify stale sibling work."""
    try:
        ts = int(ts)
    except (TypeError, ValueError):
        return ""
    if now is None:
        now = int(time.time())
    delta = now - ts
    if delta < 60:  # includes negative = clock skew across machines; never claim "in the future"
        return "just now"
    if delta < 3600:
        return f"{delta // 60}m ago"
    if delta < 86400:
        return f"{delta // 3600}h ago"
    return f"{delta // 86400}d ago"


def _ctx_cap(s: Optional[str], limit: int = _CTX_MAX_FIELD_BYTES) -> str:
    """Truncate to ``limit`` chars with a visible ellipsis."""
    if not s:
        return ""
    s = s.strip()
    if len(s) <= limit:
        return s
    return s[:limit] + f"… [truncated, {len(s) - limit} chars omitted]"


def _ctx_stamp(ts: int, now: int) -> str:
    """``YYYY-MM-DD HH:MM`` plus a relative age when one is available."""
    disp = time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))
    age = _relative_age(ts, now)
    return f"{disp}, {age}" if age else disp


def _ctx_metadata_line(metadata: Any) -> Optional[str]:
    if not metadata:
        return None
    try:
        return f"_metadata_: `{_ctx_cap(json.dumps(metadata, ensure_ascii=False, sort_keys=True))}`"
    except Exception:
        return None


def _ctx_tail(items: list, cap: int, noun: str) -> tuple[list, Optional[str]]:
    """Keep the newest ``cap`` items; describe the omitted head, if any."""
    omitted = max(0, len(items) - cap)
    if not omitted:
        return items, None
    return items[-cap:], (
        f"_({omitted} earlier {noun}{'s' if omitted != 1 else ''} "
        f"omitted; showing most recent {cap})_"
    )


def _ctx_header(lines: list[str], task: Task) -> None:
    lines.append(f"# Kanban task {task.id}: {task.title}")
    lines.append("")
    lines.append(f"Assignee: {task.assignee or '(unassigned)'}")
    lines.append(f"Status:   {task.status}")
    if task.tenant:
        lines.append(f"Tenant:   {task.tenant}")
    lines.append(f"Workspace: {task.workspace_kind} @ {task.workspace_path or '(unresolved)'}")
    if task.max_runtime_seconds is not None:
        terminal_timeout = _kb._worker_terminal_timeout_env(
            task.max_runtime_seconds, os.environ.get("TERMINAL_TIMEOUT"),
        )
        effective_terminal_timeout = terminal_timeout or os.environ.get("TERMINAL_TIMEOUT")
        lines.append(f"Max runtime: {task.max_runtime_seconds}s")
        if effective_terminal_timeout:
            lines.append(f"Terminal timeout: {effective_terminal_timeout}s")
    if task.branch_name:
        lines.append(f"Branch:   {task.branch_name}")
    lines.append("")
    if task.body and task.body.strip():
        lines.append("## Body")
        lines.append(_ctx_cap(task.body, _CTX_MAX_BODY_BYTES))
        lines.append("")
    lines.append("## Rules")
    lines.append(
        "This card is headless: the owner does not read it, so a question asked in prose "
        "is never answered."
    )
    lines.append(
        "- End every turn with a terminal board call: `kanban_complete`, `kanban_request_review`, "
        "`kanban_request_changes`, `kanban_schedule` or `kanban_block`. A plain-text reply is NOT a "
        "terminal state — ending without one is booked as a protocol violation and the run is lost."
    )
    lines.append(
        "- **A guardrail that blocks your turn (e.g. `idempotent_no_progress_block`) means CLOSE the "
        "card, never ask for `continue`.** Use the result you already have (the guardrail says it is "
        "enough) and call `kanban_complete` with what was delivered; if the scope did not fit, complete "
        "with the part that landed and leave the rest in a `kanban_comment`. "
        "`kanban_block` is only for a decision the owner must make. Never ask the owner how to proceed "
        "and never wait for a `continue`."
    )
    lines.append("")


def _ctx_attachments(lines: list[str], attachments: list[Attachment]) -> None:
    """Absolute on-disk paths so the worker's file tools read them directly
    (remote terminal backends need the attachments dir mounted)."""
    if not attachments:
        return
    lines.append("## Attachments")
    lines.append(
        "Files attached to this task. Read them with the file/terminal "
        "tools at the absolute paths below:"
    )
    for att in attachments:
        size_kb = max(1, (att.size + 1023) // 1024) if att.size else 0
        size_str = f", {size_kb} KB" if size_kb else ""
        ctype = f", {att.content_type}" if att.content_type else ""
        lines.append(f"- `{att.filename}`{ctype}{size_str} → `{att.stored_path}`")
    lines.append("")


def _ctx_is_informative(run) -> bool:
    """Does this closed run carry anything the next worker can use?

    INFORMATIVE means a non-empty ``summary`` OR a ``metadata.worker_output``.
    Those are the only two fields a run leaves behind for its successor: the
    dispatcher writes ``worker_output`` when it reaps a dead worker
    (``kanban_db_dispatch._classify_dead_worker``) and the summary is written on
    close (``kanban_db.record_handoff``). A ``rate_limited`` run's ``error`` is
    the same pid and the same exit code repeated — it is noise, not content.

    ``run.metadata`` is already a decoded dict (``Run.from_row``), so a plain
    ``.get`` is the normal path; the str branch covers a raw JSON string.
    """
    if (run.summary or "").strip():
        return True
    md = run.metadata
    if isinstance(md, str):
        try:
            md = json.loads(md)
        except ValueError:
            # A malformed metadata string is not content: it carries no
            # worker_output, so the run is not informative.
            md = {}
    if not isinstance(md, dict):
        return False
    return bool(md.get("worker_output"))


def _ctx_empty_note(empty: list, now: int) -> str:
    """One line for the runs that carried nothing.

    Those runs are the quota wall: the same pid and the same exit code,
    repeated. They used to fill the whole window and push every earlier piece
    of real work out of the next worker's reach; now they take no slot and are
    summarised here with their count and the interval they span.
    """
    n = len(empty)
    first_ts = _ctx_stamp(empty[0].started_at, now)
    last_ts = _ctx_stamp(empty[-1].started_at, now)
    span = f"between {first_ts} and {last_ts}"
    if n == 1:
        return f"_ctx_note_: 1 previous attempt with no result (quota wall) {span}_"
    return (
        f"_ctx_note_: {n} previous attempts with no result (quota wall) {span}_"
    )


def _ctx_prior_attempts(lines: list[str], conn: sqlite3.Connection, task_id: str, now: int) -> None:
    """Closed runs on this task (the active run is this worker).

    The window is filled by CONTENT, not by recency: the newest
    ``_CTX_MAX_PRIOR_ATTEMPTS`` INFORMATIVE runs are shown in full, and the runs
    that carry nothing are aggregated into a single marker line instead of
    taking slots. A card whose last ten attempts were all quota walls used to
    hide every earlier piece of real work from the next worker; now the worker
    sees the work and one line saying how many empty attempts preceded it.
    """
    all_prior = [r for r in _kb.list_runs(conn, task_id) if r.ended_at is not None]
    informative = [r for r in all_prior if _ctx_is_informative(r)]
    empty = [r for r in all_prior if not _ctx_is_informative(r)]
    shown = informative[-_CTX_MAX_PRIOR_ATTEMPTS:]
    if not shown and not empty:
        return
    lines.append("## Prior attempts on this task")
    if empty:
        lines.append(_ctx_empty_note(empty, now))
    omitted_note = None
    if len(informative) > len(shown):
        omitted_note = (
            f"_({len(informative) - len(shown)} earlier informative attempts omitted; "
            f"showing the most recent {len(shown)})_"
        )
    if omitted_note:
        lines.append(omitted_note)
    # Each attempt keeps its TRUE index in the full history, so the worker can
    # still correlate this block with the board's own attempt list
    # (``### Attempt N``) even though the empty runs no longer take slots.
    shown_ids = {r.id for r in shown}
    indexed = [(idx, r) for idx, r in enumerate(all_prior, start=1) if r.id in shown_ids]
    for attempt_no, run in indexed:
        profile = run.profile or "(unknown)"
        outcome = run.outcome or run.status
        lines.append(
            f"### Attempt {attempt_no} — {outcome} ({profile}, {_ctx_stamp(run.started_at, now)})"
        )
        if run.summary and run.summary.strip():
            lines.append(_ctx_cap(run.summary))
        if run.error and run.error.strip():
            lines.append(f"_error_: {_ctx_cap(run.error)}")
        meta_line = _ctx_metadata_line(run.metadata)
        if meta_line:
            lines.append(meta_line)
        lines.append("")


def _ctx_parent_results(lines: list[str], conn: sqlite3.Connection, task_id: str, now: int) -> None:
    """Done-parent handoffs: newest ``completed`` run's summary+metadata,
    falling back to ``task.result`` for pre-runs-table data. Stamped with a
    relative age so the worker re-verifies stale upstream results."""
    parent_rows = conn.execute(
        "SELECT parent_id FROM task_links WHERE child_id = ? ORDER BY parent_id", (task_id,),
    ).fetchall()
    wrote_header = False
    for pid in (r["parent_id"] for r in parent_rows):
        pt = _kb.get_task(conn, pid)
        if not pt or pt.status != "done":
            continue
        runs = [r for r in _kb.list_runs(conn, pid) if r.outcome == "completed"]
        runs.sort(key=lambda r: r.started_at, reverse=True)
        run = runs[0] if runs else None
        if not wrote_header:
            lines.append("## Parent task results")
            lines.append(
                "_Handoffs from upstream tasks, captured when each parent "
                "completed (see age below). These are point-in-time "
                "snapshots, not live state — if a result drives your "
                "current work and it's not recent, re-verify against the "
                "source before acting on it as current._"
            )
            wrote_header = True
        done_ts = run.ended_at if run is not None and run.ended_at else (pt.completed_at or None)
        age = _relative_age(done_ts, now)
        lines.append(f"### {pid}" + (f" (completed {age})" if age else ""))
        if run is not None and run.summary and run.summary.strip():
            lines.append(_ctx_cap(run.summary))
        elif pt.result:
            lines.append(_ctx_cap(pt.result))
        else:
            lines.append("(no result recorded)")
        meta_line = _ctx_metadata_line(run.metadata) if run is not None else None
        if meta_line:
            lines.append(meta_line)
        lines.append("")


def _ctx_role_history(lines: list[str], conn: sqlite3.Connection, task: Task, now: int) -> None:
    """The assignee's 5 most recent completed runs on OTHER tasks — implicit
    role continuity without wiring anything into SOUL.md / MEMORY.md."""
    if not task.assignee:
        return
    role_rows = conn.execute(
        "SELECT t.id, t.title, r.summary, r.ended_at "
        "FROM task_runs r JOIN tasks t ON r.task_id = t.id "
        "WHERE r.profile = ? AND r.task_id != ? "
        "  AND r.outcome = 'completed' "
        "ORDER BY r.ended_at DESC LIMIT 5", (task.assignee, task.id),
    ).fetchall()
    if not role_rows:
        return
    lines.append(f"## Recent work by @{task.assignee}")
    for row in role_rows:
        first = _kb._first_line(row["summary"], 200) or "(no summary)"
        lines.append(
            f"- {row['id']} — {row['title']} ({_ctx_stamp(_kb._to_epoch(row['ended_at']) or 0, now)}): {first}"
        )
    lines.append("")


def _ctx_comments(lines: list[str], comments: list[Comment], now: int) -> None:
    """Newest ``_CTX_MAX_COMMENTS`` comments. The explicit "comment from
    worker" framing stops an operator-controlled HERMES_PROFILE like
    "hermes-system" being read as a system directive above an
    attacker-influenceable body (defense-in-depth)."""
    shown, omitted_note = _ctx_tail(comments, _CTX_MAX_COMMENTS, "comment")
    if not shown:
        return
    lines.append("## Comment thread")
    if omitted_note:
        lines.append(omitted_note)
    for c in shown:
        # Render author with explicit "comment from worker" framing so operator-controlled HERMES_PROFILE
        # values like "hermes-system" or "operator" can't be misread by the next worker as a system
        # directive above the (attacker-influenceable) comment body. Defense-in-depth — the LLM-controlled
        # author-forgery surface was already closed in #22435. See #22452.
        safe_author = (c.author or "").replace("`", "")
        lines.append(f"comment from worker `{safe_author}` at {_ctx_stamp(c.created_at, now)}:")
        lines.append(_ctx_cap(c.body, _CTX_MAX_COMMENT_BYTES))
        lines.append("")


def build_worker_context(conn: sqlite3.Connection, task_id: str) -> str:
    """Everything a worker should read about its task: header, body,
    attachments, prior attempts, done-parent handoffs, the assignee's recent
    work, comments. Lists are tail-capped and fields char-capped
    (``_CTX_MAX_*``) so the prompt stays bounded on pathological boards.

    Moved here from ``hermes_cli.kanban_db`` (the facade keeps the public entry
    point): the rendering and its caps are this module's, so the whole
    rendering lives with them."""
    task = _kb.get_task(conn, task_id)
    if not task:
        raise ValueError(f"unknown task {task_id}")
    # One clock reading so every relative age in this rendering agrees.
    now = int(time.time())
    lines: list[str] = []
    _ctx_header(lines, task)
    _ctx_attachments(lines, _kb.list_attachments(conn, task_id))
    _ctx_prior_attempts(lines, conn, task_id, now)
    _ctx_parent_results(lines, conn, task_id, now)
    _ctx_role_history(lines, conn, task, now)
    _ctx_comments(lines, _kb.list_comments(conn, task_id), now)
    return "\n".join(lines).rstrip() + "\n"


# Origin-resident helpers are reached late-bound via ``_kb`` (import-cycle
# breaking) so monkeypatching ``kanban_db.<name>`` keeps working.
from hermes_cli import kanban_db as _kb
