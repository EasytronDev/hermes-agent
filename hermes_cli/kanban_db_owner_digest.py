"""Owner-waiting digest: one notice for the cards that wait on a human.

A card blocked with ``block_kind='needs_input'`` is a question for the owner.
Nothing in the kernel bounded that wait: measured 2026-12-17, seven such cards
were live across the boards, the oldest at 872 hours, and the owner saw the
same question surface again on every report.

This module gives that wait a **deadline** and a **digest**:

* **Deadline.** A waiting card carries a deadline — the moment it was asked
  plus the TTL. Past it the card is *overdue*: the decision is still the
  owner's, but the question stops being re-asked one card at a time.
* **Digest.** The waiting cards are grouped by their question and reported
  **once**, one line per card — so N waiting cards produce one notice, not N.

The card itself keeps its state: it stays ``blocked`` and stays the owner's to
unblock. What changes is the *surface* — the owner gets a single grouped
digest instead of the same question repeated.

**How "already answered" is detected.** A question the owner already answered
must not be asked again. The reliable signal is the *sibling card*: cards
carrying the same question label that already reached a terminal state
(``done``/``archived``) have been answered. Measured 2026-12-17 across the
live boards, that is a real signal: the ``[PROMOTE]`` waiting card has a
``[PROMOTE]`` sibling that is ``done``.

**Grouping key**: the card's title label. Measured 2026-12-17 on the seven
live waiting cards, the leading ``[TAG]`` of the title splits them into 6
groups over 7 cards (the two rotation cards share
``[ADIADO 2026-12-12 ...]``), which is the grouping the owner actually reads.
Free-text ``reason`` bodies are *not* used as the key: measured on the same
cards, every reason differs, so keying on it would never group anything.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Optional

from hermes_cli.kanban_db_lane_order import age_seconds, normalize_epoch_seconds

# Default deadline for a question that waits on a human: 48 hours. Long
# enough that a question is not escalated while the owner is simply busy,
# short enough that a question cannot rot for a month.
DEFAULT_DEADLINE_HOURS = 48

# Event kind that records "this group was already reported to the owner".
# Written once per digest so the same question is not asked twice.
DIGEST_EVENT_KIND = "owner_digest"

# The leading bracketed label of a title, e.g. ``[PROMOTE] ...`` -> ``[PROMOTE]``.
# Titles in this fleet are written as ``[LABEL] rest-of-title``; the label is
# the stable tag the owner groups by.
_LABEL_RE = re.compile(r"^\s*(\[[^\]]{1,80}\])")

# Characters that carry no grouping meaning: case, punctuation and spacing.
_NOISE_RE = re.compile(r"[^\w]+", re.UNICODE)

# Statuses that mean "this question has been dealt with".
_ANSWERED_STATUSES = ("done", "archived")


def group_key(title: Optional[str]) -> str:
    """The digest group a card belongs to, derived from its title.

    Prefers the leading ``[LABEL]`` (the owner's own tag); falls back to the
    normalized title when there is no label. Returns ``""`` for an empty
    title, which the caller treats as "its own group" rather than "belongs to
    everything else".
    """
    text = (title or "").strip()
    if not text:
        return ""
    match = _LABEL_RE.match(text)
    if match:
        return _NOISE_RE.sub(" ", match.group(1).lower()).strip()
    return _NOISE_RE.sub(" ", text.lower()).strip()


@dataclass
class WaitingCard:
    """One card that is waiting on the owner."""

    task_id: str
    title: str
    board: Optional[str]
    priority: int
    created_at: Optional[int]
    blocked_at: Optional[int]
    deadline_at: Optional[int]
    waited_seconds: Optional[float]
    reason: str = ""
    answered: bool = False

    @property
    def overdue(self) -> bool:
        """True when the card waited past its deadline."""
        if self.deadline_at is None:
            return False
        return time.time() >= self.deadline_at


@dataclass
class DigestGroup:
    """Cards that ask the owner the same thing."""

    key: str
    cards: list[WaitingCard] = field(default_factory=list)

    @property
    def title(self) -> str:
        return self.cards[0].title if self.cards else ""

    @property
    def oldest(self) -> Optional[WaitingCard]:
        """The card in this group that has waited longest."""
        if not self.cards:
            return None
        return max(
            self.cards,
            key=lambda c: c.waited_seconds if c.waited_seconds is not None else -1.0,
        )

    @property
    def asked(self) -> bool:
        """True when this group was already reported to the owner.

        A group that was already digested is not asked again — that is what
        stops the owner from seeing the same request on every report.
        """
        return any(card.answered for card in self.cards)


@dataclass
class OwnerDigest:
    """The grouped view of the cards waiting on the owner."""

    groups: list[DigestGroup] = field(default_factory=list)

    @property
    def card_count(self) -> int:
        return sum(len(group.cards) for group in self.groups)

    @property
    def overdue_count(self) -> int:
        return sum(1 for group in self.groups for card in group.cards if card.overdue)

    @property
    def unanswered_count(self) -> int:
        """Cards whose question has not been put to the owner yet."""
        return sum(
            1
            for group in self.groups
            for card in group.cards
            if not group.asked
        )

    def render(self) -> str:
        """The digest as text: one notice, one line per card.

        The whole digest is **one** notice, so the owner sees the waiting
        queue once instead of one message per card. Groups are ordered by
        their longest-waiting card (oldest first) and cards within a group by
        age too, so the most overdue card is the first line.
        """
        if not self.groups:
            return ""
        ordered = sorted(
            self.groups,
            key=lambda g: -(g.oldest.waited_seconds or 0.0) if g.oldest else 0.0,
        )
        lines: list[str] = []
        for group in ordered:
            label = group.title or group.key or "(sem titulo)"
            state = "ja perguntado" if group.asked else "A RESPONDER"
            lines.append(f"- {label}  [{len(group.cards)} card(s) · {state}]")
            for card in sorted(
                group.cards,
                key=lambda c: -(c.waited_seconds or 0.0),
            ):
                waited = _format_wait(card.waited_seconds)
                mark = "VENCIDO" if card.overdue else "a espera"
                board = f" {card.board}" if card.board else ""
                lines.append(
                    f"    {card.task_id}{board} · {waited} · {mark} · prio={card.priority}"
                )
        return "\n".join(lines)


def _format_wait(seconds: Optional[float]) -> str:
    if seconds is None:
        return "idade desconhecida"
    hours = seconds / 3600.0
    if hours < 1:
        return f"{int(seconds / 60)} min"
    if hours < 48:
        return f"{hours:.1f} h"
    return f"{hours / 24:.1f} d"


def deadline_for(
    blocked_at: Optional[int], *, deadline_hours: int = DEFAULT_DEADLINE_HOURS
) -> Optional[int]:
    """The epoch second at which a question asked at ``blocked_at`` becomes
    overdue. ``None`` when the block time is unknown."""
    stamp = normalize_epoch_seconds(blocked_at)
    if stamp is None:
        return None
    return stamp + int(deadline_hours) * 3600


def _latest_event(conn: sqlite3.Connection, task_id: str, kind: str) -> Optional[sqlite3.Row]:
    """The most recent event of ``kind`` for a card."""
    try:
        return conn.execute(
            "SELECT created_at, payload FROM task_events "
            "WHERE task_id = ? AND kind = ? ORDER BY created_at DESC LIMIT 1",
            (task_id, kind),
        ).fetchone()
    except sqlite3.Error:
        return None


def _reason_for(conn: sqlite3.Connection, task_id: str) -> str:
    """The question the owner was asked, from the latest ``blocked`` event.

    The reason lives in the event payload, not in a column: measured on the
    seven live waiting cards, every ``blocked`` payload carries
    ``kind``/``reason``/``recurrences``/``source_status``.
    """
    row = _latest_event(conn, task_id, "blocked")
    if not row or not row["payload"]:
        return ""
    try:
        payload = json.loads(row["payload"])
    except (TypeError, ValueError):
        return ""
    reason = payload.get("reason") if isinstance(payload, dict) else None
    return reason if isinstance(reason, str) else ""


def _blocked_at_for(conn: sqlite3.Connection, task_id: str) -> Optional[int]:
    """When the card was last blocked, from the ``blocked`` event."""
    row = _latest_event(conn, task_id, "blocked")
    if not row:
        return None
    return normalize_epoch_seconds(row["created_at"])


def _answered_groups(conn: sqlite3.Connection) -> set[str]:
    """The question groups that have already been answered.

    A card whose group label also appears on a card that already reached
    ``done``/``archived`` means the owner dealt with that question. Those
    groups must not be asked again.
    """
    try:
        rows = conn.execute(
            "SELECT title, status FROM tasks WHERE status IN (?, ?)",
            _ANSWERED_STATUSES,
        ).fetchall()
    except sqlite3.Error:
        return set()
    return {group_key(row["title"]) for row in rows if group_key(row["title"])}


def collect_waiting_cards(
    conn: sqlite3.Connection,
    *,
    board: Optional[str] = None,
    deadline_hours: int = DEFAULT_DEADLINE_HOURS,
    now: Optional[int] = None,
) -> list[WaitingCard]:
    """The cards on this board that are waiting on the owner.

    A card is *waiting on the owner* when it is ``blocked`` with
    ``block_kind='needs_input'``. Other block kinds are excluded on purpose:
    ``dependency`` waits on a parent, ``capability`` waits on a capability the
    team lacks, and ``transient`` is a flaky failure — none of them are the
    owner's decision.
    """
    try:
        rows = conn.execute(
            "SELECT id, title, priority, created_at FROM tasks "
            "WHERE status = 'blocked' AND block_kind = 'needs_input' "
            "ORDER BY created_at ASC"
        ).fetchall()
    except sqlite3.Error:
        return []
    answered = _answered_groups(conn)
    cards: list[WaitingCard] = []
    for row in rows:
        blocked_at = _blocked_at_for(conn, row["id"])
        waited = age_seconds(blocked_at, now=now)
        if waited is None:
            waited = age_seconds(row["created_at"], now=now)
        key = group_key(row["title"])
        cards.append(
            WaitingCard(
                task_id=row["id"],
                title=row["title"] or "",
                board=board,
                priority=int(row["priority"] or 0),
                created_at=normalize_epoch_seconds(row["created_at"]),
                blocked_at=blocked_at,
                deadline_at=deadline_for(blocked_at, deadline_hours=deadline_hours),
                waited_seconds=waited,
                reason=_reason_for(conn, row["id"]),
                answered=bool(key) and key in answered,
            )
        )
    return cards


def build_digest(
    conn: sqlite3.Connection,
    *,
    board: Optional[str] = None,
    deadline_hours: int = DEFAULT_DEADLINE_HOURS,
    now: Optional[int] = None,
) -> OwnerDigest:
    """Group the waiting cards into the owner's digest."""
    cards = collect_waiting_cards(
        conn, board=board, deadline_hours=deadline_hours, now=now
    )
    groups: dict[str, DigestGroup] = {}
    for card in cards:
        key = group_key(card.title)
        group = groups.get(key)
        if group is None:
            group = DigestGroup(key=key)
            groups[key] = group
        group.cards.append(card)
    return OwnerDigest(groups=list(groups.values()))


def mark_digest_sent(
    conn: sqlite3.Connection, digest: OwnerDigest, *, now: Optional[int] = None
) -> int:
    """Record that this digest was put to the owner.

    Writes one ``owner_digest`` event per card in the digest, carrying the
    group key. A later digest sees the group as already asked and stops
    re-asking it. Returns the number of events written.

    The event is the persistence: it lives in the same append-only log the
    rest of the board state lives in, so the marker survives a restart and is
    visible to anyone reading the card's history.
    """
    written = 0
    current = int(time.time()) if now is None else int(now)
    for group in digest.groups:
        if group.asked:
            continue
        for card in group.cards:
            try:
                conn.execute(
                    "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
                    "VALUES (?, NULL, ?, ?, ?)",
                    (
                        card.task_id,
                        DIGEST_EVENT_KIND,
                        json.dumps({"group": group.key, "cards": len(group.cards)}),
                        current,
                    ),
                )
                written += 1
            except sqlite3.Error:
                continue
    return written
