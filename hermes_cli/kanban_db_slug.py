"""Board-slug near-miss guard — the creation-time half of the typo defence.

A board slug is the board's identity: it is the directory name under
``<root>/kanban/boards/<slug>/`` and the prefix of every per-board path
(``kanban.db``, ``workspaces/``, ``attachments/``).  The runtime validates the
slug's *syntax* (``_BOARD_SLUG_RE`` in :mod:`hermes_cli.kanban_db`), but a
syntactically perfect slug can still be a typo of a board that already
exists — ``orthestrator-workflow`` beside ``orchestrator-workflow``.  Such a
board is a live directory with its own ``kanban.db``, so every sweep that
globs ``<boards_root>/*/kanban.db`` reads it like any other board; when that
board's DB was never initialised the sweep dies on ``no such table: tasks``
instead of on the one bad board.

This module owns the *near-miss* half of the rule: which existing board a new
slug is suspiciously close to.  It is deliberately separate from the syntax
rule — syntax says "this string is a legal slug", nearness says "this string
is probably a misspelling of a board you already have".

The thresholds are measured, not guessed.  Against the real board set on the
host, the legitimate near-miss pairs top out at a ratio of 0.759 while the
real typos sit at 0.917 and above, so the runtime's own ``difflib`` idiom
(``get_close_matches``, as used by ``config.py`` / ``_parser.py`` /
``auth_commands.py``) with a cutoff of 0.8 separates them cleanly: 11 of 11
measured typos flagged, 0 of 452 legitimate pairs flagged.

Three conditions must hold for a pair to be a near-miss:

* **Close.** The ``difflib`` ratio is at least 0.8.
* **Long enough.** The *existing* board's name is at least 7 characters.  On
  a short name one character is a large fraction of the whole, so genuinely
  distinct boards collide (``proj-a`` / ``proj-b``, ``alpha`` / ``beta``);
  the floor is what keeps those pairs out.  The floor sits on the existing
  board because that is the name being misread.
* **Not a legitimate extension.** Two structural exclusions cover the ways a
  board name legitimately extends another one — a prefix-extension
  (``setups`` beside ``setup``) and a difference confined to a trailing
  version token (``frontend-v3`` beside ``frontend-v2``, and the
  ``<slug>-N`` counters the runtime itself mints).

Rejection is the caller's decision, not this module's: :func:`near_miss_board`
reports, it never deletes and never mutates.  The caller decides whether a
near-miss is a hard error or a warning.
"""

from __future__ import annotations

import difflib
from typing import Iterable
from typing import Optional

# The runtime's own near-miss idiom is ``difflib.get_close_matches``; this
# cutoff is the measured band between the host's legitimate board pairs
# (<= 0.759) and its real typos (>= 0.917).
_NEAR_MISS_CUTOFF = 0.8

# A one-character difference only carries signal on a name long enough for
# that character to be a small fraction of it.
_MIN_EXISTING_LEN = 7


def _version_token(slug: str) -> str:
    """The trailing version-ish token of a slug (``v2``, ``2``), or ``""``.

    Both spellings count: ``frontend-v2``/``frontend-v3`` and the
    ``<slug>-2``/``<slug>-3`` counters the runtime itself mints (see
    ``kanban_transfer._available_slug``).
    """
    tokens = slug.split("-")
    last = tokens[-1] if tokens else ""
    if len(last) > 1 and last[0] in "vV" and last[1:].isdigit():
        return last
    if last.isdigit():
        return last
    return ""


def _is_legitimate_extension(new_slug: str, existing: str) -> bool:
    """True when the pair is a legitimate new board rather than a typo.

    Two shapes count: a prefix-extension (``setups`` beside ``setup``) and a
    difference confined to a trailing version token (``frontend-v3`` beside
    ``frontend-v2``).  Both are ways of naming a *new* board next to an
    existing one, and both must stay out of the warning.
    """
    if new_slug == existing:
        return True
    if new_slug.startswith(existing) or existing.startswith(new_slug):
        return True
    new_version = _version_token(new_slug)
    old_version = _version_token(existing)
    if new_version and old_version and new_version != old_version:
        stem_new = new_slug[: len(new_slug) - len(new_version)]
        stem_old = existing[: len(existing) - len(old_version)]
        if stem_new == stem_old:
            return True
    return False


def near_miss_board(slug: str, existing_slugs: Iterable[str]) -> Optional[str]:
    """The existing board ``slug`` is suspiciously close to, or ``None``.

    ``None`` means the slug is far enough from every existing board (or is a
    legitimate extension of one) to stand on its own.
    """
    if not slug:
        return None
    candidates = [s for s in existing_slugs if s and s != slug]
    if not candidates:
        return None
    matches = difflib.get_close_matches(slug, candidates, n=1, cutoff=_NEAR_MISS_CUTOFF)
    for match in matches:
        if len(match) < _MIN_EXISTING_LEN:
            continue
        if _is_legitimate_extension(slug, match):
            continue
        return match
    return None
