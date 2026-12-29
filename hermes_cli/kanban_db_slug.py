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

Rejection is the caller's decision, not this module's: :func:`near_miss_board`
reports, it never deletes and never mutates.  :func:`assert_board_slug_not_near_miss`
is the shared gate: BOTH creation paths call it — the board-creation path and
the board-IMPORT path — because a guard that covers one path does not close
the others.

How a pair is judged
--------------------

Three conditions must hold for a pair to be a near-miss:

* **Close.** The ``difflib`` ratio over the whole slug is at least 0.8.
* **Long enough.** The *existing* board's name is at least 7 characters.  On
  a short name one character is a large fraction of the whole, so genuinely
  distinct boards collide (``proj-a`` / ``proj-b``, ``alpha`` / ``beta``);
  the floor is what keeps those pairs out.  The floor sits on the existing
  board because that is the name being misread.
* **A typo, not a naming choice.**  Decided on the slug's **token
  structure** (the ``-``-separated parts), never on a raw prefix test.

The token rules
---------------

A raw prefix test is what this module used to do, and it was wrong in both
directions:

* ``existing.startswith(new_slug)`` treats a TRUNCATED name as legitimate —
  ``worker-poo`` beside ``worker-pool`` is a typo, not a sibling;
* ``new_slug.startswith(existing)`` treats a DUPLICATED name as legitimate —
  ``worker-pooll`` beside ``worker-pool`` is a typo too.

Both classes slipped through the guard silently (measured: 0 of 8 real
boards caught for each class).  The rules below replace the prefix test:

* **A token list that is a prefix of the other** — a whole qualifier was
  added or dropped (``worker-pool-v2`` beside ``worker-pool``,
  ``trading-live-validation-backtest`` beside ``trading-live-validation``).
  Two boards named on purpose.
* **Equal-length token lists** — the difference is inside a token, which is
  where typos live.  Such a pair is legitimate only when the differing
  tokens are a *version bump* (``frontend-v3`` beside ``frontend-v2``,
  ``default-2`` beside ``default-3``) or a *plural extension*
  (``worker-pools`` beside ``worker-pool``).  Otherwise the differing token
  must LOOK like a typo of the other one: a typo is an edit of the same
  word, so the two tokens are compared to each other and a low similarity
  means they are two different words (``staging-eu`` / ``staging-us``,
  ``frontend-a`` / ``frontend-b``) — two boards on purpose, not a typo.

Deliberate decisions, stated out loud:

* A **duplicated digit** in a version token (``worker-pool-1`` ->
  ``worker-pool-11``) is a TYPO, not a version bump: the second number is
  the first one repeated.  Two DIFFERENT numbers (``-1`` vs ``-2``) are a
  bump and stay legitimate.
* A **truncated** last token (``workflow`` -> ``workflo``) is a TYPO.
* A **plural** pair is legitimate only in the extension direction
  (``worker-pool`` -> ``worker-pools``).  The reverse — an existing plural
  read as a truncated singular (``worker-pools`` -> ``worker-pool``) — is
  the truncation typo class, and it stays flagged.

What the guard costs
--------------------

The rule trades false negatives for a legible, actionable refusal.  A
legitimate board whose name differs from an existing one only inside its
last token can still be refused when the two tokens are near-identical
(``staging-eu`` / ``staging-eu2``).  Those stay reachable through the
escape hatch: ``--force`` on ``hermes kanban boards create`` /
``boards import`` (and the ``force`` field on the dashboard's board
endpoints) creates the board anyway.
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

# How similar two differing tokens must be for the difference to read as a
# misspelling of one word rather than as two different words.  Measured on
# the host's real pairs: ``staging-eu``/``staging-us`` sit at 0.5 (two
# different words), ``xray``/``xary`` at 0.75 and ``pool``/``pooll`` at 0.89
# (one word, mistyped).
_TOKEN_TYPO_CUTOFF = 0.6


def _tokens(slug: str) -> list[str]:
    """The slug's ``-``-separated parts."""
    return slug.split("-")


def _similarity(left: str, right: str) -> float:
    """The ``difflib`` ratio of two strings."""
    return difflib.SequenceMatcher(None, left, right).ratio()


def _version_number(token: str) -> Optional[int]:
    """The trailing number of a token (``v2`` -> 2, ``12`` -> 12), or ``None``.

    ``None`` means the token carries no number at all — it is a word, not a
    version.
    """
    digits = ""
    for ch in reversed(token):
        if not ch.isdigit():
            break
        digits = ch + digits
    return int(digits) if digits else None


def _is_repeated_number(left: str, right: str) -> bool:
    """True when one of the two numbers is the other one REPEATED.

    ``1`` and ``11`` are the same key typed twice; ``1`` and ``2`` are two
    different keys.  Only the first shape is a typo.
    """
    lnum, rnum = _version_number(left), _version_number(right)
    if lnum is None or rnum is None or lnum == rnum:
        return False
    ltext, rtext = str(lnum), str(rnum)
    short, long_ = (ltext, rtext) if len(ltext) < len(rtext) else (rtext, ltext)
    if not short or len(long_) % len(short):
        return False
    return long_ == short * (len(long_) // len(short))


def _is_version_bump(new_token: str, existing_token: str) -> bool:
    """True when the two tokens are two versions of one name.

    ``frontend-v2`` / ``frontend-v3`` and ``default-2`` / ``default-3`` are
    the same board family, one version apart — a deliberate difference.
    ``worker-pool-1`` / ``worker-pool-11`` is a mistyped key and is NOT.
    Two spellings of the SAME version (``v2`` / ``2``) are the same board
    family too, and stay legitimate.
    """
    nnum, enum = _version_number(new_token), _version_number(existing_token)
    if nnum is None or enum is None:
        return False
    if nnum == enum:
        return True
    return not _is_repeated_number(new_token, existing_token)


def _is_plural_extension(new_token: str, existing_token: str) -> bool:
    """True when the new token is the existing one plus an ``s``.

    ``worker-pool`` -> ``worker-pools`` names two boards on purpose: the
    plural is a naming choice, not a misspelling.

    Only the EXTENSION direction counts.  The reverse — an existing plural
    read as a truncated singular (``worker-pools`` -> ``worker-pool``) — is
    the truncation typo class, and it must stay flagged.  A doubled letter
    (``pool`` -> ``pooll``) is not a plural either, so the extra ``s`` must
    be the ONLY difference.
    """
    return new_token == existing_token + "s" and not existing_token.endswith("s")


def _token_pair_is_a_typo(new_token: str, existing_token: str) -> bool:
    """True when two differing tokens read as one mistyped version of the other.

    A misspelling is an edit of the SAME word, so the two tokens have to
    resemble each other.  Two tokens that do not (``eu`` / ``us``,
    ``a`` / ``b``) are two different words — a naming convention, not a
    typo.
    """
    if _is_version_bump(new_token, existing_token):
        return False
    if _is_plural_extension(new_token, existing_token):
        return False
    return _similarity(new_token, existing_token) >= _TOKEN_TYPO_CUTOFF


def _is_legitimate_extension(new_slug: str, existing: str) -> bool:
    """True when the pair is two boards named on purpose, not a typo."""
    if new_slug == existing:
        return True
    new_tokens = _tokens(new_slug)
    existing_tokens = _tokens(existing)
    # The tokens the two slugs agree on.
    shared = 0
    for new_token, existing_token in zip(new_tokens, existing_tokens):
        if new_token != existing_token:
            break
        shared += 1
    new_tail = new_tokens[shared:]
    existing_tail = existing_tokens[shared:]
    if not new_tail or not existing_tail:
        # One side ran out of tokens: a whole qualifier was added or dropped
        # (``worker-pool-v2`` beside ``worker-pool``).  Two boards on purpose.
        return True
    if len(new_tail) == len(existing_tail):
        for new_token, existing_token in zip(new_tail, existing_tail):
            if new_token == existing_token:
                continue
            if not _token_pair_is_a_typo(new_token, existing_token):
                return True
        return False
    # Different tail lengths: compare the tails as text so a mistyped tail
    # (``worker-pooll`` against ``worker-pool-v2``) is still a typo.
    return not _token_pair_is_a_typo("".join(new_tail), "".join(existing_tail))


def near_miss_board(slug: str, existing_slugs: Iterable[str]) -> Optional[str]:
    """The existing board ``slug`` is suspiciously close to, or ``None``.

    ``None`` means the slug is far enough from every existing board (or is a
    legitimate relative of one) to stand on its own.

    EVERY candidate above the cutoff is examined, not just the closest one:
    a multi-candidate scan whose first hit is skipped as legitimate must
    still reach the second, otherwise one legitimate neighbour hides a real
    typo behind it.
    """
    if not slug:
        return None
    candidates = [s for s in existing_slugs if s and s != slug]
    if not candidates:
        return None
    matches = difflib.get_close_matches(
        slug, candidates, n=len(candidates), cutoff=_NEAR_MISS_CUTOFF
    )
    for match in matches:
        if len(match) < _MIN_EXISTING_LEN:
            continue
        if _is_legitimate_extension(slug, match):
            continue
        return match
    return None


def assert_board_slug_not_near_miss(
    slug: str, *, force: bool = False, also_check: Iterable[str] = ()
) -> None:
    """Refuse ``slug`` when it is a near-miss of an existing board.

    THE shared gate: the board-creation path (``create_board``) and the
    board-IMPORT path (``kanban_transfer.import_board``) both call this one
    function, so a near-miss cannot be created by importing an archive
    instead of creating the board.  A guard that covers one path does not
    close the others.

    ``slug`` is the name that will exist on disk.  ``also_check`` names
    further slugs that must not be a near-miss either — the import path
    passes the slug the OPERATOR asked for, because the runtime renames a
    taken slug to ``<slug>-N`` and that rename must not launder the
    operator's typo into a new board.

    Raises ``ValueError`` so every caller (CLI, dashboard, tools) reports it
    as a clean message instead of a traceback.  ``force=True`` is the
    operator's escape hatch for a legitimate name that reads like a typo
    (``--force`` on the CLI, ``force=true`` on the dashboard API).
    """
    if force:
        return
    from hermes_cli import kanban_db as kb

    existing = [b["slug"] for b in kb.list_boards()]
    for candidate in (slug, *also_check):
        match = near_miss_board(candidate, existing)
        if not match:
            continue
        raise ValueError(
            f"board slug {candidate!r} is a near-miss of the existing board {match!r} "
            f"— did you mean {match!r}? A board slug must be 1-64 chars, "
            "lowercase alphanumerics / hyphens / underscores. Pass a different slug "
            "if this is genuinely a new board, or use --force (CLI) / force=true "
            "(API) to create it anyway."
        )
