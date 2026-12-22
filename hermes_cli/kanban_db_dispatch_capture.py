"""Capture what a dead worker left behind, for the next worker to read.

Split out of ``hermes_cli.kanban_db_dispatch``; the dispatcher keeps only the
call. The capture used to take the last 400 bytes of the log's tail, which is
almost never the measurement the worker made: the CLI's exit chrome (the
``Session:``/``Title:``/``Duration:``/``Messages:`` block, the ``Resume this
session with:`` hint) and the board's own boilerplate (``Kanban owner
refused: ... retained by owner``) sit at the END of the log, so the tail was
chrome and the measurement stayed in the middle, out of reach.

Measured over the 2669 worker logs on this host (2026-12-18):

    captures carrying a measurement   before  26.8%   after  46.9%

The window this feeds is selected by CONTENT (see
``hermes_cli.kanban_db_context._ctx_is_informative``): a run that carries a
``summary`` or a ``worker_output`` earns a slot, a run that carries nothing is
one line. So a capture that is pure chrome is worse than no capture at all —
it makes an empty run look informative.
"""

from __future__ import annotations

import json
import re
from typing import Optional

import hermes_cli.kanban_db as _kb

# How much of the log to read. The measurement sits in the middle of the log,
# not at its end: the tail is chrome. Measured over the 2669 real worker logs,
# the ceiling of recoverable evidence rises 39.8% (4 KB window) -> 42.9% (16 KB)
# -> 43.8% (64 KB) -> 43.9% (256 KB). 64 KB is the knee: beyond it there is
# nothing left to find.
_WORKER_OUTPUT_TAIL_BYTES = 64 * 1024

# How much of the MEASURED text to keep. The worker_output lands inside the
# run's metadata JSON, and the context renderer caps a metadata field at 4 KB
# (``_CTX_MAX_FIELD_BYTES``). The worker_output is the LAST key in sort order,
# so an over-long capture is truncated at its tail and the run stops being
# informative again.
#
# 2400 raw chars measures 39.5% of the logs carrying evidence, against 37.4% at
# 1600 and a 43.8% ceiling; the biggest metadata JSON it produces over the
# real corpus is 2839 chars, comfortably inside the 4096 cap.
_WORKER_OUTPUT_MAX_CHARS = 2400

# The worker_output is serialized twice — into the metadata JSON and into the
# ``error`` text (as a repr) — and both fields are capped at 4096 by the
# context renderer. Quotes and backslashes cost 2 chars each when escaped, so
# a pathological all-quotes capture would blow the cap and get truncated at
# its tail, taking the measurement with it. This is the budget for the
# ESCAPED form: it leaves room for the other metadata fields (~350 chars) and
# for the error head.
_WORKER_OUTPUT_MAX_ESCAPED = 3400

# Box-drawing chrome and the Hermes banner, as the old capture stripped them.
_LOG_CHROME = re.compile(r"[─━═╭╮╰╯│┃┌┐└┘]+|☤\s*Hermes")

# The worker's own exit marker (``hermes_cli.quiet_single_query``).
_EXIT_MARKER = re.compile(r"\[kanban-worker-exit\]", re.IGNORECASE)

# Chrome that is not localized: the board's own refusal line, the provider's
# rendered failure, the truncation banner and the arrows that follow it.
#
# The warning glyph alone is NOT chrome — only the specific warnings the
# runtime emits on its own behalf are. An unrecognized "⚠️" line is the
# worker's own text and is kept. The File-mutation verifier footer is
# dropped on purpose: it is repeated on every turn of every run, so it is
# noise that crowds the measurement out of the window.
_WORKER_OUTPUT_NOISE = re.compile(
    r"^\s*(kanban owner refused:|provider said: http 429|initializing agent|"
    r"session_id:|query:|response stopped|→)"
    r"|the model fell into a repetition loop"
    r"|the partial response was discarded"
    r"|retained by owner"
    r"|^\s*hermes (--resume|-c )"
    r"|⚠️\s*file-mutation verifier"
    r"|⚠️\s*kanban worker tried to exit"
    r"|⚠️\s*attempt \d+/\d+ failed"
    r"|^\s*api call failed \(attempt \d+/\d+\)",
    re.IGNORECASE,
)


def _log_noise_prefixes() -> tuple[str, ...]:
    """The CLI's own preamble lines, in the active language."""
    from agent.i18n import t
    return ("session_id:", "Query:", t("cli.chat.initializing_agent"))


def _label_prefix(key: str) -> Optional[str]:
    """The literal prefix of an exit-summary label, e.g. ``"Session:"``.

    The labels are localized (``locales/*.yaml``), so the chrome is matched by
    the ACTIVE language's wording instead of an English guess. The prefix is
    everything before the format placeholder.
    """
    from agent.i18n import t
    text = t(key)
    head = text.split("{", 1)[0].strip()
    return head or None


def _noise_patterns() -> tuple[re.Pattern, ...]:
    """Chrome matchers: the runtime's own localized labels plus the rest."""
    patterns = [_WORKER_OUTPUT_NOISE, _EXIT_MARKER]
    for key in (
        "cli.session.exit_label_session",
        "cli.session.exit_label_title",
        "cli.session.exit_label_duration",
        "cli.session.exit_label_messages",
        "cli.session.exit_resume_hint",
    ):
        prefix = _label_prefix(key)
        if prefix:
            patterns.append(re.compile(r"^\s*" + re.escape(prefix), re.IGNORECASE))
    # ``hermes_cli/kanban_worker_client.py`` announces the claimed session with
    # a plain English ``Session: <id>`` (not localized).
    patterns.append(re.compile(r"^\s*session:\s*\S", re.IGNORECASE))
    return tuple(patterns)


def _is_noise(line: str, patterns: tuple[re.Pattern, ...]) -> bool:
    """Is this line CLI/board chrome rather than something the worker found?"""
    return any(p.search(line) for p in patterns)


def _truncate(text: str) -> str:
    """Keep the END of ``text`` within both the raw and the escaped budget.

    The end is the part that matters: it is the worker's last word, which is
    where its conclusion (and usually its measurement) sits. The escaped
    budget is what keeps a quote-heavy capture from being truncated by the
    context renderer at its tail, which would take the measurement with it.
    """
    if len(text) > _WORKER_OUTPUT_MAX_CHARS:
        text = text[-_WORKER_OUTPUT_MAX_CHARS:]
    while text and len(json.dumps(text)) > _WORKER_OUTPUT_MAX_ESCAPED:
        text = text[1:]
    return text


def worker_final_output(task_id: str, board: Optional[str] = None) -> str:
    """The dead worker's own last words, minus the chrome around them.

    Reads a generous slice of the log, drops the CLI's exit summary, the
    provider's failure copy, the board's refusal line and the worker's exit
    marker, and keeps the last ``_WORKER_OUTPUT_MAX_CHARS`` of what is left.

    Returns "" (never raises) when the log is missing or holds only chrome.
    """
    try:
        raw = _kb.read_worker_log(task_id, tail_bytes=_WORKER_OUTPUT_TAIL_BYTES, board=board)
    except Exception:  # health: allow BLE001 -- the capture is a diagnostic; it must never abort the crash sweep
        # read_worker_log resolves the log path BEFORE its own try block, so a
        # broken home (RuntimeError from Path.home()) escapes its OSError
        # guard. A malformed board slug is ValueError. Either way the log
        # cannot be located, so there is nothing to capture.
        return ""
    if not raw:
        return ""
    patterns = _noise_patterns()
    prefixes = _log_noise_prefixes()
    lines = []
    for ln in raw.splitlines():
        ln = _LOG_CHROME.sub("", ln).strip()
        if not ln or ln.startswith(prefixes) or _is_noise(ln, patterns):
            continue
        lines.append(ln)
    return _truncate(" ".join(lines))
