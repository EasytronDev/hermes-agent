"""Profile write-safe roots for terminal commands.

The file tools already honour ``HERMES_WRITE_SAFE_ROOT``: a write outside every root is
denied. The terminal did not consult it, so ``echo x > <repo>/f`` slipped through and the
agent could write into the product checkout. This module is the terminal's half of the
same rule: the command parser in ``tools.skill_lock.py`` is REUSED (which paths a command
writes), the DECISION comes from here (where the profile may write).

A profile opts in with a ``write_policy`` block in its ``config.yaml``::

    write_policy:
      safe_root: /opt/data/kanban/boards/<board>/workspaces/<task>

``safe_root`` is a path or a list of paths; ``<board>``, ``<task>`` and ``<workspace>``
(also ``{board}``, ``{task}``, ``{workspace}``) are substituted with the worker's own
paths. The resolved roots reach the worker in ``HERMES_PROFILE_WRITE_SAFE_ROOT`` — the
TERMINAL's channel only. The file tools' channel (``HERMES_WRITE_SAFE_ROOT``) belongs to
the profile-configuration card (``t_62dd166b``); this card does not narrow it, so the
file tools keep today's behaviour in both directions. A profile that declares no policy
changes nothing: no roots, no guard, today's behaviour.
"""

from __future__ import annotations

import os
import re
from contextlib import suppress
from pathlib import Path
from typing import Any, Iterable, Optional

from tools.skill_lock import PathPolicy, command_refusal_for

#: Env var carrying the profile's resolved write-safe roots (the terminal guard's channel).
PROFILE_ROOTS_ENV = "HERMES_PROFILE_WRITE_SAFE_ROOT"

# Every profile may write to the system temp dirs whatever its policy says: build tools
# (npm/pip/make) write there constantly and the product checkout is not there.
_TEMP_DIRS = ("/tmp", "/var/tmp")  # no-tmp: ok — the write policy's own denylist: the temp area stays writable

# A device is not a file: `curl -o /dev/null` writes to a sink, not to the filesystem.
_DEVICE_PATHS = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr"})

# Absolute paths inline code names as the TARGET of a write (the source of a copy is a read).
_OPEN_WRITE = re.compile(r"""open\(\s*['"]([^'"]+)['"]\s*,\s*['"][rbt]*[wax+]""")
_PATH_WRITE = re.compile(r"""Path\(\s*['"]([^'"]+)['"]\s*\)\s*\.\s*write_(?:text|bytes)""")
_SHUTIL_CALL = re.compile(r"""shutil\.(?:copy2?|copyfile|copytree|move)\(([^)]*)\)""")
_QUOTED = re.compile(r"""['"]([^'"]+)['"]""")

# The worker-path placeholders a declared root may carry.
_PLACEHOLDERS = ("board", "task", "workspace")


def _temp_roots() -> set[str]:
    """Resolved system temp dirs: writable under every policy."""
    roots: set[str] = set()
    for path in (*_TEMP_DIRS, os.environ.get("TMPDIR", "")):
        if path:
            with suppress(OSError, ValueError):
                roots.add(os.path.realpath(path))
    return roots


def _workspace_root() -> set[str]:
    """The worker's own workspace: writable whatever the policy says.

    The declared root IS this workspace, so a root that failed to resolve (a board the
    dispatcher could not name) must not lock the worker out of the place it works in —
    that is a functional break, not a policy. The product checkout is not a workspace.
    """
    workspace = os.environ.get("HERMES_KANBAN_WORKSPACE", "")
    if not workspace:
        return set()
    with suppress(OSError, ValueError):
        return {os.path.realpath(os.path.expanduser(workspace))}
    return set()


def declared_roots(config: dict[str, Any]) -> list[str]:
    """The roots a profile's config declares (``write_policy.safe_root``)."""
    policy = config.get("write_policy") if isinstance(config, dict) else None
    if not isinstance(policy, dict):
        return []
    raw = policy.get("safe_root")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    return [entry for entry in raw if isinstance(entry, str) and entry.strip()]


def _board_in_path(path: str) -> str:
    """The board slug a worker path names: ``<boards_root>/<board>/...``.

    The boards root is named "boards" (``kanban_db.boards_root()``), so the board dir is
    the segment right after it — unambiguous. A path without that segment (the legacy
    ``<home>/kanban/...`` default board) names no board.
    """
    if not path:
        return ""
    parts = [part for part in Path(path).parts if part not in ("/", "")]
    if "boards" not in parts:
        return ""
    index = parts.index("boards")
    return parts[index + 1] if index + 1 < len(parts) else ""


def resolve_board_slug(board: str = "", workspace: str = "", *, env: Optional[dict] = None) -> str:
    """The board this worker belongs to.

    The explicit answer wins; then the workspace path (``<boards_root>/<board>/workspaces/
    <task>``); then the env pins the dispatcher leaves behind. The WORKSPACE is the
    authoritative one: it is where the worker actually is, and the env board can name
    another board (the ``board=None`` dispatch path resolves it on its own).
    """
    if board:
        return board
    environ = env if env is not None else os.environ
    for source in (workspace,
                   environ.get("HERMES_KANBAN_WORKSPACES_ROOT", ""),
                   environ.get("HERMES_KANBAN_DB", "")):
        found = _board_in_path(source) if source else ""
        if found:
            return found
    return environ.get("HERMES_KANBAN_BOARD", "")


def _task_from_workspace(workspace: str) -> str:
    """The task id a workspace path names (its last segment)."""
    return os.path.basename(os.path.normpath(workspace)) if workspace else ""


def _substitute(path: str, *, workspace: str, board: str, task: str) -> str:
    """Replace the worker-path placeholders in a declared root.

    A placeholder whose value is unknown stays in the path, so ``resolve_roots`` drops the
    root instead of inventing one.
    """
    values = {"board": board, "task": task, "workspace": workspace}
    for name in _PLACEHOLDERS:
        value = values[name]
        if not value:
            continue
        path = path.replace(f"<{name}>", value).replace(f"{{{name}}}", value)
    return path


def resolve_roots(raw: Iterable[str], *, workspace: str = "", board: str = "", task: str = "") -> list[str]:
    """Declared roots with the worker paths substituted; an unusable entry is dropped."""
    board = resolve_board_slug(board, workspace)
    task = task or _task_from_workspace(workspace)
    roots: list[str] = []
    for entry in raw:
        resolved = _substitute(entry, workspace=workspace, board=board, task=task)
        if not resolved or any(token in resolved for token in ("<", ">", "{", "}")):
            continue  # an unresolved placeholder is not a path
        roots.append(resolved)
    return roots


def profile_write_roots(profile_home: str, *, workspace: str = "", board: str = "",
                         task: str = "") -> list[str]:
    """The roots the profile at *profile_home* declared, resolved for this worker."""
    from hermes_cli.config import read_user_config_raw

    with suppress(Exception):
        config = read_user_config_raw(Path(profile_home) / "config.yaml")
        return resolve_roots(declared_roots(config or {}),
                             workspace=workspace, board=board, task=task)
    return []


def active_profile_roots() -> list[str]:
    """The roots the ACTIVE profile declared (the fallback when no worker injected them)."""
    from hermes_cli.config import load_config_readonly

    workspace = os.environ.get("HERMES_KANBAN_WORKSPACE", "")
    # The workspace names the board the worker is really on; the env board can disagree.
    board = _board_in_path(workspace) or os.environ.get("HERMES_KANBAN_BOARD", "")
    with suppress(Exception):
        return resolve_roots(
            declared_roots(load_config_readonly() or {}),
            workspace=workspace,
            board=board,
            task=os.environ.get("HERMES_KANBAN_TASK", ""))
    return []


def env_roots() -> list[str]:
    """The roots the dispatcher injected into this worker's environment."""
    raw = os.environ.get(PROFILE_ROOTS_ENV, "")
    return [entry for entry in raw.split(os.pathsep) if entry]


def _code_targets(code: str) -> list[str]:
    """Absolute paths inline code names as the target of a write."""
    targets = [match.group(1) for match in _OPEN_WRITE.finditer(code)]
    targets += [match.group(1) for match in _PATH_WRITE.finditer(code)]
    for call in _SHUTIL_CALL.finditer(code):
        quoted = _QUOTED.findall(call.group(1))
        if quoted:
            targets.append(quoted[-1])  # shutil.copy(src, dst) — the destination is the write
    return targets


class SafeRootPolicy(PathPolicy):
    """Refuse writes that land outside the profile's declared roots.

    Same shape as the file tools' rule (``HERMES_WRITE_SAFE_ROOT`` is an ALLOW-list: a
    write outside every root is denied), scoped to the profile instead of the whole host.
    """

    def __init__(self, roots: Iterable[str]) -> None:
        super().__init__()
        self.roots = {os.path.realpath(os.path.expanduser(root)) for root in roots if root}
        self.allowed = self.roots | _temp_roots() | _workspace_root()

    def _inside(self, path: str) -> bool:
        return any(path == root or path.startswith(root.rstrip(os.sep) + os.sep)
                   for root in self.allowed)

    def refuse(self, path: str, *, ancestor: str = "") -> str | None:
        """Refusal text when *path* may not be written."""
        if os.path.normpath(path) in _DEVICE_PATHS:
            return None  # a device is not a file
        if self._inside(os.path.realpath(os.path.expanduser(path))):
            return None
        return (f"this command writes outside the profile's HERMES_WRITE_SAFE_ROOT ('{path}'). "
                f"The profile is not allowed to write there. Do NOT retry or rephrase this "
                f"command; the profile's write policy forbids it.")

    def refuse_code(self, code: str, cwd: str) -> str | None:
        """Inline code that writes: the working directory decides relative paths, an absolute
        path in the code names its own target."""
        if cwd and not self._inside(os.path.realpath(os.path.expanduser(cwd))):
            return self.refuse(cwd)
        for target in _code_targets(code):
            if not self._inside(os.path.realpath(os.path.join(cwd or os.getcwd(), target))):
                return self.refuse(target)
        return None

    def probe_target(self) -> str:
        """A path outside every root: a write verb aimed at it is refused, so the body of a
        ``find -exec`` that writes is detected."""
        return os.path.join(os.sep, ".hermes-write-probe")


def safe_root_refusal(command: str, cwd: str) -> str | None:
    """Refusal text when *command* writes outside the profile's write-safe roots.

    None when the profile declared no roots: a profile that asked for nothing keeps today's
    behaviour.
    """
    roots = env_roots() or active_profile_roots()
    if not roots:
        return None
    return command_refusal_for(command, cwd, SafeRootPolicy(roots))
