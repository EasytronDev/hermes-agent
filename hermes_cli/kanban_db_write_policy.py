"""Per-profile write policy for Kanban workers.

A profile opts into a write policy in its ``config.yaml``::

    write_policy:
      safe_root: /opt/data/kanban/boards/<board>/workspaces/<task>

The dispatcher resolves the declared roots for the worker it is about to spawn and injects
them into the worker's environment:

* ``HERMES_PROFILE_WRITE_SAFE_ROOT`` — the terminal guard's channel (``tools/write_safe_root``);
* ``HERMES_WRITE_SAFE_ROOT`` — the file tools' channel (``agent/file_safety``).

A profile that declares no policy injects nothing: the worker keeps today's behaviour, and
the terminal guard stays disarmed.
"""

from __future__ import annotations

import os
from typing import Optional

#: Env var carrying the profile's resolved write-safe roots (the terminal guard's channel).
PROFILE_ROOTS_ENV = "HERMES_PROFILE_WRITE_SAFE_ROOT"


def apply_profile_home_env(env: dict[str, str], profile_home: str, *, workspace: str = "",
                           board: Optional[str] = None, task_id: str = "") -> None:
    """Point the worker at *profile_home* and inject that profile's write policy.

    ``HERMES_HOME`` is set so the worker reads the profile-scoped ``config.yaml``: without it
    the child's ``get_hermes_home()`` falls back to the DEFAULT profile root because
    ``hermes -p`` applies its override before ``hermes_constants`` is imported.
    """
    env["HERMES_HOME"] = profile_home
    # A multiplexer dispatching for another profile must not hand it the launch
    # profile's .env settings / TERMINAL_* policy — a standalone dispatcher never would.
    from tools.environments.local import strip_launch_profile_env

    strip_launch_profile_env(env, profile_home)

    from tools.write_safe_root import profile_write_roots

    roots = profile_write_roots(profile_home, workspace=workspace, board=board or "",
                                task=task_id)
    if not roots:
        return
    joined = os.pathsep.join(roots)
    env[PROFILE_ROOTS_ENV] = joined
    env["HERMES_WRITE_SAFE_ROOT"] = joined
