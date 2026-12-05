"""PID-file locks shared by the launcher and the live agent (one of each at a time)."""

from __future__ import annotations

import os
from pathlib import Path


def pid_alive(pidfile: Path) -> bool:
    """True if `pidfile` names a running process."""
    try:
        os.kill(int(pidfile.read_text()), 0)  # signal 0 only checks that the process exists
    except (OSError, ValueError):
        return False
    return True


def held_by_me(pidfile: Path) -> bool:
    """True if `pidfile` holds this process's id (e.g. the launcher pre-wrote it when starting us)."""
    try:
        return int(pidfile.read_text()) == os.getpid()
    except (OSError, ValueError):
        return False


def acquire_pidfile(path: Path) -> bool:
    """Atomically create `path` holding this process id; False if a live process already holds it.

    The pid is written to a private temporary file first and then hard-linked into place: the link
    fails if `path` exists, and the lock file never exists without its pid in it, so two launchers
    started at the same moment cannot both win. A file left by a crashed launcher is reclaimed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(str(os.getpid()))
    try:
        for _ in range(2):
            try:
                os.link(tmp, path)
            except FileExistsError:
                if held_by_me(path):
                    return True  # the dashboard wrote our pid when it started us
                if pid_alive(path):
                    return False
                path.unlink(missing_ok=True)  # stale: its process is gone
            else:
                return True
        return False
    finally:
        tmp.unlink(missing_ok=True)
