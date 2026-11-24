"""Per-run numpy artifacts under runs_dir. Names are random, so a reused SQLite run id can never
alias another run's file."""
from __future__ import annotations

import contextlib
import logging
import os
import tempfile
import uuid

import numpy as np
from sqlalchemy import select

from reqcluster.config import get_settings
from reqcluster.db import session_scope
from reqcluster.models import RunRow

log = logging.getLogger(__name__)


def write(**arrays) -> str:
    d = get_settings().runs_dir
    d.mkdir(parents=True, exist_ok=True)
    name = uuid.uuid4().hex + ".npz"
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, d / name)
    except BaseException:
        with contextlib.suppress(OSError):  # Windows may refuse while the file is open
            os.unlink(tmp)
        raise
    return name


def load(name: str) -> dict[str, np.ndarray]:
    """Read fully and close at once (an open npz blocks deletion on Windows)."""
    with np.load(get_settings().runs_dir / name) as z:
        return {k: z[k] for k in z.files}


def unlink(names) -> None:
    d = get_settings().runs_dir
    for name in names:
        if not name:
            continue
        try:
            (d / name).unlink()
        except FileNotFoundError:
            pass
        except OSError:  # e.g. Windows PermissionError: the DB commit already happened
            log.warning("could not remove %s", name, exc_info=True)


def gc() -> int:
    """Delete unreferenced *.npz and *.tmp files. Assumes runs_dir belongs to one database."""
    d = get_settings().runs_dir
    if not d.is_dir():
        return 0
    with session_scope() as s:
        keep = set(s.scalars(select(RunRow.artifact)))
    n = 0
    for p in [*d.glob("*.tmp"), *d.glob("*.npz")]:
        if p.name not in keep:
            try:
                p.unlink()
                n += 1
            except OSError:
                log.warning("could not remove %s", p.name, exc_info=True)
    return n
