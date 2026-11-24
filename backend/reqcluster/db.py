"""Lazy SQLAlchemy engine and session helpers."""
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, func, insert, select, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from reqcluster.config import get_settings

_lock = threading.Lock()
_engine: Engine | None = None


def _build(url: str) -> Engine:
    if not url.startswith("sqlite"):
        return create_engine(url, pool_pre_ping=True)
    path = url.split("///", 1)[-1]
    if path and not path.startswith(":memory:"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    # NullPool: one short-lived connection per use; WAL lets readers coexist with a writer.
    engine = create_engine(url, connect_args={"check_same_thread": False}, poolclass=NullPool)

    @event.listens_for(engine, "connect")
    def _pragmas(conn, _record):
        # SQLite's built-in LOWER (used by ILIKE) is ASCII-only
        conn.create_function("lower", 1, lambda v: v.lower() if isinstance(v, str) else v,
                             deterministic=True)
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.close()

    return engine


def get_engine() -> Engine:
    global _engine
    with _lock:
        if _engine is None:
            _engine = _build(get_settings().database_url)
        return _engine


def configure(url: str) -> Engine:
    global _engine
    with _lock:
        if _engine is not None:
            _engine.dispose()
        _engine = _build(url)
        return _engine


def reset() -> None:
    global _engine
    with _lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None


def SessionLocal() -> Session:  # noqa: N802 - sessionmaker-style name, bound lazily
    return Session(get_engine(), expire_on_commit=False, autoflush=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    s = SessionLocal()
    try:
        yield s
        s.commit()
    except BaseException:
        s.rollback()
        raise
    finally:
        s.close()


def _m1(conn: Connection) -> None:
    conn.execute(text("ALTER TABLE runs ADD COLUMN artifact VARCHAR"))
    conn.execute(text("UPDATE runs SET artifact = CAST(id AS VARCHAR) || '.npz'"))
    conn.execute(text("ALTER TABLE runs ADD COLUMN provenance JSON"))
    conn.execute(text("UPDATE runs SET provenance = '{}'"))


MIGRATIONS: list[tuple[int, Callable[[Connection], None]]] = [(1, _m1)]


def init_db() -> None:
    from sqlalchemy import inspect

    from reqcluster.models import Base, SchemaVersion

    engine = get_engine()
    with engine.begin() as conn:
        existed = inspect(conn).has_table("sessions")
        # migrations only alter existing tables; create_all creates new ones
        Base.metadata.create_all(conn)
        if not existed:
            conn.execute(insert(SchemaVersion), [{"version": MIGRATIONS[-1][0]}])
        else:
            current = conn.scalar(select(func.max(SchemaVersion.version))) or 0
            for version, migrate in MIGRATIONS:
                if version > current:
                    migrate(conn)
                    conn.execute(insert(SchemaVersion), [{"version": version}])
    _check_schema(engine, Base.metadata)


def _check_schema(engine: Engine, metadata) -> None:
    """Fail fast when an existing database predates the current models.

    create_all only creates missing tables; it never adds columns, so a database that missed a migration would
    500 on every query. The data is left untouched and the operator decides.
    """
    from sqlalchemy import inspect

    insp = inspect(engine)
    existing = set(insp.get_table_names())
    missing = []
    for table in metadata.sorted_tables:
        if table.name in existing:
            have = {c["name"] for c in insp.get_columns(table.name)}
            missing += [f"{table.name}.{c.name}" for c in table.columns if c.name not in have]
    if missing:
        raise RuntimeError(
            f"The database at {engine.url.render_as_string(hide_password=True)} has a schema "
            f"that no migration brings up to date (missing columns: {', '.join(missing[:8])}"
            f"{' ...' if len(missing) > 8 else ''}). Move that database file aside (or point "
            "DATABASE_URL at a new database) and restart; ReqCluster creates a fresh schema.")
