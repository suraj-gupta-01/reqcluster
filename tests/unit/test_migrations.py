from sqlalchemy import text

from reqcluster.db import get_engine, init_db


def _legacy():
    init_db()
    with get_engine().begin() as c:
        c.execute(text("ALTER TABLE runs DROP COLUMN artifact"))
        c.execute(text("ALTER TABLE runs DROP COLUMN provenance"))
        c.execute(text("DROP TABLE schema_version"))
        c.execute(text("INSERT INTO sessions (id, name, created_at, n_requirements) VALUES (1, 's', CURRENT_TIMESTAMP, 0)"))
        c.execute(text("INSERT INTO runs (id, session_id, revision, kind, params, metrics, warnings,"
                       " durations, reports, n_clusters, noise_count, edit_seq, max_cluster_id, created_at)"
                       " VALUES (3, 1, 1, 'cluster', '{}', '{}', '[]', '{}', '{}', 0, 0, 0, -1, CURRENT_TIMESTAMP)"))


def _state():
    with get_engine().connect() as c:
        row = c.execute(text("SELECT artifact, provenance FROM runs WHERE id = 3")).one()
        return row, c.scalar(text("SELECT max(version) FROM schema_version")), \
            c.scalar(text("SELECT count(*) FROM schema_version"))


def test_legacy_db_is_migrated_once():
    _legacy()
    init_db()
    row, version, _ = _state()
    assert row[0] == "3.npz" and row[1] in ({}, "{}") and version == 1
    init_db()
    assert _state()[2] == 1


def test_fresh_db_is_stamped():
    init_db()
    with get_engine().connect() as c:
        assert c.scalar(text("SELECT max(version) FROM schema_version")) == 1
