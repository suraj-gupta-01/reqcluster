from sqlalchemy import select

from reqcluster.db import session_scope
from reqcluster.domain import ClusteringParams
from reqcluster.models import AuditRow, ClusterRow, RunRow, SessionRow
from reqcluster.services import clustering, sessions
from reqcluster.services.assignments import reassign

from .test_svc_clustering import make


def test_reassign_moves_relabels_and_bumps_edit_seq():
    sid = make()
    clustering.start(sid, ClusteringParams(min_cluster_size=5))
    items, _ = sessions.requirements(sid, page_size=1000)
    first = items[0]
    other = next(i.cluster_id for i in items if i.cluster_id not in (first.cluster_id, -1))
    with session_scope() as s:
        run = s.get(RunRow, s.get(SessionRow, sid).current_run_id)
        before = run.edit_seq
        reassign(s, run, {first.id: -1}, action="test", actor="me")
    with session_scope() as s:
        run = s.get(RunRow, s.get(SessionRow, sid).current_run_id)
        assert run.edit_seq == before + 1
        sizes = {c.cluster_id: c.size for c in s.scalars(
            select(ClusterRow).where(ClusterRow.run_id == run.id))}
        assert -1 not in sizes and run.n_clusters == len(sizes)
        m = run.metrics
        assert m["n_clusters"] == run.n_clusters and m["noise_count"] == run.noise_count
        assert m["coverage"] == 1 - m["noise_rate"] and m["silhouette"] is None
        assert s.scalars(select(AuditRow).where(AuditRow.run_id == run.id)).one().actor == "me"
    items2, _ = sessions.requirements(sid, page_size=1000)
    moved = next(i for i in items2 if i.id == first.id)
    assert moved.cluster_id == -1 and moved.is_noise
    assert sessions.get(sid).noise_count == sum(i.is_noise for i in items2)
    assert other in sizes


def test_reassign_rejects_concurrent_edit():
    import pytest

    from reqcluster import errors

    sid = make()
    clustering.start(sid, ClusteringParams(min_cluster_size=5))
    rid = sessions.requirements(sid)[0][0].id
    with session_scope() as s:
        run = s.get(RunRow, s.get(SessionRow, sid).current_run_id)
        run_id, seen = run.id, run.edit_seq
    with session_scope() as s:  # another edit lands first
        reassign(s, s.get(RunRow, run_id), {rid: -1}, action="first")
    with pytest.raises(errors.Stale), session_scope() as s:
        run = s.get(RunRow, run_id)
        run.edit_seq = seen  # this caller loaded the run before the first edit
        reassign(s, run, {rid: 0}, action="second")


def _custom_labels(sid):
    with session_scope() as s:
        rid = s.get(SessionRow, sid).current_run_id
        rows = list(s.scalars(select(ClusterRow).where(ClusterRow.run_id == rid)))
        for r in rows:
            r.label = f"Custom {r.cluster_id} Topic"
        return {r.cluster_id: r.label for r in rows}


def _current_clusters(sid):
    with session_scope() as s:
        rid = s.get(SessionRow, sid).current_run_id
        return {c.cluster_id: (c.label, c.size) for c in s.scalars(
            select(ClusterRow).where(ClusterRow.run_id == rid))}


def test_reassign_keeps_custom_labels_and_refreshes_size():
    sid = make()
    clustering.start(sid, ClusteringParams(min_cluster_size=5))
    custom = _custom_labels(sid)
    items, _ = sessions.requirements(sid, page_size=1000)
    first = next(i for i in items if i.cluster_id != -1)
    before = _current_clusters(sid)
    with session_scope() as s:
        run = s.get(RunRow, s.get(SessionRow, sid).current_run_id)
        reassign(s, run, {first.id: -1}, action="test")
    after = _current_clusters(sid)
    assert {c: v[0] for c, v in after.items()} == {c: custom[c] for c in after}
    assert after[first.cluster_id][1] == before[first.cluster_id][1] - 1


def test_reassign_new_cluster_id_gets_keyword_label():
    sid = make()
    clustering.start(sid, ClusteringParams(min_cluster_size=5))
    custom = _custom_labels(sid)
    items, _ = sessions.requirements(sid, page_size=1000)
    first = next(i for i in items if i.cluster_id != -1)
    new_id = max(custom) + 1
    with session_scope() as s:
        run = s.get(RunRow, s.get(SessionRow, sid).current_run_id)
        reassign(s, run, {first.id: new_id}, action="test")
    assert _current_clusters(sid)[new_id][0] not in custom.values()


def test_recluster_keeps_custom_labels():
    from reqcluster.services import feedback
    sid = make()
    clustering.start(sid, ClusteringParams(min_cluster_size=5))
    custom = _custom_labels(sid)
    assert feedback.recluster(sid).status == "succeeded"
    after = _current_clusters(sid)
    assert after and all(after[c][0] == custom[c] for c in after if c in custom)
