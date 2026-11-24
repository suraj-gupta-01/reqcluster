"""Clustering job: embed, reduce, cluster, then persist one revision in a single transaction."""
import importlib.metadata as md
import json
from dataclasses import asdict

import numpy as np
from pydantic import BaseModel
from sqlalchemy import delete, func, insert, select, update

from reqcluster import embeddings
from reqcluster.config import get_settings
from reqcluster.db import session_scope
from reqcluster.domain import ClusteringParams, Job
from reqcluster import errors
from reqcluster.errors import Invalid, NotFound
from reqcluster.llm import topics as topics_mod
from reqcluster.llm.gateway import effective_provider, get_gateway
from reqcluster.jobs import JobContext, get_runner
from reqcluster.ml import analysis, metrics, pipeline
from reqcluster.models import (
    AssignmentRow,
    ClusterRow,
    ConstraintRow,
    FeedbackRow,
    RequirementRow,
    RunRow,
    SessionRow,
)
from reqcluster.services import enrichment
from reqcluster import runfiles
from reqcluster.texts import TEXT_VERSION

KEEP_RUNS = 5
WARD_MAX = 20000
CLASSIFY_SAMPLE = 200


class ClusteringSummary(BaseModel):
    run_id: int
    revision: int
    n_clusters: int
    noise_count: int
    warnings: list[str]
    durations: dict
    metrics: dict


def start(sid: int, params: ClusteringParams) -> Job:
    if params.clusterer == "llm" and effective_provider(get_settings()) == "mock":
        raise Invalid("LLM topics need an LLM provider: start Ollama with the configured model, or set REQCLUSTER_LLM_PROVIDER to local "
                          "or openai")
    if params.clusterer == "ward":  # linkage builds an O(n^2) pdist: 4.9 GB at 35k requirements
        with session_scope() as s:
            n = s.scalar(select(func.count()).select_from(RequirementRow)
                         .where(RequirementRow.session_id == sid))
        if n > WARD_MAX:
            raise Invalid(f"ward supports at most {WARD_MAX} requirements ({n} given); use hdbscan")
    if params.embedding_mode != "base":
        enrichment.texts_for_mode(sid, params.embedding_mode)  # 404 / fail fast (409) if incomplete
    else:
        with session_scope() as s:
            if s.get(SessionRow, sid) is None:
                raise NotFound(f"session {sid} not found")
    return get_runner().submit("cluster", sid, lambda ctx: _run(ctx, sid, params),
                               params.model_dump())


def current_provenance(llm: dict | None = None) -> dict:
    """What produces a run's results: embedder, text builder, code and library versions."""
    emb = embeddings.get_embedder()

    def ver(pkg):
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None
    libs = {p: v for p in ("numpy", "scikit-learn", "umap-learn", "hdbscan", "sentence-transformers",
                           "torch") if (v := ver(p))}
    return {"embedding": {"model": emb.name, "revision": getattr(emb, "revision", None),
                          "device": getattr(emb, "device", None),
                          "backend": type(emb).__name__},
            "text_version": TEXT_VERSION, "code": ver("reqcluster") or "unknown",
            "libs": libs, "llm": llm}


def run_embeddings(sid: int, run: RunRow, warnings: list[str] | None = None) -> np.ndarray:
    """Embeddings of the run's requirements (ordinal order) in the space it was clustered in."""
    mode = (run.params or {}).get("embedding_mode", "base")
    try:
        texts = enrichment.texts_for_mode(sid, mode)
    except errors.Conflict:
        texts = enrichment.texts_for_mode(sid, "base")
        if warnings is not None:
            warnings.append(f"Enrichment is incomplete: used base text embeddings, not {mode}.")
    used = (run.params or {}).get("embedding_model")
    if warnings is not None and used and used != embeddings.get_embedder().name:
        warnings.append(f"Run was clustered with {used}; the current embedding model is "
                        f"{embeddings.get_embedder().name}. Similarities may not match the run.")
    prov = run.provenance or {}
    if warnings is not None and prov:
        cur = current_provenance()
        if prov.get("text_version") != cur["text_version"]:
            warnings.append("Run was clustered with a different text preparation version; "
                            "similarities may not match the run.")
        old_rev = (prov.get("embedding") or {}).get("revision")
        if old_rev and old_rev != cur["embedding"]["revision"]:
            warnings.append(f"Run was clustered with embedding revision {old_rev}; the current "
                            f"revision is {cur['embedding']['revision']}. Similarities may not match the run.")
    return embeddings.embed(texts)


def next_cluster_id(s, run: RunRow) -> int:
    """Fresh cluster id, never one the run has used before (merged-away ids stay retired)."""
    live = s.scalar(select(func.max(ClusterRow.cluster_id)).where(ClusterRow.run_id == run.id))
    run.max_cluster_id = max(run.max_cluster_id, live if live is not None else -1) + 1
    return run.max_cluster_id


def _run(ctx: JobContext, sid: int, params: ClusteringParams) -> ClusteringSummary:
    settings = get_settings()
    with session_scope() as s:
        rows = s.execute(select(RequirementRow.id, RequirementRow.text)
                         .where(RequirementRow.session_id == sid)
                         .order_by(RequirementRow.ordinal)).all()
    req_ids = [r[0] for r in rows]
    texts = [r[1] for r in rows]

    # enriched/hybrid change only what is embedded; keywords and the graph keep the raw text
    embed_texts = enrichment.texts_for_mode(sid, params.embedding_mode)  # same text run_embeddings uses
    ctx.progress(0.05, "embedding")
    emb = embeddings.embed(
        embed_texts, progress=lambda done, total: ctx.progress(0.05 + 0.55 * done / max(total, 1),
                                                         "embedding"))
    ctx.check_cancel()
    seed = params.seed if params.seed is not None else settings.seed
    llm_warnings: list[str] = []
    use_llm = params.clusterer == "llm"
    res = pipeline.run(emb, texts, params.model_copy(update={"clusterer": "hdbscan"})
                       if use_llm else params, seed=seed, threads=settings.threads,
                       progress=lambda frac, step: ctx.progress(0.6 + 0.35 * frac, step),
                       relabel=_llm_relabel(ctx, texts, emb, seed, llm_warnings) if use_llm else None)
    res.warnings.extend(llm_warnings)
    ctx.check_cancel()
    # duplicate rows would inflate silhouette
    _, first = np.unique(np.round(emb, 4), axis=0, return_index=True)
    m = metrics.compute(res.labels[first], res.x10[first], seed)

    edges = [[req_ids[i], req_ids[j], float(w)] for i, j, w in res.edges]
    reports = _reports(ctx, sid, params, texts, emb, res, seed, settings.threads)
    llm = None
    if use_llm:
        prov = effective_provider(settings)
        llm = {"provider": prov, "model": settings.local_llm_model if prov == "local" else settings.llm_model,
               "prompts": {"taxonomy": topics_mod.TAXONOMY_PROMPT_VERSION,
                           "classify": topics_mod.CLASSIFY_PROMPT_VERSION}}
    rid, revision = persist_run(sid, "cluster",
                                {**params.model_dump(), "seed": seed, "embedding_model": embeddings.get_embedder().name}, req_ids, res.labels,
                                res.probabilities, res.x10, res.xy, res.clusters, edges, m,
                                res.warnings, res.durations, reports=reports,
                                provenance=current_provenance(llm))
    return ClusteringSummary(run_id=rid, revision=revision, n_clusters=len(res.clusters),
                             noise_count=int((res.labels == -1).sum()), warnings=res.warnings,
                             durations=res.durations, metrics=m)


def _llm_relabel(ctx, texts, emb, seed, warnings):
    def relabel(labels, _x10):
        gw = get_gateway()
        topics = topics_mod.discover(gw, texts, seed=seed)
        if topics is None:
            warnings.append("LLM topics unavailable: used hdbscan clusters")
            return None
        ctx.progress(0.6, "classifying")
        # evidence (exp/llm_propagate.py): LLM on 200 spread rows + classifier loses <=.004 ARI
        # vs LLM on every row; filling LLM-unassigned rows the same way changes ARI by -.002
        idx = topics_mod.spread_sample(emb, CLASSIFY_SAMPLE)
        lab_s = topics_mod.classify(
            gw, [texts[i] for i in idx], topics,
            progress=lambda done, total: ctx.progress(0.6 + 0.35 * done / max(total, 1),
                                                      "classifying"))
        if not (lab_s >= 0).any():
            warnings.append("LLM topics: classification failed: used hdbscan clusters")
            return None
        missed = int((lab_s < 0).sum())
        if missed:
            warnings.append(f"LLM topics: {missed} of {len(idx)} sampled requirement(s) were not "
                            "classified by the LLM; their topic was inferred from similar "
                            "requirements")
        lab = topics_mod.propagate(emb, idx, lab_s)
        used = sorted(set(lab[lab >= 0].tolist()))
        return lab, {i: topics[i].name for i in used}
    return relabel


def _reports(ctx, sid, params, texts, emb, res, seed, threads) -> dict:
    if not (params.enable_embedding_comparison or params.run_ablation):
        return {}
    try:
        enriched = enrichment.texts_for_mode(sid, "enriched")
    except errors.Conflict:
        res.warnings.append("Embedding comparison/ablation skipped: enrichment is incomplete.")
        return {}
    out = {}
    if params.enable_embedding_comparison:
        ctx.progress(0.96, "embedding comparison")
        base = emb if params.embedding_mode == "base" else embeddings.embed(
            enrichment.texts_for_mode(sid, "base"))
        cmp = analysis.compare_embeddings(base, embeddings.embed(enriched),
                                          labels_base=res.labels, seed=seed)
        out["embedding_comparison"] = asdict(cmp)
    if params.run_ablation:
        ctx.progress(0.98, "ablation")
        p = params.model_copy(update={"embedding_mode": "enriched"}) \
            if params.embedding_mode == "base" else params
        out["ablation_report"] = asdict(analysis.run_ablation(
            enrichment.texts_for_mode(sid, "base"), enriched, p, embeddings.embed, seed, threads,
            main=(params.embedding_mode, emb, res)))
    return json.loads(json.dumps(out, default=float))  # numpy scalars / int keys -> JSON-safe


def persist_run(sid, kind, params, req_ids, labels, probabilities, x10, xy, clusters, edges,
                metrics, warnings, durations, constraints=(), reports=None,
                provenance: dict | None = None) -> tuple[int, int]:
    """Write one new revision (rows + npz + carried constraints), make it current, prune old
    runs. One transaction, so a crash can never leave a constrained run without its constraints."""
    n_noise = int((labels == -1).sum())
    name = None
    try:
        with session_scope() as s:
            revision = (s.scalar(select(func.max(RunRow.revision)).where(RunRow.session_id == sid))
                        or 0) + 1
            prev_max = -1  # a fresh cluster run drops feedback; others must not reissue retired ids
            if kind != "cluster":
                prev = s.scalar(select(RunRow.max_cluster_id).where(
                    RunRow.session_id == sid, RunRow.revision == revision - 1))
                prev_max = -1 if prev is None else prev  # not `or -1`: id 0 is a valid max
            run = RunRow(session_id=sid, revision=revision, kind=kind, params=params,
                         metrics=metrics, warnings=warnings, durations=durations,
                         reports=reports or {}, provenance=provenance or current_provenance(), n_clusters=len(clusters), noise_count=n_noise,
                         max_cluster_id=max(prev_max, int(labels.max()) if len(labels) else -1))
            s.add(run)
            s.flush()
            rid = run.id
            s.execute(insert(AssignmentRow), [
                {"run_id": rid, "requirement_id": req_ids[i], "cluster_id": int(labels[i]),
                 "probability": float(probabilities[i]), "x": float(xy[i, 0]), "y": float(xy[i, 1])}
                for i in range(len(req_ids))
            ])
            if clusters:
                s.execute(insert(ClusterRow), [
                    {"run_id": rid, "cluster_id": c.cluster_id, "size": c.size, "label": c.label,
                     "keywords": c.keywords} for c in clusters])
            if constraints:
                s.execute(insert(ConstraintRow), [
                    {"run_id": rid, "a_id": a, "b_id": b, "kind": k, "feedback_id": f}
                    for a, b, k, f in constraints])
                # the feedback behind carried constraints follows them: review/reject act on the
                # current run only, and pruning the old run would orphan the constraints
                fids = {f for *_, f in constraints if f is not None}
                if fids:
                    s.execute(update(FeedbackRow).where(FeedbackRow.id.in_(fids))
                              .values(run_id=rid))
            name = run.artifact = runfiles.write(
                x10=x10, xy=xy, probabilities=probabilities,
                edges=np.asarray(edges, dtype=np.float64).reshape(-1, 3))
            s.get(SessionRow, sid).current_run_id = rid
            old = list(s.execute(select(RunRow.id, RunRow.artifact).where(RunRow.session_id == sid)
                                 .order_by(RunRow.revision.desc()).offset(KEEP_RUNS)))
            if old:
                s.execute(delete(RunRow).where(RunRow.id.in_([r[0] for r in old])))
    except BaseException:
        if name is not None:  # the npz was written for a run the DB rolled back
            runfiles.unlink([name])
        raise
    runfiles.unlink([r[1] for r in old])
    return rid, revision
