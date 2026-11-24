"""Domain types shared across layers."""
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal

import numpy as np
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

ProviderName = Literal["mock", "openai", "local"]
EmbeddingMode = Literal["base", "enriched", "hybrid"]
JobKind = Literal["cluster", "recluster", "enrich", "suggest", "dependencies"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
SessionStatus = Literal["uploaded", "queued", "running", "done", "error"]

NOISE: int = -1

# SQLite integers are signed 64-bit; reject anything larger at the HTTP boundary (422, not 500).
# INTEGER columns are 32-bit on Postgres (64-bit on SQLite): validate to the narrower range
DB_INT_MAX = 2**31 - 1
DbId = Annotated[int, Field(ge=1, le=DB_INT_MAX)]
ClusterRef = Annotated[int, Field(ge=-1, le=DB_INT_MAX)]  # -1 = noise
# Postgres text cannot hold NUL bytes (SQLite can): strip them from any user text at the boundary
SafeText = Annotated[str, AfterValidator(lambda v: v.replace("\x00", ""))]


class RequirementIn(BaseModel):
    req_id: str
    text: str
    ordinal: int
    attributes: dict[str, str] = {}


class ClusteringParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clusterer: Literal["hdbscan", "ward", "llm"] = Field(
        default="hdbscan",
        description="ward: ward linkage draws the groups (silhouette-chosen k) while HDBSCAN "
                    "still flags outliers; better on large mixed-domain sets, worse on uav2k. "
                    "llm: an LLM proposes topics and labels at most 200 requirements, the rest "
                    "are inferred from them (needs an LLM provider; best on sets with "
                    "ambiguous themes).")
    min_cluster_size: int | None = Field(default=None, ge=2)  # None = auto
    min_samples: int = Field(default=3, ge=1)
    sim_threshold: float | None = Field(default=None, ge=0.0, le=1.0)  # None = per-model default
    top_k: int = Field(default=10, ge=1)
    embedding_mode: EmbeddingMode = "base"
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    enable_embedding_comparison: bool = False
    run_ablation: bool = False


class ClusterInfo(BaseModel):
    cluster_id: int
    size: int
    label: str
    keywords: list[str]


@dataclass
class ClusteringResult:
    labels: np.ndarray  # int64
    probabilities: np.ndarray  # float32
    x10: np.ndarray  # float32
    xy: np.ndarray  # float32 (N, 2)
    clusters: list[ClusterInfo]
    edges: list[tuple[int, int, float]]
    warnings: list[str]
    durations: dict[str, float]


class Job(BaseModel):
    id: str
    session_id: int
    kind: JobKind
    status: JobStatus
    progress: float
    step: str
    message: str | None
    result: dict | None
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
