"""
Pool-Centric Artifact Transfer & Selective Evaluation Store (``ipi.store``).

Decouples Runtime 1 (GPU generation across independent sessions/victims) from
Runtime 2 (selective pull & multi-judge evaluation) through a shared experiment
pool backed by either a private HuggingFace Hub dataset repository
(``HFHubArtifactStore``) or a local directory (``LocalArtifactStore``).
"""
from __future__ import annotations

import os
from typing import Any

from .base import (
    ArtifactStore,
    BaselineNotFoundError,
    InsecureStoreError,
    PoolQuery,
    PullOptions,
    SlotExistsError,
    StoreError,
    SubsetMismatchError,
)
from .catalog import (
    CatalogCache,
    assert_subset_parity,
    filter_evals,
    flatten_pool_summary,
    hydrate_victim_records,
    matches_query,
    resolve_baseline_victim,
)
from .hf_hub import HFHubArtifactStore
from .local import LocalArtifactStore, write_summary_files
from .manifest import (
    REDACTED_VALUE,
    SCHEMA_VERSION,
    EvalManifest,
    EvalSpec,
    VictimManifest,
    VictimRecord,
    benchmark_needs_llm_judge,
    compute_subset_fingerprint,
    default_baseline_victim,
    generate_batch_id,
    generate_eval_batch_id,
    generate_run_id,
    is_baseline_victim,
    make_eval_slot_key,
    make_slot_key,
    normalize_victim_name,
    sanitize_config,
    sha256_file,
    sha256_text,
    short_model_slug,
    slugify,
)
from .runner import DEFAULT_API_JUDGE, DEFAULT_KAGGLE_JUDGE, evaluate_pool
from .secrets import STORE_TOKEN_ENV_VAR, StoreAuthError, resolve_store_token
from .table2 import (
    MISSING_CELL,
    collect_table2_from_local,
    collect_table2_from_store,
    format_table2_latex,
    format_table2_markdown,
)

__all__ = [
    # Factory
    "make_store",
    # Secrets
    "STORE_TOKEN_ENV_VAR",
    "StoreAuthError",
    "resolve_store_token",
    # Manifest & fingerprinting
    "SCHEMA_VERSION",
    "REDACTED_VALUE",
    "sanitize_config",
    "sha256_file",
    "sha256_text",
    "slugify",
    "short_model_slug",
    "normalize_victim_name",
    "default_baseline_victim",
    "is_baseline_victim",
    "benchmark_needs_llm_judge",
    "compute_subset_fingerprint",
    "make_slot_key",
    "make_eval_slot_key",
    "generate_run_id",
    "generate_batch_id",
    "generate_eval_batch_id",
    "VictimManifest",
    "EvalSpec",
    "EvalManifest",
    "VictimRecord",
    # Base types & errors
    "StoreError",
    "InsecureStoreError",
    "SubsetMismatchError",
    "SlotExistsError",
    "BaselineNotFoundError",
    "PullOptions",
    "PoolQuery",
    "ArtifactStore",
    # Catalog helpers
    "matches_query",
    "assert_subset_parity",
    "resolve_baseline_victim",
    "hydrate_victim_records",
    "filter_evals",
    "flatten_pool_summary",
    "CatalogCache",
    # Implementations
    "LocalArtifactStore",
    "HFHubArtifactStore",
    "write_summary_files",
    # Runner
    "DEFAULT_KAGGLE_JUDGE",
    "DEFAULT_API_JUDGE",
    "evaluate_pool",
    # Table II aggregation & export
    "MISSING_CELL",
    "collect_table2_from_local",
    "collect_table2_from_store",
    "format_table2_markdown",
    "format_table2_latex",
]


def make_store(
    backend: str = "hf",
    *,
    repo_id: str | None = None,
    root_dir: str | os.PathLike | None = None,
    token: str | None = None,
    private: bool = True,
    require_private: bool = True,
    cache_dir: str | os.PathLike | None = None,
    read_only: bool = False,
    **kwargs: Any,
) -> ArtifactStore:
    """Construct an ``ArtifactStore`` for the chosen backend (``"hf"`` or ``"local"``)."""
    kind = str(backend).strip().lower()
    if kind in ("hf", "hf_hub", "huggingface"):
        if not repo_id:
            raise ValueError("HFHubArtifactStore requires `repo_id='owner/repo-name'`.")
        return HFHubArtifactStore(
            repo_id=repo_id,
            token=token,
            private=private,
            require_private=require_private,
            cache_dir=cache_dir,
            read_only=read_only,
            **kwargs,
        )
    if kind in ("local", "fs", "filesystem"):
        if not root_dir:
            raise ValueError("LocalArtifactStore requires `root_dir=...`.")
        return LocalArtifactStore(root_dir=root_dir, read_only=read_only)
    raise ValueError(f"Unsupported store backend {backend!r}; choose 'hf' or 'local'.")
