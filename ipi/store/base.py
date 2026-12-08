"""
Abstract store interface, query/pull option dataclasses, and domain exceptions.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .manifest import EvalManifest, VictimManifest, VictimRecord

__all__ = [
    "StoreError",
    "InsecureStoreError",
    "SubsetMismatchError",
    "SlotExistsError",
    "BaselineNotFoundError",
    "PullOptions",
    "PoolQuery",
    "ArtifactStore",
]


class StoreError(RuntimeError):
    """Base error for artifact store operations."""


class InsecureStoreError(StoreError):
    """Raised when a remote store repository violates private-access requirements."""


class SubsetMismatchError(StoreError):
    """Raised when two victims in the same pool slot have different dataset subset fingerprints."""


class SlotExistsError(StoreError):
    """Raised when pushing to a completed victim slot with ``overwrite=False`` and ``resume=False``."""


class BaselineNotFoundError(StoreError):
    """Raised when a required paired baseline victim cannot be found in the pool."""


@dataclass
class PullOptions:
    """Selective download options for ``ArtifactStore.pull_victim``."""

    include_artifacts: bool = True
    include_traces: bool = False
    include_logs: bool = False
    include_raw_config: bool = False
    verify_checksums: bool = True


@dataclass
class PoolQuery:
    """Declarative filter for selecting victims inside an experiment pool."""

    experiment_id: str
    batch_id: str | None = None
    run_ids: Sequence[str] | None = None
    slot_keys: Sequence[str] | None = None
    models: str | Sequence[str] | None = None
    victims: str | Sequence[str] | None = None
    attacks: str | Sequence[str] | None = None
    benchmarks: str | Sequence[str] | None = None
    seeds: int | Sequence[int] | None = None
    tags: Sequence[str] | None = None
    status: str | Sequence[str] = ("completed",)
    unjudged_only: bool = False
    needs_llm_judge: bool | None = None


class ArtifactStore(ABC):
    """Abstract pool-centric artifact store for decoupled generation and evaluation."""

    @abstractmethod
    def push_victim(
        self,
        local_dir: str | os.PathLike,
        manifest: VictimManifest,
        *,
        include_traces: bool = True,
        include_logs: bool = True,
        overwrite: bool = False,
        resume: bool = False,
    ) -> VictimManifest:
        """Upload/copy one victim generation directory and register its catalog stub."""

    def push_victims_batch(
        self,
        items: Sequence[tuple[str | os.PathLike, VictimManifest]],
        *,
        include_traces: bool = True,
        include_logs: bool = True,
        overwrite: bool = False,
        resume: bool = False,
    ) -> list[VictimManifest]:
        """Push multiple victim generations. Subclasses may override to batch atomically."""
        return [
            self.push_victim(
                local_dir,
                manifest,
                include_traces=include_traces,
                include_logs=include_logs,
                overwrite=overwrite,
                resume=resume,
            )
            for local_dir, manifest in items
        ]

    @abstractmethod
    def list_victims(
        self,
        query: PoolQuery,
        *,
        eval_id: str | None = None,
    ) -> list[VictimRecord]:
        """List victims matching ``query``, hydrated with all available ``EvalManifest``s."""

    @abstractmethod
    def get_victim_manifest(
        self,
        experiment_id: str,
        slot_key: str,
    ) -> VictimManifest | None:
        """Fetch a single victim's manifest by ``slot_key``, or ``None`` if absent."""

    @abstractmethod
    def pull_victim(
        self,
        manifest: VictimManifest,
        dest_dir: str | os.PathLike,
        *,
        options: PullOptions | None = None,
    ) -> Path:
        """Selectively pull a victim's files into ``dest_dir`` according to ``options``."""

    @abstractmethod
    def list_evals(
        self,
        experiment_id: str,
        *,
        eval_id: str | None = None,
        judge_models: str | Sequence[str] | None = None,
    ) -> list[EvalManifest]:
        """List evaluation manifests in ``experiment_id``, optionally filtered by ``eval_id`` or ``judge_models``."""

    @abstractmethod
    def has_eval(
        self,
        experiment_id: str,
        eval_slot_key: str,
        eval_id: str,
        *,
        input_sha256: Mapping[str, str] | None = None,
    ) -> bool:
        """Return True if a completed evaluation exists for ``(eval_slot_key, eval_id)`` matching ``input_sha256``."""

    @abstractmethod
    def push_eval(
        self,
        local_dir: str | os.PathLike,
        eval_manifest: EvalManifest,
        *,
        overwrite: bool = False,
    ) -> EvalManifest:
        """Upload/copy one evaluation output directory and register its catalog stub."""

    @abstractmethod
    def push_evals_batch(
        self,
        items: Sequence[tuple[str | os.PathLike, EvalManifest]],
        *,
        eval_batch_id: str | None = None,
        summary_rows: Sequence[Mapping[str, Any]] | None = None,
        overwrite: bool = False,
    ) -> list[EvalManifest]:
        """Push a batch of evaluations plus optional consolidated summary report."""

    @abstractmethod
    def pull_eval(
        self,
        eval_manifest: EvalManifest,
        dest_dir: str | os.PathLike,
        *,
        verify_checksums: bool = True,
    ) -> Path:
        """Pull all output files for one ``EvalManifest`` into ``dest_dir``."""

    @abstractmethod
    def load_pool_summary(
        self,
        experiment_id: str,
        *,
        eval_ids: str | Sequence[str] | None = None,
        judge_models: str | Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Load consolidated summary rows across all (or filtered) judges in the pool."""

    @abstractmethod
    def compact_catalog(self, experiment_id: str) -> dict[str, Any]:
        """Build/refresh a consolidated catalog index JSON for ``experiment_id``."""
