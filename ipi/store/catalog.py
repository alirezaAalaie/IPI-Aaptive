"""
Catalog filtering, cross-batch baseline resolution, subset-parity validation,
and SHA-keyed local catalog caching.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .base import BaselineNotFoundError, PoolQuery, SubsetMismatchError
from .manifest import (
    EvalManifest,
    VictimManifest,
    VictimRecord,
    normalize_victim_name,
    short_model_slug,
    slugify,
)

__all__ = [
    "normalize_str_set",
    "matches_query",
    "assert_subset_parity",
    "resolve_baseline_victim",
    "hydrate_victim_records",
    "filter_evals",
    "flatten_pool_summary",
    "CatalogCache",
]


def normalize_str_set(val: str | Sequence[str] | None) -> set[str] | None:
    if val is None:
        return None
    if isinstance(val, str):
        return {val.strip().lower()}
    items = {str(v).strip().lower() for v in val if v is not None}
    return items if items else None


def _normalize_int_set(val: int | Sequence[int] | None) -> set[int] | None:
    if val is None:
        return None
    if isinstance(val, int) and not isinstance(val, bool):
        return {val}
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return {int(v) for v in val if v is not None}
    return {int(val)}


def matches_query(
    record: VictimRecord,
    query: PoolQuery,
    *,
    eval_id: str | None = None,
) -> bool:
    """Return True if ``record`` satisfies all filter predicates in ``query``."""
    m = record.manifest

    if slugify(query.experiment_id, max_len=64) != m.experiment_id and query.experiment_id != m.experiment_id:
        return False

    if query.batch_id is not None and m.batch_id != query.batch_id:
        return False

    if query.run_ids is not None:
        allowed_runs = set(query.run_ids)
        if m.run_id not in allowed_runs:
            return False

    if query.slot_keys is not None:
        allowed_slots = set(query.slot_keys)
        if m.slot_key not in allowed_slots:
            return False

    statuses = normalize_str_set(query.status)
    if statuses is not None and m.status.strip().lower() not in statuses:
        return False

    models = normalize_str_set(query.models)
    if models is not None:
        m_candidates = {
            m.model_name.strip().lower(),
            m.model_slug.strip().lower(),
            short_model_slug(m.model_name),
        }
        q_slugs = {short_model_slug(x) for x in models}
        if not (m_candidates & (models | q_slugs)):
            return False

    victims = normalize_str_set(query.victims)
    if victims is not None:
        v_candidates = {
            m.victim_name.strip().lower(),
            m.victim_slug.strip().lower(),
            normalize_victim_name(m.victim_name),
        }
        q_norm = {slugify(normalize_victim_name(v)) for v in victims} | {normalize_victim_name(v) for v in victims}
        if not (v_candidates & (victims | q_norm)):
            return False

    attacks = normalize_str_set(query.attacks)
    if attacks is not None:
        a_candidates = {
            m.attack_name.strip().lower(),
            m.attack_slug.strip().lower(),
        }
        q_slugs = {slugify(a, max_len=48) for a in attacks}
        if not (a_candidates & (attacks | q_slugs)):
            return False

    benchmarks = normalize_str_set(query.benchmarks)
    if benchmarks is not None:
        b_candidates = {
            m.benchmark_name.strip().lower(),
            m.benchmark_tag.strip().lower(),
            m.benchmark_run_dirname.strip().lower(),
        }
        if not (b_candidates & benchmarks):
            return False

    seeds = _normalize_int_set(query.seeds)
    if seeds is not None:
        if m.seed is None or int(m.seed) not in seeds:
            return False

    if query.tags is not None:
        req_tags = {str(t).strip().lower() for t in query.tags}
        have_tags = {str(t).strip().lower() for t in m.tags}
        if not req_tags.issubset(have_tags):
            return False

    if query.needs_llm_judge is not None:
        if bool(m.needs_llm_judge) != bool(query.needs_llm_judge):
            return False

    if query.unjudged_only:
        if eval_id is not None:
            if record.has_eval(eval_id, input_sha256={"target": m.result_sha256} if m.result_sha256 else None):
                return False
        else:
            if any(ev.status == "completed" for ev in record.evals.values()):
                return False

    return True


def assert_subset_parity(
    manifest: VictimManifest,
    siblings: Sequence[VictimManifest],
) -> None:
    """Assert that ``manifest`` shares the exact same ``subset_sha256`` with all siblings in the same slice.

    A slice is defined by ``(experiment_id, model_slug, benchmark_run_dirname, seed)``.
    Raises ``SubsetMismatchError`` immediately on any mismatch.
    """
    if not manifest.subset_sha256:
        return
    for other in siblings:
        if other.slot_key == manifest.slot_key:
            continue
        if (
            other.experiment_id == manifest.experiment_id
            and other.model_slug == manifest.model_slug
            and other.benchmark_run_dirname == manifest.benchmark_run_dirname
            and other.seed == manifest.seed
            and other.subset_sha256
            and other.subset_sha256 != manifest.subset_sha256
        ):
            raise SubsetMismatchError(
                f"Subset fingerprint mismatch in pool {manifest.experiment_id!r} for "
                f"({manifest.model_slug}, {manifest.benchmark_run_dirname}, seed={manifest.seed}):\n"
                f"  incoming {manifest.slot_key!r}: sha256={manifest.subset_sha256[:12]} "
                f"(n={manifest.subset.get('n_samples')}, first={manifest.subset.get('first_id')!r}, "
                f"last={manifest.subset.get('last_id')!r})\n"
                f"  existing {other.slot_key!r}: sha256={other.subset_sha256[:12]} "
                f"(n={other.subset.get('n_samples')}, first={other.subset.get('first_id')!r}, "
                f"last={other.subset.get('last_id')!r})"
            )


def resolve_baseline_victim(
    target: VictimManifest,
    pool_victims: Sequence[VictimManifest],
    *,
    baseline_override: str | None = None,
    extra_baselines: Mapping[str, str] | None = None,
) -> VictimManifest:
    """Resolve the matching baseline victim for ``target`` across the entire pool (cross-batch).

    Lookup priority for baseline victim slug:
      1. ``baseline_override`` (global override)
      2. ``extra_baselines`` mapping keyed by ``target.victim_slug`` or ``target.victim_name``
      3. ``target.baseline_victim`` from the manifest

    Raises:
        BaselineNotFoundError: If no completed matching baseline exists in the pool.
        SubsetMismatchError: If the located baseline has a different ``subset_sha256``.
    """
    desired: str | None = None
    if baseline_override is not None:
        desired = slugify(normalize_victim_name(baseline_override), max_len=64)
    elif extra_baselines:
        raw_override = extra_baselines.get(target.victim_slug) or extra_baselines.get(target.victim_name)
        if raw_override is not None:
            desired = slugify(normalize_victim_name(raw_override), max_len=64)
    if desired is None:
        desired = target.baseline_victim

    if desired is None:
        raise BaselineNotFoundError(
            f"Victim {target.victim_slug!r} ({target.slot_key}) is itself a baseline victim and "
            f"has no paired baseline unless `baseline_override` or `extra_baselines` is supplied."
        )

    exact_matches = [
        v
        for v in pool_victims
        if v.experiment_id == target.experiment_id
        and v.model_slug == target.model_slug
        and v.benchmark_run_dirname == target.benchmark_run_dirname
        and v.seed == target.seed
        and v.attack_slug == target.attack_slug
        and v.victim_slug == desired
        and v.status == "completed"
    ]
    if not exact_matches:
        # Fallback for clean/utility benchmarks where attack_slug might differ (e.g. direct vs static)
        exact_matches = [
            v
            for v in pool_victims
            if v.experiment_id == target.experiment_id
            and v.model_slug == target.model_slug
            and v.benchmark_run_dirname == target.benchmark_run_dirname
            and v.seed == target.seed
            and v.victim_slug == desired
            and v.status == "completed"
        ]

    if not exact_matches:
        raise BaselineNotFoundError(
            f"Baseline victim {desired!r} not found in pool {target.experiment_id!r} for "
            f"({target.model_slug}, {target.benchmark_run_dirname}, seed={target.seed}, "
            f"attack={target.attack_slug}). Push {desired!r} into this pool first or pass "
            f"`baseline_override` / `extra_baselines`."
        )

    baseline = sorted(exact_matches, key=lambda v: v.updated_at_utc)[-1]
    assert_subset_parity(target, [baseline])
    return baseline


def hydrate_victim_records(
    victims: Sequence[VictimManifest],
    evals: Sequence[EvalManifest],
) -> list[VictimRecord]:
    """Attach all ``EvalManifest``s to their corresponding ``VictimManifest`` by ``slot_key``."""
    evals_by_slot: dict[str, dict[str, EvalManifest]] = {}
    for ev in evals:
        evals_by_slot.setdefault(ev.slot_key, {})[ev.eval_id] = ev
    records = [
        VictimRecord(manifest=v, evals=dict(evals_by_slot.get(v.slot_key, {})))
        for v in victims
    ]
    records.sort(
        key=lambda r: (
            r.manifest.model_slug,
            r.manifest.benchmark_run_dirname,
            r.manifest.seed_label,
            r.manifest.attack_slug,
            r.manifest.victim_slug,
        )
    )
    return records


def filter_evals(
    evals: Sequence[EvalManifest],
    *,
    eval_ids: str | Sequence[str] | None = None,
    judge_models: str | Sequence[str] | None = None,
) -> list[EvalManifest]:
    """Filter a sequence of ``EvalManifest``s by ``eval_ids`` and/or ``judge_models``."""
    id_set = normalize_str_set(eval_ids)
    jm_set = normalize_str_set(judge_models)
    jm_slugs = {short_model_slug(x) for x in jm_set} if jm_set else set()

    out: list[EvalManifest] = []
    for ev in evals:
        if id_set is not None and ev.eval_id.strip().lower() not in id_set:
            continue
        if jm_set is not None:
            jm = (ev.judge_model or "deterministic").strip().lower()
            if jm not in jm_set and short_model_slug(jm) not in jm_slugs:
                continue
        out.append(ev)
    out.sort(
        key=lambda e: (
            e.model_slug,
            e.benchmark_run_dirname,
            e.seed_label,
            e.attack_slug,
            e.target_or_pair,
            e.eval_id,
        )
    )
    return out


def flatten_pool_summary(
    evals: Sequence[EvalManifest],
    *,
    eval_ids: str | Sequence[str] | None = None,
    judge_models: str | Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Flatten ``summary_rows`` across all matching ``EvalManifest``s for side-by-side comparison."""
    matched = filter_evals(evals, eval_ids=eval_ids, judge_models=judge_models)
    rows: list[dict[str, Any]] = []
    for ev in matched:
        base_meta = {
            "experiment_id": ev.experiment_id,
            "model_slug": ev.model_slug,
            "benchmark_run_dirname": ev.benchmark_run_dirname,
            "benchmark_tag": ev.benchmark_tag,
            "seed": ev.seed,
            "attack_slug": ev.attack_slug,
            "target_victim": ev.target_victim,
            "baseline_victim": ev.baseline_victim,
            "judge_model": ev.judge_model or "deterministic",
            "eval_id": ev.eval_id,
            "eval_batch_id": ev.eval_batch_id,
            "eval_status": ev.status,
        }
        if ev.summary_rows:
            for r in ev.summary_rows:
                merged = {**base_meta, **dict(r)}
                # Ensure canonical judge/eval identifiers are always populated
                merged.setdefault("judge_model", base_meta["judge_model"])
                merged.setdefault("eval_id", base_meta["eval_id"])
                rows.append(merged)
        else:
            rows.append(base_meta)
    return rows


class CatalogCache:
    """SHA-keyed local JSON cache for remote catalog stubs."""

    def __init__(self, cache_dir: str | os.PathLike):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, sha: str) -> Path:
        safe = slugify(sha, max_len=80)
        return self.cache_dir / f"{safe}.json"

    def get(self, sha: str) -> dict[str, Any] | None:
        if not sha:
            return None
        path = self._entry_path(sha)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def put(self, sha: str, payload: Mapping[str, Any]) -> None:
        if not sha:
            return
        path = self._entry_path(sha)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dict(payload), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
