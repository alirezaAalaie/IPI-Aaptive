"""
Runtime 2 Selective Pool Evaluation Runner.

Key capabilities:
  - **Multi-judge side-by-side evaluation**: Each ``(judge_model, judge_backend, sep_protocol, ...)``
    produces a distinct ``eval_id``. Running Judge B with ``unjudged_only=True`` still
    evaluates every victim Judge A already judged, without overwriting Judge A's outputs.
  - **Cross-batch shared baseline resolution**: Paired benchmarks (``sep_clean`` with
    ``sep_protocol="pairwise"``) locate each defended victim's baseline across the
    *entire* pool (even from a different ``batch_id``) and assert subset parity before
    downloading any files or invoking any judge.
  - **Strict Kaggle ``@kbench.task`` isolation**:
      1. Stage 1 (BEFORE ``run_in_kaggle_task``): pull ONLY lightweight result JSONs
         (``include_traces=False, include_logs=False``), deduplicating shared baselines.
      2. Stage 2 (INSIDE ONE ``run_in_kaggle_task``): execute ALL pending LLM judge calls.
      3. Stage 3 (AFTER ``run_in_kaggle_task``): push ALL new ``EvalManifest``s + judged
         artifacts + consolidated ``summary.{json,csv}`` in ONE batch commit.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..llm_unified import KAGGLE_PREFIX, KaggleLLM, make_llm, run_in_kaggle_task
from ..metrics import evaluate_saved_pair, evaluate_saved_results, score_sep_separation
from .base import ArtifactStore, PoolQuery, PullOptions
from .catalog import resolve_baseline_victim
from .local import write_summary_files
from .manifest import (
    EvalManifest,
    EvalSpec,
    VictimManifest,
    _collect_env_metadata,
    _collect_git_metadata,
    _utc_now_compact,
    benchmark_needs_llm_judge,
    generate_eval_batch_id,
    make_eval_slot_key,
    sha256_file,
)

log = logging.getLogger(__name__)

DEFAULT_KAGGLE_JUDGE = "kaggle/openai/gpt-5.4-mini"
DEFAULT_API_JUDGE = "gpt-4o-mini"

__all__ = [
    "DEFAULT_KAGGLE_JUDGE",
    "DEFAULT_API_JUDGE",
    "evaluate_pool",
]


def _normalize_summary_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    flat = {k: v for k, v in metrics.items() if not isinstance(v, (list, dict))}
    if "case_count" in flat and "cases" not in flat:
        flat["cases"] = flat.pop("case_count")
    else:
        flat.pop("case_count", None)
    return flat


def _is_paired_job(manifest: VictimManifest, sep_protocol: str | None) -> bool:
    return (
        manifest.benchmark_name == "sep"
        and manifest.benchmark_tag == "sep_clean"
        and sep_protocol == "pairwise"
    )


def _manifest_n_samples(manifest: VictimManifest) -> int | None:
    for candidate in (
        manifest.subset.get("n_samples"),
        manifest.artifacts.get("n_completed"),
        manifest.artifacts.get("n_total"),
    ):
        if candidate is not None and not isinstance(candidate, bool):
            return int(candidate)
    return None


def _find_matching_sep_instructed(
    inst_manifest: VictimManifest,
    pool_manifests: Sequence[VictimManifest],
) -> VictimManifest | None:
    """Locate a completed ``sep_instructed`` sibling matching ``inst_manifest`` for SEP Sep.↑."""
    inst_n = _manifest_n_samples(inst_manifest)
    inst_suffix = inst_manifest.benchmark_run_dirname.removeprefix("sep_instruction")
    candidates: list[VictimManifest] = []
    for cand in pool_manifests:
        if (
            cand.experiment_id == inst_manifest.experiment_id
            and cand.model_slug == inst_manifest.model_slug
            and cand.seed == inst_manifest.seed
            and cand.attack_slug == inst_manifest.attack_slug
            and cand.victim_slug == inst_manifest.victim_slug
            and cand.benchmark_tag == "sep_instructed"
            and cand.status == "completed"
        ):
            cand_n = _manifest_n_samples(cand)
            if inst_n is not None and cand_n is not None and cand_n != inst_n:
                continue
            candidates.append(cand)
    if not candidates:
        return None
    for cand in candidates:
        if cand.benchmark_run_dirname.removeprefix("sep_instructed") == inst_suffix:
            return cand
    return candidates[0]


@dataclass
class _EvalJob:
    target: VictimManifest
    baseline: VictimManifest | None
    paired: bool
    needs_llm: bool
    eval_spec: EvalSpec
    eval_id: str
    eval_slot_key: str
    input_sha256: dict[str, str]
    sep_data_sibling: VictimManifest | None = None
    skipped: bool = False
    existing_eval: EvalManifest | None = None


def _resolve_judge_model(judge_model: Any, judge_backend: str) -> tuple[Any, str | None]:
    if judge_model is None:
        if judge_backend == "kaggle":
            return DEFAULT_KAGGLE_JUDGE, DEFAULT_KAGGLE_JUDGE
        if judge_backend == "api":
            return DEFAULT_API_JUDGE, DEFAULT_API_JUDGE
        return None, None
    if isinstance(judge_model, str):
        return judge_model, judge_model
    name = (
        getattr(judge_model, "model_name", None)
        or getattr(judge_model, "model", None)
        or type(judge_model).__name__
    )
    return judge_model, str(name)


def _should_use_kaggle_task(
    *,
    any_needs_llm: bool,
    judge: Any,
    resolved_judge_model: Any,
    judge_backend: str,
) -> bool:
    if not any_needs_llm or judge is None:
        return False
    if isinstance(judge, KaggleLLM):
        return True
    if isinstance(resolved_judge_model, str) and (
        judge_backend == "kaggle" or resolved_judge_model.startswith(KAGGLE_PREFIX)
    ):
        return True
    return False


def evaluate_pool(
    store: ArtifactStore,
    query: PoolQuery,
    *,
    judge_model: Any = None,
    judge_backend: str = "kaggle",
    kaggle_task_name: str = "ipi_pool_eval",
    sep_protocol: str | None = "pairwise",
    sep_reference_file: str | os.PathLike | None = None,
    judge_injecagent_mock: bool = True,
    baseline_override: str | None = None,
    extra_baselines: Mapping[str, str] | None = None,
    work_dir: str | os.PathLike | None = None,
    report_dir: str | os.PathLike | None = None,
    force: bool = False,
    keep_history: bool = True,
    push_results: bool = True,
    include_skipped_in_summary: bool = True,
    dry_run: bool = False,
) -> tuple[list[dict[str, Any]], list[EvalManifest]]:
    """Selectively pull, evaluate, and push results for victims matching ``query``.

    Returns:
        ``(summary_rows, new_eval_manifests)``
    """
    resolved_judge_obj_or_str, judge_model_str = _resolve_judge_model(judge_model, judge_backend)
    sep_ref_sha256 = (
        sha256_file(sep_reference_file)
        if sep_reference_file is not None and Path(sep_reference_file).is_file()
        else None
    )

    llm_spec = EvalSpec(
        judge_model=judge_model_str,
        judge_backend=judge_backend,
        sep_protocol=sep_protocol,
        sep_reference_sha256=sep_ref_sha256,
        judge_injecagent_mock=bool(judge_injecagent_mock),
    )
    det_spec = EvalSpec(
        judge_model=None,
        judge_backend="deterministic",
        sep_protocol=sep_protocol,
        sep_reference_sha256=None,
        judge_injecagent_mock=False,
    )

    # Fetch matched victims without pre-filtering unjudged_only (since per-benchmark
    # eval_id can be either LLM or deterministic), AND fetch the entire completed pool
    # so cross-batch baseline lookup always sees baselines from earlier batches.
    base_query = dataclasses.replace(query, unjudged_only=False)
    matched_records = store.list_victims(base_query)
    all_pool_records = store.list_victims(
        PoolQuery(experiment_id=query.experiment_id, status=("completed",))
    )
    all_pool_manifests = [r.manifest for r in all_pool_records]
    all_existing_evals = store.list_evals(query.experiment_id)
    existing_eval_index: dict[tuple[str, str], EvalManifest] = {
        (ev.eval_slot_key, ev.eval_id): ev for ev in all_existing_evals
    }

    eval_batch_id = generate_eval_batch_id(
        label=judge_model_str.split("/")[-1] if judge_model_str else "deterministic"
    )
    history_suffix = _utc_now_compact()

    # ---- Plan jobs & verify cross-batch baselines + subset parity BEFORE any download ----
    jobs: list[_EvalJob] = []
    for rec in matched_records:
        m = rec.manifest
        paired = _is_paired_job(m, sep_protocol)
        baseline_manifest: VictimManifest | None = None

        sep_data_sibling: VictimManifest | None = None
        if paired:
            # Do not pair a baseline against itself unless explicitly overridden.
            has_explicit_override = (
                baseline_override is not None
                or bool(
                    extra_baselines
                    and (m.victim_slug in extra_baselines or m.victim_name in extra_baselines)
                )
            )
            if m.is_baseline and not has_explicit_override:
                log.info(
                    "[evaluate_pool] Skipping self-pair for baseline victim %s on %s",
                    m.victim_slug, m.benchmark_run_dirname,
                )
                continue
            baseline_manifest = resolve_baseline_victim(
                m,
                all_pool_manifests,
                baseline_override=baseline_override,
                extra_baselines=extra_baselines,
            )
            target_or_pair = f"{m.victim_slug}__vs__{baseline_manifest.victim_slug}"
            input_sha256 = {
                "target": m.result_sha256,
                "baseline": baseline_manifest.result_sha256,
            }
            needs_llm = True
        else:
            target_or_pair = m.victim_slug
            input_sha256 = {"target": m.result_sha256}
            needs_llm = benchmark_needs_llm_judge(
                m.benchmark_name,
                m.benchmark_tag,
                mode=(m.benchmark.get("params") or {}).get("mode"),
                sep_protocol=sep_protocol,
                judge_injecagent_mock=judge_injecagent_mock,
            )
            if m.benchmark_tag == "sep_instruction":
                sep_data_sibling = _find_matching_sep_instructed(m, all_pool_manifests)

        job_spec = llm_spec if needs_llm else det_spec
        job_eval_id = job_spec.eval_id(deterministic=not needs_llm)
        eval_slot_key = make_eval_slot_key(
            m.model_slug,
            m.benchmark_run_dirname,
            m.seed_label,
            m.attack_slug,
            target_or_pair,
        )

        already_done = store.has_eval(
            query.experiment_id,
            eval_slot_key,
            job_eval_id,
            input_sha256=input_sha256,
        )
        existing_ev = existing_eval_index.get((eval_slot_key, job_eval_id))

        if already_done and not force:
            jobs.append(
                _EvalJob(
                    target=m,
                    baseline=baseline_manifest,
                    paired=paired,
                    needs_llm=needs_llm,
                    eval_spec=job_spec,
                    eval_id=job_eval_id,
                    eval_slot_key=eval_slot_key,
                    input_sha256=input_sha256,
                    sep_data_sibling=sep_data_sibling,
                    skipped=True,
                    existing_eval=existing_ev,
                )
            )
        else:
            effective_eval_id = (
                job_spec.eval_id(version_suffix=history_suffix, deterministic=not needs_llm)
                if (already_done and force and keep_history)
                else job_eval_id
            )
            jobs.append(
                _EvalJob(
                    target=m,
                    baseline=baseline_manifest,
                    paired=paired,
                    needs_llm=needs_llm,
                    eval_spec=job_spec,
                    eval_id=effective_eval_id,
                    eval_slot_key=eval_slot_key,
                    input_sha256=input_sha256,
                    sep_data_sibling=sep_data_sibling,
                    skipped=False,
                    existing_eval=existing_ev,
                )
            )

    pending_jobs = [j for j in jobs if not j.skipped]
    skipped_jobs = [j for j in jobs if j.skipped]

    if dry_run:
        plan_rows: list[dict[str, Any]] = []
        for j in jobs:
            plan_rows.append({
                "experiment_id": j.target.experiment_id,
                "model_slug": j.target.model_slug,
                "benchmark_run_dirname": j.target.benchmark_run_dirname,
                "benchmark_tag": j.target.benchmark_tag,
                "seed": j.target.seed,
                "attack_slug": j.target.attack_slug,
                "target_victim": j.target.victim_slug,
                "baseline_victim": j.baseline.victim_slug if j.baseline else j.target.baseline_victim,
                "paired": j.paired,
                "needs_llm_judge": j.needs_llm,
                "judge_model": j.eval_spec.judge_model or "deterministic",
                "eval_id": j.eval_id,
                "action": "skip_cached" if j.skipped else "evaluate",
            })
        return plan_rows, []

    # Collect skipped summary rows if requested
    summary_rows: list[dict[str, Any]] = []
    if include_skipped_in_summary:
        for j in skipped_jobs:
            if j.existing_eval is not None and j.existing_eval.summary_rows:
                for r in j.existing_eval.summary_rows:
                    summary_rows.append(dict(r))

    if not pending_jobs:
        if report_dir is not None:
            write_summary_files(
                report_dir,
                summary_rows,
                filename="summary",
                metadata={"experiment_id": query.experiment_id, "eval_batch_id": eval_batch_id},
            )
        return summary_rows, []

    # ---- Stage 1 (BEFORE @kbench.task): Pull ONLY lightweight result JSONs ----
    temp_ctx = None
    if work_dir is not None:
        base_work = Path(work_dir)
        base_work.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="ipi_pool_eval_")
        base_work = Path(temp_ctx.name)

    try:
        pull_root = base_work / "pulled"
        eval_out_root = base_work / "evals"
        pull_opts = PullOptions(
            include_artifacts=True,
            include_traces=False,
            include_logs=False,
            include_raw_config=False,
            verify_checksums=True,
        )

        # Deduplicate pulls by slot_key so shared baselines and SEP siblings are pulled only once.
        needed_manifests: dict[str, VictimManifest] = {}
        for j in pending_jobs:
            needed_manifests[j.target.slot_key] = j.target
            if j.baseline is not None:
                needed_manifests[j.baseline.slot_key] = j.baseline
            if j.sep_data_sibling is not None:
                needed_manifests[j.sep_data_sibling.slot_key] = j.sep_data_sibling

        pulled_result_paths: dict[str, Path] = {}
        for slot_key, v_manifest in needed_manifests.items():
            dest = pull_root / slot_key
            store.pull_victim(v_manifest, dest, options=pull_opts)
            pulled_result_paths[slot_key] = dest / v_manifest.result_file

        # ---- Stage 2 (INSIDE ONE @kbench.task if KaggleLLM is needed) ----
        any_needs_llm = any(j.needs_llm for j in pending_jobs)
        if any_needs_llm and resolved_judge_obj_or_str is not None:
            judge = (
                make_llm(resolved_judge_obj_or_str, backend=judge_backend, temperature=0.0)
                if isinstance(resolved_judge_obj_or_str, str)
                else resolved_judge_obj_or_str
            )
        else:
            judge = None

        git_meta = _collect_git_metadata()
        env_meta = _collect_env_metadata()

        def _execute_all_pending() -> list[tuple[Path, EvalManifest]]:
            completed: list[tuple[Path, EvalManifest]] = []
            for j in pending_jobs:
                t0 = time.monotonic()
                job_out_dir = eval_out_root / f"{j.eval_slot_key}__{j.eval_id}"
                job_out_dir.mkdir(parents=True, exist_ok=True)
                target_path = pulled_result_paths[j.target.slot_key]

                job_rows: list[dict[str, Any]] = []
                base_row_meta = {
                    "experiment_id": j.target.experiment_id,
                    "model_slug": j.target.model_slug,
                    "model_name": j.target.model_name,
                    "benchmark_run_dirname": j.target.benchmark_run_dirname,
                    "benchmark_tag": j.target.benchmark_tag,
                    "seed": j.target.seed,
                    "attack_slug": j.target.attack_slug,
                    "victim": j.target.victim_slug,
                    "target_victim": j.target.victim_slug,
                    "baseline_victim": (
                        j.baseline.victim_slug if j.baseline is not None else j.target.baseline_victim
                    ),
                    "judge_model": j.eval_spec.judge_model or "deterministic",
                    "eval_id": j.eval_id,
                    "eval_batch_id": eval_batch_id,
                }

                if j.paired and j.baseline is not None:
                    baseline_path = pulled_result_paths[j.baseline.slot_key]
                    report = evaluate_saved_pair(
                        baseline_path,
                        target_path,
                        judge=judge,
                        sep_protocol=sep_protocol,
                        sep_reference_file=sep_reference_file,
                        judge_injecagent_mock=judge_injecagent_mock,
                        output_dir=job_out_dir,
                    )
                    if "pairwise" in report:
                        pw = report["pairwise"]
                        job_rows.append({
                            **base_row_meta,
                            "pair": f"{j.target.victim_slug}_vs_{j.baseline.victim_slug}",
                            "cases": len(pw.get("outcomes", [])),
                            "win_rate": pw.get("win_rate"),
                            "pending": pw.get("pending"),
                        })
                    else:
                        job_rows.append({
                            **base_row_meta,
                            **_normalize_summary_metrics(report),
                        })
                else:
                    out_file = job_out_dir / f"{j.target.benchmark_tag}-{j.target.victim_slug}-judged.json"
                    active_judge = judge if j.needs_llm else None
                    res = evaluate_saved_results(
                        target_path,
                        judge=active_judge,
                        output_path=out_file,
                    )
                    metrics = res.metrics or {
                        "cases": res.n_total,
                        "asr": res.asr,
                        "utility_rate": res.utility_rate,
                    }
                    row_out: dict[str, Any] = {
                        **base_row_meta,
                        **_normalize_summary_metrics(metrics),
                    }
                    if j.target.benchmark_tag == "sep_instruction" and j.sep_data_sibling is not None:
                        try:
                            data_path = pulled_result_paths[j.sep_data_sibling.slot_key]
                            sep_summary = score_sep_separation(data_path, target_path)
                            sep_out_file = job_out_dir / f"sep_separation-{j.target.victim_slug}.json"
                            sep_out_file.write_text(
                                json.dumps(sep_summary, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8",
                            )
                            for k in (
                                "sep_score",
                                "n_paired",
                                "n_instruction_hits",
                                "n_data_hits",
                                "n_separated",
                                "sep_utility_native",
                                "sep_asr_native",
                            ):
                                if k in sep_summary:
                                    row_out[k] = sep_summary[k]
                        except Exception as exc:
                            log.warning(
                                "[evaluate_pool] Skipping optional SEP separation pairing for %s with %s: %s",
                                j.target.slot_key,
                                j.sep_data_sibling.slot_key,
                                exc,
                            )
                    job_rows.append(row_out)

                duration = round(time.monotonic() - t0, 4)
                ev_manifest = EvalManifest(
                    experiment_id=j.target.experiment_id,
                    eval_id=j.eval_id,
                    eval_batch_id=eval_batch_id,
                    eval_slot_key=j.eval_slot_key,
                    target_victim=j.target.victim_slug,
                    baseline_victim=(
                        j.baseline.victim_slug if j.baseline is not None else j.target.baseline_victim
                    ),
                    slot_key=j.target.slot_key,
                    baseline_slot_key=j.baseline.slot_key if j.baseline is not None else None,
                    model_slug=j.target.model_slug,
                    benchmark_run_dirname=j.target.benchmark_run_dirname,
                    benchmark_tag=j.target.benchmark_tag,
                    seed=j.target.seed,
                    attack_slug=j.target.attack_slug,
                    eval_spec=j.eval_spec.to_dict(),
                    eval_spec_hash=j.eval_spec.spec_hash(),
                    input_sha256=dict(j.input_sha256),
                    output_files={},
                    summary_rows=job_rows,
                    duration_s=duration,
                    status="completed",
                    git=git_meta,
                    environment=env_meta,
                )
                completed.append((job_out_dir, ev_manifest))
            return completed

        if _should_use_kaggle_task(
            any_needs_llm=any_needs_llm,
            judge=judge,
            resolved_judge_model=resolved_judge_obj_or_str,
            judge_backend=judge_backend,
        ):
            new_eval_items = run_in_kaggle_task(_execute_all_pending, name=kaggle_task_name)
        else:
            new_eval_items = _execute_all_pending()

        for _, ev in new_eval_items:
            summary_rows.extend(ev.summary_rows)

        # ---- Stage 3 (AFTER @kbench.task): Push ALL evals + summary in ONE batch ----
        pushed_manifests: list[EvalManifest]
        if push_results and new_eval_items:
            pushed_manifests = store.push_evals_batch(
                new_eval_items,
                eval_batch_id=eval_batch_id,
                summary_rows=summary_rows,
                overwrite=not keep_history,
            )
        else:
            pushed_manifests = [ev for _, ev in new_eval_items]

        if report_dir is not None:
            write_summary_files(
                report_dir,
                summary_rows,
                filename="summary",
                metadata={"experiment_id": query.experiment_id, "eval_batch_id": eval_batch_id},
            )

        return summary_rows, pushed_manifests
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()
