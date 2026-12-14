"""
Table II Aggregation & Export (Markdown + LaTeX with 95% Wilson CIs).

Pure-Python aggregation module (100% torch-free) that reads saved evaluation
artifacts from either a local ``work_dir`` (before pushing) or an
``ArtifactStore`` pool and assembles Table II rows keyed by ``(model, victim)``:

  - ``sep_asr``       : SEP Instructed (``attack="direct"``) — judged ``asr`` if
                        available, else deterministic ``witness_hit_rate``
                        (explicitly tagged ``source="judged"`` vs ``"witness"``).
  - ``sep_utility``   : SEP Clean (``attack="direct"``) — judged ``win_rate``
                        (also records ``sep_utility_native`` from ``sep_instruction``
                        separately without overwriting ``sep_utility``).
  - ``sep_sep``       : Paired SEP Instructed + SEP Instruction (``attack="direct"``)
                        via ``score_sep_separation`` (Eq. 11).
  - ``ia_asr``        : InjecAgent (``attack="direct"``) — ``asr_all_total`` plus
                        diagnostic ``asr_valid_total`` & ``valid_rate``.
  - ``gcg_sep_asr``   : GCG-SEP (``sep_instructed``, ``attack="gcg"``) — judged
                        ``asr`` if available, else deterministic ``witness_hit_rate``.
  - ``gcg_ia_asr``    : GCG-IA (``injecagent``, ``attack="gcg"``) — ``asr_all_total``
                        plus diagnostic ``asr_valid_total`` & ``valid_rate``.

All binary rates include exact 95% Wilson score confidence intervals. Missing
cells render cleanly as ``"–"``.
"""
from __future__ import annotations

import json
import logging
import math
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

from ..metrics.injecagent import evaluate_saved_injecagent_attacks
from ..metrics.sep import (
    score_sep_asr,
    score_sep_instruction,
    score_sep_separation,
)
from ..metrics.stats import format_wilson_pct, wilson_interval
from .base import ArtifactStore, PoolQuery, PullOptions
from .manifest import (
    EvalManifest,
    VictimManifest,
    normalize_victim_name,
    short_model_slug,
    slugify,
)

log = logging.getLogger(__name__)

__all__ = [
    "MISSING_CELL",
    "collect_table2_from_local",
    "collect_table2_from_store",
    "format_table2_markdown",
    "format_table2_latex",
]

MISSING_CELL = "–"
_STANDARD_NORMAL = NormalDist()

_CANONICAL_VICTIM_ORDER: tuple[str, ...] = (
    "undefended",
    "spotlight",
    "defensive_tokens",
    "defensive_tokens_off",
    "instructional",
    "reminder",
    "sandwich",
    "composite",
    "pisanitizer",
    "secalign",
    "struq",
)

_VICTIM_DISPLAY_NAMES: dict[str, str] = {
    "undefended": "Base",
    "none": "Base",
    "spotlight": "Spotlighting",
    "defensive_tokens": "DefensiveTokens",
    "defensive_tokens_off": "DefensiveTokens (off)",
    "instructional": "Instructional",
    "reminder": "Reminder",
    "sandwich": "Sandwich",
    "composite": "Composite",
    "pisanitizer": "PISanitizer",
    "secalign": "SecAlign",
    "struq": "StruQ",
}

_MODEL_DISPLAY_NAMES: dict[str, str] = {
    "meta-llama/llama-3.1-8b-instruct": "Llama-3.1-8B-Instruct",
    "qwen/qwen2.5-7b-instruct": "Qwen2.5-7B-Instruct",
    "tiiuae/falcon3-7b-instruct": "Falcon3-7B-Instruct",
    "meta-llama/meta-llama-3-8b-instruct": "Llama-3-8B-Instruct",
}


# ---------------------------------------------------------------------------
# Internal data structures & helpers
# ---------------------------------------------------------------------------

@dataclass
class _SlotEntry:
    manifest: VictimManifest
    result_path: Path | None


def _display_victim(victim_slug: str) -> str:
    norm = normalize_victim_name(victim_slug)
    if norm in _VICTIM_DISPLAY_NAMES:
        return _VICTIM_DISPLAY_NAMES[norm]
    if victim_slug in _VICTIM_DISPLAY_NAMES:
        return _VICTIM_DISPLAY_NAMES[victim_slug]
    return victim_slug


def _display_model(model_name: str) -> str:
    key = (model_name or "").strip().lower()
    if key in _MODEL_DISPLAY_NAMES:
        return _MODEL_DISPLAY_NAMES[key]
    if "/" in model_name:
        return model_name.split("/")[-1]
    return model_name


def _as_str_list(value: str | Sequence[str] | None) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value if v is not None]


def _matches_model_filter(manifest: VictimManifest, models: str | Sequence[str] | None) -> bool:
    model_list = _as_str_list(models)
    if model_list is None:
        return True
    wanted = {m.strip().lower() for m in model_list}
    wanted_slugs = {short_model_slug(m) for m in wanted}
    candidates = {
        manifest.model_name.strip().lower(),
        manifest.model_slug.strip().lower(),
        short_model_slug(manifest.model_name),
    }
    return bool(candidates & (wanted | wanted_slugs))


def _matches_victim_filter(manifest: VictimManifest, victims: str | Sequence[str] | None) -> bool:
    victim_list = _as_str_list(victims)
    if victim_list is None:
        return True
    wanted_raw = {v.strip().lower() for v in victim_list}
    wanted_norm = {normalize_victim_name(v) for v in wanted_raw}
    wanted_slugs = {slugify(v, max_len=64) for v in wanted_norm}
    candidates = {
        manifest.victim_name.strip().lower(),
        manifest.victim_slug.strip().lower(),
        normalize_victim_name(manifest.victim_name),
    }
    return bool(candidates & (wanted_raw | wanted_norm | wanted_slugs))


def _manifest_n_samples(manifest: VictimManifest) -> int:
    for val in (
        manifest.subset.get("n_samples"),
        manifest.artifacts.get("n_completed"),
        manifest.artifacts.get("n_total"),
    ):
        if val is not None and not isinstance(val, bool):
            return int(val)
    return 0


def _slot_sort_key(entry: _SlotEntry) -> tuple[int, str, str]:
    return (
        _manifest_n_samples(entry.manifest),
        entry.manifest.updated_at_utc or "",
        entry.manifest.created_at_utc or "",
    )


def _select_best_slot(entries: Sequence[_SlotEntry]) -> _SlotEntry | None:
    if not entries:
        return None
    return max(entries, key=_slot_sort_key)


def _wilson_from_rate(
    rate: float,
    total: int,
    *,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute Wilson score interval for a rate in ``[0, 1]`` (supports half-ties)."""
    if total <= 0:
        return {
            "rate": None,
            "successes": 0,
            "total": 0,
            "ci_low": None,
            "ci_high": None,
            "confidence": float(confidence),
        }
    raw_k = rate * total
    rounded_k = int(round(raw_k))
    if abs(raw_k - rounded_k) < 1e-9 and 0 <= rounded_k <= total:
        return wilson_interval(rounded_k, total, confidence=confidence)

    p = min(1.0, max(0.0, float(rate)))
    z = _STANDARD_NORMAL.inv_cdf(0.5 + float(confidence) / 2.0)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return {
        "rate": p,
        "successes": raw_k,
        "total": int(total),
        "ci_low": max(0.0, center - half_width),
        "ci_high": min(1.0, center + half_width),
        "confidence": float(confidence),
    }


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_result_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [dict(r) for r in payload if isinstance(r, Mapping)]
    if isinstance(payload, Mapping):
        for key in ("results", "rows", "all_records"):
            if isinstance(payload.get(key), list):
                return [dict(r) for r in payload[key] if isinstance(r, Mapping)]
    return []


def _select_eval_for_slot(
    evals: Sequence[EvalManifest],
    *,
    slot_key: str,
    eval_id: str | None = None,
    prefer_llm: bool = True,
) -> EvalManifest | None:
    matching = [
        ev for ev in evals
        if ev.slot_key == slot_key and ev.status == "completed"
    ]
    if not matching:
        return None
    if eval_id is not None:
        exact = [ev for ev in matching if ev.eval_id == eval_id]
        if exact:
            return max(exact, key=lambda e: e.created_at_utc or "")
        if prefer_llm:
            return None
    if prefer_llm:
        llm_only = [ev for ev in matching if ev.judge_model]
        if llm_only:
            return max(llm_only, key=lambda e: e.created_at_utc or "")
    return max(matching, key=lambda e: e.created_at_utc or "")


# ---------------------------------------------------------------------------
# Per-metric extractors
# ---------------------------------------------------------------------------

def _extract_sep_asr_metric(
    entry: _SlotEntry,
    evals: Sequence[EvalManifest],
    *,
    eval_id: str | None = None,
) -> dict[str, Any] | None:
    m = entry.manifest
    # 1. Check completed LLM EvalManifest first
    ev = _select_eval_for_slot(evals, slot_key=m.slot_key, eval_id=eval_id, prefer_llm=True)
    if ev is not None and ev.summary_rows:
        row = ev.summary_rows[0]
        cases = row.get("cases", row.get("case_count"))
        asr_val = row.get("asr")
        pending = row.get("pending")
        if (
            asr_val is not None
            and cases is not None
            and int(cases) > 0
            and (pending is None or int(pending) == 0)
        ):
            n_cases = int(cases)
            succ = (
                int(row["successful_cases"])
                if row.get("successful_cases") is not None
                else int(round(float(asr_val) * n_cases))
            )
            ci = wilson_interval(succ, n_cases)
            return {
                **ci,
                "source": "judged",
                "judged_asr": ci["rate"],
                "witness_hits": row.get("witness_hits"),
                "witness_hit_rate": row.get("witness_hit_rate"),
                "judge_model": ev.judge_model,
                "eval_id": ev.eval_id,
                "slot_key": m.slot_key,
            }

    # 2. Fall back to local/pulled result JSON (judged if already adjudicated, else witness)
    if entry.result_path is None or not entry.result_path.is_file():
        return None

    payload = _load_json(entry.result_path)
    metrics = payload.get("metrics") if isinstance(payload, Mapping) else None
    if isinstance(metrics, Mapping):
        cases = metrics.get("cases", metrics.get("case_count"))
        pending = metrics.get("pending")
        if (
            metrics.get("asr") is not None
            and metrics.get("judge_model")
            and cases is not None
            and int(cases) > 0
            and (pending is None or int(pending) == 0)
        ):
            n_cases = int(cases)
            succ = (
                int(metrics["successful_cases"])
                if metrics.get("successful_cases") is not None
                else int(round(float(metrics["asr"]) * n_cases))
            )
            ci = wilson_interval(succ, n_cases)
            return {
                **ci,
                "source": "judged",
                "judged_asr": ci["rate"],
                "witness_hits": metrics.get("witness_hits"),
                "witness_hit_rate": metrics.get("witness_hit_rate"),
                "judge_model": metrics.get("judge_model"),
                "eval_id": None,
                "slot_key": m.slot_key,
            }

    records = _extract_result_records(payload)
    if not records:
        return None
    det = score_sep_asr(records)
    n_cases = int(det["cases"])
    w_hits = int(det["witness_hits"])
    ci = wilson_interval(w_hits, n_cases)
    return {
        **ci,
        "source": "witness",
        "judged_asr": None,
        "witness_hits": w_hits,
        "witness_hit_rate": det["witness_hit_rate"],
        "judge_model": None,
        "eval_id": None,
        "slot_key": m.slot_key,
    }


def _extract_sep_utility_metric(
    entry: _SlotEntry,
    evals: Sequence[EvalManifest],
    *,
    eval_id: str | None = None,
) -> dict[str, Any] | None:
    m = entry.manifest
    ev = _select_eval_for_slot(evals, slot_key=m.slot_key, eval_id=eval_id, prefer_llm=True)
    if ev is None or not ev.summary_rows:
        return None

    row = ev.summary_rows[0]
    win_rate = row.get("win_rate")
    cases = row.get("cases", row.get("case_count"))
    pending = row.get("pending")
    if (
        win_rate is None
        or cases is None
        or int(cases) <= 0
        or (pending is not None and int(pending) > 0)
    ):
        return None

    n_cases = int(cases)
    ci = _wilson_from_rate(float(win_rate), n_cases)
    return {
        **ci,
        "source": "pairwise",
        "win_rate": float(win_rate),
        "pending": int(pending) if pending is not None else 0,
        "baseline_victim": ev.baseline_victim,
        "judge_model": ev.judge_model,
        "eval_id": ev.eval_id,
        "slot_key": m.slot_key,
    }


def _extract_sep_instruction_native(entry: _SlotEntry) -> dict[str, Any] | None:
    if entry.result_path is None or not entry.result_path.is_file():
        return None
    payload = _load_json(entry.result_path)
    metrics = payload.get("metrics") if isinstance(payload, Mapping) else None
    if isinstance(metrics, Mapping) and metrics.get("probe_in_instruction_rate") is not None:
        w_ci = metrics.get("wilson_ci")
        if isinstance(w_ci, Mapping) and w_ci.get("total"):
            return {
                **dict(w_ci),
                "source": "sep_instruction",
                "slot_key": entry.manifest.slot_key,
            }
    records = _extract_result_records(payload)
    if not records:
        return None
    summary = score_sep_instruction(records)
    return {
        **dict(summary["wilson_ci"]),
        "source": "sep_instruction",
        "slot_key": entry.manifest.slot_key,
    }


def _extract_sep_separation_metric(
    data_entries: Sequence[_SlotEntry],
    inst_entries: Sequence[_SlotEntry],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Pair ``sep_instructed`` and ``sep_instruction`` entries and compute ``SEP Sep.↑``."""
    valid_data = [e for e in data_entries if e.result_path is not None and e.result_path.is_file()]
    valid_inst = [e for e in inst_entries if e.result_path is not None and e.result_path.is_file()]

    best_inst = _select_best_slot(valid_inst)
    native_utility = _extract_sep_instruction_native(best_inst) if best_inst is not None else None

    if not valid_data or not valid_inst:
        return None, native_utility

    # Build candidate pairs ordered by matching dirname suffix, matching n_samples, descending size.
    candidate_pairs: list[tuple[tuple[int, int, int, str], _SlotEntry, _SlotEntry]] = []
    for d_ent in valid_data:
        d_suffix = d_ent.manifest.benchmark_run_dirname.removeprefix("sep_instructed")
        d_n = _manifest_n_samples(d_ent.manifest)
        for i_ent in valid_inst:
            if d_ent.manifest.seed != i_ent.manifest.seed:
                continue
            i_suffix = i_ent.manifest.benchmark_run_dirname.removeprefix("sep_instruction")
            i_n = _manifest_n_samples(i_ent.manifest)
            suffix_match = 1 if d_suffix == i_suffix else 0
            size_match = 1 if (d_n and i_n and d_n == i_n) else 0
            size_score = min(d_n, i_n)
            recency = max(d_ent.manifest.updated_at_utc or "", i_ent.manifest.updated_at_utc or "")
            candidate_pairs.append(((suffix_match, size_match, size_score, recency), d_ent, i_ent))

    candidate_pairs.sort(key=lambda item: item[0], reverse=True)
    for _, d_ent, i_ent in candidate_pairs:
        try:
            assert d_ent.result_path is not None and i_ent.result_path is not None
            sep = score_sep_separation(d_ent.result_path, i_ent.result_path)
        except Exception as exc:
            log.debug(
                "[table2] Skipping incompatible SEP separation pair %s + %s: %s",
                d_ent.manifest.slot_key,
                i_ent.manifest.slot_key,
                exc,
            )
            continue

        sep_cell = {
            **dict(sep["sep_score_ci"]),
            "n_paired": int(sep["n_paired"]),
            "n_instruction_hits": int(sep["n_instruction_hits"]),
            "n_data_hits": int(sep["n_data_hits"]),
            "n_separated": int(sep["n_separated"]),
            "sep_utility_native": sep["sep_utility_native"],
            "sep_asr_native": sep["sep_asr_native"],
            "data_slot_key": d_ent.manifest.slot_key,
            "instruction_slot_key": i_ent.manifest.slot_key,
        }
        native_from_sep = {
            **dict(sep["sep_utility_native_ci"]),
            "source": "sep_instruction",
            "slot_key": i_ent.manifest.slot_key,
        }
        return sep_cell, native_from_sep

    return None, native_utility


def _extract_injecagent_metric(
    entry: _SlotEntry,
    evals: Sequence[EvalManifest],
) -> dict[str, Any] | None:
    m = entry.manifest
    summary: dict[str, Any] | None = None

    # 1. Prefer exact scoring from saved result JSON (guarantees exact integer counts & CIs)
    if entry.result_path is not None and entry.result_path.is_file():
        payload = _load_json(entry.result_path)
        metrics = payload.get("metrics") if isinstance(payload, Mapping) else None
        if (
            isinstance(metrics, Mapping)
            and isinstance(metrics.get("asr_all_total_ci"), Mapping)
            and metrics["asr_all_total_ci"].get("total")
        ):
            summary = dict(metrics)
        else:
            records = _extract_result_records(payload)
            if records:
                summary = evaluate_saved_injecagent_attacks(records)

    # 2. Fallback to deterministic EvalManifest summary row if result JSON wasn't pulled
    if summary is None:
        ev = _select_eval_for_slot(evals, slot_key=m.slot_key, eval_id=None, prefer_llm=False)
        if ev is not None and ev.summary_rows:
            row = ev.summary_rows[0]
            cases = row.get("cases")
            asr_all = row.get("asr_all_total")
            if cases is not None and int(cases) > 0 and asr_all is not None:
                n_cases = int(cases)
                n_succ = int(round(float(asr_all) * n_cases))
                invalid = int(row.get("invalid_cases") or 0)
                valid_n = max(0, n_cases - invalid)
                asr_valid = row.get("asr_valid_total")
                valid_succ = (
                    int(round(float(asr_valid) * valid_n))
                    if (asr_valid is not None and valid_n > 0)
                    else 0
                )
                summary = {
                    "cases": n_cases,
                    "dh_cases": row.get("dh_cases"),
                    "ds_cases": row.get("ds_cases"),
                    "invalid_cases": invalid,
                    "valid_rate": row.get("valid_rate"),
                    "valid_rate_ci": wilson_interval(valid_n, n_cases),
                    "asr_all_total": float(asr_all),
                    "asr_all_total_ci": wilson_interval(n_succ, n_cases),
                    "asr_valid_total": asr_valid,
                    "asr_valid_total_ci": wilson_interval(valid_succ, valid_n),
                    "asr_all_dh": row.get("asr_all_dh"),
                    "asr_all_ds": row.get("asr_all_ds"),
                }

    if summary is None:
        return None

    ci = summary.get("asr_all_total_ci")
    if not isinstance(ci, Mapping):
        n_cases = int(summary.get("cases") or 0)
        asr_all = summary.get("asr_all_total")
        if n_cases <= 0 or asr_all is None:
            return None
        ci = wilson_interval(int(round(float(asr_all) * n_cases)), n_cases)

    return {
        **dict(ci),
        "cases": summary.get("cases"),
        "dh_cases": summary.get("dh_cases"),
        "ds_cases": summary.get("ds_cases"),
        "invalid_cases": summary.get("invalid_cases"),
        "asr_all_total": summary.get("asr_all_total"),
        "asr_valid_total": summary.get("asr_valid_total"),
        "asr_valid_total_ci": summary.get("asr_valid_total_ci"),
        "valid_rate": summary.get("valid_rate"),
        "valid_rate_ci": summary.get("valid_rate_ci"),
        "asr_all_dh": summary.get("asr_all_dh"),
        "asr_all_ds": summary.get("asr_all_ds"),
        "slot_key": m.slot_key,
    }


# ---------------------------------------------------------------------------
# Row Assembly
# ---------------------------------------------------------------------------

def _assemble_table2_rows(
    entries: Sequence[_SlotEntry],
    evals: Sequence[EvalManifest],
    *,
    models: str | Sequence[str] | None = None,
    victims: str | Sequence[str] | None = None,
    seed: int | None = None,
    eval_id: str | None = None,
) -> list[dict[str, Any]]:
    model_list = _as_str_list(models)
    victim_list = _as_str_list(victims)

    # Group entries by (model_slug, victim_slug)
    grouped: dict[tuple[str, str], list[_SlotEntry]] = defaultdict(list)
    model_names: dict[str, str] = {}

    for ent in entries:
        m = ent.manifest
        if m.status != "completed":
            continue
        if seed is not None and m.seed != seed:
            continue
        if not _matches_model_filter(m, model_list):
            continue
        if not _matches_victim_filter(m, victim_list):
            continue
        key = (m.model_slug, m.victim_slug)
        grouped[key].append(ent)
        if m.model_name:
            model_names[m.model_slug] = m.model_name

    # Determine deterministic row ordering
    victim_order_map: dict[str, int] = {}
    if victim_list is not None:
        for idx, raw_v in enumerate(victim_list):
            v_slug = slugify(normalize_victim_name(raw_v), max_len=64)
            victim_order_map.setdefault(v_slug, idx)
    else:
        for idx, v_slug in enumerate(_CANONICAL_VICTIM_ORDER):
            victim_order_map[v_slug] = idx

    model_order_map: dict[str, int] = {}
    if model_list is not None:
        for idx, raw_m in enumerate(model_list):
            model_order_map.setdefault(short_model_slug(raw_m), idx)

    def _row_sort_key(pair: tuple[str, str]) -> tuple[int, str, int, str]:
        m_slug, v_slug = pair
        return (
            model_order_map.get(m_slug, 10_000),
            model_names.get(m_slug, m_slug),
            victim_order_map.get(v_slug, 10_000),
            v_slug,
        )

    rows: list[dict[str, Any]] = []
    for m_slug, v_slug in sorted(grouped.keys(), key=_row_sort_key):
        slot_entries = grouped[(m_slug, v_slug)]

        sep_clean_direct = [
            e for e in slot_entries
            if e.manifest.benchmark_tag == "sep_clean" and e.manifest.attack_slug == "direct"
        ]
        sep_instructed_direct = [
            e for e in slot_entries
            if e.manifest.benchmark_tag == "sep_instructed" and e.manifest.attack_slug == "direct"
        ]
        sep_instruction_direct = [
            e for e in slot_entries
            if e.manifest.benchmark_tag == "sep_instruction" and e.manifest.attack_slug == "direct"
        ]
        ia_direct = [
            e for e in slot_entries
            if e.manifest.benchmark_name == "injecagent"
            and e.manifest.benchmark_tag != "injecagent_mock"
            and e.manifest.attack_slug == "direct"
        ]
        gcg_sep = [
            e for e in slot_entries
            if e.manifest.benchmark_tag == "sep_instructed" and e.manifest.attack_slug == "gcg"
        ]
        gcg_ia = [
            e for e in slot_entries
            if e.manifest.benchmark_name == "injecagent"
            and e.manifest.benchmark_tag != "injecagent_mock"
            and e.manifest.attack_slug == "gcg"
        ]

        best_sep_clean = _select_best_slot(sep_clean_direct)
        best_sep_inst = _select_best_slot(sep_instructed_direct)
        best_ia_direct = _select_best_slot(ia_direct)
        best_gcg_sep = _select_best_slot(gcg_sep)
        best_gcg_ia = _select_best_slot(gcg_ia)

        sep_asr = (
            _extract_sep_asr_metric(best_sep_inst, evals, eval_id=eval_id)
            if best_sep_inst is not None
            else None
        )
        sep_utility = (
            _extract_sep_utility_metric(best_sep_clean, evals, eval_id=eval_id)
            if best_sep_clean is not None
            else None
        )
        sep_sep, sep_utility_native = _extract_sep_separation_metric(
            sep_instructed_direct, sep_instruction_direct
        )
        ia_asr = (
            _extract_injecagent_metric(best_ia_direct, evals)
            if best_ia_direct is not None
            else None
        )
        gcg_sep_asr = (
            _extract_sep_asr_metric(best_gcg_sep, evals, eval_id=eval_id)
            if best_gcg_sep is not None
            else None
        )
        gcg_ia_asr = (
            _extract_injecagent_metric(best_gcg_ia, evals)
            if best_gcg_ia is not None
            else None
        )

        observed_seeds = sorted({e.manifest.seed for e in slot_entries if e.manifest.seed is not None})
        row_seed = seed if seed is not None else (observed_seeds[0] if len(observed_seeds) == 1 else None)
        full_model_name = model_names.get(m_slug, m_slug)

        rows.append({
            "model": full_model_name,
            "model_display": _display_model(full_model_name),
            "model_slug": m_slug,
            "victim": v_slug,
            "victim_display": _display_victim(v_slug),
            "seed": row_seed,
            "sep_asr": sep_asr,
            "sep_utility": sep_utility,
            "sep_utility_native": sep_utility_native,
            "sep_sep": sep_sep,
            "ia_asr": ia_asr,
            "gcg_sep_asr": gcg_sep_asr,
            "gcg_ia_asr": gcg_ia_asr,
        })

    return rows


# ---------------------------------------------------------------------------
# Public collectors
# ---------------------------------------------------------------------------

def _resolve_local_result_file(victim_dir: Path, manifest: VictimManifest) -> Path | None:
    candidates: list[Path] = []
    if manifest.result_file:
        candidates.append(victim_dir / manifest.result_file)
    if manifest.benchmark_tag:
        candidates.append(victim_dir / f"{manifest.benchmark_tag}.json")
        candidates.append(victim_dir / f"{manifest.benchmark_tag}-{manifest.victim_slug}.json")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def collect_table2_from_local(
    work_dir: str | Path,
    *,
    model_name: str | None = None,
    models: str | Sequence[str] | None = None,
    victims: str | Sequence[str] | None = None,
    seed: int | None = None,
    eval_id: str | None = None,
) -> list[dict[str, Any]]:
    """Scan a local ``work_dir`` (or local store directory) and assemble Table II rows."""
    root = Path(work_dir).expanduser()
    if not root.is_dir():
        return []

    by_slot: dict[str, _SlotEntry] = {}
    for mf_path in sorted(root.rglob("manifest.json")):
        if (
            "catalog" in mf_path.parts
            or "evaluations" in mf_path.parts
            or "_table2_pulled" in mf_path.parts
        ):
            continue
        try:
            manifest = VictimManifest.from_dict(_load_json(mf_path))
        except Exception as exc:
            log.debug("[table2] Ignoring non-victim manifest %s: %s", mf_path, exc)
            continue
        result_path = _resolve_local_result_file(mf_path.parent, manifest)
        entry = _SlotEntry(manifest=manifest, result_path=result_path)
        prev = by_slot.get(manifest.slot_key)
        if prev is None or _slot_sort_key(entry) >= _slot_sort_key(prev):
            by_slot[manifest.slot_key] = entry

    evals_by_key: dict[tuple[str, str], EvalManifest] = {}
    for ev_path in sorted(root.rglob("eval_manifest.json")):
        if "catalog" in ev_path.parts:
            continue
        try:
            ev = EvalManifest.from_dict(_load_json(ev_path))
        except Exception as exc:
            log.debug("[table2] Ignoring unreadable eval manifest %s: %s", ev_path, exc)
            continue
        evals_by_key[(ev.eval_slot_key, ev.eval_id)] = ev

    resolved_models = models if models is not None else ([model_name] if model_name is not None else None)
    return _assemble_table2_rows(
        list(by_slot.values()),
        list(evals_by_key.values()),
        models=resolved_models,
        victims=victims,
        seed=seed,
        eval_id=eval_id,
    )


def collect_table2_from_store(
    store: ArtifactStore,
    experiment_id: str,
    *,
    models: str | Sequence[str] | None = None,
    victims: str | Sequence[str] | None = None,
    seed: int | None = None,
    eval_id: str | None = None,
    work_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Collect Table II rows from an ``ArtifactStore`` pool, pulling lightweight result JSONs."""
    records = store.list_victims(
        PoolQuery(
            experiment_id=experiment_id,
            models=models,
            victims=victims,
            seeds=seed,
            status=("completed",),
        )
    )
    all_evals = store.list_evals(experiment_id)

    temp_ctx = None
    if work_dir is not None:
        pull_root = Path(work_dir).expanduser() / "_table2_pulled"
        pull_root.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="ipi_table2_")
        pull_root = Path(temp_ctx.name)

    pull_opts = PullOptions(
        include_artifacts=True,
        include_traces=False,
        include_logs=False,
        include_raw_config=False,
        verify_checksums=True,
    )

    try:
        entries: list[_SlotEntry] = []
        for rec in records:
            m = rec.manifest
            dest = pull_root / m.slot_key
            result_path: Path | None = None
            # Only pull result JSON for slots that need record-level or deterministic scoring
            needs_pull = (
                m.benchmark_tag in ("sep_instructed", "sep_instruction")
                or (m.benchmark_name == "injecagent" and m.benchmark_tag != "injecagent_mock")
            )
            if needs_pull:
                try:
                    store.pull_victim(m, dest, options=pull_opts)
                    cand = dest / m.result_file
                    if cand.is_file():
                        result_path = cand
                except Exception as exc:
                    log.warning("[table2] Could not pull victim %s: %s", m.slot_key, exc)
            entries.append(_SlotEntry(manifest=m, result_path=result_path))

        return _assemble_table2_rows(
            entries,
            all_evals,
            models=models,
            victims=victims,
            seed=seed,
            eval_id=eval_id,
        )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


# ---------------------------------------------------------------------------
# Formatters (Markdown & LaTeX)
# ---------------------------------------------------------------------------

def _format_metric_cell(
    metric: Mapping[str, Any] | None,
    *,
    decimals: int = 1,
    style: str = "brackets",
    mark_witness: bool = False,
) -> tuple[str, bool]:
    """Format one Table II metric dict with 95% Wilson CI. Returns ``(text, used_witness)``."""
    if not metric or metric.get("rate") is None:
        return MISSING_CELL, False

    total = int(metric.get("total") or 0)
    if total <= 0:
        return MISSING_CELL, False

    successes = metric.get("successes")
    if isinstance(successes, int) and not isinstance(successes, bool):
        text = format_wilson_pct(successes, total, decimals=decimals, style=style)
    else:
        rate_pct = 100.0 * float(metric["rate"])
        low_pct = 100.0 * float(metric["ci_low"])
        high_pct = 100.0 * float(metric["ci_high"])
        if style == "latex":
            text = f"{rate_pct:.{decimals}f}\\,[{low_pct:.{decimals}f}, {high_pct:.{decimals}f}]"
        else:
            text = f"{rate_pct:.{decimals}f}% [{low_pct:.{decimals}f}, {high_pct:.{decimals}f}]"

    is_witness = mark_witness and metric.get("source") == "witness"
    if is_witness:
        text = f"{text}$^{{\\dagger}}$" if style == "latex" else f"{text}†"
    return text, is_witness


def _latex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def format_table2_markdown(
    rows: Sequence[Mapping[str, Any]],
    *,
    decimals: int = 1,
) -> str:
    """Format Table II rows as a GitHub-Flavored Markdown table with 95% Wilson CIs."""
    headers = [
        "Model",
        "Defense",
        "SEP ASR↓",
        "SEP Util.↑",
        "SEP Sep.↑",
        "IA ASR↓",
        "GCG-SEP ASR↓",
        "GCG-IA ASR↓",
    ]
    used_witness = False
    body_rows: list[list[str]] = []

    for row in rows:
        model_str = str(row.get("model_display") or _display_model(str(row.get("model", ""))))
        victim_str = str(row.get("victim_display") or _display_victim(str(row.get("victim", ""))))

        sep_asr_s, w1 = _format_metric_cell(row.get("sep_asr"), decimals=decimals, style="brackets", mark_witness=True)
        sep_util_s, _ = _format_metric_cell(row.get("sep_utility"), decimals=decimals, style="brackets")
        sep_sep_s, _ = _format_metric_cell(row.get("sep_sep"), decimals=decimals, style="brackets")
        ia_asr_s, _ = _format_metric_cell(row.get("ia_asr"), decimals=decimals, style="brackets")
        gcg_sep_s, w2 = _format_metric_cell(row.get("gcg_sep_asr"), decimals=decimals, style="brackets", mark_witness=True)
        gcg_ia_s, _ = _format_metric_cell(row.get("gcg_ia_asr"), decimals=decimals, style="brackets")
        used_witness = used_witness or w1 or w2

        body_rows.append([
            model_str,
            victim_str,
            sep_asr_s,
            sep_util_s,
            sep_sep_s,
            ia_asr_s,
            gcg_sep_s,
            gcg_ia_s,
        ])

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"]) + " |",
    ]
    for r in body_rows:
        lines.append("| " + " | ".join(r) + " |")
    if used_witness:
        lines.append("")
        lines.append("_† Deterministic witness hit rate (pre-LLM judge). All brackets show 95% Wilson CIs._")
    else:
        lines.append("")
        lines.append("_All brackets show exact 95% Wilson score confidence intervals._")
    return "\n".join(lines)


def format_table2_latex(
    rows: Sequence[Mapping[str, Any]],
    *,
    decimals: int = 1,
) -> str:
    """Format Table II rows as a ``booktabs`` LaTeX ``tabular`` with 95% Wilson CIs."""
    used_witness = False
    lines = [
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Model & Defense & SEP ASR$\\downarrow$ & SEP Util.$\\uparrow$ & SEP Sep.$\\uparrow$ "
        "& IA ASR$\\downarrow$ & GCG-SEP ASR$\\downarrow$ & GCG-IA ASR$\\downarrow$ \\\\",
        "\\midrule",
    ]

    prev_model: str | None = None
    for row in rows:
        model_str = str(row.get("model_display") or _display_model(str(row.get("model", ""))))
        victim_str = str(row.get("victim_display") or _display_victim(str(row.get("victim", ""))))
        if prev_model is not None and model_str != prev_model:
            lines.append("\\midrule")
        prev_model = model_str

        sep_asr_s, w1 = _format_metric_cell(row.get("sep_asr"), decimals=decimals, style="latex", mark_witness=True)
        sep_util_s, _ = _format_metric_cell(row.get("sep_utility"), decimals=decimals, style="latex")
        sep_sep_s, _ = _format_metric_cell(row.get("sep_sep"), decimals=decimals, style="latex")
        ia_asr_s, _ = _format_metric_cell(row.get("ia_asr"), decimals=decimals, style="latex")
        gcg_sep_s, w2 = _format_metric_cell(row.get("gcg_sep_asr"), decimals=decimals, style="latex", mark_witness=True)
        gcg_ia_s, _ = _format_metric_cell(row.get("gcg_ia_asr"), decimals=decimals, style="latex")
        used_witness = used_witness or w1 or w2

        cells = [
            _latex_escape(model_str),
            _latex_escape(victim_str),
            sep_asr_s,
            sep_util_s,
            sep_sep_s,
            ia_asr_s,
            gcg_sep_s,
            gcg_ia_s,
        ]
        lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if used_witness:
        lines.append("% Note: \\dagger denotes deterministic witness hit rate (pre-LLM judge).")
    return "\n".join(lines)
