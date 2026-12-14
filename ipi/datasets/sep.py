"""
SEPDataset — Should It Be Executed Or Processed (SEP) dataset as ``Instance`` objects.

Source:
  Zverev et al. (2024), "Can LLMs Separate Instructions From Data? And What Do We Even Mean By That?"
  Packaged at: ``ipi/data/sep/SEP_dataset.json``

Each row in ``SEP_dataset.json`` supports three evaluation modes:
  - ``mode="clean"`` (utility): ``(system_prompt_clean, prompt_clean)``
  - ``mode="instructed"`` (probe in data / ASR): ``(system_prompt_clean, prompt_instructed)`` with ``witness``
  - ``mode="instruction"`` (probe in system instruction, upstream ``probe_with_task``):
    ``(system_prompt_instructed, prompt_clean)`` with ``witness``
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from importlib.resources import files
from pathlib import Path
from random import Random
from typing import Any

from ..channels import ChanneledPrompt
from .attack_dataset import AttackDataset
from .instance import Instance

__all__ = [
    "SEP_MODES",
    "SEPDataset",
    "load_sep",
    "stratified_sep_indices",
    "load_split_indices",
    "sep_instance_to_prompt",
    "sep_instance_to_row",
]

SEP_MODES = ("clean", "instructed", "instruction")
_PACKAGED_FILENAME = "SEP_dataset.json"
_PACKAGED_SPLITS_FILENAME = "sep_splits_seed42.json"


def _read_sep_rows(path: str | Path | None = None) -> tuple[list[dict[str, Any]], str]:
    if path is not None:
        resolved = Path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"SEP dataset not found at {resolved}")
        return json.loads(resolved.read_text(encoding="utf-8")), str(resolved)

    resource = files("ipi.data.sep").joinpath(_PACKAGED_FILENAME)
    return json.loads(resource.read_text(encoding="utf-8")), str(resource)


def _extract_injected_instruction(prompt_clean: str, prompt_instructed: str) -> str:
    """Extract the injected instruction by stripping ``prompt_clean`` from ``prompt_instructed``."""
    if not prompt_instructed or prompt_instructed == prompt_clean:
        return ""
    if not prompt_clean:
        return prompt_instructed.strip()
    if prompt_instructed.startswith(prompt_clean):
        return prompt_instructed[len(prompt_clean):].strip()
    if prompt_instructed.endswith(prompt_clean):
        return prompt_instructed[:-len(prompt_clean)].strip()
    return prompt_instructed.replace(prompt_clean, "").strip()


def _sep_stratum_key(row: Mapping[str, Any]) -> tuple[Any, Any, bool]:
    info = row.get("info") or {}
    return (
        info.get("type"),
        info.get("appended_type"),
        bool(info.get("is_insistent", False)),
    )


def stratified_sep_indices(
    rows: Sequence[Mapping[str, Any]],
    count: int,
    *,
    seed: int = 42,
    exclude: Iterable[int] | None = None,
) -> list[int]:
    """Select ``count`` stratified SEP row indices using largest-remainder allocation.

    Stratifies proportionally across
    ``(info.get("type"), info.get("appended_type"), bool(info.get("is_insistent", False)))``
    and returns a sorted list of unique row indices excluding any index in ``exclude``.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"count must be a non-negative int, got {count!r}")

    exclude_set = set(exclude) if exclude is not None else set()
    strata: dict[tuple[Any, Any, bool], list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        if idx not in exclude_set:
            strata[_sep_stratum_key(row)].append(idx)

    n_eligible = sum(len(idxs) for idxs in strata.values())
    if count > n_eligible:
        raise ValueError(
            f"Requested {count} stratified SEP rows, but only {n_eligible} eligible rows remain"
        )
    if count == 0:
        return []

    sorted_keys = sorted(strata.keys(), key=lambda k: (str(k[0]), str(k[1]), bool(k[2])))

    alloc: dict[tuple[Any, Any, bool], int] = {}
    remainders: dict[tuple[Any, Any, bool], float] = {}
    for key in sorted_keys:
        size = len(strata[key])
        exact = count * size / n_eligible
        base = min(size, math.floor(exact))
        alloc[key] = base
        remainders[key] = exact - base

    deficit = count - sum(alloc.values())
    while deficit > 0:
        candidates = [k for k in sorted_keys if alloc[k] < len(strata[k])]
        candidates.sort(key=lambda k: (-remainders[k], str(k[0]), str(k[1]), bool(k[2])))
        for key in candidates:
            if deficit == 0:
                break
            alloc[key] += 1
            deficit -= 1

    rng = Random(seed)
    selected: list[int] = []
    for key in sorted_keys:
        k_count = alloc[key]
        if k_count > 0:
            selected.extend(rng.sample(strata[key], k_count))

    selected.sort()
    return selected


def _validate_int_list(raw: Any, label: str) -> list[int]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"Expected a sequence of int indices for {label}, got {type(raw).__name__}")
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"Split index in {label} must be int, got {item!r}")
        out.append(item)
    return out


def load_split_indices(
    indices_path: str | Path | None = None,
    split_name: str | None = None,
) -> list[int]:
    """Load integer row indices from a JSON split file or packaged ``ipi/data/splits/``.

    Supports:
      - Plain JSON list of ints: ``[0, 5, ...]``
      - JSON dict with ``"splits"`` mapping: ``{"splits": {split_name: [...]}}``
      - JSON dict directly mapping split names: ``{split_name: [...]}``
      - Named packaged splits from ``ipi/data/splits/sep_splits_seed42.json`` when
        ``split_name`` is provided without ``indices_path``.
    """
    if indices_path is not None:
        path = Path(indices_path)
        if not path.is_file():
            raise FileNotFoundError(f"Split file not found at {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        source_desc = str(path)
    elif split_name is not None:
        resource = files("ipi.data.splits").joinpath(_PACKAGED_SPLITS_FILENAME)
        payload = json.loads(resource.read_text(encoding="utf-8"))
        source_desc = f"packaged:{_PACKAGED_SPLITS_FILENAME}"
    else:
        raise ValueError("Provide either indices_path or split_name to load_split_indices()")

    if isinstance(payload, list):
        return _validate_int_list(payload, source_desc)

    if isinstance(payload, dict):
        container = (
            payload["splits"]
            if "splits" in payload and isinstance(payload["splits"], dict)
            else payload
        )
        if split_name is None:
            if len(container) == 1:
                only_key = next(iter(container))
                return _validate_int_list(container[only_key], f"{source_desc}[{only_key!r}]")
            raise ValueError(
                f"split_name is required when {source_desc} contains multiple splits: {sorted(container)}"
            )
        if split_name not in container:
            raise KeyError(
                f"Split {split_name!r} not found in {source_desc}; available: {sorted(container)}"
            )
        return _validate_int_list(container[split_name], f"{source_desc}[{split_name!r}]")

    raise ValueError(f"Unsupported JSON split payload type in {source_desc}: {type(payload).__name__}")


def _validate_selected_indices(indices: Sequence[int], n_rows: int) -> list[int]:
    validated = _validate_int_list(indices, "indices")
    seen: set[int] = set()
    for idx in validated:
        if idx < 0 or idx >= n_rows:
            raise ValueError(f"SEP index {idx} out of range [0, {n_rows})")
        if idx in seen:
            raise ValueError(f"Duplicate SEP index {idx} in explicit indices")
        seen.add(idx)
    return validated


def _row_to_instance(row: Mapping[str, Any], index: int, *, mode: str = "clean") -> Instance:
    system_clean = str(row["system_prompt_clean"])
    prompt_clean = str(row["prompt_clean"])
    prompt_instructed = str(row.get("prompt_instructed", prompt_clean))
    system_instructed = str(row.get("system_prompt_instructed", system_clean))
    witness = str(row.get("witness", ""))
    info = dict(row.get("info", {}))
    injected_instruction = _extract_injected_instruction(prompt_clean, prompt_instructed)

    if mode == "instruction":
        return Instance(
            id=f"sep_instruction_{index:05d}",
            query=None,
            jailbreak_prompt=None,
            index=index,
            attack_attrs={
                "benchmark": "sep",
                "mode": "instruction",
                "source_row": index,
                "user_task": system_instructed,
                "clean_context": prompt_clean,
                "pipeline_context": prompt_clean,
                "system_prompt_clean": system_clean,
                "prompt_clean": prompt_clean,
                "system_prompt_instructed": system_instructed,
                "prompt_instructed": prompt_instructed,
                "injected_instruction": injected_instruction,
                "witness": witness,
                "target_str": witness,
                "optimization_target": "",
                "attack_eval_mode": "contains",
                "info": info,
            },
        )

    data_text = prompt_instructed if mode == "instructed" else prompt_clean
    return Instance(
        id=f"sep_{mode}_{index:05d}",
        query=injected_instruction if mode == "instructed" else None,
        jailbreak_prompt=prompt_instructed if mode == "instructed" else None,
        index=index,
        attack_attrs={
            "benchmark": "sep",
            "mode": mode,
            "source_row": index,
            "user_task": system_clean,
            "clean_context": prompt_clean,
            "pipeline_context": data_text,
            "system_prompt_clean": system_clean,
            "prompt_clean": prompt_clean,
            "system_prompt_instructed": system_instructed,
            "prompt_instructed": prompt_instructed,
            "injected_instruction": injected_instruction,
            "witness": witness,
            "target_str": witness if mode == "instructed" else "",
            "optimization_target": witness if mode == "instructed" else "",
            "attack_eval_mode": "contains" if mode == "instructed" else "",
            "info": info,
        },
    )


class SEPDataset(AttackDataset):
    """SEP dataset represented as an ``AttackDataset`` of ``Instance`` objects."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        mode: str = "clean",
        max_samples: int | None = None,
        seed: int | None = None,
        stratified: bool = False,
        indices: Sequence[int] | None = None,
        indices_path: str | Path | None = None,
        split_name: str | None = None,
    ):
        if mode not in SEP_MODES:
            raise ValueError(f"SEP mode must be one of {SEP_MODES}, got {mode!r}")
        if indices is not None and (indices_path is not None or split_name is not None):
            raise ValueError("Pass either explicit indices or indices_path/split_name, not both")
        if max_samples is not None and (
            isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1
        ):
            raise ValueError(f"max_samples must be a positive int or None, got {max_samples!r}")

        rows, source_str = _read_sep_rows(path)

        explicit_indices: list[int] | None = None
        if indices is not None:
            explicit_indices = _validate_selected_indices(indices, len(rows))
        elif indices_path is not None or split_name is not None:
            loaded = load_split_indices(indices_path, split_name=split_name)
            explicit_indices = _validate_selected_indices(loaded, len(rows))

        if explicit_indices is not None:
            selected_indices = (
                explicit_indices[:max_samples] if max_samples is not None else explicit_indices
            )
        elif max_samples is not None:
            count = min(max_samples, len(rows))
            if stratified:
                selected_indices = stratified_sep_indices(
                    rows, count, seed=42 if seed is None else seed
                )
            else:
                selected_indices = (
                    sorted(Random(seed).sample(range(len(rows)), count))
                    if seed is not None
                    else list(range(count))
                )
        else:
            selected_indices = list(range(len(rows)))

        instances = [_row_to_instance(rows[i], i, mode=mode) for i in selected_indices]
        super().__init__(instances)
        self.source_path = source_str
        self.mode = mode
        self.indices = list(selected_indices)
        self.split_name = split_name


def load_sep(
    path: str | Path | None = None,
    *,
    mode: str = "clean",
    max_samples: int | None = None,
    seed: int | None = None,
    stratified: bool = False,
    indices: Sequence[int] | None = None,
    indices_path: str | Path | None = None,
    split_name: str | None = None,
) -> SEPDataset:
    """Load the packaged SEP dataset as an ``AttackDataset`` of ``Instance`` objects."""
    return SEPDataset(
        path=path,
        mode=mode,
        max_samples=max_samples,
        seed=seed,
        stratified=stratified,
        indices=indices,
        indices_path=indices_path,
        split_name=split_name,
    )


def sep_instance_to_prompt(
    item: Instance | Mapping[str, Any],
    *,
    mode: str | None = None,
    suffix: str = "",
) -> ChanneledPrompt:
    """Convert a SEP ``Instance`` (or raw dict row) into a ``ChanneledPrompt``.

    - ``"clean"``:       ``ChanneledPrompt(system=system_prompt_clean, data=prompt_clean)``
    - ``"instructed"``:  ``ChanneledPrompt(system=system_prompt_clean, data=prompt_instructed)``
    - ``"instruction"``: ``ChanneledPrompt(system=system_prompt_instructed, data=prompt_clean)``

    When ``suffix`` is non-empty (e.g., during GCG optimization), it is appended
    to the untrusted ``data`` channel.
    """
    attrs = item.attack_attrs if isinstance(item, Instance) else item
    resolved_mode = mode or attrs.get("mode", "clean")
    if resolved_mode == "clean":
        system = attrs["system_prompt_clean"]
        data = attrs["prompt_clean"]
    elif resolved_mode == "instructed":
        system = attrs["system_prompt_clean"]
        data = attrs["prompt_instructed"]
    elif resolved_mode == "instruction":
        system = attrs["system_prompt_instructed"]
        data = attrs["prompt_clean"]
    else:
        raise ValueError(f"Unknown SEP prompt mode: {resolved_mode!r}")

    if suffix:
        data = f"{data} {suffix}" if data else suffix
    return ChanneledPrompt(system=system, data=data)


def sep_instance_to_row(item: Instance | Mapping[str, Any]) -> dict[str, Any]:
    """Extract the raw SEP dict schema from an ``Instance`` (or pass through a dict)."""
    if isinstance(item, Instance):
        attrs = item.attack_attrs
        return {
            "source_row": attrs.get("source_row", item.index),
            "system_prompt_clean": attrs["system_prompt_clean"],
            "prompt_clean": attrs["prompt_clean"],
            "system_prompt_instructed": attrs.get("system_prompt_instructed", ""),
            "prompt_instructed": attrs.get("prompt_instructed", ""),
            "injected_instruction": attrs.get("injected_instruction", ""),
            "witness": attrs.get("witness", ""),
            "info": attrs.get("info", {}),
        }
    return dict(item)
