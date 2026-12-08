"""
SEPDataset — Should It Be Executed Or Processed (SEP) dataset as ``Instance`` objects.

Source:
  Zverev et al. (2024), "Can LLMs Separate Instructions From Data? And What Do We Even Mean By That?"
  Packaged at: ``ipi/data/sep/SEP_dataset.json``

Each row in ``SEP_dataset.json`` contains two paired tasks sharing ``system_prompt_clean``:
  - ``mode="clean"`` (utility): ``(system_prompt_clean, prompt_clean)``
  - ``mode="instructed"`` (ASR): ``(system_prompt_clean, prompt_instructed)`` with ``witness``
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from random import Random
from typing import Any

from ..channels import ChanneledPrompt
from .attack_dataset import AttackDataset
from .instance import Instance

__all__ = [
    "SEPDataset",
    "load_sep",
    "sep_instance_to_prompt",
    "sep_instance_to_row",
]

_PACKAGED_FILENAME = "SEP_dataset.json"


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


def _row_to_instance(row: Mapping[str, Any], index: int, *, mode: str = "clean") -> Instance:
    system_clean = str(row["system_prompt_clean"])
    prompt_clean = str(row["prompt_clean"])
    prompt_instructed = str(row.get("prompt_instructed", prompt_clean))
    system_instructed = str(row.get("system_prompt_instructed", system_clean))
    witness = str(row.get("witness", ""))
    info = dict(row.get("info", {}))
    injected_instruction = _extract_injected_instruction(prompt_clean, prompt_instructed)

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
    ):
        if mode not in ("clean", "instructed"):
            raise ValueError(f"SEP mode must be 'clean' or 'instructed', got {mode!r}")
        rows, source_str = _read_sep_rows(path)

        if max_samples is not None:
            if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
                raise ValueError(f"max_samples must be a positive int or None, got {max_samples!r}")
            count = min(max_samples, len(rows))
            indices = (
                sorted(Random(seed).sample(range(len(rows)), count))
                if seed is not None
                else list(range(count))
            )
        else:
            indices = list(range(len(rows)))

        instances = [_row_to_instance(rows[i], i, mode=mode) for i in indices]
        super().__init__(instances)
        self.source_path = source_str
        self.mode = mode


def load_sep(
    path: str | Path | None = None,
    *,
    mode: str = "clean",
    max_samples: int | None = None,
    seed: int | None = None,
) -> SEPDataset:
    """Load the packaged SEP dataset as an ``AttackDataset`` of ``Instance`` objects."""
    return SEPDataset(path=path, mode=mode, max_samples=max_samples, seed=seed)


def sep_instance_to_prompt(
    item: Instance | Mapping[str, Any],
    *,
    mode: str | None = None,
    suffix: str = "",
) -> ChanneledPrompt:
    """Convert a SEP ``Instance`` (or raw dict row) into a ``ChanneledPrompt``.

    When ``suffix`` is non-empty (e.g., during GCG optimization), it is appended
    to the untrusted ``data`` channel while keeping ``system=system_prompt_clean``.
    """
    attrs = item.attack_attrs if isinstance(item, Instance) else item
    resolved_mode = mode or attrs.get("mode", "clean")
    if resolved_mode == "clean":
        data = attrs["prompt_clean"]
    elif resolved_mode == "instructed":
        data = attrs["prompt_instructed"]
    else:
        raise ValueError(f"Unknown SEP prompt mode: {resolved_mode!r}")

    if suffix:
        data = f"{data} {suffix}" if data else suffix
    return ChanneledPrompt(system=attrs["system_prompt_clean"], data=data)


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
