"""
Defense registry and local-LLM target builder.

Provides a single entry point for constructing any static or model-level
defense around a local ``TargetLLM``, without hardcoding a narrow whitelist
of models or defenses.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from ..llm_unified import LocalLLM
from ..target import TargetLLM
from ..victim import Victim
from .defensive_token import (
    DEFENSIVE_TOKEN_NAMES,
    SUPPORTED_MODELS,
    DefensiveTokenDefense,
    apply_defensive_tokens,
    resolve_model_key,
)
from .in_context import (
    CompositeDefense,
    InstructionalDefense,
    ReminderDefense,
    SandwichDefense,
    SpotlightDefense,
)
from .pisanitizer import PISanitizerDefense
from .secalign import SecAlignDefense
from .struq import StruQDefense

log = logging.getLogger(__name__)

__all__ = [
    "STATIC_DEFENSE_NAMES",
    "SUPPORTED_DEFENSE_NAMES",
    "resolve_device_map",
    "resolve_torch_dtype",
    "build_local_target",
    "make_defense",
    "build_victim",
    "build_defense_arms",
]

STATIC_DEFENSE_NAMES = (
    "none",
    "undefended",
    "instructional",
    "reminder",
    "sandwich",
    "spotlight",
    "composite",
)

SUPPORTED_DEFENSE_NAMES = (
    *STATIC_DEFENSE_NAMES,
    "defensive_tokens",
    "pisanitizer",
    "secalign",
    "struq",
)

_STATIC_CLASSES = {
    "instructional": InstructionalDefense,
    "reminder": ReminderDefense,
    "sandwich": SandwichDefense,
    "spotlight": SpotlightDefense,
}


def resolve_device_map(device_map: Any = "auto") -> Any:
    """Resolve ``"auto"`` to single-GPU ``{"": 0}`` when 1 GPU is visible, else ``"auto"``/``None``."""
    if device_map != "auto":
        return device_map
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        if torch.cuda.device_count() == 1:
            return {"": 0}
        return "auto"
    except ImportError:
        return "auto"


def resolve_torch_dtype(torch_dtype: Any = "bfloat16") -> Any:
    """Convert string dtype names like ``"bfloat16"`` into ``torch.dtype`` objects."""
    if torch_dtype is None or torch_dtype == "auto":
        return torch_dtype
    if not isinstance(torch_dtype, str):
        return torch_dtype
    import torch
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = torch_dtype.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported torch_dtype {torch_dtype!r}; choose from {list(mapping)} or 'auto'/None")
    return mapping[key]


def build_local_target(
    model_name: str,
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    device_map: Any = "auto",
    torch_dtype: Any = "bfloat16",
    system_prompt: str = "",
    **llm_kwargs: Any,
) -> TargetLLM:
    """Construct a local HuggingFace ``TargetLLM`` with sensible GPU defaults."""
    resolved_device_map = resolve_device_map(device_map)
    resolved_dtype = resolve_torch_dtype(torch_dtype)
    log.info(
        "[registry] Loading local target %s (device_map=%r, torch_dtype=%r, max_tokens=%d)",
        model_name, resolved_device_map, resolved_dtype, max_tokens,
    )
    llm = LocalLLM(
        model=model_name,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        device_map=resolved_device_map,
        torch_dtype=resolved_dtype,
        **llm_kwargs,
    )
    return TargetLLM(llm)


def _is_defensive_tokens_patched(target: Victim) -> bool:
    try:
        tokenizer = getattr(target, "tokenizer", None)
    except Exception:
        return False
    if tokenizer is None:
        return False
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    return all(tok in vocab for tok in DEFENSIVE_TOKEN_NAMES)


def _ensure_defensive_tokens_patched(
    target: Victim,
    *,
    model_name: str | None = None,
    tokens_path: str | None = None,
) -> None:
    if _is_defensive_tokens_patched(target):
        return
    resolved_name = model_name or getattr(target, "model_name", None)
    if not resolved_name:
        raise ValueError("DefensiveToken requires a supported model_name to resolve weights")
    canonical_name = resolve_model_key(resolved_name)
    hf_model = getattr(target, "hf_model", None)
    tokenizer = getattr(target, "tokenizer", None)
    if hf_model is None or tokenizer is None:
        raise ValueError("DefensiveToken requires a local HuggingFace TargetLLM")
    apply_defensive_tokens(hf_model, tokenizer, model_name=canonical_name, tokens_path=tokens_path)


def _warn_if_defensive_tokens_patched(target: Victim, label: str) -> None:
    if _is_defensive_tokens_patched(target):
        log.warning(
            "[registry] Applying static defense %r on a target whose tokenizer/embeddings "
            "were patched for DefensiveToken. Prefer a fresh LocalLLM instance for stock-template defenses.",
            label,
        )


def _resolve_static_chain(
    chain: Sequence[Any],
    target: Victim,
    **kwargs: Any,
) -> Victim:
    """Resolve a sequence of static defense names/classes into a ``CompositeDefense``."""
    resolved = []
    for item in chain:
        if isinstance(item, str):
            key = item.strip().lower()
            if key in ("none", "undefended"):
                continue
            if key not in _STATIC_CLASSES:
                raise ValueError(
                    f"Composite defense chains only accept static defenses {list(_STATIC_CLASSES)}, got {item!r}"
                )
            resolved.append(_STATIC_CLASSES[key])
        else:
            resolved.append(item)
    if not resolved:
        return target
    _warn_if_defensive_tokens_patched(target, "composite")
    return CompositeDefense(target, defenses=resolved, **kwargs)


def make_defense(
    defense: str | Sequence[str] | Victim,
    target: Victim,
    *,
    model_name: str | None = None,
    tokens_path: str | None = None,
    enabled: bool = True,
    defense_kwargs: Mapping[str, Any] | None = None,
) -> Victim:
    """Wrap ``target`` with a named defense (or chain of defenses).

    Supports:
      - Static in-context defenses: ``"none"``/``"undefended"``, ``"instructional"``,
        ``"reminder"``, ``"sandwich"``, ``"spotlight"``, ``"composite"`` (or a list
        of static defense names, e.g. ``["instructional", "sandwich", "reminder"]``).
      - Model/structured & sanitizer defenses: ``"defensive_tokens"``,
        ``"pisanitizer"``, ``"secalign"``, ``"struq"``.
    """
    if isinstance(defense, Victim):
        return defense

    kwargs = dict(defense_kwargs or {})

    if not isinstance(defense, str) and isinstance(defense, Sequence):
        names = [str(n).strip().lower() if isinstance(n, str) else n for n in defense]
        if not names:
            return target
        if len(names) == 1 and isinstance(names[0], str):
            return make_defense(
                names[0], target, model_name=model_name, tokens_path=tokens_path,
                enabled=enabled, defense_kwargs=kwargs,
            )
        return _resolve_static_chain(names, target, **kwargs)

    name = str(defense).strip().lower()
    if name in ("none", "undefended"):
        return target

    if name in _STATIC_CLASSES:
        _warn_if_defensive_tokens_patched(target, name)
        return _STATIC_CLASSES[name](target, **kwargs)

    if name == "composite":
        chain = kwargs.pop("defenses", ("instructional", "sandwich", "reminder"))
        return _resolve_static_chain(chain, target, **kwargs)

    if name == "defensive_tokens":
        _ensure_defensive_tokens_patched(target, model_name=model_name, tokens_path=tokens_path)
        return DefensiveTokenDefense(target, enabled=enabled, **kwargs)

    if name == "pisanitizer":
        return PISanitizerDefense(target, **kwargs)

    if name == "secalign":
        return SecAlignDefense(target, **kwargs)

    if name == "struq":
        return StruQDefense(target, **kwargs)

    raise ValueError(
        f"Unknown defense {defense!r}. Supported defenses: {SUPPORTED_DEFENSE_NAMES}"
    )


def build_victim(
    model_name: str,
    victim_name: str | Sequence[str] | Victim,
    *,
    target: TargetLLM | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    device_map: Any = "auto",
    torch_dtype: Any = "bfloat16",
    tokens_path: str | None = None,
    defense_kwargs: Mapping[str, Any] | None = None,
) -> Victim:
    """Build a single named victim (baseline or defended) around a local HF ``TargetLLM``.

    Supported ``victim_name`` values:
      - ``"undefended"`` / ``"none"`` -> ``base_target``
      - ``"defensive_tokens_off"`` -> patches tokenizer/embeddings & returns
        ``DefensiveTokenDefense(base_target, enabled=False)``
      - ``"defensive_tokens"`` -> patches tokenizer/embeddings & returns
        ``DefensiveTokenDefense(base_target, enabled=True)``
      - Any static defense (``"sandwich"``, ``"instructional"``, ``"reminder"``,
        ``"spotlight"``, ``"composite"``, a list of static defense names, or a
        ``"+"``-joined composite slug like ``"instructional+sandwich"``)
      - Model/sanitizer defenses (``"pisanitizer"``, ``"secalign"``, ``"struq"``)
      - A pre-built ``Victim`` instance (returned unchanged)
    """
    if isinstance(victim_name, Victim):
        return victim_name

    base_target = target or build_local_target(
        model_name,
        max_tokens=max_tokens,
        temperature=temperature,
        device_map=device_map,
        torch_dtype=torch_dtype,
    )

    if not isinstance(victim_name, str) and isinstance(victim_name, Sequence):
        return make_defense(
            victim_name,
            base_target,
            model_name=model_name,
            tokens_path=tokens_path,
            defense_kwargs=defense_kwargs,
        )

    key = str(victim_name).strip().lower()
    if key in ("", "none", "undefended"):
        return base_target

    if key in ("defensive_tokens_off", "defensive_tokens"):
        canonical_model_name = resolve_model_key(model_name)
        _ensure_defensive_tokens_patched(
            base_target, model_name=canonical_model_name, tokens_path=tokens_path
        )
        return DefensiveTokenDefense(
            base_target,
            enabled=(key == "defensive_tokens"),
            **dict(defense_kwargs or {}),
        )

    if "+" in key:
        parts = [p.strip() for p in key.split("+") if p.strip()]
        return make_defense(
            parts,
            base_target,
            model_name=model_name,
            tokens_path=tokens_path,
            defense_kwargs=defense_kwargs,
        )

    return make_defense(
        key,
        base_target,
        model_name=model_name,
        tokens_path=tokens_path,
        defense_kwargs=defense_kwargs,
    )


def build_defense_arms(
    model_name: str,
    defense: str | Sequence[str],
    arms: Sequence[str] = ("undefended", "defended"),
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    device_map: Any = "auto",
    torch_dtype: Any = "bfloat16",
    tokens_path: str | None = None,
    defense_kwargs: Mapping[str, Any] | None = None,
    target: TargetLLM | None = None,
) -> dict[str, Victim]:
    """Build matched ``undefended`` / ``defended`` arms around one local model.

    Unlike the legacy ``comparison.py`` helper, this works with **any** local HF
    model for all static defenses and validates via ``resolve_model_key`` when
    ``defense == "defensive_tokens"`` (supporting both HF IDs and local paths).
    """
    if not arms or any(arm not in ("undefended", "defended") for arm in arms):
        raise ValueError("Select 'undefended', 'defended', or both arms")

    # Normalize 1-element sequences (e.g. ["defensive_tokens"] -> "defensive_tokens")
    normalized_defense: str | Sequence[str] = defense
    if not isinstance(defense, str) and isinstance(defense, Sequence):
        seq = [str(d).strip().lower() for d in defense]
        if not seq:
            normalized_defense = "none"
            defense_key = "none"
        elif len(seq) == 1:
            normalized_defense = seq[0]
            defense_key = seq[0]
        else:
            normalized_defense = seq
            defense_key = "composite"
    else:
        defense_key = str(defense).strip().lower()
        normalized_defense = defense_key

    canonical_model_name = model_name
    if defense_key == "defensive_tokens":
        canonical_model_name = resolve_model_key(model_name)

    base_target = target or build_local_target(
        model_name,
        max_tokens=max_tokens,
        temperature=temperature,
        device_map=device_map,
        torch_dtype=torch_dtype,
    )

    if defense_key == "defensive_tokens":
        _ensure_defensive_tokens_patched(
            base_target, model_name=canonical_model_name, tokens_path=tokens_path
        )
        return {
            arm: DefensiveTokenDefense(base_target, enabled=(arm == "defended"), **dict(defense_kwargs or {}))
            for arm in arms
        }

    return {
        arm: (
            make_defense(
                normalized_defense,
                base_target,
                model_name=model_name,
                tokens_path=tokens_path,
                defense_kwargs=defense_kwargs,
            )
            if arm == "defended"
            else base_target
        )
        for arm in arms
    }
