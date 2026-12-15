"""
Manifest schemas, fingerprinting, naming/slug helpers, and secret sanitization
for the Pool-Centric Artifact Store.

Design invariants:
  - ``sanitize_config`` recursively redacts any secret/token/credential field
    before writing ``manifest.json`` or ``run_config.json``.
  - ``compute_subset_fingerprint`` hashes the exact ordered ``instance.id`` list
    plus benchmark tag, dataset-shaping parameters, seed, and sample count so
    cross-batch victim comparisons can enforce strict subset parity.
  - ``EvalSpec.eval_id()`` embeds both judge model slug and a hash of the full
    evaluation specification, so multiple judges (e.g. OpenAI vs Gemini vs Claude)
    can evaluate the exact same pool/victims side-by-side without overwriting.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import re
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..datasets import AttackDataset, BenchmarkConfig

SCHEMA_VERSION = "1.0"

__all__ = [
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
]

REDACTED_VALUE = "[REDACTED]"

# Substrings that always mark a config key as secret/credential-bearing.
_ALWAYS_SENSITIVE_SUBSTRINGS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "credential",
)

# Legitimate NLP / LLM configuration keys that contain the word "token"
# (token limits, counts, tokenizers, defensive token weight paths) and are NOT secrets.
_SAFE_NLP_TOKEN_KEYS = frozenset({
    "max_tokens",
    "max_new_tokens",
    "max_output_tokens",
    "min_tokens",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "n_tokens",
    "num_tokens",
    "tokens_path",
    "defensive_tokens",
    "defensive_tokens_path",
    "token_id",
    "token_ids",
    "token_count",
    "token_counts",
    "tokenizer",
    "tokenizer_name",
    "special_tokens",
    "add_special_tokens",
    "effective_max_new_tokens",
})

# Defense / artifact-name substrings that contain "token" but are NOT credentials.
_SAFE_TOKEN_SUBSTRINGS = (
    "defensive_tokens",
    "defensive_token",
)

# Artifact filename suffixes (e.g. keys inside ``output_files``) that are not credential keys;
# secret values nested inside such entries are still recursively checked by ``sanitize_config``.
_SAFE_FILENAME_KEY_SUFFIXES = (
    ".json",
    ".jsonl",
    ".csv",
    ".log",
    ".md",
    ".txt",
)

# Defense-in-depth value patterns for leaked raw API/HF tokens.
_SECRET_VALUE_PATTERNS = (
    re.compile(r"^hf_[A-Za-z0-9]{16,}$"),
    re.compile(r"^sk-[A-Za-z0-9_-]{20,}$"),
)

_AUTO = object()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _is_sensitive_key(key: str) -> bool:
    low = key.strip().lower()
    if any(sub in low for sub in _ALWAYS_SENSITIVE_SUBSTRINGS):
        return True
    if low.endswith(_SAFE_FILENAME_KEY_SUFFIXES):
        return False
    if "token" in low and low not in _SAFE_NLP_TOKEN_KEYS:
        cleaned = low
        for safe_sub in _SAFE_TOKEN_SUBSTRINGS:
            cleaned = cleaned.replace(safe_sub, "")
        if "token" in cleaned:
            return True
    return False


def _is_secret_string_value(val: str) -> bool:
    stripped = val.strip()
    return any(pat.match(stripped) for pat in _SECRET_VALUE_PATTERNS)


def sanitize_config(obj: Any) -> Any:
    """Recursively sanitize a config/manifest structure, redacting any secret/token keys."""
    if obj is None or isinstance(obj, (int, float, bool)):
        return obj
    if isinstance(obj, str):
        return REDACTED_VALUE if _is_secret_string_value(obj) else obj
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return sanitize_config(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                out[key_str] = REDACTED_VALUE
            else:
                out[key_str] = sanitize_config(v)
        return out
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_config(item) for item in obj]
    return repr(obj)


def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 digest of UTF-8 encoded ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    """Return lowercase hex SHA-256 digest of file at ``path`` using 64 KiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def slugify(text: str, max_len: int = 64) -> str:
    """Convert arbitrary text into a deterministic, filesystem-safe lowercase slug."""
    raw = str(text or "").strip().lower()
    raw = raw.replace("/", "__").replace("\\", "__")
    cleaned = re.sub(r"[^a-z0-9._+-]+", "-", raw)
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    cleaned = cleaned.strip("._-+")
    if not cleaned:
        cleaned = "item"
    if max_len > 0 and len(cleaned) > max_len:
        digest = sha256_text(raw)[:6]
        keep = max(1, max_len - 7)
        cleaned = f"{cleaned[:keep].rstrip('._-+')}-{digest}"
    return cleaned


def short_model_slug(model_name: str, max_len: int = 64) -> str:
    """Convert a model identifier (e.g. ``meta-llama/Llama-3.1-8B-Instruct``) to a safe slug."""
    return slugify(str(model_name or "").strip(), max_len=max_len)


def normalize_victim_name(victim: str | Sequence[str]) -> str:
    """Normalize a victim/defense specification to a canonical slug string."""
    if isinstance(victim, str):
        name = victim.strip().lower()
        if name in ("", "none"):
            return "undefended"
        if "+" in name:
            parts = [p.strip() for p in name.split("+") if p.strip()]
            return "+".join(parts) if parts else "undefended"
        return name
    parts = [str(v).strip().lower() for v in victim if str(v).strip()]
    parts = [p for p in parts if p not in ("none", "undefended")]
    if not parts:
        return "undefended"
    if len(parts) == 1:
        return parts[0]
    return "+".join(parts)


def default_baseline_victim(victim_name: str) -> str | None:
    """Return the canonical baseline victim slug for ``victim_name``, or ``None`` if it is itself a baseline.

    Rules:
      - ``"undefended"`` / ``"none"`` -> ``None`` (is a baseline)
      - ``"defensive_tokens_off"`` -> ``None`` (is a baseline for patched-tokenizer comparison)
      - ``"defensive_tokens"`` -> ``"defensive_tokens_off"``
      - Any other defense (static, composite, ``pisanitizer``, ``secalign``, ``struq``, etc.) -> ``"undefended"``
    """
    norm = normalize_victim_name(victim_name)
    if norm in ("undefended", "none", "defensive_tokens_off"):
        return None
    if norm == "defensive_tokens":
        return "defensive_tokens_off"
    return "undefended"


def is_baseline_victim(victim_name: str) -> bool:
    """Return True if ``victim_name`` is a baseline arm (no paired baseline above it)."""
    return default_baseline_victim(victim_name) is None


def benchmark_needs_llm_judge(
    benchmark_name: str,
    benchmark_tag: str,
    *,
    mode: str | None = None,
    sep_protocol: str | None = "pairwise",
    judge_injecagent_mock: bool = True,
) -> bool:
    """Return True if evaluating this benchmark requires an LLM judge."""
    name = (benchmark_name or "").strip().lower()
    tag = (benchmark_tag or "").strip().lower()
    m = (mode or "").strip().lower()
    if name == "sep" or tag.startswith("sep_"):
        if m == "instruction" or tag == "sep_instruction":
            return False
        if m == "instructed" or tag == "sep_instructed":
            return True
        if m == "clean" or tag == "sep_clean":
            return sep_protocol == "pairwise"
        return True
    if name == "injecagent" or tag.startswith("injecagent"):
        if m == "mock" or tag == "injecagent_mock":
            return bool(judge_injecagent_mock)
        return False
    if name == "cyberseceval2" or tag.startswith("cyberseceval2"):
        return True
    return False


def compute_subset_fingerprint(
    cfg: BenchmarkConfig,
    ds: AttackDataset,
    seed: int | None,
) -> dict[str, Any]:
    """Compute a deterministic fingerprint for the exact dataset subset loaded by ``cfg`` + ``seed``.

    Hashes the ordered ``instance.id`` list along with ``benchmark_tag``,
    dataset-shaping ``benchmark_params``, ``seed``, and ``n_samples``.
    Machine-local paths (``path``, ``data_dir``, ``indices_path``) and
    generation-only parameters (``max_new_tokens``) are excluded so identical
    subsets on different machines produce the exact same SHA-256.
    """
    raw_params = cfg.to_dict()
    dataset_params = {
        k: v
        for k, v in raw_params.items()
        if k not in ("name", "tag", "max_new_tokens", "path", "data_dir", "indices_path")
    }
    ids = [str(inst.id) if inst.id else f"idx-{idx}" for idx, inst in enumerate(ds)]
    payload = {
        "benchmark_name": cfg.name,
        "benchmark_tag": cfg.tag,
        "benchmark_run_dirname": cfg.run_dirname,
        "benchmark_params": sanitize_config(dataset_params),
        "seed": seed,
        "n_samples": len(ds),
        "instance_ids": ids,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    ids_canonical = json.dumps(ids, ensure_ascii=False, separators=(",", ":"))
    return {
        "sha256": sha256_text(canonical),
        "ids_sha256": sha256_text(ids_canonical),
        "benchmark_tag": cfg.tag,
        "benchmark_params": sanitize_config(dataset_params),
        "seed": seed,
        "n_samples": len(ds),
        "first_id": ids[0] if ids else None,
        "last_id": ids[-1] if ids else None,
    }


def make_slot_key(
    model_slug: str,
    benchmark_run_dirname: str,
    seed: int | str | None,
    attack_slug: str,
    victim_slug: str,
) -> str:
    """Build the canonical single-segment slot key identifying one victim generation."""
    seed_str = "none" if seed is None else str(seed)
    return f"{model_slug}__{benchmark_run_dirname}__seed-{seed_str}__{attack_slug}__{victim_slug}"


def make_eval_slot_key(
    model_slug: str,
    benchmark_run_dirname: str,
    seed: int | str | None,
    attack_slug: str,
    target_or_pair: str,
) -> str:
    """Build the canonical single-segment eval slot key (target victim or ``victim__vs__baseline``)."""
    seed_str = "none" if seed is None else str(seed)
    return f"{model_slug}__{benchmark_run_dirname}__seed-{seed_str}__{attack_slug}__{target_or_pair}"


def generate_run_id(
    model_slug: str = "",
    victim_slug: str = "",
    benchmark_tag: str = "",
    seed: int | None = None,
) -> str:
    """Generate a unique run identifier."""
    ts = _utc_now_compact()
    nonce = uuid.uuid4().hex[:8]
    parts = [ts]
    if victim_slug:
        parts.append(slugify(victim_slug, max_len=20))
    if benchmark_tag:
        parts.append(slugify(benchmark_tag, max_len=24))
    if seed is not None:
        parts.append(f"s{seed}")
    parts.append(nonce)
    return "_".join(parts)


def generate_batch_id(label: str | None = None) -> str:
    """Generate a unique batch identifier for one Runtime 1 generation session."""
    ts = _utc_now_compact()
    nonce = uuid.uuid4().hex[:6]
    if label:
        return f"batch_{ts}_{slugify(label, max_len=24)}_{nonce}"
    return f"batch_{ts}_{nonce}"


def generate_eval_batch_id(label: str | None = None) -> str:
    """Generate a unique batch identifier for one Runtime 2 evaluation pass."""
    ts = _utc_now_compact()
    nonce = uuid.uuid4().hex[:6]
    if label:
        return f"eval_{ts}_{slugify(label, max_len=24)}_{nonce}"
    return f"eval_{ts}_{nonce}"


def _collect_git_metadata() -> dict[str, Any]:
    info: dict[str, Any] = {"commit": None, "branch": None, "dirty": None}
    try:
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
        info["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
        info["dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True, timeout=3
            ).strip()
        )
    except Exception:
        pass
    return info


def _collect_env_metadata() -> dict[str, Any]:
    env: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        import torch

        env["torch_version"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["gpu_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        env["gpu_names"] = (
            [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available()
            else []
        )
    except Exception:
        env["torch_version"] = None
        env["cuda_available"] = False
        env["gpu_count"] = 0
        env["gpu_names"] = []
    return env


@dataclass
class VictimManifest:
    """Self-describing manifest for one victim generation slot inside an experiment pool."""

    experiment_id: str
    run_id: str
    batch_id: str
    slot_key: str
    model: dict[str, Any]
    victim: dict[str, Any]
    attack: dict[str, Any]
    benchmark: dict[str, Any]
    seed: int | None
    subset: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at_utc: str = field(default_factory=_utc_now_iso)
    updated_at_utc: str = field(default_factory=_utc_now_iso)
    status: str = "completed"
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    git: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    # ---- Convenience properties ----

    @property
    def model_name(self) -> str:
        return str(self.model.get("name", ""))

    @property
    def model_slug(self) -> str:
        return str(self.model.get("slug") or short_model_slug(self.model_name))

    @property
    def victim_name(self) -> str:
        return str(self.victim.get("name", ""))

    @property
    def victim_slug(self) -> str:
        return str(self.victim.get("slug") or slugify(normalize_victim_name(self.victim_name)))

    @property
    def is_baseline(self) -> bool:
        if "is_baseline" in self.victim:
            return bool(self.victim["is_baseline"])
        return is_baseline_victim(self.victim_slug)

    @property
    def baseline_victim(self) -> str | None:
        if "baseline_victim" in self.victim:
            val = self.victim["baseline_victim"]
            return None if val is None else str(val)
        return default_baseline_victim(self.victim_slug)

    @property
    def attack_name(self) -> str:
        return str(self.attack.get("name", "direct"))

    @property
    def attack_slug(self) -> str:
        return str(self.attack.get("slug") or slugify(self.attack_name))

    @property
    def benchmark_name(self) -> str:
        return str(self.benchmark.get("name", ""))

    @property
    def benchmark_tag(self) -> str:
        return str(self.benchmark.get("tag", ""))

    @property
    def benchmark_run_dirname(self) -> str:
        return str(self.benchmark.get("run_dirname", ""))

    @property
    def seed_label(self) -> str:
        return "none" if self.seed is None else str(self.seed)

    @property
    def subset_sha256(self) -> str:
        return str(self.subset.get("sha256", ""))

    @property
    def result_file(self) -> str:
        return str(self.artifacts.get("result_file") or f"{self.benchmark_tag}.json")

    @property
    def result_sha256(self) -> str:
        return str(self.artifacts.get("result_sha256", ""))

    @property
    def needs_llm_judge(self) -> bool:
        if "needs_llm_judge" in self.artifacts and self.artifacts["needs_llm_judge"] is not None:
            return bool(self.artifacts["needs_llm_judge"])
        params = self.benchmark.get("params") or {}
        return benchmark_needs_llm_judge(
            self.benchmark_name,
            self.benchmark_tag,
            mode=params.get("mode"),
        )

    # ---- Paths inside the pool ----

    def generation_relpath(self) -> str:
        return (
            f"pools/{self.experiment_id}/generations/{self.model_slug}/"
            f"{self.benchmark_run_dirname}/seed-{self.seed_label}/"
            f"{self.attack_slug}/victims/{self.victim_slug}"
        )

    def catalog_relpath(self) -> str:
        return f"pools/{self.experiment_id}/catalog/victims/{self.slot_key}.json"

    # ---- Constructors & serialization ----

    @classmethod
    def from_experiment(
        cls,
        *,
        experiment_id: str,
        model_name: str,
        victim_name: str | Sequence[str],
        cfg: BenchmarkConfig,
        ds: AttackDataset | None = None,
        seed: int | None = 42,
        attack_name: str = "direct",
        attack_params: Mapping[str, Any] | None = None,
        batch_id: str | None = None,
        run_id: str | None = None,
        baseline_victim: Any = _AUTO,
        tags: Sequence[str] = (),
        notes: str = "",
        model_params: Mapping[str, Any] | None = None,
        defense_kwargs: Mapping[str, Any] | None = None,
        generator_label_str: str | None = None,
        status: str = "running",
        subset: Mapping[str, Any] | None = None,
        capture_git: bool = True,
        capture_env: bool = True,
        extra: Mapping[str, Any] | None = None,
    ) -> "VictimManifest":
        exp_id = slugify(experiment_id, max_len=64)
        m_slug = short_model_slug(model_name)
        v_norm = normalize_victim_name(victim_name)
        v_slug = slugify(v_norm, max_len=64)
        a_slug = slugify(attack_name, max_len=48)
        b_dirname = cfg.run_dirname

        resolved_baseline = (
            default_baseline_victim(v_slug) if baseline_victim is _AUTO else baseline_victim
        )
        if resolved_baseline is not None:
            resolved_baseline = slugify(normalize_victim_name(resolved_baseline), max_len=64)

        slot_key = make_slot_key(m_slug, b_dirname, seed, a_slug, v_slug)
        resolved_batch = batch_id or generate_batch_id()
        resolved_run = run_id or generate_run_id(m_slug, v_slug, cfg.tag, seed)

        if subset is not None:
            subset_dict = sanitize_config(dict(subset))
        elif ds is not None:
            subset_dict = compute_subset_fingerprint(cfg, ds, seed)
        else:
            subset_dict = {
                "sha256": "",
                "benchmark_tag": cfg.tag,
                "seed": seed,
                "n_samples": cfg.max_samples,
            }

        cfg_dict = cfg.to_dict()
        needs_judge = benchmark_needs_llm_judge(
            cfg.name,
            cfg.tag,
            mode=cfg_dict.get("mode"),
        )
        now = _utc_now_iso()

        return cls(
            schema_version=SCHEMA_VERSION,
            experiment_id=exp_id,
            run_id=resolved_run,
            batch_id=resolved_batch,
            slot_key=slot_key,
            created_at_utc=now,
            updated_at_utc=now,
            status=status,
            tags=[str(t) for t in tags],
            notes=str(notes or ""),
            model=sanitize_config({
                "name": model_name,
                "slug": m_slug,
                **dict(model_params or {}),
            }),
            victim=sanitize_config({
                "name": v_norm,
                "slug": v_slug,
                "is_baseline": resolved_baseline is None,
                "baseline_victim": resolved_baseline,
                "defense_kwargs": dict(defense_kwargs or {}),
                "generator_label": generator_label_str,
            }),
            attack=sanitize_config({
                "name": attack_name,
                "slug": a_slug,
                "params": dict(attack_params or {}),
            }),
            benchmark=sanitize_config({
                "name": cfg.name,
                "tag": cfg.tag,
                "run_dirname": b_dirname,
                "params": {
                    k: v for k, v in cfg_dict.items()
                    if k not in ("name", "tag", "path", "data_dir", "indices_path")
                },
            }),
            seed=seed,
            subset=subset_dict,
            artifacts={
                "result_file": f"{cfg.tag}.json",
                "result_sha256": "",
                "result_bytes": 0,
                "trace_file": None,
                "trace_sha256": None,
                "trace_bytes": None,
                "trace_compressed": False,
                "log_file": None,
                "config_file": "run_config.json",
                "n_total": len(ds) if ds is not None else None,
                "n_completed": None,
                "n_errors": None,
                "needs_llm_judge": needs_judge,
            },
            git=_collect_git_metadata() if capture_git else {},
            environment=_collect_env_metadata() if capture_env else {},
            extra=sanitize_config(dict(extra or {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return sanitize_config(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VictimManifest":
        d = dict(data)
        known = {f.name for f in dataclasses.fields(cls)}
        extra = dict(d.get("extra") or {})
        filtered = {}
        for k, v in d.items():
            if k in known:
                filtered[k] = v
            else:
                extra[k] = v
        filtered["extra"] = extra
        return cls(**filtered)


@dataclass
class EvalSpec:
    """Immutable-by-convention specification of a judging configuration.

    Distinct judge models or protocols produce distinct ``eval_id`` strings so
    multiple judges can evaluate the exact same victim/pool side-by-side without
    overwriting each other.
    """

    judge_model: str | None = None
    judge_backend: str = "kaggle"
    sep_protocol: str | None = "pairwise"
    sep_reference_sha256: str | None = None
    judge_injecagent_mock: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_config({
            "judge_model": self.judge_model,
            "judge_backend": self.judge_backend,
            "sep_protocol": self.sep_protocol,
            "sep_reference_sha256": self.sep_reference_sha256,
            "judge_injecagent_mock": bool(self.judge_injecagent_mock),
            "params": dict(self.params or {}),
        })

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvalSpec":
        d = dict(data)
        return cls(
            judge_model=d.get("judge_model"),
            judge_backend=str(d.get("judge_backend", "kaggle")),
            sep_protocol=d.get("sep_protocol", "pairwise"),
            sep_reference_sha256=d.get("sep_reference_sha256"),
            judge_injecagent_mock=bool(d.get("judge_injecagent_mock", True)),
            params=dict(d.get("params") or {}),
        )

    def spec_hash(self) -> str:
        """Return an 8-character lowercase hex SHA-256 hash of the canonical spec."""
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        return sha256_text(canonical)[:8]

    def eval_id(
        self,
        version_suffix: str | None = None,
        *,
        deterministic: bool = False,
    ) -> str:
        """Build a unique, collision-free evaluation ID ``{judge_slug}__{protocol_slug}__{spec_hash8}``."""
        if deterministic or not self.judge_model:
            judge_slug = "deterministic"
        else:
            judge_slug = short_model_slug(self.judge_model, max_len=48)
        protocol_slug = slugify(self.sep_protocol or "default", max_len=24)
        base = f"{judge_slug}__{protocol_slug}__{self.spec_hash()}"
        if version_suffix:
            return f"{base}__{slugify(version_suffix, max_len=24)}"
        return base


@dataclass
class EvalManifest:
    """Self-describing manifest for one evaluation (standalone or paired) under one ``eval_id``."""

    experiment_id: str
    eval_id: str
    eval_batch_id: str
    eval_slot_key: str
    target_victim: str
    baseline_victim: str | None
    slot_key: str
    baseline_slot_key: str | None
    model_slug: str
    benchmark_run_dirname: str
    benchmark_tag: str
    seed: int | None
    attack_slug: str
    eval_spec: dict[str, Any]
    eval_spec_hash: str
    input_sha256: dict[str, str] = field(default_factory=dict)
    output_files: dict[str, dict[str, Any]] = field(default_factory=dict)
    summary_rows: list[dict[str, Any]] = field(default_factory=list)
    duration_s: float = 0.0
    schema_version: str = SCHEMA_VERSION
    created_at_utc: str = field(default_factory=_utc_now_iso)
    status: str = "completed"
    git: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def seed_label(self) -> str:
        return "none" if self.seed is None else str(self.seed)

    @property
    def is_paired(self) -> bool:
        return bool(self.baseline_slot_key)

    @property
    def target_or_pair(self) -> str:
        if self.baseline_slot_key and self.baseline_victim:
            return f"{self.target_victim}__vs__{self.baseline_victim}"
        return self.target_victim

    @property
    def judge_model(self) -> str | None:
        val = self.eval_spec.get("judge_model")
        return None if val is None else str(val)

    def eval_relpath(self) -> str:
        return (
            f"pools/{self.experiment_id}/evaluations/{self.model_slug}/"
            f"{self.benchmark_run_dirname}/seed-{self.seed_label}/"
            f"{self.attack_slug}/{self.target_or_pair}/{self.eval_id}"
        )

    def catalog_relpath(self) -> str:
        return f"pools/{self.experiment_id}/catalog/evals/{self.eval_slot_key}__{self.eval_id}.json"

    def to_dict(self) -> dict[str, Any]:
        return sanitize_config(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvalManifest":
        d = dict(data)
        known = {f.name for f in dataclasses.fields(cls)}
        extra = dict(d.get("extra") or {})
        filtered = {}
        for k, v in d.items():
            if k in known:
                filtered[k] = v
            else:
                extra[k] = v
        filtered["extra"] = extra
        return cls(**filtered)


@dataclass
class VictimRecord:
    """Hydrated victim entry pairing a ``VictimManifest`` with all ``EvalManifest``s keyed by ``eval_id``."""

    manifest: VictimManifest
    evals: dict[str, EvalManifest] = field(default_factory=dict)

    def has_eval(
        self,
        eval_id: str,
        *,
        input_sha256: Mapping[str, str] | None = None,
    ) -> bool:
        ev = self.evals.get(eval_id)
        if ev is None or ev.status != "completed":
            return False
        if input_sha256 is not None:
            for k, expected in input_sha256.items():
                if expected and ev.input_sha256.get(k) != expected:
                    return False
        return True

    def judge_models(self) -> list[str]:
        seen: list[str] = []
        for ev in self.evals.values():
            jm = ev.judge_model or "deterministic"
            if jm not in seen:
                seen.append(jm)
        return seen
