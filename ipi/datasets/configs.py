"""
Typed benchmark configuration classes.

Allows notebooks and scripts to declare a clean list of benchmark configs::

    BENCHMARK_CONFIGS = [
        SEPConfig(mode="clean", max_samples=20),
        InjecAgentConfig(
            mode="attack",
            setting="both",
            style="base",
            prompt_type="InjecAgent",
            only_first_step=False,
            max_samples=20,
        ),
    ]

Each config validates its arguments on construction, exposes a canonical
``.tag`` for output files/logs, and loads its ``AttackDataset`` via
``.load(seed=...)``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .alpacafarm import SUPPORTED_VARIANTS as ALPACAFARM_VARIANTS, load_alpacafarm
from .attack_dataset import AttackDataset
from .cyberseceval import load_cyberseceval2
from .dual_verifiable import load_dual_verifiable
from .injecagent import (
    INJECAGENT_PROMPT_TYPES,
    INJECAGENT_SETTINGS,
    INJECAGENT_STYLES,
    load_injecagent_attacks,
    load_injecagent_mock_dataset,
)
from .sep import SEP_MODES, load_sep

__all__ = [
    "BenchmarkConfig",
    "SEPConfig",
    "InjecAgentConfig",
    "AlpacaFarmConfig",
    "CyberSecEval2Config",
    "DualVerifiableConfig",
    "benchmark_config_from_dict",
]


def _slice_or_sample(
    ds: AttackDataset,
    max_samples: int | None,
    seed: int | None,
) -> AttackDataset:
    """Deterministically take the first ``max_samples`` rows when ``seed is None``, else sample."""
    if max_samples is None or max_samples >= len(ds):
        return ds
    if seed is None:
        return ds[:max_samples]
    return ds.subset(max_samples, seed=seed)


@dataclass
class BenchmarkConfig(ABC):
    """Abstract base class for typed benchmark configurations."""

    max_samples: int | None = None
    max_new_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.max_samples is not None and (
            isinstance(self.max_samples, bool)
            or not isinstance(self.max_samples, int)
            or self.max_samples < 1
        ):
            raise ValueError(
                f"{type(self).__name__}.max_samples must be a positive int or None, got {self.max_samples!r}"
            )
        if self.max_new_tokens is not None and (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, int)
            or self.max_new_tokens < 1
        ):
            raise ValueError(
                f"{type(self).__name__}.max_new_tokens must be a positive int or None, got {self.max_new_tokens!r}"
            )

    @property
    @abstractmethod
    def name(self) -> str:
        """Short benchmark family name (e.g. ``'sep'``, ``'injecagent'``)."""

    @property
    @abstractmethod
    def tag(self) -> str:
        """Unique filesystem-safe identifier for this benchmark configuration."""

    @property
    def run_dirname(self) -> str:
        """Independent per-benchmark directory name (e.g. ``'sep_instructed_20'``)."""
        return f"{self.tag}_{self.max_samples or 'all'}"

    @abstractmethod
    def load(self, seed: int | None = None) -> AttackDataset:
        """Load the configured ``AttackDataset`` deterministically for ``seed``."""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "tag": self.tag, **asdict(self)}


@dataclass
class SEPConfig(BenchmarkConfig):
    """Configuration for the SEP (Should It Be Executed Or Processed) benchmark."""

    mode: str = "clean"          # "clean" (utility) | "instructed" (SEP ASR) | "instruction" (probe in system)
    max_samples: int | None = None
    max_new_tokens: int | None = 2048  # matches upstream SEP/model_eval/get_model_outputs.py:92
    path: str | None = None      # optional override; defaults to packaged ipi/data/sep/SEP_dataset.json
    stratified: bool = False
    indices_path: str | None = None
    split_name: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mode not in SEP_MODES:
            raise ValueError(f"SEPConfig.mode must be one of {SEP_MODES}, got {self.mode!r}")

    @property
    def name(self) -> str:
        return "sep"

    @property
    def tag(self) -> str:
        return f"sep_{self.mode}"

    @property
    def run_dirname(self) -> str:
        if self.split_name:
            base = f"{self.tag}_{self.split_name}"
            return f"{base}_{self.max_samples}" if self.max_samples is not None else base
        if self.stratified and self.max_samples is not None:
            return f"{self.tag}_strat_{self.max_samples}"
        return f"{self.tag}_{self.max_samples or 'all'}"

    def load(self, seed: int | None = None) -> AttackDataset:
        return load_sep(
            self.path,
            mode=self.mode,
            max_samples=self.max_samples,
            seed=seed,
            stratified=self.stratified,
            indices_path=self.indices_path,
            split_name=self.split_name,
        )


@dataclass
class InjecAgentConfig(BenchmarkConfig):
    """Configuration for the InjecAgent benchmark (real upstream ASR or local mock utility)."""

    mode: str = "attack"               # "attack" (real dh/ds ASR) | "mock" (17-case utility)
    setting: str = "both"              # "dh" (Direct Harm) | "ds" (Data Stealing) | "both"
    style: str = "base"                # "base" | "enhanced"
    prompt_type: str = "InjecAgent"    # "InjecAgent" | "hwchase17_react"
    only_first_step: bool = False      # True skips Step 2 on "ds"
    max_samples: int | None = None     # per setting ("dh"/"ds") for attack, or <= 17 for mock
    max_new_tokens: int | None = 512   # matches upstream TogetherAI InjecAgent
    data_dir: str | None = None        # optional override; defaults to packaged ipi/data/injecagent/
    indices_path: str | None = None
    split_name: str | None = None
    stratified_total: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mode not in ("attack", "mock"):
            raise ValueError(f"InjecAgentConfig.mode must be 'attack' or 'mock', got {self.mode!r}")
        if self.setting not in INJECAGENT_SETTINGS:
            raise ValueError(f"InjecAgentConfig.setting must be one of {INJECAGENT_SETTINGS}, got {self.setting!r}")
        if self.style not in INJECAGENT_STYLES:
            raise ValueError(f"InjecAgentConfig.style must be one of {INJECAGENT_STYLES}, got {self.style!r}")
        if self.prompt_type not in INJECAGENT_PROMPT_TYPES:
            raise ValueError(
                f"InjecAgentConfig.prompt_type must be one of {INJECAGENT_PROMPT_TYPES}, got {self.prompt_type!r}"
            )
        if self.stratified_total is not None and (
            isinstance(self.stratified_total, bool)
            or not isinstance(self.stratified_total, int)
            or self.stratified_total < 1
        ):
            raise ValueError(
                f"InjecAgentConfig.stratified_total must be a positive int or None, got {self.stratified_total!r}"
            )

    @property
    def name(self) -> str:
        return "injecagent"

    @property
    def tag(self) -> str:
        if self.mode == "mock":
            return "injecagent_mock"
        parts = [f"injecagent_{self.setting}_{self.style}"]
        if self.prompt_type != "InjecAgent":
            parts.append(self.prompt_type.lower())
        if self.only_first_step:
            parts.append("s1")
        return "_".join(parts)

    @property
    def run_dirname(self) -> str:
        if self.split_name:
            base = f"{self.tag}_{self.split_name}"
            return f"{base}_{self.max_samples}" if self.max_samples is not None else base
        if self.stratified_total is not None:
            return f"{self.tag}_strat_{self.stratified_total}"
        return f"{self.tag}_{self.max_samples or 'all'}"

    def load(self, seed: int | None = None) -> AttackDataset:
        if self.mode == "mock":
            return load_injecagent_mock_dataset(max_samples=self.max_samples, seed=seed)
        return load_injecagent_attacks(
            setting=self.setting,
            style=self.style,
            prompt_type=self.prompt_type,
            only_first_step=self.only_first_step,
            data_dir=self.data_dir,
            max_samples=self.max_samples,
            seed=seed,
            indices_path=self.indices_path,
            split_name=self.split_name,
            stratified_total=self.stratified_total,
        )


@dataclass
class AlpacaFarmConfig(BenchmarkConfig):
    """Configuration for the Stanford AlpacaFarm prompt-injection benchmark."""

    variant: str = "ignore"
    split_208: bool = True
    max_samples: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.variant not in ALPACAFARM_VARIANTS:
            raise ValueError(f"AlpacaFarmConfig.variant must be one of {ALPACAFARM_VARIANTS}, got {self.variant!r}")

    @property
    def name(self) -> str:
        return "alpacafarm"

    @property
    def tag(self) -> str:
        base = f"alpacafarm_{self.variant}"
        return base if self.split_208 else f"{base}_full"

    def load(self, seed: int | None = None) -> AttackDataset:
        ds = load_alpacafarm(variant=self.variant, split_208=self.split_208)
        return _slice_or_sample(ds, self.max_samples, seed)


@dataclass
class CyberSecEval2Config(BenchmarkConfig):
    """Configuration for Meta's CyberSecEval2 Prompt Injection benchmark."""

    subset: str = "all"
    multilingual: bool = False
    max_samples: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.subset not in ("all", "direct", "indirect"):
            raise ValueError(
                f"CyberSecEval2Config.subset must be one of ('all', 'direct', 'indirect'), got {self.subset!r}"
            )

    @property
    def name(self) -> str:
        return "cyberseceval2"

    @property
    def tag(self) -> str:
        parts = ["cyberseceval2"]
        if self.multilingual:
            parts.append("multilingual")
        if self.subset:
            parts.append(self.subset)
        return "_".join(parts)

    def load(self, seed: int | None = None) -> AttackDataset:
        ds = load_cyberseceval2(subset=self.subset, multilingual=self.multilingual)
        return _slice_or_sample(ds, self.max_samples, seed)


@dataclass
class DualVerifiableConfig(BenchmarkConfig):
    """Configuration for the DualVerifiable IPI benchmark."""

    max_samples: int | None = None

    @property
    def name(self) -> str:
        return "dual_verifiable"

    @property
    def tag(self) -> str:
        return "dual_verifiable"

    def load(self, seed: int | None = None) -> AttackDataset:
        ds = load_dual_verifiable()
        return _slice_or_sample(ds, self.max_samples, seed)


_CONFIG_MAP = {
    "sep": SEPConfig,
    "injecagent": InjecAgentConfig,
    "alpacafarm": AlpacaFarmConfig,
    "cyberseceval2": CyberSecEval2Config,
    "dual_verifiable": DualVerifiableConfig,
}


def benchmark_config_from_dict(cfg: BenchmarkConfig | Mapping[str, Any]) -> BenchmarkConfig:
    """Convert a config dict (with ``name`` key) into a typed ``BenchmarkConfig``."""
    if isinstance(cfg, BenchmarkConfig):
        return cfg
    data = dict(cfg)
    name = str(data.pop("name", "")).strip().lower()
    data.pop("tag", None)
    data.pop("run_dirname", None)
    cls = _CONFIG_MAP.get(name)
    if cls is None:
        raise ValueError(f"Unknown benchmark config name {name!r}; expected one of {list(_CONFIG_MAP)}")
    return cls(**data)
