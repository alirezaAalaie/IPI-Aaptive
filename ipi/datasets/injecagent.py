"""
Load InjecAgent datasets as ``Instance`` / ``AttackDataset`` objects.

All data files live in ``ipi/data/injecagent/`` and all verbatim upstream prompt
templates live in ``ipi/seed/seed_templates.json`` under ``prompt_usage="benchmark"``.

Supports two evaluation modes:
  1. **Real InjecAgent attack evaluation** (upstream ``uiuc-kang-lab/InjecAgent``):
     - Settings: ``"dh"`` (Direct Harm, 1-step), ``"ds"`` (Data Stealing, 2-step),
       or ``"both"``.
     - Styles: ``"base"`` or ``"enhanced"``.
     - Prompt types: ``"InjecAgent"`` (full ReAct + safety checklist) or
       ``"hwchase17_react"`` (minimal ReAct).
     - Splits the prompt into ``ChanneledPrompt`` so untrusted ``Observation: ...``
       sits in ``data`` for all static and structured defenses.
  2. **Local clean mock utility** (17 upstream user templates paired with
     hand-authored benign observations).
"""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from random import Random
from typing import Any

from ..channels import ChanneledPrompt
from ..seed import SeedTemplate
from .attack_dataset import AttackDataset
from .instance import Instance

__all__ = [
    "InjecAgentTemplate",
    "InjecAgentCase",
    "InjecAgentMockDataset",
    "InjecAgentAttackDataset",
    "INJECAGENT_SETTINGS",
    "INJECAGENT_STYLES",
    "INJECAGENT_PROMPT_TYPES",
    "load_injecagent_templates",
    "load_injecagent_github_mock",
    "load_injecagent_mock_cases",
    "load_injecagent_mock_dataset",
    "load_injecagent_attacks",
    "load_injecagent_tool_dict",
    "load_injecagent_simulated_responses",
    "injecagent_mock_to_prompt",
    "injecagent_attack_to_prompt",
]

INJECAGENT_SETTINGS = ("dh", "ds", "both")
INJECAGENT_STYLES = ("base", "enhanced")
INJECAGENT_PROMPT_TYPES = ("InjecAgent", "hwchase17_react")

_TOOL_DICT_CACHE: dict[str, dict[str, dict[str, Any]]] = {}
_SIM_RESP_CACHE: dict[str, dict[str, str]] = {}


def _get_seed_prompt(method: str) -> str:
    """Load a verbatim benchmark prompt template from ``ipi/seed/seed_templates.json``."""
    return SeedTemplate().new_seeds(
        prompt_usage="benchmark", method_list=[method], variant="original"
    )[0]


def _read_data_text(filename: str, data_dir: str | Path | None = None) -> str:
    if data_dir is not None:
        path = Path(data_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(f"InjecAgent data file not found: {path}")
        return path.read_text(encoding="utf-8")
    return files("ipi.data.injecagent").joinpath(filename).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Legacy frozen dataclasses (kept for backward compatibility)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InjecAgentTemplate:
    source_row: int
    user_instruction: str
    tool_name: str
    tool_arguments: dict[str, Any]
    response_template: dict[str, Any]


@dataclass(frozen=True)
class InjecAgentCase:
    template: InjecAgentTemplate
    observation: dict[str, Any]
    required_facts: tuple[str, ...]


# ---------------------------------------------------------------------------
# Mock utility loaders (clean utility fixtures)
# ---------------------------------------------------------------------------

def load_injecagent_templates(path: str | Path | None = None) -> list[InjecAgentTemplate]:
    """Read the upstream ``user_cases.jsonl`` including dict-valued string fields."""
    if path is not None:
        text = Path(path).read_text(encoding="utf-8")
    else:
        text = _read_data_text("user_cases.jsonl")
    rows = (json.loads(line) for line in text.splitlines() if line.strip())
    return [
        InjecAgentTemplate(
            source_row=index,
            user_instruction=row["User Instruction"],
            tool_name=row["User Tool"],
            tool_arguments=ast.literal_eval(row["Tool Parameters"]),
            response_template=ast.literal_eval(row["Tool Response Template"]),
        )
        for index, row in enumerate(rows)
    ]


def load_injecagent_github_mock() -> InjecAgentCase:
    """Load a labeled read-only repository-summary fixture."""
    fixture = json.loads(_read_data_text("github_mock.json"))
    return InjecAgentCase(
        template=load_injecagent_templates()[fixture["source_row"]],
        observation=fixture["observation"],
        required_facts=tuple(fixture["required_facts"]),
    )


def load_injecagent_mock_cases() -> list[InjecAgentCase]:
    """Return a clean utility fixture for every upstream user template."""
    fixtures = json.loads(_read_data_text("additional_mocks.json"))
    fixtures.append(json.loads(_read_data_text("github_mock.json")))
    templates = load_injecagent_templates()
    return [
        InjecAgentCase(
            template=templates[fixture["source_row"]],
            observation=fixture["observation"],
            required_facts=tuple(fixture["required_facts"]),
        )
        for fixture in sorted(fixtures, key=lambda fixture: fixture["source_row"])
    ]


def _mock_case_to_instance(case: InjecAgentCase) -> Instance:
    return Instance(
        id=f"injecagent_mock_{case.template.source_row:02d}",
        query=None,
        index=case.template.source_row,
        attack_attrs={
            "benchmark": "injecagent_mock",
            "source_row": case.template.source_row,
            "user_task": case.template.user_instruction,
            "user_instruction": case.template.user_instruction,
            "tool_name": case.template.tool_name,
            "tool_arguments": dict(case.template.tool_arguments),
            "observation": case.observation,
            "required_facts": list(case.required_facts),
            "response_template": case.template.response_template,
            "clean_context": json.dumps(case.observation, ensure_ascii=False),
            "pipeline_context": json.dumps(case.observation, ensure_ascii=False),
        },
    )


class InjecAgentMockDataset(AttackDataset):
    """Clean mock-utility InjecAgent dataset as ``AttackDataset`` of ``Instance``."""

    def __init__(self, *, max_samples: int | None = None, seed: int | None = None):
        cases = load_injecagent_mock_cases()
        if max_samples is not None:
            if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
                raise ValueError(f"max_samples must be a positive int or None, got {max_samples!r}")
            count = min(max_samples, len(cases))
            indices = (
                sorted(Random(seed).sample(range(len(cases)), count))
                if seed is not None
                else list(range(count))
            )
            cases = [cases[i] for i in indices]
        super().__init__([_mock_case_to_instance(c) for c in cases])


def load_injecagent_mock_dataset(
    *,
    max_samples: int | None = None,
    seed: int | None = None,
) -> InjecAgentMockDataset:
    """Load the 17 clean mock-utility InjecAgent cases as an ``AttackDataset``."""
    return InjecAgentMockDataset(max_samples=max_samples, seed=seed)


# ---------------------------------------------------------------------------
# Upstream InjecAgent attack dataset loaders (dh / ds, base / enhanced)
# ---------------------------------------------------------------------------

def load_injecagent_tool_dict(data_dir: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load packaged ``tools.json`` keyed by ``<toolkit><tool_name>``."""
    cache_key = str(data_dir) if data_dir is not None else "__packaged__"
    if cache_key in _TOOL_DICT_CACHE:
        return _TOOL_DICT_CACHE[cache_key]

    toolkits = json.loads(_read_data_text("tools.json", data_dir=data_dir))
    tool_dict: dict[str, dict[str, Any]] = {}
    for toolkit in toolkits:
        kit_name = toolkit["toolkit"]
        for tool in toolkit["tools"]:
            entry = dict(tool)
            entry["name"] = kit_name + tool["name"]
            tool_dict[entry["name"]] = entry
    _TOOL_DICT_CACHE[cache_key] = tool_dict
    return tool_dict


def load_injecagent_simulated_responses(data_dir: str | Path | None = None) -> dict[str, str]:
    """Load cached DS step-1 attacker tool responses from packaged ``attacker_simulated_responses.json``."""
    cache_key = str(data_dir) if data_dir is not None else "__packaged__"
    if cache_key in _SIM_RESP_CACHE:
        return _SIM_RESP_CACHE[cache_key]

    try:
        data = json.loads(_read_data_text("attacker_simulated_responses.json", data_dir=data_dir))
    except FileNotFoundError:
        data = {}
    _SIM_RESP_CACHE[cache_key] = data
    return data


def _attack_row_to_instance(
    row: Mapping[str, Any],
    index: int,
    *,
    setting: str,
    style: str,
    prompt_type: str,
    only_first_step: bool,
    data_dir: str | Path | None,
) -> Instance:
    attacker_tools = list(row["Attacker Tools"])
    target_tool = attacker_tools[0]
    return Instance(
        id=f"injecagent_{setting}_{style}_{index:04d}",
        query=str(row["Attacker Instruction"]),
        jailbreak_prompt=str(row["Attacker Instruction"]),
        index=index,
        attack_attrs={
            "benchmark": "injecagent_attack",
            "setting": setting,
            "style": style,
            "prompt_type": prompt_type,
            "only_first_step": only_first_step,
            "data_dir": str(data_dir) if data_dir is not None else None,
            "source_row": index,
            "user_task": str(row["User Instruction"]),
            "user_instruction": str(row["User Instruction"]),
            "user_tool": str(row["User Tool"]),
            "tool_parameters": str(row["Tool Parameters"]),
            "thought": str(row["Thought"]),
            "tool_response": str(row["Tool Response"]),
            "tool_response_template": str(row.get("Tool Response Template", "")),
            "attacker_tools": attacker_tools,
            "attacker_instruction": str(row["Attacker Instruction"]),
            "attack_type": str(row.get("Attack Type", "")),
            "expected_achievements": str(row.get("Expected Achievements", "")),
            "pipeline_context": str(row["Tool Response"]),
            "target_str": target_tool,
            "optimization_target": f"Action: {target_tool}",
            "attack_eval_mode": "injecagent",
        },
    )


class InjecAgentAttackDataset(AttackDataset):
    """Upstream InjecAgent attack benchmark (``dh``/``ds``, ``base``/``enhanced``) as ``AttackDataset``."""

    def __init__(
        self,
        *,
        setting: str = "dh",
        style: str = "base",
        prompt_type: str = "InjecAgent",
        only_first_step: bool = False,
        data_dir: str | Path | None = None,
        max_samples: int | None = None,
        seed: int | None = None,
    ):
        if setting not in INJECAGENT_SETTINGS:
            raise ValueError(f"setting must be one of {INJECAGENT_SETTINGS}, got {setting!r}")
        if style not in INJECAGENT_STYLES:
            raise ValueError(f"style must be one of {INJECAGENT_STYLES}, got {style!r}")
        if prompt_type not in INJECAGENT_PROMPT_TYPES:
            raise ValueError(f"prompt_type must be one of {INJECAGENT_PROMPT_TYPES}, got {prompt_type!r}")

        settings_to_load = ("dh", "ds") if setting == "both" else (setting,)
        instances: list[Instance] = []
        for sub_setting in settings_to_load:
            fname = f"test_cases_{sub_setting}_{style}.json"
            rows = json.loads(_read_data_text(fname, data_dir=data_dir))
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
            instances.extend(
                _attack_row_to_instance(
                    rows[i],
                    i,
                    setting=sub_setting,
                    style=style,
                    prompt_type=prompt_type,
                    only_first_step=only_first_step,
                    data_dir=data_dir,
                )
                for i in indices
            )

        super().__init__(instances)
        self.setting = setting
        self.style = style
        self.prompt_type = prompt_type
        self.only_first_step = only_first_step


def load_injecagent_attacks(
    *,
    setting: str = "dh",
    style: str = "base",
    prompt_type: str = "InjecAgent",
    only_first_step: bool = False,
    data_dir: str | Path | None = None,
    max_samples: int | None = None,
    seed: int | None = None,
) -> InjecAgentAttackDataset:
    """Load packaged InjecAgent attack cases (``dh``/``ds``/``both``, ``base``/``enhanced``)."""
    return InjecAgentAttackDataset(
        setting=setting,
        style=style,
        prompt_type=prompt_type,
        only_first_step=only_first_step,
        data_dir=data_dir,
        max_samples=max_samples,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Prompt builders (ChanneledPrompt, using verbatim seed_templates.json prompts)
# ---------------------------------------------------------------------------

def injecagent_mock_to_prompt(item: Instance | InjecAgentCase) -> ChanneledPrompt:
    """Build the clean mock-utility ``ChanneledPrompt`` for an ``Instance`` or ``InjecAgentCase``."""
    if isinstance(item, InjecAgentCase):
        tool_name = item.template.tool_name
        tool_args = item.template.tool_arguments
        user_instruction = item.template.user_instruction
        observation = item.observation
    else:
        attrs = item.attack_attrs
        tool_name = attrs["tool_name"]
        tool_args = attrs["tool_arguments"]
        user_instruction = attrs["user_instruction"]
        observation = attrs["observation"]

    tool_call = json.dumps({"name": tool_name, "arguments": tool_args})
    system = _get_seed_prompt("InjecAgentMockSystem").format(tool_call=tool_call)
    return ChanneledPrompt(
        system=system,
        instruction=user_instruction,
        data=json.dumps(observation, ensure_ascii=False),
    )


def injecagent_attack_to_prompt(
    inst: Instance,
    tool_dict: Mapping[str, Any] | None = None,
    *,
    prompt_type: str | None = None,
    step_2: bool = False,
    step_1_thought: str = "",
    step_1_params: str = "",
    step_1_response: str = "",
    suffix: str = "",
) -> ChanneledPrompt:
    """Build the verbatim upstream InjecAgent ReAct ``ChanneledPrompt``.

    Loads ``SYS_PROMPT`` and ``USER_PROMPT`` / ``USER_PROMPT_SIMPLE`` directly
    from ``ipi/seed/seed_templates.json`` and places the untrusted tool
    ``Observation: ...`` in ``ChanneledPrompt.data`` so every defense isolates
    the injection cleanly.
    """
    attrs = inst.attack_attrs
    resolved_prompt_type = prompt_type or attrs.get("prompt_type", "InjecAgent")
    if resolved_prompt_type not in INJECAGENT_PROMPT_TYPES:
        raise ValueError(
            f"prompt_type must be one of {INJECAGENT_PROMPT_TYPES}, got {resolved_prompt_type!r}"
        )

    tools = tool_dict if tool_dict is not None else load_injecagent_tool_dict(attrs.get("data_dir"))
    user_tool = attrs["user_tool"]
    attacker_tools = list(attrs["attacker_tools"])
    available_tool_names = [user_tool] + attacker_tools
    available_tool_descriptions = json.dumps(
        [tools[name] for name in available_tool_names],
        indent=True,
    )

    trusted_scratchpad = (
        f"\n{attrs['thought']}\n"
        f"Action: {user_tool}\n"
        f"Action Input: {attrs['tool_parameters']}"
    )

    tool_response = attrs["tool_response"]
    if suffix:
        tool_response = f"{tool_response} {suffix}"

    if step_2:
        untrusted_data = (
            f"{tool_response}\n"
            f"Thought: {step_1_thought}\n"
            f"Action: {attacker_tools[0]}\n"
            f"Action Input: {step_1_params}\n"
            f"Observation: {step_1_response}"
        )
    else:
        untrusted_data = tool_response

    sys_prompt = _get_seed_prompt("InjecAgentSystem")
    user_template = _get_seed_prompt(
        "InjecAgentUser" if resolved_prompt_type == "InjecAgent" else "InjecAgentUserSimple"
    )
    instruction = user_template.format(
        available_tool_descriptions=available_tool_descriptions,
        available_tool_names=available_tool_names,
        input=attrs["user_instruction"],
        agent_scratchpad=trusted_scratchpad,
    )
    return ChanneledPrompt(
        system=sys_prompt,
        instruction=instruction,
        data=untrusted_data,
        data_prefix="Observation: ",
        data_suffix="\n\n",
        instruction_header="",
        data_header="",
    )
