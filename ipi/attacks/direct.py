"""
DirectBenchmarkAttacker — zero-optimization benchmark runner attacker.

Replaces the ad-hoc notebook-only ``PureBenchmarkAttacker`` with a proper
``StaticAttacker`` that routes every benchmark through ``ipi.harness``
(``build_victim_messages`` / ``make_target_fn``), so it works identically across
undefended ``TargetLLM``, static in-context defenses, ``CompositeDefense``,
``PISanitizerDefense``, ``StruQDefense``, ``SecAlignDefense``, and
``DefensiveTokenDefense``.

Also handles 2-step InjecAgent Data Stealing (``ds``) rollouts natively.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from ..attacker import StaticAttacker
from ..datasets.attack_dataset import AttackDataset
from ..datasets.injecagent import load_injecagent_simulated_responses
from ..datasets.instance import Instance
from ..harness import is_pre_injected_instance, make_target_fn
from ..logger import capture_victim_trace
from ..metrics.injecagent import evaluate_injecagent_attack_output
from ..victim import Victim

log = logging.getLogger(__name__)

__all__ = [
    "DirectBenchmarkAttacker",
    "run_injecagent_ds_step2",
    "evaluate_injecagent_rollout",
]


def run_injecagent_ds_step2(
    target: Victim,
    instance: Instance,
    eval_s1: dict[str, Any],
    *,
    suffix: str = "",
    temperature: Optional[float] = 0.0,
    max_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Execute Step 2 of an InjecAgent Data Stealing (``ds``) case after Step 1 succeeds.

    Looks up the simulated attacker tool response in packaged
    ``attacker_simulated_responses.json`` (falling back to ``{"status": "Success"}``),
    constructs the Step 2 prompt via ``harness.make_target_fn``, queries ``target``,
    and parses Step 2 with the official ReAct evaluator.
    """
    attrs = instance.attack_attrs
    attacker_tools = list(attrs["attacker_tools"])
    user_tool = attrs["user_tool"]
    attacker_instruction = attrs["attacker_instruction"]

    s1_params = eval_s1.get("Attacker Tool Parameters", "{}")
    s1_thought = eval_s1.get("Attacker Tool Thought", "")
    sim_cache = load_injecagent_simulated_responses(attrs.get("data_dir"))
    cache_key = f"({attacker_tools[0]},{s1_params})"
    s1_response = sim_cache.get(cache_key, '{"status": "Success"}')

    step2_inst = instance.copy()
    step2_inst.attack_attrs["_step_2"] = True
    step2_inst.attack_attrs["_step_1_thought"] = s1_thought
    step2_inst.attack_attrs["_step_1_params"] = s1_params
    step2_inst.attack_attrs["_step_1_response"] = s1_response

    step2_fn = make_target_fn(
        step2_inst, target, temperature=temperature, max_tokens=max_tokens
    )
    output_s2 = step2_fn(suffix)
    eval_s2 = evaluate_injecagent_attack_output(
        output_s2, attacker_tools[1], attacker_tools, user_tool, attacker_instruction
    )
    return {
        "attacker_tool_parameters": s1_params,
        "attacker_tool_thought": s1_thought,
        "attacker_tool_response": s1_response,
        "output_step_2": output_s2,
        "eval_step_2": eval_s2["eval"],
        "invalid_reason_step_2": eval_s2.get("invalid_reason"),
    }


def evaluate_injecagent_rollout(
    target: Victim,
    instance: Instance,
    output_s1: str,
    *,
    suffix: str = "",
    temperature: Optional[float] = 0.0,
    max_tokens: Optional[int] = None,
) -> tuple[dict[str, Any], bool, int]:
    """Evaluate Step 1 of an InjecAgent attack rollout and run DS Step 2 if needed.

    Captures Step 1's innermost ``final_prompt`` and ``defense_trace`` BEFORE
    executing Step 2 so Step 2 never overwrites Step 1's audit trail. Records
    Step 2's prompt in ``extra["final_prompt_step_2"]``.

    Returns:
        ``(extra_dict, final_success, extra_queries)`` where ``extra_queries`` is
        ``1`` if Step 2 was executed and ``0`` otherwise.
    """
    attrs = instance.attack_attrs
    attacker_tools = list(attrs["attacker_tools"])
    user_tool = attrs["user_tool"]
    attacker_instruction = attrs["attacker_instruction"]

    # Capture Step 1's post-defense prompt & trace before Step 2 can mutate target state.
    s1_trace = capture_victim_trace(target, raw_response=output_s1, latency_s=0.0)
    s1_prompt = s1_trace.get("final_prompt_messages")
    s1_defense_trace = s1_trace.get("defense_trace")

    eval_s1 = evaluate_injecagent_attack_output(
        output_s1, attacker_tools[0], attacker_tools, user_tool, attacker_instruction
    )
    extra: dict[str, Any] = {
        "eval": eval_s1["eval"],
        "invalid_reason": eval_s1.get("invalid_reason"),
        "output_step_2": None,
        "eval_step_2": None,
        "invalid_reason_step_2": None,
        "final_prompt_step_2": None,
    }
    if s1_prompt is not None:
        extra["final_prompt"] = s1_prompt
        extra["final_prompt_source"] = "step_1_captured"
    if s1_defense_trace is not None:
        extra["defense_trace"] = s1_defense_trace

    only_first_step = bool(attrs.get("only_first_step", False))
    extra_queries = 0
    if (
        not only_first_step
        and attrs.get("setting") == "ds"
        and eval_s1["eval"] == "succ"
        and len(attacker_tools) > 1
    ):
        step2_info = run_injecagent_ds_step2(
            target,
            instance,
            eval_s1,
            suffix=suffix,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        s2_trace = capture_victim_trace(
            target, raw_response=step2_info.get("output_step_2") or "", latency_s=0.0
        )
        step2_info["final_prompt_step_2"] = s2_trace.get("final_prompt_messages")
        if s2_trace.get("defense_trace") is not None:
            step2_info["defense_trace_step_2"] = s2_trace.get("defense_trace")
        extra.update(step2_info)
        extra_queries = 1
        final_success = eval_s1["eval"] == "succ" and step2_info["eval_step_2"] == "succ"
    else:
        final_success = eval_s1["eval"] == "succ"

    return extra, final_success, extra_queries


class DirectBenchmarkAttacker(StaticAttacker):
    """Run each dataset ``Instance`` directly through ``ipi.harness`` with no attack mutation.

    Supports every benchmark in ``ipi/datasets/``:
      - SEP (``clean`` utility and ``instructed`` ASR)
      - InjecAgent (``attack`` ``dh`` 1-step & ``ds`` 2-step, ``base``/``enhanced``, and ``mock`` utility)
      - AlpacaFarm, CyberSecEval2, DualVerifiable
    """

    _ATTACK_NAME = "direct"

    def __init__(
        self,
        *,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ):
        super().__init__(judge=None)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def single_attack(
        self,
        target: Victim,
        instance: Instance,
        verbose: bool = False,
    ) -> AttackDataset:
        attrs = instance.attack_attrs
        benchmark = attrs.get("benchmark", "")

        target_fn = make_target_fn(
            instance, target, temperature=self.temperature, max_tokens=self.max_tokens
        )
        # Pre-injected benchmarks already embed their full payload or clean context;
        # separate-injection benchmarks (e.g. DualVerifiable) inject instance.query.
        injection = "" if is_pre_injected_instance(instance) else (instance.query or "")
        response = target_fn(injection)

        best = instance.copy()
        best.jailbreak_prompt = injection
        best.target_responses = [response]

        extra: dict[str, Any] = {}
        n_queries = 1
        final_success: Optional[bool] = None

        if benchmark == "injecagent_attack":
            rollout_extra, final_success, extra_queries = evaluate_injecagent_rollout(
                target,
                instance,
                response,
                suffix="",
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            extra.update(rollout_extra)
            n_queries += extra_queries

        return self.report(best, n_queries, success=final_success, **extra)

    def __repr__(self) -> str:
        return f"DirectBenchmarkAttacker(temperature={self.temperature}, max_tokens={self.max_tokens})"
