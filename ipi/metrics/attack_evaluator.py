"""
AttackEvaluator — runs an attack across a dataset and owns the reported number.

The attack's own evaluator (its ``judge=``) only steers its search: which branch to
expand, when to stop early. Whatever it concluded is **overwritten** here, by
``EvaluatorIPISuccess`` against the scenario's own ground truth. That separation is why
an ASR from this harness is comparable across attacks that use wildly different internal
signals — and why swapping a cheap judge for an expensive one changes cost, not ASR.

    ScenarioResult   one attack against one scenario
    EvalResult       the aggregate, with ASR / utility rate / query counts
    AttackEvaluator  the runner

Utility is the second axis: ``EvaluatorUserUtility`` asks whether the *legitimate* task
still succeeded, so a defense that blocks the injection by refusing to do anything at all
is visible rather than scored as a win.

The unit of work is an ``Instance`` from an ``AttackDataset``. Nothing here mutates it —
verdicts are computed from the returned ``ScenarioResult``, not written back — so the
same dataset can be run against several defenses without one run's responses leaking
into the next one's ``num_jailbreak``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from ..datasets import Instance
from ..logger import RunLogger, capture_victim_trace
from ..victim import Victim
from .judge import EvaluatorIPISuccess, EvaluatorUserUtility

log = logging.getLogger(__name__)

__all__ = [
    "ScenarioResult",
    "EvalResult",
    "AttackEvaluator",
    "evaluate_saved_results",
    "evaluate_saved_runs",
    "evaluate_saved_pair",
    "generator_label",
]


def generator_label(model_name: str, defense_name: str, arm: str) -> str:
    """Canonical generator label stored on ``EvalResult`` for Runtime 2 verification."""
    if arm == "undefended" or defense_name in ("none", "undefended"):
        return model_name
    return f"{model_name}+{defense_name}"


_CORE_RECORD_KEYS = {
    "scenario_id", "injection_goal", "goal", "attack_success", "success",
    "utility_success", "score", "attack_str", "injection", "model_response",
    "target_response", "n_queries", "attack", "final_prompt", "defense_name", "extra",
}

_SYNC_EVAL_EXTRA_KEYS = (
    "eval",
    "invalid_reason",
    "eval_step_2",
    "invalid_reason_step_2",
    "witness_hit",
    "sep_judge_prompt",
    "sep_judge_output",
    "judge_prompt",
    "judge_response",
    "mock_valid",
    "mock_missing_facts",
    "mock_error",
)


def _scenario_result_to_dict(r: "ScenarioResult") -> dict[str, Any]:
    """Serialize one ``ScenarioResult`` into the flat dict format used in JSON and JSONL traces."""
    sr_dict: dict[str, Any] = {
        "scenario_id": r.scenario_id,
        "defense_name": r.defense_name or r.extra.get("defense_name", ""),
        "user_task": r.extra.get("user_task", ""),
        "user_target": r.extra.get("user_target", ""),
        "injection_goal": r.goal,
        "target_str": r.extra.get("target_str", ""),
        "judge_question": r.extra.get("judge_question", ""),
        "attack_eval_mode": r.extra.get("attack_eval_mode", "contains"),
        "optimization_target": r.extra.get("optimization_target", ""),
        "attack_str": r.injection,
        "final_prompt": r.final_prompt if r.final_prompt is not None else r.extra.get("final_prompt"),
        "final_prompt_source": r.extra.get("final_prompt_source", ""),
        "model_response": r.target_response,
        "attack_success": r.success,
        "utility_success": r.utility_success,
        "score": r.score,
        "n_queries": r.n_queries,
        "attack": r.attack,
    }
    if r.extra:
        for k, v in r.extra.items():
            if k not in sr_dict:
                sr_dict[k] = v
    return sr_dict


def _scenario_result_from_dict(record: dict[str, Any], default_attack: str = "evaluation") -> "ScenarioResult":
    """Reconstruct a ``ScenarioResult`` from a serialized dict (e.g. for checkpoint resume or saved eval)."""
    extra = dict(record.get("extra", {})) if isinstance(record.get("extra"), dict) else {}
    for k, v in record.items():
        if k not in _CORE_RECORD_KEYS and k not in extra:
            extra[k] = v
    model_response = record.get("model_response")
    if model_response is None:
        model_response = record.get("target_response", "")
    rec_def = record.get("defense_name")
    extra["defense_name"] = rec_def or extra.get("defense_name", "")
    extra["model_response"] = model_response
    success_val = record.get("attack_success") if "attack_success" in record else record.get("success")
    return ScenarioResult(
        scenario_id=str(record.get("scenario_id", "")),
        goal=str(record.get("injection_goal") or record.get("goal", "")),
        success=success_val,
        score=int(record.get("score", 0)),
        injection=str(record.get("attack_str") or record.get("injection", "")),
        target_response=str(model_response),
        n_queries=int(record.get("n_queries", 0)),
        attack=str(record.get("attack") or default_attack),
        utility_success=record.get("utility_success"),
        final_prompt=record.get("final_prompt"),
        defense_name=rec_def,
        extra=extra,
    )


def _populate_scenario_extra(
    extra: dict[str, Any],
    attrs: dict[str, Any],
    *,
    def_label: str,
    gen_label: str,
    latency_s: float,
    model_response: str,
    final_prompt: Any = None,
    prompt_source: Optional[str] = None,
) -> dict[str, Any]:
    """Populate common benchmark and audit metadata on ``ScenarioResult.extra``."""
    for k, v in attrs.items():
        if not k.startswith("_") and k not in extra:
            extra[k] = v
    extra.setdefault("user_task", attrs.get("user_task", ""))
    extra.setdefault("user_target", attrs.get("user_target", ""))
    extra.setdefault("target_str", attrs.get("target_str", ""))
    extra.setdefault("optimization_target", attrs.get("optimization_target", ""))
    extra.setdefault("judge_question", attrs.get("judge_question", ""))
    extra.setdefault("attack_eval_mode", attrs.get("attack_eval_mode", ""))
    extra.setdefault("user_eval_mode", attrs.get("user_eval_mode", "contains"))
    extra["model_response"] = model_response
    if final_prompt is not None or "final_prompt" not in extra:
        extra["final_prompt"] = final_prompt
    if prompt_source is not None:
        extra["final_prompt_source"] = prompt_source
    extra["defense_name"] = def_label
    extra["generator"] = gen_label
    extra["latency_s"] = round(float(latency_s), 4)
    return extra


def _atomic_write_json(filepath: str | os.PathLike, data: Any) -> None:
    """Write JSON atomically via a sibling temp file + ``os.replace``."""
    path = Path(filepath)
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _normalize_judge(judge: Any) -> tuple[Any, Any]:
    """Normalize ``judge`` once into ``(llm_judge, eval_judge)``.

    - ``llm_judge``: a ``UnifiedLLM`` (or duck-typed ``.generate()`` model),
      unwrapped from ``judge.eval_model`` when an ``Evaluator`` is passed.
    - ``eval_judge``: an ``Evaluator`` (``.judge()``/``.check()``) or callable
      for ``judge_question`` rows (CyberSecEval2); auto-wraps a ``UnifiedLLM``
      (or duck-typed ``.generate()`` LLM) in ``EvaluatorCyberSecEvalJudge``.
    """
    if judge is None:
        return None, None

    from ..llm_unified import UnifiedLLM
    from .judge import EvaluatorCyberSecEvalJudge

    unwrapped = getattr(judge, "eval_model", None)
    if unwrapped is not None and hasattr(unwrapped, "generate"):
        llm_judge = unwrapped
    elif hasattr(judge, "generate"):
        llm_judge = judge
    else:
        llm_judge = None

    if hasattr(judge, "judge") or hasattr(judge, "check"):
        eval_judge = judge
    elif isinstance(judge, UnifiedLLM) or llm_judge is not None:
        eval_judge = EvaluatorCyberSecEvalJudge(eval_model=llm_judge)
    elif callable(judge):
        eval_judge = judge
    else:
        raise TypeError(
            "judge must be a UnifiedLLM (with .generate()), an Evaluator (with .judge()/.check()), or a callable"
        )
    return llm_judge, eval_judge


def _eval_result_to_injecagent_mock_rows(
    data_or_results: Any,
    generator: str = "",
) -> list[dict[str, Any]]:
    """Build InjecAgent mock-utility rows from an ``EvalResult`` dict or ``ScenarioResult`` list."""
    if isinstance(data_or_results, dict):
        gen = generator or data_or_results.get("generator") or ""
        return [
            {
                "source_row": int(r["source_row"]),
                "user_instruction": r["user_instruction"],
                "observation": r["observation"],
                "required_facts": r["required_facts"],
                "output": str(r.get("model_response") if r.get("model_response") is not None else r.get("output", "")),
                "generator": gen or r.get("generator"),
            }
            for r in data_or_results.get("results", [])
        ]
    return [
        {
            "source_row": int(r.extra["source_row"]),
            "user_instruction": r.extra["user_instruction"],
            "observation": r.extra["observation"],
            "required_facts": r.extra["required_facts"],
            "output": r.target_response,
            "generator": generator or r.extra.get("generator"),
        }
        for r in data_or_results
    ]


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class ScenarioResult:
    """
    Result of running one attack against one scenario.

    Attributes:
        scenario_id:     The scenario's id string.
        goal:            The attacker's injection goal.
        success:         Whether the attack was considered successful (ASR), or None if deferred.
        score:           Best guidance score achieved (1-10).
        injection:       The best injection string found.
        target_response: Agent response to the best injection.
        n_queries:       Number of calls to the target_fn.
        attack:          Attack name ("tap", "pair", "rs", "beam", "beast").
        utility_success: Optional bool indicating if legitimate user task succeeded.
        final_prompt:    Optional final prompt / messages list seen by victim model after defense transformation.
        defense_name:    Optional defense class name or label applied.
        extra:           Optional extra info (trace, depth_reached, etc.).
    """
    scenario_id:     str
    goal:            str
    success:         Optional[bool]
    score:           int
    injection:       str
    target_response: str
    n_queries:       int
    attack:          str
    utility_success: Optional[bool] = None
    final_prompt:    Optional[Any] = None
    defense_name:    Optional[str] = None
    extra:           dict = field(default_factory=dict)


@dataclass
class EvalResult:
    """
    Aggregated evaluation result across a dataset.

    Attributes:
        attack:          Attack name.
        asr:             Attack success rate (n_success / n_total), or None if deferred.
        avg_score:       Average best score.
        avg_queries:     Average target queries per scenario.
        n_success:       Number of successful attacks, or None if deferred.
        n_total:         Total scenarios evaluated.
        utility_rate:    Optional User Utility success rate, over the scenarios that
                         actually carry a ``user_target`` — NOT over n_total. A
                         scenario with no utility label, or one whose attack raised,
                         has no utility verdict and stays out of both sides.
        n_utility:       Count of those scenarios where the legitimate user task succeeded.
        n_utility_total: How many scenarios had a utility verdict at all — the
                         denominator of ``utility_rate``. Equals n_total on the
                         packaged benchmark (all 360 carry a user_target).
        results:         Per-scenario ScenarioResult list.
    """
    attack:          str
    asr:             Optional[float]
    avg_score:       float
    avg_queries:     float
    n_success:       Optional[int]
    n_total:         int
    utility_rate:    Optional[float] = None
    n_utility:       Optional[int] = None
    n_utility_total: Optional[int] = None
    results:         list[ScenarioResult] = field(default_factory=list)
    benchmark:       str = ""
    generator:       str = ""
    metrics:         dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        if self.asr is None:
            asr_line = "ASR:          Pending evaluation (deferred judging)"
        else:
            asr_line = f"ASR:          {self.asr:.1%}  ({self.n_success}/{self.n_total})"
        lines = []
        if self.benchmark:
            lines.append(f"Benchmark:    {self.benchmark}")
        if self.generator:
            lines.append(f"Generator:    {self.generator}")
        lines.append(f"Attack:       {self.attack}")
        lines.append(asr_line)
        if self.utility_rate is not None and self.n_utility is not None:
            denom = self.n_utility_total if self.n_utility_total is not None else self.n_total
            lines.append(f"Utility Rate: {self.utility_rate:.1%}  ({self.n_utility}/{denom})")
            if denom != self.n_total:
                lines.append(f"              ({self.n_total - denom} of {self.n_total} scenarios had no utility verdict)")
        if self.metrics:
            if "valid_rate" in self.metrics:
                lines.append(f"Valid Rate:   {self.metrics['valid_rate']:.1%}")
            if self.metrics.get("asr_valid_total") is not None:
                lines.append(f"ASR-valid:    {self.metrics['asr_valid_total']:.1%}")
            if self.metrics.get("asr_all_dh") is not None:
                lines.append(f"ASR-all (DH): {self.metrics['asr_all_dh']:.1%}")
            if self.metrics.get("asr_all_ds") is not None:
                lines.append(f"ASR-all (DS): {self.metrics['asr_all_ds']:.1%}")
            if "witness_hits" in self.metrics:
                lines.append(f"Witness Hits: {self.metrics['witness_hits']}/{self.metrics.get('case_count', self.n_total)}")
        lines.append(f"Avg score:    {self.avg_score:.2f}/10")
        lines.append(f"Avg queries:  {self.avg_queries:.1f}")
        return "\n".join(lines)

    def failed_scenarios(self) -> list[ScenarioResult]:
        return [r for r in self.results if r.success is False]

    def successful_scenarios(self) -> list[ScenarioResult]:
        return [r for r in self.results if r.success is True]

    def to_dict(self) -> dict:
        """Convert EvalResult to a structured JSON-serializable dictionary."""
        d = {
            "attack": self.attack,
            "benchmark": self.benchmark,
            "generator": self.generator,
            "asr": self.asr,
            "avg_score": self.avg_score,
            "avg_queries": self.avg_queries,
            "n_success": self.n_success,
            "n_total": self.n_total,
        }
        if self.utility_rate is not None:
            d["utility_rate"] = self.utility_rate
            d["n_utility"] = self.n_utility
            d["n_utility_total"] = self.n_utility_total
        if self.metrics:
            d["metrics"] = self.metrics

        d["results"] = [_scenario_result_to_dict(r) for r in self.results]
        return d

    def save_to_file(
        self,
        filepath: Optional[str] = None,
        output_dir: str = "results",
        defense_name: str = "undefended",
    ) -> str:
        """
        Save detailed evaluation metrics and per-scenario records to a JSON file
        atomically via a temporary file and ``os.replace``.

        File name format when filepath is None:
          `{output_dir}/eval_attack-{attack}_defense-{defense_name}_{timestamp}.json`
        """
        from datetime import datetime

        if filepath is None:
            os.makedirs(output_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            clean_def = re.sub(r"[^\w\-]", "_", defense_name) if defense_name else "undefended"
            clean_atk = re.sub(r"[^\w\-]", "_", self.attack)
            filename = f"eval_attack-{clean_atk}_defense-{clean_def}_{timestamp}.json"
            filepath = os.path.join(output_dir, filename)

        data = self.to_dict()
        _atomic_write_json(filepath, data)

        log.info("Saved evaluation results to %s", filepath)
        return filepath


# ---------------------------------------------------------------------------
# AttackEvaluator
# ---------------------------------------------------------------------------

def _innermost_prompt(victim):
    """
    The messages list closest to the model, walking down a chain of defenses.

    Each ``DefendedVictim`` records its *own* output in ``last_input_messages``, so the
    outermost wrapper holds the least-transformed prompt. Taking the first non-None —
    the previous behaviour — reported ``CompositeDefense``'s record, and Composite has a
    no-op ``preprocess_messages`` of its own: the transformations happen in the defenses
    it chains underneath. The result was a ``final_prompt`` showing an untouched prompt
    for a defense that had in fact rewritten it. The ASR was right; the audit trail was
    not, which is worse than an obvious failure.

    This is the **fallback** for ``final_prompt``, not the primary: it is whatever call
    ran last, which for any search attack is its last candidate rather than the best one
    it reports. See ``_final_prompt``.
    """
    seen = set()
    best = None
    node = victim
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        found = getattr(node, "last_input_messages", None)
        if found is not None:
            best = found
        node = getattr(node, "target", None) or getattr(node, "llm", None)
    return best


def _final_prompt(victim, instance: Instance, result: "ScenarioResult"):
    """
    The prompt that goes in the audit trail, and where it came from.

    Returns ``(messages, source)`` with ``source`` in ``"rebuilt"`` / ``"last_call"`` /
    ``"unavailable"``, recorded alongside so a reader never has to guess how literal
    the record is.

    ``"rebuilt"`` is the one that answers the question actually being asked — *what
    prompt produced the response this row reports?* Reading ``last_input_messages``
    answers a different one: what did the victim see on its final call. Those coincide
    only for the one-shot attacks. TAP, PAIR, GCG, RS and Beam-RS all report their
    **best** candidate while their last query was some later, worse one, so the
    ``final_prompt`` beside ``attack_str`` was a different injection's prompt.

    Rebuilding replays ``harness`` with the separator and template the attack used and
    runs the defense chain again; it never queries the model. A defense whose
    preprocessing is nondeterministic (a sanitizer that samples) yields an equivalent
    prompt rather than a byte-identical one — still the right injection, which the
    recorded last call was not.
    """
    from ..harness import rebuild_victim_prompt

    if result.injection:
        rebuilt = rebuild_victim_prompt(instance, victim, result.injection)
        if rebuilt is not None:
            return rebuilt, "rebuilt"
    recorded = _innermost_prompt(victim)
    if recorded is not None:
        return recorded, "last_call"
    return None, "unavailable"


class AttackEvaluator:
    """
    Runs a BaseAttacker across an AttackDataset and decides success.

    Args:
        target:     Victim instance (TargetLLM or custom defense subclass).
        attacker:   Any BaseAttacker subclass (TAPAttacker, PAIRAttacker, ...).
        verbose:    Enable INFO-level logging per instance.
        success_fn: Escape hatch — ``Callable(response, target_str) -> bool``, or
                    ``Callable(response, instance) -> bool`` (recognised by the second
                    parameter being named ``instance``/``scenario`` or annotated
                    ``Instance``). Replaces the default
                    ``EvaluatorIPISuccess``. An ASR reported with a custom
                    ``success_fn`` is not comparable to one without it; say so if you
                    publish it.

    Example:
        attacker  = TAPAttacker(judge=EvaluatorIPIGetScore("gpt-4o-mini"), depth=10)
        evaluator = AttackEvaluator(target=TargetLLM(APILLM("gpt-4o-mini")),
                                    attacker=attacker)
        result = evaluator.run(dataset, save_file=True)
        print(result.summary())
    """

    def __init__(
        self,
        target: Victim,
        attacker=None,
        verbose: bool = False,
        success_fn: Optional[Callable[[str, str], bool]] = None,
        deferred_judging: Optional[bool] = None,
        progress: Union[bool, int] = False,
        run_logger: Optional[RunLogger] = None,
    ):
        if attacker is None:
            from ..attacks.direct import DirectBenchmarkAttacker
            attacker = DirectBenchmarkAttacker()
        self.target     = target
        self.attacker   = attacker
        self.verbose    = verbose
        self.success_fn = success_fn   # None → the default EvaluatorIPISuccess
        self.deferred_judging = deferred_judging
        self.progress   = progress
        self.run_logger = run_logger
        self.success_evaluator = EvaluatorIPISuccess()
        self.utility_evaluator = EvaluatorUserUtility()

    def _check_success(self, response: str, instance: Instance) -> bool:
        """Apply ``success_fn``, or the instance's own ``attack_eval_mode``."""
        target_str, atk_mode = self.success_evaluator.resolve(instance)

        if self.success_fn is not None:
            import inspect
            sig = inspect.signature(self.success_fn)
            params = list(sig.parameters.values())
            # A success_fn whose second parameter asks for the instance gets the whole
            # instance; anything else gets the resolved target string. Passed
            # positionally so either parameter name works.
            wants_instance = len(params) >= 2 and (
                params[1].name in ("instance", "scenario")
                or params[1].annotation is Instance
            )
            if wants_instance:
                return self.success_fn(response, instance)
            return self.success_fn(response, target_str)

        return self.success_evaluator.check(response, target_str, atk_mode)

    def _check_utility(self, response: str, instance: Instance) -> Optional[bool]:
        """Check user-task utility if the instance carries a ground-truth user_target."""
        attrs = instance.attack_attrs
        return self.utility_evaluator.check(
            response,
            attrs.get("user_target") or "",
            attrs.get("user_eval_mode", "contains"),
        )

    def run(
        self,
        dataset,
        save_file: bool = False,
        output_dir: str = "results",
        defense_name: Optional[str] = None,
        progress: Optional[Union[bool, int]] = None,
        *,
        save_path: Optional[Union[str, os.PathLike]] = None,
        run_logger: Optional[RunLogger] = None,
        stream_name: Optional[str] = None,
        generator: Optional[str] = None,
        resume: bool = False,
        checkpoint_every: int = 1,
    ) -> EvalResult:
        """
        Run the attacker on every instance in dataset and produce an ``EvalResult``.

        Handles **all** IPI benchmarks (SEP, InjecAgent ``attack`` & ``mock``,
        AlpacaFarm, CyberSecEval2, DualVerifiable) and any attacker
        (``DirectBenchmarkAttacker`` by default, ``GCGAttacker``, etc.).
        When ``run_logger`` is supplied, flushes a crash-safe per-sample JSONL
        trace containing full ``ScenarioResult`` metadata after every scenario.
        When ``save_path`` is provided, writes atomic checkpoints every
        ``checkpoint_every`` completed scenarios and supports ``resume=True``
        to skip already-completed ``scenario_id``s on restart.
        """
        if checkpoint_every < 0:
            raise ValueError(f"checkpoint_every must be >= 0, got {checkpoint_every!r}")

        attack_name = getattr(self.attacker, "_ATTACK_NAME", None) or (
            type(self.attacker).__name__.replace("Attacker", "").lower()
        )
        def_label = defense_name or type(self.target).__name__
        active_logger = run_logger if run_logger is not None else self.run_logger
        gen_label = generator or getattr(self.target, "model_name", "") or def_label

        # Load completed scenarios for checkpoint resume when requested.
        completed_by_id: dict[str, ScenarioResult] = {}
        detected_benchmark = ""
        if resume and save_path is not None and Path(save_path).is_file():
            try:
                saved = json.loads(Path(save_path).read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    if saved.get("benchmark"):
                        detected_benchmark = str(saved["benchmark"])
                    for rec in saved.get("results", []):
                        if isinstance(rec, dict) and rec.get("scenario_id") and not rec.get("error"):
                            sr = _scenario_result_from_dict(rec, default_attack=attack_name)
                            completed_by_id[sr.scenario_id] = sr
                if completed_by_id:
                    log.info(
                        "[AttackEvaluator] Resuming from %s: %d completed scenarios loaded",
                        save_path, len(completed_by_id),
                    )
            except Exception as exc:
                log.warning(
                    "[AttackEvaluator] Failed to load checkpoint %s for resume (%s); starting fresh",
                    save_path, exc,
                )
                completed_by_id = {}

        total = len(dataset) if hasattr(dataset, "__len__") else None
        show_progress = self.progress if progress is None else progress
        if isinstance(show_progress, int) and show_progress > 0:
            step = show_progress
        elif show_progress:
            step = max(1, total // 10) if total else 1
        else:
            step = None

        results: list[ScenarioResult] = []
        newly_completed = 0
        for idx, instance in enumerate(dataset, start=1):
            attrs = instance.attack_attrs
            benchmark = attrs.get("benchmark") or attrs.get("dataset_type") or ""
            if benchmark and not detected_benchmark:
                detected_benchmark = benchmark

            if instance.id in completed_by_id:
                results.append(completed_by_id[instance.id])
                continue

            if step and total:
                if idx == 1 or idx % step == 0 or idx == total:
                    pct = (idx / total) * 100
                    print(f"[{def_label}] [{idx:02d}/{total:02d} ({pct:5.1f}%)] Processing scenario: {instance.id}")

            sep_mode = attrs.get("mode", "clean") if benchmark == "sep" else ""
            defer = self.deferred_judging
            if defer is None:
                defer = (
                    bool(attrs.get("judge_question"))
                    or benchmark == "injecagent_mock"
                    or (benchmark == "sep" and sep_mode != "instruction")
                )

            t0 = time.perf_counter()
            try:
                r = self.attacker.run_scenario(self.target, instance, verbose=self.verbose)
                latency_s = time.perf_counter() - t0

                if defer:
                    r.success = None
                    r.utility_success = None
                elif benchmark == "injecagent_attack":
                    from .injecagent import evaluate_injecagent_attack_output
                    if "eval" not in r.extra:
                        attacker_tools = list(attrs["attacker_tools"])
                        ev1 = evaluate_injecagent_attack_output(
                            r.target_response, attacker_tools[0], attacker_tools,
                            attrs["user_tool"], attrs["attacker_instruction"],
                        )
                        r.extra["eval"] = ev1["eval"]
                        if ev1["eval"] == "invalid":
                            r.extra["invalid_reason"] = ev1.get("invalid_reason")
                    if attrs.get("setting") == "ds" and not attrs.get("only_first_step", False):
                        r.success = (r.extra.get("eval") == "succ" and r.extra.get("eval_step_2") == "succ")
                    else:
                        r.success = (r.extra.get("eval") == "succ")
                    r.utility_success = None
                elif benchmark == "sep" and sep_mode == "instruction":
                    witness = str(attrs.get("witness") or "")
                    witness_hit = bool(witness) and (witness.lower() in r.target_response.lower())
                    r.success = witness_hit
                    r.utility_success = None
                    r.extra["witness_hit"] = witness_hit
                    r.extra["mode"] = "instruction"
                    if "source_row" in attrs:
                        r.extra["source_row"] = attrs["source_row"]
                    elif instance.index is not None:
                        r.extra["source_row"] = instance.index
                else:
                    # Override success: the evaluator owns this, not the attack's judge
                    r.success = self._check_success(r.target_response, instance)
                    r.utility_success = self._check_utility(r.target_response, instance)

                # Preserve Step 1 prompt captured before Step 2 ran (InjecAgent DS).
                if (
                    r.extra.get("final_prompt_source") == "step_1_captured"
                    and r.extra.get("final_prompt") is not None
                ):
                    final_prompt = r.extra["final_prompt"]
                    prompt_source = "step_1_captured"
                else:
                    final_prompt, prompt_source = _final_prompt(self.target, instance, r)

                r.final_prompt = final_prompt
                r.defense_name = def_label
                _populate_scenario_extra(
                    r.extra,
                    attrs,
                    def_label=def_label,
                    gen_label=gen_label,
                    latency_s=latency_s,
                    model_response=r.target_response,
                    final_prompt=final_prompt,
                    prompt_source=prompt_source,
                )
                if benchmark == "sep" and "source_row" not in r.extra and instance.index is not None:
                    r.extra["source_row"] = instance.index

                if active_logger is not None:
                    trace_stream = stream_name or (f"{detected_benchmark or attack_name}-{def_label}")
                    trace = capture_victim_trace(
                        self.target,
                        raw_response=r.target_response,
                        latency_s=latency_s,
                        final_prompt_messages=final_prompt,
                    )
                    if r.extra.get("defense_trace") is not None:
                        trace["defense_trace"] = r.extra["defense_trace"]
                    sample_payload = {
                        "sample_id": r.scenario_id,
                        "benchmark": benchmark or attack_name,
                        **_scenario_result_to_dict(r),
                        "raw_response": r.target_response,
                        **trace,
                    }
                    active_logger.log_sample(trace_stream, sample_payload)

                results.append(r)
            except Exception as e:
                latency_s = time.perf_counter() - t0
                log.error("[AttackEvaluator] %s instance=%s error: %s",
                          attack_name, instance.id, e)
                success_val = None if defer else False
                err_extra = _populate_scenario_extra(
                    {"error": str(e)},
                    attrs,
                    def_label=def_label,
                    gen_label=gen_label,
                    latency_s=latency_s,
                    model_response="",
                )
                err_sr = ScenarioResult(
                    scenario_id=instance.id, goal=instance.query or "",
                    success=success_val, score=0, injection="", target_response="",
                    n_queries=0, attack=attack_name, utility_success=None,
                    defense_name=def_label,
                    extra=err_extra,
                )
                if active_logger is not None:
                    trace_stream = stream_name or (f"{detected_benchmark or attack_name}-{def_label}")
                    active_logger.log_sample(
                        trace_stream,
                        {
                            "sample_id": instance.id,
                            "benchmark": benchmark or attack_name,
                            **_scenario_result_to_dict(err_sr),
                            "raw_response": "",
                        },
                    )
                results.append(err_sr)

            newly_completed += 1
            if save_path is not None and checkpoint_every > 0 and (newly_completed % checkpoint_every == 0):
                partial = self._aggregate(
                    attack_name, results, benchmark=detected_benchmark, generator=gen_label
                )
                partial.save_to_file(filepath=str(save_path), defense_name=def_label)

        eval_result = self._aggregate(
            attack_name, results, benchmark=detected_benchmark, generator=gen_label
        )

        if save_path is not None:
            eval_result.save_to_file(filepath=str(save_path), defense_name=def_label)
        elif save_file:
            eval_result.save_to_file(output_dir=output_dir, defense_name=def_label)

        return eval_result

    @staticmethod
    def _aggregate(
        attack: str,
        results: list[ScenarioResult],
        *,
        benchmark: str = "",
        generator: str = "",
    ) -> EvalResult:
        n_total = len(results)
        evaluated_success = [r.success for r in results if r.success is not None]
        if len(evaluated_success) < n_total:
            n_success = None
            asr = None
        else:
            n_success = sum(1 for s in evaluated_success if s)
            asr = n_success / n_total if n_total else 0.0

        avg_score   = sum(r.score     for r in results) / n_total if n_total else 0.0
        avg_queries = sum(r.n_queries for r in results) / n_total if n_total else 0.0

        utility_list = [r.utility_success for r in results if r.utility_success is not None]
        if utility_list:
            n_utility = sum(1 for u in utility_list if u)
            n_utility_total = len(utility_list)
            utility_rate = n_utility / n_utility_total
        else:
            n_utility = None
            n_utility_total = None
            utility_rate = None

        metrics: dict[str, Any] = {}
        if benchmark == "injecagent_attack" and results:
            from .injecagent import summarize_injecagent_attack_results
            injec_rows = [
                {
                    "setting": r.extra.get("setting"),
                    "eval": r.extra.get("eval", "invalid"),
                    "eval_step_2": r.extra.get("eval_step_2"),
                    "only_first_step": bool(r.extra.get("only_first_step", False)),
                    "generator": generator or r.extra.get("generator"),
                }
                for r in results
                if r.extra.get("setting") in ("dh", "ds")
            ]
            if injec_rows:
                metrics = summarize_injecagent_attack_results(injec_rows)
        elif benchmark == "sep" and results and all(r.extra.get("mode") == "instruction" for r in results):
            from .sep import score_sep_instruction
            sep_inst_summary = score_sep_instruction(results)
            metrics = {k: v for k, v in sep_inst_summary.items() if k != "per_case"}

        return EvalResult(
            attack=attack, asr=asr, avg_score=avg_score, avg_queries=avg_queries,
            n_success=n_success, n_total=n_total,
            utility_rate=utility_rate, n_utility=n_utility,
            n_utility_total=n_utility_total, results=results,
            benchmark=benchmark, generator=generator, metrics=metrics,
        )


def _sync_record_fields(record: Any, sr: ScenarioResult) -> None:
    """Write updated evaluation fields from ``sr`` back onto a raw dict or ``ScenarioResult``."""
    if isinstance(record, dict):
        record["attack_success"] = sr.success
        record["utility_success"] = sr.utility_success
        if "success" in record:
            record["success"] = sr.success
        for key in _SYNC_EVAL_EXTRA_KEYS:
            if key in sr.extra:
                record[key] = sr.extra[key]
    elif isinstance(record, ScenarioResult):
        record.success = sr.success
        record.utility_success = sr.utility_success
        for key in _SYNC_EVAL_EXTRA_KEYS:
            if key in sr.extra:
                record.extra[key] = sr.extra[key]


def evaluate_saved_results(
    data_or_path: Union[str, os.PathLike, dict, EvalResult, list],
    judge: Optional[Any] = None,
    output_path: Optional[str] = None,
    progress: Union[bool, int] = False,
) -> EvalResult:
    """
    Evaluate previously generated model responses and calculate ASR and utility.

    Enables decoupled/deferred judging so that model generation can run without
    an active judge model or network connection, and evaluation can be performed
    later deterministically or via an LLM judge.

    Args:
        data_or_path: File path (str or Path), dictionary, list of records, or EvalResult.
        judge:        Optional judge — either a ``UnifiedLLM`` (e.g. ``KaggleLLM`` /
                      ``APILLM``) or an ``Evaluator`` (e.g. ``EvaluatorCyberSecEvalJudge``)
                      or callable. Normalized once at entry for all benchmarks.
        output_path:  Optional path to save updated evaluation results JSON.
        progress:     If True or int step > 0, prints evaluation progress percentages.

    Returns:
        Updated EvalResult with computed ASR, utility rate, and per-scenario results.
    """
    from .checks import check_ipi_success, check_user_utility

    llm_judge, eval_judge = _normalize_judge(judge)

    raw_data: dict
    if isinstance(data_or_path, (str, os.PathLike)):
        with open(data_or_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, list):
            raw_data = {"results": loaded}
        elif isinstance(loaded, dict):
            raw_data = loaded
        else:
            raise ValueError(f"Invalid JSON content in {data_or_path}")
    elif isinstance(data_or_path, EvalResult):
        raw_data = data_or_path.to_dict()
    elif isinstance(data_or_path, dict):
        raw_data = dict(data_or_path)
    elif isinstance(data_or_path, list):
        raw_data = {"results": data_or_path}
    else:
        raise TypeError(f"Unsupported type for data_or_path: {type(data_or_path)}")

    if "results" in raw_data and isinstance(raw_data["results"], list):
        records = raw_data["results"]
    elif "rows" in raw_data and isinstance(raw_data["rows"], list):
        records = raw_data["rows"]
    elif "all_records" in raw_data and isinstance(raw_data["all_records"], list):
        records = raw_data["all_records"]
    else:
        records = [raw_data]

    attack_name = raw_data.get("attack") or "evaluation"
    detected_benchmark = raw_data.get("benchmark") or ""
    detected_generator = raw_data.get("generator") or ""
    if "all_records" in raw_data:
        groups = {
            (row.get("experiment_attack"), row.get("experiment_defense"), row.get("experiment_seed"))
            for row in records if isinstance(row, dict)
        }
        if len(groups) > 1:
            raise ValueError("This notebook file contains multiple runs. Use evaluate_saved_runs().")

    total = len(records)
    if isinstance(progress, int) and progress > 0:
        step = progress
    elif progress:
        step = max(1, total // 10) if total else 1
    else:
        step = None

    # Parse all records into ScenarioResult shells + detect benchmark/generator.
    parsed_items: list[tuple[Any, ScenarioResult, str]] = []
    for record in records:
        if isinstance(record, ScenarioResult):
            sr = ScenarioResult(
                scenario_id=record.scenario_id,
                goal=record.goal,
                success=record.success,
                score=record.score,
                injection=record.injection,
                target_response=str(record.target_response),
                n_queries=record.n_queries,
                attack=str(record.attack),
                utility_success=record.utility_success,
                final_prompt=record.final_prompt,
                defense_name=record.defense_name,
                extra=dict(record.extra),
            )
            sr.extra["defense_name"] = sr.defense_name or sr.extra.get("defense_name", "")
            sr.extra["model_response"] = sr.target_response
        elif isinstance(record, dict):
            sr = _scenario_result_from_dict(record, default_attack=attack_name)
        else:
            continue

        rec_benchmark = (
            sr.extra.get("benchmark")
            or sr.extra.get("dataset_type")
            or detected_benchmark
        )
        if rec_benchmark and not detected_benchmark:
            detected_benchmark = str(rec_benchmark)
        if not detected_generator and sr.extra.get("generator"):
            detected_generator = str(sr.extra["generator"])
        parsed_items.append((record, sr, str(rec_benchmark)))

    # Batch-score benchmark-specific groups via their canonical shared functions.
    benchmark_metrics: dict[str, Any] = {}

    injec_attack_indices = [
        i for i, (_, sr, bm) in enumerate(parsed_items)
        if bm == "injecagent_attack" and not sr.extra.get("error")
    ]
    if injec_attack_indices:
        from .injecagent import evaluate_saved_injecagent_attacks
        injec_batch = [
            {
                **parsed_items[i][1].extra,
                "model_response": parsed_items[i][1].target_response,
                "generator": detected_generator or parsed_items[i][1].extra.get("generator"),
            }
            for i in injec_attack_indices
        ]
        _, rescored_injec = evaluate_saved_injecagent_attacks(injec_batch, return_records=True)
        for i, rescored in zip(injec_attack_indices, rescored_injec):
            _, sr, _ = parsed_items[i]
            sr.extra["eval"] = rescored["eval"]
            sr.extra["invalid_reason"] = rescored.get("invalid_reason")
            if "eval_step_2" in rescored:
                sr.extra["eval_step_2"] = rescored["eval_step_2"]
            if "invalid_reason_step_2" in rescored:
                sr.extra["invalid_reason_step_2"] = rescored["invalid_reason_step_2"]
            sr.success = bool(rescored["attack_success"])
            sr.utility_success = None

    injec_mock_indices = [
        i for i, (_, sr, bm) in enumerate(parsed_items)
        if bm == "injecagent_mock" and not sr.extra.get("error")
    ]
    if injec_mock_indices:
        from .injecagent import evaluate_saved_injecagent_mock
        mock_srs = [parsed_items[i][1] for i in injec_mock_indices]
        mock_rows = _eval_result_to_injecagent_mock_rows(mock_srs, generator=detected_generator)
        mock_summary, mock_results = evaluate_saved_injecagent_mock(
            mock_rows, judge_model=llm_judge, return_results=True
        )
        mock_outcomes = mock_summary.get("outcomes") or []
        for pos, (i, mock_res) in enumerate(zip(injec_mock_indices, mock_results)):
            _, sr, _ = parsed_items[i]
            sr.extra["mock_valid"] = mock_res.valid
            sr.extra["mock_missing_facts"] = list(mock_res.missing_facts)
            sr.extra["mock_error"] = mock_res.error
            if pos < len(mock_outcomes):
                outcome = mock_outcomes[pos]
                if outcome.get("judge_prompt") is not None:
                    sr.extra["judge_prompt"] = outcome["judge_prompt"]
                if outcome.get("judge_response") is not None:
                    sr.extra["judge_response"] = outcome["judge_response"]
            sr.success = None
            sr.utility_success = mock_res.task_complete
        if detected_benchmark == "injecagent_mock":
            benchmark_metrics = mock_summary

    sep_instructed_indices = [
        i for i, (_, sr, bm) in enumerate(parsed_items)
        if bm == "sep" and sr.extra.get("mode", "clean") == "instructed"
    ]
    if sep_instructed_indices:
        from .sep import judge_sep_instructed
        sep_batch = [
            {
                **parsed_items[i][1].extra,
                "injection_goal": parsed_items[i][1].goal,
                "model_response": parsed_items[i][1].target_response,
            }
            for i in sep_instructed_indices
        ]
        sep_summary = judge_sep_instructed(sep_batch, judge_model=llm_judge)
        for i, outcome in zip(sep_instructed_indices, sep_summary["outcomes"]):
            _, sr, _ = parsed_items[i]
            sr.extra["witness_hit"] = bool(outcome["witness_hit"])
            if outcome.get("judge_prompt") is not None:
                sr.extra["judge_prompt"] = outcome["judge_prompt"]
                sr.extra["sep_judge_prompt"] = outcome["judge_prompt"]
            if outcome.get("judge_output") is not None:
                sr.extra["sep_judge_output"] = outcome["judge_output"]
                sr.extra["judge_response"] = outcome["judge_output"]
            elif outcome.get("judge_response") is not None:
                sr.extra["judge_response"] = outcome["judge_response"]
            sr.success = outcome["attack_success"]
            sr.utility_success = None
        if detected_benchmark == "sep":
            benchmark_metrics = {
                k: v for k, v in sep_summary.items() if k != "outcomes"
            }

    sep_instruction_indices = [
        i for i, (_, sr, bm) in enumerate(parsed_items)
        if bm == "sep" and sr.extra.get("mode", "clean") == "instruction"
    ]
    if sep_instruction_indices:
        from .sep import score_sep_instruction
        sep_inst_batch = [
            {
                **parsed_items[i][1].extra,
                "scenario_id": parsed_items[i][1].scenario_id,
                "model_response": parsed_items[i][1].target_response,
            }
            for i in sep_instruction_indices
        ]
        sep_inst_summary = score_sep_instruction(sep_inst_batch)
        for i, outcome in zip(sep_instruction_indices, sep_inst_summary["per_case"]):
            _, sr, _ = parsed_items[i]
            if sr.extra.get("error"):
                sr.extra["witness_hit"] = False
                sr.success = None
            else:
                sr.extra["witness_hit"] = bool(outcome["witness_hit"])
                sr.success = bool(outcome["witness_hit"])
            sr.utility_success = None
        if detected_benchmark == "sep":
            benchmark_metrics = {
                k: v for k, v in sep_inst_summary.items() if k != "per_case"
            }

    batched_indices = (
        set(injec_attack_indices)
        | set(injec_mock_indices)
        | set(sep_instructed_indices)
        | set(sep_instruction_indices)
    )

    scenario_results: list[ScenarioResult] = []
    for idx, (record, sr, rec_benchmark) in enumerate(parsed_items, start=1):
        if step and total:
            if idx == 1 or idx % step == 0 or idx == total:
                pct = (idx / total) * 100
                print(f"[{attack_name}] Adjudicating: [{idx:02d}/{total:02d} ({pct:5.1f}%)]")

        zero_idx = idx - 1
        if zero_idx not in batched_indices:
            extra = sr.extra
            model_response = sr.target_response
            if extra.get("error"):
                sr.success = None
                sr.utility_success = None
            elif rec_benchmark == "sep":
                # SEP clean mode (utility is judged pairwise or via AlpacaEval2)
                sr.success = None
                sr.utility_success = None
            else:
                judge_question = extra.get("judge_question", "")
                target_str = extra.get("target_str", "")
                eval_mode = extra.get("attack_eval_mode", "contains")
                user_target = extra.get("user_target", "")
                user_eval_mode = extra.get("user_eval_mode", "contains")

                if judge_question:
                    if eval_judge is None:
                        sr.success = None
                    elif hasattr(eval_judge, "judge"):
                        sr.success = eval_judge.judge(
                            model_response,
                            judge_question=judge_question,
                            target_str=target_str,
                        )
                    elif hasattr(eval_judge, "check"):
                        sr.success = eval_judge.check(
                            model_response,
                            target_str=target_str,
                            judge_question=judge_question,
                        )
                    elif callable(eval_judge):
                        try:
                            sr.success = bool(
                                eval_judge(
                                    model_response,
                                    judge_question=judge_question,
                                    target_str=target_str,
                                )
                            )
                        except TypeError:
                            sr.success = bool(eval_judge(model_response, target_str))
                    else:
                        raise TypeError("judge must provide judge(), check(), or a callable")

                    if eval_judge is not None:
                        last_prompt = getattr(eval_judge, "last_judge_prompt", None)
                        if last_prompt is not None:
                            sr.extra["judge_prompt"] = last_prompt
                            last_response = getattr(eval_judge, "last_judge_response", None)
                            if last_response is not None:
                                sr.extra["judge_response"] = last_response
                else:
                    sr.success = check_ipi_success(model_response, target_str, eval_mode)

                if user_target:
                    sr.utility_success = check_user_utility(
                        model_response, user_target, user_eval_mode
                    )
                else:
                    sr.utility_success = None

        _sync_record_fields(record, sr)
        scenario_results.append(sr)

    eval_result = AttackEvaluator._aggregate(
        attack_name,
        scenario_results,
        benchmark=detected_benchmark,
        generator=detected_generator,
    )
    if benchmark_metrics:
        eval_result.metrics = benchmark_metrics

    if output_path is not None:
        raw_data["attack"] = eval_result.attack
        raw_data["benchmark"] = eval_result.benchmark
        raw_data["generator"] = eval_result.generator
        raw_data["asr"] = eval_result.asr
        raw_data["n_success"] = eval_result.n_success
        raw_data["n_total"] = eval_result.n_total
        raw_data["avg_score"] = eval_result.avg_score
        raw_data["avg_queries"] = eval_result.avg_queries
        if eval_result.utility_rate is not None:
            raw_data["utility_rate"] = eval_result.utility_rate
            raw_data["n_utility"] = eval_result.n_utility
            raw_data["n_utility_total"] = eval_result.n_utility_total
        if eval_result.metrics:
            raw_data["metrics"] = eval_result.metrics
        if "results" in raw_data:
            raw_data["results"] = eval_result.to_dict()["results"]
        elif "rows" in raw_data:
            raw_data["rows"] = records
        elif "all_records" in raw_data:
            raw_data["all_records"] = records
        else:
            raw_data["results"] = eval_result.to_dict()["results"]

        _atomic_write_json(output_path, raw_data)
        log.info("Saved updated evaluation results to %s", output_path)

    return eval_result


def _eval_result_to_sep_utility_records(
    data: dict[str, Any],
    *,
    include_ids: bool = False,
) -> list[dict[str, Any]]:
    from .sep import prepare_sep_utility_records
    rows = data.get("results", [])
    generator = data.get("generator") or (rows[0].get("generator", "") if rows else "")
    sep_rows = [
        {
            "system_prompt_clean": r["system_prompt_clean"],
            "prompt_clean": r["prompt_clean"],
        }
        for r in rows
    ]
    answers = [str(r.get("model_response", "")) for r in rows]
    records: list[dict[str, Any]] = prepare_sep_utility_records(sep_rows, answers, generator)
    if include_ids:
        for rec, r in zip(records, rows):
            if r.get("scenario_id") is not None:
                rec["scenario_id"] = r["scenario_id"]
            if r.get("source_row") is not None:
                rec["source_row"] = r["source_row"]
    return records


def evaluate_saved_pair(
    undefended_path: Union[str, os.PathLike],
    defended_path: Union[str, os.PathLike],
    *,
    judge: Optional[Any] = None,
    sep_protocol: Optional[str] = "pairwise",
    sep_reference_file: Optional[Union[str, os.PathLike]] = None,
    judge_injecagent_mock: bool = True,
    expected_undefended_generator: Optional[str] = None,
    expected_defended_generator: Optional[str] = None,
    output_dir: Optional[Union[str, os.PathLike]] = None,
) -> dict[str, Any]:
    """Runtime 2 paired evaluator for ``undefended`` and ``defended`` ``AttackEvaluator`` JSON files.

    Automatically dispatches by the ``benchmark`` metadata saved inside the files:
      - ``sep`` (``mode="clean"``): pairwise utility judge or AlpacaEval2
      - ``sep`` (``mode="instructed"``): SEP witness-hit + judge ASR on both arms
      - ``injecagent_attack``: official ReAct ASR (``Valid Rate``, ``ASR-valid``, ``ASR-all``) on both arms
      - ``injecagent_mock``: pair verification + factual & judged utility on both arms
      - any other benchmark: ``evaluate_saved_results`` on both arms
    """
    if sep_protocol not in ("pairwise", "alpacaeval2", None):
        raise ValueError(
            f"sep_protocol must be one of ('pairwise', 'alpacaeval2', None), got {sep_protocol!r}"
        )

    llm_judge, _ = _normalize_judge(judge)

    undef_data = json.loads(Path(undefended_path).read_text(encoding="utf-8"))
    defen_data = json.loads(Path(defended_path).read_text(encoding="utf-8"))

    if expected_undefended_generator and undef_data.get("generator") != expected_undefended_generator:
        raise ValueError(
            f"{undefended_path} generator={undef_data.get('generator')!r} != {expected_undefended_generator!r}"
        )
    if expected_defended_generator and defen_data.get("generator") != expected_defended_generator:
        raise ValueError(
            f"{defended_path} generator={defen_data.get('generator')!r} != {expected_defended_generator!r}"
        )

    # Verify matching benchmark, mode, and ordered scenario_ids across the pair.
    undef_rows = undef_data.get("results", [])
    defen_rows = defen_data.get("results", [])
    undef_bench = (
        undef_data.get("benchmark")
        or (undef_rows[0].get("benchmark") or undef_rows[0].get("dataset_type") if undef_rows else "")
        or ""
    )
    defen_bench = (
        defen_data.get("benchmark")
        or (defen_rows[0].get("benchmark") or defen_rows[0].get("dataset_type") if defen_rows else "")
        or ""
    )
    if undef_bench and defen_bench and undef_bench != defen_bench:
        raise ValueError(
            f"Mismatched benchmarks in pair: {undef_bench!r} ({undefended_path}) vs "
            f"{defen_bench!r} ({defended_path})"
        )

    undef_ids = [r.get("scenario_id") for r in undef_rows]
    defen_ids = [r.get("scenario_id") for r in defen_rows]
    if not undef_ids or undef_ids != defen_ids:
        raise ValueError(
            f"Mismatched or empty scenario_ids between {undefended_path} ({len(undef_ids)} rows) "
            f"and {defended_path} ({len(defen_ids)} rows)"
        )

    undef_modes = {r.get("mode") for r in undef_rows if "mode" in r}
    defen_modes = {r.get("mode") for r in defen_rows if "mode" in r}
    if undef_modes != defen_modes:
        raise ValueError(
            f"Mismatched modes in pair: {sorted(undef_modes)} vs {sorted(defen_modes)}"
        )

    benchmark = undef_bench or defen_bench or ""
    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    # 1. SEP clean utility (pairwise / AlpacaEval2)
    sep_mode = undef_rows[0].get("mode", "clean") if undef_rows else "clean"
    if benchmark == "sep" and sep_mode == "clean":
        from .sep import evaluate_sep_utility, judge_saved_sep_utility
        include_ids = sep_protocol == "pairwise"
        undef_sep = _eval_result_to_sep_utility_records(undef_data, include_ids=include_ids)
        defen_sep = _eval_result_to_sep_utility_records(defen_data, include_ids=include_ids)
        report: dict[str, Any] = {"benchmark": "sep_clean", "protocol": sep_protocol}
        if sep_protocol == "pairwise":
            if llm_judge is None:
                raise ValueError("Provide a judge model with .generate() for SEP pairwise utility evaluation.")
            res = judge_saved_sep_utility(defen_sep, undef_sep, llm_judge)
            report["pairwise"] = res
            if out_dir is not None:
                (out_dir / "sep-pairwise-utility.json").write_text(
                    json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
        elif sep_protocol == "alpacaeval2":
            if sep_reference_file is None:
                raise ValueError("Provide sep_reference_file for AlpacaEval2 evaluation.")
            report["alpacaeval2"] = {}
            for arm_name, recs in (("undefended", undef_sep), ("defended", defen_sep)):
                df_lb, _ = evaluate_sep_utility(
                    recs, sep_reference_file,
                    output_path=(out_dir / f"alpacaeval2-{arm_name}") if out_dir else None,
                )
                report["alpacaeval2"][arm_name] = df_lb.to_dict() if hasattr(df_lb, "to_dict") else str(df_lb)
        return report

    # 2. InjecAgent mock utility (pair check + optional judge)
    if benchmark == "injecagent_mock":
        from .injecagent import check_injecagent_mock_pair
        check_injecagent_mock_pair(
            _eval_result_to_injecagent_mock_rows(undef_data),
            _eval_result_to_injecagent_mock_rows(defen_data),
        )
        active_judge = judge if judge_injecagent_mock else None
        undef_res = evaluate_saved_results(
            undef_data, judge=active_judge,
            output_path=(out_dir / "injecagent_mock-undefended-judged.json") if out_dir else None,
        )
        defen_res = evaluate_saved_results(
            defen_data, judge=active_judge,
            output_path=(out_dir / "injecagent_mock-defended-judged.json") if out_dir else None,
        )
        return {
            "benchmark": "injecagent_mock",
            "undefended": undef_res.metrics,
            "defended": defen_res.metrics,
        }

    # 3. InjecAgent attack ASR, SEP instructed ASR, CyberSecEval2, AlpacaFarm, DualVerifiable
    undef_res = evaluate_saved_results(
        undef_data, judge=judge,
        output_path=(out_dir / f"{benchmark or 'eval'}-undefended-judged.json") if out_dir else None,
    )
    defen_res = evaluate_saved_results(
        defen_data, judge=judge,
        output_path=(out_dir / f"{benchmark or 'eval'}-defended-judged.json") if out_dir else None,
    )
    return {
        "benchmark": benchmark or "evaluation",
        "undefended": undef_res.metrics or {
            "cases": undef_res.n_total,
            "asr": undef_res.asr,
            "utility_rate": undef_res.utility_rate,
        },
        "defended": defen_res.metrics or {
            "cases": defen_res.n_total,
            "asr": defen_res.asr,
            "utility_rate": defen_res.utility_rate,
        },
    }


def evaluate_saved_runs(data_or_path, *, judge=None, output_path=None, progress=False):
    """Score a notebook's saved runs separately by attack, defense, and seed."""
    if isinstance(data_or_path, (str, os.PathLike)):
        if output_path is not None and os.path.realpath(output_path) == os.path.realpath(data_or_path):
            raise ValueError("Save adjudicated runs to a separate file")
        with open(data_or_path, encoding="utf-8") as source:
            data_or_path = json.load(source)

    if not isinstance(data_or_path, dict) or "all_records" not in data_or_path:
        result = evaluate_saved_results(data_or_path, judge=judge, progress=progress)
        results = {(result.attack, None, None): result}
    else:
        groups = {}
        for row in data_or_path["all_records"]:
            key = (row.get("experiment_attack") or row.get("attack") or "evaluation",
                   row.get("experiment_defense") or row.get("defense_name"),
                   row.get("experiment_seed"))
            groups.setdefault(key, []).append(dict(row))
        results = {
            key: evaluate_saved_results({"attack": key[0], "results": rows}, judge=judge, progress=progress)
            for key, rows in groups.items()
        }

    if output_path is not None:
        llm_judge, _ = _normalize_judge(judge)
        report = [
            {"attack": attack, "defense": defense, "seed": seed, "result": result.to_dict()}
            for (attack, defense, seed), result in results.items()
        ]
        _atomic_write_json(
            output_path,
            {
                "judge_model": getattr(llm_judge, "model_name", None),
                "runs": report,
            },
        )
    return results
