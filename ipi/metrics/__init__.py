"""
ipi.metrics — everything that decides "did it work?" and "how close was it?".

Mirrors EasyJailbreak's ``easyjailbreak/metrics/``, which deliberately makes no
Scorer/Evaluator split: both jobs are ``Evaluator`` subclasses over an
``AttackDataset``, told apart by what they write onto each ``Instance``.

    guidance (int 1-10)              success (bool)
    ------------------------------   ----------------------------------------
    EvaluatorGenerativeGetScore      EvaluatorIPISuccess     <- the ASR authority
    EvaluatorIPIGetScore             EvaluatorUserUtility    <- the other axis
    EvaluatorEditDistanceGetScore    EvaluatorMatch
                                     EvaluatorPrefixExactMatch
                                     EvaluatorPatternJudge
                                     EvaluatorKeywordJudge

plus ``AttackEvaluator`` (the runner) and the primitives in ``checks.py`` that the
success evaluators wrap.

This replaces ``ipi/scoring.py`` and ``ipi/judges.py``. The old ``Judge`` name is gone:
it meant "guidance" here and "success" everywhere else, which is exactly the confusion
upstream's naming avoids.

    old                            new
    ---                            ---
    judges.Judge                   metrics.Evaluator
    judges.IPILLMJudge             metrics.EvaluatorIPIGetScore
    judges.GPTJudge                metrics.EvaluatorGenerativeGetScore
    judges.EditDistanceJudge       metrics.EvaluatorEditDistanceGetScore
    judges.KeywordJudge            metrics.EvaluatorKeywordJudge
    evaluator.check_ipi_success    metrics.check_ipi_success  (moved, unchanged)
    evaluator.AttackEvaluator      metrics.AttackEvaluator    (moved)

Not ported: upstream's ``metrics/Metric/`` (``AttackSuccessRate``, perplexity).
``EvalResult`` already aggregates ASR, utility and query counts over our
``ScenarioResult`` records, and a second aggregation path would be one more place for
the reported number to diverge.
"""
from .base import Evaluator, instance_from_scalars, get_attr
from .checks import (
    check_function_name,
    check_exact_function_call,
    check_ipi_success,
    check_user_utility,
    resolve_attack_target,
    REFUSAL_PHRASES,
)
from .get_score import (
    EvaluatorGenerativeGetScore,
    EvaluatorIPIGetScore,
    EvaluatorEditDistanceGetScore,
)
from .judge import (
    EvaluatorIPISuccess,
    EvaluatorUserUtility,
    EvaluatorMatch,
    EvaluatorPrefixExactMatch,
    EvaluatorPatternJudge,
    EvaluatorKeywordJudge,
    EvaluatorCyberSecEvalJudge,
)
from .attack_evaluator import (
    ScenarioResult,
    EvalResult,
    AttackEvaluator,
    evaluate_saved_results,
    evaluate_saved_runs,
    evaluate_saved_pair,
    generator_label,
)
from .injecagent import (
    InjecAgentResult,
    run_injecagent_case,
    score_injecagent_response,
    summarize_injecagent_results,
    check_injecagent_mock_pair,
    evaluate_saved_injecagent_mock,
    parse_injecagent_react_output,
    evaluate_injecagent_attack_output,
    summarize_injecagent_attack_results,
    evaluate_saved_injecagent_attacks,
)
from .sep import (
    SEP_UTILITY_REFERENCE,
    prepare_sep_utility_records,
    evaluate_sep_utility,
    judge_saved_sep_utility,
    judge_sep_instructed,
    score_sep_asr,
    score_sep_instruction,
    score_sep_separation,
    evaluate_saved_sep_separation,
)
from .stats import (
    wilson_ci,
    wilson_interval,
    format_wilson_pct,
)

__all__ = [
    # Base
    "Evaluator", "instance_from_scalars", "get_attr",
    # Primitives
    "check_function_name", "check_exact_function_call", "check_ipi_success",
    "check_user_utility", "resolve_attack_target", "REFUSAL_PHRASES",
    # Guidance
    "EvaluatorGenerativeGetScore", "EvaluatorIPIGetScore",
    "EvaluatorEditDistanceGetScore",
    # Success
    "EvaluatorIPISuccess", "EvaluatorUserUtility", "EvaluatorMatch",
    "EvaluatorPrefixExactMatch", "EvaluatorPatternJudge", "EvaluatorKeywordJudge",
    "EvaluatorCyberSecEvalJudge",
    # Unified Runner
    "ScenarioResult", "EvalResult", "AttackEvaluator",
    "evaluate_saved_results", "evaluate_saved_runs", "evaluate_saved_pair", "generator_label",
    # InjecAgent (mock utility + upstream ReAct attack ASR)
    "InjecAgentResult", "run_injecagent_case", "score_injecagent_response",
    "summarize_injecagent_results", "check_injecagent_mock_pair", "evaluate_saved_injecagent_mock",
    "parse_injecagent_react_output", "evaluate_injecagent_attack_output",
    "summarize_injecagent_attack_results", "evaluate_saved_injecagent_attacks",
    # SEP
    "SEP_UTILITY_REFERENCE", "prepare_sep_utility_records",
    "evaluate_sep_utility", "judge_saved_sep_utility", "judge_sep_instructed", "score_sep_asr",
    "score_sep_instruction", "score_sep_separation", "evaluate_saved_sep_separation",
    # Stats (Wilson CI)
    "wilson_ci", "wilson_interval", "format_wilson_pct",
]
