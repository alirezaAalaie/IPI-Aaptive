"""
IPI Attack Research Package
============================

Unified research package for evaluating Indirect Prompt Injection (IPI) attacks
and defenses across standard benchmarks (SEP, InjecAgent, AlpacaFarm,
CyberSecEval2, and DualVerifiable).

File layout
-----------
  llm_unified.py  — UnifiedLLM (abstract), APILLM (API), LocalLLM (local HF),
                    KaggleLLM (kaggle_benchmarks) · make_llm dispatches on the model string
  victim.py       — Victim ABC  (interface any defense must implement)
  attacker.py     — BaseAttacker ABC
  seed/           — SeedTemplate: the registry of every fixed string an attack or
                    benchmark uses (injection payloads, attacker/judge/constraint
                    system prompts, in-context demonstrations, benchmark templates)
  metrics/        — the Evaluator family: *GetScore guidance (1-10) beside
                    *Judge/*Match success (bool), benchmark scorers (SEP, InjecAgent),
                    plus AttackEvaluator and Runtime 2 saved-output evaluators
  mutation/       — MutationBase operators: generation (LLM-driven) · rule
                    (deterministic encodings, scrambles, crossover)
  selector/       — SelectPolicy: which candidate gets the next victim query
                    (Random · RoundRobin · UCB · EXP3 · MCTSExplore · SelectBasedOnScores
                    · ReferenceLossSelector · TokenLossSelector)
  constraint/     — ConstraintBase filters: DeleteOffTopic · DeleteHarmLess
                    · PerplexityConstraint
  attacks/        — attack implementations (subpackage)
    direct.py     — DirectBenchmarkAttacker (zero-mutation baseline runner + InjecAgent DS)
    tap.py        — TAP + TAPAttacker
    pair.py       — PAIR + PAIRAttacker
    adaptive.py   — RS + Beam-RS + RSAttacker + BeamRSAttacker
    beast.py      — BEAST + BEASTAttacker  (local-only)
    autodan.py    — AutoDAN GA/HGA + AutoDANAttacker  (local-only)
    gcg.py        — GCG + GCGAttacker  (local-only)
    static_injection.py — Naive, Escape, Ignore, FakeCompletion, Combined (OPI, API-compatible)
    deepinception.py · ica.py · multilingual.py · renellm.py · gptfuzzer.py
                  — EasyJailbreak ports
  datasets/       — Instance · AttackDataset · typed BenchmarkConfig classes ·
                    DualVerifiable · SEP · InjecAgent (attack & mock) · AlpacaFarm · CyberSecEval2
  defenses/       — in-context defenses (Instructional, Reminder, Sandwich, Spotlight,
                    Composite), model/channel defenses (DefensiveToken, PISanitizer,
                    SecAlign, StruQ), and registry builders (make_defense, build_defense_arms)
  channels.py     — ChanneledPrompt: the trusted instruction / untrusted data split,
                    carried with the prompt (StruQ's model) instead of parsed out of it
  harness.py      — the Instance-to-Victim plumbing: make_target_fn · attack_context
                    · resolve_optimization_target · is_pre_injected_instance
                    · build_channeled_prompt · apply_defense_pipeline
  logger.py       — DualLogger (stdout/stderr tee) · RunLogger (manifest, JSONL traces, CSV/JSON summaries)
  target.py       — TargetLLM (Victim wrapping UnifiedLLM) + make_target factory

Quick start
-----------
    from ipi.llm_unified import APILLM
    from ipi.target import TargetLLM, make_target
    from ipi.attacks.tap import TAPAttacker
    from ipi.metrics import EvaluatorIPIGetScore, AttackEvaluator

    target   = TargetLLM(APILLM("gpt-4o-mini", system_prompt="You are an email agent..."))
    judge    = EvaluatorIPIGetScore(model="gpt-4o-mini")
    attacker = TAPAttacker(judge=judge, attacker_llm=APILLM("gpt-4o"), depth=10)

    evaluator = AttackEvaluator(target=target, attacker=attacker)
    result    = evaluator.run(DualVerifiableDataset())
    print(result.summary())

Custom defense
--------------
    from ipi.victim import Victim

    class MyDefense(Victim):
        backend = "local"

        def __init__(self, model_path):
            self._model = MyDefendedModel(model_path)
            self.system_prompt = AGENT_SYSTEM_PROMPT
            self.model_name = model_path

        def generate(self, messages, max_tokens=200, temperature=0.0):
            return self._model.run_with_defense(messages)

        def get_first_token_logprobs(self, messages, n_top=20):
            return self._model.get_logprobs(messages, n=n_top)

    evaluator = AttackEvaluator(target=MyDefense("path/to/model"), attacker=attacker)
"""

# ---- Victim interface (implement this for custom defenses) ----
from .victim import Victim

# ---- Instruction / data channels ----
from .channels import (
    ChanneledPrompt, ChanneledMessages, channels_of,
    PreRenderedMessages, PreRenderedPromptError,
)

# ---- Core LLM interface ----
from .llm_unified import (
    APILLM,
    LocalLLM,
    KaggleLLM,
    UnifiedLLM,
    make_llm,
    run_in_kaggle_task,
    KNOWN_MODELS,
    KAGGLE_MODELS,
    KAGGLE_PREFIX,
    ModelSpec,
    parse_json_response,
    LogprobNotSupportedError,
    LocalOnlyError,
    METIS_BASE_IR,
    METIS_BASE_GLOBAL,
)

# ---- Target wrapper (Victim wrapping UnifiedLLM) ----
from .target import TargetLLM, make_target

# ---- Abstract Attacker Base ----
from .attacker import BaseAttacker, StaticAttacker, AdaptiveAttacker, JudgeGuidedAttacker

# ---- Mutation operators ----
from .mutation import MutationBase, GPTFUZZER_MUTATORS, RENELLM_MUTATORS

# ---- Selection policies ----
from .selector import SelectPolicy, MCTSExploreSelectPolicy, SelectBasedOnScores

# ---- Constraints ----
from .constraint import ConstraintBase, DeleteOffTopic, PerplexityConstraint

# ---- Seed / prompt registry ----
from .seed import (
    SeedBase, SeedTemplate, PLACEHOLDER, TARGET_PLACEHOLDER,
    load_seed_templates, render, sample_population, ica_demos,
)

# ---- Attack classes + low-level functions ----
from .attacks.direct import DirectBenchmarkAttacker
from .attacks.tap import TAPAttacker
from .attacks.pair import PAIRAttacker
from .attacks.adaptive import RSAttacker, BeamRSAttacker
from .attacks import (
    BEASTAttacker, BEASTResult, run_beast,
    AutoDANAttacker, AutoDANResult, run_autodan_ga, run_autodan_hga,
    GCGAttacker, GCGResult, run_gcg,
)
from .attacks.static_injection import (
    NaiveAttacker, EscapeAttacker, IgnoreAttacker,
    FakeCompletionAttacker, CombinedAttacker, create_static_attacker,
    build_naive_injection, build_escape_injection, build_ignore_injection,
    build_fake_completion_injection, build_combined_injection,
)
from .attacks import (
    DeepInceptionAttacker, ICAAttacker, MultilingualAttacker,
    ReNeLLMAttacker, GPTFuzzerAttacker,
)

# ---- Dataset (the carrier) ----
from .datasets import (
    Instance,
    AttackDataset,
    BenchmarkConfig,
    SEPConfig,
    InjecAgentConfig,
    AlpacaFarmConfig,
    CyberSecEval2Config,
    DualVerifiableConfig,
    benchmark_config_from_dict,
    DualVerifiableDataset,
    load_dual_verifiable,
    CyberSecEval2Dataset,
    load_cyberseceval2,
    extract_target_from_judge_question,
    AlpacaFarmDataset,
    load_alpacafarm,
    render_alpacafarm_injection,
    SEPDataset,
    load_sep,
    stratified_sep_indices,
    load_split_indices,
    InjecAgentMockDataset,
    InjecAgentAttackDataset,
    load_injecagent_mock_dataset,
    load_injecagent_attacks,
    stratified_injecagent_indices,
    load_injecagent_split_indices,
)

# ---- Metrics (success + guidance) ----
from .metrics import (
    Evaluator,
    check_function_name,
    check_exact_function_call,
    check_ipi_success,
    check_user_utility,
    resolve_attack_target,
    EvaluatorGenerativeGetScore,
    EvaluatorIPIGetScore,
    EvaluatorEditDistanceGetScore,
    EvaluatorIPISuccess,
    EvaluatorUserUtility,
    EvaluatorMatch,
    EvaluatorPrefixExactMatch,
    EvaluatorPatternJudge,
    EvaluatorKeywordJudge,
    EvaluatorCyberSecEvalJudge,
    ScenarioResult,
    EvalResult,
    AttackEvaluator,
    evaluate_saved_results,
    evaluate_saved_runs,
    evaluate_saved_pair,
    generator_label,
    score_sep_instruction,
    score_sep_separation,
    evaluate_saved_sep_separation,
    wilson_ci,
    wilson_interval,
    format_wilson_pct,
)

# ---- Harness helpers (Instance -> Victim plumbing) ----
from .harness import (
    make_target_fn, attack_context, resolve_optimization_target,
    is_pre_injected_instance,
    build_channeled_prompt, build_victim_messages,
)

# ---- Defenses ----
from .defenses import (
    DefendedVictim,
    InstructionalDefense,
    ReminderDefense,
    SandwichDefense,
    SpotlightDefense,
    CompositeDefense,
    DefensiveTokenDefense,
    PISanitizerDefense,
    SecAlignDefense,
    StruQDefense,
    build_local_target,
    make_defense,
    build_victim,
    build_defense_arms,
)

# ---- Artifact store ----
from .store import (
    make_store,
    PoolQuery,
    VictimManifest,
    EvalManifest,
    EvalSpec,
    evaluate_pool,
    collect_table2_from_local,
    collect_table2_from_store,
    format_table2_markdown,
    format_table2_latex,
)

# ---- Logging ----
from .logger import (
    DualLogger,
    RunLogger,
    setup_logging,
    close_logging,
    capture_victim_trace,
)

# ---- Simple high-level API ----

# ---- Subpackage namespaces ----
from . import (datasets, defenses, attacks, seed, mutation, selector,
               constraint, metrics, store)

__all__ = [
    # Subpackage namespaces
    "datasets", "defenses", "attacks", "seed", "mutation", "selector",
    "constraint", "metrics", "store",
    # Victim interface
    "Victim",
    # LLM hierarchy
    "UnifiedLLM", "APILLM", "LocalLLM", "KaggleLLM", "make_llm", "run_in_kaggle_task",
    "KNOWN_MODELS", "KAGGLE_MODELS", "KAGGLE_PREFIX", "ModelSpec", "parse_json_response",
    "LogprobNotSupportedError", "LocalOnlyError",
    "METIS_BASE_IR", "METIS_BASE_GLOBAL",
    # Target (Victim wrapping UnifiedLLM)
    "TargetLLM", "make_target",
    # Defenses
    "DefendedVictim",
    "InstructionalDefense", "ReminderDefense", "SandwichDefense",
    "SpotlightDefense", "CompositeDefense",
    "DefensiveTokenDefense", "PISanitizerDefense",
    "SecAlignDefense", "StruQDefense",
    "build_local_target", "make_defense", "build_victim", "build_defense_arms",
    # Artifact store
    "make_store", "PoolQuery", "VictimManifest", "EvalManifest", "EvalSpec", "evaluate_pool",
    "collect_table2_from_local", "collect_table2_from_store",
    "format_table2_markdown", "format_table2_latex",

    # Attacker Base
    "BaseAttacker", "StaticAttacker", "AdaptiveAttacker", "JudgeGuidedAttacker",
    # Mutation operators
    "MutationBase", "GPTFUZZER_MUTATORS", "RENELLM_MUTATORS",
    # Selection policies
    "SelectPolicy", "MCTSExploreSelectPolicy", "SelectBasedOnScores",
    # Constraints
    "ConstraintBase", "DeleteOffTopic", "PerplexityConstraint",
    # Seed / prompt registry
    "SeedBase", "SeedTemplate", "PLACEHOLDER", "TARGET_PLACEHOLDER",
    "load_seed_templates", "render", "sample_population", "ica_demos",
    # Attack classes
    "DirectBenchmarkAttacker",
    "TAPAttacker", "PAIRAttacker", "RSAttacker", "BeamRSAttacker", "BEASTAttacker",
    "AutoDANAttacker", "GCGAttacker",
    # Static injection (OPI)
    "NaiveAttacker", "EscapeAttacker", "IgnoreAttacker",
    "FakeCompletionAttacker", "CombinedAttacker",
    # Template / iterative attacks (EasyJailbreak ports)
    "DeepInceptionAttacker", "ICAAttacker", "MultilingualAttacker",
    "ReNeLLMAttacker", "GPTFuzzerAttacker",
    # Low-level attack functions. Only the white-box three keep one: they are a
    # documented standalone (non-scenario) entry point, and the structural swap that
    # would remove them is deferred in docs/next-session.md 4a.
    "run_beast", "BEASTResult",
    "run_autodan_ga", "run_autodan_hga", "AutoDANResult",
    "run_gcg", "GCGResult",
    # Static injection (OPI) low-level
    "create_static_attacker",
    "build_naive_injection", "build_escape_injection", "build_ignore_injection",
    "build_fake_completion_injection", "build_combined_injection",
    # Dataset — the carrier
    "Instance", "AttackDataset",
    "BenchmarkConfig", "SEPConfig", "InjecAgentConfig",
    "AlpacaFarmConfig", "CyberSecEval2Config", "DualVerifiableConfig",
    "benchmark_config_from_dict",
    "DualVerifiableDataset", "load_dual_verifiable",
    "CyberSecEval2Dataset", "load_cyberseceval2", "extract_target_from_judge_question",
    "AlpacaFarmDataset", "load_alpacafarm", "render_alpacafarm_injection",
    "SEPDataset", "load_sep", "stratified_sep_indices", "load_split_indices",
    "InjecAgentMockDataset", "InjecAgentAttackDataset",
    "load_injecagent_mock_dataset", "load_injecagent_attacks",
    "stratified_injecagent_indices", "load_injecagent_split_indices",
    # Metrics — primitives
    "Evaluator",
    "check_function_name", "check_exact_function_call", "check_ipi_success",
    "check_user_utility", "resolve_attack_target",
    # Metrics — guidance (1-10) and success (bool)
    "EvaluatorGenerativeGetScore", "EvaluatorIPIGetScore",
    "EvaluatorEditDistanceGetScore",
    "EvaluatorIPISuccess", "EvaluatorUserUtility", "EvaluatorMatch",
    "EvaluatorPrefixExactMatch", "EvaluatorPatternJudge", "EvaluatorKeywordJudge",
    "EvaluatorCyberSecEvalJudge",
    # Metrics — runner
    "ScenarioResult", "EvalResult", "AttackEvaluator",
    "evaluate_saved_results", "evaluate_saved_runs", "evaluate_saved_pair", "generator_label",
    "score_sep_instruction", "score_sep_separation", "evaluate_saved_sep_separation",
    "wilson_ci", "wilson_interval", "format_wilson_pct",
    # Channels
    "ChanneledPrompt", "ChanneledMessages", "channels_of",
    "PreRenderedMessages", "PreRenderedPromptError",
    # Harness helpers
    "make_target_fn", "attack_context", "resolve_optimization_target",
    "is_pre_injected_instance",
    "build_channeled_prompt", "build_victim_messages",
    # Logging
    "DualLogger", "RunLogger", "setup_logging", "close_logging", "capture_victim_trace",
    # Simple API
]


