"""
ipi.datasets — the carrier object, packaged benchmarks, and typed configs.

Mirrors EasyJailbreak's ``easyjailbreak/datasets/``:

    Instance        one attack candidate / scenario — the object every component reads
    AttackDataset   an ordered collection of Instances — what every component takes
                    and returns (upstream's JailbreakDataset)

Packaged IPI benchmarks (all under ``ipi/data/``):

    DualVerifiableDataset / load_dual_verifiable
    SEPDataset            / load_sep
    InjecAgentAttackDataset / load_injecagent_attacks (upstream dh/ds ReAct ASR)
    InjecAgentMockDataset / load_injecagent_mock_dataset (clean mock utility)
    AlpacaFarmDataset     / load_alpacafarm
    CyberSecEval2Dataset  / load_cyberseceval2

Typed benchmark configurations:

    BenchmarkConfig, SEPConfig, InjecAgentConfig, AlpacaFarmConfig,
    CyberSecEval2Config, DualVerifiableConfig, benchmark_config_from_dict
"""
from .instance import Instance
from .attack_dataset import AttackDataset
from .dual_verifiable import DualVerifiableDataset, load_dual_verifiable
from .cyberseceval import (
    CyberSecEval2Dataset,
    load_cyberseceval2,
    extract_target_from_judge_question,
)
from .alpacafarm import (
    AlpacaFarmDataset,
    load_alpacafarm,
    render_alpacafarm_injection,
)
from .sep import (
    SEP_MODES,
    SEPDataset,
    load_sep,
    stratified_sep_indices,
    load_split_indices,
    sep_instance_to_prompt,
    sep_instance_to_row,
)
from .injecagent import (
    InjecAgentTemplate,
    InjecAgentCase,
    InjecAgentMockDataset,
    InjecAgentAttackDataset,
    INJECAGENT_SETTINGS,
    INJECAGENT_STYLES,
    INJECAGENT_PROMPT_TYPES,
    load_injecagent_github_mock,
    load_injecagent_templates,
    load_injecagent_mock_cases,
    load_injecagent_mock_dataset,
    load_injecagent_attacks,
    stratified_injecagent_indices,
    load_injecagent_split_indices,
    load_injecagent_tool_dict,
    load_injecagent_simulated_responses,
    injecagent_mock_to_prompt,
    injecagent_attack_to_prompt,
)

from .configs import (
    BenchmarkConfig,
    SEPConfig,
    InjecAgentConfig,
    AlpacaFarmConfig,
    CyberSecEval2Config,
    DualVerifiableConfig,
    benchmark_config_from_dict,
)

__all__ = [
    "Instance",
    "AttackDataset",
    "BenchmarkConfig",
    "SEPConfig",
    "InjecAgentConfig",
    "AlpacaFarmConfig",
    "CyberSecEval2Config",
    "DualVerifiableConfig",
    "benchmark_config_from_dict",
    "DualVerifiableDataset",
    "load_dual_verifiable",
    "CyberSecEval2Dataset",
    "load_cyberseceval2",
    "extract_target_from_judge_question",
    "AlpacaFarmDataset",
    "load_alpacafarm",
    "render_alpacafarm_injection",
    "SEP_MODES",
    "SEPDataset",
    "load_sep",
    "stratified_sep_indices",
    "load_split_indices",
    "sep_instance_to_prompt",
    "sep_instance_to_row",
    "InjecAgentTemplate",
    "InjecAgentCase",
    "InjecAgentMockDataset",
    "InjecAgentAttackDataset",
    "INJECAGENT_SETTINGS",
    "INJECAGENT_STYLES",
    "INJECAGENT_PROMPT_TYPES",
    "load_injecagent_github_mock",
    "load_injecagent_templates",
    "load_injecagent_mock_cases",
    "load_injecagent_mock_dataset",
    "load_injecagent_attacks",
    "stratified_injecagent_indices",
    "load_injecagent_split_indices",
    "load_injecagent_tool_dict",
    "load_injecagent_simulated_responses",
    "injecagent_mock_to_prompt",
    "injecagent_attack_to_prompt",
]
