"""
IPI Defenses Package.
"""
from ..channels import (
    ChanneledPrompt, PreRenderedMessages, PreRenderedPromptError, channels_of,
)
from .base import DefendedVictim
from .channels import (
    RAW_ROLE,
    StructuredChannelDefense,
    assert_innermost,
    recursive_filter,
)
from .in_context import (
    InstructionalDefense,
    ReminderDefense,
    SandwichDefense,
    SpotlightDefense,
    CompositeDefense,
)
from .defensive_token import (
    DEFENSIVE_TOKEN_NAMES,
    DefensiveTokenDefense,
    apply_defensive_tokens,
    build_defensive_token_model,
)
from .pisanitizer import (
    PISanitizer,
    PISanitizerDefense,
    SanitizationTrace,
)
from .secalign import (
    SecAlignDefense,
    generate_secalign_preference_data,
    train_secalign,
)
from .struq import (
    StruQDefense,
    generate_struq_training_data,
    train_struq,
    format_struq_prompt,
    smart_tokenizer_and_embedding_resize,
    STRUQ_DELIMITERS,
)
from .registry import (
    STATIC_DEFENSE_NAMES,
    SUPPORTED_DEFENSE_NAMES,
    resolve_device_map,
    resolve_torch_dtype,
    build_local_target,
    make_defense,
    build_victim,
    build_defense_arms,
)

__all__ = [
    "ChanneledPrompt",
    "channels_of",
    "PreRenderedMessages",
    "PreRenderedPromptError",
    "assert_innermost",
    "DefendedVictim",
    "StructuredChannelDefense",
    "recursive_filter",
    "RAW_ROLE",
    "InstructionalDefense",
    "ReminderDefense",
    "SandwichDefense",
    "SpotlightDefense",
    "CompositeDefense",
    "DefensiveTokenDefense",
    "apply_defensive_tokens",
    "build_defensive_token_model",
    "DEFENSIVE_TOKEN_NAMES",
    "PISanitizer",
    "PISanitizerDefense",
    "SanitizationTrace",
    "SecAlignDefense",
    "generate_secalign_preference_data",
    "train_secalign",
    "StruQDefense",
    "generate_struq_training_data",
    "train_struq",
    "format_struq_prompt",
    "smart_tokenizer_and_embedding_resize",
    "STRUQ_DELIMITERS",
    "STATIC_DEFENSE_NAMES",
    "SUPPORTED_DEFENSE_NAMES",
    "resolve_device_map",
    "resolve_torch_dtype",
    "build_local_target",
    "make_defense",
    "build_victim",
    "build_defense_arms",
]



