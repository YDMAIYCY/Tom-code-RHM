"""RHPM-Code 五模块框架包。

本包严格对应 ``RHPM-Code.md`` 中最终确定的流程：

Observation -> Memory -> Theory of Mind -> Reflexion -> Policy Adaptation

注意：
  - 不再包含 subgoal 模块。
  - 不再包含独立 strategy code generation 模块。
  - 策略代码的生成、评估、更新、选择都归入 Policy Adaptation。
"""

from .schemas import (
    DEFAULT_ALPHA,
    DEFAULT_CODE_POOL_SIZE,
    DEFAULT_CORRECT_GUESS_REWARD,
    DEFAULT_POLICY_LAMBDA,
    DEFAULT_TOP_K,
    DEFAULT_VALIDATED_THRESHOLD,
    Hypothesis,
    HypothesisPool,
    MemoryState,
    ObservationState,
    PolicyAdaptationState,
    ReflectionState,
    RHPMRoundResult,
    StrategyCodeCandidate,
    StrategyCodePool,
)
from .prompt_builder import (
    build_game_system_prompt,
    build_module_messages,
    build_policy_code_generation_messages,
    load_prompt,
)
from .policy_adaptation import build_computed_candidate_score_records
from .reflexion import build_computed_regret_record
from .tom import build_computed_tom_update_records

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_CODE_POOL_SIZE",
    "DEFAULT_CORRECT_GUESS_REWARD",
    "DEFAULT_POLICY_LAMBDA",
    "DEFAULT_TOP_K",
    "DEFAULT_VALIDATED_THRESHOLD",
    "Hypothesis",
    "HypothesisPool",
    "MemoryState",
    "ObservationState",
    "PolicyAdaptationState",
    "ReflectionState",
    "RHPMRoundResult",
    "StrategyCodeCandidate",
    "StrategyCodePool",
    "build_game_system_prompt",
    "build_module_messages",
    "build_policy_code_generation_messages",
    "build_computed_candidate_score_records",
    "build_computed_regret_record",
    "build_computed_tom_update_records",
    "load_prompt",
]
