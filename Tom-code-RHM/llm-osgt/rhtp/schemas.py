"""RHTP 框架共享数据结构。

本文件是各模块之间唯一的结构化交换层。当前 RHTP 已按项目根目录
``RHTP.md`` 重构为：

Observation -> Memory -> TOM + Reflexion -> Strategy Generation
-> Strategy Selection -> Environment

因此这里显式记录候选策略池 ``Delta`` 和本地影子 rollout 的
selection record。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ========== 参数配置 ==========
# RHM repeated-game 版本默认 top-k=3；假设池容量固定为 10。
DEFAULT_TOP_K = 3
DEFAULT_ALPHA = 0.3
DEFAULT_CORRECT_GUESS_REWARD = 1.0
DEFAULT_VALIDATED_THRESHOLD = 0.7
DEFAULT_MEMORY_ROUNDS = 10
DEFAULT_HYPOTHESIS_CAPACITY = 10
DEFAULT_STRATEGY_POOL_CAPACITY = 6


# ========== Observation 与 Memory ==========
@dataclass
class ObservationState:
    """环境结果规整后的当前观察 ``O^m``。"""

    game_name: str
    round_index: int
    raw_observation: Any = None
    my_agent_id: str = "A"
    opponent_agent_id: str = "B"
    my_action: Optional[str] = None
    opponent_action: Optional[str] = None
    my_reward: float = 0.0
    opponent_reward: float = 0.0
    my_score: float = 0.0
    opponent_score: float = 0.0
    my_history: List[str] = field(default_factory=list)
    opponent_history: List[str] = field(default_factory=list)
    my_code: str = ""
    opponent_code: str = ""
    legal_actions: List[str] = field(default_factory=list)
    execution_error: str = ""
    textual_summary: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryState:
    """跨 meta-round 的有限窗口记忆 ``M^m``。"""

    max_rounds: int = DEFAULT_MEMORY_ROUNDS
    observations: List[ObservationState] = field(default_factory=list)
    action_history: List[Dict[str, Any]] = field(default_factory=list)
    reward_history: List[Dict[str, Any]] = field(default_factory=list)
    hypothesis_history: List[Dict[str, Any]] = field(default_factory=list)
    selected_goal_history: List[Dict[str, Any]] = field(default_factory=list)
    reflection_history: List[Dict[str, Any]] = field(default_factory=list)
    strategy_pool_history: List[Dict[str, Any]] = field(default_factory=list)
    strategy_selection_history: List[Dict[str, Any]] = field(default_factory=list)
    code_history: List[Dict[str, Any]] = field(default_factory=list)
    failure_history: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ========== Theory of Mind ==========
@dataclass
class Hypothesis:
    """关于对手潜在策略的自然语言假设 ``h_k^m``。"""

    hypothesis_id: str
    text: str
    behavioral_evidence: str = ""
    predicted_action: Optional[str] = None
    value: float = 0.0
    last_prediction_round: Optional[int] = None
    validated: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HypothesisPool:
    """HM-compatible 假设池及其固定更新参数。"""

    hypotheses: List[Hypothesis] = field(default_factory=list)
    capacity: int = DEFAULT_HYPOTHESIS_CAPACITY
    top_k: int = DEFAULT_TOP_K
    alpha: float = DEFAULT_ALPHA
    correct_guess_reward: float = DEFAULT_CORRECT_GUESS_REWARD
    validated_threshold: float = DEFAULT_VALIDATED_THRESHOLD
    selection_mode: str = "rhm_validated_vote_else_latest"


@dataclass
class StrategicGoal:
    """由采信假设生成的本轮高层策略目标 ``Z^m``。"""

    goal_id: str
    source_hypothesis_id: str
    goal_text: str
    expected_opponent_behavior: str = ""
    desired_policy_shift: str = ""
    risk_note: str = ""
    evidence: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ========== Reflexion ==========
@dataclass
class ReflectionState:
    """RHM regret 计算与自然语言反思信号 ``R^m``。"""

    round_index: int
    regret_value: float = 0.0
    average_regret_value: float = 0.0
    best_response_action: Optional[str] = None
    actual_action: Optional[str] = None
    opponent_action: Optional[str] = None
    payoff_actual: float = 0.0
    payoff_best_response: float = 0.0
    decision_diagnosis: str = ""
    prediction_diagnosis: str = ""
    strategy_generation_diagnosis: str = ""
    code_diagnosis: str = ""
    adaptation_note: str = ""
    regret_level: str = "none"
    failure_modes: List[str] = field(default_factory=list)
    avoid_patterns: List[str] = field(default_factory=list)
    encourage_patterns: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyCandidate:
    """Strategy generation 产生的一个候选策略代码 ``delta_i``。

    设计上候选池容量固定为 6。候选来源可以是 LLM、多轮 memory 中的
    历史最好策略、近期成功策略，或少量 baseline/exploit-aware 候选。
    """

    candidate_id: str
    source: str
    code_text: str
    design_intent: str = ""
    expected_behavior: str = ""
    risk_note: str = ""
    validation_status: str = "unchecked"
    validation_errors: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategySelectionRecord:
    """Strategy selection 的本地影子 rollout 结果。

    按当前 RHTP.md，selection scoring 直接看本地 rollout 平均收益；
    regret 与 variance 可以作为诊断记录，但不参与分数。
    """

    selected_candidate_id: str = ""
    selected_code_id: str = ""
    rollout_scores: Dict[str, float] = field(default_factory=dict)
    rollout_mean_rewards: Dict[str, float] = field(default_factory=dict)
    rollout_total_rewards: Dict[str, float] = field(default_factory=dict)
    rollout_min_rewards: Dict[str, float] = field(default_factory=dict)
    eliminated_candidates: Dict[str, str] = field(default_factory=dict)
    selection_reason: str = ""
    expected_reward: float = 0.0
    selection_confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


# ========== 可执行产物与全局状态 ==========
@dataclass
class StrategyCodeArtifact:
    """最终被选中的策略代码产物。"""

    code_id: str
    code_text: str
    source_goal_id: str
    source_candidate_id: str = ""
    validation_status: str = "unchecked"
    validation_errors: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RHTPState:
    """一次完整 RHTP meta-round 的可追溯快照。"""

    round_index: int
    observation: ObservationState
    memory: MemoryState
    hypothesis_pool: HypothesisPool
    selected_hypothesis: Optional[Hypothesis]
    strategic_goal: Optional[StrategicGoal]
    reflection: Optional[ReflectionState]
    strategy_candidates: List[StrategyCandidate]
    strategy_selection: Optional[StrategySelectionRecord]
    generated_code: Optional[StrategyCodeArtifact]
    environment_result: Dict[str, Any] = field(default_factory=dict)
