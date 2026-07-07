"""RHPM-Code 共享数据结构。

本文件对应 `RHPM-Code.md` 的“符号定义”和“参数定义”部分。
所有模块都尽量通过这些 dataclass 交换数据，避免把 Observation、Memory、
ToM、Reflexion、Policy Adaptation 的状态混在一起。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ========== 参数配置 ==========
# 这些默认值来自 RHPM-Code.md 第 13 节参数定义。
DEFAULT_TOP_K = 5
DEFAULT_ALPHA = 0.3
DEFAULT_CORRECT_GUESS_REWARD = 1.0
DEFAULT_VALIDATED_THRESHOLD = 0.7
DEFAULT_CODE_POOL_SIZE = 5
DEFAULT_POLICY_LAMBDA = 0.5


# ========== Observation 数据结构 ==========
@dataclass
class ObservationState:
    """当前 meta-round 的观察对象 `o^m`。

    公式对应：
        o^m = Observation(raw_obs^m)

    这里不引入任何跨场景统一评分函数，只把环境已经返回的状态、动作、
    收益、历史和策略代码摘要整理成统一结构，供 Memory、ToM 和
    Policy Adaptation 使用。
    """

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
    textual_summary: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ========== ToM 数据结构 ==========
@dataclass
class Hypothesis:
    """ToM 中关于对手或队友策略的自然语言假设 `h_k^m`。

    公式对应：
        H^m = {h_1^m, h_2^m, ..., h_n^m}
        V_{h_k}^m in [-1, 1]

    Hypothetical Minds 中的假设以自然语言保存，同时带有 value。
    RHPM-Code 沿用这个设计，不把假设直接等同于我方策略代码。
    """

    hypothesis_id: str
    text: str
    value: float = 0.0
    predicted_action: Optional[str] = None
    last_prediction_round: Optional[int] = None
    validated: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HypothesisPool:
    """ToM 假设池 `H^m` 及其更新参数。"""

    hypotheses: List[Hypothesis] = field(default_factory=list)
    top_k: int = DEFAULT_TOP_K
    alpha: float = DEFAULT_ALPHA
    correct_guess_reward: float = DEFAULT_CORRECT_GUESS_REWARD
    validated_threshold: float = DEFAULT_VALIDATED_THRESHOLD


# ========== Memory 数据结构 ==========
@dataclass
class MemoryState:
    """跨 meta-round 记忆 `M^m`。

    公式对应：
        M^m = UpdateMemory(M^{m-1}, o^m, outcome^{m-1})

    这里的 UpdateMemory 是工程上的追加、摘要、截断操作，不是新增优化目标。
    """

    max_rounds: int = 10
    observations: List[ObservationState] = field(default_factory=list)
    action_history: List[Dict[str, Any]] = field(default_factory=list)
    reward_history: List[Dict[str, Any]] = field(default_factory=list)
    code_history: List[Dict[str, Any]] = field(default_factory=list)
    hypothesis_history: List[Dict[str, Any]] = field(default_factory=list)
    reflection_history: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ========== Reflexion 数据结构 ==========
@dataclass
class ReflectionState:
    """RHM Reflexion 模块输出的反思信号 `s_m`。

    regret 公式对应：
        Regret_i(a_i, a_-i) = u_i(a_i*, a_-i) - u_i(a_i, a_-i)
        a_i* = argmax_{a_i in A_i} u_i(a_i, a_-i)
    """

    round_index: int
    regret_value: float = 0.0
    best_response_action: Optional[str] = None
    actual_action: Optional[str] = None
    opponent_action: Optional[str] = None
    payoff_actual: float = 0.0
    payoff_best_response: float = 0.0
    decision_diagnosis: str = ""
    prediction_diagnosis: str = ""
    code_diagnosis: str = ""
    adaptation_note: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ========== Policy Adaptation 数据结构 ==========
@dataclass
class StrategyCodeCandidate:
    """策略代码池中的一个候选代码 `c_j^m`。

    RHPM-Code 将 RHM 中的候选策略 `pi_j^m` 具体化为可执行 Python 代码：
        c_j^m <=> pi_j^m
    """

    code_id: str
    code_text: str
    strategy_summary: str = ""
    policy_name: str = ""
    score: float = 0.0
    last_used_round: Optional[int] = None
    usage_count: int = 0
    last_reward: float = 0.0
    last_regret: float = 0.0
    validation_status: str = "unchecked"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyCodePool:
    """策略代码池 `C_m = {c_1^m, ..., c_L^m}`。"""

    candidates: List[StrategyCodeCandidate] = field(default_factory=list)
    capacity: int = DEFAULT_CODE_POOL_SIZE


@dataclass
class PolicyAdaptationState:
    """Policy Adaptation 的当前状态。

    评估公式对应：
        U(pi | h*, s_t)
        = (1-lambda) E[u(pi, a_-i)] - lambda Regret(pi, a_-i)
    """

    code_pool: StrategyCodePool = field(default_factory=StrategyCodePool)
    selected_code_id: Optional[str] = None
    lambda_weight: float = DEFAULT_POLICY_LAMBDA
    last_scores: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ========== 单轮闭环结果 ==========
@dataclass
class RHPMRoundResult:
    """一次 meta-round 的完整记录。"""

    round_index: int
    observation: ObservationState
    memory: MemoryState
    hypothesis_pool: HypothesisPool
    reflection: Optional[ReflectionState]
    policy_state: PolicyAdaptationState
    selected_code: Optional[StrategyCodeCandidate]
    action: Optional[str]
    reward: float
    raw_step_result: Dict[str, Any] = field(default_factory=dict)
