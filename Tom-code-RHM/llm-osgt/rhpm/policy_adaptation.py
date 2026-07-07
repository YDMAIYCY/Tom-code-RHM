"""Policy Adaptation Module。

本模块对应 `RHPM-Code.md` 第 10 节。它严格承接 RHM 的 Strategy Evaluation
与 Strategy Update，但把 RHM 的候选策略集合 `Pi_m` 具体落为策略代码池
`C_m = {c_1^m, ..., c_L^m}`。
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .schemas import (
    DEFAULT_CODE_POOL_SIZE,
    DEFAULT_POLICY_LAMBDA,
    PolicyAdaptationState,
    ReflectionState,
    StrategyCodeCandidate,
    StrategyCodePool,
)


# ========== Policy Adaptation 初始化 ==========
def create_policy_state(
    capacity: int = DEFAULT_CODE_POOL_SIZE,
    lambda_weight: float = DEFAULT_POLICY_LAMBDA,
) -> PolicyAdaptationState:
    """创建策略代码池状态。"""

    return PolicyAdaptationState(
        code_pool=StrategyCodePool(capacity=capacity),
        lambda_weight=lambda_weight,
    )


# ========== 策略代码池维护 ==========
def add_strategy_code(
    policy_state: PolicyAdaptationState,
    code_text: str,
    strategy_summary: str = "",
    code_id: Optional[str] = None,
    score: float = 0.0,
    policy_name: str = "",
) -> StrategyCodeCandidate:
    """向策略代码池加入候选代码 `c_j^m`。"""

    candidate = StrategyCodeCandidate(
        code_id=code_id or f"code_{len(policy_state.code_pool.candidates) + 1}",
        code_text=code_text,
        strategy_summary=strategy_summary,
        policy_name=policy_name,
        score=score,
    )
    policy_state.code_pool.candidates.append(candidate)
    prune_strategy_code_pool(policy_state)
    return candidate


def prune_strategy_code_pool(policy_state: PolicyAdaptationState) -> None:
    """保持策略代码池容量 `L`。

    公式对应：
        C_m = {c_1^m, ..., c_L^m}

    `L` 是工程容量控制，不是论文新增目标函数。
    """

    candidates = sorted(policy_state.code_pool.candidates, key=lambda c: c.score, reverse=True)
    policy_state.code_pool.candidates = candidates[: policy_state.code_pool.capacity]


# ========== Strategy Evaluation ==========
def evaluate_strategy_candidate(
    candidate: StrategyCodeCandidate,
    expected_payoff: float = 0.0,
    regret: float = 0.0,
    lambda_weight: float = DEFAULT_POLICY_LAMBDA,
) -> float:
    """按 RHM Strategy Evaluation 公式给候选策略代码打分。

    RHM 公式：
        U(pi | h*, s_t)
        = (1-lambda) E_{a_-i ~ p(.|h*)}[u(pi, a_-i)]
          - lambda Regret(pi, a_-i)

    RHPM-Code 中：
        pi_j^m 由 c_j^m 实现，因此 candidate.score 保存
        U(pi_j^m | h_*^m, s_m)。

    注意：
        expected_payoff 与 regret 必须由程序、环境模拟或确定性收益表计算得到。
        LLM 只接收这些已计算数值及其含义，不负责计算数值。
        本函数只实现 RHM 的组合形式，不设计跨场景统一评分函数。
    """

    score = (1.0 - lambda_weight) * expected_payoff - lambda_weight * regret
    candidate.score = score
    candidate.last_regret = regret
    return score


def evaluate_code_pool(
    policy_state: PolicyAdaptationState,
    expected_payoffs: Optional[Dict[str, float]] = None,
    regrets: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """批量评估策略代码池中的候选代码。"""

    expected_payoffs = expected_payoffs or {}
    regrets = regrets or {}
    scores: Dict[str, float] = {}
    for candidate in policy_state.code_pool.candidates:
        score = evaluate_strategy_candidate(
            candidate,
            expected_payoff=expected_payoffs.get(candidate.code_id, candidate.last_reward),
            regret=regrets.get(candidate.code_id, candidate.last_regret),
            lambda_weight=policy_state.lambda_weight,
        )
        scores[candidate.code_id] = score
    policy_state.last_scores = scores
    return scores


def build_computed_candidate_score_records(
    policy_state: PolicyAdaptationState,
) -> List[Dict[str, object]]:
    """整理可传给 LLM 的“已计算候选策略分数”。

    这个函数专门服务于提示词边界：
        - score、last_reward、last_regret 都已经由程序写入；
        - LLM 只接收这些值和字段含义；
        - LLM 不负责重新计算 RHM utility。
    """

    records: List[Dict[str, object]] = []
    ranked_candidates = sorted(
        policy_state.code_pool.candidates,
        key=lambda candidate: candidate.score,
        reverse=True,
    )
    for rank, candidate in enumerate(ranked_candidates, start=1):
        records.append(
            {
                "rank": rank,
                "code_id": candidate.code_id,
                "policy_name": candidate.policy_name,
                "strategy_summary": candidate.strategy_summary,
                "computed_score": candidate.score,
                "computed_last_reward": candidate.last_reward,
                "computed_last_regret": candidate.last_regret,
                "usage_count": candidate.usage_count,
                "last_used_round": candidate.last_used_round,
                "meaning": (
                    "Higher computed_score means the code is preferred by the "
                    "programmatic RHM utility update under the supplied signals."
                ),
            }
        )
    return records


# ========== Strategy Update ==========
def select_strategy_code(policy_state: PolicyAdaptationState) -> Optional[StrategyCodeCandidate]:
    """选择当前评估分数最高的策略代码。

    公式对应：
        pi_*^m = argmax_{pi_j^m in Pi_m} U(pi_j^m | h_*^m, s_m)
        c_i^m = CodeOf(pi_*^m)
    """

    if not policy_state.code_pool.candidates:
        return None
    selected = max(policy_state.code_pool.candidates, key=lambda c: c.score)
    policy_state.selected_code_id = selected.code_id
    return selected


def update_after_round(
    candidate: StrategyCodeCandidate,
    reward: float,
    regret: float,
    round_index: int,
) -> StrategyCodeCandidate:
    """把本轮实际收益和 regret 写回策略代码候选。

    对应 RHM 的 Strategy Update 原则：
      - 当前策略带来稳定收益，则保留；
      - 表现变差，则转向候选策略或生成新策略。

    这里先保存信号，具体是否生成新代码由上层提示词或策略选择逻辑决定。
    """

    candidate.last_reward = reward
    candidate.last_regret = regret
    candidate.last_used_round = round_index
    candidate.usage_count += 1
    candidate.validation_status = "used"
    return candidate


# ========== 无 LLM 时的策略代码占位生成 ==========
def generate_placeholder_strategy_code(game_name: str, preferred_action: Optional[str] = None) -> str:
    """生成最小可运行策略代码，用于阶段 10 闭环验证。

    正式实验中，这个函数应被 prompts/policy_adaptation 下的游戏专属
    策略代码生成提示词替换。
    """

    game = game_name.upper()
    action_by_game = {
        "IPD": preferred_action or "C",
        "IRPS": preferred_action or "R",
        "IBS": preferred_action or "A",
        "COIN": preferred_action or "UP",
    }
    action = action_by_game.get(game, preferred_action or "")

    if game == "COIN":
        return (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            f"    return {action!r}\n"
        )

    return (
        "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
        f"    return {action!r}\n"
    )


def ensure_candidate_or_generate(
    policy_state: PolicyAdaptationState,
    game_name: str,
    legal_actions: Optional[List[str]] = None,
    preferred_action: Optional[str] = None,
) -> StrategyCodeCandidate:
    """若代码池为空，则生成一份占位策略代码并加入代码池。"""

    selected = select_strategy_code(policy_state)
    if selected is not None:
        return selected

    action = preferred_action
    if action is None and legal_actions:
        action = legal_actions[0]
    if action is None:
        action = {
            "IPD": "C",
            "IRPS": "R",
            "IBS": "A",
            "COIN": "UP",
        }.get(game_name.upper(), "")

    code_text = generate_placeholder_strategy_code(game_name, action)
    return add_strategy_code(
        policy_state,
        code_text=code_text,
        strategy_summary=f"{game_name.upper()} placeholder strategy, action={action}",
        code_id=f"{game_name.lower()}_placeholder_1",
        policy_name="placeholder_policy",
    )


def reflection_to_regret_map(
    policy_state: PolicyAdaptationState,
    reflection: Optional[ReflectionState],
) -> Dict[str, float]:
    """把当前反思信号转成代码池候选的 regret 字典。

    当前阶段先把同一个 `s_m.regret_value` 作用到所有候选代码上。
    后续应由程序模拟或环境收益函数为每段候选代码分别估计 regret；
    不应让 LLM 直接计算 regret 数值。
    """

    if reflection is None:
        return {}
    return {candidate.code_id: reflection.regret_value for candidate in policy_state.code_pool.candidates}
