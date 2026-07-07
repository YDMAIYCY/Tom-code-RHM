"""Theory of Mind Module。

本模块对应 `RHPM-Code.md` 第 8 节。它严格保留 Hypothetical Minds 的
假设池思想：生成、维护、top-k 选择、行为预测、验证与价值更新。
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .schemas import (
    DEFAULT_ALPHA,
    DEFAULT_CORRECT_GUESS_REWARD,
    DEFAULT_TOP_K,
    DEFAULT_VALIDATED_THRESHOLD,
    Hypothesis,
    HypothesisPool,
)


# ========== Hypothesis Pool 初始化 ==========
def create_hypothesis_pool(
    top_k: int = DEFAULT_TOP_K,
    alpha: float = DEFAULT_ALPHA,
    correct_guess_reward: float = DEFAULT_CORRECT_GUESS_REWARD,
    validated_threshold: float = DEFAULT_VALIDATED_THRESHOLD,
) -> HypothesisPool:
    """创建 ToM 假设池 `H^0`。"""

    return HypothesisPool(
        top_k=top_k,
        alpha=alpha,
        correct_guess_reward=correct_guess_reward,
        validated_threshold=validated_threshold,
    )


def add_hypothesis(
    pool: HypothesisPool,
    text: str,
    hypothesis_id: Optional[str] = None,
    value: float = 0.0,
) -> Hypothesis:
    """向假设池加入一个自然语言假设 `h_k^m`。"""

    hypothesis = Hypothesis(
        hypothesis_id=hypothesis_id or f"h_{len(pool.hypotheses) + 1}",
        text=text,
        value=value,
    )
    pool.hypotheses.append(hypothesis)
    return hypothesis


# ========== top-k 选择 ==========
def select_top_k_hypotheses(pool: HypothesisPool) -> List[Hypothesis]:
    """选择价值最高的 top-k 假设。

    公式对应：
        H_top^m = TopK_{K_H}(H^m, V_h^m)

    这里的 TopK 只是按 `value` 排序并取前 `K_H` 个假设，不是新的评分函数。
    top-k 只作用于 ToM 假设池，不作用于策略代码池。
    """

    return sorted(pool.hypotheses, key=lambda h: h.value, reverse=True)[: pool.top_k]


def get_best_hypothesis(pool: HypothesisPool) -> Optional[Hypothesis]:
    """返回当前最可靠假设 `h_*^m`。"""

    if not pool.hypotheses:
        return None
    return max(pool.hypotheses, key=lambda h: h.value)


# ========== 行为预测记录 ==========
def update_hypothesis_prediction(
    hypothesis: Hypothesis,
    predicted_action: str,
    round_index: int,
) -> Hypothesis:
    """记录假设对其他智能体下一轮动作的预测。

    公式对应：
        hat{a}_{-i,k}^m = LLM_predict(h_k^m, M^m, o^m)

    真正的 LLM_predict 由提示词模块完成；本函数只保存预测结果，等待
    环境返回真实动作后再验证。
    """

    hypothesis.predicted_action = predicted_action
    hypothesis.last_prediction_round = round_index
    return hypothesis


# ========== 假设验证与价值更新 ==========
def evaluate_hypothesis_prediction(
    hypothesis: Hypothesis,
    actual_action: str,
    alpha: float = DEFAULT_ALPHA,
    correct_guess_reward: float = DEFAULT_CORRECT_GUESS_REWARD,
    validated_threshold: float = DEFAULT_VALIDATED_THRESHOLD,
) -> Dict[str, float]:
    """根据真实动作验证一个假设，并更新假设价值。

    预测奖励公式：
        r_k^m = +1, if hat{a}_{-i,k}^m = a_{-i}^m
              = -1, if hat{a}_{-i,k}^m != a_{-i}^m

    假设价值更新公式：
        V_{h_k}^{m+1}
        = V_{h_k}^m + alpha * (r_k^m - V_{h_k}^m)

    validated hypothesis 条件：
        V_{h_k}^m >= V_thr
    """

    previous_value = hypothesis.value
    is_correct = hypothesis.predicted_action == actual_action
    reward = correct_guess_reward if is_correct else -correct_guess_reward
    hypothesis.value = hypothesis.value + alpha * (reward - hypothesis.value)
    hypothesis.validated = hypothesis.value >= validated_threshold
    return {
        "previous_value": previous_value,
        "reward": reward,
        "new_value": hypothesis.value,
        "is_correct": 1.0 if is_correct else 0.0,
    }


def evaluate_top_k_predictions(
    pool: HypothesisPool,
    actual_action: str,
) -> Dict[str, Dict[str, float]]:
    """验证 top-k 假设在上一轮留下的预测。"""

    updates: Dict[str, Dict[str, float]] = {}
    for hypothesis in select_top_k_hypotheses(pool):
        if hypothesis.predicted_action is None:
            continue
        updates[hypothesis.hypothesis_id] = evaluate_hypothesis_prediction(
            hypothesis,
            actual_action,
            alpha=pool.alpha,
            correct_guess_reward=pool.correct_guess_reward,
            validated_threshold=pool.validated_threshold,
        )
    return updates


def build_computed_tom_update_records(
    pool: HypothesisPool,
    updates: Dict[str, Dict[str, float]],
) -> List[Dict[str, object]]:
    """整理可传给 LLM 的 ToM 已计算更新记录。

    与 Hypothetical-Minds 对齐：
        - LLM 生成假设并预测行为；
        - 程序比较预测与真实动作；
        - 程序按 Rescorla-Wagner 形式更新假设 value；
        - LLM 只接收这些已计算结果并理解其含义。

    公式：
        r_k^m = +1 if hat{a}_{-i,k}^m = a_{-i}^m else -1
        V_{h_k}^{m+1} = V_{h_k}^m + alpha * (r_k^m - V_{h_k}^m)
    """

    hypothesis_by_id = {hypothesis.hypothesis_id: hypothesis for hypothesis in pool.hypotheses}
    records: List[Dict[str, object]] = []
    for hypothesis_id, update in updates.items():
        hypothesis = hypothesis_by_id.get(hypothesis_id)
        records.append(
            {
                "hypothesis_id": hypothesis_id,
                "hypothesis_text": hypothesis.text if hypothesis else "",
                "predicted_action": hypothesis.predicted_action if hypothesis else None,
                "computed_prediction_reward": update.get("reward"),
                "computed_previous_value": update.get("previous_value"),
                "computed_new_value": update.get("new_value"),
                "computed_is_correct": bool(update.get("is_correct")),
                "computed_validated": hypothesis.validated if hypothesis else False,
                "meaning": (
                    "The program compared the hypothesis prediction with the observed action. "
                    "A higher computed_new_value means this hypothesis has become more reliable "
                    "under the Hypothetical-Minds value update rule."
                ),
            }
        )
    return records


# ========== 无 LLM 时的轻量预测占位 ==========
def mock_predict_from_hypothesis(hypothesis: Hypothesis, legal_actions: List[str]) -> Optional[str]:
    """在还未接入 LLM 时，用假设文本中的动作词做最小预测占位。

    这个函数只是为了阶段 10 的最小闭环验证。正式实验应替换为
    prompts/tom/behavior_predict.md 驱动的大模型调用。
    """

    text = hypothesis.text.upper()
    for action in legal_actions:
        if action.upper() in text:
            return action
    return legal_actions[0] if legal_actions else None
