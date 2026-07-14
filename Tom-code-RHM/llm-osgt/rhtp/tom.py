"""Theory of Mind Module。

本模块对应 `RHTP.md` 第 7 节。它严格保留 Hypothetical Minds 的
假设池思想：生成、维护、top-k 选择、行为预测、验证与价值更新。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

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


def prune_hypothesis_pool(pool: HypothesisPool) -> None:
    """按价值保留前 `capacity` 个假设，淘汰低价值旧假设。"""

    pool.hypotheses.sort(key=lambda h: h.value, reverse=True)
    pool.hypotheses[:] = pool.hypotheses[:pool.capacity]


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


def select_hypotheses_for_evaluation(pool: HypothesisPool) -> List[Hypothesis]:
    """按 HM 原实现构造 ``top-k 旧假设 + 最新假设`` 的评估集合。

    最新生成的假设尚未积累 value，若只按 value 取 top-k，它将长期没有
    被环境验证的机会。Hypothetical-Minds 因此先从旧假设中取高价值 top-k，
    再无重复地追加最新假设；这里保留这一探索机制，不做加权采样。
    """

    if not pool.hypotheses:
        return []
    latest = pool.hypotheses[-1]
    old_hypotheses = pool.hypotheses[:-1]
    selected = sorted(old_hypotheses, key=lambda h: h.value, reverse=True)[: pool.top_k]
    if all(item.hypothesis_id != latest.hypothesis_id for item in selected):
        selected.append(latest)
    return selected


def get_best_hypothesis(pool: HypothesisPool) -> Optional[Hypothesis]:
    """返回当前最可靠假设 `h_*^m`。"""

    if not pool.hypotheses:
        return None
    return max(pool.hypotheses, key=lambda h: h.value)


def select_validated_best_hypothesis(pool: HypothesisPool) -> Optional[Hypothesis]:
    """返回代表性 ``h*``，用于日志和策略目标解释。

    注意：RHM repeated-game 版本的最终预测动作不是总由这个单一 h*
    决定。validated 阶段会对 top-k validated hypotheses 投票；没有
    validated hypothesis 时才使用 latest candidate fallback。
    """

    validated = [item for item in pool.hypotheses if item.validated]
    if validated:
        return max(validated, key=lambda item: item.value)
    return pool.hypotheses[-1] if pool.hypotheses else None


def select_rhm_prediction_action(pool: HypothesisPool) -> Dict[str, object]:
    """按 RHM repeated-game 规则聚合 ToM 的最终预测行为。

    - 若存在 validated hypotheses：取 top-k validated hypotheses 投票，
      选择 ``argmax_a n_a``。
    - 若没有任何 hypothesis qualifies：使用 most recent candidate 的预测。

    返回字典而不是裸动作，便于日志记录每个 hypothesis 的预测和票数。
    """

    if not pool.hypotheses:
        return {
            "mode": "empty",
            "predicted_action": None,
            "prediction_votes": {},
            "per_hypothesis_predictions": [],
        }

    validated = [item for item in pool.hypotheses if item.validated or item.value >= pool.validated_threshold]
    if validated:
        voters = sorted(validated, key=lambda item: item.value, reverse=True)[: pool.top_k]
        votes: Dict[str, int] = {}
        weighted_votes: Dict[str, float] = {}
        per_hypothesis = []
        for hypothesis in voters:
            action = hypothesis.predicted_action
            if action is None:
                continue
            votes[action] = votes.get(action, 0) + 1
            weighted_votes[action] = weighted_votes.get(action, 0.0) + hypothesis.value
            per_hypothesis.append({
                "hypothesis_id": hypothesis.hypothesis_id,
                "value": hypothesis.value,
                "predicted_action": action,
                "validated": hypothesis.validated,
            })
        if not votes:
            latest = pool.hypotheses[-1]
            return {
                "mode": "validated_without_prediction_fallback_latest",
                "predicted_action": latest.predicted_action,
                "prediction_votes": {},
                "per_hypothesis_predictions": per_hypothesis,
            }
        predicted = max(votes, key=lambda action: (votes[action], weighted_votes.get(action, 0.0)))
        return {
            "mode": "validated_top_k_vote",
            "predicted_action": predicted,
            "prediction_votes": votes,
            "weighted_prediction_votes": weighted_votes,
            "per_hypothesis_predictions": per_hypothesis,
        }

    latest = pool.hypotheses[-1]
    return {
        "mode": "most_recent_candidate",
        "predicted_action": latest.predicted_action,
        "prediction_votes": {},
        "per_hypothesis_predictions": [{
            "hypothesis_id": latest.hypothesis_id,
            "value": latest.value,
            "predicted_action": latest.predicted_action,
            "validated": latest.validated,
        }],
    }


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
    """验证 HM 的 ``top-k 旧假设 + 最新假设`` 在上一轮留下的预测。"""

    updates: Dict[str, Dict[str, float]] = {}
    for hypothesis in select_hypotheses_for_evaluation(pool):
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
def llm_predict_from_hypotheses(
    hypotheses: List[Hypothesis],
    game_name: str,
    legal_actions: List[str],
    observation_summary: str,
    memory_summary: str,
    llm_client: Any,
) -> Dict[str, str]:
    """使用 LLM 预测对手下一轮动作（严格遵循 RHTP.md 与 HM 设计）。

    公式对应:
        hat{a}_{-i,k}^m = LLM_predict(h_k^m, M^m, o^m)

    这对应 Hypothetical Minds 论文中让 top-k 假设预测对手下一轮
    行为的设计，以及 Solving Repeated Games 论文中的 LLM_predict 公式。
    """
    from .prompt_builder import build_module_messages

    context = {
        "game_name": game_name,
        "legal_actions": str(legal_actions),
        "observation_summary": observation_summary,
        "memory_summary": memory_summary,
        "top_hypotheses": "\n".join(
            f"- [{h.hypothesis_id}] (value={h.value:.2f}) {h.text}"
            for h in hypotheses
        ),
    }

    messages = build_module_messages(
        game_name, "tom/behavior_predict.md", context
    )

    try:
        response = llm_client.chat(messages, temperature=0.3, max_tokens=1024)
        import json, re
        json_match = re.search(r"\{[\s\S]*\}", response)
        if json_match:
            data = json.loads(json_match.group(0))
            predictions = data.get("predictions", [])
            result = {}
            for pred in predictions:
                hid = pred.get("hypothesis_id", "")
                action = pred.get("predicted_action", "")
                if hid and action in legal_actions:
                    result[hid] = action
            return result
    except Exception as e:
        print(f"    [ToM] LLM prediction error: {e}", flush=True)

    return {}


def llm_predict_and_goal_from_hypotheses(
    hypotheses: List[Hypothesis],
    game_name: str,
    legal_actions: List[str],
    observation_summary: str,
    memory_summary: str,
    llm_client: Any,
) -> Dict[str, Any]:
    """Use one LLM call for ToM predictions and the strategic-goal payload."""

    from .prompt_builder import build_module_messages

    context = {
        "game_name": game_name,
        "legal_actions": str(legal_actions),
        "observation_summary": observation_summary,
        "memory_summary": memory_summary,
        "top_hypotheses": "\n".join(
            f"- [{h.hypothesis_id}] (value={h.value:.2f}) {h.text}"
            for h in hypotheses
        ),
    }

    messages = build_module_messages(
        game_name, "tom/behavior_predict.md", context
    )

    try:
        response = llm_client.chat(messages, temperature=0.3, max_tokens=1500)
        import json, re
        json_match = re.search(r"\{[\s\S]*\}", response)
        if not json_match:
            return {"predictions": {}, "strategic_goal": {}}
        data = json.loads(json_match.group(0))
        predictions: Dict[str, str] = {}
        for pred in data.get("predictions", []):
            hid = pred.get("hypothesis_id", "")
            action = pred.get("predicted_action", "")
            if hid and action in legal_actions:
                predictions[hid] = action
        goal_payload = data.get("strategic_goal", {})
        return {
            "predictions": predictions,
            "strategic_goal": goal_payload if isinstance(goal_payload, dict) else {},
            "raw_response": data,
        }
    except Exception as e:
        print(f"    [ToM] joint prediction/goal LLM error: {e}", flush=True)

    return {"predictions": {}, "strategic_goal": {}}


def mock_predict_from_hypothesis(hypothesis: Hypothesis, legal_actions: List[str]) -> Optional[str]:
    """Mock 预测（仅用于 --mock-llm 模式）。"""

    text = hypothesis.text.upper()
    for action in legal_actions:
        if action.upper() in text:
            return action
    return legal_actions[0] if legal_actions else None


# ========== LLM 驱动的假设生成（改进4）==========
def llm_generate_hypotheses(
    game_name: str,
    legal_actions: List[str],
    observation_summary: str,
    memory_summary: str,
    existing_hypotheses: List[Hypothesis],
    llm_client: Any,
    previous_reflection_signal: str = "",
) -> List[Dict[str, Any]]:
    """使用 LLM 生成关于对手策略的有上下文假设（而非简单枚举）。

    使用 `tom/hypothesis_generate.md` 提示词，让 LLM 基于：
      - 当前观察（o^m）
      - 记忆摘要（M^m）
      - 已有假设池
      - 上一轮反思信号（s_{m-1}）
    生成行为上可测试的自然语言假设。

    公式对应：
        H_new = LLM_generate(o^m, M^m, H^{m-1}, s_{m-1})

    替代原来的简单枚举初始化：
        h_k^0 = "Opponent may choose {action}"
    """

    from .prompt_builder import build_module_messages

    existing_text = "\n".join(
        f"- [{h.hypothesis_id}] (value={h.value:.2f}) {h.text}"
        for h in (existing_hypotheses or [])
    ) or "无现有假设。"

    context = {
        "game_name": game_name,
        "observation_summary": observation_summary,
        "memory_summary": memory_summary,
        "existing_hypotheses": existing_text,
        "legal_actions": str(legal_actions),
        "reflection_signal": previous_reflection_signal or "无反思信号。",
    }

    messages = build_module_messages(
        game_name, "tom/hypothesis_generate.md", context
    )

    try:
        response = llm_client.chat(messages, temperature=0.4, max_tokens=1200)
        import json, re
        json_match = re.search(r"\{[\s\S]*\}", response)
        if json_match:
            data = json.loads(json_match.group(0))
            return data.get("hypotheses", [])
    except Exception as e:
        print(f"    [ToM] LLM hypothesis generation error: {e}", flush=True)

    return []
