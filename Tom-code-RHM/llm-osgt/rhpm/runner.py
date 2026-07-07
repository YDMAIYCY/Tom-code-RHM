"""RHPM 五模块单步闭环 Runner。

本文件对应 `RHPM-Code.md` 第 12 节“完整单轮算法”。
它不新增框架模块，只负责把五个模块串起来：

Observation -> Memory -> Theory of Mind -> Reflexion -> Policy Adaptation

并调用 `game.run_step()` 实现：
    one meta-round = one selected/generated strategy code = one base-round = one update
"""

from __future__ import annotations

import ast
import io
import tokenize
from typing import Any, Dict, List, Optional, Tuple

from game.base import PROGRAMS, Game

from .memory import create_memory, update_memory
from .observation import build_observation
from .policy_adaptation import (
    ensure_candidate_or_generate,
    evaluate_code_pool,
    reflection_to_regret_map,
    select_strategy_code,
    update_after_round,
)
from .reflexion import build_reflection
from .reflexion import build_computed_regret_record
from .schemas import (
    HypothesisPool,
    MemoryState,
    PolicyAdaptationState,
    RHPMRoundResult,
    StrategyCodeCandidate,
)
from .tom import (
    add_hypothesis,
    create_hypothesis_pool,
    evaluate_top_k_predictions,
    get_best_hypothesis,
    build_computed_tom_update_records,
    mock_predict_from_hypothesis,
    select_top_k_hypotheses,
    update_hypothesis_prediction,
)


# ========== 策略代码注册 ==========
def validate_strategy_code_standard(code_text: str) -> None:
    """机器检查 LLM 生成策略代码是否符合 open-source game 标准。

    论文和 `llm-osgt/game` 的代码生成提示词都要求最终代码是：
      - 单个 `strategy_function`；
      - 无 Markdown、无解释文本；
      - 无注释、无 docstring；
      - 无 import；
      - 不调用 `exec`、`eval`、`open`、`__import__` 等危险函数。

    这一步由程序执行，避免只依赖 LLM 自觉遵守格式。
    """

    try:
        parsed = ast.parse(code_text)
    except SyntaxError as exc:
        raise ValueError(f"策略代码不是合法 Python: {exc}") from exc

    top_level_functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef)]
    if len(parsed.body) != 1 or len(top_level_functions) != 1:
        raise ValueError("策略代码必须只包含一个顶层函数，不允许额外语句、解释或 Markdown。")

    function_node = top_level_functions[0]
    if function_node.name != "strategy_function":
        raise ValueError("策略代码的函数名必须是 strategy_function。")

    if ast.get_docstring(parsed) or ast.get_docstring(function_node):
        raise ValueError("策略代码不得包含 docstring。")

    forbidden_calls = {"exec", "eval", "open", "__import__"}
    for node in ast.walk(parsed):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("策略代码不得包含 import 语句。")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in forbidden_calls:
                raise ValueError(f"策略代码不得调用 {node.func.id}。")

    # tokenize 能看见 AST 看不见的注释；这用于执行“标准无注释代码”要求。
    for token in tokenize.generate_tokens(io.StringIO(code_text).readline):
        if token.type == tokenize.COMMENT:
            raise ValueError("策略代码不得包含注释。")


def register_strategy_code(
    game: Game,
    code_id: str,
    code_text: str,
    agent_label: str = "RHPM",
) -> str:
    """把策略代码编译并注册到 `game.base.PROGRAMS`。

    RHPM-Code 公式对应：
        a_i^m = c_i^m(o^m)

    在当前 `llm-osgt/game` 中，`c_i^m` 的工程形式是一个名为
    `strategy_function` 的 Python 函数。注册成功后，环境会通过
    `PROGRAMS[code_id]["function"](...)` 执行它，并在一个 base-round
    中产生动作 `a_i^m`。
    """

    validate_strategy_code_standard(code_text)
    ast.parse(code_text)
    exec_namespace = game.get_execution_namespace()
    exec(code_text, exec_namespace)
    strategy_function = exec_namespace.get("strategy_function")
    if not callable(strategy_function):
        raise ValueError(f"{code_id} 未定义可调用的 strategy_function。")

    PROGRAMS[code_id] = {
        "function": strategy_function,
        "code": code_text,
        "agent_label": agent_label,
    }
    return code_id


def register_constant_strategy(
    game: Game,
    code_id: str,
    action: str,
    game_name: str,
    agent_label: str = "baseline",
) -> str:
    """注册一个固定动作基线策略，主要用于最小闭环验证。"""

    if game_name.upper() == "COIN":
        code = (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            f"    return {action!r}\n"
        )
    else:
        code = (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            f"    return {action!r}\n"
        )
    return register_strategy_code(game, code_id, code, agent_label=agent_label)


# ========== 单轮闭环 ==========
def run_rhpm_meta_round(
    game: Game,
    game_name: str,
    opponent_program_name: str,
    round_index: int,
    step_state: Optional[Dict[str, Any]],
    memory: MemoryState,
    hypothesis_pool: HypothesisPool,
    policy_state: PolicyAdaptationState,
    my_agent_id: str = "A",
) -> Tuple[RHPMRoundResult, Dict[str, Any]]:
    """执行一个 RHPM meta-round。

    `RHPM-Code.md` 第 12 节对应流程：
      1. ToM 基于已有 Memory 取 top-k 假设并预测对手下一轮动作；
      2. Policy Adaptation 选择或生成本轮策略代码 `c_i^m`；
      3. Environment 执行 `c_i^m` 一个 base-round；
      4. Observation 生成 `o^m`；
      5. ToM 用真实对手动作验证预测并更新假设价值；
      6. Reflexion 计算 regret 并生成 `s_m`；
      7. Policy Adaptation 更新策略代码池；
      8. Memory 写入本轮观察、假设、反思和代码记录。
    """

    # ----- ToM：top-k 假设预测下一轮对手动作 -----
    # 公式：
    #   H_top^m = TopK_{K_H}(H^m, V_h^m)
    #   hat{a}_{-i,k}^m = LLM_predict(h_k^m, M^m, o^m)
    top_hypotheses = select_top_k_hypotheses(hypothesis_pool)
    legal_actions = []
    if memory.observations:
        legal_actions = memory.observations[-1].legal_actions

    predicted_actions: List[str] = []
    for hypothesis in top_hypotheses:
        predicted = mock_predict_from_hypothesis(hypothesis, legal_actions)
        if predicted:
            update_hypothesis_prediction(hypothesis, predicted, round_index)
            predicted_actions.append(predicted)

    preferred_action = predicted_actions[0] if predicted_actions else None

    # ----- Policy Adaptation：选择或生成本轮策略代码 -----
    # 公式：
    #   c_i^m = PolicyAdaptation(C_{m-1}, Pi_{m-1}, h_*^m, s_m, M^m, o^m)
    selected_code = ensure_candidate_or_generate(
        policy_state,
        game_name=game_name,
        legal_actions=legal_actions,
        preferred_action=preferred_action,
    )
    register_strategy_code(game, selected_code.code_id, selected_code.code_text, agent_label="RHPM")

    # ----- Environment：只执行一个 base-round -----
    # 公式：
    #   a_i^m = c_i^m(o^m)
    step_result = game.run_step(selected_code.code_id, opponent_program_name, step_state=step_state)

    opponent_code = PROGRAMS.get(opponent_program_name, {}).get("code", "")
    observation = build_observation(
        game_name=game_name,
        step_result=step_result,
        my_code=selected_code.code_text,
        opponent_code=opponent_code,
        my_agent_id=my_agent_id,
        round_index=round_index,
        raw_observation=step_result.get("observation", step_result.get("next_observation")),
    )

    # ----- ToM：用真实动作验证 top-k 预测 -----
    computed_tom_updates = {}
    computed_tom_update_records = []
    if observation.opponent_action is not None:
        computed_tom_updates = evaluate_top_k_predictions(hypothesis_pool, observation.opponent_action)
        computed_tom_update_records = build_computed_tom_update_records(
            hypothesis_pool,
            computed_tom_updates,
        )

    best_hypothesis = get_best_hypothesis(hypothesis_pool)

    # ----- Reflexion：计算 regret 并生成反思信号 -----
    reflection = build_reflection(
        observation=observation,
        memory=memory,
        best_hypothesis=best_hypothesis,
        previous_code_id=selected_code.code_id,
    )
    computed_regret_record = build_computed_regret_record(reflection)

    # ----- Policy Adaptation：根据收益和 regret 更新代码池 -----
    update_after_round(
        selected_code,
        reward=observation.my_reward,
        regret=reflection.regret_value,
        round_index=round_index,
    )
    expected_payoffs = {selected_code.code_id: observation.my_reward}
    regrets = reflection_to_regret_map(policy_state, reflection)
    evaluate_code_pool(policy_state, expected_payoffs=expected_payoffs, regrets=regrets)
    select_strategy_code(policy_state)

    # ----- Memory：写入本轮所有关键输出 -----
    update_memory(
        memory,
        observation=observation,
        reflection=reflection,
        selected_code=selected_code,
        hypothesis_pool=hypothesis_pool,
    )

    return (
        RHPMRoundResult(
            round_index=round_index,
            observation=observation,
            memory=memory,
            hypothesis_pool=hypothesis_pool,
            reflection=reflection,
            policy_state=policy_state,
            selected_code=selected_code,
            action=observation.my_action,
            reward=observation.my_reward,
            raw_step_result={
                **step_result,
                "computed_tom_updates": computed_tom_updates,
                "computed_tom_update_records": computed_tom_update_records,
                "computed_regret_record": computed_regret_record,
            },
        ),
        step_result.get("next_state"),
    )


# ========== 最小 IPD 验证闭环 ==========
def run_mock_ipd_episode(rounds: int = 3) -> List[RHPMRoundResult]:
    """运行一个最小 IPD 闭环，验证五模块能否串起来。

    这个函数不代表最终实验策略，只用于阶段 10 的快速 smoke test。
    正式实验应把 mock prediction 和 placeholder code 替换为 LLM 提示词调用。
    """

    from game.IPD import IPDGame

    game = IPDGame(rounds=rounds)
    register_constant_strategy(game, "baseline_always_c", "C", "IPD")

    memory = create_memory(max_rounds=rounds)
    hypothesis_pool = create_hypothesis_pool()
    policy_state = PolicyAdaptationState()

    add_hypothesis(
        hypothesis_pool,
        text="对手倾向于持续选择 C，因此下一轮大概率合作。",
        hypothesis_id="h_ipd_always_c",
        value=0.5,
    )

    step_state: Optional[Dict[str, Any]] = None
    results: List[RHPMRoundResult] = []
    for round_index in range(1, rounds + 1):
        result, step_state = run_rhpm_meta_round(
            game=game,
            game_name="IPD",
            opponent_program_name="baseline_always_c",
            round_index=round_index,
            step_state=step_state,
            memory=memory,
            hypothesis_pool=hypothesis_pool,
            policy_state=policy_state,
        )
        results.append(result)
    return results
