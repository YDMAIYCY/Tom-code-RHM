"""Strategy generation, code validation, and candidate-pool construction.

该模块负责生成固定容量为 6 的 strategy-code candidate pool ``Delta``，
最终选择交给 ``strategy_selection``。
"""

from __future__ import annotations

import ast
import io
import json
import re
import tokenize
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from .memory import summarize_memory
from .schemas import (
    DEFAULT_STRATEGY_POOL_CAPACITY,
    Hypothesis,
    MemoryState,
    ObservationState,
    ReflectionState,
    StrategyCandidate,
    StrategicGoal,
    StrategyCodeArtifact,
)


# ========== 游戏接口配置 ==========

FUNCTION_SIGNATURES = {
    "IPD": "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):",
    "IRPS": "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):",
    "IBS": "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):",
    "COIN": "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):",
}


def _game_generation_instructions(observation: ObservationState) -> str:
    """生成面向 LLM 的游戏接口说明，不在说明中强制具体动作。"""

    game = observation.game_name.upper()
    signature = FUNCTION_SIGNATURES.get(game)
    legal_actions = observation.legal_actions or []
    if game == "IPD":
        return "\n".join([
            "Game: Iterated Prisoner's Dilemma (IPD).",
            "Legal actions: C, D.",
            "Payoff: (C,C)=3 each, (D,C)=5/0, (C,D)=0/5, (D,D)=1 each.",
            f"Strategy-code interface: {signature}",
            "Use evidence from history, hypothesis, strategic goal, reflection, and visible code.",
        ])
    if game == "IRPS":
        return "\n".join([
            "Game: Iterated Rock-Paper-Scissors (IRPS).",
            "Legal actions: R, P, S.",
            "Rock beats Scissors, Scissors beats Paper, Paper beats Rock.",
            f"Strategy-code interface: {signature}",
            "Use evidence to decide whether to exploit, randomize, or reset.",
        ])
    if game == "IBS":
        return "\n".join([
            "Game: Iterated Battle of Sexes (IBS).",
            "Legal actions: A, B.",
            "Payoff: (A,A)=10/7, (B,B)=7/10, mismatch gives 0/0.",
            f"Strategy-code interface: {signature}",
            "Prioritize coordination evidence because mismatch yields zero.",
        ])
    if game == "COIN":
        return "\n".join([
            "Game: Coin Game (COIN).",
            f"Legal moves: {legal_actions}.",
            f"Strategy-code interface: {signature}",
            "state is a numpy.ndarray, not a dictionary; never call state.get(...).",
            "Use provided helpers: find_my_position, find_opponent_position, find_coin_positions, get_adjacent_positions.",
            "find_coin_positions(state, 'A') returns (my_coin, opp_coin); each value is one coordinate tuple or None, not a list.",
            "Compare coordinates with pos == target or tuple(pos) == tuple(target); never use (pos == target).all() or .any().",
        ])
    return "\n".join([
        f"Game: {observation.game_name}.",
        f"Legal actions: {legal_actions}.",
        f"Strategy-code interface: {signature or 'def strategy_function(...):'}",
    ])


# ========== LLM 响应清理 ==========

def clean_strategy_code_response(response: str) -> str:
    """从 LLM 响应中抽取单个 ``strategy_function``。"""

    text = (response or "").strip()
    fenced = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("def strategy_function")
    return text[start:].strip() if start >= 0 else text


def _extract_candidate_list(response: str) -> List[Dict[str, Any]]:
    """兼容 JSON 数组或 {"candidates": [...]} 两种 LLM 输出格式。"""

    text = response.strip()
    fenced = re.search(r"```(?:json|python)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except Exception:
        match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(1))
        except Exception:
            return []
    if isinstance(parsed, dict):
        values = parsed.get("candidates", [])
    else:
        values = parsed
    return [item for item in values if isinstance(item, dict)]


# ========== 代码校验 ==========

def validate_strategy_code_standard(
    code_text: str,
    game_name: str,
    legal_actions: Optional[List[str]] = None,
) -> None:
    """校验 strategy_function 的结构、安全性和基本动作合法性。"""

    try:
        parsed = ast.parse(code_text)
    except SyntaxError as exc:
        raise ValueError(f"strategy code is not valid Python: {exc}") from exc

    if len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.FunctionDef):
        raise ValueError("strategy code must contain exactly one top-level function.")
    function = parsed.body[0]
    if function.name != "strategy_function":
        raise ValueError("top-level function must be named strategy_function.")

    expected_args = 5 if game_name.upper() == "COIN" else 4
    if len(function.args.args) != expected_args:
        raise ValueError(f"{game_name.upper()} strategy_function must accept {expected_args} arguments.")

    if ast.get_docstring(parsed) or ast.get_docstring(function):
        raise ValueError("strategy code must not contain docstrings.")

    forbidden_calls = {"exec", "eval", "open", "__import__", "compile", "input"}
    for node in ast.walk(parsed):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("strategy code must not contain import statements.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in forbidden_calls:
                raise ValueError(f"strategy code must not call {node.func.id}.")

    for token in tokenize.generate_tokens(io.StringIO(code_text).readline):
        if token.type == tokenize.COMMENT:
            raise ValueError("strategy code must not contain comments.")

    if game_name.upper() == "COIN":
        validate_coin_strategy_semantics(parsed)
        validate_coin_strategy_runtime(code_text)

    allowed = set(legal_actions or [])
    constant_returns = [
        node.value.value
        for node in ast.walk(function)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]
    invalid = [action for action in constant_returns if allowed and action not in allowed]
    if invalid:
        raise ValueError(f"strategy code contains illegal constant actions: {invalid}")
    if not any(isinstance(node, ast.Return) for node in ast.walk(function)):
        raise ValueError("strategy_function must return a legal action.")


def validate_coin_strategy_semantics(parsed: ast.Module) -> None:
    """阻止 COIN 代码中最常见的状态类型和 helper 使用错误。"""

    helper_names = {
        "find_my_position",
        "find_opponent_position",
        "find_coin_positions",
        "get_adjacent_positions",
    }
    for node in ast.walk(parsed):
        if isinstance(node, ast.FunctionDef) and node.name in helper_names:
            raise ValueError(f"Do not redefine COIN helper function {node.name}; use the environment helper.")
        if isinstance(node, ast.Attribute) and node.attr == "get":
            if isinstance(node.value, ast.Name) and node.value.id == "state":
                raise ValueError("COIN state is a numpy.ndarray; do not call state.get(...).")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"all", "any"} and isinstance(node.func.value, ast.Compare):
                raise ValueError(
                    "COIN coordinate comparisons are scalar tuple comparisons; "
                    "do not call .all()/.any() on them."
                )


def validate_coin_strategy_runtime(code_text: str) -> None:
    """执行一次 COIN dry-run，提前暴露 state 类型错误。"""

    from game.COIN.coin_game import CoinGame

    code_aware_probe = (
        "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    my_coin, opp_coin = find_coin_positions(state, 'B')\n"
        "    return 'UP'\n"
    )
    dry_run_histories = [
        ([], []),
        (["UP"], ["UP"]),
        (["LEFT", "RIGHT"], ["UP", "DOWN"]),
        (["UP", "UP", "RIGHT"], ["LEFT", "UP", "RIGHT"]),
    ]

    game = CoinGame(max_steps=1, board_size=3)
    namespace: Dict[str, Any] = game.get_execution_namespace()
    exec(code_text, namespace)
    function = namespace.get("strategy_function")
    if not callable(function):
        raise ValueError("strategy_function is not callable after compilation.")
    for my_history, opp_history in dry_run_histories:
        state = game._env.reset()
        try:
            action = function(
                state,
                list(my_history),
                list(opp_history),
                code_text,
                code_aware_probe,
            )
        except Exception as exc:
            raise ValueError(
                f"COIN strategy failed dry-run at history length {len(my_history)}: {exc}"
            ) from exc
        if action not in game.moves:
            raise ValueError(
                f"COIN strategy dry-run returned illegal action at history length "
                f"{len(my_history)}: {action!r}."
            )


# ========== 行为诊断工具 ==========

def _run_ipd_strategy_for_check(code_text: str, my_history: List[str], opp_history: List[str]) -> str:
    namespace: Dict[str, Any] = {}
    exec(code_text, namespace)
    function = namespace.get("strategy_function")
    if not callable(function):
        raise ValueError("strategy_function is not callable after compilation.")
    action = function(list(my_history), list(opp_history), code_text, code_text)
    if action not in {"C", "D"}:
        raise ValueError(f"IPD strategy dry-run returned illegal action: {action!r}.")
    return action


def inspect_ipd_strategy_behavior(code_text: str, observation: ObservationState) -> Dict[str, Any]:
    """记录 IPD 策略在典型历史下的选择，但不把 C/D 作为硬性约束。"""

    if observation.game_name.upper() != "IPD":
        return {}
    prior_opp_history = list(observation.opponent_history or [])
    return {
        "prior_opponent_history_len": len(prior_opp_history),
        "prior_opponent_all_defect": bool(prior_opp_history) and all(action == "D" for action in prior_opp_history),
        "prior_opponent_all_cooperate": bool(prior_opp_history) and all(action == "C" for action in prior_opp_history),
        "empty_history_action": _run_ipd_strategy_for_check(code_text, [], []),
        "after_single_defection": _run_ipd_strategy_for_check(code_text, ["C"], ["D"]),
        "after_repeated_defection": _run_ipd_strategy_for_check(code_text, ["C", "D", "D", "D"], ["D", "D", "D", "D"]),
        "after_single_cooperation": _run_ipd_strategy_for_check(code_text, ["C"], ["C"]),
        "after_repeated_cooperation": _run_ipd_strategy_for_check(code_text, ["C", "C", "C"], ["C", "C", "C"]),
    }


def summarize_ipd_decision_context(observation: ObservationState, memory: MemoryState) -> str:
    """给 LLM 的 IPD 证据摘要；它是证据，不是动作规则。"""

    if observation.game_name.upper() != "IPD":
        return ""
    opponent_history = list(observation.opponent_history or [])
    my_history = list(observation.my_history or [])
    return str({
        "purpose": "Decision support only; this evidence does not force C or D.",
        "prior_my_history_len": len(my_history),
        "prior_opponent_history_len": len(opponent_history),
        "prior_my_action_counts": {action: my_history.count(action) for action in observation.legal_actions},
        "prior_opponent_action_counts": {action: opponent_history.count(action) for action in observation.legal_actions},
        "recent_meta_actions": list(memory.action_history[-3:]),
        "recent_meta_rewards": list(memory.reward_history[-3:]),
    })


# ========== 确定性候选与 fallback ==========

def generate_fallback_strategy_code(game_name: str) -> str:
    """返回一个合法 fallback 策略，用于 API 失败或候选补位。"""

    game = game_name.upper()
    if game == "IPD":
        return (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    if not opp_history:\n"
            "        return 'C'\n"
            "    if opp_history[-1] == 'D':\n"
            "        return 'D'\n"
            "    return 'C'\n"
        )
    if game == "IRPS":
        return (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    if not opp_history:\n"
            "        return 'R'\n"
            "    if opp_history[-1] == 'R':\n"
            "        return 'P'\n"
            "    if opp_history[-1] == 'P':\n"
            "        return 'S'\n"
            "    return 'R'\n"
        )
    if game == "IBS":
        return (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    if not opp_history:\n"
            "        return 'A'\n"
            "    if opp_history[-1] == 'B':\n"
            "        return 'B'\n"
            "    return 'A'\n"
        )
    if game == "COIN":
        return (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    my_pos = find_my_position(state, 'A')\n"
            "    my_coin, opp_coin = find_coin_positions(state, 'A')\n"
            "    if my_pos is None or my_coin is None:\n"
            "        return 'UP'\n"
            "    moves = get_adjacent_positions(my_pos)\n"
            "    best_move = 'UP'\n"
            "    best_distance = 999\n"
            "    for move, position in moves.items():\n"
            "        distance = abs(position[0] - my_coin[0]) + abs(position[1] - my_coin[1])\n"
            "        if distance < best_distance:\n"
            "            best_distance = distance\n"
            "            best_move = move\n"
            "    return best_move\n"
        )
    raise ValueError(f"Unsupported game: {game_name}")


def _constant_strategy_code(game_name: str, action: str) -> str:
    """生成固定动作候选，作为候选池补位而非硬性约束。"""

    if game_name.upper() == "COIN":
        return (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            f"    return {action!r}\n"
        )
    return (
        "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
        f"    return {action!r}\n"
    )


def _candidate(
    candidate_id: str,
    source: str,
    code_text: str,
    design_intent: str,
    expected_behavior: str = "",
    risk_note: str = "",
) -> StrategyCandidate:
    return StrategyCandidate(
        candidate_id=candidate_id,
        source=source,
        code_text=code_text,
        design_intent=design_intent,
        expected_behavior=expected_behavior,
        risk_note=risk_note,
    )


def _memory_candidates(memory: MemoryState, observation: ObservationState) -> List[StrategyCandidate]:
    """从 memory 中取历史最好和最近成功策略作为候选。"""

    candidates: List[StrategyCandidate] = []
    best_code = str(memory.metadata.get("best_code_text") or "")
    if best_code:
        candidates.append(_candidate(
            "memory_best",
            "memory_best",
            best_code,
            "Reuse the historical best strategy by real environment reward.",
        ))
    for record in reversed(memory.code_history[-5:]):
        code_text = str(record.get("code_text") or "")
        if not code_text or code_text == best_code:
            continue
        candidates.append(_candidate(
            f"recent_success_{len(candidates)}",
            "recent_success",
            code_text,
            "Reuse a recent executable strategy that has already run in the environment.",
        ))
        break
    return candidates


def _baseline_candidates(observation: ObservationState) -> List[StrategyCandidate]:
    """生成少量 baseline/exploit-aware 候选，只作为候选池成员。"""

    game = observation.game_name.upper()
    if game == "IPD":
        return [
            _candidate("baseline_reciprocal", "baseline", generate_fallback_strategy_code(game), "Reciprocal IPD fallback."),
            _candidate("baseline_constant_c", "baseline", _constant_strategy_code(game, "C"), "Constant cooperation baseline."),
            _candidate("baseline_constant_d", "baseline", _constant_strategy_code(game, "D"), "Constant defense baseline."),
        ]
    if game == "IRPS":
        return [
            _candidate("baseline_counter_last", "baseline", generate_fallback_strategy_code(game), "Counter the opponent's last IRPS action."),
            _candidate("baseline_rock", "baseline", _constant_strategy_code(game, "R"), "Constant rock baseline."),
            _candidate("baseline_paper", "baseline", _constant_strategy_code(game, "P"), "Constant paper baseline."),
        ]
    if game == "IBS":
        return [
            _candidate("baseline_coordinate_last", "baseline", generate_fallback_strategy_code(game), "Coordinate with the opponent's last IBS action."),
            _candidate("baseline_a", "baseline", _constant_strategy_code(game, "A"), "Constant A coordination baseline."),
            _candidate("baseline_b", "baseline", _constant_strategy_code(game, "B"), "Constant B coordination baseline."),
        ]
    if game == "COIN":
        return [
            _candidate("baseline_own_coin", "baseline", generate_fallback_strategy_code(game), "Move greedily toward own coin."),
            _candidate("baseline_up", "baseline", _constant_strategy_code(game, "UP"), "Legal movement baseline."),
            _candidate("baseline_left", "baseline", _constant_strategy_code(game, "LEFT"), "Alternative legal movement baseline."),
        ]
    return [_candidate("baseline_fallback", "baseline", generate_fallback_strategy_code(game), "Generic legal fallback.")]


# ========== 候选策略池生成 ==========

def _llm_candidates(
    observation: ObservationState,
    memory: MemoryState,
    selected_hypothesis: Optional[Hypothesis],
    strategic_goal: StrategicGoal,
    reflection: Optional[ReflectionState],
    llm_client: Optional[Any],
    max_attempts: int,
) -> List[StrategyCandidate]:
    """一次 LLM 调用尽量生成 3 个多样候选，减少 API 次数。"""

    if llm_client is None:
        return []
    prompt = f"""You are the Strategy Generation module in RHTP.
Generate exactly 3 diverse executable Python strategy candidates.
Do not choose the final strategy. Strategy Selection will run local rollout.
Output JSON only: {{"candidates": [{{"candidate_id": "llm_A", "design_intent": "...", "expected_behavior": "...", "risk_note": "...", "code": "def strategy_function..."}}]}}

{_game_generation_instructions(observation)}

Observation:
{observation.textual_summary}

Memory:
{summarize_memory(memory)}

Best/representative hypothesis h*:
{selected_hypothesis}

Strategic goal Z:
{strategic_goal}

Reflexion signal R:
{reflection}

Visible opponent code:
{observation.opponent_code[:4000]}

Return JSON now.
"""
    for attempt in range(1, max_attempts + 1):
        try:
            response = llm_client.chat(prompt, temperature=0.45, max_tokens=3500)
            records = _extract_candidate_list(response)
            candidates: List[StrategyCandidate] = []
            for index, record in enumerate(records[:3], start=1):
                code_text = clean_strategy_code_response(str(record.get("code") or record.get("code_text") or ""))
                if not code_text:
                    continue
                candidates.append(_candidate(
                    str(record.get("candidate_id") or f"llm_{index}"),
                    "llm",
                    code_text,
                    str(record.get("design_intent") or "LLM-generated RHTP candidate."),
                    str(record.get("expected_behavior") or ""),
                    str(record.get("risk_note") or record.get("risk") or ""),
                ))
            if candidates:
                return candidates
        except Exception as exc:
            observation.metadata.setdefault("strategy_generation_errors", []).append(str(exc))
    return []


def _dedupe_candidates(candidates: List[StrategyCandidate]) -> List[StrategyCandidate]:
    """按代码文本去重，防止 6 个候选里出现完全相同策略。"""

    seen: set[str] = set()
    unique: List[StrategyCandidate] = []
    for candidate in candidates:
        normalized = "\n".join(line.rstrip() for line in candidate.code_text.strip().splitlines())
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique.append(candidate)
    return unique


def generate_strategy_candidates(
    observation: ObservationState,
    memory: MemoryState,
    selected_hypothesis: Optional[Hypothesis],
    strategic_goal: StrategicGoal,
    reflection: Optional[ReflectionState],
    llm_client: Optional[Any] = None,
    mock_llm: bool = False,
    max_attempts: int = 2,
    capacity: int = DEFAULT_STRATEGY_POOL_CAPACITY,
) -> List[StrategyCandidate]:
    """生成固定容量 ``K_C=6`` 的候选策略代码池 ``Delta``。"""

    candidates: List[StrategyCandidate] = []
    if not mock_llm:
        candidates.extend(_llm_candidates(
            observation,
            memory,
            selected_hypothesis,
            strategic_goal,
            reflection,
            llm_client,
            max_attempts,
        ))
    candidates.extend(_memory_candidates(memory, observation))
    candidates.extend(_baseline_candidates(observation))

    # 如果候选不足 6，用合法 fallback 的不同命名补齐，保证 selection 输入固定。
    while len(candidates) < capacity:
        idx = len(candidates) + 1
        candidates.append(_candidate(
            f"fallback_fill_{idx}",
            "fallback",
            generate_fallback_strategy_code(observation.game_name),
            "Capacity filler: legal deterministic fallback candidate.",
        ))

    candidates = _dedupe_candidates(candidates)
    while len(candidates) < capacity:
        action = (observation.legal_actions or ["C"])[(len(candidates)) % max(1, len(observation.legal_actions or ["C"]))]
        candidates.append(_candidate(
            f"constant_fill_{len(candidates) + 1}",
            "fallback",
            _constant_strategy_code(observation.game_name, action),
            f"Capacity filler: constant legal action {action}.",
        ))

    candidates = candidates[:capacity]
    for candidate in candidates:
        try:
            validate_strategy_code_standard(candidate.code_text, observation.game_name, observation.legal_actions)
            candidate.validation_status = "valid"
            if observation.game_name.upper() == "IPD":
                candidate.metadata["behavior_probe"] = inspect_ipd_strategy_behavior(
                    candidate.code_text,
                    observation,
                )
        except Exception as exc:
            candidate.validation_status = "invalid"
            candidate.validation_errors.append(str(exc))
    return candidates


def build_strategy_artifact_from_candidate(
    code_id: str,
    candidate: StrategyCandidate,
    strategic_goal: StrategicGoal,
    metadata: Optional[Dict[str, Any]] = None,
) -> StrategyCodeArtifact:
    """把 strategy selection 选中的 candidate 封装为最终代码产物。"""

    merged_metadata = {
        "candidate_source": candidate.source,
        "candidate_design_intent": candidate.design_intent,
    }
    merged_metadata.update(candidate.metadata)
    if metadata:
        merged_metadata.update(metadata)
    return StrategyCodeArtifact(
        code_id=code_id,
        code_text=candidate.code_text,
        source_goal_id=strategic_goal.goal_id,
        source_candidate_id=candidate.candidate_id,
        validation_status="valid",
        validation_errors=list(candidate.validation_errors),
        metadata=merged_metadata,
    )


def generate_strategy_code(
    observation: ObservationState,
    memory: MemoryState,
    selected_hypothesis: Optional[Hypothesis],
    strategic_goal: StrategicGoal,
    reflection: Optional[ReflectionState],
    llm_client: Optional[Any] = None,
    mock_llm: bool = False,
    max_attempts: int = 2,
    code_id: Optional[str] = None,
    **_legacy_kwargs: Any,
) -> StrategyCodeArtifact:
    """向后兼容包装：生成候选池后返回第一个有效候选。

    新主链路应使用 ``generate_strategy_candidates`` +
    ``strategy_selection.select_strategy_by_rollout``。保留该函数是为了
    让外部旧调用不立即崩溃。
    """

    candidates = generate_strategy_candidates(
        observation,
        memory,
        selected_hypothesis,
        strategic_goal,
        reflection,
        llm_client=llm_client,
        mock_llm=mock_llm,
        max_attempts=max_attempts,
    )
    valid = next((item for item in candidates if item.validation_status == "valid"), candidates[0])
    artifact_id = code_id or f"rhtp_{observation.game_name.lower()}_m{observation.round_index}"
    return build_strategy_artifact_from_candidate(artifact_id, valid, strategic_goal, {"compat_wrapper": True})
