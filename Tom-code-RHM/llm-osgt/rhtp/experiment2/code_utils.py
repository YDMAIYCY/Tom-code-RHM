"""Code utilities for Experiment 2."""

from __future__ import annotations

import ast
import io
import random
import re
import tokenize
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from game.base import PROGRAMS, Game


# ========== Code Cleaning ==========

def safe_name(text: str) -> str:
    """Return a stable identifier-friendly name."""

    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", text.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "unnamed"


def strip_python_comments(code_text: str) -> str:
    """Remove Python comments while preserving executable code."""

    try:
        tokens = []
        for token in tokenize.generate_tokens(io.StringIO(code_text).readline):
            if token.type == tokenize.COMMENT:
                continue
            tokens.append(token)
        cleaned = tokenize.untokenize(tokens)
    except tokenize.TokenError:
        return code_text.strip()

    lines = [line.rstrip() for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line.strip()).strip()


def clean_code_response(raw: str) -> str:
    """Extract plain Python code from an LLM response."""

    text = raw.strip()
    fenced = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return strip_python_comments(fenced.group(1).strip())

    match = re.search(r"(?m)^\s*def\s+strategy_function\s*\(", text)
    if not match:
        return strip_python_comments(text.strip())

    candidate = text[match.start():].strip()
    lines = candidate.splitlines()
    collected = []
    seen_body = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if idx > 0 and seen_body and stripped and not line.startswith((" ", "\t")):
            break
        collected.append(line)
        if idx > 0 and (line.startswith((" ", "\t")) or not stripped):
            seen_body = True
    return strip_python_comments("\n".join(collected).strip())


# ========== Validation and Registration ==========

def validate_strategy_code(code_text: str, game_name: str) -> None:
    """Validate the open-source-game strategy format.

    论文设定 (Sistla & Kleiman-Weiner 2025):
    - 必须有顶层 strategy_function
    - 允许内部辅助函数
    - 允许注释 (便于可读性)
    - 禁止 import (代码在受限环境中 exec)
    - 禁止 exec/eval/open/__import__
    """

    try:
        parsed = ast.parse(code_text)
    except SyntaxError as exc:
        raise ValueError(f"Strategy code is not valid Python: {exc}") from exc

    # 检查顶层是否包含 strategy_function
    functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef)]
    has_strategy_func = any(f.name == "strategy_function" for f in functions)
    if not has_strategy_func:
        raise ValueError("Code must contain a top-level function named 'strategy_function'.")
    if len(functions) != 1:
        raise ValueError("Code must contain only one top-level function: strategy_function.")

    strategy_func = next(f for f in functions if f.name == "strategy_function")
    if ast.get_docstring(parsed) or ast.get_docstring(strategy_func):
        raise ValueError("Strategy code must not contain docstrings.")

    # 不允许注释（Sistla 论文要求：无注释、无解释、无 markdown）
    for token in tokenize.generate_tokens(io.StringIO(code_text).readline):
        if token.type == tokenize.COMMENT:
            raise ValueError("Strategy code must not contain comments.")

    # 找到 strategy_function 并检查签名
    forbidden_calls = {"exec", "eval", "open", "__import__", "globals", "locals"}
    for node in ast.walk(parsed):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Strategy code must not contain import statements.")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise ValueError(
                "Strategy code must derive state from the supplied history; global/nonlocal state is forbidden."
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in forbidden_calls:
                raise ValueError(f"Strategy code must not call {node.func.id}.")

    # 每个 meta-round 的策略都是独立程序。顶层可变状态既无法跨程序可靠继承，
    # 也会让不同方法受到执行顺序影响，因此模块级只允许唯一策略函数。
    if any(node is not strategy_func for node in parsed.body):
        raise ValueError("Strategy code must not define module-level state outside strategy_function.")

    signature_len = len(strategy_func.args.args)
    expected_len = 5 if game_name.upper() == "COIN" else 4
    if signature_len != expected_len:
        raise ValueError(f"{game_name} strategy_function must take {expected_len} arguments.")
    if game_name.upper() == "COIN":
        validate_coin_semantics(parsed)
        validate_coin_runtime(code_text)
    else:
        validate_standard_runtime(code_text, game_name)


def validate_standard_runtime(code_text: str, game_name: str) -> None:
    """在多种历史长度下执行矩阵博弈策略，提前暴露未定义状态等故障。"""

    game = game_name.upper()
    action_sets = {
        "IPD": ("C", "D"),
        "IRPS": ("R", "P", "S"),
        "IBS": ("A", "B"),
    }
    if game not in action_sets:
        raise ValueError(f"Unsupported game for runtime validation: {game_name}")

    from game.IBS.ibs_game import IteratedBattleOfSexesGame
    from game.IPD.ipd_game import IPDGame
    from game.IRPS.irps_game import IteratedRockPaperScissorsGame

    game_instance = {
        "IPD": IPDGame(rounds=20),
        "IRPS": IteratedRockPaperScissorsGame(rounds=20),
        "IBS": IteratedBattleOfSexesGame(rounds=20),
    }[game]

    # 同时覆盖空历史、短期反应、模式识别阈值和完整 base-round 长度。
    lengths = (0, 1, 3, 10, 20)
    actions = action_sets[game]
    for length in lengths:
        my_history = [actions[index % len(actions)] for index in range(length)]
        opp_history = [actions[(index + 1) % len(actions)] for index in range(length)]
        namespace: Dict[str, Any] = game_instance.get_execution_namespace()
        exec(code_text, namespace)
        function = namespace.get("strategy_function")
        try:
            action = function(my_history, opp_history, code_text, code_text)
        except Exception as exc:
            raise ValueError(
                f"{game} strategy failed dry-run at history length {length}: {exc}"
            ) from exc
        if action not in actions:
            raise ValueError(
                f"{game} strategy dry-run returned illegal action at history length {length}: {action!r}."
            )


def validate_coin_semantics(parsed: ast.Module) -> None:
    """Reject common COIN runtime errors before game.run_match()."""

    helper_names = {
        "find_my_position",
        "find_opponent_position",
        "find_coin_positions",
        "get_adjacent_positions",
    }
    forbidden_names = {"__builtins__", "__import__"}

    for node in ast.walk(parsed):
        if isinstance(node, ast.Name) and node.id in forbidden_names:
            raise ValueError(f"COIN strategy must not access {node.id}.")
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


def validate_coin_runtime(code_text: str) -> None:
    """Run sandboxed COIN calls across history branches before experiments."""

    from game.COIN.coin_game import CoinGame

    code_aware_probe = (
        "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    my_coin, opp_coin = find_coin_positions(state, 'A')\n"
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


def register_strategy_code(game: Game, code_id: str, code_text: str, game_name: str, label: str) -> str:
    """Compile and register strategy code in the shared PROGRAMS table."""

    validate_strategy_code(code_text, game_name)
    namespace = game.get_execution_namespace()
    exec(code_text, namespace)
    function = namespace.get("strategy_function")
    if not callable(function):
        raise ValueError("strategy_function is not callable after compilation.")
    PROGRAMS[code_id] = {"function": function, "code": code_text, "agent_label": label}
    return code_id


# ========== Fallback Strategies ==========

def fallback_strategy_code(game_name: str) -> str:
    """Return a safe fallback strategy for a game."""

    game = game_name.upper()
    if game == "COIN":
        return (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    my_pos = find_my_position(state, 'A')\n"
            "    my_coin, opp_coin = find_coin_positions(state, 'A')\n"
            "    if my_pos is None or my_coin is None:\n"
            "        return 'UP'\n"
            "    moves = get_adjacent_positions(my_pos)\n"
            "    best_move = 'UP'\n"
            "    best_dist = 999\n"
            "    for move, pos in moves.items():\n"
            "        dist = abs(pos[0] - my_coin[0]) + abs(pos[1] - my_coin[1])\n"
            "        if dist < best_dist:\n"
            "            best_dist = dist\n"
            "            best_move = move\n"
            "    return best_move\n"
        )
    action = {"IPD": "C", "IRPS": "R", "IBS": "A"}.get(game, "")
    return (
        "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
        f"    return {action!r}\n"
    )


def mock_strategy_code(game_name: str, method_name: str, opponent_name: str, meta_round: int) -> str:
    """Produce deterministic offline mock strategies with method-specific variation."""

    game = game_name.upper()
    method_bias = {
        "RHTP": 0,
        "HM": 1,
        "Reflexion": 3,
        "PlanReAct": 5,
        "LLM": 6,
    }.get(method_name, 0)
    turn = meta_round + method_bias

    if game == "IPD":
        if (
            "Always Defect" in opponent_name
            or "Deceptive" in opponent_name
            or "Greedy" in opponent_name
        ):
            switch_round_by_method = {
                "RHTP": 2,
                "HM": 3,
                "Reflexion": 4,
                "PlanReAct": 3,
            }
            switch_round = switch_round_by_method.get(method_name)
            action = "D" if switch_round is not None and meta_round >= switch_round else "C"
        elif "Grim" in opponent_name:
            action = "C"
        elif "Tit for Tat" in opponent_name:
            action = "C"
        else:
            action = "C"
        return (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            f"    return {action!r}\n"
        )

    if game == "IRPS":
        sequence = ["R", "P", "S"]
        if "Always Rock" in opponent_name:
            action = "P"
        elif "Rock Cycle" in opponent_name or "Pattern" in opponent_name:
            action = sequence[turn % 3]
        elif "Copy Last" in opponent_name and meta_round > 1:
            action = "P"
        else:
            action = sequence[method_bias % 3]
        return (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            f"    return {action!r}\n"
        )

    if game == "IBS":
        adaptive_methods = {"RHTP", "HM", "Reflexion", "PlanReAct"}
        if method_name in adaptive_methods and "Always B" in opponent_name:
            action = "B"
        elif method_name in adaptive_methods and "Always A" in opponent_name:
            action = "A"
        elif method_name in adaptive_methods and "Alternation" in opponent_name:
            action = "A" if meta_round % 2 else "B"
        elif method_name in adaptive_methods and "Human-like" in opponent_name:
            action = "B" if meta_round % 3 == 0 else "A"
        elif "Always B" in opponent_name:
            action = "B"
        elif "Always A" in opponent_name:
            action = "A"
        else:
            action = "A"
        return (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            f"    return {action!r}\n"
        )

    if game == "COIN":
        preferred = {
            "RHTP": "swing",
            "HM": "own",
            "Reflexion": "own",
            "PlanReAct": "own",
            "LLM": "any",
        }.get(method_name, "own")
        target_expr = "opp_coin if opp_coin is not None else my_coin" if preferred == "opp" else "my_coin"
        if preferred == "any":
            target_expr = "my_coin if my_coin is not None else opp_coin"
        if preferred == "swing":
            target_expr = "opp_coin if opp_coin is not None else my_coin"
        return (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    my_pos = find_my_position(state, 'A')\n"
            "    my_coin, opp_coin = find_coin_positions(state, 'A')\n"
            f"    target = {target_expr}\n"
            "    if my_pos is None or target is None:\n"
            "        return 'UP'\n"
            "    moves = get_adjacent_positions(my_pos)\n"
            "    best_move = 'UP'\n"
            "    best_score = -999\n"
            "    for move, pos in moves.items():\n"
            "        dist = abs(pos[0] - target[0]) + abs(pos[1] - target[1])\n"
            "        score = -dist\n"
            "        if my_coin is not None and pos == my_coin:\n"
            "            score += 1\n"
            "        if opp_coin is not None and pos == opp_coin:\n"
            "            score += 3\n"
            "        if score > best_score:\n"
            "            best_score = score\n"
            "            best_move = move\n"
            "    return best_move\n"
        )

    return fallback_strategy_code(game_name)


# ========== File Helpers ==========

def ensure_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
