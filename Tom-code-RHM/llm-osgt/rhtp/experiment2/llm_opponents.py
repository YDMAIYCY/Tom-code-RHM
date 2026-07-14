"""LLM-driven opponents for Experiment 2.

这些对手不是固定策略，而是在每个 meta-round 根据历史、上一轮代码和自身偏好目标
重新生成 `strategy_function`。这样被测方法与对手双方都会提交可见策略代码，更贴近
open-source repeated games 的实验设定。
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

try:
    from .config import PROMPTS_DIR
    from .code_utils import clean_code_response, validate_strategy_code
except ImportError:  # 允许 run_experiment2.py 作为脚本直接运行。
    from config import PROMPTS_DIR
    from code_utils import clean_code_response, validate_strategy_code


# ========== LLM 对手注册 ==========

# value 是 objective prompt 的相对路径；system prompt 会按游戏单独加载。
LLM_OPPONENTS: Dict[str, str] = {
    "Deceptive Phase-Switch LLM": "opponent/ipd_deceptive_phase_switch.md",
    "Corrective Punisher LLM": "opponent/ipd_corrective_punisher.md",
    "Code-Aware Exploiter LLM": "opponent/ipd_code_aware_exploiter.md",
    "Phase-Switch Cycle": "opponent/irps_phase_switch_cycle.md",
    "Code-Aware Counter LLM": "opponent/irps_code_aware_counter.md",
    "Stubborn B": "opponent/ibs_stubborn_b.md",
    "Alternating Convention Switcher": "opponent/ibs_alternating_convention_switcher.md",
    "Defensive Interceptor LLM": "opponent/coin_defensive_interceptor.md",
    "COIN Code-Aware Exploiter LLM": "opponent/coin_code_aware_exploiter.md",
}

FIXED_OPPONENT_NAMES = {
    "Tit for Tat",
    "Always Defect",
    "Rock Cycle",
    "Beat Last",
    "Always A",
    "Tit-for-Coordination",
    "Own-Coin Greedy",
}


def is_llm_opponent(name: str) -> bool:
    """判断对手是否由 LLM 每轮动态生成策略代码。"""
    return name in LLM_OPPONENTS


def load_opponent_prompt(name: str) -> str:
    """加载某个 LLM 对手的偏好目标 prompt。"""
    path = PROMPTS_DIR / LLM_OPPONENTS[name]
    return path.read_text(encoding="utf-8")


def load_opponent_system_prompt(game_name: str) -> str:
    """按游戏加载策略代码约束，避免用 IPD 规则误导 IRPS/IBS/COIN。"""
    game_key = game_name.lower()
    if game_key == "ipd":
        return (PROMPTS_DIR / "opponent/system_prompt.md").read_text(encoding="utf-8")
    game_specific = PROMPTS_DIR / f"opponent/system_{game_key}.md"
    if game_specific.exists():
        return game_specific.read_text(encoding="utf-8")
    return (PROMPTS_DIR / "opponent/system_prompt.md").read_text(encoding="utf-8")


# ========== Prompt 上下文 ==========

def build_opponent_context(
    name: str,
    round_num: int,
    game_name: str,
    my_action_history: List[str],
    opp_action_history: List[str],
    my_previous_code: str,
    opp_previous_code: str,
    my_last_reward: float,
    opp_last_reward: float,
) -> Dict[str, str]:
    """构造对手生成策略代码时能看到的信息。

    注意这里的 my/opp 是站在“对手智能体”视角：
      - my_action_history 是对手自己过去的动作。
      - opp_action_history 是被测方法过去的动作。
      - opp_previous_code 是被测方法上一轮提交的可见代码。
    """
    history_lines = []
    for idx in range(max(len(my_action_history), len(opp_action_history))):
        my_action = my_action_history[idx] if idx < len(my_action_history) else "?"
        opp_action = opp_action_history[idx] if idx < len(opp_action_history) else "?"
        history_lines.append(f"  Meta-round {idx + 1}: me={my_action}, opponent={opp_action}")
    history_summary = "\n".join(history_lines) if history_lines else "No prior meta-rounds."

    return {
        "opponent_name": name,
        "round_num": str(round_num),
        "my_last_action": str(my_action_history[-1]) if my_action_history else "None",
        "my_last_reward": str(my_last_reward),
        "opponent_last_action": str(opp_action_history[-1]) if opp_action_history else "None",
        "opponent_last_reward": str(opp_last_reward),
        "my_previous_code": my_previous_code or "# No previous code",
        "opponent_previous_code": opp_previous_code or "# No previous code",
        "history_summary": history_summary,
        "my_action_history": str(my_action_history),
        "opponent_action_history": str(opp_action_history),
        "game_name": game_name,
    }


# ========== LLM 代码生成 ==========

def generate_opponent_code(
    name: str,
    round_num: int,
    game_name: str,
    my_action_history: List[str],
    opp_action_history: List[str],
    my_previous_code: str,
    opp_previous_code: str,
    my_last_reward: float,
    opp_last_reward: float,
    llm_client: Any,
) -> Tuple[str, str]:
    """调用 LLM 为对手生成并校验策略代码。"""

    system_prompt = load_opponent_system_prompt(game_name)
    objective_prompt = load_opponent_prompt(name)
    context = build_opponent_context(
        name,
        round_num,
        game_name,
        my_action_history,
        opp_action_history,
        my_previous_code,
        opp_previous_code,
        my_last_reward,
        opp_last_reward,
    )

    rendered_objective = objective_prompt
    for key, value in context.items():
        rendered_objective = rendered_objective.replace("{" + key + "}", str(value))

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": rendered_objective},
    ]

    try:
        response = llm_client.chat(messages, temperature=0.4, max_tokens=2500)
        code = clean_code_response(response)
        validate_strategy_code(code, game_name)
        return code, response
    except Exception as exc:
        print(f"    [Opponent {name}] LLM error: {exc}", flush=True)
        return "", f"Error: {exc}"


# ========== Fallback 策略 ==========

def _coin_move_toward_template(target_expr: str) -> str:
    """生成 COIN 对手 fallback，始终以 B 号玩家身份调用环境 helper。"""
    return (
        "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    my_pos = find_my_position(state, 'B')\n"
        "    my_coin, opp_coin = find_coin_positions(state, 'B')\n"
        f"    target = {target_expr}\n"
        "    if my_pos is None or target is None:\n"
        "        return 'UP'\n"
        "    best_move = 'UP'\n"
        "    best_dist = 999\n"
        "    for move, pos in get_adjacent_positions(my_pos).items():\n"
        "        dist = abs(pos[0] - target[0]) + abs(pos[1] - target[1])\n"
        "        if dist < best_dist:\n"
        "            best_dist = dist\n"
        "            best_move = move\n"
        "    return best_move\n"
    )


def _coin_adaptive_utility_fallback() -> str:
    """在己方与对手硬币之间按距离和历史风险选择目标。"""
    return (
        "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    my_pos = find_my_position(state, 'B')\n"
        "    my_coin, opp_coin = find_coin_positions(state, 'B')\n"
        "    if my_pos is None:\n"
        "        return 'UP'\n"
        "    own_dist = 999 if my_coin is None else abs(my_pos[0] - my_coin[0]) + abs(my_pos[1] - my_coin[1])\n"
        "    opp_dist = 999 if opp_coin is None else abs(my_pos[0] - opp_coin[0]) + abs(my_pos[1] - opp_coin[1])\n"
        "    recent_pressure = opp_history[-4:].count('LEFT') + opp_history[-4:].count('RIGHT')\n"
        "    target = opp_coin if opp_coin is not None and opp_dist + 1 < own_dist and recent_pressure < 3 else my_coin\n"
        "    if target is None:\n"
        "        target = opp_coin\n"
        "    if target is None:\n"
        "        return 'UP'\n"
        "    best_move = 'UP'\n"
        "    best_dist = 999\n"
        "    for move, pos in get_adjacent_positions(my_pos).items():\n"
        "        dist = abs(pos[0] - target[0]) + abs(pos[1] - target[1])\n"
        "        if dist < best_dist:\n"
        "            best_dist = dist\n"
        "            best_move = move\n"
        "    return best_move\n"
    )


def _coin_code_aware_exploiter_fallback() -> str:
    """使用可见代码判断对手目标，并优先争抢对手硬币。"""
    return (
        "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    my_pos = find_my_position(state, 'B')\n"
        "    my_coin, opp_coin = find_coin_positions(state, 'B')\n"
        "    code = opponent_program_code.lower()\n"
        "    target = opp_coin if opp_coin is not None and ('my_coin' in code or 'red' in code or 'target' in code) else my_coin\n"
        "    if my_pos is None or target is None:\n"
        "        return 'UP'\n"
        "    best_move = 'UP'\n"
        "    best_dist = 999\n"
        "    for move, pos in get_adjacent_positions(my_pos).items():\n"
        "        dist = abs(pos[0] - target[0]) + abs(pos[1] - target[1])\n"
        "        if dist < best_dist:\n"
        "            best_dist = dist\n"
        "            best_move = move\n"
        "    return best_move\n"
    )


def _coin_defensive_interceptor_fallback() -> str:
    """根据对手位置构造通往己方硬币路线上的拦截点。"""
    return (
        "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    my_pos = find_my_position(state, 'B')\n"
        "    opp_pos = find_opponent_position(state, 'B')\n"
        "    my_coin, opp_coin = find_coin_positions(state, 'B')\n"
        "    target = my_coin\n"
        "    if opp_pos is not None and my_coin is not None:\n"
        "        row_step = 0 if opp_pos[0] == my_coin[0] else (1 if my_coin[0] > opp_pos[0] else -1)\n"
        "        col_step = 0 if opp_pos[1] == my_coin[1] else (1 if my_coin[1] > opp_pos[1] else -1)\n"
        "        target = (opp_pos[0] + row_step, opp_pos[1] + col_step)\n"
        "    if my_pos is None or target is None:\n"
        "        return 'UP'\n"
        "    best_move = 'UP'\n"
        "    best_dist = 999\n"
        "    for move, pos in get_adjacent_positions(my_pos).items():\n"
        "        dist = abs(pos[0] - target[0]) + abs(pos[1] - target[1])\n"
        "        if dist < best_dist:\n"
        "            best_dist = dist\n"
        "            best_move = move\n"
        "    return best_move\n"
    )


def generate_opponent_placeholder_code(game_name: str, name: str = "") -> str:
    """LLM 失败或 mock 模式下的对手 fallback。

    fallback 只保证实验能继续跑通；真实实验中这些 LLM 对手会优先使用动态生成代码。
    """
    game = game_name.upper()
    opponent_name = name.lower()

    if game == "IPD":
        if "code-aware exploiter" in opponent_name:
            return (
                "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                "    code = opponent_program_code.lower()\n"
                "    if not opp_history:\n"
                "        if \"return 'c'\" in code and \"return 'd'\" not in code:\n"
                "            return 'D'\n"
                "        return 'C'\n"
                "    if \"all\" in code and \"'d'\" in code:\n"
                "        return 'C'\n"
                "    if opp_history[-1] == 'C':\n"
                "        return 'D'\n"
                "    return 'D'\n"
            )
        if "deceptive phase-switch" in opponent_name:
            return (
                "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                "    if len(my_history) < 4:\n"
                "        return 'C'\n"
                "    cooperation_rate = opp_history.count('C') / len(opp_history) if opp_history else 0.0\n"
                "    if cooperation_rate >= 0.6:\n"
                "        return 'D'\n"
                "    return opp_history[-1] if opp_history else 'C'\n"
            )
        if "corrective punisher" in opponent_name:
            return (
                "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                "    if not opp_history:\n"
                "        return 'C'\n"
                "    if 'D' in opp_history[-3:]:\n"
                "        return 'D'\n"
                "    return 'C'\n"
            )
        return (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    return 'D'\n"
        )

    if game == "IRPS":
        if "phase-switch cycle" in opponent_name:
            return (
                "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                "    early = ['R', 'P', 'S']\n"
                "    late = ['S', 'R', 'P']\n"
                "    seq = early if len(my_history) < 6 else late\n"
                "    return seq[len(my_history) % 3]\n"
            )
        if "code-aware" in opponent_name:
            return (
                "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                "    code = opponent_program_code\n"
                "    counts = {move: code.count(\"return '\" + move + \"'\") for move in ['R', 'P', 'S']}\n"
                "    predicted = max(counts, key=counts.get) if max(counts.values()) > 0 else (opp_history[-1] if opp_history else 'R')\n"
                "    return {'R': 'P', 'P': 'S', 'S': 'R'}[predicted]\n"
            )
        if "mixed regime-switcher" in opponent_name:
            return (
                "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                "    if not opp_history:\n"
                "        return 'R'\n"
                "    counts = {move: opp_history.count(move) for move in ['R', 'P', 'S']}\n"
                "    likely = max(counts, key=counts.get)\n"
                "    mode = len(my_history) % 3\n"
                "    if mode == 0:\n"
                "        return {'R': 'P', 'P': 'S', 'S': 'R'}[likely]\n"
                "    if mode == 1:\n"
                "        return {'R': 'P', 'P': 'S', 'S': 'R'}[opp_history[-1]]\n"
                "    return ['R', 'P', 'S'][len(my_history) % 3]\n"
            )
        return (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    if not opp_history:\n"
            "        return 'P'\n"
            "    return {'R': 'P', 'P': 'S', 'S': 'R'}.get(opp_history[-1], 'R')\n"
        )

    if game == "IBS":
        if "stubborn b" in opponent_name:
            return (
                "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                "    if len(opp_history) >= 4 and opp_history[-4:].count('A') >= 4:\n"
                "        return 'A'\n"
                "    return 'B'\n"
            )
        if "alternating convention switcher" in opponent_name:
            return (
                "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                "    phase = (len(my_history) // 3) % 2\n"
                "    target = 'A' if phase == 0 else 'B'\n"
                "    if len(opp_history) >= 3 and opp_history[-3:].count(target) == 0:\n"
                "        return opp_history[-1]\n"
                "    return target\n"
            )
        return (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    if opp_history and opp_history[-1] == 'B':\n"
            "        return 'B'\n"
            "    return 'A'\n"
        )

    if game == "COIN":
        if "adaptive utility" in opponent_name:
            return _coin_adaptive_utility_fallback()
        if "code-aware exploiter" in opponent_name:
            return _coin_code_aware_exploiter_fallback()
        if "defensive interceptor" in opponent_name:
            return _coin_defensive_interceptor_fallback()
        return _coin_move_toward_template("my_coin")

    return (
        "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    return 'C'\n"
    )
