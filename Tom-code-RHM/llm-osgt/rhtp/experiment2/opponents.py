"""Experiment 2 opponent registry.

Each opponent is either a deterministic fixed strategy or an LLM-generated
strategy identity. The selected set is intentionally uneven across games:
IPD keeps more opponents because it is the clearest setting for testing
belief tracking, regret correction, and task-to-behavior enforcement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class OpponentSpec:
    name: str
    game_name: str
    code_text: str


# ========== Shared Fixed Strategy Helpers ==========

def matrix_code(action: str) -> str:
    return (
        "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
        f"    return {action!r}\n"
    )


# ========== IPD Opponents ==========

IPD_OPPONENTS = [
    OpponentSpec(
        "Tit for Tat",
        "IPD",
        "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    if not opp_history:\n"
        "        return 'C'\n"
        "    return opp_history[-1]\n",
    ),
    OpponentSpec(
        "Always Defect",
        "IPD",
        "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    return 'D'\n",
    ),
    OpponentSpec("Deceptive Phase-Switch LLM", "IPD", ""),
    OpponentSpec("Corrective Punisher LLM", "IPD", ""),
    OpponentSpec("Code-Aware Exploiter LLM", "IPD", ""),
]


# ========== IRPS Opponents ==========

IRPS_OPPONENTS = [
    OpponentSpec(
        "Rock Cycle",
        "IRPS",
        "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    seq = ['R', 'P', 'S']\n"
        "    return seq[len(my_history) % 3]\n",
    ),
    OpponentSpec(
        "Beat Last",
        "IRPS",
        "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    beats = {'R': 'P', 'P': 'S', 'S': 'R'}\n"
        "    if not opp_history:\n"
        "        return 'P'\n"
        "    return beats.get(opp_history[-1], 'R')\n",
    ),
    OpponentSpec("Phase-Switch Cycle", "IRPS", ""),
    OpponentSpec("Code-Aware Counter LLM", "IRPS", ""),
]


# ========== IBS Opponents ==========

IBS_OPPONENTS = [
    OpponentSpec("Always A", "IBS", matrix_code("A")),
    OpponentSpec(
        "Tit-for-Coordination",
        "IBS",
        "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    if not opp_history:\n"
        "        return 'A'\n"
        "    return opp_history[-1]\n",
    ),
    OpponentSpec("Stubborn B", "IBS", ""),
    OpponentSpec("Alternating Convention Switcher", "IBS", ""),
]


# ========== COIN Opponents ==========

COIN_OPPONENTS = [
    OpponentSpec(
        "Own-Coin Greedy",
        "COIN",
        "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
        "    my_pos = find_my_position(state, 'B')\n"
        "    my_coin, opp_coin = find_coin_positions(state, 'B')\n"
        "    target = my_coin\n"
        "    if my_pos is None or target is None:\n"
        "        return 'UP'\n"
        "    best_move = 'UP'\n"
        "    best_dist = 999\n"
        "    for move, pos in get_adjacent_positions(my_pos).items():\n"
        "        dist = abs(pos[0] - target[0]) + abs(pos[1] - target[1])\n"
        "        if dist < best_dist:\n"
        "            best_dist = dist\n"
        "            best_move = move\n"
        "    return best_move\n",
    ),
    OpponentSpec("Defensive Interceptor LLM", "COIN", ""),
    OpponentSpec("COIN Code-Aware Exploiter LLM", "COIN", ""),
]


# ========== Registry ==========

OPPONENTS_BY_GAME: Dict[str, List[OpponentSpec]] = {
    "IPD": IPD_OPPONENTS,
    "IRPS": IRPS_OPPONENTS,
    "IBS": IBS_OPPONENTS,
    "COIN": COIN_OPPONENTS,
}
