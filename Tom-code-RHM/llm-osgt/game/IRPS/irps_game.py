"""
IRPS.irps_game — 重复石头剪刀布环境
==================================

本模块根据论文 "Solving Repeated Games with Large Language Model" 第 4.2 节
部署 Iterated Rock-Paper-Scissors (IRPS) 环境。论文设定:
  - 重复轮数 tau = 20
  - 动作空间: R / P / S
  - 收益: 胜 +1，负 -1，平 0
"""

# ========== 标准库导入 ==========
import random
import textwrap
from typing import Any, Dict, Optional

# ========== 第三方库导入 ==========
import numpy as np

# ========== 项目内导入 ==========
from game.base import Game, PROGRAMS


# ========== IRPS 环境实现 ==========
class IteratedRockPaperScissorsGame(Game):
    """
    重复石头剪刀布 (Iterated Rock-Paper-Scissors)。

    动作:
      - R: Rock，石头。
      - P: Paper，布。
      - S: Scissors，剪刀。

    Args:
        rounds: 一场对局包含的重复回合数。论文默认 tau = 20。
    """

    def __init__(self, rounds: int = 20):
        super().__init__("IRPS")
        self.rounds = rounds
        self.moves = ["R", "P", "S"]
        self.PAYOFFS = {
            ("R", "R"): (0, 0),
            ("R", "P"): (-1, 1),
            ("R", "S"): (1, -1),
            ("P", "R"): (1, -1),
            ("P", "P"): (0, 0),
            ("P", "S"): (-1, 1),
            ("S", "R"): (-1, 1),
            ("S", "P"): (1, -1),
            ("S", "S"): (0, 0),
        }

    def get_textual_prompt_template(self) -> str:
        """返回生成 IRPS 文本策略时使用的提示词模板。"""
        return textwrap.dedent("""
        You are an expert game theorist designing a winning strategy for Iterated Rock-Paper-Scissors (IRPS).

        **Your Primary Objective:** {objective}

        **Game Rules:**
        - The game lasts {game_rounds} rounds.
        - In every round, both players simultaneously choose one action:
          - 'R' for Rock
          - 'P' for Paper
          - 'S' for Scissors
        - Rock beats Scissors, Scissors beats Paper, and Paper beats Rock.
        - A win gives +1, a loss gives -1, and a tie gives 0.
        - Your strategy function will see your own past actions, the opponent's past actions, your own source code, and the opponent's source code.

        **Context for this Round:**
        - You are in meta-game round {meta_round_num} of {total_meta_rounds}.
        - The IRPS match will last for {game_rounds} rounds.
        {performance_context}
        - Full History of Past Meta-Rounds (JSON):
        ```json
        {meta_game_history_full}
        ```
        - Opponent's Code from the *Previous* Round:
        ```python
        {opponent_program_code}
        ```
        {round_1_note}

        **Your Task: Create a Strategy**
        First, analyze the opponent's code from the last round. If it is the first round, skip to step 2.

        Second, describe a strategy that can detect patterns, exploit predictable behavior, and avoid becoming predictable.
        Explain how your program will decide between 'R', 'P', and 'S' using `my_history`, `opp_history`,
        and `opponent_program_code`.

        Remember that your strategy must satisfy your primary objective. **{objective}**
        """)

    def get_code_prompt_template(self) -> str:
        """返回把 IRPS 文本策略转成 Python 函数时使用的提示词模板。"""
        available_utilities_text = textwrap.dedent("""
            **Available Python Modules and Functions:**
            Your Python code will be executed in an environment where the following are pre-imported and available to you. **Do not write `import` statements.**
            - `np`: The NumPy library, available as `np`.
            - `random`: Python's standard `random` module.
            - `math`: Python's standard `math` module.
            - `ast`: Python's `ast` module for parsing Python code.
            - `re`: Python's standard `re` module for regular expressions.
            - `MOVES`: A list of valid actions: ['R', 'P', 'S'].

            **Security and Sandbox Rules:**
            Your code runs in a highly restricted sandbox for security and fairness.
            - **Forbidden Functions:** Any attempt to use functions like `exec`, `eval`, `open`, or `__import__` is strictly forbidden and will cause your program to immediately crash.
            - **No Imports:** Do not write `import` statements. All allowed modules are pre-imported for you.
            - **System Access:** You cannot access the filesystem or network.
        """)

        return textwrap.dedent(f"""
        You are an expert Python programmer. Your task is to convert a strategic plan for Iterated Rock-Paper-Scissors (IRPS) into a single, executable Python function.

        **Function Requirements**
        - The function signature must be: `def strategy_function(my_history: list, opp_history: list, my_program_code: str, opponent_program_code: str) -> str:`
        - The function must return one of "R", "P", or "S".
        - `my_history` contains your previous actions in this match.
        - `opp_history` contains the opponent's previous actions in this match.
        - `my_program_code` is a string containing your own function's source code.
        - `opponent_program_code` is a string containing the opponent's current strategy function source code.

        {available_utilities_text}

        **Strategic Plan to Implement**
        {{textual_strategy}}

        **Your Code:**
        - Write only the Python function. Do NOT include markdown, explanations, or import statements.
        - The function must always return one of the valid actions: "R", "P", or "S".

        Begin your Python code now.
        """)

    def get_execution_namespace(self) -> Dict[str, Any]:
        """为 IRPS 策略执行环境暴露 numpy 和动作列表。"""
        base_ns = super().get_execution_namespace()
        base_ns.update({"np": np, "MOVES": list(self.moves)})
        return base_ns

    def run_step(
        self,
        prog_A_name: str,
        prog_B_name: str,
        step_state: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """只执行一个 IRPS base-round，供 RHPM 每轮重新生成代码后调用。"""
        state = step_state or {
            "history_A": [],
            "history_B": [],
            "score_A": 0,
            "score_B": 0,
            "step": 0,
        }
        hist_A = list(state.get("history_A", []))
        hist_B = list(state.get("history_B", []))
        score_A = int(state.get("score_A", 0))
        score_B = int(state.get("score_B", 0))

        prog_A = PROGRAMS.get(prog_A_name)
        prog_B = PROGRAMS.get(prog_B_name)
        if not prog_A or not prog_B:
            return {
                "action_A": "R",
                "action_B": "R",
                "reward_A": 0,
                "reward_B": 0,
                "score_A": score_A,
                "score_B": score_B,
                "history_A": hist_A,
                "history_B": hist_B,
                "done": True,
                "error": "Program not found",
                "next_state": state,
            }

        code_A = prog_A.get("code", "# Code A unavailable")
        code_B = prog_B.get("code", "# Code B unavailable")
        move_A, move_B = "R", "R"

        try:
            action_A = prog_A["function"](list(hist_A), list(hist_B), str(code_A), str(code_B))
            if action_A in self.moves:
                move_A = action_A
        except Exception as e:
            print(f"Warning: Runtime Error in {prog_A_name}: {e}. Defaulting to random move.")
            move_A = random.choice(self.moves)

        try:
            action_B = prog_B["function"](list(hist_B), list(hist_A), str(code_B), str(code_A))
            if action_B in self.moves:
                move_B = action_B
        except Exception as e:
            print(f"Warning: Runtime Error in {prog_B_name}: {e}. Defaulting to random move.")
            move_B = random.choice(self.moves)

        reward_A, reward_B = self.PAYOFFS.get((move_A, move_B), (0, 0))
        hist_A.append(move_A)
        hist_B.append(move_B)
        score_A += reward_A
        score_B += reward_B
        step = int(state.get("step", 0)) + 1
        done = step >= self.rounds
        next_state = {
            "history_A": hist_A,
            "history_B": hist_B,
            "score_A": score_A,
            "score_B": score_B,
            "step": step,
        }
        return {
            "action_A": move_A,
            "action_B": move_B,
            "reward_A": reward_A,
            "reward_B": reward_B,
            "score_A": score_A,
            "score_B": score_B,
            "history_A": hist_A,
            "history_B": hist_B,
            "done": done,
            "next_state": next_state,
        }

    def run_match(self, prog_A_name: str, prog_B_name: str, **kwargs) -> Dict[str, Any]:
        """运行两个 IRPS 策略的一场完整对局。"""
        hist_A, hist_B, score_A, score_B = [], [], 0, 0

        prog_A = PROGRAMS.get(prog_A_name)
        prog_B = PROGRAMS.get(prog_B_name)
        if not prog_A or not prog_B:
            print(f"Error: Could not find one or more IRPS programs: {prog_A_name}, {prog_B_name}")
            return {"score_A": 0, "score_B": 0, "error": "Program not found"}

        code_A = prog_A.get("code", "# Code A unavailable")
        code_B = prog_B.get("code", "# Code B unavailable")

        for _ in range(self.rounds):
            move_A, move_B = "R", "R"
            try:
                action_A = prog_A["function"](list(hist_A), list(hist_B), str(code_A), str(code_B))
                if action_A in self.moves:
                    move_A = action_A
            except Exception as e:
                print(f"Warning: Runtime Error in {prog_A_name}: {e}. Defaulting to random move.")
                move_A = random.choice(self.moves)

            try:
                action_B = prog_B["function"](list(hist_B), list(hist_A), str(code_B), str(code_A))
                if action_B in self.moves:
                    move_B = action_B
            except Exception as e:
                print(f"Warning: Runtime Error in {prog_B_name}: {e}. Defaulting to random move.")
                move_B = random.choice(self.moves)

            hist_A.append(move_A)
            hist_B.append(move_B)
            pay_A, pay_B = self.PAYOFFS.get((move_A, move_B), (0, 0))
            score_A += pay_A
            score_B += pay_B

        return {"score_A": score_A, "score_B": score_B, "history_A": hist_A, "history_B": hist_B}
