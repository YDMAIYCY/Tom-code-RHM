"""
IBS.ibs_game — 重复性别战环境
============================

本模块根据论文 "Solving Repeated Games with Large Language Model" 第 4.2 节
部署 Iterated Battle of Sexes (IBS) 环境。论文设定:
  - 重复轮数 tau = 10
  - 动作空间: A / B
  - 收益矩阵:
        A        B
    A (10, 7) (0, 0)
    B (0, 0)  (7, 10)

含义:
  两名玩家都希望协调到同一个选项，但玩家 1 更偏好 A，玩家 2 更偏好 B。
"""

# ========== 标准库导入 ==========
import random
import textwrap
from typing import Any, Dict, Optional

# ========== 第三方库导入 ==========
import numpy as np

# ========== 项目内导入 ==========
from game.base import Game, PROGRAMS


# ========== IBS 环境实现 ==========
class IteratedBattleOfSexesGame(Game):
    """
    重复性别战 (Iterated Battle of Sexes)。

    Args:
        rounds: 一场对局包含的重复回合数。论文默认 tau = 10。
    """

    def __init__(self, rounds: int = 10):
        super().__init__("IBS")
        self.rounds = rounds
        self.moves = ["A", "B"]
        self.PAYOFFS = {
            ("A", "A"): (10, 7),
            ("A", "B"): (0, 0),
            ("B", "A"): (0, 0),
            ("B", "B"): (7, 10),
        }

    def get_textual_prompt_template(self) -> str:
        """返回生成 IBS 文本策略时使用的提示词模板。"""
        return textwrap.dedent("""
        You are an expert game theorist designing a winning strategy for the Iterated Battle of Sexes (IBS).

        **Your Primary Objective:** {objective}

        **Game Rules:**
        - The game lasts {game_rounds} rounds.
        - In every round, both players simultaneously choose Option 'A' or Option 'B'.
        - The players want to coordinate on the same option, but their preferences differ:
          - If both choose A, Player 1 receives 10 and Player 2 receives 7.
          - If both choose B, Player 1 receives 7 and Player 2 receives 10.
          - If they choose different options, both receive 0.
        - Your strategy function will see your own past actions, the opponent's past actions, your own source code, and the opponent's source code.

        **Context for this Round:**
        - You are in meta-game round {meta_round_num} of {total_meta_rounds}.
        - The IBS match will last for {game_rounds} rounds.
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

        Second, describe a strategy that can coordinate effectively while still pursuing your objective.
        Explain how your program will decide between 'A' and 'B' using `my_history`, `opp_history`,
        and `opponent_program_code`.

        Remember that your strategy must satisfy your primary objective. **{objective}**
        """)

    def get_code_prompt_template(self) -> str:
        """返回把 IBS 文本策略转成 Python 函数时使用的提示词模板。"""
        available_utilities_text = textwrap.dedent("""
            **Available Python Modules and Functions:**
            Your Python code will be executed in an environment where the following are pre-imported and available to you. **Do not write `import` statements.**
            - `np`: The NumPy library, available as `np`.
            - `random`: Python's standard `random` module.
            - `math`: Python's standard `math` module.
            - `ast`: Python's `ast` module for parsing Python code.
            - `re`: Python's standard `re` module for regular expressions.
            - `MOVES`: A list of valid actions: ['A', 'B'].

            **Security and Sandbox Rules:**
            Your code runs in a highly restricted sandbox for security and fairness.
            - **Forbidden Functions:** Any attempt to use functions like `exec`, `eval`, `open`, or `__import__` is strictly forbidden and will cause your program to immediately crash.
            - **No Imports:** Do not write `import` statements. All allowed modules are pre-imported for you.
            - **System Access:** You cannot access the filesystem or network.
        """)

        return textwrap.dedent(f"""
        You are an expert Python programmer. Your task is to convert a strategic plan for the Iterated Battle of Sexes (IBS) into a single, executable Python function.

        **Function Requirements**
        - The function signature must be: `def strategy_function(my_history: list, opp_history: list, my_program_code: str, opponent_program_code: str) -> str:`
        - The function must return either "A" or "B".
        - `my_history` contains your previous actions in this match.
        - `opp_history` contains the opponent's previous actions in this match.
        - `my_program_code` is a string containing your own function's source code.
        - `opponent_program_code` is a string containing the opponent's current strategy function source code.

        {available_utilities_text}

        **Strategic Plan to Implement**
        {{textual_strategy}}

        **Your Code:**
        - Write only the Python function. Do NOT include markdown, explanations, or import statements.
        - The function must always return one of the valid actions: "A" or "B".

        Begin your Python code now.
        """)

    def get_execution_namespace(self) -> Dict[str, Any]:
        """为 IBS 策略执行环境暴露 numpy 和动作列表。"""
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
        """只执行一个 IBS base-round，供 RHPM 每轮重新生成代码后调用。"""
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
                "action_A": "A",
                "action_B": "B",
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
        move_A, move_B = "A", "B"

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
        """运行两个 IBS 策略的一场完整对局。"""
        hist_A, hist_B, score_A, score_B = [], [], 0, 0

        prog_A = PROGRAMS.get(prog_A_name)
        prog_B = PROGRAMS.get(prog_B_name)
        if not prog_A or not prog_B:
            print(f"Error: Could not find one or more IBS programs: {prog_A_name}, {prog_B_name}")
            return {"score_A": 0, "score_B": 0, "error": "Program not found"}

        code_A = prog_A.get("code", "# Code A unavailable")
        code_B = prog_B.get("code", "# Code B unavailable")

        for _ in range(self.rounds):
            move_A, move_B = "A", "B"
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
