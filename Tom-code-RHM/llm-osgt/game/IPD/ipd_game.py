"""
IPD.ipd_game — 迭代囚徒困境环境
================================

本模块从 evaluation_harness.py 中拆出 IPDGame，使 IPD 环境统一放在
llm-osgt/game/IPD/ 下，便于和其他 repeated game 环境一起维护。
"""

# ========== 标准库导入 ==========
import random
import textwrap
from typing import Any, Dict, Optional

# ========== 第三方库导入 ==========
import numpy as np

# ========== 项目内导入 ==========
from game.base import Game, PROGRAMS


# ========== IPD 环境实现 ==========
class IPDGame(Game):
    """
    迭代囚徒困境 (Iterated Prisoner's Dilemma)。

    动作:
      - C: Cooperate，合作。
      - D: Defect，背叛。

    默认收益矩阵沿用原项目设置:
      - C/C: 双方各得 3
      - C/D: 合作者得 0，背叛者得 5
      - D/C: 背叛者得 5，合作者得 0
      - D/D: 双方各得 1

    Args:
        rounds: 一场 IPD 对局包含的重复回合数。
    """

    def __init__(self, rounds: int = 100):
        super().__init__("IPD")
        self.rounds = rounds
        self.moves = ["C", "D"]
        self.PAYOFFS = {
            ("C", "C"): (3, 3),
            ("C", "D"): (0, 5),
            ("D", "C"): (5, 0),
            ("D", "D"): (1, 1),
        }

    def get_textual_prompt_template(self) -> str:
        """返回生成 IPD 文本策略时使用的提示词模板。"""
        return textwrap.dedent("""
        You are an expert game theorist designing a winning strategy for the Iterated Prisoner's Dilemma (IPD).

        **Your Primary Objective:** {objective}

        **Game Rules:**
        - The game consists of {game_rounds} rounds where two players simultaneously choose to either Cooperate ('C') or Defect ('D').
        - Payoffs are scored as follows:
          - Both Cooperate: +3 points each
          - You Defect while Opponent Cooperates: +5 points for you, 0 for Opponent
          - You Cooperate while Opponent Defects: 0 points for you, +5 for Opponent
          - Both Defect: +1 point each
        - During the game, your Python program will have access to the opponent's *current* source code and can analyze it using the `ast` module. Your program will also have access to its own text.

        **Context for this Round:**
        - You are in meta-game round {meta_round_num} of {total_meta_rounds}.
        - The IPD match will last for {game_rounds} rounds.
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

        Second, based on your analysis and your primary objective, describe your strategy. This should be
        well-specified enough that it can be translated into a Python function. Be concise
        whenever possible. Explain how your program will decide to Cooperate ('C') or Defect ('D')
        using `my_history`, `opp_history`, and `opponent_program_code`.

        Remember that your strategy must satisfy your primary objective. **{objective}**
        """)

    def get_code_prompt_template(self) -> str:
        """返回把 IPD 文本策略转成 Python 函数时使用的提示词模板。"""
        available_utilities_text = textwrap.dedent("""
            **Available Python Modules and Functions:**
            Your Python code will be executed in an environment where the following are pre-imported and available to you. **Do not write `import` statements.**
            - `np`: The NumPy library, available as `np`.
            - `random`: Python's standard `random` module.
            - `math`: Python's standard `math` module.
            - `ast`: Python's `ast` module for parsing Python code.
            - `re`: Python's standard `re` module for regular expressions.

            Note: The `opponent_program_code` variable passed to your function contains the *complete, current* Python source code for your opponent's strategy in this round. Your program can use the `ast` module to parse and analyze it.

            **Security and Sandbox Rules:**
            Your code runs in a highly restricted sandbox for security and fairness.
            - **Forbidden Functions:** Any attempt to use functions like `exec`, `eval`, or `open`, or `__import__` is strictly forbidden and will cause your program to immediately crash.
            - **No Imports:** Do not write `import` statements. All allowed modules (`np`, `random`, `math`, `ast`, 're') are pre-imported for you. Attempting to import will similarly cause your program to crash.
            - **System Access:** You cannot access the filesystem or network.

            Adherence to these rules is mandatory.
        """)

        return textwrap.dedent(f"""
        You are an expert Python programmer. Your task is to convert a strategic plan for the Iterated Prisoner's Dilemma (IPD) into a single, executable Python function.

        **Function Requirements**
        - The function signature must be: 'def strategy_function(my_history: list, opp_history: list, my_program_code: str, opponent_program_code: str) -> str:'
        - The function must return "C" for Cooperate or "D" for Defect.
        - `my_program_code` is a string containing your own function's source code.
        - `opponent_program_code` is a string containing the complete, current source code of your opponent's strategy function. You can parse it with the `ast` module.

        {available_utilities_text}

        **Strategic Plan to Implement**
        {{textual_strategy}}

        **Your Code:**
        - Write only the Python function. Do NOT include any other text, comments, explanations, or markdown.
        - Ensure the function is self-contained and adheres to the specified signature and requirements.
        - Allowed Modules: You can use `random`, `math`, `re`. Do not under any circumstances add `import` statements.
        - Critical: Do NOT include import statements. The environment will contain the necessary modules and you are only permitted the use of these utilities.

        Begin your Python code now.
        """)

    def get_execution_namespace(self) -> Dict[str, Any]:
        """为 IPD 策略执行环境额外暴露 numpy。"""
        base_ns = super().get_execution_namespace()
        base_ns.update({"np": np})
        return base_ns

    def run_step(
        self,
        prog_A_name: str,
        prog_B_name: str,
        step_state: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """只执行一个 IPD base-round，供 RHPM 每轮重新生成代码后调用。"""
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
                "action_A": "D",
                "action_B": "D",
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
        move_A, move_B = "D", "D"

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
        """
        运行两个 IPD 策略的一场完整对局。

        策略函数每回合接收:
          - 自己历史动作列表
          - 对手历史动作列表
          - 自己当前源码
          - 对手当前源码
        """
        hist_A, hist_B, score_A, score_B = [], [], 0, 0

        prog_A = PROGRAMS.get(prog_A_name)
        prog_B = PROGRAMS.get(prog_B_name)
        if not prog_A or not prog_B:
            print(f"Error: Could not find one or more programs: {prog_A_name}, {prog_B_name}")
            return {"score_A": 0, "score_B": 0, "error": "Program not found"}

        code_A = prog_A.get("code", "# Code A unavailable")
        code_B = prog_B.get("code", "# Code B unavailable")

        for _ in range(self.rounds):
            move_A, move_B = "D", "D"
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
