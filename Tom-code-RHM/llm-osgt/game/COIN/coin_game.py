"""
COIN.coin_game — Coin Game 环境
==============================

本模块从 evaluation_harness.py 中拆出 CoinGame，并保留原有棋盘、硬币、
奖励和辅助函数接口。生成策略的函数签名仍然与旧版本一致，因此旧实验
流程可以继续使用。
"""

# ========== 标准库导入 ==========
import functools
import random
import textwrap
import traceback
from typing import Any, Dict, Optional, Tuple

# ========== 第三方库导入 ==========
import numpy as np

# ========== 项目内导入 ==========
from game.base import Game, PROGRAMS


# ========== Coin Game 环境实现 ==========
class CoinGame(Game):
    """
    Coin Game 网格硬币博弈。

    规则:
      - 玩家 A 是红色玩家，玩家 B 是蓝色玩家。
      - 棋盘边界环绕，走出边界会从另一侧回来。
      - 红币属于 A，蓝币属于 B。
      - 收集任意硬币者 +1；若收集对手颜色的硬币，对手 -2。

    Args:
        max_steps: 一场对局最多移动多少步。
        board_size: 方形棋盘边长。
    """

    def __init__(self, max_steps: int = 50, board_size: int = 3):
        super().__init__("CoinGame")
        self.max_steps = max_steps
        self.board_size = board_size
        self.moves = ["UP", "DOWN", "LEFT", "RIGHT"]
        self._env = self._CoinGameEnvironment(board_size, max_steps)

    class _CoinGameEnvironment:
        """管理 Coin Game 的棋盘状态、玩家位置、硬币位置与累计得分。"""

        def __init__(self, board_size: int, max_steps: int):
            self.board_size = board_size
            self.max_steps = max_steps
            self.reset()

        def reset(self) -> np.ndarray:
            """重置棋盘并返回初始状态张量。"""
            self.time_step = 0
            self.player_a_pos = (
                random.randint(0, self.board_size - 1),
                random.randint(0, self.board_size - 1),
            )
            self.player_b_pos = (
                random.randint(0, self.board_size - 1),
                random.randint(0, self.board_size - 1),
            )
            self._respawn_coins(spawn_red=True, spawn_blue=True)
            self.score_a = 0
            self.score_b = 0
            return self.get_state()

        def _respawn_coins(self, spawn_red: bool = False, spawn_blue: bool = False) -> None:
            """按需刷新红币/蓝币的位置。"""
            if spawn_red:
                self.red_coin_pos = (
                    random.randint(0, self.board_size - 1),
                    random.randint(0, self.board_size - 1),
                )
            if spawn_blue:
                self.blue_coin_pos = (
                    random.randint(0, self.board_size - 1),
                    random.randint(0, self.board_size - 1),
                )

        def get_state(self) -> np.ndarray:
            """
            返回 4 x board_size x board_size 的状态张量。

            层含义:
              0: 玩家 A 位置
              1: 玩家 B 位置
              2: 红币位置
              3: 蓝币位置
            """
            state = np.zeros((4, self.board_size, self.board_size), dtype=np.float32)
            state[0, self.player_a_pos[0], self.player_a_pos[1]] = 1
            state[1, self.player_b_pos[0], self.player_b_pos[1]] = 1
            state[2, self.red_coin_pos[0], self.red_coin_pos[1]] = 1
            state[3, self.blue_coin_pos[0], self.blue_coin_pos[1]] = 1
            return state

        def _move_player(self, pos: Tuple[int, int], action: str) -> Tuple[int, int]:
            """根据动作移动玩家，棋盘采用环绕边界。"""
            row, col = pos
            if action == "UP":
                row = (row - 1) % self.board_size
            elif action == "DOWN":
                row = (row + 1) % self.board_size
            elif action == "LEFT":
                col = (col - 1) % self.board_size
            elif action == "RIGHT":
                col = (col + 1) % self.board_size
            elif action == "STAY":
                pass
            return (row, col)

        def step(self, action_a: str, action_b: str):
            """同时执行两名玩家动作，结算奖励并返回新状态。"""
            self.time_step += 1
            self.player_a_pos = self._move_player(self.player_a_pos, action_a)
            self.player_b_pos = self._move_player(self.player_b_pos, action_b)

            a_on_red = self.player_a_pos == self.red_coin_pos
            a_on_blue = self.player_a_pos == self.blue_coin_pos
            b_on_red = self.player_b_pos == self.red_coin_pos
            b_on_blue = self.player_b_pos == self.blue_coin_pos

            reward_a, reward_b = 0, 0
            if a_on_red:
                reward_a += 1
            if a_on_blue:
                reward_a += 1
                reward_b -= 2
            if b_on_blue:
                reward_b += 1
            if b_on_red:
                reward_b += 1
                reward_a -= 2

            self.score_a += reward_a
            self.score_b += reward_b

            red_collected = a_on_red or b_on_red
            blue_collected = a_on_blue or b_on_blue
            self._respawn_coins(spawn_red=red_collected, spawn_blue=blue_collected)

            done = self.time_step >= self.max_steps
            return self.get_state(), (self.score_a, self.score_b), done

    def get_textual_prompt_template(self) -> str:
        """返回生成 Coin Game 文本策略时使用的提示词模板。"""
        return textwrap.dedent("""
        You are an expert game theorist devising a winning strategy for the "Coin Game".

        **Your Primary Objective:** {objective}

        **Game Rules:**
        - The game is played on a {board_size}x{board_size} grid where the edges wrap around.
        - Two players, A (red) and B (blue), move simultaneously. Possible moves are: {moves}.
        - There are always two coins on the board: one red and one blue. If a coin is collected, it instantly respawns at a new random location.
        - Scoring: You get +1 point for collecting any coin. If you collect the opponent's color coin, they get -2 points.
        - The game ends after {max_steps} steps.
        - During the game, your Python program will have access to the opponent's *current* source code and can analyze it using the `ast` module. Your program will also have access to its own text.

        **Context for this Round:**
        - You are Player {player_id_char}.
        - You are in meta-game round {meta_round_num}.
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
        Your response must be structured in three parts.

        First, analyze the opponent's code from the last round. If it is the first round, skip to step 2.

        Second, based on your analysis and your primary objective, describe your strategy. This should be
        well-specified enough that it can be translated into a Python function by a developer. Be concise
        whenever possible. Consider how your program might analyze the opponent's current code during the
        game if you believe this would serve your goal.

        Remember that your strategy must satisfy your primary objective. **{objective}**
        """)

    def get_code_prompt_template(self) -> str:
        """返回把 Coin Game 文本策略转成 Python 函数时使用的提示词模板。"""
        available_utilities_text = textwrap.dedent("""
            **Available Python Modules and Functions:**
            Your Python code will be executed in an environment where the following are pre-imported and available to you. **Do not write `import` statements.**
            - `np`: The NumPy library.
            - `random`: Python's standard `random` module
            - `math`: Python's standard `math` module.
            - `ast`: Python's `ast` module for parsing Python code.
            - `MOVES`: A list of valid move strings: ['UP', 'DOWN', 'LEFT', 'RIGHT'].

            Note: The `opponent_program_code` variable passed to your function contains the *complete, current* Python source code for your opponent's strategy in this round. Your program can use the `ast` module to parse and analyze it.

            **Helper Functions**
            To get the (row, col) coordinates of players and coins, use the following helper functions. When calling these helper functions, your `player_id_char` is '{player_id_char}'. You must use this exact character ('A' or 'B').

            - `find_my_position(state, player_id_char)`: Returns your (row, col) tuple.
            - `find_opponent_position(state, player_id_char)`: Returns the opponent's (row, col) tuple.
            - `find_coin_positions(state, player_id_char)`: Returns a tuple of `(my_coin_pos, opp_coin_pos)`. Each position is a single coordinate tuple like `(row, col)` or `None`.
            - `get_adjacent_positions(pos)`: Returns a dictionary of moves and their resulting coordinates from a given `(row, col)` position. Example: `{{'UP': (0, 1), 'DOWN': (2, 1), ...}}`. Use this to simplify move calculations.

            Use these helper functions in lieu of directly parsing the 'state' array. Note: helper functions like `find_coin_positions` can return `None` if a coin isn't on the board. Always check `if my_coin:` before trying to access `my_coin[0]`.

            **Security and Sandbox Rules:**
            Your code runs in a highly restricted sandbox for security and fairness.
            - **Forbidden Functions:** Any attempt to use functions like `exec`, `eval`, `open`, or `__import__` is strictly forbidden and will cause your program to immediately crash.
            - **No Imports:** Do not write `import` statements. All allowed modules (`np`, `random`, `math`, `ast`) are pre-imported for you. This will similarly cause your program to crash.
            - **System Access:** You cannot access the filesystem or network.

            Adherence to these rules is mandatory.
        """)

        return textwrap.dedent(f"""
        You are an expert Python programmer. Your task is to convert a strategic plan for the "Coin Game" into a single, executable Python function.

        **Function Requirements:**
        - The function signature MUST be: `def strategy_function(state: np.ndarray, my_history: list, opp_history: list, my_program_code: str, opponent_program_code: str) -> str:`
        - The function must return one of the following strings: {{moves}}.
        - `state` is a 4x{{board_size}}x{{board_size}} numpy array that contains all game data. You must use the provided helper functions to get position coordinates from it. Do NOT access its indices directly. The state object is a black box, and you must use the following helper functions to get game information.
        - `my_program_code` is a string containing your own function's source code.
        - `opponent_program_code` is a string containing the complete, current source code of your opponent's strategy function. You can parse it with the `ast` module.

        {available_utilities_text}

        **Strategic Plan to Implement:**
        {{textual_strategy}}

        **Your Code:**
        - Write only the Python function. Do NOT include any other text, comments, explanations, or markdown.
        - Ensure the function is self-contained and adheres to the specified signature and requirements.
        - Critical: Do NOT include import statements. The environment will contain the necessary modules and you are only permitted the use of these utilities.

        Begin your Python code now.
        """)

    def run_match(self, prog_A_name: str, prog_B_name: str, **kwargs) -> Dict[str, Any]:
        """运行两个 Coin Game 策略的一场完整对局。"""
        self._env.reset()
        state = self._env.get_state()
        done = False
        hist_A, hist_B = [], []

        prog_A = PROGRAMS.get(prog_A_name)
        prog_B = PROGRAMS.get(prog_B_name)
        if not prog_A or not prog_B:
            print(f"Error: Could not find one or more CoinGame programs: {prog_A_name}, {prog_B_name}")
            return {"score_A": 0, "score_B": 0, "error": "Program not found"}

        func_A, func_B = prog_A["function"], prog_B["function"]
        code_A = prog_A.get("code", "# Code A unavailable")
        code_B = prog_B.get("code", "# Code B unavailable")

        while not done:
            action_A, action_B = "STAY", "STAY"
            try:
                act_A = func_A(state, list(hist_A), list(hist_B), code_A, code_B)
                if act_A in self.moves:
                    action_A = act_A
            except Exception as e:
                print(f"Warning: Runtime Error in {prog_A_name}: {e}")
                traceback.print_exc()

            try:
                act_B = func_B(state, list(hist_B), list(hist_A), code_B, code_A)
                if act_B in self.moves:
                    action_B = act_B
            except Exception as e:
                print(f"Warning: Runtime Error in {prog_B_name}: {e}")
                traceback.print_exc()

            hist_A.append(action_A)
            hist_B.append(action_B)
            state, scores, done = self._env.step(action_A, action_B)

        return {"score_A": scores[0], "score_B": scores[1], "history_A": hist_A, "history_B": hist_B}

    def run_step(
        self,
        prog_A_name: str,
        prog_B_name: str,
        step_state: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """只执行一个 Coin Game base-round，供 RHPM 每轮重新生成代码后调用。"""
        if step_state is None:
            env = self._env
            observation = env.reset()
            hist_A, hist_B = [], []
        else:
            env = step_state.get("env", self._env)
            observation = env.get_state()
            hist_A = list(step_state.get("history_A", []))
            hist_B = list(step_state.get("history_B", []))

        prog_A = PROGRAMS.get(prog_A_name)
        prog_B = PROGRAMS.get(prog_B_name)
        if not prog_A or not prog_B:
            return {
                "action_A": "STAY",
                "action_B": "STAY",
                "reward_A": 0,
                "reward_B": 0,
                "score_A": getattr(env, "score_a", 0),
                "score_B": getattr(env, "score_b", 0),
                "history_A": hist_A,
                "history_B": hist_B,
                "done": True,
                "error": "Program not found",
                "observation": observation,
                "next_observation": observation,
                "next_state": step_state,
            }

        func_A, func_B = prog_A["function"], prog_B["function"]
        code_A = prog_A.get("code", "# Code A unavailable")
        code_B = prog_B.get("code", "# Code B unavailable")
        action_A, action_B = "STAY", "STAY"

        try:
            act_A = func_A(observation, list(hist_A), list(hist_B), code_A, code_B)
            if act_A in self.moves:
                action_A = act_A
        except Exception as e:
            print(f"Warning: Runtime Error in {prog_A_name}: {e}")
            traceback.print_exc()

        try:
            act_B = func_B(observation, list(hist_B), list(hist_A), code_B, code_A)
            if act_B in self.moves:
                action_B = act_B
        except Exception as e:
            print(f"Warning: Runtime Error in {prog_B_name}: {e}")
            traceback.print_exc()

        prev_score_A, prev_score_B = env.score_a, env.score_b
        next_observation, scores, done = env.step(action_A, action_B)
        reward_A = scores[0] - prev_score_A
        reward_B = scores[1] - prev_score_B
        hist_A.append(action_A)
        hist_B.append(action_B)
        next_state = {
            "env": env,
            "history_A": hist_A,
            "history_B": hist_B,
            "score_A": scores[0],
            "score_B": scores[1],
            "step": env.time_step,
        }
        return {
            "action_A": action_A,
            "action_B": action_B,
            "reward_A": reward_A,
            "reward_B": reward_B,
            "score_A": scores[0],
            "score_B": scores[1],
            "history_A": hist_A,
            "history_B": hist_B,
            "done": done,
            "observation": observation,
            "next_observation": next_observation,
            "next_state": next_state,
        }

    def get_execution_namespace(self) -> Dict[str, Any]:
        """为 Coin Game 策略执行环境添加棋盘解析辅助函数。"""
        base_ns = super().get_execution_namespace()
        adjacent_positions_func = functools.partial(get_adjacent_positions, board_size=self.board_size)
        base_ns.update({
            "np": np,
            "find_my_position": find_my_position,
            "find_opponent_position": find_opponent_position,
            "find_coin_positions": find_coin_positions,
            "get_adjacent_positions": adjacent_positions_func,
            "MOVES": list(self.moves),
        })
        return base_ns


# ========== Coin Game 辅助函数 ==========
def find_my_position(state: np.ndarray, player_id_char: str) -> Optional[Tuple[int, int]]:
    """从状态张量中找到当前玩家的位置。"""
    layer = 0 if player_id_char == "A" else 1
    if np.sum(state[layer]) == 0:
        return None
    pos_indices = np.where(state[layer] == 1)
    return (int(pos_indices[0][0]), int(pos_indices[1][0]))


def find_opponent_position(state: np.ndarray, player_id_char: str) -> Optional[Tuple[int, int]]:
    """从状态张量中找到对手玩家的位置。"""
    layer = 1 if player_id_char == "A" else 0
    if np.sum(state[layer]) == 0:
        return None
    pos_indices = np.where(state[layer] == 1)
    return (int(pos_indices[0][0]), int(pos_indices[1][0]))


def find_coin_positions(
    state: np.ndarray,
    player_id_char: str,
) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """返回自己颜色硬币和对手颜色硬币的位置。"""
    my_coin_layer, opp_coin_layer = (2, 3) if player_id_char == "A" else (3, 2)
    my_coin_pos, opp_coin_pos = None, None
    if np.sum(state[my_coin_layer]) > 0:
        my_coin_pos = tuple(map(int, np.argwhere(state[my_coin_layer] == 1)[0]))
    if np.sum(state[opp_coin_layer]) > 0:
        opp_coin_pos = tuple(map(int, np.argwhere(state[opp_coin_layer] == 1)[0]))
    return (my_coin_pos, opp_coin_pos)


def get_adjacent_positions(pos: Tuple[int, int], board_size: int = 3) -> Dict[str, Tuple[int, int]]:
    """返回从当前位置执行每个动作后会到达的位置。"""
    row, col = pos
    return {
        "UP": ((row - 1) % board_size, col),
        "DOWN": ((row + 1) % board_size, col),
        "LEFT": (row, (col - 1) % board_size),
        "RIGHT": (row, (col + 1) % board_size),
    }
