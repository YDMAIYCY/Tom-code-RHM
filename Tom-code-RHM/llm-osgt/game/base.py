"""
game.base — 博弈环境共享基础设施
================================

本文件只放所有博弈环境都会共用的最小公共对象:
1. PROGRAMS: 实验运行时的策略函数注册表。
2. Game: 阶段博弈基类，定义提示词、代码生成、对局运行等统一接口。

这样 IPD、COIN、IBS、IRPS 都可以放在 game/ 子目录下，同时继续复用
evaluation_harness.py 中原有的策略生成与评估流程。
"""

# ========== 标准库导入 ==========
import ast
import math
import random
import re
import threading
from typing import Any, Dict, Optional


# ========== 全局策略注册表 ==========
# PROGRAMS 在策略编译成功后写入，在具体博弈环境 run_match() 时读取。
# 使用一个集中注册表可以避免各个环境模块之间复制状态，保证所有环境
# 看到的是同一批已生成、已编译的策略函数。
PROGRAMS: Dict[str, Dict[str, Any]] = {}

# ========== 可复现实验执行 ==========
# Python 的 random 模块是进程级共享状态。实验二允许多个条件并发生成代码，
# 因此只在真正执行一场博弈时短暂加锁，既保留 LLM 请求并发，也避免不同
# 方法在 COIN 初始棋盘、随机策略等位置相互改写随机流。
MATCH_RANDOM_LOCK = threading.Lock()


def run_match_with_seed(
    game: "Game",
    agent_a_label: str,
    agent_b_label: str,
    random_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """使用隔离的配对随机流执行完整 base game，并恢复进程随机状态。"""

    if random_seed is None:
        return game.run_match(agent_a_label, agent_b_label)

    with MATCH_RANDOM_LOCK:
        previous_state = random.getstate()
        random.seed(random_seed)
        try:
            return game.run_match(agent_a_label, agent_b_label)
        finally:
            random.setstate(previous_state)


# ========== 阶段博弈基类 ==========
class Game:
    """
    所有阶段博弈环境的抽象基类。

    子类需要实现:
      - get_textual_prompt_template(): 生成自然语言策略说明的提示词模板。
      - get_code_prompt_template(): 把策略说明转成 Python 函数的提示词模板。
      - run_match(): 执行两个已注册策略之间的一场完整对局。
      - run_step(): 执行两个已注册策略之间的单个 base-round。

    说明:
      这里不依赖 evaluation_harness.py，避免环境模块导入主实验脚本时产生
      循环导入。主实验脚本只需要从 game 包导入这些类即可。
    """

    def __init__(self, name: str):
        self.name = name

    def get_textual_prompt_template(self) -> str:
        """返回生成文本策略时使用的提示词模板。"""
        raise NotImplementedError

    def get_code_prompt_template(self) -> str:
        """返回把文本策略转成可执行 Python 函数时使用的提示词模板。"""
        raise NotImplementedError

    def run_match(self, agent_A_label: str, agent_B_label: str, **kwargs) -> Dict[str, Any]:
        """运行两个策略之间的一场完整对局，并返回分数与行动历史。"""
        raise NotImplementedError

    def run_step(
        self,
        agent_A_label: str,
        agent_B_label: str,
        step_state: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        运行两个策略之间的单个 base-round。

        RHPM-Code 使用 one meta-round = one code submission = one base-round
        的时间尺度。这个接口用于支持每轮重新生成策略代码，然后只执行
        一次动作，再把结果交给上层记忆、ToM 和反思模块更新。

        Args:
            agent_A_label: 玩家 A 已注册策略名。
            agent_B_label: 玩家 B 已注册策略名。
            step_state: 上一轮返回的状态字典；第一轮传 None。

        Returns:
            包含本轮动作、即时奖励、累计分数、历史、done 和 next_state 的字典。
        """
        raise NotImplementedError

    def get_execution_namespace(self) -> Dict[str, Any]:
        """
        返回策略代码执行时允许访问的安全命名空间。

        注意:
          LLM 生成的策略代码会在这个命名空间中 exec，因此这里只暴露
          实验所需的基础函数和模块，避免策略访问文件系统、网络或导入
          额外依赖。
        """
        return {
            "random": random,
            "math": math,
            "re": re,
            "ast": ast,
            "__builtins__": {
                "print": print,
                "len": len,
                "abs": abs,
                "max": max,
                "min": min,
                "sum": sum,
                "range": range,
                "int": int,
                "float": float,
                "str": str,
                "list": list,
                "dict": dict,
                "tuple": tuple,
                "isinstance": isinstance,
                "sorted": sorted,
                "hasattr": hasattr,
                "Exception": Exception,
                "ValueError": ValueError,
                "TypeError": TypeError,
                "IndexError": IndexError,
                "KeyError": KeyError,
                "SyntaxError": SyntaxError,
                "ord": ord,
                "any": any,
                "all": all,
                "bool": bool,
                "set": set,
                "hash": hash,
                "getattr": getattr,
                "zip": zip,
                "enumerate": enumerate,
                "map": map,
                "globals": globals,
                "chr": chr,
                "reversed": reversed,
            },
        }
