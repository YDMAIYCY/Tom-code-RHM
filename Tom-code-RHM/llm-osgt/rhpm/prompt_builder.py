"""RHPM 提示词加载与消息构造。

本文件不新增 RHPM 理论模块，只负责把 prompts/ 目录中的英文模板组装为
LLM API 可用的 messages。所有 LLM 调用都应包含游戏 system prompt，
这样模型每轮都明确知道自己正在参加哪一个博弈。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


# ========== 路径配置 ==========
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

GAME_SYSTEM_PROMPTS = {
    "IPD": "game_system/ipd_system.md",
    "IRPS": "game_system/irps_system.md",
    "IBS": "game_system/ibs_system.md",
    "COIN": "game_system/coin_system.md",
}

POLICY_CODE_PROMPTS = {
    "IPD": "policy_adaptation/strategy_code_generate_ipd.md",
    "IRPS": "policy_adaptation/strategy_code_generate_irps.md",
    "IBS": "policy_adaptation/strategy_code_generate_ibs.md",
    "COIN": "policy_adaptation/strategy_code_generate_coin.md",
}


# ========== 模板读取 ==========
def load_prompt(relative_path: str) -> str:
    """读取 prompts/ 下的模板文件。"""

    path = PROMPTS_DIR / relative_path
    return path.read_text(encoding="utf-8")


def render_prompt(template: str, context: Dict[str, Any]) -> str:
    """渲染模板中的已知占位符。

    这里不直接使用 `str.format`，因为很多提示词包含 JSON 示例和 Python
    代码示例，其中的大括号不是模板变量。为了避免误解析，只替换 context
    中明确提供的 `{key}` 占位符。
    """

    rendered = template
    for key, value in context.items():
        rendered = rendered.replace("{" + key + "}", str(value))
    return rendered


# ========== System Prompt 组装 ==========
def build_game_system_prompt(game_name: str, context: Dict[str, Any]) -> str:
    """构造某个游戏每轮都要传给 LLM 的 system prompt。"""

    normalized_game = game_name.upper()
    relative_path = GAME_SYSTEM_PROMPTS[normalized_game]
    return render_prompt(load_prompt(relative_path), context)


def build_module_messages(
    game_name: str,
    module_prompt_path: str,
    context: Dict[str, Any],
) -> List[Dict[str, str]]:
    """构造一次模块调用的 OpenAI-style messages。

    约束：
        - system message 总是游戏规则与代码接口。
        - user message 是具体模块任务，例如 ToM 预测、Reflexion 解释、
          Policy Adaptation 策略更新或代码生成。
        - 数值计算结果必须由程序提前写入 context；prompt 只解释含义。
    """

    system_prompt = build_game_system_prompt(game_name, context)
    user_prompt = render_prompt(load_prompt(module_prompt_path), context)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_policy_code_generation_messages(
    game_name: str,
    context: Dict[str, Any],
) -> List[Dict[str, str]]:
    """构造 Policy Adaptation 生成策略代码时使用的 messages。"""

    normalized_game = game_name.upper()
    return build_module_messages(
        normalized_game,
        POLICY_CODE_PROMPTS[normalized_game],
        context,
    )
