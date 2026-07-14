"""LLM 结构化输出解析工具。"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict


def parse_mapping(response: str) -> Dict[str, Any]:
    """从纯 JSON、代码围栏或 Python 字典文本中读取一个 mapping。"""

    text = (response or "").strip()
    fenced = re.search(r"```(?:json|python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    for parser in (json.loads, ast.literal_eval):
        try:
            value = parser(text)
            if isinstance(value, dict):
                return value
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
    raise ValueError("LLM 输出不是有效的 JSON/dict 对象。")
