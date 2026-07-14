"""
Project-local LLM API client for OpenCode Go / DeepSeek V4 Flash.

This module only configures and tests the model connection. It does not run
the original experiments.
"""

# ========== 标准库导入 ==========

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


# ========== 第三方库导入 ==========

from openai import OpenAI


# ========== 参数配置 ==========

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "llm_api_config.json"
DEFAULT_ENV_PATH = PROJECT_DIR / ".env"


# ========== 配置读取 ==========

def load_dotenv_file(env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Load simple KEY=VALUE pairs from a project-local .env file."""
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_llm_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Read the project-local LLM API configuration."""
    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


# ========== LLM 客户端 ==========

class ProjectLLMClient:
    """Small OpenAI-compatible client for the configured project model."""

    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG_PATH,
        model: Optional[str] = None,
    ):
        load_dotenv_file()
        self.config = load_llm_config(config_path)
        if model:
            # 命令行覆盖只修改当前进程内的配置，不改写默认配置文件。
            self.config["model"] = model

        api_key_env = self.config.get("api_key_env", "OPENCODE_API_KEY")
        if api_key_env.startswith("sk-"):
            raise RuntimeError(
                "llm_api_config.json 中的 api_key_env 应该是环境变量名，"
                "例如 OPENCODE_API_KEY；真实 API key 请写入 .env。"
            )

        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Missing API key. Set {api_key_env} in {DEFAULT_ENV_PATH} "
                "or in your shell environment."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=self.config["base_url"],
            timeout=float(self.config.get("timeout_seconds", 120)),
        )
        self.max_retries = max(1, int(self.config.get("max_retries", 3)))
        self.retry_delay_seconds = max(
            0.0,
            float(self.config.get("retry_delay_seconds", 1.0)),
        )

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        """仅重试超时、限流、服务繁忙和临时连接错误。"""

        message = str(exc).lower()
        transient_markers = (
            "timeout", "timed out", "429", "503", "too busy",
            "rate limit", "connection", "temporarily unavailable",
        )
        return any(marker in message for marker in transient_markers)

    def chat(
        self,
        user_prompt: Union[str, List[Dict[str, str]]],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Send one chat request and return plain text content."""
        if isinstance(user_prompt, list):
            messages = list(user_prompt)
            if system_prompt:
                messages = [{"role": "system", "content": system_prompt}] + messages
        else:
            messages: List[Dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.config["model"],
                    messages=messages,
                    temperature=self.config["temperature"] if temperature is None else temperature,
                    max_tokens=self.config["max_tokens"] if max_tokens is None else max_tokens,
                )
                return response.choices[0].message.content or ""
            except Exception as exc:
                if attempt >= self.max_retries or not self._is_transient_error(exc):
                    raise
                delay = self.retry_delay_seconds * (2 ** (attempt - 1))
                print(
                    f"    [LLM] transient error, retry {attempt}/{self.max_retries} "
                    f"after {delay:.1f}s: {exc}",
                    flush=True,
                )
                time.sleep(delay)

        raise RuntimeError("LLM request loop ended without a response")


# ========== 命令行测试 ==========

def main() -> None:
    parser = argparse.ArgumentParser(description="Test the project LLM API config.")
    parser.add_argument(
        "--model",
        default=None,
        help="Temporarily override the model in llm_api_config.json.",
    )
    parser.add_argument(
        "--prompt",
        default="Reply with exactly: OK",
        help="Prompt used for the API smoke test.",
    )
    args = parser.parse_args()

    llm = ProjectLLMClient(model=args.model)
    print(llm.chat(args.prompt).strip())


# ========== 主程序入口 ==========

if __name__ == "__main__":
    main()
