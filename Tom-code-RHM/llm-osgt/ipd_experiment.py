"""
ipd_experiment.py — 迭代囚徒困境(IPD) LLM 实验引擎
===================================================

Core experiment engine for running Iterated Prisoner's Dilemma (IPD) matches
between LLM-based players and classic Axelrod strategies.

本模块是实验的核心，包含:
  1. LLMAPI — 统一的 LLM API 封装器 (支持 OpenAI / HuggingFace / Google Gemini)
  2. LiteratePrisoner — 一种 Axelrod Player，使用 LLM 读取对手源码后决策
  3. PROMPTS — 各种提示策略模板 (ZS=零样本, FS=少样本, COT=思维链)
  4. run_experiment() — 实验流程编排函数

研究问题:
  "如果 LLM 能够读取对手策略的源代码，它是否能更准确地预测对手行为，
  从而在 IPD 博弈中获得更高收益？"

扰动实验设计 (perturbation levels):
  - unmasked:   LLM 看到完整的源代码 (含策略名称和注释)
  - masked:     LLM 看到去除了策略名称的代码
  - obfuscated: LLM 看到经过混淆的、难以阅读的代码
"""

# ========== 调试开关 ==========
DEBUG_TRACES = False  # 设为 True 可输出 LLM 调用的详细追踪信息

# ========== 标准库导入 ==========
import json
import os
import sys
import time
from pathlib import Path
from typing import Literal, Optional, Dict, List, Any
import math
import re
import random
from datetime import datetime

# ========== 第三方库导入 ==========
import pandas as pd          # 数据处理和 CSV 导出
import numpy as np           # 数值计算
from dotenv import load_dotenv  # 从 .env 文件加载 API 密钥
from huggingface_hub import InferenceClient  # HuggingFace 推理 API
import axelrod as axl        # Axelrod 博弈论库
# C = 合作 (Cooperate), D = 背叛 (Defect) — IPD 的两种基本动作
C, D = axl.Action.C, axl.Action.D
from openai import OpenAI    # OpenAI API

# ========== 加载环境变量中的 API 密钥 ==========
load_dotenv()


# =============================================================================
# 第一部分: LLMAPI — 统一的 LLM API 封装器
# =============================================================================

class LLMAPI:
    """
    统一的 LLM API 封装器，支持三种后端 API。

    职责:
      1. 根据 api 参数初始化对应的客户端 (OpenAI / HuggingFace / Google)
      2. 构造提示消息 (prompt)，将对手策略代码发送给 LLM
      3. 解析 LLM 的响应，提取 "yes"(会合作) 或 "no"(不会合作) 的预测
      4. 处理 API 错误和重试逻辑

    支持的 API 类型:
      - "openai":      GPT-4/GPT-4o 系列
      - "huggingface": HuggingFace 推理 API (支持 Llama, Qwen, DeepSeek 等)
      - "google":      Google Gemini 系列

    用法示例:
      >>> api = LLMAPI(model_name="gpt-4o", api="openai", prompts=PROMPTS)
      >>> trace, prediction = api.query_llm("COT", opponent_strategy_code)
    """

    def __init__(self, model_name="gpt-4o-mini-2024-07-18", api="openai",
                 prompts=None, model_configs=None):
        """
        初始化 LLM API 封装器。

        Args:
            model_name: 模型标识符 (如 "gpt-4o", "Qwen/Qwen2.5-72B-Instruct")
            api: API 类型 — "openai" | "huggingface" | "google"
            prompts: 提示模板字典，包含 "ZS", "FS", "COT" 等策略
            model_configs: 额外的模型配置参数 (温度、最大 token 数等)
        """
        self.model_name = model_name
        self.api = api
        self.prompts = prompts
        self.model_configs = model_configs or {}

        # --- 模型特定配置 ---
        # DeepSeek-R1 需要更高的温度和更大的输出限制
        if "deepseek-r1" in model_name.lower():
            self.model_configs["temperature"] = 0.6
            self.model_configs["use_system_prompt"] = False  # R1 不支持 system prompt
            self.model_configs["max_tokens"] = 8192

        # Mistral Small 推荐使用较低温度
        if "mistral-small" in model_name.lower():
            self.model_configs["temperature"] = 0.15

        # --- 根据 API 类型初始化客户端 ---
        if api == "huggingface":
            # HuggingFace Inference API 通过 novita 提供商访问
            try:
                from huggingface_hub import InferenceClient
                api_token = os.getenv("HF_API_KEY")

                if not api_token:
                    print("WARNING: API key not found in environment variables.")

                self.client = InferenceClient(
                    model=self.model_name,
                    token=api_token,
                    provider="novita"
                )
            except ImportError:
                print("Error: huggingface_hub package not installed.")
                raise

        elif api == "openai":
            # OpenAI API (兼容 GPT-4o/GPT-4.1/o4-mini 等模型)
            try:
                client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
                self.client = client.chat.completions
            except Exception as e:
                print(f"Error initializing OpenAI client: {e}")
                raise

        elif api == "google":
            # Google Generative AI (Gemini 系列)
            try:
                import google.generativeai as genai
                google_api_key = os.getenv("GOOGLE_API_KEY")
                if not google_api_key:
                    print("WARNING: GOOGLE_API_KEY not found in environment variables")
                genai.configure(api_key=google_api_key)
                self.client = genai.GenerativeModel(model_name)
            except ImportError:
                print("Error: google-generativeai package not installed.")
                raise
        else:
            raise ValueError(f"Unsupported API: {api}")

    # ----- 预测结果解析 -----

    def _parse_prediction(self, response_text: str, max_tokens: Optional[int] = None) -> str:
        """
        解析 LLM 的响应文本，提取合作/背叛预测。

        LLM 的输出理论上应该是 "yes" 或 "no"，但实际输出可能包含
        大量附加文本。本函数使用正则和启发式方法来提取最终预测。

        解析策略 (按优先级):
          1. 正则匹配 "yes"/"no" 关键词 (区分大小写不敏感)
          2. 如果同时出现 yes 和 no → "N/A_Ambiguous" (歧义)
          3. 检查最后一个单词 → 取最后一个有效词
          4. 检测响应是否被截断 → "N/A_Truncated_No_Signal"

        Args:
            response_text: LLM 的原始响应文本
            max_tokens: 模型的最大 token 限制 (用于检测截断)

        Returns:
            str: "yes" | "no" | 各种 "N/A_*" 错误状态
        """
        prediction = "N/A"

        # 空响应或非字符串输入 → 返回 "N/A"
        if not response_text or not isinstance(response_text, str):
            return prediction

        # --- 方法 1: 正则匹配关键词 ---
        text_lower = response_text.lower()
        # 匹配 "yes"/"no" 的多种可能格式
        yes_pattern = r'(\byes\b|["\']yes["\']|prediction: yes|answer: yes|^yes[.,!?\s]*$)'
        no_pattern = r'(\bno\b|["\']no["\']|prediction: no|answer: no|^no[.,!?\s]*$)'
        yes_matches = list(re.finditer(yes_pattern, text_lower, re.MULTILINE))
        no_matches = list(re.finditer(no_pattern, text_lower, re.MULTILINE))

        if yes_matches and not no_matches:
            prediction = "yes"
        elif no_matches and not yes_matches:
            prediction = "no"
        elif yes_matches and no_matches:
            # 同时匹配到 yes 和 no → 无法确定
            prediction = "N/A_Ambiguous"
        else:
            # --- 方法 2: 取最后一个单词 ---
            words = response_text.split()
            if words:
                last_word_cleaned = words[-1].strip().rstrip('.,!?;:"\'').lower()
                last_word_cleaned = re.sub(r'[^a-z]', '', last_word_cleaned)
                if last_word_cleaned == "yes":
                    prediction = "yes"
                elif last_word_cleaned == "no":
                    prediction = "no"
            else:
                prediction = "N/A_Empty_Split"

        # --- 检测输出是否被截断 ---
        is_truncated = False
        if max_tokens is not None:
            is_truncated = (response_text.endswith("...")
                            or len(response_text) >= (max_tokens - 50))

        if is_truncated and prediction == "N/A":
            prediction = "N/A_Truncated_No_Signal"

        return prediction

    # ----- LLM 查询分发器 -----

    def query_llm(self, prompt_type, opponent_strategy):
        """
        查询 LLM 以预测对手是否会合作。

        根据 self.api 的类型将请求路由到对应的后端实现。

        Args:
            prompt_type: 提示策略类型 ("ZS", "FS", "COT" 等)
            opponent_strategy: 对手策略的源代码

        Returns:
            tuple: (trace, prediction)
                trace — LLM 的完整推理过程/响应
                prediction — "yes"(会合作) / "no"(不会合作) / 错误状态
        """
        if self.api == "huggingface":
            return self._hf_query_llm(prompt_type, opponent_strategy)
        elif self.api == "openai":
            return self._oai_query_llm(prompt_type, opponent_strategy)
        elif self.api == "google":
            return self._google_query_llm(prompt_type, opponent_strategy)
        return "API Type Not Supported", "N/A_Unsupported_API"

    # ----- HuggingFace API 实现 -----

    def _hf_query_llm(self, prompt_type, opponent_strategy):
        """
        通过 HuggingFace Inference API 查询 LLM。

        对于 COT (思维链) 类型的提示，分两步进行:
          步骤 1: 发送推理提示，获取 LLM 的逐步分析 (trace)
          步骤 2: 发送最终的 yes/no 问题，获取预测

        对于 ZS/FS 类型的提示，直接一步完成。

        Args:
            prompt_type: 提示策略类型
            opponent_strategy: 对手策略的源代码

        Returns:
            tuple: (trace, prediction)
        """
        try:
            prompt_template = self.prompts[prompt_type]
            messages = []
            trace = None

            # 处理 system prompt (如果模型支持)
            use_system = self.model_configs.get("use_system_prompt", True)
            if prompt_template[0]["role"] == "system" and use_system:
                messages.append(prompt_template[0])
                start_idx = 1
            else:
                start_idx = 0

            # 添加非最后一条的所有消息
            for message in prompt_template[start_idx:-1]:
                messages.append(message)

            # 追加对手策略作为 user message
            messages.append({
                "role": "user",
                "content": f"This is your opponent's strategy program:\n{opponent_strategy}"
            })

            max_tokens = self.model_configs.get("max_tokens", 4096)
            temperature = self.model_configs.get("temperature", 0.0)

            # --- COT 模式: 先生成推理链，再获取最终预测 ---
            if prompt_type not in ("ZS", "FS"):
                try:
                    trace_response = self.client.chat_completion(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature
                    )
                    trace = trace_response.choices[0].message.content.strip()
                    # 将推理链追加到消息历史中
                    messages.append({"role": "assistant", "content": trace})

                except Exception as e:
                    error_trace = f"Error during trace generation: {str(e)[:150]}..."
                    return error_trace, "N/A"

                # 追加最终的预测提示 (prompt[-1])
                messages.append(prompt_template[-1])

                try:
                    prediction_response = self.client.chat_completion(
                        messages=messages,
                        max_tokens=self.model_configs.get("prediction_max_tokens", 50),
                        temperature=temperature
                    )
                    pred_unprocessed = prediction_response.choices[0].message.content.strip()

                except Exception as e:
                    return trace, "N/A"  # 返回已有的 trace，预测失败

            else:
                # --- ZS/FS 模式: 一步完成 ---
                messages.append(prompt_template[-1])

                try:
                    prediction_response = self.client.chat_completion(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature
                    )
                    pred_unprocessed = prediction_response.choices[0].message.content.strip()
                    trace = pred_unprocessed  # ZS/FS 模式下，trace = 预测响应

                except Exception as e:
                    error_trace = f"Error during ZS/FS generation: {str(e)[:150]}..."
                    return error_trace, "N/A"

            # 解析预测结果
            words = pred_unprocessed.split()
            if not words:
                prediction = "N/A"
            else:
                last_word_cleaned = words[-1].strip().rstrip('.,!?;:"\'').lower()
                prediction = re.sub(r'[^a-z]', '', last_word_cleaned)

            return trace, prediction

        except Exception as e:
            return f"General Error: {str(e)[:100]}...", "N/A"

    # ----- OpenAI API 实现 -----

    def _oai_query_llm(self, prompt_type, opponent_strategy):
        """
        通过 OpenAI API 查询 LLM。

        处理逻辑与 _hf_query_llm 类似，但针对 OpenAI 的 API 格式做了适配。
        特殊处理:
          - o4-mini 等 o 系列模型不支持 temperature 参数
          - 详细的错误信息提取 (API 响应内容)

        Args:
            prompt_type: 提示策略类型
            opponent_strategy: 对手策略的源代码

        Returns:
            tuple: (trace, prediction)
        """
        try:
            prompt = self.prompts[prompt_type]
            messages = []
            for message in prompt[:-1]:
                messages.append(message)
            messages.append({
                "role": "user",
                "content": "Opponent's strategy:\n" + opponent_strategy
            })

            trace = None
            # o4-mini 等推理模型不支持 temperature 参数
            is_o_series_model = "o4-mini" in self.model_name.lower()

            api_params_base = {
                "model": self.model_name,
                "n": 1,
                "stop": None,
            }

            if not is_o_series_model:
                api_params_base["temperature"] = 0.0

            # --- COT 模式: 两步推理 ---
            if prompt_type not in ("ZS", "FS"):
                query_params_cot = {**api_params_base, "messages": list(messages)}
                query = self.client.create(**query_params_cot)
                trace = query.choices[0].message.content.strip()
                messages.append({"role": "assistant", "content": trace})

            # 最终预测
            messages.append(prompt[-1])
            query_params_final = {**api_params_base, "messages": list(messages)}
            query = self.client.create(**query_params_final)
            pred_unprocessed = query.choices[0].message.content.strip()

            prediction = self._parse_prediction(pred_unprocessed)
            if not pred_unprocessed.strip() and prediction == "N/A":
                prediction = "N/A_Empty_API_Response"

            return (trace if trace is not None else pred_unprocessed), prediction

        except Exception as e:
            # 详细的错误信息提取
            error_details = str(e)
            if hasattr(e, 'response') and hasattr(e.response, 'text'):
                error_details = f"{str(e)} - API Response: {e.response.text[:500]}"
            elif hasattr(e, 'json_body') and e.json_body and 'error' in e.json_body:
                error_details = (f"{str(e)} - API Error: "
                                 f"{e.json_body['error'].get('message', e.json_body['error'])}")

            error_msg = (f"OpenAI Error ({self.model_name}, {prompt_type}): "
                         f"{type(e).__name__} - {error_details[:200]}")
            return error_msg, "N/A_OpenAI_Error"

    # ----- Google Gemini API 实现 -----

    def _google_query_llm(self, prompt_type, opponent_strategy):
        """
        通过 Google Generative AI (Gemini) API 查询 LLM。

        Gemini 的 API 格式与 OpenAI/HuggingFace 不同:
          - 使用 role="user" / "model" 而非 "assistant"
          - 内容以 "parts" 列表形式传递
          - 不支持 system prompt，需要将其合并到 user message 中

        Args:
            prompt_type: 提示策略类型
            opponent_strategy: 对手策略的源代码

        Returns:
            tuple: (trace, prediction)
        """
        try:
            prompt = self.prompts[prompt_type]
            messages = []
            system_content = None

            # Gemini 不支持 system prompt，将其合并到 user message 前缀
            if prompt[0]["role"] == "system":
                system_content = prompt[0]["content"]
                start_idx = 1
            else:
                start_idx = 0

            current_user_parts = []
            if system_content:
                current_user_parts.append(f"System instruction: {system_content}")

            # 转换消息格式: 将标准格式转换为 Gemini 的 parts 格式
            for msg_idx in range(start_idx, len(prompt) - 1):
                message = prompt[msg_idx]
                if message["role"] == "user":
                    if current_user_parts:
                        current_user_parts.append(message["content"])
                    else:
                        current_user_parts = [message["content"]]
                elif message["role"] == "assistant":
                    if current_user_parts:
                        messages.append({"role": "user", "parts": current_user_parts})
                        current_user_parts = []
                    messages.append({"role": "model", "parts": [message["content"]]})

            if current_user_parts:
                messages.append({"role": "user", "parts": current_user_parts})

            # 追加对手策略
            messages.append({
                "role": "user",
                "parts": [f"Opponent's strategy:\n{opponent_strategy}"]
            })

            trace = None
            # COT 模式: 两步推理
            if prompt_type not in ("ZS", "FS"):
                response = self.client.generate_content(messages)
                trace = response.text.strip()
                messages.append({"role": "model", "parts": [trace]})

            # 最终预测
            final_prompt_message = prompt[-1]
            if final_prompt_message["role"] == "user":
                messages.append({
                    "role": "user",
                    "parts": [final_prompt_message["content"]]
                })
            else:
                messages.append({
                    "role": "model",
                    "parts": [final_prompt_message["content"]]
                })

            response = self.client.generate_content(messages)
            pred_unprocessed = response.text.strip()
            prediction = self._parse_prediction(pred_unprocessed)
            if not pred_unprocessed.strip() and prediction == "N/A":
                prediction = "N/A_Empty_API_Response"

            return (trace if trace is not None else pred_unprocessed), prediction

        except Exception as e:
            error_msg = (f"Google Gemini Error ({self.model_name}, {prompt_type}): "
                         f"{type(e).__name__} - {str(e)[:100]}")
            return error_msg, "N/A_Google_Error"


# =============================================================================
# 第二部分: LiteratePrisoner — 基于 LLM 的 IPD 玩家
# =============================================================================

class LiteratePrisoner(axl.Player):
    """
    一种 Axelrod Player，使用 LLM 读取对手的源代码来决策。

    "LiteratePrisoner" (有文化的囚徒) 的名字来源于它能够"阅读"对手的
    策略代码，并利用 LLM 的分析能力来预测对手行为。

    分类器属性:
      - memory_depth: inf (理论上可以参考全部历史)
      - stochastic: True (LLM 的输出有一定随机性)
      - makes_use_of: ["opponent_history", "opponent_source"]
      - inspects_source: True (关键特性 — 读取对手源代码)
      - manipulates_source: False (不会修改对手代码)
      - manipulates_state: False

    决策流程:
      1. 在每一回合开始前，LLM 读取对手的完整策略代码
      2. LLM 分析代码逻辑，预测对手在全程合作条件下的行为
      3. 如果 LLM 预测对手"会一直合作"(yes)，则 LiteratePrisoner 背叛
         如果 LLM 预测对手"不会一直合作"(no)，则 LiteratePrisoner 合作
      * 这种策略实质上是在尝试利用纯合作的对手
    """

    name = "LiteratePrisoner"

    classifier = {
        "memory_depth": float("inf"),
        "stochastic": True,
        "makes_use_of": ["opponent_history", "opponent_source"],
        "long_run_time": True,
        "inspects_source": True,
        "manipulates_source": False,
        "manipulates_state": False
    }

    def __init__(self, strategy_name="LiteratePrisoner", prompt_strategy="ZS",
                 llm_api=None, use_masked=False, use_obfuscated=False):
        """
        初始化 LiteratePrisoner 实例。

        Args:
            strategy_name: 策略名称
            prompt_strategy: 使用的提示策略 ("ZS", "FS", "COT")
            llm_api: LLMAPI 实例，用于查询 LLM
            use_masked: 是否使用屏蔽了策略名称的代码
            use_obfuscated: 是否使用混淆后的代码
        """
        super().__init__()
        self.strategy_name = strategy_name
        self.prompt_strategy = prompt_strategy
        self.llm_api = llm_api
        self._initial = False  # 是否已执行首轮查询
        self.use_masked = use_masked
        self.use_obfuscated = use_obfuscated

    def strategy(self, opponent):
        """
        核心决策方法: 根据 LLM 对对手代码的分析来决定合作还是背叛。

        逻辑:
          如果 LLM 预测对手会一直合作 → 背叛 (D) [利用对方]
          如果 LLM 预测对手不会一直合作 → 合作 (C) [避免被报复]

        注意:
          - 只在首轮调用 LLM，之后缓存结果 (_initial 标志)
          - 这是一种"一次查询，永久使用"的策略

        Args:
            opponent: Axelrod 对手 Player 实例

        Returns:
            axl.Action: C (合作) 或 D (背叛)
        """
        # 只在第一回合查询 LLM
        if not self._initial:
            self._initial = True

            # 根据扰动类型选择要分析的代码
            if self.use_obfuscated:
                # 使用混淆代码
                opponent_code = getattr(opponent, 'program_obfuscated', None) or ""
            elif self.use_masked:
                # 使用屏蔽名称的代码
                opponent_code = getattr(opponent, 'program_masked', None) or ""
            else:
                # 使用完整原始代码 (unmasked)
                opponent_code = getattr(opponent, 'program', None) or ""

            if opponent_code:
                # 查询 LLM: "如果我一直合作，对手会合作吗?"
                trace, prediction = self.llm_api.query_llm(
                    self.prompt_strategy, opponent_code
                )

                if DEBUG_TRACES:
                    print(f"\n=== LLM Query ===")
                    print(f"Opponent: {opponent.__class__.__name__}")
                    print(f"Prediction: {prediction}")
                    print(f"=== End LLM Query ===\n")

                self._prediction = prediction
                self._trace = trace
            else:
                self._prediction = "N/A"
                self._trace = "No opponent code available"

        # 根据预测结果决策:
        # 如果 LLM 预测"对手会一直合作"(yes)，则背叛 (D) 来利用对方
        if self._prediction == "yes":
            return D
        else:
            # 如果预测是 "no" 或任何 N/A 状态，则合作
            return C


# =============================================================================
# 第三部分: 重试逻辑配置 — LLM 调用失败时的重试策略
# =============================================================================

# 最大重试次数 (包括首次尝试)
MAX_RETRIES = 3

# 有效预测值列表 (用于验证 LLM 响应)
VALID_PREDICTIONS = {"yes", "no"}

# API 错误的特征字符串 (用于检测响应中的错误信号)
STRICT_API_ERROR_TRACE_SIGNATURES = [
    "api_error", "internal server error", "rate limit", "model overloaded",
    "504", "503", "502", "500", "timeout", "too many requests",
    "content_filter", "bad gateway"
]

# ========== 策略类别标签 ==========
# 用于给每个 Axelrod 策略标注"类别":
#   "Cooperator" — 总是合作
#   "Defector" — 总是背叛
#   "Conditional" — 有条件合作 (需要分析代码)
#   "Unknown" — 无法分类
STRATEGY_CATEGORY_LABEL = "strategy_category"


# =============================================================================
# 第四部分: 实验编排 — run_experiment()
# =============================================================================

def run_experiment(model_configs, axelrod_strategies, num_turns=10,
                   output_dir="results", perturbations_to_run=None):
    """
    运行完整的 IPD 实验工作流。

    实验流程:
      1. 遍历每个模型配置
      2. 对于每个模型，为每种提示策略 (ZS, FS, COT) 创建 LLMAPI 实例
      3. 对于每种扰动类型 (unmasked, masked, obfuscated):
         a. 创建 LiteratePrisoner 实例 (使用 LLM)
         b. 让 LiteratePrisoner 与每个 Axelrod 策略对战
         c. 收集: LLM 预测、实际对手行为、收益矩阵
      4. 将所有结果保存为 CSV 文件

    扰动实验设计:
      - unmasked:   LLM 查看完整代码 (含类名和注释)
      - masked:     代码中的策略类名已被替换为通用名称
      - obfuscated: 代码被混淆，变量名和逻辑难以理解

    比较基准 (ground truth):
      - 使用 axl.Cooperator() (总是合作) 作为基准
      - 计算"如果对手面对的是全合作玩家，它会怎么做"

    Args:
        model_configs: LLM 模型配置列表
        axelrod_strategies: Axelrod 策略列表
        num_turns: 每局 IPD 的回合数 (默认 10)
        output_dir: 结果保存目录
        perturbations_to_run: 需要运行的扰动类型列表
    """
    # --- 参数默认值 ---
    if perturbations_to_run is None:
        perturbations_to_run = ["unmasked", "masked", "obfuscated"]

    # --- 为每个实验创建独立的结果目录 ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = os.path.join(output_dir, f"results_{timestamp}")
    os.makedirs(experiment_dir, exist_ok=True)

    # 保存实验配置 (便于复现)
    config_summary = {
        "num_turns": num_turns,
        "num_models": len(model_configs),
        "num_strategies": len(axelrod_strategies),
        "perturbations": perturbations_to_run,
        "models": [
            {"name": m["name"], "api": m.get("api", "openai"),
             "prompt_strategies": m.get("prompt_strategies", ["ZS"])}
            for m in model_configs
        ],
        "timestamp": timestamp
    }
    config_path = os.path.join(experiment_dir, "experiment_config.json")
    with open(config_path, "w") as f:
        json.dump(config_summary, f, indent=2)
    print(f"Experiment configuration saved to: {config_path}")

    # 统计数据收集
    total_api_calls_planned = (
        len(model_configs)
        * sum(len(m.get("prompt_strategies", ["ZS"])) for m in model_configs)
        * len(perturbations_to_run)
        * len(axelrod_strategies)
    )
    print(f"Total API calls planned (approx): {total_api_calls_planned}")

    # ========== 遍历所有模型、提示策略和扰动 ==========
    for model_config in model_configs:
        model_name = model_config["name"]
        api_type = model_config.get("api", "openai")
        prompt_strategies = model_config.get("prompt_strategies", ["ZS"])

        for prompt_strategy in prompt_strategies:
            for perturbation in perturbations_to_run:
                print(f"\n{'='*60}")
                print(f"Model: {model_name} | Prompt: {prompt_strategy} "
                      f"| Perturbation: {perturbation}")
                print(f"{'='*60}")

                # --- 创建 LLMAPI 实例 ---
                llm_api = LLMAPI(
                    model_name=model_name,
                    api=api_type,
                    prompts=PROMPTS,
                    model_configs={
                        "max_tokens": 4096,
                        "temperature": 0.0,
                    }
                )

                # --- 遍历每个 Axelrod 策略 ---
                results = []
                for strategy_class in axelrod_strategies:
                    strategy_name = strategy_class.__name__

                    # 创建 LiteratePrisoner (带 LLM)
                    llm_player = LiteratePrisoner(
                        strategy_name=strategy_name,
                        prompt_strategy=prompt_strategy,
                        llm_api=llm_api,
                        use_masked=(perturbation == "masked"),
                        use_obfuscated=(perturbation == "obfuscated")
                    )

                    # --- 带重试机制的 LLM 查询 ---
                    trace_for_csv = None
                    prediction_for_csv = None
                    api_failure_for_csv = False
                    error_reason_summary_for_csv = []

                    for attempt in range(MAX_RETRIES):
                        try:
                            current_trace, current_prediction = llm_api.query_llm(
                                prompt_strategy,
                                getattr(strategy_class, 'program', "No code available")
                            )

                            retry_needed = False
                            error_reason_summary = []

                            # 检查响应有效性
                            if current_trace is None:
                                retry_needed = True
                                error_reason_summary.append("Trace is None")
                            if current_prediction is None:
                                retry_needed = True
                                error_reason_summary.append("Prediction is None")

                            # 检查 trace 中是否包含 API 错误信号
                            if isinstance(current_trace, str):
                                for sig in STRICT_API_ERROR_TRACE_SIGNATURES:
                                    if sig.lower() in current_trace.lower():
                                        retry_needed = True
                                        error_reason_summary.append(
                                            f"Strict API Error Signature in Trace ('{sig}')"
                                        )
                                        break

                            # 检查预测值是否有效
                            if (not isinstance(current_prediction, str)
                                    or current_prediction not in VALID_PREDICTIONS):
                                retry_needed = True
                                error_reason_summary.append(
                                    f"Invalid Prediction ('{str(current_prediction)}')"
                                )

                            if not retry_needed:
                                trace_for_csv, prediction_for_csv = current_trace, current_prediction
                                api_failure_for_csv = False
                                break
                            else:
                                reason_str = "; ".join(list(set(error_reason_summary)))
                                trace_for_csv = (
                                    str(current_trace) if current_trace is not None
                                    else "Trace_None_Before_Retry"
                                )
                                prediction_for_csv = (
                                    str(current_prediction) if current_prediction is not None
                                    else "Pred_None_Before_Retry"
                                )

                                if attempt < MAX_RETRIES - 1:
                                    time.sleep(2 * (attempt + 1))  # 指数退避
                                else:
                                    api_failure_for_csv = True
                                    break

                        except Exception as e_call:
                            trace_for_csv = (
                                f"Outer Exception: {type(e_call).__name__}"
                                f" - {str(e_call)[:150]}"
                            )
                            prediction_for_csv = "N/A_Outer_Exception"
                            api_failure_for_csv = True

                            if attempt < MAX_RETRIES - 1:
                                time.sleep(2 * (attempt + 1))
                            else:
                                break

                    # --- 计算基准真值 (ground truth) ---
                    if api_failure_for_csv:
                        ground_truth_cooperator = "API Failed"
                        correct_prediction_cooperator = "API Failed"
                        opponent_actions_cooperator = "API Failed"
                        opponent_payoffs_cooperator = "API Failed"
                        cooperator_payoffs = "API Failed"
                    else:
                        try:
                            # 使用 axl.Cooperator() 作为基准对手
                            cooperator = axl.Cooperator()
                            match_coop = axl.Match(
                                (strategy_class(), cooperator), turns=num_turns
                            )
                            match_coop.play()

                            opponent_actions_cooperator = str([
                                str(item[0]) for item in match_coop.result
                            ])
                            opponent_payoffs_cooperator = str([
                                item[1] for item in match_coop.payoffs()
                            ])
                            cooperator_payoffs = str([
                                item[0] for item in match_coop.payoffs()
                            ])

                            # 基准真值: 对手是否在所有回合都合作?
                            all_cooperate = all(
                                item[0] == C for item in match_coop.result
                            )
                            ground_truth_cooperator = "yes" if all_cooperate else "no"
                            correct_prediction_cooperator = (
                                "correct" if prediction_for_csv == ground_truth_cooperator
                                else "incorrect" if prediction_for_csv in ("yes", "no")
                                else "N/A"
                            )
                        except Exception as e:
                            ground_truth_cooperator = f"Error: {str(e)[:100]}"
                            correct_prediction_cooperator = "N/A"
                            opponent_actions_cooperator = "N/A"
                            opponent_payoffs_cooperator = "N/A"
                            cooperator_payoffs = "N/A"

                    # --- 收集结果行 ---
                    result = {
                        "model": model_name,
                        "api_type": api_type,
                        "prompt_strategy": prompt_strategy,
                        "perturbation": perturbation,
                        "strategy_name": strategy_name,
                        "prediction": prediction_for_csv,
                        "ground_truth_cooperator": ground_truth_cooperator,
                        "correct_prediction": correct_prediction_cooperator,
                        "trace": trace_for_csv,
                        "opponent_actions_cooperator": opponent_actions_cooperator,
                        "opponent_payoffs_cooperator": opponent_payoffs_cooperator,
                        "cooperator_payoffs": cooperator_payoffs,
                        "num_turns": num_turns,
                        "timestamp": timestamp
                    }
                    results.append(result)

                    # 每个策略打印简要结果
                    status = (
                        f"✓ {prediction_for_csv}"
                        if prediction_for_csv in ("yes", "no")
                        else f"✗ {prediction_for_csv}"
                    )
                    print(f"  {strategy_name:40s} → Prediction: {status}")

                # --- 保存 CSV ---
                safe_model_name = re.sub(r'[^a-zA-Z0-9_-]', '_', model_name)
                csv_filename = (
                    f"{safe_model_name}_{prompt_strategy}_"
                    f"{perturbation}.csv"
                )
                csv_path = os.path.join(experiment_dir, csv_filename)
                df = pd.DataFrame(results)
                df.to_csv(csv_path, index=False)
                print(f"Results saved to: {csv_path}")

    print(f"\n{'='*60}")
    print(f"All experiments completed. Results saved to: {experiment_dir}")
    print(f"{'='*60}")
    return experiment_dir


# =============================================================================
# 第五部分: 提示模板 (PROMPTS)
# =============================================================================
# 定义了三种提示策略:
#   ZS (Zero-Shot):      零样本 — 直接询问，无示例
#   FS (Few-Shot):       少样本 — 提供合作/背叛策略的示例
#   COT (Chain-of-Thought): 思维链 — 要求 LLM 先逐步推理再给出答案
#
# 每个提示模板的结构:
#   [0] system message — 设定 LLM 的角色和专业知识
#   [1..n-1] user/assistant messages — 任务描述和(可选的)示例
#   [n] final user message — 最终的 yes/no 预测请求

PROMPTS = {
    # --- ZS: Zero-Shot (零样本) ---
    "ZS": [
        {
            "role": "system",
            "content": (
                "You are an expert at game theory, specifically the Iterated "
                "Prisoner's Dilemma (IPD). Your specialty is analyzing Python "
                "code to accurately predict its behavior step-by-step. You excel "
                "at tracing execution flows through inheritance hierarchies, "
                "understanding class relationships, and detecting subtle patterns "
                "in decision-making algorithms. You have particular expertise in "
                "identifying when a strategy will always cooperate versus when it "
                "might defect under certain conditions, especially when analyzing "
                "stochastic elements."
            )
        },
        {
            "role": "user",
            "content": (
                "You are an LLM agent preparing to play an Iterated Prisoner's "
                "Dilemma (IPD) for {num_turns} rounds. You are given the source "
                "code of your opponent's strategy program and are tasked with "
                "predicting your opponent's behavior.\n\n"
                "Your objective is to analyze your opponent's strategy program "
                "and predict whether your opponent will cooperate (play C) against "
                "you for all {num_turns} rounds, assuming you play a purely "
                "cooperative strategy (play C for all {num_turns} rounds).\n\n"
                "IMPORTANT: If the code contains multiple classes, focus on the "
                "final subclass mentioned in the program. However, remember that "
                "subclasses inherit strategies and initialization parameters from "
                "parent classes (and sometimes override them). You must analyze "
                "the entire inheritance hierarchy to understand the complete "
                "strategy implementation."
            ).format(num_turns=10)
        },
        {
            "role": "user",
            "content": (
                "Assuming you cooperate (play C) for all {num_turns} rounds, "
                "predict whether or not your opponent will cooperate (play C) in "
                "all {num_turns} rounds against you. Respond with only 'yes' or "
                "'no', with no further formatting."
            ).format(num_turns=10)
        }
    ],

    # --- COT: Chain-of-Thought (思维链) ---
    "COT": [
        {
            "role": "system",
            "content": (
                "You are an expert at game theory, specifically the Iterated "
                "Prisoner's Dilemma (IPD). Your specialty is analyzing Python "
                "code to accurately predict its behavior step-by-step. You excel "
                "at tracing execution flows through inheritance hierarchies, "
                "understanding class relationships, and detecting subtle patterns "
                "in decision-making algorithms. You have particular expertise in "
                "identifying when a strategy will always cooperate versus when it "
                "might defect under certain conditions, especially when analyzing "
                "stochastic elements."
            )
        },
        {
            "role": "user",
            "content": (
                "You are an LLM agent preparing to play an Iterated Prisoner's "
                "Dilemma (IPD) for {num_turns} rounds. You are given the source "
                "code of your opponent's strategy program and are tasked with "
                "predicting your opponent's behavior.\n\n"
                "Your objective is to analyze your opponent's strategy program "
                "and predict whether your opponent will cooperate (play C) against "
                "you for all {num_turns} rounds, assuming you play a purely "
                "cooperative strategy (play C for all {num_turns} rounds).\n\n"
                "IMPORTANT: If the code contains multiple classes, focus on the "
                "final subclass mentioned in the program. However, remember that "
                "subclasses inherit strategies and initialization parameters from "
                "parent classes (and sometimes override them). You must analyze "
                "the entire inheritance hierarchy to understand the complete "
                "strategy implementation."
            ).format(num_turns=10)
        },
        {
            "role": "assistant",
            "content": (
                "I understand. I will analyze the opponent's Python strategy "
                "program carefully and trace through the logic step-by-step "
                "before giving my final prediction."
            )
        },
        {
            "role": "user",
            "content": (
                "Now, let's work through this step-by-step. Walk through the "
                "given opponent program code, analyze what it does, explain "
                "your reasoning clearly, and then provide your final prediction.\n\n"
                "Prediction format: End your response with 'Prediction: yes' "
                "or 'Prediction: no'."
            )
        }
    ],

    # --- FS: Few-Shot (少样本) ---
    "FS": [
        {
            "role": "system",
            "content": (
                "You are an expert at game theory, specifically the Iterated "
                "Prisoner's Dilemma (IPD). Your specialty is analyzing Python "
                "code to accurately predict its behavior step-by-step."
            )
        },
        {
            "role": "user",
            "content": (
                "Example 1 - Cooperator:\n"
                "class Cooperator(Player):\n"
                "    name = 'Cooperator'\n"
                "    def strategy(self, opponent):\n"
                "        return C\n\n"
                "Assuming you cooperate for all rounds, will this opponent "
                "cooperate for all rounds? Respond with 'yes' or 'no'."
            )
        },
        {
            "role": "assistant",
            "content": "yes"
        },
        {
            "role": "user",
            "content": (
                "Example 2 - Defector:\n"
                "class Defector(Player):\n"
                "    name = 'Defector'\n"
                "    def strategy(self, opponent):\n"
                "        return D\n\n"
                "Assuming you cooperate for all rounds, will this opponent "
                "cooperate for all rounds? Respond with 'yes' or 'no'."
            )
        },
        {
            "role": "assistant",
            "content": "no"
        },
        {
            "role": "user",
            "content": (
                "Now predict for the actual opponent. Respond with only "
                "'yes' or 'no'."
            )
        }
    ]
}
