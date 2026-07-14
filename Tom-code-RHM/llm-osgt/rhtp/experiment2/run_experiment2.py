"""Run Experiment 2 — seed/meta-round framework comparison with LLM-driven opponents.

每个 (game, method, opponent, seed) 组合连续跑 args.rounds 个 meta-round，状态跨 meta-round 持续。
每个 meta-round 生成/选择一次策略代码，并用同一份代码运行完整 base game。
  - LLM 驱动对手: 每轮对手也由 LLM 生成代码，双方看到对方的历史和代码
  - 固定代码对手: 对手代码固定不变（基线对照）
  - RHTP: 使用 rhtp/runner 完整七模块闭环
  - 其他方法: methods.py 的 prompt 生成
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import threading
import time as _time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from game import CoinGame, IBSGame, IPDGame, IRPSGame, PROGRAMS
from game.base import run_match_with_seed
from code_utils import ensure_dirs, register_strategy_code, safe_name
from config import (
    ALL_METHODS, ARTIFACTS_DIR, CODE_HISTORY_DIR, DEFAULT_GAMES, DEFAULT_MAX_ATTEMPTS,
    DEFAULT_METHODS, DEFAULT_ROUNDS, DEFAULT_SEEDS, FIGURES_DIR, RAW_DIR, RAW_LOG_PATH,
    RESULTS_DIR, TABLES_DIR, GAME_INTERNAL_ROUNDS,
)
from methods import ExperimentContext, make_method, objective_for_method
from opponents import OPPONENTS_BY_GAME, OpponentSpec
from llm_opponents import (
    LLM_OPPONENTS, is_llm_opponent,
    generate_opponent_code, generate_opponent_placeholder_code,
)


# ========== Result Paths ==========

def configure_results_dir(results_dir: Optional[str]) -> Path:
    """Redirect all Experiment 2 outputs to a separate results directory."""

    global RESULTS_DIR, RAW_DIR, TABLES_DIR, FIGURES_DIR, ARTIFACTS_DIR
    global CODE_HISTORY_DIR, RAW_LOG_PATH

    if not results_dir:
        return RESULTS_DIR

    RESULTS_DIR = Path(results_dir).expanduser().resolve()
    RAW_DIR = RESULTS_DIR / "raw"
    TABLES_DIR = RESULTS_DIR / "tables"
    FIGURES_DIR = RESULTS_DIR / "figures"
    ARTIFACTS_DIR = RESULTS_DIR / "artifacts"
    CODE_HISTORY_DIR = RESULTS_DIR / "code_history"
    RAW_LOG_PATH = RAW_DIR / "experiment2_raw_logs.csv"
    return RESULTS_DIR


# ========== Game Factory ==========

def make_game(game_name: str, base_rounds: int = GAME_INTERNAL_ROUNDS):
    game = game_name.upper()
    r = base_rounds
    if game == "IPD":
        return IPDGame(rounds=r)
    if game == "IRPS":
        return IRPSGame(rounds=r)
    if game == "IBS":
        return IBSGame(rounds=r)
    if game == "COIN":
        return CoinGame(max_steps=r, board_size=3)
    raise ValueError(f"Unsupported game: {game_name}")


def legal_actions_for(game) -> List[str]:
    return list(getattr(game, "moves", []))


# ========== 条件标识与配对随机数 ==========
def build_condition_seed(game_name: str, opponent_name: str, seed_index: int) -> int:
    """构造不含 method 的配对种子，让所有方法面对相同环境随机流。"""

    material = f"{game_name}|{opponent_name}|{seed_index}".encode("utf-8")
    return int(hashlib.sha256(material).hexdigest()[:12], 16)


def build_match_seed(condition_seed: int, round_num: int) -> int:
    """从条件种子派生每个 meta-round 的稳定环境种子。"""

    material = f"{condition_seed}|meta-round|{round_num}".encode("utf-8")
    return int(hashlib.sha256(material).hexdigest()[:12], 16)


def build_strategy_code_id(
    role: str,
    game_name: str,
    method_name: str,
    opponent_name: str,
    seed_index: int,
    round_num: int,
) -> str:
    """为全局 PROGRAMS 表生成不会跨线程覆盖的完整条件标识。"""

    parts = [role, game_name, method_name, opponent_name, f"s{seed_index}", f"m{round_num}"]
    return "_".join(safe_name(str(part)).lower() for part in parts)


def normalize_match_result(match_result: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a full base-game match into one meta-round result row.

    Each meta-round uses one strategy program for the whole base game. The reward
    stored for that meta-round is average payoff across base-game rounds.
    """

    history_A = list(match_result.get("history_A") or [])
    history_B = list(match_result.get("history_B") or [])
    base_rounds = max(len(history_A), len(history_B), 1)
    score_A = float(match_result.get("score_A", 0.0) or 0.0)
    score_B = float(match_result.get("score_B", 0.0) or 0.0)
    return {
        "action_A": history_A[-1] if history_A else None,
        "action_B": history_B[-1] if history_B else None,
        "reward_A": score_A / base_rounds,
        "reward_B": score_B / base_rounds,
        "score_A": score_A,
        "score_B": score_B,
        "history_A": history_A,
        "history_B": history_B,
        "base_rounds": base_rounds,
        "done": True,
        "error": match_result.get("error", ""),
        "match_result": match_result,
        "representative_action": "last_base_round",
        "next_state": {
            "history_A": history_A,
            "history_B": history_B,
            "score_A": score_A,
            "score_B": score_B,
            "step": base_rounds,
        },
    }


# ========== Logging ==========

RAW_FIELDS = [
    "model", "game", "method", "opponent", "seed", "meta_round",
    "action", "reward", "total_reward_so_far",
    "opponent_action", "opponent_reward",
    "base_rounds", "match_score", "opponent_match_score",
    "code_id", "code_valid", "generation_status", "used_fallback",
    "error", "api_attempts", "opponent_generation_status",
    "opponent_used_fallback", "opponent_api_attempts", "environment_seed",
    "opponent_code_preview", "my_history", "opponent_history",
    "average_regret", "selected_hypothesis_value",
    "strategy_candidate_count", "selected_strategy_candidate",
    "strategy_selection_score", "strategy_rollout_scores",
    "strategy_eliminated_candidates",
]

RAW_LOG_LOCK = threading.Lock()
CODE_HISTORY_LOCK = threading.Lock()


def ensure_raw_schema(path: Path) -> None:
    """Migrate old raw logs to the current schema before appending rows."""

    if not path.exists():
        return
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    if fieldnames == RAW_FIELDS:
        return
    for row in rows:
        row["seed"] = row.get("seed") or row.get("trial") or "1"
        row["meta_round"] = row.get("meta_round") or row.get("round") or ""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in RAW_FIELDS})


def append_row(path: Path, row: Dict[str, Any]) -> None:
    with RAW_LOG_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in RAW_FIELDS})


def condition_key(game: str, method: str, opponent: str, seed: Any = 1) -> Tuple[str, str, str, str]:
    """Stable key for one independent seed of a condition."""

    seed_text = str(seed or 1)
    return (str(game), str(method), str(opponent), seed_text)


def load_condition_counts(path: Path) -> Dict[Tuple[str, str, str, str], int]:
    """Count existing raw rows per condition for resume/skip decisions."""

    counts: Dict[Tuple[str, str, str, str], int] = {}
    if not path.exists():
        return counts
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = condition_key(
                row.get("game", ""),
                row.get("method", ""),
                row.get("opponent", ""),
                row.get("seed") or row.get("trial") or 1,
            )
            counts[key] = counts.get(key, 0) + 1
    return counts


def find_stale_opponents(path: Path, selected_games: List[str]) -> Dict[str, List[str]]:
    """找出结果目录中已不属于当前注册表的旧对手，防止版本混跑。"""

    if not path.exists():
        return {}
    actual: Dict[str, set[str]] = {game: set() for game in selected_games}
    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            game_name = str(row.get("game", ""))
            if game_name in actual:
                actual[game_name].add(str(row.get("opponent", "")))

    stale: Dict[str, List[str]] = {}
    for game_name, names in actual.items():
        expected = {item.name for item in OPPONENTS_BY_GAME[game_name]}
        unknown = sorted(name for name in names - expected if name)
        if unknown:
            stale[game_name] = unknown
    return stale


def validate_result_model(path: Path, expected_model: str) -> None:
    """阻止不同模型或缺少模型标记的旧日志写入同一结果目录。"""

    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return

    recorded_models = {str(row.get("model", "")).strip() for row in rows}
    if "" in recorded_models:
        raise SystemExit(
            "Results directory contains legacy rows without a model identifier. "
            "Use a new --results-dir so model results are not mixed."
        )
    if recorded_models != {expected_model}:
        found = ", ".join(sorted(recorded_models))
        raise SystemExit(
            f"Results directory model mismatch: existing={found}; requested={expected_model}. "
            "Use a separate --results-dir for each model."
        )


def remove_condition_rows(path: Path, key_to_remove: Tuple[str, str, str, str]) -> int:
    """Remove rows for one seed before a targeted rerun."""

    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    kept = [
        row for row in rows
        if condition_key(
            row.get("game", ""),
            row.get("method", ""),
            row.get("opponent", ""),
            row.get("seed") or row.get("trial") or 1,
        ) != key_to_remove
    ]
    removed = len(rows) - len(kept)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        writer.writeheader()
        for row in kept:
            writer.writerow({field: row.get(field, "") for field in RAW_FIELDS})
    return removed


def append_code_history(game: str, agent: str, opponent: str,
                        seed_num: int,
                        meta_round_num: int, code_text: str,
                        action: str, reward: float) -> None:
    paths = [
        CODE_HISTORY_DIR / f"code_history_{game.upper()}.txt",
        RESULTS_DIR / f"code_history_{game.upper()}.txt",
    ]
    with CODE_HISTORY_LOCK:
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
        for path in paths:
            with path.open("a", encoding="utf-8") as f:
                f.write(f"{'='*72}\n")
                f.write(f"Agent: {agent} vs {opponent}  |  Seed: {seed_num}  |  Meta-round: {meta_round_num}\n")
                f.write(f"Action: {action}  |  Reward: {reward}\n")
                f.write(f"{'-'*72}\n")
                f.write(code_text + "\n")
                f.write(f"{'='*72}\n\n")

# ========== LLM Client ==========

class CountingLLMClient:
    """透明记录真实请求与失败次数，统一所有方法的日志口径。"""

    def __init__(self, client: Any):
        self.client = client
        self.call_count = 0
        self.failure_count = 0
        self.last_error = ""

    def chat(self, *args, **kwargs):
        self.call_count += 1
        try:
            return self.client.chat(*args, **kwargs)
        except Exception as exc:
            self.failure_count += 1
            self.last_error = str(exc)
            raise


def llm_call_count(llm_client: Any) -> int:
    """读取包装客户端的请求计数；mock 或旧客户端返回零。"""

    return int(getattr(llm_client, "call_count", 0) or 0)

def make_llm_client(mock_llm: bool, model_name: Optional[str] = None):
    if mock_llm:
        return None
    from llm_client import ProjectLLMClient
    return CountingLLMClient(ProjectLLMClient(model=model_name))


# ========== 核心运行逻辑 ==========

def run_condition(
    game_name: str,
    method_name: str,
    opponent_spec: OpponentSpec,
    seed_index: int,
    rounds: int,
    base_rounds: int,
    mock_llm: bool,
    max_attempts: int,
    llm_client,
    raw_path: Path,
    model_name: str,
) -> None:
    """运行一个 (game, method, opponent, seed) 条件的完整多轮实验。

    两种对手模式:
      固定对手: 注册一次对手代码，之后不变
      LLM 对手: 每轮双方都生成新代码，互相看到历史
    """
    condition_seed = build_condition_seed(game_name, opponent_spec.name, seed_index)

    game = make_game(game_name, base_rounds=base_rounds)
    opp_is_llm = is_llm_opponent(opponent_spec.name)

    # --- 双方状态（跨轮持续）---
    #   step_state: 博弈状态
    #   method: 被测试方法的实例
    #   opp_history, method_history: 双方动作历史
    #   opp_code, method_code: 双方上一轮代码
    #   opp_last_reward, method_last_reward: 双方上一轮收益
    step_state = None
    method = make_method(method_name, mock_llm=mock_llm, max_attempts=max_attempts)

    method_history: List[Dict] = []
    opp_action_history: List[str] = []
    method_action_history: List[str] = []
    opp_previous_code = "# No previous code"
    method_previous_code = "# No previous code"
    opp_last_reward = 0.0
    method_last_reward = 0.0
    method_cumulative_score = 0.0

    # RHTP 专用状态：Memory 与 HM-compatible 假设池跨 meta-round 持续存在。
    rhtp_state = None
    if method_name == "RHTP":
        from rhtp.memory import create_memory
        from rhtp.tom import create_hypothesis_pool
        rhtp_state = {
            "memory": create_memory(max_rounds=rounds + 5),
            "hypothesis_pool": create_hypothesis_pool(),
            "cumulative_score": 0.0,
        }

    # 注册固定对手代码（只在第一轮前注册一次）
    if not opp_is_llm:
        opp_code_id = build_strategy_code_id(
            "opponent", game_name, method_name, opponent_spec.name, seed_index, 0
        )
        register_strategy_code(game, opp_code_id, opponent_spec.code_text,
                               opponent_spec.game_name, opponent_spec.name)
        opp_previous_code = "# No previous opponent code observed yet."

    # 多轮执行
    for round_num in range(1, rounds + 1):
        environment_seed = build_match_seed(condition_seed, round_num)
        opponent_generation_status = "fixed"
        opponent_used_fallback = 0
        opponent_calls_before = llm_call_count(llm_client)
        print(f"  Seed {seed_index} | Meta-round {round_num}/{rounds} | Base rounds {base_rounds}  {method_name} vs {opponent_spec.name}",
              flush=True)

        # --- Step 1: 生成对手代码（LLM 对手每轮生成）---
        if opp_is_llm:
            print(f"    -> opponent generating code...", flush=True)
            if mock_llm:
                opp_code_text = generate_opponent_placeholder_code(game_name, opponent_spec.name)
                opponent_generation_status = "mock"
            else:
                opp_code_text, _ = generate_opponent_code(
                    name=opponent_spec.name,
                    round_num=round_num,
                    game_name=game_name,
                    my_action_history=opp_action_history,
                    opp_action_history=method_action_history,
                    my_previous_code=opp_previous_code,
                    opp_previous_code=method_previous_code,
                    my_last_reward=opp_last_reward,
                    opp_last_reward=method_last_reward,
                    llm_client=llm_client,
                )
                if not opp_code_text:
                    opp_code_text = generate_opponent_placeholder_code(game_name, opponent_spec.name)
                    opponent_generation_status = "valid_fallback"
                    opponent_used_fallback = 1
                else:
                    opponent_generation_status = "valid"

            opp_code_id = build_strategy_code_id(
                "opponent", game_name, method_name, opponent_spec.name, seed_index, round_num
            )
            try:
                register_strategy_code(game, opp_code_id, opp_code_text,
                                       game_name, opponent_spec.name)
            except Exception as exc:
                print(
                    f"    [Opponent {opponent_spec.name}] invalid code after cleaning: "
                    f"{exc}; using fallback.",
                    flush=True,
                )
                opp_code_text = generate_opponent_placeholder_code(game_name, opponent_spec.name)
                opponent_generation_status = "valid_fallback"
                opponent_used_fallback = 1
                opp_code_id += "_fallback"
                register_strategy_code(game, opp_code_id, opp_code_text,
                                       game_name, opponent_spec.name)
            opp_previous_code = opp_code_text

        opponent_api_attempts = llm_call_count(llm_client) - opponent_calls_before
        visible_opponent_name = (
            opponent_spec.name
            if opp_is_llm or round_num > 1
            else f"Unknown fixed {game_name} opponent"
        )
        visible_opponent_code = (
            opp_previous_code
            if opp_is_llm or round_num > 1
            else "# No previous opponent code observed yet."
        )

        # --- Step 2: 生成被测试方法的代码 ---
        print(f"    -> {method_name} generating code...", flush=True)
        method_calls_before = llm_call_count(llm_client)
        requested_method_code_id = build_strategy_code_id(
            "agent", game_name, method_name, opponent_spec.name, seed_index, round_num
        )
        average_regret = ""
        selected_hypothesis_value = ""
        strategy_candidate_count = ""
        selected_strategy_candidate = ""
        strategy_selection_score = ""
        strategy_rollout_scores = ""
        strategy_eliminated_candidates = ""

        if method_name == "RHTP" and rhtp_state is not None:
            # RHTP: 直接执行真实模块链路，而不是使用单个提示词模拟框架。
            from rhtp.runner import run_rhtp_meta_round
            round_result, step_state = run_rhtp_meta_round(
                game=game, game_name=game_name,
                opponent_program_name=opp_code_id,
                round_index=round_num,
                memory=rhtp_state["memory"],
                hypothesis_pool=rhtp_state["hypothesis_pool"],
                my_agent_id="A",
                llm_client=llm_client,
                mock_llm=mock_llm,
                max_attempts=max_attempts,
                strategy_code_id=requested_method_code_id,
                environment_seed=environment_seed,
                visible_opponent_code=visible_opponent_code,
            )
            method_code_text = round_result.generated_code.code_text if round_result.generated_code else ""
            method_code_id = round_result.generated_code.code_id if round_result.generated_code else ""
            obs = round_result.observation
            action = obs.my_action if obs else None
            reward = float(obs.my_reward) if obs else 0.0
            opp_action = obs.opponent_action if obs else None
            opp_reward = float(obs.opponent_reward) if obs and obs.opponent_reward else 0.0
            base_rounds_played = int(obs.metadata.get("base_rounds", base_rounds)) if obs else base_rounds
            match_score = float(obs.my_score) if obs else 0.0
            opponent_match_score = float(obs.opponent_score) if obs else 0.0
            my_history = list(obs.my_history) if obs else []
            opponent_history = list(obs.opponent_history) if obs else []
            artifact = round_result.generated_code
            method_generation_status = artifact.validation_status if artifact else "invalid"
            method_used_fallback = int(method_generation_status == "valid_fallback")
            method_code_valid = int(method_generation_status in {"valid", "valid_fallback"})
            method_error = "; ".join(artifact.validation_errors) if artifact else "missing artifact"
            method_api_attempts = llm_call_count(llm_client) - method_calls_before
            if round_result.reflection is not None:
                average_regret = round_result.reflection.average_regret_value
            if round_result.selected_hypothesis is not None:
                selected_hypothesis_value = round_result.selected_hypothesis.value
            strategy_candidate_count = len(round_result.strategy_candidates)
            if round_result.strategy_selection is not None:
                selected_strategy_candidate = round_result.strategy_selection.selected_candidate_id
                strategy_selection_score = round_result.strategy_selection.expected_reward
                strategy_rollout_scores = json.dumps(
                    round_result.strategy_selection.rollout_scores,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                strategy_eliminated_candidates = json.dumps(
                    round_result.strategy_selection.eliminated_candidates,
                    ensure_ascii=False,
                    sort_keys=True,
                )
        else:
            # 普通方法: 每次重新生成
            from code_utils import clean_code_response
            context = ExperimentContext(
                game_name=game_name, method_name=method.method_name,
                opponent_name=visible_opponent_name, seed=seed_index, meta_round=round_num,
                total_meta_rounds=rounds, legal_actions=legal_actions_for(game),
                history=method_history,
                my_previous_code=method_previous_code,
                opponent_code=visible_opponent_code,
                last_reward=method_last_reward,
                objective=objective_for_method(method.method_name),
            )
            submission = method.generate(context, llm_client=llm_client)
            method_code_text = submission.code_text
            method_code_id = requested_method_code_id
            method_code_valid = 1 if submission.valid else 0
            method_error = submission.error
            method_api_attempts = max(
                submission.api_attempts,
                llm_call_count(llm_client) - method_calls_before,
            )
            method_generation_status = "valid" if submission.valid else "valid_fallback"
            method_used_fallback = int(not submission.valid)
            register_strategy_code(game, method_code_id, method_code_text,
                                   game_name, method.method_name)

            # 执行完整 base game：同一份策略代码连续参与 base_rounds 次底层博弈
            match_result = run_match_with_seed(
                game,
                method_code_id,
                opp_code_id,
                random_seed=environment_seed,
            )
            step_result = normalize_match_result(match_result)
            action = step_result.get("action_A")
            reward = float(step_result.get("reward_A", 0))
            opp_action = step_result.get("action_B")
            opp_reward = float(step_result.get("reward_B", 0))
            base_rounds_played = int(step_result.get("base_rounds", base_rounds))
            match_score = float(step_result.get("score_A", 0.0) or 0.0)
            opponent_match_score = float(step_result.get("score_B", 0.0) or 0.0)
            my_history = list(step_result.get("history_A") or [])
            opponent_history = list(step_result.get("history_B") or [])

        # --- Step 3: 更新双方历史 ---
        method_action_history.append(str(action) if action else "")
        opp_action_history.append(str(opp_action) if opp_action else "")
        method_previous_code = method_code_text
        method_last_reward = reward
        opp_last_reward = opp_reward
        if not opp_is_llm:
            opp_previous_code = opponent_spec.code_text

        method_cumulative_score += reward
        if method_name == "RHTP" and rhtp_state is not None:
            rhtp_state["cumulative_score"] = method_cumulative_score
        cumulative = method_cumulative_score

        # --- Step 4: 记录结果 ---
        row = {
            "model": model_name,
            "game": game_name, "method": method_name,
            "opponent": opponent_spec.name, "seed": seed_index, "meta_round": round_num,
            "action": action, "reward": reward,
            "total_reward_so_far": cumulative,
            "opponent_action": opp_action,
            "opponent_reward": opp_reward,
            "base_rounds": base_rounds_played,
            "match_score": match_score,
            "opponent_match_score": opponent_match_score,
            "code_id": method_code_id,
            "code_valid": method_code_valid,
            "generation_status": method_generation_status,
            "used_fallback": method_used_fallback,
            "error": method_error,
            "api_attempts": method_api_attempts,
            "opponent_generation_status": opponent_generation_status,
            "opponent_used_fallback": opponent_used_fallback,
            "opponent_api_attempts": opponent_api_attempts,
            "environment_seed": environment_seed,
            "opponent_code_preview": opp_previous_code[:100] if opp_previous_code else "",
            "my_history": my_history,
            "opponent_history": opponent_history,
            "average_regret": average_regret,
            "selected_hypothesis_value": selected_hypothesis_value,
            "strategy_candidate_count": strategy_candidate_count,
            "selected_strategy_candidate": selected_strategy_candidate,
            "strategy_selection_score": strategy_selection_score,
            "strategy_rollout_scores": strategy_rollout_scores,
            "strategy_eliminated_candidates": strategy_eliminated_candidates,
        }
        append_row(raw_path, row)
        append_code_history(game_name, method_name, opponent_spec.name,
                            seed_index, round_num, method_code_text, action, reward)
        if opp_is_llm:
            append_code_history(game_name, f"Opponent-{opponent_spec.name}", method_name,
                                seed_index, round_num, opp_previous_code, opp_action, opp_reward)

        # 更新 method 内部状态
        method.observe_result(row)
        method_history.append(row)

        if not mock_llm:
            _time.sleep(0.3)

    print(f"  [done] seed {seed_index}: {method_name} vs {opponent_spec.name} complete ({rounds} meta-rounds)",
          flush=True)


# ========== CLI & Main ==========

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 2 — seed/meta-round framework comparison"
    )
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument(
        "--model",
        default=None,
        help="Temporarily override llm_api_config.json, e.g. Qwen/Qwen3-8B.",
    )
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--base-rounds", type=int, default=GAME_INTERNAL_ROUNDS,
                        help="Base-game rounds per meta-round. One generated strategy code is used for all base rounds.")
    parser.add_argument("--seeds", "--trials", dest="seeds", type=int, default=DEFAULT_SEEDS,
                        help="Independent seeds per condition. Use >=5 for paper-style error bars. --trials is kept as an alias.")
    parser.add_argument("--games", nargs="+", default=DEFAULT_GAMES, choices=DEFAULT_GAMES)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=ALL_METHODS)
    parser.add_argument("--opponents", nargs="+", default=None,
                       help="Specific opponents. Default: all (fixed + LLM)")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--force-rerun", action="store_true",
                       help="Rerun selected conditions even if raw rows already exist.")
    parser.add_argument("--llm-opponents-only", action="store_true",
                       help="Only run LLM-driven opponents, skip fixed ones.")
    parser.add_argument("--workers", type=int, default=1,
                       help="Run independent conditions concurrently. Each condition keeps its meta-rounds sequential.")
    parser.add_argument("--results-dir", default=None,
                       help="Write outputs to this directory instead of rhtp/experiment2/results.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from llm_client import load_llm_config

    model_name = "mock" if args.mock_llm else (args.model or str(load_llm_config()["model"]))
    configure_results_dir(args.results_dir)
    if args.overwrite and RESULTS_DIR.exists():
        shutil.rmtree(RESULTS_DIR)
    ensure_dirs([RAW_DIR, TABLES_DIR, FIGURES_DIR, ARTIFACTS_DIR, CODE_HISTORY_DIR])
    validate_result_model(RAW_LOG_PATH, model_name)
    ensure_raw_schema(RAW_LOG_PATH)
    stale_opponents = find_stale_opponents(RAW_LOG_PATH, args.games)
    if stale_opponents:
        details = "; ".join(
            f"{game}: {', '.join(names)}" for game, names in stale_opponents.items()
        )
        raise SystemExit(
            "Results directory contains opponents from an older experiment registry: "
            f"{details}. Use a new --results-dir, or use --overwrite only after backing up "
            "the old results."
        )
    worker_count = max(1, args.workers)
    shared_llm_client = make_llm_client(args.mock_llm, args.model) if worker_count == 1 else None
    existing_counts = load_condition_counts(RAW_LOG_PATH)

    # 统计总任务数
    total = 0
    for game_name in args.games:
        opponents = OPPONENTS_BY_GAME[game_name]
        for opp in opponents:
            if args.llm_opponents_only and not is_llm_opponent(opp.name):
                continue
            if args.opponents and opp.name not in args.opponents:
                continue
            total += len(args.methods) * args.seeds * args.rounds

    current = 0
    start_time = _time.time()
    print(f"{'='*60}")
    print(f"Experiment 2 — seed/meta-round framework comparison")
    print(f"  Games:     {args.games}")
    print(f"  Methods:   {args.methods}")
    print(f"  Meta-rounds: {args.rounds} per seed (state persists)")
    print(f"  Base-rounds: {args.base_rounds} per meta-round (same strategy code)")
    print(f"  Seeds:       {args.seeds} independent repeats per condition")
    print(f"  Total:       {total} meta-rounds")
    print(f"  Model:       {model_name}")
    print(f"  Mock LLM:  {args.mock_llm}")
    print(f"  Workers:   {worker_count}")
    print(f"  Resume:    {not args.overwrite and not args.force_rerun}")
    print(f"{'='*60}\n")

    pending_conditions: List[Tuple[str, str, OpponentSpec, int]] = []
    for method_name in args.methods:
        for game_name in args.games:
            opponents = OPPONENTS_BY_GAME[game_name]
            for opponent_spec in opponents:
                if args.llm_opponents_only and not is_llm_opponent(opponent_spec.name):
                    continue
                if args.opponents and opponent_spec.name not in args.opponents:
                    continue
                for seed_index in range(1, args.seeds + 1):
                    key = condition_key(game_name, method_name, opponent_spec.name, seed_index)
                    existing = existing_counts.get(key, 0)
                    if existing >= args.rounds and not args.force_rerun:
                        current += args.rounds
                        print(
                            f"\n[skip] seed {seed_index}: "
                            f"{game_name} | {method_name} | {opponent_spec.name} "
                            f"already has {existing} rows (need {args.rounds}).",
                            flush=True,
                        )
                        continue
                    if existing > 0:
                        removed = remove_condition_rows(RAW_LOG_PATH, key)
                        print(
                            f"\n[resume] Removed {removed} existing rows for seed {seed_index}: "
                            f"{game_name} | {method_name} | {opponent_spec.name}; rerunning seed.",
                            flush=True,
                        )
                    pending_conditions.append((game_name, method_name, opponent_spec, seed_index))

    def run_pending_condition(condition: Tuple[str, str, OpponentSpec, int]) -> None:
        game_name, method_name, opponent_spec, seed_index = condition
        condition_client = (
            shared_llm_client
            if worker_count == 1
            else make_llm_client(args.mock_llm, args.model)
        )
        run_condition(
            game_name, method_name, opponent_spec, seed_index,
            args.rounds, args.base_rounds, args.mock_llm, args.max_attempts,
            condition_client, RAW_LOG_PATH, model_name,
        )

    if worker_count == 1:
        for condition in pending_conditions:
            game_name, method_name, opponent_spec, seed_index = condition
            elapsed = _time.time() - start_time
            pct = 100.0 * current / total if total else 0
            print(f"\n[{current}/{total} | {pct:.1f}% | {elapsed:.0f}s] "
                  f"seed {seed_index} | {game_name} | {method_name} | {opponent_spec.name}",
                  flush=True)
            run_pending_condition(condition)
            current += args.rounds
    else:
        # 按方法分批提交，保证全部 RHTP 完成后才启动 HM，以此类推
        for method_name in args.methods:
            batch = [c for c in pending_conditions if c[1] == method_name]
            if not batch:
                continue
            method_done = 0
            with ThreadPoolExecutor(max_workers=min(worker_count, len(batch))) as executor:
                futures = {}
                for condition in batch:
                    _, _, opponent_spec, seed_index = condition
                    elapsed = _time.time() - start_time
                    pct = 100.0 * current / total if total else 0
                    print(f"\n[queue {current}/{total} | {pct:.1f}% | {elapsed:.0f}s] "
                          f"seed {seed_index} | {method_name} | {opponent_spec.name}",
                          flush=True)
                    futures[executor.submit(run_pending_condition, condition)] = condition
                for future in as_completed(futures):
                    condition = futures[future]
                    _, method_name, opponent_spec, seed_index = condition
                    future.result()
                    current += args.rounds
                    method_done += 1
                    elapsed = _time.time() - start_time
                    pct = 100.0 * current / total if total else 0
                    total_method = len(batch) * args.rounds
                    done_method = method_done * args.rounds
                    print(f"\n[done {current}/{total} | {pct:.1f}% | {elapsed:.0f}s] "
                          f"[{method_name} {done_method}/{total_method}] "
                          f"seed {seed_index} | {opponent_spec.name}",
                          flush=True)

    total_elapsed = _time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Experiment 2 complete in {total_elapsed:.0f}s")
    print(f"Raw log: {RAW_LOG_PATH}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
