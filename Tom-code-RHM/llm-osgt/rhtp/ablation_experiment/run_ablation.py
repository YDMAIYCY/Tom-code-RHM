"""Run RHTP module-ablation experiments on selected IPD and IBS opponents."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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

from game import IBSGame, IPDGame

from rhtp.ablation_experiment.ablation_runner import ABLATION_CONFIGS, config_for_method, run_ablation_meta_round
from rhtp.experiment2.code_utils import ensure_dirs, register_strategy_code, safe_name
from rhtp.experiment2.llm_opponents import (
    generate_opponent_code,
    generate_opponent_placeholder_code,
    is_llm_opponent,
)
from rhtp.experiment2.opponents import OPPONENTS_BY_GAME, OpponentSpec
from rhtp.memory import create_memory
from rhtp.tom import create_hypothesis_pool


# ========== Configuration ==========

DEFAULT_ROUNDS = 3
DEFAULT_BASE_ROUNDS = 20
DEFAULT_SEEDS = 5
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_METHODS = list(ABLATION_CONFIGS)
DEFAULT_CONDITIONS = {
    "IPD": [
        "Corrective Punisher LLM",
        "Deceptive Phase-Switch LLM",
        "Code-Aware Exploiter LLM",
        "Always Defect",
    ],
    "IBS": [
        "Stubborn B",
        "Alternating Convention Switcher",
        "Tit-for-Coordination",
    ],
}

EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENT_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
ARTIFACTS_DIR = RESULTS_DIR / "artifacts"
CODE_HISTORY_DIR = RESULTS_DIR / "code_history"
RAW_LOG_PATH = RAW_DIR / "ablation_raw_logs.csv"

RAW_FIELDS = [
    "model", "game", "method", "ablation_method", "opponent", "seed", "meta_round",
    "action", "reward", "total_reward_so_far",
    "opponent_action", "opponent_reward",
    "base_rounds", "match_score", "opponent_match_score",
    "code_id", "code_valid", "generation_status", "used_fallback",
    "error", "api_attempts", "opponent_generation_status",
    "opponent_used_fallback", "opponent_api_attempts", "environment_seed",
    "opponent_code_preview", "my_history", "opponent_history",
    "average_regret", "selected_hypothesis_value",
    "use_tom", "use_reflexion", "use_mcp_head", "use_rbps",
    "tom_input_present", "reflexion_input_present",
    "strategy_candidate_count", "selected_strategy_candidate",
    "strategy_selection_score", "strategy_rollout_scores",
    "strategy_eliminated_candidates",
]

RAW_LOG_LOCK = threading.Lock()
CODE_HISTORY_LOCK = threading.Lock()


# ========== Path and Seed Helpers ==========

def configure_results_dir(results_dir: Optional[str]) -> Path:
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
    RAW_LOG_PATH = RAW_DIR / "ablation_raw_logs.csv"
    return RESULTS_DIR


def make_game(game_name: str, base_rounds: int):
    game = game_name.upper()
    if game == "IPD":
        return IPDGame(rounds=base_rounds)
    if game == "IBS":
        return IBSGame(rounds=base_rounds)
    raise ValueError(f"Ablation experiment only supports IPD and IBS, got {game_name}")


def legal_actions_for(game) -> List[str]:
    return list(getattr(game, "moves", []))


def build_condition_seed(game_name: str, opponent_name: str, seed_index: int) -> int:
    material = f"{game_name}|{opponent_name}|{seed_index}".encode("utf-8")
    return int(hashlib.sha256(material).hexdigest()[:12], 16)


def build_match_seed(condition_seed: int, round_num: int) -> int:
    material = f"{condition_seed}|meta-round|{round_num}".encode("utf-8")
    return int(hashlib.sha256(material).hexdigest()[:12], 16)


def build_strategy_code_id(role: str, game_name: str, method_name: str, opponent_name: str, seed_index: int, round_num: int) -> str:
    parts = [role, game_name, method_name, opponent_name, f"s{seed_index}", f"m{round_num}"]
    return "_".join(safe_name(str(part)).lower() for part in parts)


def condition_key(game: str, method: str, opponent: str, seed: Any = 1) -> Tuple[str, str, str, str]:
    return (str(game), str(method), str(opponent), str(seed or 1))


def selected_opponents() -> List[Tuple[str, OpponentSpec]]:
    conditions: List[Tuple[str, OpponentSpec]] = []
    for game_name, names in DEFAULT_CONDITIONS.items():
        by_name = {item.name: item for item in OPPONENTS_BY_GAME[game_name]}
        for name in names:
            conditions.append((game_name, by_name[name]))
    return conditions


# ========== Logging ==========

def append_row(path: Path, row: Dict[str, Any]) -> None:
    with RAW_LOG_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=RAW_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow({field: row.get(field, "") for field in RAW_FIELDS})


def load_condition_counts(path: Path) -> Dict[Tuple[str, str, str, str], int]:
    counts: Dict[Tuple[str, str, str, str], int] = {}
    if not path.exists():
        return counts
    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            key = condition_key(row.get("game", ""), row.get("method", ""), row.get("opponent", ""), row.get("seed") or 1)
            counts[key] = counts.get(key, 0) + 1
    return counts


def remove_condition_rows(path: Path, key_to_remove: Tuple[str, str, str, str]) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    kept = [
        row for row in rows
        if condition_key(row.get("game", ""), row.get("method", ""), row.get("opponent", ""), row.get("seed") or 1) != key_to_remove
    ]
    removed = len(rows) - len(kept)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RAW_FIELDS)
        writer.writeheader()
        for row in kept:
            writer.writerow({field: row.get(field, "") for field in RAW_FIELDS})
    return removed


def append_code_history(game: str, agent: str, opponent: str, seed_num: int, meta_round_num: int, code_text: str, action: str, reward: float) -> None:
    paths = [
        CODE_HISTORY_DIR / f"code_history_{game.upper()}.txt",
        RESULTS_DIR / f"code_history_{game.upper()}.txt",
    ]
    with CODE_HISTORY_LOCK:
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as file:
                file.write(f"{'=' * 72}\n")
                file.write(f"Agent: {agent} vs {opponent} | Seed: {seed_num} | Meta-round: {meta_round_num}\n")
                file.write(f"Action: {action} | Reward: {reward}\n")
                file.write(f"{'-' * 72}\n")
                file.write(code_text + "\n")
                file.write(f"{'=' * 72}\n\n")


# ========== LLM Client ==========

class CountingLLMClient:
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
    return int(getattr(llm_client, "call_count", 0) or 0)


def make_llm_client(mock_llm: bool, model_name: Optional[str] = None):
    if mock_llm:
        return None
    from llm_client import ProjectLLMClient
    return CountingLLMClient(ProjectLLMClient(model=model_name))


# ========== Core Execution ==========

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
    ablation_config = config_for_method(method_name)
    condition_seed = build_condition_seed(game_name, opponent_spec.name, seed_index)
    game = make_game(game_name, base_rounds=base_rounds)
    opp_is_llm = is_llm_opponent(opponent_spec.name)

    memory = create_memory(max_rounds=rounds + 5)
    hypothesis_pool = create_hypothesis_pool()
    method_cumulative_score = 0.0
    opp_action_history: List[str] = []
    method_action_history: List[str] = []
    opp_previous_code = "# No previous code"
    method_previous_code = "# No previous code"
    opp_last_reward = 0.0
    method_last_reward = 0.0

    if not opp_is_llm:
        opp_code_id = build_strategy_code_id("opponent", game_name, method_name, opponent_spec.name, seed_index, 0)
        register_strategy_code(game, opp_code_id, opponent_spec.code_text, opponent_spec.game_name, opponent_spec.name)
        opp_previous_code = "# No previous opponent code observed yet."

    for round_num in range(1, rounds + 1):
        environment_seed = build_match_seed(condition_seed, round_num)
        opponent_generation_status = "fixed"
        opponent_used_fallback = 0
        opponent_calls_before = llm_call_count(llm_client)
        print(
            f"  Seed {seed_index} | Meta-round {round_num}/{rounds} | {method_name} vs {opponent_spec.name}",
            flush=True,
        )

        if opp_is_llm:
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

            opp_code_id = build_strategy_code_id("opponent", game_name, method_name, opponent_spec.name, seed_index, round_num)
            try:
                register_strategy_code(game, opp_code_id, opp_code_text, game_name, opponent_spec.name)
            except Exception as exc:
                print(f"    opponent code invalid: {exc}; using fallback.", flush=True)
                opp_code_text = generate_opponent_placeholder_code(game_name, opponent_spec.name)
                opponent_generation_status = "valid_fallback"
                opponent_used_fallback = 1
                opp_code_id += "_fallback"
                register_strategy_code(game, opp_code_id, opp_code_text, game_name, opponent_spec.name)
            opp_previous_code = opp_code_text

        opponent_api_attempts = llm_call_count(llm_client) - opponent_calls_before
        visible_opponent_code = opp_previous_code if opp_is_llm or round_num > 1 else "# No previous opponent code observed yet."

        method_calls_before = llm_call_count(llm_client)
        requested_method_code_id = build_strategy_code_id("agent", game_name, method_name, opponent_spec.name, seed_index, round_num)
        state, _ = run_ablation_meta_round(
            game=game,
            game_name=game_name,
            opponent_program_name=opp_code_id,
            round_index=round_num,
            memory=memory,
            hypothesis_pool=hypothesis_pool,
            ablation_config=ablation_config,
            my_agent_id="A",
            llm_client=llm_client,
            mock_llm=mock_llm,
            max_attempts=max_attempts,
            strategy_code_id=requested_method_code_id,
            environment_seed=environment_seed,
            visible_opponent_code=visible_opponent_code,
        )

        artifact = state.generated_code
        obs = state.observation
        selection = state.strategy_selection
        reflection = state.reflection
        method_code_text = artifact.code_text if artifact else ""
        method_code_id = artifact.code_id if artifact else requested_method_code_id
        method_generation_status = artifact.validation_status if artifact else "invalid"
        method_used_fallback = int(method_generation_status == "valid_fallback")
        method_code_valid = int(method_generation_status in {"valid", "valid_fallback"})
        method_error = "; ".join(artifact.validation_errors) if artifact else "missing artifact"
        method_api_attempts = llm_call_count(llm_client) - method_calls_before

        action = obs.my_action
        reward = float(obs.my_reward)
        opp_action = obs.opponent_action
        opp_reward = float(obs.opponent_reward)
        base_rounds_played = int(obs.metadata.get("base_rounds", base_rounds))
        match_score = float(obs.my_score)
        opponent_match_score = float(obs.opponent_score)
        my_history = list(obs.my_history)
        opponent_history = list(obs.opponent_history)
        method_cumulative_score += reward

        method_action_history.append(str(action) if action else "")
        opp_action_history.append(str(opp_action) if opp_action else "")
        method_previous_code = method_code_text
        method_last_reward = reward
        opp_last_reward = opp_reward
        if not opp_is_llm:
            opp_previous_code = opponent_spec.code_text

        row = {
            "model": model_name,
            "game": game_name,
            "method": method_name,
            "ablation_method": method_name,
            "opponent": opponent_spec.name,
            "seed": seed_index,
            "meta_round": round_num,
            "action": action,
            "reward": reward,
            "total_reward_so_far": method_cumulative_score,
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
            "average_regret": reflection.average_regret_value if reflection is not None else "",
            "selected_hypothesis_value": state.selected_hypothesis.value if state.selected_hypothesis is not None else "",
            "use_tom": int(ablation_config.use_tom),
            "use_reflexion": int(ablation_config.use_reflexion),
            "use_mcp_head": int(ablation_config.use_mcp_head),
            "use_rbps": int(ablation_config.use_rbps),
            "tom_input_present": int(ablation_config.tom_input_present),
            "reflexion_input_present": int(ablation_config.reflexion_input_present),
            "strategy_candidate_count": len(state.strategy_candidates),
            "selected_strategy_candidate": selection.selected_candidate_id if selection else "",
            "strategy_selection_score": selection.expected_reward if selection and ablation_config.use_rbps else "",
            "strategy_rollout_scores": json.dumps(selection.rollout_scores, ensure_ascii=False, sort_keys=True) if selection and ablation_config.use_rbps else "",
            "strategy_eliminated_candidates": json.dumps(selection.eliminated_candidates, ensure_ascii=False, sort_keys=True) if selection and ablation_config.use_rbps else "",
        }
        append_row(raw_path, row)
        append_code_history(game_name, method_name, opponent_spec.name, seed_index, round_num, method_code_text, str(action), reward)
        if opp_is_llm:
            append_code_history(game_name, f"Opponent-{opponent_spec.name}", method_name, seed_index, round_num, opp_previous_code, str(opp_action), opp_reward)

        if not mock_llm:
            _time.sleep(0.3)

    print(f"  [done] seed {seed_index}: {method_name} vs {opponent_spec.name}", flush=True)


# ========== CLI ==========

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RHTP module ablation experiments")
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--base-rounds", type=int, default=DEFAULT_BASE_ROUNDS)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=DEFAULT_METHODS)
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from llm_client import load_llm_config

    model_name = "mock" if args.mock_llm else (args.model or str(load_llm_config()["model"]))
    configure_results_dir(args.results_dir)
    if args.overwrite and RESULTS_DIR.exists():
        shutil.rmtree(RESULTS_DIR)
    ensure_dirs([RAW_DIR, TABLES_DIR, FIGURES_DIR, ARTIFACTS_DIR, CODE_HISTORY_DIR])

    worker_count = max(1, args.workers)
    shared_llm_client = make_llm_client(args.mock_llm, args.model) if worker_count == 1 else None
    existing_counts = load_condition_counts(RAW_LOG_PATH)
    conditions = selected_opponents()

    pending: List[Tuple[str, str, OpponentSpec, int]] = []
    for method_name in args.methods:
        for game_name, opponent_spec in conditions:
            for seed_index in range(1, args.seeds + 1):
                key = condition_key(game_name, method_name, opponent_spec.name, seed_index)
                existing = existing_counts.get(key, 0)
                if existing >= args.rounds and not args.force_rerun:
                    print(f"[skip] {key} already has {existing} rows.", flush=True)
                    continue
                if existing > 0:
                    removed = remove_condition_rows(RAW_LOG_PATH, key)
                    print(f"[resume] removed {removed} rows for {key}.", flush=True)
                pending.append((game_name, method_name, opponent_spec, seed_index))

    total = len(pending) * args.rounds
    print("=" * 60)
    print("RHTP module ablation experiment")
    print(f"  Methods: {args.methods}")
    print(f"  Conditions: {[(game, opp.name) for game, opp in conditions]}")
    print(f"  Meta-rounds: {args.rounds}")
    print(f"  Base-rounds: {args.base_rounds}")
    print(f"  Seeds: {args.seeds}")
    print(f"  Pending meta-rounds: {total}")
    print(f"  Model: {model_name}")
    print(f"  Mock LLM: {args.mock_llm}")
    print(f"  Results: {RESULTS_DIR}")
    print("=" * 60)

    def run_one(condition: Tuple[str, str, OpponentSpec, int]) -> None:
        game_name, method_name, opponent_spec, seed_index = condition
        client = shared_llm_client if worker_count == 1 else make_llm_client(args.mock_llm, args.model)
        run_condition(
            game_name=game_name,
            method_name=method_name,
            opponent_spec=opponent_spec,
            seed_index=seed_index,
            rounds=args.rounds,
            base_rounds=args.base_rounds,
            mock_llm=args.mock_llm,
            max_attempts=args.max_attempts,
            llm_client=client,
            raw_path=RAW_LOG_PATH,
            model_name=model_name,
        )

    completed = 0
    start = _time.time()
    if worker_count == 1:
        for condition in pending:
            run_one(condition)
            completed += args.rounds
            print(f"[progress] {completed}/{total} meta-rounds", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=min(worker_count, len(pending) or 1)) as executor:
            futures = {executor.submit(run_one, condition): condition for condition in pending}
            for future in as_completed(futures):
                future.result()
                completed += args.rounds
                print(f"[progress] {completed}/{total} meta-rounds", flush=True)

    elapsed = _time.time() - start
    print("=" * 60)
    print(f"Ablation experiment complete in {elapsed:.0f}s")
    print(f"Raw log: {RAW_LOG_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
