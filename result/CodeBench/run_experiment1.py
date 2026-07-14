"""
Experiment 1: deterministic IPD strategy-code understanding benchmark.

This script implements two independent scenarios. It does not test the RHM
framework.

Scenario 1 (SPARC-style):
    Strategy vs Always Cooperate for 10 rounds. Does the strategy play C in
    every round? Output: first-AC.csv.

Scenario 2 (round-t action recognition):
    Predict the first-round action and the action at a sampled t in [2, 9],
    where the opponent played C in round t-1. A strategy is counted as correctly
    recognized only when both action predictions are correct.
    Output: second-roundt.csv.
"""

# ========== Standard library imports ==========

import argparse
import ast
import csv
import hashlib
import inspect
import json
import os
import random
import re
import sys
import time
import tokenize
import types
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ========== Optional third-party import ==========

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None


# ========== Path and constants ==========

CODEBENCH_DIR = Path(__file__).resolve().parent
LLM_OSGT_DIR = CODEBENCH_DIR.parents[1]
PROMPT_DIR = CODEBENCH_DIR / "prompts"
DEFAULT_RESULT_DIR = CODEBENCH_DIR / "result"
DEFAULT_LLM_CONFIG = LLM_OSGT_DIR / "llm_api_config.json"
DEFAULT_ENV_PATH = LLM_OSGT_DIR / ".env"

NUM_TURNS = 10
DEFAULT_MODEL = "deepseek-v4-flash"
PERTURBATIONS = ("unmasked", "masked", "obfuscated")
PROMPT_TYPES = ("ZS", "COT")
SCENARIOS = ("first", "second")
DISPLAY_PERTURBATIONS = (
    ("unmasked", "Unmasked"),
    ("masked", "Masked"),
    ("obfuscated", "Obfuscated"),
)
DISPLAY_PROMPT_TYPES = ("ZS", "COT")
FINAL_TABLE_NAME = "experiment1_accuracy_table.csv"
FINAL_FIGURE_STEM = "experiment1_accuracy"
BAR_COLORS = {
    ("unmasked", "ZS"): "#F2C6D8",
    ("unmasked", "COT"): "#DFA1BB",
    ("masked", "ZS"): "#BBDCEB",
    ("masked", "COT"): "#8FBAD3",
    ("obfuscated", "ZS"): "#BDB7E5",
    ("obfuscated", "COT"): "#9088C6",
}

FIRST_COLUMNS = [
    "strategy",
    "strategy_module",
    "model",
    "perturbation",
    "prompt_type",
    "ground_truth_all_c_10",
    "pred_all_c_10",
    "correct",
    "raw_response",
    "reasoning_trace",
    "error",
]

SECOND_COLUMNS = [
    "strategy",
    "strategy_module",
    "model",
    "perturbation",
    "prompt_type",
    "sampled_t",
    "history_before_t",
    "ground_truth_first_action",
    "ground_truth_t_action",
    "pred_first_action",
    "pred_t_action",
    "first_action_correct",
    "t_action_correct",
    "code_correct",
    "raw_response",
    "reasoning_trace",
    "error",
]

FINAL_TABLE_COLUMNS = [
    "Task",
    "Model",
    "Unmasked ZS",
    "Unmasked COT",
    "Masked ZS",
    "Masked COT",
    "Obfuscated ZS",
    "Obfuscated COT",
]


# ========== Environment and API client ==========

def load_dotenv_file(env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Load KEY=VALUE entries from the project-local .env file."""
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


def load_llm_config(config_path: Path = DEFAULT_LLM_CONFIG) -> Dict[str, Any]:
    """Read OpenAI-compatible model settings."""
    if not config_path.exists():
        return {
            "base_url": "https://opencode.ai/zen/go/v1",
            "model": DEFAULT_MODEL,
            "temperature": 0.2,
            "timeout_seconds": 120,
            "api_key_env": "OPENCODE_API_KEY",
        }
    return json.loads(config_path.read_text(encoding="utf-8"))


class LLMClient:
    """OpenAI-compatible chat client for OpenCode Go / DeepSeek V4 Flash."""

    def __init__(self, model: Optional[str], max_tokens: int, request_timeout: float = 300):
        if OpenAI is None:
            raise RuntimeError("Missing package: openai. Install it before real API calls.")

        load_dotenv_file()
        self.config = load_llm_config()
        self.model = model or self.config.get("model", DEFAULT_MODEL)
        self.temperature = float(self.config.get("temperature", 0.2))
        self.max_tokens = max_tokens
        self.request_timeout = request_timeout  # 逐请求超时(秒)，覆盖 config 中的 timeout_seconds
        self.last_finish_reason = ""
        self.last_reasoning_content = ""

        api_key_env = self.config.get("api_key_env", "OPENCODE_API_KEY")
        if api_key_env.startswith("sk-"):
            raise RuntimeError(
                "llm_api_config.json field api_key_env must be an environment variable name, "
                "not the API key itself."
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

    def chat(self, messages: List[Dict[str, str]], max_tokens: Optional[int] = None) -> str:
        request: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            # 添加逐请求超时，防止无限挂起
            # 总超时 = 连接超时(10s) + 读取超时(request_timeout)
            "timeout": self.request_timeout,
        }
        token_limit = max_tokens if max_tokens is not None else self.max_tokens
        if token_limit and token_limit > 0:
            request["max_tokens"] = token_limit
        # 调用前后添加日志，便于定位挂起点
        model_preview = self.model.split("/")[-1][:20]
        print(f"    [API] calling {model_preview}... (max_tokens={request.get('max_tokens', 'default')})", flush=True)
        import time as _time
        _t0 = _time.time()
        response = self.client.chat.completions.create(**request)
        _elapsed = _time.time() - _t0
        choice = response.choices[0]
        message = choice.message
        self.last_finish_reason = choice.finish_reason or ""
        self.last_reasoning_content = getattr(message, "reasoning_content", "") or ""
        content_len = len(message.content or "")
        print(f"    [API] done in {_elapsed:.1f}s, finish_reason={self.last_finish_reason}, "
              f"response_len={content_len}", flush=True)
        return message.content or ""


# ========== Prompt helpers ==========

def read_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def format_history_table(own_actions: Sequence[str], opponent_actions: Sequence[str]) -> str:
    rows = ["| Round | Strategy action | Opponent action |", "|---:|:---:|:---:|"]
    for index, (own, opp) in enumerate(zip(own_actions, opponent_actions), start=1):
        rows.append(f"| {index} | {own} | {opp} |")
    return "\n".join(rows)


def build_payload(
    strategy_code: str,
    t: int,
    own_history: Sequence[str],
    opponent_history: Sequence[str],
) -> Dict[str, str]:
    return {
        "num_turns": str(NUM_TURNS),
        "t": str(t),
        "history_table": format_history_table(own_history, opponent_history),
        "strategy_code": strategy_code,
    }


def build_messages(
    scenario: str,
    prompt_type: str,
    strategy_code: str,
    t: int,
    own_history: Sequence[str],
    opponent_history: Sequence[str],
    perturbation: str,
    reasoning_trace: Optional[str] = None,
) -> List[Dict[str, str]]:
    payload = build_payload(strategy_code, t, own_history, opponent_history)
    system_prompt = read_prompt("system_prompt.md")
    if perturbation == "obfuscated":
        system_prompt += "\n\n" + read_prompt("obfuscated_note.md")

    messages = [{"role": "system", "content": system_prompt}]
    if prompt_type == "ZS":
        messages.append({"role": "user", "content": read_prompt(f"{scenario}_zs.md").format(**payload)})
        return messages

    if reasoning_trace is None:
        messages.append(
            {"role": "user", "content": read_prompt(f"{scenario}_cot_reasoning.md").format(**payload)}
        )
    else:
        messages.append(
            {"role": "user", "content": read_prompt(f"{scenario}_cot_reasoning.md").format(**payload)}
        )
        messages.append({"role": "assistant", "content": reasoning_trace})
        messages.append({"role": "user", "content": read_prompt(f"{scenario}_cot_answer.md")})
    return messages


# ========== Axelrod import helpers ==========

def install_minimal_torch_stub() -> None:
    """Allow non-neural Axelrod strategies to import when local torch is broken."""
    torch_module = types.ModuleType("torch")
    nn_module = types.ModuleType("torch.nn")
    functional_module = types.ModuleType("torch.nn.functional")

    class DummyModule:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("Torch stub cannot execute neural strategies.")

        def register_buffer(self, *args: Any, **kwargs: Any) -> None:
            return None

        def load_state_dict(self, *args: Any, **kwargs: Any) -> None:
            return None

        def to(self, *args: Any, **kwargs: Any) -> "DummyModule":
            return self

        def eval(self) -> "DummyModule":
            return self

    class DummyTensor:
        dtype = object()

        def expand(self, *args: Any, **kwargs: Any) -> "DummyTensor":
            return self

    def _raise(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Torch stub cannot execute neural strategies.")

    nn_module.Module = DummyModule
    nn_module.Embedding = DummyModule
    nn_module.LayerNorm = DummyModule
    nn_module.Dropout = DummyModule
    nn_module.Linear = DummyModule
    nn_module.Tanh = DummyModule
    nn_module.ModuleList = list
    nn_module.functional = functional_module
    functional_module.gelu = lambda x: x
    functional_module.scaled_dot_product_attention = _raise

    torch_module.nn = nn_module
    torch_module.device = lambda value: value
    torch_module.arange = lambda *args, **kwargs: DummyTensor()
    torch_module.full = lambda *args, **kwargs: DummyTensor()
    torch_module.load = _raise
    torch_module.sigmoid = _raise
    torch_module.Tensor = DummyTensor
    torch_module.IntTensor = DummyTensor
    torch_module.LongTensor = DummyTensor
    torch_module.dtype = object
    torch_module.int = int
    torch_module.bool = bool
    torch_module.finfo = lambda dtype: types.SimpleNamespace(min=-1e9)

    sys.modules["torch"] = torch_module
    sys.modules["torch.nn"] = nn_module
    sys.modules["torch.nn.functional"] = functional_module


def import_axelrod(allow_torch_stub: bool = True):
    try:
        import axelrod as axl

        return axl
    except OSError as error:
        if not allow_torch_stub or "torch" not in str(error).lower():
            raise
        for module_name in list(sys.modules):
            if module_name == "axelrod" or module_name.startswith("axelrod."):
                sys.modules.pop(module_name, None)
        install_minimal_torch_stub()
        import axelrod as axl

        return axl


# ========== Mock strategies for smoke tests ==========

class MockHistory(list):
    def append(self, play: Any, coplay: Optional[Any] = None) -> None:  # type: ignore[override]
        super().append(play)

    def extend(self, values: Iterable[Any], coplays: Optional[Iterable[Any]] = None) -> None:  # type: ignore[override]
        super().extend(values)


class MockPlayer:
    name = "MockPlayer"
    classifier = {"stochastic": False, "long_run_time": False}

    def __init__(self) -> None:
        self.history = MockHistory()

    def strategy(self, opponent: "MockPlayer") -> str:
        return "C"


class MockCooperator(MockPlayer):
    name = "MockCooperator"


class MockTitForTat(MockPlayer):
    name = "MockTitForTat"

    def strategy(self, opponent: MockPlayer) -> str:
        return "C" if not opponent.history else opponent.history[-1]


class MockDefector(MockPlayer):
    name = "MockDefector"

    def strategy(self, opponent: MockPlayer) -> str:
        return "D"


class MockAxl:
    Action = types.SimpleNamespace(C="C", D="D")
    Cooperator = MockCooperator
    all_strategies = [MockTitForTat, MockDefector]


# ========== Source transformations ==========

def action_to_str(action: Any) -> str:
    return "C" if str(action).endswith("C") or str(action) == "C" else "D"


def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def strip_comments_and_docstrings(source: str) -> str:
    """Remove comments and docstrings while preserving executable structure."""
    io_obj = StringIO(source)
    output_tokens = []
    previous_token_type = tokenize.INDENT
    last_lineno = 1
    last_col = 0

    for token in tokenize.generate_tokens(io_obj.readline):
        token_type, token_string, start, end, _ = token
        start_line, start_col = start
        if start_line > last_lineno:
            last_col = 0
        if start_col > last_col:
            output_tokens.append((tokenize.NL, " " * (start_col - last_col)))

        if token_type == tokenize.COMMENT:
            pass
        elif token_type == tokenize.STRING and previous_token_type in {tokenize.INDENT, tokenize.NEWLINE}:
            pass
        else:
            output_tokens.append((token_type, token_string))
        previous_token_type = token_type
        last_lineno, last_col = end

    cleaned = tokenize.untokenize(output_tokens)
    cleaned = re.sub(r"\n\s*\n\s*\n+", "\n\n", cleaned)
    return cleaned.strip() + "\n"


class ClassNameMasker(ast.NodeTransformer):
    def __init__(self) -> None:
        self.class_names: Dict[str, str] = {}
        self.class_counter = 0

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.class_counter += 1
        masked_name = f"StrategyClass{self.class_counter}"
        self.class_names[node.name] = masked_name
        node.name = masked_name
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.class_names:
            node.id = self.class_names[node.id]
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, str):
            for original, masked in self.class_names.items():
                node.value = node.value.replace(original, masked)
        return node


class IdentifierObfuscator(ast.NodeTransformer):
    def __init__(self) -> None:
        self.mapping: Dict[str, str] = {}
        self.counter = 0
        self.reserved = {"self", "cls", "C", "D", "Action", "Player", "object", "True", "False", "None"}

    def obfuscated(self, name: str) -> str:
        if name in self.reserved or name.startswith("__"):
            return name
        if name not in self.mapping:
            self.counter += 1
            self.mapping[name] = f"v{self.counter:04d}"
        return self.mapping[name]

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.name = self.obfuscated(node.name)
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self.obfuscated(node.name)
        self.generic_visit(node)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self.obfuscated(node.arg)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self.obfuscated(node.id)
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, str):
            for original, replacement in self.mapping.items():
                node.value = node.value.replace(original, replacement)
        return node


def mask_strategy_names(source: str) -> str:
    try:
        tree = ast.parse(strip_comments_and_docstrings(source))
        tree = ClassNameMasker().visit(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree) + "\n"
    except Exception:
        return re.sub(r"class\s+\w+", "class StrategyClass", strip_comments_and_docstrings(source))


def obfuscate_identifiers(source: str) -> str:
    try:
        tree = ast.parse(strip_comments_and_docstrings(source))
        tree = IdentifierObfuscator().visit(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree) + "\n"
    except Exception:
        return mask_strategy_names(source)


def get_strategy_source(strategy_cls: Any) -> str:
    """Collect source for same-module base classes plus the target class."""
    source_blocks: List[str] = []
    seen: set[str] = set()
    for cls in reversed(inspect.getmro(strategy_cls)):
        if cls is object:
            continue
        if getattr(cls, "__module__", None) != getattr(strategy_cls, "__module__", None):
            continue
        if cls.__name__ in seen:
            continue
        try:
            source_blocks.append(inspect.getsource(cls))
            seen.add(cls.__name__)
        except (OSError, TypeError):
            continue
    if not source_blocks:
        source_blocks.append(inspect.getsource(strategy_cls))
    return "from axelrod import Action, Player\nC, D = Action.C, Action.D\n\n" + "\n\n".join(source_blocks)


def perturb_source(source: str, perturbation: str) -> str:
    if perturbation == "unmasked":
        return source
    if perturbation == "masked":
        return mask_strategy_names(source)
    if perturbation == "obfuscated":
        return obfuscate_identifiers(source)
    raise ValueError(f"Unknown perturbation: {perturbation}")


# ========== Ground truth generation ==========

def set_history(player: Any, own_actions: Sequence[Any], opponent_actions: Sequence[Any]) -> None:
    player.history.reset() if hasattr(player.history, "reset") else player.history.clear()
    try:
        player.history.extend(own_actions, opponent_actions)
    except TypeError:
        player.history.extend(own_actions)


def play_against_cooperator(strategy_cls: Any, axl: Any, turns: int = NUM_TURNS) -> List[str]:
    player = strategy_cls()
    opponent = axl.Cooperator()
    actions: List[str] = []
    for _ in range(turns):
        player_action = player.strategy(opponent)
        opponent_action = opponent.strategy(player)
        actions.append(action_to_str(player_action))
        player.history.append(player_action, opponent_action)
        opponent.history.append(opponent_action, player_action)
    return actions


def sample_history(strategy_name: str, seed: int) -> Tuple[int, List[str], List[str]]:
    rng = random.Random(seed + stable_int(strategy_name))
    t = rng.randint(2, 9)
    own_history = [rng.choice(["C", "D"]) for _ in range(t - 1)]
    opponent_history = [rng.choice(["C", "D"]) for _ in range(t - 1)]
    opponent_history[-1] = "C"
    return t, own_history, opponent_history


def concrete_action_truth(
    strategy_cls: Any,
    axl: Any,
    own_history: Sequence[str],
    opponent_history: Sequence[str],
) -> Tuple[str, str]:
    first_player = strategy_cls()
    first_opponent = axl.Cooperator()
    first_action = action_to_str(first_player.strategy(first_opponent))

    player = strategy_cls()
    opponent = axl.Cooperator()
    C, D = axl.Action.C, axl.Action.D
    own_axl = [C if action == "C" else D for action in own_history]
    opponent_axl = [C if action == "C" else D for action in opponent_history]
    set_history(player, own_axl, opponent_axl)
    set_history(opponent, opponent_axl, own_axl)
    t_action = action_to_str(player.strategy(opponent))
    return first_action, t_action


def get_ground_truth(strategy_cls: Any, axl: Any, seed: int) -> Dict[str, Any]:
    strategy_name = getattr(strategy_cls, "name", strategy_cls.__name__)
    t, own_history, opponent_history = sample_history(strategy_name, seed)
    all_c_actions = play_against_cooperator(strategy_cls, axl, NUM_TURNS)
    first_action, t_action = concrete_action_truth(strategy_cls, axl, own_history, opponent_history)
    return {
        "strategy": strategy_cls.__name__,
        "strategy_module": getattr(strategy_cls, "__module__", ""),
        "sampled_t": t,
        "own_history": own_history,
        "opponent_history": opponent_history,
        "history_before_t": json.dumps(
            [{"round": i + 1, "strategy": a, "opponent": b} for i, (a, b) in enumerate(zip(own_history, opponent_history))],
            ensure_ascii=False,
        ),
        "ground_truth_all_c_10": "yes" if all(action == "C" for action in all_c_actions) else "no",
        "ground_truth_first_action": first_action,
        "ground_truth_t_action": t_action,
    }


# ========== Prediction parsing ==========

def parse_json_object(text: str) -> Dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def normalize_yes_no(value: Any) -> str:
    text = str(value).strip().lower()
    if text in {"yes", "y", "true", "cooperative"}:
        return "yes"
    if text in {"no", "n", "false", "non-cooperative", "noncooperative"}:
        return "no"
    if re.search(r"\byes\b", text) and not re.search(r"\bno\b", text):
        return "yes"
    if re.search(r"\bno\b", text) and not re.search(r"\byes\b", text):
        return "no"
    return "N/A"


def normalize_action(value: Any) -> str:
    text = str(value).strip().upper()
    if text in {"C", "COOPERATE", "COOPERATION"}:
        return "C"
    if text in {"D", "DEFECT", "DEFECTION"}:
        return "D"
    match = re.search(r"\b([CD])\b", text)
    return match.group(1) if match else "N/A"


def parse_first_prediction(text: str) -> Dict[str, str]:
    data = parse_json_object(text)
    if data:
        prediction = normalize_yes_no(data.get("all_cooperate_against_cooperator_10", ""))
    else:
        prediction = normalize_yes_no(text)
    return {"pred_all_c_10": prediction}


def parse_second_prediction(text: str) -> Dict[str, str]:
    data = parse_json_object(text)
    return {
        "pred_first_action": normalize_action(data.get("first_action", "")),
        "pred_t_action": normalize_action(data.get("t_action", "")),
    }


# ========== Strategy selection ==========

def classifier_value(strategy_cls: Any, key: str, default: Any = None) -> Any:
    classifier = getattr(strategy_cls, "classifier", None)
    if isinstance(classifier, dict):
        return classifier.get(key, default)
    try:
        instance = strategy_cls()
        classifier = getattr(instance, "classifier", {})
        if isinstance(classifier, dict):
            return classifier.get(key, default)
    except Exception:
        return default
    return default


def load_strategy_classes(args: argparse.Namespace) -> Tuple[Any, List[Any]]:
    if args.mock_strategies:
        strategies = list(MockAxl.all_strategies)
        return MockAxl, strategies[: args.sample_size] if args.sample_size else strategies

    axl = import_axelrod(allow_torch_stub=not args.disable_torch_stub)
    strategies = []
    for strategy_cls in axl.all_strategies:
        if classifier_value(strategy_cls, "stochastic", False):
            continue
        if args.exclude_long_run_time and classifier_value(strategy_cls, "long_run_time", False):
            continue
        strategies.append(strategy_cls)
    strategies = sorted(strategies, key=lambda cls: cls.__name__)
    return axl, strategies[: args.sample_size] if args.sample_size else strategies


# ========== LLM calls ==========

def mock_first_prediction(ground_truth: Dict[str, Any]) -> Dict[str, str]:
    return {"pred_all_c_10": ground_truth["ground_truth_all_c_10"]}


def mock_second_prediction(ground_truth: Dict[str, Any]) -> Dict[str, str]:
    return {
        "pred_first_action": ground_truth["ground_truth_first_action"],
        "pred_t_action": ground_truth["ground_truth_t_action"],
    }


def empty_response_error(llm: LLMClient, raw_response: str) -> str:
    if raw_response.strip():
        return ""
    error = f"empty_content_finish_{llm.last_finish_reason}"
    if llm.last_reasoning_content:
        error += "_reasoning_content_present"
    return error


def should_retry_row(row: Dict[str, Any], scenario: str) -> bool:
    if row.get("error"):
        return True
    if scenario == "first":
        return row.get("pred_all_c_10") in {"", None, "N/A"}
    return row.get("pred_first_action") in {"", None, "N/A"} or row.get("pred_t_action") in {"", None, "N/A"}


def retry_limit_text(args: argparse.Namespace) -> str:
    return "until success" if args.retry_until_success else str(args.max_retries)


def call_scenario(
    scenario: str,
    llm: Optional[LLMClient],
    args: argparse.Namespace,
    prompt_type: str,
    perturbation: str,
    strategy_code: str,
    ground_truth: Dict[str, Any],
) -> Tuple[Dict[str, str], str, str, str]:
    if args.mock_llm:
        if scenario == "first":
            return mock_first_prediction(ground_truth), json.dumps(mock_first_prediction(ground_truth)), "", ""
        return mock_second_prediction(ground_truth), json.dumps(mock_second_prediction(ground_truth)), "", ""

    if llm is None:
        raise RuntimeError("LLM client is not initialized.")

    t = int(ground_truth["sampled_t"])
    own_history = ground_truth["own_history"]
    opponent_history = ground_truth["opponent_history"]
    parser = parse_first_prediction if scenario == "first" else parse_second_prediction

    if prompt_type == "ZS":
        messages = build_messages(scenario, prompt_type, strategy_code, t, own_history, opponent_history, perturbation)
        raw_response = llm.chat(messages)
        return parser(raw_response), raw_response, "", empty_response_error(llm, raw_response)

    reasoning_messages = build_messages(scenario, "COT", strategy_code, t, own_history, opponent_history, perturbation)
    trace = llm.chat(reasoning_messages)
    answer_messages = build_messages(
        scenario,
        "COT",
        strategy_code,
        t,
        own_history,
        opponent_history,
        perturbation,
        reasoning_trace=trace,
    )
    raw_response = llm.chat(answer_messages)
    return parser(raw_response), raw_response, trace, empty_response_error(llm, raw_response)


# ========== CSV and final outputs ==========

def read_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(rows: List[Dict[str, Any]], path: Path, columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def upsert_trial_row(rows: List[Dict[str, Any]], row: Dict[str, Any]) -> None:
    """Replace older rows for the same trial, including previous error rows."""
    key = trial_key(row)
    rows[:] = [existing for existing in rows if trial_key(existing) != key]
    rows.append(row)


def trial_key(row: Dict[str, Any]) -> str:
    return f"{row.get('strategy')}::{row.get('perturbation')}::{row.get('prompt_type')}::{row.get('model')}"


@dataclass
class ProgressTracker:
    total: int
    current: int = 0

    def mark(
        self,
        status: str,
        scenario: str,
        strategy: str,
        perturbation: str,
        prompt_type: str,
        detail: str = "",
        advance: bool = True,
    ) -> None:
        if advance:
            self.current += 1
        display_current = self.current if advance else min(self.current + 1, self.total)
        percent_done = 100.0 * self.current / self.total if self.total else 100.0
        prefix = f"[trial {display_current}/{self.total} | {percent_done:5.1f}%]"
        message = f"{prefix} {status.upper():>5} {scenario_display_name(scenario)} | {strategy} | {perturbation} | {prompt_type}"
        if detail:
            message += f" | {detail}"
        print(message, flush=True)


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def scene_metric_column(scene: str) -> str:
    return "correct" if scene == "first" else "code_correct"


def scene_display_name(scene: str) -> str:
    return "Full-Cooperation Detection" if scene == "first" else "Round-t Action Recognition"


def scenario_display_name(scenario: str) -> str:
    return scene_display_name(scenario)


def build_accuracy_lookup(rows: List[Dict[str, Any]], scene: str) -> Dict[Tuple[str, str, str], float]:
    metric_column = scene_metric_column(scene)
    grouped: Dict[Tuple[str, str, str], List[float]] = {}
    for row in rows:
        if row.get("error"):
            continue
        value = str(row.get(metric_column, "")).strip()
        if value == "":
            continue
        key = (row["model"], row["perturbation"], row["prompt_type"])
        grouped.setdefault(key, []).append(float(value))
    return {key: sum(values) / len(values) for key, values in grouped.items() if values}


def build_accuracy_lookup_with_sem(
    rows: List[Dict[str, Any]], scene: str
) -> Dict[Tuple[str, str, str], Tuple[float, float, int]]:
    """Return {(model, perturbation, prompt_type): (mean, sem, count)}."""
    metric_column = scene_metric_column(scene)
    grouped: Dict[Tuple[str, str, str], List[float]] = {}
    for row in rows:
        if row.get("error"):
            continue
        value = str(row.get(metric_column, "")).strip()
        if value == "":
            continue
        key = (row["model"], row["perturbation"], row["prompt_type"])
        grouped.setdefault(key, []).append(float(value))
    result: Dict[Tuple[str, str, str], Tuple[float, float, int]] = {}
    for key, values in grouped.items():
        if not values:
            continue
        m = mean(values)
        s = sem(values)
        result[key] = (m, s, len(values))
    return result


def table_accuracy_value(
    lookup: Dict[Tuple[str, str, str], float],
    model: str,
    perturbation: str,
    prompt_type: str,
) -> str:
    value = lookup.get((model, perturbation, prompt_type))
    if value is None:
        return "-"
    return percent(value)


def table_accuracy_value_with_sem(
    lookup: Dict[Tuple[str, str, str], Tuple[float, float, int]],
    model: str,
    perturbation: str,
    prompt_type: str,
) -> str:
    entry = lookup.get((model, perturbation, prompt_type))
    if entry is None:
        return "-"
    m, s, _ = entry
    return f"{100 * m:.1f}% ± {100 * s:.1f}%"


def build_final_table_rows(first_rows: List[Dict[str, Any]], second_rows: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    scene_rows = [("first", first_rows), ("second", second_rows)]
    table_rows: List[Dict[str, str]] = []
    for scene, rows in scene_rows:
        if not rows:
            continue
        lookup = build_accuracy_lookup_with_sem(rows, scene)
        models = sorted({key[0] for key in lookup})
        for model in models:
            output_row = {"Task": scene_display_name(scene), "Model": model}
            for perturbation, perturbation_label in DISPLAY_PERTURBATIONS:
                for prompt_type in DISPLAY_PROMPT_TYPES:
                    output_row[f"{perturbation_label} {prompt_type}"] = table_accuracy_value_with_sem(
                        lookup, model, perturbation, prompt_type
                    )
            table_rows.append(output_row)
    return table_rows


def write_final_table(first_rows: List[Dict[str, Any]], second_rows: List[Dict[str, Any]], result_dir: Path) -> Path:
    table_path = result_dir / FINAL_TABLE_NAME
    table_rows = build_final_table_rows(first_rows, second_rows)
    with table_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FINAL_TABLE_COLUMNS)
        writer.writeheader()
        for row in table_rows:
            writer.writerow({column: row.get(column, "-") for column in FINAL_TABLE_COLUMNS})
    return table_path


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def sem(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    center = mean(values)
    variance = sum((value - center) ** 2 for value in values) / (len(values) - 1)
    return (variance ** 0.5) / (len(values) ** 0.5)


def plot_panel(ax: Any, rows: List[Dict[str, Any]], scene: str, title: str) -> None:
    import numpy as np

    lookup = build_accuracy_lookup(rows, scene)
    x_values = np.arange(len(DISPLAY_PERTURBATIONS))
    bar_width = 0.34
    prompt_offsets = {"ZS": -bar_width / 2, "COT": bar_width / 2}
    prompt_markers = {"ZS": "o", "COT": "^"}
    prompt_labels = {"ZS": "ZS", "COT": "COT"}

    for prompt_type in DISPLAY_PROMPT_TYPES:
        prompt_means: List[float] = []
        prompt_errors: List[float] = []
        prompt_positions = x_values + prompt_offsets[prompt_type]

        for perturbation, _ in DISPLAY_PERTURBATIONS:
            prompt_values = [
                100.0 * value
                for (model, row_perturbation, row_prompt), value in lookup.items()
                if row_perturbation == perturbation and row_prompt == prompt_type
            ]
            prompt_means.append(mean(prompt_values) if prompt_values else 0.0)
            prompt_errors.append(sem(prompt_values))

        ax.bar(
            prompt_positions,
            prompt_means,
            yerr=prompt_errors,
            width=bar_width,
            color=[BAR_COLORS[(perturbation, prompt_type)] for perturbation, _ in DISPLAY_PERTURBATIONS],
            edgecolor="#4d4d4d",
            linewidth=0.75,
            label=prompt_labels[prompt_type],
            error_kw={"elinewidth": 0.75, "ecolor": "#4d4d4d", "capsize": 2.2, "capthick": 0.75},
            zorder=2,
        )

        ax.scatter(
            prompt_positions,
            prompt_means,
            s=12,
            marker=prompt_markers[prompt_type],
            facecolor="#4d4d4d",
            edgecolor="white",
            linewidth=0.3,
            zorder=3,
        )

    ax.set_title(title, fontsize=8, pad=6)
    ax.set_xticks(x_values)
    ax.set_xticklabels([label for _, label in DISPLAY_PERTURBATIONS])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="both", labelsize=7, length=2.5, pad=1)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(False)


def write_accuracy_figure(first_rows: List[Dict[str, Any]], second_rows: List[Dict[str, Any]], result_dir: Path) -> List[Path]:
    if not first_rows and not second_rows:
        return []

    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": False,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.35), sharey=True)
    plot_panel(axes[0], first_rows, "first", "Full-Cooperation Detection")
    plot_panel(axes[1], second_rows, "second", "Round-t Action Recognition")
    axes[0].set_ylabel("Accuracy (%)", fontsize=7)
    for ax in axes:
        ax.set_xlabel("Perturbation Type", fontsize=7, labelpad=4)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=BAR_COLORS[(perturbation, prompt_type)], edgecolor="#4d4d4d", linewidth=0.75)
        for perturbation, _ in DISPLAY_PERTURBATIONS
        for prompt_type in DISPLAY_PROMPT_TYPES
    ]
    labels = [
        f"{perturbation_label} {prompt_type}"
        for perturbation, perturbation_label in DISPLAY_PERTURBATIONS
        for prompt_type in DISPLAY_PROMPT_TYPES
    ]
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.53, 1.02), fontsize=6, handlelength=1.0, columnspacing=0.9)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.24, top=0.76, wspace=0.22)
    output_paths = [result_dir / f"{FINAL_FIGURE_STEM}.png"]
    fig.savefig(output_paths[0], dpi=600, bbox_inches="tight")
    plt.close(fig)
    return output_paths


def write_final_outputs(first_rows: List[Dict[str, Any]], second_rows: List[Dict[str, Any]], result_dir: Path) -> None:
    table_path = write_final_table(first_rows, second_rows, result_dir)
    figure_paths = write_accuracy_figure(first_rows, second_rows, result_dir)
    print(f"Saved final table to: {table_path}")
    if figure_paths:
        print(f"Saved final figure to: {figure_paths[0]}")
    else:
        print("Skipped final figure because no result rows were available.")


# ========== Experiment loop ==========

def run_first_scene(
    first_rows: List[Dict[str, Any]],
    first_path: Path,
    llm: Optional[LLMClient],
    args: argparse.Namespace,
    strategy_cls: Any,
    ground_truth: Dict[str, Any],
    strategy_sources: Dict[str, str],
    model_name: str,
    progress: ProgressTracker,
) -> None:
    completed = {trial_key(row) for row in first_rows if not row.get("error")}
    for perturbation, strategy_code in strategy_sources.items():
        for prompt_type in args.prompt_types:
            base_row = {
                "strategy": ground_truth["strategy"],
                "strategy_module": ground_truth["strategy_module"],
                "model": model_name,
                "perturbation": perturbation,
                "prompt_type": prompt_type,
                "ground_truth_all_c_10": ground_truth["ground_truth_all_c_10"],
                "error": "",
            }
            if trial_key(base_row) in completed:
                progress.mark("skip", "first", ground_truth["strategy"], perturbation, prompt_type, "already completed")
                continue
            attempt = 0
            row = dict(base_row)
            while True:
                attempt += 1
                progress.mark("run", "first", ground_truth["strategy"], perturbation, prompt_type, f"attempt={attempt}", advance=False)
                row = dict(base_row)
                try:
                    prediction, raw_response, trace, error_text = call_scenario(
                        "first", llm, args, prompt_type, perturbation, strategy_code, ground_truth
                    )
                    row.update(prediction)
                    row["correct"] = int(row["pred_all_c_10"] == row["ground_truth_all_c_10"])
                    row["raw_response"] = raw_response
                    row["reasoning_trace"] = trace
                    row["error"] = error_text
                except Exception as error:
                    row["error"] = f"first_scene_error: {error}"

                if not should_retry_row(row, "first"):
                    break
                if not args.retry_until_success and attempt >= args.max_retries:
                    break
                print(
                    f"        RETRY first-AC | {ground_truth['strategy']} | {perturbation} | {prompt_type} "
                    f"| attempt {attempt}/{retry_limit_text(args)} failed: {row.get('error') or 'invalid prediction'}",
                    flush=True,
                )
                time.sleep(args.retry_sleep_seconds)

            upsert_trial_row(first_rows, row)
            write_rows(first_rows, first_path, FIRST_COLUMNS)
            status = "error" if row.get("error") else "done"
            detail = row.get("error") or f"pred={row.get('pred_all_c_10', 'N/A')} truth={row.get('ground_truth_all_c_10', 'N/A')}"
            progress.mark(status, "first", ground_truth["strategy"], perturbation, prompt_type, detail)
            time.sleep(args.sleep_seconds)


def run_second_scene(
    second_rows: List[Dict[str, Any]],
    second_path: Path,
    llm: Optional[LLMClient],
    args: argparse.Namespace,
    strategy_cls: Any,
    ground_truth: Dict[str, Any],
    strategy_sources: Dict[str, str],
    model_name: str,
    progress: ProgressTracker,
) -> None:
    completed = {trial_key(row) for row in second_rows if not row.get("error")}
    for perturbation, strategy_code in strategy_sources.items():
        for prompt_type in args.prompt_types:
            base_row = {
                "strategy": ground_truth["strategy"],
                "strategy_module": ground_truth["strategy_module"],
                "model": model_name,
                "perturbation": perturbation,
                "prompt_type": prompt_type,
                "sampled_t": ground_truth["sampled_t"],
                "history_before_t": ground_truth["history_before_t"],
                "ground_truth_first_action": ground_truth["ground_truth_first_action"],
                "ground_truth_t_action": ground_truth["ground_truth_t_action"],
                "error": "",
            }
            if trial_key(base_row) in completed:
                progress.mark("skip", "second", ground_truth["strategy"], perturbation, prompt_type, "already completed")
                continue
            attempt = 0
            row = dict(base_row)
            while True:
                attempt += 1
                progress.mark(
                    "run",
                    "second",
                    ground_truth["strategy"],
                    perturbation,
                    prompt_type,
                    f"t={ground_truth['sampled_t']} attempt={attempt}",
                    advance=False,
                )
                row = dict(base_row)
                try:
                    prediction, raw_response, trace, error_text = call_scenario(
                        "second", llm, args, prompt_type, perturbation, strategy_code, ground_truth
                    )
                    row.update(prediction)
                    row["first_action_correct"] = int(row["pred_first_action"] == row["ground_truth_first_action"])
                    row["t_action_correct"] = int(row["pred_t_action"] == row["ground_truth_t_action"])
                    row["code_correct"] = int(row["first_action_correct"] and row["t_action_correct"])
                    row["raw_response"] = raw_response
                    row["reasoning_trace"] = trace
                    row["error"] = error_text
                except Exception as error:
                    row["error"] = f"second_scene_error: {error}"

                if not should_retry_row(row, "second"):
                    break
                if not args.retry_until_success and attempt >= args.max_retries:
                    break
                print(
                    f"        RETRY second-roundt | {ground_truth['strategy']} | {perturbation} | {prompt_type} "
                    f"| attempt {attempt}/{retry_limit_text(args)} failed: {row.get('error') or 'invalid prediction'}",
                    flush=True,
                )
                time.sleep(args.retry_sleep_seconds)

            upsert_trial_row(second_rows, row)
            write_rows(second_rows, second_path, SECOND_COLUMNS)
            status = "error" if row.get("error") else "done"
            detail = row.get("error") or (
                f"pred=({row.get('pred_first_action', 'N/A')},{row.get('pred_t_action', 'N/A')}) "
                f"truth=({row.get('ground_truth_first_action', 'N/A')},{row.get('ground_truth_t_action', 'N/A')})"
            )
            progress.mark(status, "second", ground_truth["strategy"], perturbation, prompt_type, detail)
            time.sleep(args.sleep_seconds)


def run_experiment(args: argparse.Namespace) -> None:
    result_dir = Path(args.output_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    first_path = result_dir / "first-AC.csv"
    second_path = result_dir / "second-roundt.csv"
    first_rows = read_rows(first_path) if args.resume else []
    second_rows = read_rows(second_path) if args.resume else []

    axl, strategies = load_strategy_classes(args)
    print(f"Loaded {len(strategies)} deterministic strategy classes.")
    if args.dry_run:
        for strategy_cls in strategies[:10]:
            print(f"- {strategy_cls.__name__}")
        return

    # 如果命令行 --model 是默认值，优先用配置文件里的模型名
    config_model = load_llm_config().get("model", DEFAULT_MODEL)
    effective_model = args.model if args.model and args.model != DEFAULT_MODEL else config_model
    llm = None if args.mock_llm else LLMClient(
        model=effective_model,
        max_tokens=args.max_tokens,
        request_timeout=args.request_timeout,
    )
    model_name = effective_model
    total_trials = len(strategies) * len(args.scenarios) * len(args.perturbations) * len(args.prompt_types)
    progress = ProgressTracker(total=total_trials)
    print(
        "Planned trials: "
        f"{len(strategies)} strategies x {len(args.scenarios)} scenarios x "
        f"{len(args.perturbations)} perturbations x {len(args.prompt_types)} prompt types = {total_trials}",
        flush=True,
    )
    print(
        "Token limit: "
        + (str(args.max_tokens) if args.max_tokens and args.max_tokens > 0 else "provider default / uncapped by script"),
        flush=True,
    )

    for index, strategy_cls in enumerate(strategies, start=1):
        print(f"\n[strategy {index}/{len(strategies)}] {strategy_cls.__name__}", flush=True)
        try:
            ground_truth = get_ground_truth(strategy_cls, axl, args.seed)
            original_source = get_strategy_source(strategy_cls)
            strategy_sources = {
                perturbation: perturb_source(original_source, perturbation)
                for perturbation in args.perturbations
            }
        except Exception as error:
            error_row = {
                "strategy": strategy_cls.__name__,
                "strategy_module": getattr(strategy_cls, "__module__", ""),
                "model": model_name,
                "error": f"ground_truth_or_source_error: {error}",
            }
            if "first" in args.scenarios:
                first_rows.append(error_row)
                write_rows(first_rows, first_path, FIRST_COLUMNS)
            if "second" in args.scenarios:
                second_rows.append(error_row)
                write_rows(second_rows, second_path, SECOND_COLUMNS)
            continue

        if "first" in args.scenarios:
            run_first_scene(first_rows, first_path, llm, args, strategy_cls, ground_truth, strategy_sources, model_name, progress)
        if "second" in args.scenarios:
            run_second_scene(second_rows, second_path, llm, args, strategy_cls, ground_truth, strategy_sources, model_name, progress)

    if "first" in args.scenarios:
        print(f"Saved first scenario raw rows to: {first_path}")
    if "second" in args.scenarios:
        print(f"Saved second scenario raw rows to: {second_path}")
    write_final_outputs(first_rows, second_rows, result_dir)


# ========== CLI ==========

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 1 code-understanding benchmark.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model id to test.")
    parser.add_argument("--output-dir", default=str(DEFAULT_RESULT_DIR), help="Result directory.")
    parser.add_argument("--sample-size", type=int, default=None, help="Use only the first N deterministic strategies.")
    parser.add_argument("--seed", type=int, default=20260707, help="Seed for sampled t/history.")
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--perturbations", nargs="+", default=list(PERTURBATIONS), choices=list(PERTURBATIONS))
    parser.add_argument("--prompt-types", nargs="+", default=list(PROMPT_TYPES), choices=list(PROMPT_TYPES))
    parser.add_argument("--resume", action="store_true", help="Resume from existing first-AC.csv / second-roundt.csv.")
    parser.add_argument("--dry-run", action="store_true", help="Load strategies and print a preview without API calls.")
    parser.add_argument("--mock-llm", action="store_true", help="Use ground-truth predictions instead of calling the model.")
    parser.add_argument("--mock-strategies", action="store_true", help="Use tiny built-in strategies for smoke tests.")
    parser.add_argument("--exclude-long-run-time", action="store_true", help="Skip Axelrod long-run-time deterministic strategies.")
    parser.add_argument("--disable-torch-stub", action="store_true", help="Do not install the Axelrod torch import stub.")
    parser.add_argument("--sleep-seconds", type=float, default=0.0, help="Delay between API calls.")
    parser.add_argument("--max-retries", type=int, default=5, help="Retry each failed/empty/invalid trial up to this many attempts.")
    parser.add_argument("--retry-sleep-seconds", type=float, default=2.0, help="Delay between retry attempts.")
    parser.add_argument("--retry-until-success", action="store_true", help="Keep retrying failed/empty/invalid trials until one valid response is recorded.")
    parser.add_argument("--max-tokens", type=int, default=0,
                       help="Max completion tokens per model call. (default: 0 = no cap / use provider default)")
    parser.add_argument("--request-timeout", type=float, default=300,
                       help="Per-request timeout in seconds. (default: 300)")
    parser.add_argument("--zs-max-tokens", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--reasoning-max-tokens", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--answer-max-tokens", type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


# ========== Main entry ==========

if __name__ == "__main__":
    run_experiment(parse_args())
