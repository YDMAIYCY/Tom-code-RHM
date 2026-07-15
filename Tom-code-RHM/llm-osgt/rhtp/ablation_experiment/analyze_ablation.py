"""Analyze RHTP module-ablation raw logs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from textwrap import fill

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


# ========== Paths and Display ==========

EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENT_DIR / "results"
RAW_LOG_PATH = RESULTS_DIR / "raw" / "ablation_raw_logs.csv"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

METHOD_ORDER = [
    "RHTP",
    "RHTP(-ToM)",
    "RHTP(-Reflexion)",
    "RHTP(-MCPG&RBPS)",
]

METHOD_COLORS = {
    "RHTP": "#A5A3C3",
    "RHTP(-ToM)": "#AFDEF3",
    "RHTP(-Reflexion)": "#B9D2C8",
    "RHTP(-MCPG&RBPS)": "#E3AE98",
}


def configure_results_dir(results_dir: str | None) -> Path:
    global RESULTS_DIR, RAW_LOG_PATH, TABLES_DIR, FIGURES_DIR
    if not results_dir:
        return RAW_LOG_PATH
    RESULTS_DIR = Path(results_dir).expanduser().resolve()
    RAW_LOG_PATH = RESULTS_DIR / "raw" / "ablation_raw_logs.csv"
    TABLES_DIR = RESULTS_DIR / "tables"
    FIGURES_DIR = RESULTS_DIR / "figures"
    return RAW_LOG_PATH


# ========== Summaries ==========

def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data["seed"] = pd.to_numeric(data.get("seed", 1), errors="coerce").fillna(1).astype(int)
    data["meta_round"] = pd.to_numeric(data.get("meta_round", 1), errors="coerce").fillna(1).astype(int)
    data["reward"] = pd.to_numeric(data.get("reward", 0.0), errors="coerce").fillna(0.0)
    data["average_regret"] = pd.to_numeric(data.get("average_regret", np.nan), errors="coerce")
    data["strategy_candidate_count"] = pd.to_numeric(data.get("strategy_candidate_count", np.nan), errors="coerce")
    data["strategy_selection_score"] = pd.to_numeric(data.get("strategy_selection_score", np.nan), errors="coerce")

    seed_scores = (
        data.groupby(["game", "opponent", "method", "seed"], as_index=False)
        .agg(
            meta_rounds=("meta_round", "nunique"),
            seed_total_reward=("reward", "sum"),
            seed_average_payoff=("reward", "mean"),
            seed_average_regret=("average_regret", "mean"),
            seed_candidate_count=("strategy_candidate_count", "mean"),
            seed_selection_score=("strategy_selection_score", "mean"),
        )
    )

    summary = (
        seed_scores.groupby(["game", "opponent", "method"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            meta_rounds=("meta_rounds", "max"),
            average_payoff=("seed_average_payoff", "mean"),
            payoff_std=("seed_average_payoff", "std"),
            total_reward=("seed_total_reward", "mean"),
            average_regret=("seed_average_regret", "mean"),
            candidate_count=("seed_candidate_count", "mean"),
            selection_score=("seed_selection_score", "mean"),
        )
    )
    summary["payoff_sem"] = summary.apply(
        lambda row: row["payoff_std"] / np.sqrt(row["seeds"])
        if row["seeds"] > 1 and pd.notna(row["payoff_std"])
        else np.nan,
        axis=1,
    )
    ordered = pd.Categorical(summary["method"], categories=METHOD_ORDER, ordered=True)
    summary = summary.assign(_method_order=ordered).sort_values(["game", "opponent", "_method_order"])
    return summary.drop(columns=["_method_order"])


def summarize_generation_quality(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data["code_valid"] = pd.to_numeric(data.get("code_valid", 0), errors="coerce").fillna(0)
    data["used_fallback"] = pd.to_numeric(data.get("used_fallback", 0), errors="coerce").fillna(0)
    data["api_attempts"] = pd.to_numeric(data.get("api_attempts", 0), errors="coerce").fillna(0)
    data["strategy_candidate_count"] = pd.to_numeric(data.get("strategy_candidate_count", np.nan), errors="coerce")
    return (
        data.groupby(["game", "method"], as_index=False)
        .agg(
            rows=("reward", "size"),
            executable_rate=("code_valid", "mean"),
            fallback_rate=("used_fallback", "mean"),
            average_llm_calls=("api_attempts", "mean"),
            average_candidate_count=("strategy_candidate_count", "mean"),
        )
    )


# ========== Plotting ==========

def apply_style() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "svg.fonttype": "none",
    })


def _wrap_labels(labels: List[str], width: int = 14) -> List[str]:
    return [fill(label, width=width) for label in labels]


def _append_average_group(
    opponents: List[str],
    values: np.ndarray,
    sems: np.ndarray,
) -> tuple[List[str], np.ndarray, np.ndarray]:
    if not opponents or values.size == 0:
        return opponents, values, sems
    average_values = np.nanmean(values, axis=1, keepdims=True)
    average_sems = np.sqrt(np.nansum(np.square(sems), axis=1, keepdims=True)) / len(opponents)
    return opponents + ["Average"], np.hstack([values, average_values]), np.hstack([sems, average_sems])


def plot_game_rewards(summary: pd.DataFrame, game_name: str, output_stem: Path) -> List[Path]:
    apply_style()
    game_df = summary[summary["game"] == game_name].copy()
    if game_df.empty:
        return []

    opponents = list(dict.fromkeys(game_df["opponent"].tolist()))
    methods = [method for method in METHOD_ORDER if method in set(game_df["method"])]
    base_opponent_count = len(opponents)
    values = np.full((len(methods), len(opponents)), np.nan, dtype=float)
    sems = np.zeros((len(methods), len(opponents)), dtype=float)
    for method_idx, method in enumerate(methods):
        for opponent_idx, opponent in enumerate(opponents):
            row = game_df[(game_df["method"] == method) & (game_df["opponent"] == opponent)]
            if row.empty:
                continue
            values[method_idx, opponent_idx] = float(row["average_payoff"].iloc[0])
            sem = row["payoff_sem"].iloc[0]
            sems[method_idx, opponent_idx] = float(sem) if pd.notna(sem) else 0.0

    opponents, values, sems = _append_average_group(opponents, values, sems)
    x = np.arange(len(opponents), dtype=float)
    width = 0.68 / max(len(methods), 1)

    fig_width = max(6.8, len(opponents) * 0.95)
    fig, ax = plt.subplots(figsize=(fig_width, 3.2))

    for method_idx, method in enumerate(methods):
        offset = (method_idx - (len(methods) - 1) / 2) * width
        positions = x + offset
        ax.bar(
            positions,
            values[method_idx],
            width=width * 0.72,
            label=method,
            color=METHOD_COLORS.get(method, "#D8D8D8"),
            edgecolor="#303030",
            linewidth=0.5,
        )
        if np.any(sems[method_idx] > 0):
            ax.errorbar(
                positions,
                values[method_idx],
                yerr=sems[method_idx],
                fmt="none",
                ecolor="#303030",
                linewidth=0.65,
                capsize=0,
            )

    ax.set_ylabel("Average Payoff")
    ax.set_xlabel("Opponent")
    ax.set_xticks(x)
    ax.set_xticklabels(_wrap_labels(opponents), rotation=0, ha="center", fontsize=7)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.axhline(0, color="#707070", linewidth=0.7)
    if base_opponent_count > 0:
        ax.axvline(
            base_opponent_count - 0.5,
            color="#4A4A4A",
            linestyle="--",
            linewidth=0.8,
            zorder=1,
        )
    ax.grid(False)
    ax.margins(x=0.015)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=max(1, len(methods)),
        fontsize=7,
        handlelength=1.2,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    fig.tight_layout(pad=1.4)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [
        output_stem.with_suffix(".svg"),
        output_stem.with_suffix(".pdf"),
        output_stem.with_suffix(".png"),
    ]
    for path in paths:
        fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return paths


def write_outputs(summary: pd.DataFrame, generation_quality: pd.DataFrame) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = TABLES_DIR / "ablation_summary.csv"
    generation_path = TABLES_DIR / "ablation_generation_quality.csv"
    summary.to_csv(summary_path, index=False)
    generation_quality.to_csv(generation_path, index=False)
    print(f"Wrote {summary_path}")
    print(f"Wrote {generation_path}")

    for game_name in ["IPD", "IBS"]:
        output_stem = FIGURES_DIR / f"ablation_{game_name.lower()}_rewards"
        for path in plot_game_rewards(summary, game_name, output_stem):
            print(f"Wrote {path}")


# ========== CLI ==========

def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze RHTP ablation results")
    parser.add_argument("--raw-log", default=None)
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args()

    default_raw = configure_results_dir(args.results_dir)
    raw_path = Path(args.raw_log) if args.raw_log else default_raw
    if not raw_path.exists():
        print(f"Raw log not found: {raw_path}")
        return

    raw = pd.read_csv(raw_path)
    print(f"Loaded {len(raw)} rows from {raw_path}")
    summary = summarize(raw)
    generation_quality = summarize_generation_quality(raw)
    write_outputs(summary, generation_quality)


if __name__ == "__main__":
    main()
