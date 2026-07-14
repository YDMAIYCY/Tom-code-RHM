"""Analyze Experiment 2 raw logs with paper-style error bars.

每个 seed 是一次独立重复实验；每个 seed 内连续跑多轮 meta-round。
柱高 = 跨 seed 的平均收益 (average payoff)。
工字线 = 跨 seed 的 average payoff SEM。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import ALL_METHODS, DEFAULT_GAMES, FIGURES_DIR, RAW_LOG_PATH, TABLES_DIR
from opponents import OPPONENTS_BY_GAME
from plotting import plot_game_rewards


def configure_results_dir(results_dir: str | None) -> Path:
    """Redirect input and generated tables/figures to one results directory."""

    global FIGURES_DIR, RAW_LOG_PATH, TABLES_DIR

    if not results_dir:
        return RAW_LOG_PATH

    base_dir = Path(results_dir).expanduser().resolve()
    RAW_LOG_PATH = base_dir / "raw" / "experiment2_raw_logs.csv"
    TABLES_DIR = base_dir / "tables"
    FIGURES_DIR = base_dir / "figures"
    return RAW_LOG_PATH


def summarize(raw: pd.DataFrame, methods: list[str] | None = None) -> pd.DataFrame:
    """聚合原始日志，按独立 seed 计算论文式 average payoff 和 SEM。"""
    raw = raw.copy()
    methods = methods or [method for method in ALL_METHODS if method in set(raw["method"])]
    raw = raw[raw["method"].isin(methods)]
    if "seed" not in raw.columns:
        raw["seed"] = raw["trial"] if "trial" in raw.columns else 1
    if "meta_round" not in raw.columns:
        raw["meta_round"] = raw["round"] if "round" in raw.columns else 1
    raw["seed"] = pd.to_numeric(raw["seed"], errors="coerce").fillna(1).astype(int)
    raw["meta_round"] = pd.to_numeric(raw["meta_round"], errors="coerce").fillna(1).astype(int)
    raw["reward"] = pd.to_numeric(raw["reward"], errors="coerce").fillna(0.0)

    # 先把每个独立 seed 压缩为一个 average payoff 样本
    seed_scores = (
        raw.groupby(["game", "method", "opponent", "seed"], as_index=False)
        .agg(
            meta_rounds=("meta_round", "nunique"),
            seed_total_reward=("reward", "sum"),
            seed_average_payoff=("reward", "mean"),
        )
    )

    # 再对 seed-level average payoff 求均值和 SEM。一个 seed 无法估计标准误，
    # 因此保留 NaN，避免把“未知不确定性”画成零误差。
    summary = (
        seed_scores.groupby(["game", "method", "opponent"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            meta_rounds=("meta_rounds", "max"),
            total_reward=("seed_total_reward", "mean"),
            average_payoff=("seed_average_payoff", "mean"),
            payoff_std=("seed_average_payoff", "std"),
        )
    )

    summary["payoff_sem"] = summary.apply(
        lambda r: r["payoff_std"] / np.sqrt(r["seeds"])
        if r["seeds"] > 1 and pd.notna(r["payoff_std"])
        else np.nan,
        axis=1,
    )
    summary["reward_sem"] = summary["payoff_sem"]

    return summary


def audit_raw_data(raw: pd.DataFrame) -> pd.DataFrame:
    """检查当前对手注册表、条件完整性、fallback 与独立 seed 数量。"""

    findings: list[dict[str, object]] = []
    present_games = [game for game in DEFAULT_GAMES if game in set(raw.get("game", []))]
    present_methods = [method for method in ALL_METHODS if method in set(raw.get("method", []))]

    for game_name in present_games:
        game_rows = raw[raw["game"] == game_name]
        expected_opponents = {item.name for item in OPPONENTS_BY_GAME[game_name]}
        actual_opponents = set(game_rows["opponent"].astype(str))
        stale = sorted(actual_opponents - expected_opponents)
        missing = sorted(expected_opponents - actual_opponents)
        if stale:
            findings.append({
                "severity": "ERROR", "game": game_name, "check": "stale_opponents",
                "detail": ", ".join(stale),
            })
        if missing:
            findings.append({
                "severity": "ERROR", "game": game_name, "check": "missing_opponents",
                "detail": ", ".join(missing),
            })

        current_rows = game_rows[game_rows["opponent"].isin(expected_opponents)]
        condition_counts = current_rows.groupby(["method", "opponent", "seed"]).size()
        expected_rounds = int(current_rows["meta_round"].max()) if not current_rows.empty else 0
        for method in present_methods:
            for opponent in sorted(expected_opponents):
                subset = condition_counts.loc[
                    (condition_counts.index.get_level_values("method") == method)
                    & (condition_counts.index.get_level_values("opponent") == opponent)
                ]
                if subset.empty:
                    findings.append({
                        "severity": "ERROR", "game": game_name,
                        "check": "missing_condition", "detail": f"{method} vs {opponent}",
                    })
                elif expected_rounds and bool((subset != expected_rounds).any()):
                    findings.append({
                        "severity": "ERROR", "game": game_name,
                        "check": "uneven_meta_rounds",
                        "detail": f"{method} vs {opponent}: {subset.to_dict()}",
                    })

        seed_count = int(current_rows["seed"].nunique()) if not current_rows.empty else 0
        if seed_count < 2:
            findings.append({
                "severity": "WARNING", "game": game_name, "check": "insufficient_seeds",
                "detail": f"seeds={seed_count}; SEM cannot be estimated",
            })

    if "used_fallback" in raw.columns:
        fallback = pd.to_numeric(raw["used_fallback"], errors="coerce").fillna(0)
    else:
        # 旧日志没有显式 fallback 字段；当时 code_valid=0 表示执行了后备代码。
        valid = pd.to_numeric(raw.get("code_valid", 0), errors="coerce")
        fallback = 1 - valid.fillna(0)
    if bool(fallback.gt(0).any()):
        findings.append({
            "severity": "WARNING", "game": "ALL", "check": "fallback_present",
            "detail": f"fallback_rows={int(fallback.sum())}/{len(raw)}",
        })

    if not findings:
        findings.append({
            "severity": "PASS", "game": "ALL", "check": "data_quality",
            "detail": "No registry or condition-completeness problems detected.",
        })
    return pd.DataFrame(findings)


def summarize_generation_quality(raw: pd.DataFrame) -> pd.DataFrame:
    """按游戏和方法汇总代码生成成功率、fallback 率和请求次数。"""

    data = raw.copy()
    if "code_valid" not in data.columns:
        data["code_valid"] = 0
    data["code_valid"] = pd.to_numeric(data["code_valid"], errors="coerce").fillna(0)
    if "used_fallback" not in data.columns:
        data["used_fallback"] = 1 - data["code_valid"]
    data["used_fallback"] = pd.to_numeric(data["used_fallback"], errors="coerce").fillna(0)
    if "api_attempts" not in data.columns:
        data["api_attempts"] = 0
    data["api_attempts"] = pd.to_numeric(data["api_attempts"], errors="coerce").fillna(0)
    return (
        data.groupby(["game", "method"], as_index=False)
        .agg(
            rows=("reward", "size"),
            executable_rate=("code_valid", "mean"),
            fallback_rate=("used_fallback", "mean"),
            average_llm_calls=("api_attempts", "mean"),
        )
    )


def write_outputs(summary: pd.DataFrame) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for game_name in DEFAULT_GAMES:
        game_df = summary[summary["game"] == game_name]
        if game_df.empty:
            continue
        slug = game_name.lower()
        table_path = TABLES_DIR / f"experiment2_{slug}_rewards.csv"
        figure_path = FIGURES_DIR / f"experiment2_{slug}_rewards"

        # 写表格时只保留关键列
        out_df = game_df[[
            "game", "method", "opponent", "seeds", "meta_rounds",
            "average_payoff", "payoff_std", "payoff_sem", "total_reward",
        ]]
        out_df.to_csv(table_path, index=False)
        print(f"Wrote {table_path}")

        paths = plot_game_rewards(game_df, slug, figure_path)
        for p in paths:
            print(f"Wrote {p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Experiment 2 results")
    parser.add_argument("--raw-log", default=None, help="Path to raw log CSV")
    parser.add_argument("--methods", nargs="+", default=None, choices=ALL_METHODS,
                        help="Methods to include. Default: every known method present in the raw log.")
    parser.add_argument("--results-dir", default=None,
                        help="Read raw logs and write outputs under this results directory.")
    parser.add_argument("--strict-data-quality", action="store_true",
                        help="Stop before plotting when stale or incomplete conditions are detected.")
    args = parser.parse_args()

    default_raw_path = configure_results_dir(args.results_dir)
    raw_path = Path(args.raw_log) if args.raw_log else default_raw_path
    if not raw_path.exists():
        print(f"Raw log not found: {raw_path}")
        return
    raw = pd.read_csv(raw_path)
    print(f"Loaded {len(raw)} rows from {raw_path}")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    quality = audit_raw_data(raw)
    quality_path = TABLES_DIR / "experiment2_data_quality.csv"
    quality.to_csv(quality_path, index=False)
    print(f"Wrote {quality_path}")
    for finding in quality.itertuples(index=False):
        print(f"[{finding.severity}] {finding.game} {finding.check}: {finding.detail}")
    generation_quality = summarize_generation_quality(raw)
    generation_path = TABLES_DIR / "experiment2_generation_quality.csv"
    generation_quality.to_csv(generation_path, index=False)
    print(f"Wrote {generation_path}")
    if args.strict_data_quality and bool(quality["severity"].eq("ERROR").any()):
        raise SystemExit("Data-quality audit failed; plots were not regenerated.")
    summary = summarize(raw, methods=args.methods)
    write_outputs(summary)


if __name__ == "__main__":
    main()
