"""Publication-style plotting helpers for Experiment 2.

使用跨 seed 的平均收益 (average_payoff) 绘图，每 (method, opponent) 一个柱子。
误差线 (工字线) 基于跨 seed average payoff 的 SEM。
"""

from __future__ import annotations

from pathlib import Path
from textwrap import fill
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ALL_METHODS, METHOD_COLORS, METHOD_DISPLAY_NAMES


# ========== Publication Style ==========

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#303030",
            "axes.grid": True,
            "grid.color": "#ECECEC",
            "grid.linewidth": 0.55,
            "grid.alpha": 1.0,
            "grid.linestyle": "-",
        }
    )


# ========== Data Preparation ==========

def ordered_values(
    game_df: pd.DataFrame, opponents: List[str], methods: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (average_payoff, payoff_sem) matrices shaped as methods x opponents.

    若新列不存在（旧版数据），回退到 total_reward/reward_sem。
    """
    # 缺失条件必须保持为 NaN；填零会把中断实验误当成零收益并污染 Average。
    values = np.full((len(methods), len(opponents)), np.nan, dtype=float)
    sems = np.zeros((len(methods), len(opponents)), dtype=float)
    value_column = "average_payoff" if "average_payoff" in game_df.columns else "total_reward"
    sem_column = "payoff_sem" if "payoff_sem" in game_df.columns else "reward_sem"
    has_sem = sem_column in game_df.columns

    for method_idx, method in enumerate(methods):
        for opponent_idx, opponent in enumerate(opponents):
            row = game_df[
                (game_df["method"] == method)
                & (game_df["opponent"] == opponent)
            ]
            if row.empty:
                continue
            values[method_idx, opponent_idx] = float(row[value_column].iloc[0])
            if has_sem:
                sem_val = float(row[sem_column].iloc[0])
                sems[method_idx, opponent_idx] = sem_val if not np.isnan(sem_val) else 0.0

    return values, sems


def append_average_group(
    opponents: List[str],
    values: np.ndarray,
    sems: np.ndarray,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Append an Average group separated from opponent-specific groups.

    平均柱高为各 opponent 的 average_payoff 均值。平均误差线使用各 opponent
    SEM 的平方和近似合成，避免把分组内 opponent 简单当作 seed 重复。
    """
    if not opponents or values.size == 0:
        return opponents, values, sems

    average_values = np.mean(values, axis=1, keepdims=True)
    average_sems = np.sqrt(np.sum(np.square(sems), axis=1, keepdims=True)) / len(opponents)
    return opponents + ["Average"], np.hstack([values, average_values]), np.hstack([sems, average_sems])


def wrap_labels(labels: List[str], width: int = 14) -> List[str]:
    return [fill(label, width=width) for label in labels]


# ========== Plotting ==========

def plot_game_rewards(
    summary: pd.DataFrame, game_slug: str, output_path: Path
) -> List[Path]:
    """Create one Nature-style grouped bar chart with error bars (工字线).

    使用 average_payoff（跨 seed 平均收益），每个 condition 一个柱子。
    误差线 = payoff_sem（跨 seed average payoff SEM）。
    """
    apply_publication_style()
    game_name_upper = (
        summary["game"].iloc[0] if not summary.empty else game_slug.upper()
    )

    opponents = list(dict.fromkeys(summary["opponent"].tolist()))
    methods = [m for m in ALL_METHODS if m in set(summary["method"])]
    values, sems = ordered_values(summary, opponents, methods)
    base_opponent_count = len(opponents)
    opponents, values, sems = append_average_group(opponents, values, sems)

    x = np.arange(len(opponents), dtype=float)
    group_width = 0.82
    bar_width = group_width / max(len(methods), 1)
    fig_width = max(8.6, len(opponents) * 1.25)
    fig, ax = plt.subplots(figsize=(fig_width, 4.0))

    ax.set_facecolor("white")

    for method_idx, method in enumerate(methods):
        offset = (method_idx - (len(methods) - 1) / 2) * bar_width
        bar_positions = x + offset

        # 画柱状图
        ax.bar(
            bar_positions,
            values[method_idx],
            width=bar_width * 0.88,
            label=METHOD_DISPLAY_NAMES.get(method, method),
            color=METHOD_COLORS.get(method, "#D8D8D8"),
            edgecolor="#3A3A3A",
            linewidth=0.55,
            zorder=2,
        )

        # 画工字线误差线 (error bars)
        # capsize=3 控制横线长度，linewidth 与柱状图边缘一致
        has_error = np.any(sems[method_idx] > 0)
        if has_error:
            ax.errorbar(
                bar_positions,
                values[method_idx],
                yerr=sems[method_idx],
                fmt="none",               # 不画点，只画误差线
                ecolor="#303030",
                capsize=2.5,
                capthick=0.65,
                linewidth=0.65,
                zorder=3,
            )

    y_max = float(np.nanmax(values + sems)) if values.size else 1.0
    y_min = float(np.nanmin(values - sems)) if values.size else 0.0
    span = max(y_max - y_min, 1.0)
    margin = span * 0.12
    lower = min(0.0, y_min - margin)
    ax.set_ylim(lower, y_max + margin)

    ax.set_ylabel("Average Payoff", fontsize=9)
    ax.set_xlabel("Opponent", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(
        wrap_labels(opponents), rotation=0, ha="center", fontsize=7
    )
    ax.tick_params(axis="y", labelsize=8)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    ax.axhline(0, color="#606060", linewidth=0.7, zorder=1)
    if base_opponent_count > 0:
        ax.axvline(
            base_opponent_count - 0.5,
            color="#4A4A4A",
            linestyle="--",
            linewidth=0.8,
            zorder=1,
        )
    ax.set_axisbelow(True)
    ax.margins(x=0.015)

    # 图例一行显示
    legend = ax.legend(
        ncol=len(methods),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        fontsize=7,
        handlelength=1.2,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    for handle in legend.legend_handles:
        handle.set_linewidth(0.45)

    fig.tight_layout(pad=1.4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base_path = output_path.with_suffix("")
    saved_paths = [
        base_path.with_suffix(".svg"),
        base_path.with_suffix(".pdf"),
        base_path.with_suffix(".png"),
    ]
    fig.savefig(saved_paths[0], bbox_inches="tight", dpi=300)
    fig.savefig(saved_paths[1], bbox_inches="tight", dpi=300)
    fig.savefig(saved_paths[2], bbox_inches="tight", dpi=300)
    plt.close(fig)
    return saved_paths
