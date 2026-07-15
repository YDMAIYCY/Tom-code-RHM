from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ========== Path Configuration ==========
# Build all figure outputs from the source CSV used in Experiment 1.
ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "Tom-code-RHM" / "llm-osgt" / "rhtp" / "CodeBench" / "result" / "experiment1_accuracy_table.csv"
OUT_DIR = Path(__file__).resolve().parent
OUT_BASE = OUT_DIR / "strategy_program_decoding"


# ========== Publication Style ==========
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["legend.frameon"] = False

PALETTE = {
    "zs": "#9EC8D8",
    "cot": "#F0A0A4",
    "axis": "#2A2A2A",
    "text": "#222222",
}


# ========== Data Processing ==========
def parse_percentage(value: str) -> tuple[float, float]:
    """Parse strings such as '82.0% +/- 3.1%' or mojibake variants."""
    numbers = [float(match) for match in re.findall(r"\d+(?:\.\d+)?", str(value))]
    if len(numbers) != 2:
        raise ValueError(f"Expected value +/- error, got: {value!r}")
    return numbers[0], numbers[1]


def load_accuracy_data() -> pd.DataFrame:
    raw = pd.read_csv(CSV_PATH)
    rows = []
    conditions = ["Unmasked", "Masked", "Obfuscated"]
    prompts = ["ZS", "COT"]
    for _, record in raw.iterrows():
        for condition in conditions:
            for prompt in prompts:
                mean, error = parse_percentage(record[f"{condition} {prompt}"])
                rows.append(
                    {
                        "task": record["Task"].replace("Round-t", "Round-$t$"),
                        "condition": condition,
                        "prompt": prompt,
                        "mean": mean,
                        "error": error,
                    }
                )
    return pd.DataFrame(rows)


# ========== Plot Helpers ==========
def draw_task_panel(ax, data: pd.DataFrame, task: str, title: str) -> None:
    task_data = data[data["task"] == task]
    conditions = ["Unmasked", "Masked", "Obfuscated"]
    x = np.arange(len(conditions))
    width = 0.34
    offsets = {"ZS": -width / 2, "COT": width / 2}
    colors = {"ZS": PALETTE["zs"], "COT": PALETTE["cot"]}

    for prompt in ["ZS", "COT"]:
        series = task_data[task_data["prompt"] == prompt].set_index("condition").loc[conditions]
        bar_x = x + offsets[prompt]
        ax.bar(
            bar_x,
            series["mean"],
            width=width,
            label=prompt,
            facecolor=colors[prompt],
            edgecolor=colors[prompt],
            alpha=0.95,
            linewidth=0.7,
            zorder=3,
        )
        for xpos, mean, error in zip(bar_x, series["mean"], series["error"]):
            ax.vlines(
                xpos,
                mean - error,
                mean + error,
                color=PALETTE["axis"],
                linewidth=0.9,
                zorder=4,
            )

    ax.set_title(title, fontsize=7.2, pad=5)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Unmasked", "Masked", "Obfuscated"], fontsize=5.8)
    ax.grid(False)
    ax.tick_params(axis="both", length=2.3, width=0.7, colors=PALETTE["axis"])


# ========== Main Figure ==========
def main() -> None:
    data = load_accuracy_data()
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.95), sharey=False)
    draw_task_panel(axes[0], data, "Full-Cooperation Detection", "Full cooperation")
    draw_task_panel(axes[1], data, "Round-$t$ Action Recognition", "Round-$t$ action")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=2,
        handlelength=1.2,
        columnspacing=1.0,
        fontsize=6.8,
    )

    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.92))
    for ext, kwargs in {
        "svg": {},
        "pdf": {},
        "png": {"dpi": 600},
        "tiff": {"dpi": 600},
    }.items():
        fig.savefig(OUT_BASE.with_suffix(f".{ext}"), bbox_inches="tight", **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    main()
