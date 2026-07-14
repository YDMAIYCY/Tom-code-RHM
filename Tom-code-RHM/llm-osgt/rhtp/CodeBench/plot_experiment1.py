"""
Draw Experiment 1 final accuracy figure and combined table from saved CSV rows.

This script does not call the LLM. It only reads first-AC.csv and
second-roundt.csv, then writes the final report outputs:
experiment1_accuracy_table.csv and experiment1_accuracy.png.
"""

# ========== Standard library imports ==========

import argparse
from pathlib import Path


# ========== Project imports ==========

from run_experiment1 import DEFAULT_RESULT_DIR, read_rows, write_final_outputs


# ========== Main program ==========

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Experiment 1 final outputs from saved result CSVs.")
    parser.add_argument("--result-dir", default=str(DEFAULT_RESULT_DIR), help="Directory containing first-AC.csv and second-roundt.csv.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_dir = Path(args.result_dir)
    first_rows = read_rows(result_dir / "first-AC.csv")
    second_rows = read_rows(result_dir / "second-roundt.csv")
    write_final_outputs(first_rows, second_rows, result_dir)


if __name__ == "__main__":
    main()
