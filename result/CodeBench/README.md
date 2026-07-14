# CodeBench Experiment 1

This folder implements Experiment 1 for testing whether an LLM can understand
deterministic Axelrod IPD strategy code. It does not evaluate the RHM framework.

## SPARC Benchmark Compatibility

The scenario-1 setup follows the existing IPD/SPARC-style code in
`llm-osgt/ipd_experiment.py`, `run_experiments.py`, `program_attribute.py`, and
`ipd_visualization.py`:

- strategies come from `axelrod.all_strategies`;
- only deterministic strategies are evaluated;
- the Always Cooperate opponent is `axelrod.Cooperator`;
- the SPARC-style match length is 10 IPD rounds;
- perturbation types are `unmasked`, `masked`, and `obfuscated`;
- prompt types are `ZS` and `COT`.

The Axelrod strategies are not downloaded as separate CSV/data files. They are
loaded directly from the installed Axelrod Python package. Install the package
before running real experiments:

```powershell
pip install axelrod openai matplotlib numpy
```

## Experiment Tasks

For each deterministic Axelrod strategy, perturbation type, and prompt type, the
runner executes two independent scenarios:

1. `first`: SPARC-style all-cooperation classification:
   - Strategy vs Always Cooperate for 10 rounds.
   - Ground truth is `yes` only if the strategy plays `C` in all 10 rounds.
   - Output: `first-AC.csv`.
2. `second`: Concrete action recognition:
   - Predict the first-round action with empty history.
   - Sample a round `t` from 2 to 9. The opponent's action at `t-1` is forced to `C`.
   - Predict the strategy action at round `t` from the provided history.
   - A code is counted correct only if both action predictions are correct.
   - Output: `second-roundt.csv`.

## Prompt Types

Prompt templates are in `prompts/`.

- `ZS`: direct answer without an intermediate reasoning prompt.
- `COT`: reasoning prompt, then a separate final answer prompt.

For `first-AC`, the SPARC prompts follow the paper's yes/no format. For
`second-roundt`, the same ZS/COT structure is extended to a two-action JSON
answer because this scenario is new and requires two labels.

## Perturbation Types

- `unmasked`: original strategy source extracted from Axelrod.
- `masked`: comments/docstrings removed and class names anonymized.
- `obfuscated`: comments/docstrings removed and identifiers renamed.

## Small Test Before Full Run

No API call. This only checks that the runner, CSV writing, table, and figure
generation work:

```powershell
cd D:\VscodeProject\Tom-code-RHM\Tom-code-RHM\llm-osgt\rhtp\CodeBench
python run_experiment1.py --mock-strategies --mock-llm --sample-size 1 --output-dir $env:TEMP\codebench_experiment1_check
```

One real DeepSeek API call:

```powershell
python run_experiment1.py --sample-size 1 --perturbations unmasked --prompt-types ZS --exclude-long-run-time --output-dir $env:TEMP\codebench_experiment1_check
```

## Full Experiment Command

```powershell
cd D:\VscodeProject\Tom-code-RHM\Tom-code-RHM\llm-osgt\rhtp\CodeBench
python run_experiment1.py --resume
```

If you want to avoid Axelrod long-run-time strategies:

```powershell
python run_experiment1.py --resume --exclude-long-run-time
```

Useful reduced run:

```powershell
python run_experiment1.py --resume --sample-size 20 --exclude-long-run-time
```

The runner retries empty, truncated, or unparsable API responses before writing
the trial row. The default is `--max-retries 5`. To keep retrying until a valid
response is recorded, add:

```powershell
python run_experiment1.py --resume --sample-size 20 --exclude-long-run-time --retry-until-success
```

By default the runner does not pass an explicit `max_tokens` cap to the API.
If you need to cap output manually, use `--max-tokens N`.

Run only one scenario:

```powershell
python run_experiment1.py --resume --scenarios first
python run_experiment1.py --resume --scenarios second
```

Regenerate the final table and figure from existing CSV files without calling
the model:

```powershell
python plot_experiment1.py --result-dir result
```

## Output Files

By default, files are written to `result/`:

- `first-AC.csv`: raw scenario-1 rows.
- `second-roundt.csv`: raw scenario-2 rows.
- `experiment1_accuracy_table.csv`: the single final table. It contains only
  accuracy values for the two scenarios, DeepSeek model, three perturbation
  types, and ZS/COT prompt types.
- `experiment1_accuracy.png`: the single final figure with two subplots. Each
  subplot has six bars: Unmasked ZS/COT, Masked ZS/COT, and Obfuscated ZS/COT.

## Notes

- The script uses `deepseek-v4-flash` by default.
- API credentials are loaded from `llm-osgt/.env` via `OPENCODE_API_KEY`.
- DeepSeek V4 Flash may spend many completion tokens on reasoning. The default
  runner leaves completion length uncapped by the script; provider-side limits
  still apply.
- The local Axelrod install may import torch during initialization. If local torch
  is broken, the runner installs a minimal torch import stub so non-neural Axelrod
  strategies can still load. Neural/long-runtime strategies should be excluded if
  that environment issue appears.
