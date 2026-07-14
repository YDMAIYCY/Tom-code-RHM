# Experiment 2: RHTP Framework Comparison

Experiment 2 compares five methods: `RHTP`, `HM`, `Reflexion`,
`PlanReAct`, and `LLM`. RHTP runs the real top-level module chain, while
the other methods use independent adapters so that RHTP-only memory,
regret, strategy-candidate, and rollout-selection state is not leaked to baselines.

Each meta-round generates one strategy program and runs it for one complete
base game. Memory and method state persist only inside the same
`(game, method, opponent, seed)` condition.

## Opponent Set

The opponent set is intentionally uneven: IPD keeps five opponents because it
is the cleanest game for showing belief tracking and regret correction; IRPS
and IBS keep four; COIN keeps three to reduce cost and avoid redundant fixed
attackers.

| Game | Fixed opponents | Dynamic / code-aware opponents |
|---|---|---|
| IPD | Tit for Tat; Always Defect | Deceptive Phase-Switch LLM; Corrective Punisher LLM; Code-Aware Exploiter LLM |
| IRPS | Rock Cycle; Beat Last | Phase-Switch Cycle; Code-Aware Counter LLM |
| IBS | Always A; Tit-for-Coordination | Stubborn B; Alternating Convention Switcher |
| COIN | Own-Coin Greedy | Defensive Interceptor LLM; COIN Code-Aware Exploiter LLM |

These opponents are selected to stress open-source repeated-game abilities:
code inspection, latent strategy inference, nonstationary behavior, recovery
from bad cycles, and strategy-to-behavior adaptation.

## Smoke Test

Run from `Tom-code-RHM/llm-osgt`:

```powershell
python rhtp\experiment2\run_experiment2.py --mock-llm --rounds 2 --base-rounds 3 --seeds 1 --games IPD --methods RHTP HM Reflexion PlanReAct LLM --workers 1 --results-dir rhtp\experiment2\results_smoke
python rhtp\experiment2\analyze_experiment2.py --results-dir rhtp\experiment2\results_smoke
```

## Full Run

```powershell
python rhtp\experiment2\run_experiment2.py `
  --model deepseek-ai/DeepSeek-V4-Flash `
  --rounds 6 `
  --base-rounds 20 `
  --seeds 3 `
  --games IPD IRPS IBS COIN `
  --methods RHTP HM Reflexion PlanReAct LLM `
  --opponents "Tit for Tat" "Always Defect" "Deceptive Phase-Switch LLM" "Corrective Punisher LLM" "Code-Aware Exploiter LLM" "Rock Cycle" "Beat Last" "Phase-Switch Cycle" "Code-Aware Counter LLM" "Always A" "Tit-for-Coordination" "Stubborn B" "Alternating Convention Switcher" "Own-Coin Greedy" "Defensive Interceptor LLM" "COIN Code-Aware Exploiter LLM" `
  --workers 3 `
  --results-dir rhtp\experiment2\results_selected_opponents_deepseek_v4_flash

python rhtp\experiment2\analyze_experiment2.py --results-dir rhtp\experiment2\results_selected_opponents_deepseek_v4_flash --strict-data-quality
```
