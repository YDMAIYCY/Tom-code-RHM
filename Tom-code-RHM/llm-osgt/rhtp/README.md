# RHTP 工程实现

本目录实现项目根目录 `RHTP.md` 定义的 Reflective Hypothesis-guided Tactical Policy
框架。RHTP-Code 是该框架在 open-source repeated strategy games 上的可执行实例。

## 模块链路

```text
Observation -> Memory -> Theory of Mind + Reflexion
-> Strategic Goal Z -> Strategy Generation -> Strategy Selection -> Environment
```

| 模块 | 文件 | 主要输出 |
|---|---|---|
| Observation | `observation.py` | `ObservationState` |
| Memory | `memory.py` | 有限窗口 `MemoryState` |
| Theory of Mind | `tom.py` | HM-compatible `HypothesisPool`、top-k 投票预测和代表性 `h*` |
| Strategic Goal | `strategic_goal.py` | `StrategicGoal` |
| Reflexion | `reflexion.py` | RHM regret 计算与 `ReflectionState` |
| Strategy Generation | `strategy_generation.py` | 固定容量为 6 的 `List[StrategyCandidate]` |
| Strategy Selection | `strategy_selection.py` | 本地 shadow rollout 的 `StrategySelectionRecord` |
| Environment | `environment.py` | 完整 base game 结果 |
| Orchestration | `runner.py` | `RHTPState` 单轮闭环 |

## 理论边界

- ToM 严格保留 HM/RHM 的假设池思想：假设池容量为 10，已验证假设使用 top-k 投票预测对手行为；没有已验证假设时回退到最新候选假设。`h*` 只作为日志和目标生成中的代表性假设，不单独决定预测结果。
- Reflexion 由程序固定对方动作计算 hindsight best response 和 regret。LLM 只解释程序算出的 regret，并把它写成 strategy generation 可使用的修正信号。
- Strategy Generation 生成容量为 6 的候选策略代码池 `Delta`。候选可以来自 LLM、memory 中历史最好策略、近期成功策略和少量 baseline 候选。
- Strategy Selection 只在本地 shadow environment 中评估候选策略，scoring 直接看 rollout 平均收益；只有被选中的 `delta*` 会进入真实环境。
- 策略代码必须是单个 `strategy_function`，不得包含 import、注释、docstring、Markdown 或危险调用。

## 快速验证

在 `llm-osgt` 目录运行：

```powershell
python -m unittest discover -s rhtp\tests -v
python -c "from rhtp.runner import run_mock_ipd_episode; print(len(run_mock_ipd_episode(2)))"
python rhtp\experiment2\run_experiment2.py --mock-llm --rounds 1 --base-rounds 2 --seeds 1 --games IPD --methods RHTP HM Reflexion PlanReAct LLM --workers 1 --results-dir rhtp\experiment2\results_smoke
```

`CodeBench` 和 `experiment2` 均保留在本包内。Experiment 2 的公开对比方法为
RHTP、Hypothetical Minds、Reflexion、PlanReAct、LLM。
