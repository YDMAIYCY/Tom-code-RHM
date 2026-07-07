# RHPM 代码实现结构

本目录是 `RHPM-Code.md` 的工程实现入口。当前只保留五个模块：

```text
Observation -> Memory -> Theory of Mind -> Reflexion -> Policy Adaptation
```

## 模块文件映射

| 文档模块 | 代码文件 | 作用 |
|---|---|---|
| Observation | `observation.py` | 把 `game.run_step()` 的输出整理为当前观察 $o^m$ |
| Memory | `memory.py` | 维护观察、动作、收益、代码、假设、反思历史 $M^m$ |
| Theory of Mind | `tom.py` | 维护假设池 $H^m$，执行 top-k、预测验证、价值更新 |
| Reflexion | `reflexion.py` | 按 RHM regret 公式生成反思信号 $s_m$ |
| Policy Adaptation | `policy_adaptation.py` | 维护策略代码池 $\mathcal{C}_m$，评估、选择、更新或生成策略代码 |
| Prompt Builder | `prompt_builder.py` | 为每次 LLM 调用组装游戏 system prompt 与模块 user prompt |
| Shared Schemas | `schemas.py` | 所有模块共享的数据结构和默认参数 |
| Runner | `runner.py` | 串联五模块并调用 `game.run_step()` 执行单步闭环 |

## 实现原则

- 每个 meta-round 只选择或生成一份策略代码，并且只执行一个 base-round。
- top-k 只用于 ToM 假设池，不用于策略代码池。
- 不设计跨场景统一目标函数；不同游戏的策略偏好由各自提示词和环境收益决定。
- 代码中所有来自 `RHPM-Code.md` 的公式，都会在对应实现处用中文注释标明。
- 所有数值计算由程序、环境或确定性收益表完成；LLM 只接收计算结果和含义，不负责计算。
- 所有策略代码生成提示词必须要求输出无注释、无解释、无 Markdown、无 import 的单个 `strategy_function`。

## 与 Hypothetical-Minds 的计算边界对齐

RHPM 与 Hypothetical-Minds 保持同样边界：

- LLM 生成假设、预测行为、解释反思信号、生成策略代码。
- 程序计算假设预测是否正确、假设 value、top-k、regret、策略代码池 utility。
- 程序把计算结果整理成 `computed_*` records，再交给 LLM 理解含义。
- LLM 不直接输出 hypothesis value、regret value 或 policy utility。
