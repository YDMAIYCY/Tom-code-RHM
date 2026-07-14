# RHTP Modular Prompts

提示词只保留仍由代码加载的模块。当前主链路为：

```text
Observation -> Memory -> TOM + Reflexion -> Strategic Goal
-> Strategy Generation -> Strategy Selection -> Environment
```

| 目录 | 模块 | 当前用途 |
|---|---|---|
| `game_system/` | Game system prompt | 游戏规则、动作空间、函数接口和安全边界 |
| `tom/` | TOM | HM-compatible 假设生成与行为预测 |
| `reflexion/` | Reflexion | 解释 Python 已计算的 regret，并给 strategy generation 修正信号 |

`Strategy Generation` 的候选策略池提示词目前在 `strategy_generation.py` 中动态构造，
因为它需要直接拼接游戏接口、memory、代表性 `h*`、策略目标 `Z`、reflection 和可见对手代码。
`Strategy Selection` 不调用 LLM，只在本地 shadow rollout 中直接按平均收益选择候选。

数值 payoff、regret、hypothesis value、top-k 选择、validated 判断、candidate scoring
和最终策略选择均由 Python 程序计算；LLM 只负责生成自然语言假设、预测解释、反思解释和候选策略代码。
