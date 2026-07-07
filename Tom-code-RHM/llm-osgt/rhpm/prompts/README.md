# RHPM 提示词目录

提示词建议单独放在 `rhpm/prompts/`，不要和框架逻辑代码写在同一个文件里。

推荐拆分：

1. `identity.md`：RHPM 智能体身份与总体推理顺序。
2. `game_context.md`：如何呈现游戏上下文 $\Gamma$。
3. `observation_memory.md`：如何整理当前观察和历史记忆。
4. `tom.md`：如何生成和更新假设池。
5. `reflexion.md`：如何分析上一轮成功或失败原因。
6. `policy_adaptation.md`：如何选择高层策略模式。
7. `subgoal.md`：如何生成本轮单步子目标。
8. `code_generation.md`：如何生成满足接口约束的一次性策略代码。

后续可以由代码按顺序拼接这些模板，形成完整 RHPM prompt。

