# RHPM 模块搭建顺序

`rhpm/` 目录用于放 RHPM-Code 自己的框架代码。`game/` 目录只负责环境规则和执行接口，`evaluation_harness.py` 负责实验调度。

建议顺序：

1. `schemas.py`：定义统一数据结构，例如观察、记忆、假设、反思、策略状态、子目标。
2. `observation.py`：把不同游戏的原始输出整理成统一 observation。
3. `memory.py`：维护短期记忆和长期摘要。
4. `prompts/`：放各模块提示词模板，不要直接散落在框架代码里。
5. `tom.py`：生成和更新对手/队友假设池。
6. `reflexion.py`：根据上一轮结果计算反思摘要和错误类型。
7. `policy.py`：维护高层策略模式和策略得分。
8. `subgoal.py`：把高层策略转成当前一轮可执行子目标。
9. `codegen.py`：把 RHPM 状态和子目标转成一次性策略代码。
10. `runner.py`：串联所有模块，调用 `DyadicOneStepMetaGame` 或等价单步执行流程。

第一阶段不要急着把所有模块都做成复杂类。先保证 `schemas.py`、`observation.py`、`memory.py`、`prompts/` 和 `codegen.py` 可以跑通一个最小闭环，再逐步加入 ToM、Reflexion、Policy Adaptation 和 Subgoal。

