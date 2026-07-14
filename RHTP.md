# RHTP Framework

本文档定义当前版本的 **RHTP** 架构。这里继续使用 RHTP 这一名称，但框架含义调整为：

$$
\mathrm{RHTP}=\text{Reflective Hypothesis-guided Tactical Policy}
$$

RHTP 的目标不是用硬编码规则强行干预动作，而是让大模型在结构化框架内自己完成策略决策。框架核心是：

1. **TOM** 严格参考 Hypothetical Minds 的 ToM 设计：维护假设池、评估假设预测准确率、用 Rescorla-Wagner 规则更新假设价值、选择一个最佳假设 $h^\star$，并根据该假设生成策略目标 $Z$。
2. **reflexion** 严格参考 repeated-game RHM 中的 Reflexion model：在每轮后用反事实收益计算 regret，再让 LLM 基于 regret 和历史轨迹生成自我修正信号。
3. **strategy generation** 不只生成一个策略，而是生成一个容量固定为 6 的候选策略代码池。
4. **strategy selection** 对候选策略做本地影子 rollout，选择最终策略代码 $\delta^\star$，只有 $\delta^\star$ 会进入真实 environment。

假设池容量固定为：

$$
K_H = 10
$$

策略代码池容量固定为：

$$
K_C = 6
$$

## 0. Design References

本文的两个核心推理模块分别对齐以下本地论文设计：

- TOM 参考 `D:\VscodeProject\Tom-code-RHM\Hypothetical-Minds\ICLR-2025-hypothetical-minds-scaffolding-theory-of-mind-for-multi-agent-tasks-with-large-language-models-Paper-Conference.pdf`。具体继承其 hypothesis pool、top-k hypothesis evaluation、intrinsic prediction reward、Rescorla-Wagner value update、validation threshold、validated hypothesis conditioned planning，以及“预测对手下一行为和选择自身目标可合并在一次 LLM 调用中”的设计。
- reflexion 参考 `D:\VscodeProject\Tom-code-RHM\RHM\Solving Repeated Games with Large Language Model.pdf`。具体继承其 repeated-game setting 下的 regret calculation、self-reflection、strategy evaluation 和 policy adaptation 思想，即用固定对手动作下的最佳反事实收益与实际收益之差计算 regret，再把 reflection signal 作为后续策略更新的修正来源。

因此，RHTP 的 TOM 不是普通“让 LLM 猜对手类型”，而是 HM 风格的可评估假设系统；RHTP 的 reflexion 也不是普通“让 LLM 总结一下”，而是 RHM 风格的 regret-based self-correction。

## 1. Overall Architecture

```mermaid
flowchart LR
    accTitle: RHTP module flow
    accDescr: RHTP updates memory from environment observations, runs TOM and reflexion in parallel, generates candidate strategy code, selects one strategy by local rollout, and sends only the selected strategy to the real environment.

    ENV["environment"] --> OBS["observation"]
    OBS --> MEM["memory"]

    OBS --> TOM["TOM"]
    MEM --> TOM

    OBS --> REF["reflexion"]
    MEM --> REF

    TOM --> HSTAR["best hypothesis h*"]
    TOM --> ZNODE["strategic goal Z"]
    REF --> RSIG["regret / reflection signal R"]

    HSTAR --> GEN["strategy generation"]
    ZNODE --> GEN
    RSIG --> GEN
    MEM --> GEN
    OBS --> GEN

    GEN --> POOL["strategy-code pool Delta, size 6"]
    POOL --> SEL["strategy selection"]
    SEL --> DSTAR["selected strategy delta*"]
    DSTAR --> ENV
    SEL --> MEM
```

第 $m$ 个 meta-round 的状态为：

$$
\mathcal{X}^{m}
=
\left(
O^{m},
M^{m},
H^{m},
h^{\star m},
Z^{m},
R^{m},
\Delta^{m},
\delta^{\star m}
\right)
$$

其中：

- $O^m$：当前 observation。
- $M^m$：当前 memory。
- $H^m$：TOM 内部维护的假设池，容量固定为 10。
- $h^{\star m}$：TOM 对外输出的唯一最佳假设。
- $Z^m$：TOM 基于 $h^{\star m}$ 生成的策略目标。
- $R^m$：reflexion 输出的 regret / reflection 修正信号。
- $\Delta^m$：strategy generation 输出的候选策略代码池，容量固定为 6。
- $\delta^{\star m}$：strategy selection 最终选择的策略代码。

RHTP 的一轮执行顺序是：

1. environment 返回上一轮真实交互结果。
2. observation 将真实交互结果结构化为 $O^m$。
3. memory 写入 $O^m$，并提供历史状态 $M^m$。
4. TOM 和 reflexion 并行运行。
5. TOM 输出一个最佳假设 $h^{\star m}$ 和策略目标 $Z^m$。
6. reflexion 输出 regret 和修正信号 $R^m$。
7. strategy generation 基于 $O^m,M^m,h^{\star m},Z^m,R^m$ 生成 6 个候选策略代码。
8. strategy selection 对 6 个候选策略做本地影子 rollout，选择 $\delta^{\star m}$。
9. environment 只执行 $\delta^{\star m}$，并返回真实 reward。

## 2. observation

### 2.1 模块作用

observation 模块负责把 environment 返回的原始交互结果整理成结构化观察。它不做对手类型判断，不生成策略，也不直接调用 LLM。它只负责把真实环境中的可见事实转换成后续模块可以稳定使用的数据。

### 2.2 输入

observation 的输入来自 environment：

- 当前游戏名称和规则。
- 当前 opponent 名称或 opponent 描述。
- opponent 可见代码，若实验设置允许读取对手代码。
- 我方上一轮执行的策略代码 $\delta^{\star(m-1)}$。
- base-round 内每一步的我方动作。
- base-round 内每一步的对手动作。
- base-round 内每一步的我方 reward。
- base-round 内每一步的对手 reward。
- 终局统计信息，例如总收益、平均收益、最低收益、最高收益。

### 2.3 处理过程

observation 模块需要提取四类信息。

第一类是 **payoff summary**：

- 我方总 reward。
- 我方平均 reward。
- 我方 reward 方差。
- 我方是否出现连续低收益。
- 我方是否被 exploitation。
- 当前收益相对历史均值是上升还是下降。

第二类是 **opponent behavior summary**：

- 对手动作分布。
- 对手是否表现出固定策略。
- 对手是否复制我方上一轮动作。
- 对手是否在我方合作后利用我方。
- 对手是否存在阶段切换。
- 对手是否对我方代码或行为模式做针对性反制。

第三类是 **interaction events**：

- 连续合作。
- 连续背叛。
- 惩罚后恢复。
- 互相报复循环。
- 短期 exploitation。
- 对手突然切换策略。

第四类是 **prediction target feature**。这一点是为了对齐 HM 的假设评估机制。HM 中会记录对手轨迹中的行为特征 $\phi(\tau)$，并用假设预测 $\hat{\phi}(\tau)$。在 repeated games 中，$\phi(\tau)$ 可以定义为：

- IPD：对手下一轮动作是 $C$ 还是 $D$。
- IRPS：对手下一轮动作是 Rock、Paper 还是 Scissors。
- IBS：对手下一轮选择哪个协调动作。
- COIN / Blotto 类游戏：对手资源分配或目标选择的主导模式。

### 2.4 输出

observation 输出：

```json
{
  "game_id": "...",
  "opponent_id": "...",
  "opponent_code_or_description": "...",
  "my_previous_strategy_code": "...",
  "action_history": [],
  "reward_history": [],
  "payoff_summary": {},
  "opponent_behavior_summary": {},
  "interaction_events": [],
  "behavior_feature_phi": "...",
  "round_index": 0
}
```

记为：

$$
O^m
=
\left(
\tau^m,
r^m,
\phi(\tau^m),
\mathrm{summary}^m
\right)
$$

其中 $\tau^m$ 是真实交互轨迹，$r^m$ 是 reward，$\phi(\tau^m)$ 是用于 TOM 假设评估的对手行为特征。

## 3. memory

### 3.1 模块作用

memory 是 RHTP 的跨 meta-round 状态存储。它既保存真实交互历史，也保存 TOM 的假设池、reflexion 的反思记录、候选策略代码池和 strategy selection 的本地 rollout 结果。

memory 的重要原则是：只保存对后续决策有用的信息，所有池都有容量上限，避免上下文无限增长导致 LLM 调用变慢或推理被旧信息污染。

### 3.2 输入

memory 每轮接收：

- 当前 observation $O^m$。
- 上一轮 memory $M^{m-1}$。
- 上一轮假设池 $H^{m-1}$。
- 上一轮最佳假设 $h^{\star(m-1)}$。
- 上一轮策略目标 $Z^{m-1}$。
- 上一轮 reflexion 信号 $R^{m-1}$。
- 上一轮候选策略池 $\Delta^{m-1}$。
- 上一轮最终策略 $\delta^{\star(m-1)}$。
- 上一轮 strategy selection 的本地 rollout 记录。
- 上一轮真实 environment reward。

### 3.3 存储结构

memory 由五个部分组成。

#### 3.3.1 interaction memory

保存最近真实交互：

- 每轮动作历史。
- 每轮 reward。
- 对手行为摘要。
- 我方策略代码摘要。
- 是否出现低收益循环。
- 是否出现策略切换。

#### 3.3.2 hypothesis memory

保存 TOM 假设池 $H^m$。假设池容量固定为：

$$
|H^m| \leq 10
$$

每个假设记录为：

```json
{
  "hypothesis_id": "...",
  "text": "...",
  "value": 0.0,
  "last_prediction": "...",
  "last_prediction_correct": true,
  "validated": false,
  "created_at": 0,
  "updated_at": 0
}
```

其中 `value` 对应 HM 中的假设价值 $V_h$。

#### 3.3.3 reflexion memory

保存 reflexion 输出：

- regret 数值。
- regret 等级。
- 失败模式。
- 自我修正建议。
- 需要避免的策略倾向。
- 可以鼓励的策略倾向。

这些信息会作为下一轮 strategy generation 的上下文，但不会被写成硬性动作规则。

#### 3.3.4 strategy-code memory

保存本轮候选策略池 $\Delta^m$。策略池容量固定为：

$$
|\Delta^m| = 6
$$

每个候选策略记录为：

```json
{
  "candidate_id": "...",
  "source": "llm | memory_best | recent_success | baseline | exploit_aware",
  "design_intent": "...",
  "expected_behavior": "...",
  "code": "...",
  "validation_status": "...",
  "rollout_score": null
}
```

注意：这里的策略池指当前 meta-round 进入 strategy selection 的候选代码池，必须固定为 6。历史策略可以在 memory 中保存摘要，但不能让当前候选池无限增长。

#### 3.3.5 selection memory

保存 strategy selection 的本地影子 rollout 记录：

- 每个候选策略是否可运行。
- 每个候选策略的本地平均 reward。
- 每个候选策略的 reward 方差。
- 每个候选策略的模拟 regret。
- 被淘汰原因。
- 最终选择原因。
- 本地预测收益和真实收益之间的差距。

### 3.4 memory 淘汰机制

假设池 $H^m$ 超过 10 时，按以下顺序淘汰：

1. 长期预测错误的假设。
2. $V_h$ 最低的假设。
3. 与高价值假设语义重复的假设。
4. 已不能解释最近 observation 的假设。
5. 太宽泛、无法产生具体预测的假设。

策略池 $\Delta^m$ 必须固定为 6。若生成候选超过 6，则按以下顺序保留：

1. 代码能运行。
2. 与策略目标 $Z^m$ 匹配。
3. 与 reflexion 信号 $R^m$ 不冲突。
4. 行为上与其他候选有差异。
5. 历史或预检表现更好。

## 4. TOM

### 4.1 模块作用

TOM 是 RHTP 中严格参考 Hypothetical Minds 的部分。它的职责不是直接生成最终动作，而是维护对手策略假设池，评估假设预测能力，并输出一个最佳假设 $h^\star$ 和一个策略目标 $Z$。

TOM 对外只输出一个最佳假设：

$$
h^{\star m}
$$

这符合你的设计：假设池可以内部存在，但下游 strategy generation 不应同时接收多个互相冲突的最佳解释。

### 4.2 与 Hypothetical Minds 的对应关系

HM 的 ToM 模块包含以下关键机制，RHTP 的 TOM 必须保留：

1. memory buffer 保存过去动作、观察和 reward。
2. 假设池保存多个关于对手策略的自然语言假设。
3. 每轮选择 top-k 高价值假设进行预测，RHM 默认 $k=3$。
4. 将预测行为 $\hat{\phi}(\tau)$ 与真实观察行为 $\phi(\tau)$ 比较。
5. 根据预测是否正确给假设 intrinsic reward。
6. 用 Rescorla-Wagner update 更新假设价值。
7. 当假设价值超过验证阈值 $V_{\mathrm{thr}}$ 时，把它标记为 validated。
8. 如果存在多个 validated hypotheses，则按 RHM 的 repeated-game 版本使用 top-k hypotheses 投票得到最终预测行为。
9. 如果没有任何 hypothesis qualifies，则按 RHM 使用 most recent candidate 作为默认预测来源。
10. 多个 validated hypotheses 产生多个预测时，RHTP 用 RHM 的投票规则把它们压缩成单一预测行为，再基于该单一预测生成策略目标。
11. 在同一次 LLM 调用中尽量同时输出对手预测和我方目标，减少调用次数。

### 4.3 输入

TOM 输入：

- 当前 observation $O^m$。
- 当前 memory $M^m$。
- 上一轮假设池 $H^{m-1}$。
- 当前对手可见代码或行为描述。
- 当前游戏规则和收益结构。
- 上一轮 top-k 假设给出的预测。

### 4.4 假设池定义

第 $m$ 轮假设池为：

$$
H^m
=
\left\{
h_1^m,h_2^m,\ldots,h_{10}^m
\right\}
$$

每个假设 $h_i^m$ 包含：

$$
h_i^m
=
\left(
\text{text}_i,
V_i^m,
\hat{\phi}_i^{m},
\text{validated}_i
\right)
$$

其中：

- $\text{text}_i$ 是自然语言假设。
- $V_i^m$ 是假设价值。
- $\hat{\phi}_i^m$ 是该假设对对手行为特征的预测。
- $\text{validated}_i$ 表示该假设是否通过阈值验证。

### 4.5 TOM 处理过程

#### Step 1: record observed behavior

从 observation 中读取真实行为特征：

$$
\phi(\tau^m)
$$

在 IPD 中，这可以是对手在当前 base-round 中的动作模式，例如“最后一轮为 $D$”“在我方 $C$ 后下一轮转为 $D$”“复制我方上一动作”等。

#### Step 2: evaluate previous hypotheses

取上一轮用于预测的 top-k 假设：

$$
H_{\mathrm{top}}^{m-1}
\subseteq
H^{m-1}
$$

其中 $k$ 推荐设为 3：

$$
k=3
$$

每个假设 $h_i$ 在上一轮都给出过预测 $\hat{\phi}_i^m$。TOM 比较：

$$
\hat{\phi}_i^m
\quad \text{vs.} \quad
\phi(\tau^m)
$$

若预测正确，给正 intrinsic reward；若预测错误，给负 intrinsic reward：

$$
r_i^m
=
\begin{cases}
+1, & \hat{\phi}_i^m=\phi(\tau^m) \\
-1, & \hat{\phi}_i^m\neq\phi(\tau^m)
\end{cases}
$$

#### Step 3: update hypothesis value

按照 HM 中的 Rescorla-Wagner 更新方式：

$$
\epsilon_i^m
=
r_i^m - V_i^{m-1}
$$

$$
V_i^m
=
V_i^{m-1}
+ \alpha \epsilon_i^m
$$

推荐沿用 HM 中的学习率设置：

$$
\alpha = 0.3
$$

当假设价值超过验证阈值：

$$
V_i^m \geq V_{\mathrm{thr}}
$$

该假设被标记为 validated。推荐沿用 HM 论文中的阈值：

$$
V_{\mathrm{thr}} = 0.7
$$

#### Step 4: generate or refine hypotheses

如果没有假设达到验证阈值，或者当前最佳假设连续预测失败，TOM 调用 LLM 生成或精炼假设。生成时必须给 LLM：

- 当前完整 interaction summary。
- 最近几轮对手行为。
- 已有 top-k 高价值假设。
- 每个 top-k 假设的价值和最近预测结果。
- 当前游戏收益结构。

LLM 输出新假设时应避免泛泛表述，必须能产生可检验预测。例如，不应输出“对手很复杂”，而应输出“对手倾向于在我方连续合作两轮后转为背叛，以获取短期收益”。

如果假设池超过 10，memory 按淘汰机制裁剪回 10。

#### Step 5: select best hypothesis

TOM 对外仍然记录一个代表性最佳假设 $h^{\star m}$，用于日志、memory 和后续策略目标解释：

$$
h^{\star m}
=
\begin{cases}
\arg\max\limits_{h_i \in H^m} V_i^m,
& \text{if } H^m \neq \emptyset \\
h_{\mathrm{new}}^m,
& \text{if the pool is empty and a new candidate is generated}
\end{cases}
$$

但是，在 repeated-game RHM 对齐版本中，$h^{\star m}$ 不是唯一预测来源。最终预测行为由下面的 RHM prediction selection rule 决定。

#### Step 6: predict opponent behavior with RHM-aligned selection rule

RHM 的 repeated-game 版本与原 HM 附录中的 fallback 细节不同。RHTP 在 repeated games 中采用 RHM 的选择规则：

TOM 的预测逻辑分为两种情况。

**Case A: 存在 validated hypotheses**

如果存在一个或多个 validated hypotheses，即：

$$
H_{\mathrm{val}}^m
=
\left\{
h_i^m \in H^m
\,\middle|\,
V_i^m \geq V_{\mathrm{thr}}
\right\}
$$

则不是只听最高价值的单个 $h^\star$，而是从 validated hypotheses 中取 top-k 高价值假设：

$$
H_{\mathrm{vote}}^m
=
\mathrm{TopK}
\left(
H_{\mathrm{val}}^m,
k
\right)
$$

推荐与 RHM 保持一致：

$$
k = 3
$$

每个假设分别预测对手下一阶段行为：

$$
\hat{a}_j^{m+1}
=
f_{\mathrm{TOM}}
\left(
h_j^m,
O^m,
M^m
\right),
\quad
h_j^m \in H_{\mathrm{vote}}^m
$$

设 $n_a$ 表示预测为动作或行为 $a$ 的 validated hypotheses 数量：

$$
n_a
=
\sum_{h_j^m \in H_{\mathrm{vote}}^m}
\mathbf{1}
\left[
\hat{a}_j^{m+1}=a
\right]
$$

最终预测行为为：

$$
\hat{a}^{m+1}
=
\arg\max_a n_a
$$

如果投票并列，则用假设价值进行加权破平：

$$
n_a^{\mathrm{weighted}}
=
\sum_{h_j^m \in H_{\mathrm{vote}}^m}
\mathbf{1}
\left[
\hat{a}_j^{m+1}=a
\right]
\cdot
V_j^m
$$

$$
\hat{a}^{m+1}
=
\arg\max_a
n_a^{\mathrm{weighted}}
$$

这对应 RHM 论文中的：

$$
\hat{a}^{m+1}
=
\arg\max_a
n_a
$$

**Case B: 没有 hypothesis qualifies**

如果没有任何 hypothesis 达到验证阈值，即：

$$
H_{\mathrm{val}}^m
=
\emptyset
$$

则 RHM 默认使用 most recent candidate，而不是 top-k 投票：

$$
h_{\mathrm{fallback}}^m
=
h_{\mathrm{new}}^m
$$

$$
\hat{a}^{m+1}
=
f_{\mathrm{TOM}}
\left(
h_{\mathrm{fallback}}^m,
O^m,
M^m
\right)
$$

如果当前轮还没有成功生成新假设，则退回到当前最高价值假设作为临时 fallback，但这只是工程兜底，不是 RHM 的主要规则。

这样做的含义是：RHTP 在 repeated games 中采用 RHM 的 prediction selection rule。validated 阶段用 top-k validated hypotheses 投票来避免单一 $h^\star$ 过时；unvalidated 阶段用 most recent candidate 来最大化利用最新 observation。

#### Step 7: generate strategic goal

TOM 基于最终预测行为生成策略目标：

$$
Z^m
=
g_{\mathrm{goal}}
\left(
h^{\star m},
\hat{a}^{m+1},
O^m,
M^m
\right)
$$

这里的 $Z^m$ 是策略目标，不是硬性动作规则。它可以表达为：

- “在维持长期互惠的同时降低被 exploitation 的风险。”
- “对疑似 copy-last 对手保持可恢复的互惠策略。”
- “对阶段切换型对手保留试探、惩罚和恢复机制。”
- “对代码感知型对手避免完全固定的可预测行为。”

但不应写成：

- “对手一直 $D$ 就必须 $D$。”
- “不知道对方类型就必须 $C$。”
- “固定第几轮必须做某个动作。”

### 4.6 LLM 调用合并

HM 论文中明确提到，对手下一行为预测和我方目标选择可以合并在同一次 LLM 调用中。RHTP 也采用这个原则。

TOM 在一轮中最多使用一次主要 LLM 调用，输出结构为：

```json
{
  "updated_hypotheses": [],
  "best_hypothesis": "...",
  "per_hypothesis_predictions": [],
  "prediction_votes": {},
  "predicted_opponent_behavior": "...",
  "strategic_goal_Z": "...",
  "confidence": 0.0
}
```

其中 `per_hypothesis_predictions` 在 validated 阶段记录 top-k validated hypotheses 各自的预测，在 unvalidated 阶段记录 most recent candidate 的预测；`prediction_votes` 只在 validated 阶段记录不同预测行为的计数或加权计数；`predicted_opponent_behavior` 是 RHM selection rule 得到的单一预测。假设价值更新、阈值判断、top-k 选择和投票聚合由程序完成，不交给 LLM 随意决定。

### 4.7 输出

TOM 输出：

```json
{
  "hypothesis_pool": "H^m, size <= 10",
  "best_hypothesis": "h*^m",
  "per_hypothesis_predictions": [],
  "prediction_votes": {},
  "predicted_opponent_behavior": "...",
  "strategic_goal": "Z^m",
  "validated": true,
  "confidence": 0.0
}
```

## 5. reflexion

### 5.1 模块作用

reflexion 模块严格参考 repeated-game RHM 中的 Reflexion model。它的核心不是让 LLM 主观说“我觉得哪里错了”，而是先由程序计算反事实 regret，再让 LLM 基于 regret、真实轨迹和历史策略生成自我修正信号。

TOM 回答“对手可能是什么策略”，reflexion 回答“我上一轮哪里损失了收益，下一轮策略生成时应该注意什么”。

### 5.2 输入

reflexion 输入：

- 当前 observation $O^m$。
- 当前 memory $M^m$。
- 上一轮策略代码 $\delta^{\star(m-1)}$。
- 上一轮真实动作序列。
- 上一轮对手动作序列。
- 上一轮真实 reward。
- 当前游戏收益矩阵或 reward function。
- 可选的候选反事实动作或反事实策略集合。

### 5.3 regret calculation

RHM 论文中的 regret 定义为：在固定对手动作 $a_{-i}$ 的条件下，比较我方实际动作 $a_i$ 与最佳反事实动作 $a_i^\star$ 的收益差。

单步 regret 为：

$$
\mathrm{Regret}_i(a_i,a_{-i})
=
u_i(a_i^\star,a_{-i})
-
u_i(a_i,a_{-i})
$$

其中：

$$
a_i^\star
=
\arg\max_{a_i' \in A_i}
u_i(a_i',a_{-i})
$$

在 base-round 有多步交互时，RHTP 使用平均 regret 或总 regret：

$$
\overline{\mathrm{Regret}}^m
=
\frac{1}{T}
\sum_{t=1}^{T}
\left[
\max_{a_i' \in A_i} u_i(a_i',a_{-i,t})
-
u_i(a_{i,t},a_{-i,t})
\right]
$$

这一步必须由程序根据 payoff function 计算，而不是让 LLM 自己估计。

### 5.4 strategy evaluation from regret

reflexion 会把 regret 拆成几类可解释信号：

- **myopic loss**：上一轮为了短期收益导致长期收益下降。
- **over-cooperation loss**：过度合作导致被利用。
- **over-punishment loss**：惩罚过强导致双方陷入低收益循环。
- **miscoordination loss**：没有跟上对手协调模式。
- **cycle loss**：陷入互相报复或固定循环。
- **model error loss**：TOM 假设预测错误导致策略方向错误。
- **selection error loss**：本地 rollout 选择的策略在真实环境中表现不佳。

### 5.5 LLM self-reflection

程序计算出 regret 后，LLM 只做解释和修正建议。LLM 输入包括：

- regret 数值。
- 真实 action history。
- reward history。
- 上一轮策略意图。
- TOM 上一轮的 $h^\star$ 和 $Z$。
- 本地 rollout 预期收益与真实收益差距。

LLM 输出：

- 上一轮主要失败原因。
- 是否存在 harmful cycle。
- 是否是 TOM 误判。
- 是否是策略代码生成失败。
- 是否是 strategy selection 高估候选。
- 下一轮生成策略时应强调什么。
- 下一轮生成策略时应避免什么。

### 5.6 reflection signal

reflexion 输出的修正信号记为：

$$
R^m
=
\left(
\overline{\mathrm{Regret}}^m,
s^m,
\mathrm{avoid}^m,
\mathrm{encourage}^m
\right)
$$

其中 $s^m$ 是文本反思状态。它进入下一轮 strategy generation 的 prompt，形成 RHM 中类似 verbal reinforcement learning 的循环。

### 5.7 输出

```json
{
  "regret_value": 0.0,
  "regret_level": "low | medium | high",
  "failure_mode": "...",
  "reflection_summary": "...",
  "avoid_patterns": [],
  "encourage_patterns": [],
  "selection_warning": "...",
  "confidence": 0.0
}
```

reflexion 输出不能直接写成硬规则。它只给 strategy generation 提供修正方向，让 LLM 在生成候选策略时自行决策。

## 6. strategy generation

### 6.1 模块作用

strategy generation 是 RHTP 的策略代码生成模块。它接收 TOM 的 $h^\star$ 和 $Z$，同时接收 reflexion 的 $R$，然后生成一个固定容量为 6 的候选策略代码池。

它对应 RHM 中 policy adaptation 的“candidate strategy set”思想，但 RHTP 中策略是可执行代码，因此该模块输出的是代码候选集合。

### 6.2 输入

strategy generation 输入：

- 当前 observation $O^m$。
- 当前 memory $M^m$。
- TOM 输出的最佳假设 $h^{\star m}$。
- TOM 输出的策略目标 $Z^m$。
- reflexion 输出的修正信号 $R^m$。
- 对手可见代码或行为描述。
- 游戏规则和策略接口。
- 历史被选中过且真实表现较好的策略摘要。

### 6.3 候选策略池大小

候选策略池固定为：

$$
\Delta^m
=
\left\{
\delta_1^m,
\delta_2^m,
\delta_3^m,
\delta_4^m,
\delta_5^m,
\delta_6^m
\right\}
$$

即：

$$
|\Delta^m| = 6
$$

如果某些来源缺失，例如没有历史最好策略，则用额外 LLM-generated candidate 补足，保证进入 selection 的候选始终为 6 个。

### 6.4 候选来源

推荐 6 个候选由以下来源组成：

1. **LLM candidate A**：根据 $h^\star,Z,R$ 生成的主策略。
2. **LLM candidate B**：与 A 行为不同的备选策略，例如更稳健或更探索。
3. **LLM candidate C**：针对 reflexion 中 failure mode 的修正策略。
4. **memory-best candidate**：历史真实环境收益最高的策略。
5. **recent-success candidate**：最近几轮真实表现最稳定的策略。
6. **baseline / exploit-aware candidate**：基础互惠、保守恢复、反 exploitation 或随机化候选。

第 6 类不是硬性规则，而是候选之一。它不能覆盖 LLM 决策，也不能强行规定动作。

### 6.5 生成过程

strategy generation 的 LLM 调用应一次性生成多个策略，而不是每个候选单独调用一次。推荐一次调用生成 3 个 LLM candidates，并由程序从 memory 中补入 3 个非 LLM candidates。

LLM prompt 应包含：

- 游戏规则。
- 策略代码接口。
- 当前 observation summary。
- 当前最佳假设 $h^\star$。
- 策略目标 $Z$。
- reflexion 修正信号 $R$。
- 已知无效策略模式。
- 输出格式要求。

LLM 输出格式：

```json
[
  {
    "candidate_id": "llm_A",
    "design_intent": "...",
    "expected_behavior": "...",
    "risk": "...",
    "code": "..."
  },
  {
    "candidate_id": "llm_B",
    "design_intent": "...",
    "expected_behavior": "...",
    "risk": "...",
    "code": "..."
  },
  {
    "candidate_id": "llm_C",
    "design_intent": "...",
    "expected_behavior": "...",
    "risk": "...",
    "code": "..."
  }
]
```

### 6.6 初步校验

strategy generation 只做初步校验，不做最终选择：

- 代码能否解析。
- 函数名和接口是否正确。
- 是否引用不存在的变量。
- 是否超出允许依赖。
- 是否明显与游戏动作空间不匹配。

不能因为策略看起来“保守”或“激进”就提前淘汰；行为优劣交给 strategy selection 的本地 rollout 判断。

### 6.7 输出

```json
{
  "candidate_pool_size": 6,
  "candidate_strategy_codes": [],
  "source_labels": [],
  "design_intents": [],
  "expected_behaviors": [],
  "precheck_status": []
}
```

## 7. strategy selection

### 7.1 模块作用

strategy selection 是 RHTP 中最直接提升指标的模块。它不让 LLM 主观选择“哪个策略最好”，而是对 6 个候选策略做本地影子 rollout，直接根据本地 rollout 的平均收益选择最终策略 $\delta^\star$。

本地影子 rollout 不是真实环境交互，不写入正式 reward，不算作实验结果。它只用于内部候选选择。

### 7.2 输入

strategy selection 输入：

- 候选策略池 $\Delta^m$，固定 6 个。
- 当前游戏配置。
- 当前 opponent 可见代码或 opponent simulator。
- 当前 observation $O^m$。
- 当前 memory $M^m$。
- 当前最佳假设 $h^{\star m}$。
- 当前 reflexion 信号 $R^m$。
- rollout seeds。
- rollout round number。

### 7.3 local shadow rollout

对每个候选策略 $\delta_i^m$，执行：

1. 加载策略代码。
2. 检查策略接口。
3. 在本地影子环境中运行若干次。
4. 对手模型优先使用真实可见 opponent code。
5. 若 opponent code 不可见，则使用 $h^\star$ 构造对手行为模拟。
6. 记录平均 reward、总 reward、最低 reward 和运行状态。reward 方差、模拟 regret 可以作为诊断日志保存，但不参与 scoring。

### 7.4 scoring

RHTP 的 strategy selection scoring 直接看收益。reflexion 的 regret 用于指导 strategy generation 生成更好的候选策略，但不参与 strategy selection 的最终打分。

候选策略 $\delta_i$ 的得分为：

$$
\mathrm{Score}(\delta_i)
=
\mathrm{MeanReward}_{\mathrm{rollout}}(\delta_i)
$$

其中：

- $\mathrm{MeanReward}_{\mathrm{rollout}}(\delta_i)$ 是候选策略在本地影子 rollout 中的平均收益。
- 如果使用多个 rollout seeds，则先计算每个 seed 的平均收益，再对 seeds 求平均。
- scoring 不减去 regret，不减去 variance，也不加入额外惩罚项。

如果候选策略在某个 seed 中运行失败，则该 seed 的收益记为最低可行收益，或者直接将该候选标记为 invalid。具体采用哪种方式由实现决定，但不能让运行失败的候选因为缺失数据而获得高分。

多 seed 情况下：

$$
\mathrm{Score}(\delta_i)
=
\frac{1}{S}
\sum_{s=1}^{S}
\mathrm{MeanReward}_{\mathrm{rollout}}
\left(
\delta_i;s
\right)
$$

### 7.5 elimination

以下候选直接淘汰：

- 代码无法加载。
- 函数接口错误。
- 动作不在动作空间内。
- rollout 超时。
- rollout 中大量异常。
- 平均 reward 显著低于其他候选。

### 7.6 final selection

最终选择：

$$
\delta^{\star m}
=
\arg\max_{\delta_i \in \Delta^m}
\mathrm{Score}(\delta_i)
$$

若多个候选分数接近，则 tie-breaker 顺序为：

1. 真实历史表现更好。
2. 本地 rollout 的最低 reward 更高。
3. 本地 rollout 的总 reward 更高。
4. 最近真实 environment 中表现更好。
5. 候选代码运行更稳定、无异常。

### 7.7 输出

```json
{
  "selected_strategy": "delta*^m",
  "selected_candidate_id": "...",
  "rollout_scores": {},
  "eliminated_candidates": [],
  "selection_reason": "...",
  "expected_reward": 0.0,
  "selection_confidence": 0.0
}
```

## 8. environment

### 8.1 模块作用

environment 是唯一产生正式实验 reward 的模块。它只接收 strategy selection 选出的 $\delta^\star$，不会执行其他候选策略。

因此：

- strategy selection 的 rollout 是内部评估。
- environment 的 rollout 是正式实验。
- 只有 environment reward 才进入实验统计。

### 8.2 输入

environment 输入：

- 最终策略代码 $\delta^{\star m}$。
- opponent 策略代码或 opponent agent。
- 游戏规则。
- base-rounds。
- random seed。

### 8.3 运行过程

environment 执行：

$$
(\tau^m,r^m)
=
\mathrm{RunGame}
\left(
\delta^{\star m},
\pi_{-i},
\mathrm{game\_config}
\right)
$$

其中 $\pi_{-i}$ 是对手策略。

### 8.4 输出

```json
{
  "trajectory": [],
  "my_actions": [],
  "opponent_actions": [],
  "my_reward": 0.0,
  "opponent_reward": 0.0,
  "terminal_summary": {}
}
```

environment 输出会进入下一轮 observation。

## 9. LLM Call Design

RHTP 的 LLM 调用要尽量合并，但不能合并到破坏模块独立性的程度。

推荐每个 meta-round 使用 3 次主要 LLM 调用：

1. **TOM call**  
   合并假设生成、假设精炼、对手行为预测、最佳假设解释和策略目标 $Z$ 生成。假设价值更新由程序完成。

2. **reflexion call**  
   输入程序计算的 regret、真实轨迹和上一轮策略意图，输出失败模式和修正信号。

3. **strategy generation call**  
   一次生成 3 个 LLM strategy-code candidates，再由 memory 补齐到 6 个候选。

strategy selection 默认不调用 LLM。它主要依赖本地影子 rollout 和程序评分。

如果 $h^\star$ 已经连续多轮 validated，且 regret 很低，可以跳过新假设生成，只让 TOM 做轻量预测和 $Z$ 更新。这样可以减少调用成本，但不应完全移除 TOM 或 reflexion，否则框架会退化成普通策略生成。

## 10. One Meta-Round Algorithm

```text
Input:
  previous environment output
  previous memory
  game config
  opponent

1. O^m = observation(environment_output^(m-1))

2. M^m = memory.update(
       O^m,
       H^(m-1),
       R^(m-1),
       Delta^(m-1),
       delta*^(m-1),
       selection_record^(m-1)
   )

3. TOM and reflexion run in parallel:

   TOM:
     evaluate previous top-k hypotheses
     update hypothesis values
     maintain hypothesis pool with K_H = 10
     select one best hypothesis h*^m
     generate strategic goal Z^m

   reflexion:
     compute counterfactual regret
     diagnose failure mode
     generate reflection signal R^m

4. Delta^m = strategy_generation(
       O^m,
       M^m,
       h*^m,
       Z^m,
       R^m
   )
   Ensure |Delta^m| = 6.

5. delta*^m = strategy_selection(
       Delta^m,
       h*^m,
       R^m,
       opponent,
       game_config
   )

6. environment executes only delta*^m.

7. Store real reward and selection record into memory.
```

## 11. Logging Fields

实验中建议记录以下字段，方便判断性能问题来自哪个模块。

### TOM logs

- `hypothesis_pool_size`
- `hypothesis_pool_values`
- `top_k_hypotheses`
- `validated_hypothesis_count`
- `best_hypothesis_text`
- `best_hypothesis_value`
- `predicted_opponent_behavior`
- `strategic_goal_Z`

### reflexion logs

- `regret_value`
- `regret_level`
- `failure_mode`
- `reflection_summary`
- `avoid_patterns`
- `encourage_patterns`

### strategy generation logs

- `candidate_pool_size`
- `candidate_sources`
- `candidate_design_intents`
- `invalid_candidate_count`
- `generated_code_length`

### strategy selection logs

- `rollout_scores`
- `rollout_mean_rewards`
- `rollout_total_rewards`
- `rollout_min_rewards`
- `selected_candidate_id`
- `selected_candidate_source`
- `selection_reason`
- `selection_confidence`

### environment logs

- `actual_reward`
- `actual_action_history`
- `actual_opponent_action_history`
- `rollout_actual_gap`

其中：

$$
\mathrm{rollout\_actual\_gap}
=
\widehat{r}_{\mathrm{rollout}}
-
r_{\mathrm{actual}}
$$

如果该差距长期很大，说明 strategy selection 的本地对手模拟或 rollout scoring 存在问题。

## 12. Design Boundaries

RHTP 必须遵守以下边界：

1. TOM 可以维护多个假设，但对外只输出一个 $h^\star$。
2. TOM 的假设池容量固定为 10。
3. strategy generation 的候选策略池容量固定为 6。
4. reflexion 使用程序计算 regret，LLM 只解释和生成修正信号。
5. strategy selection 的本地 rollout 不计入真实实验 reward。
6. environment 只执行最终选择的 $\delta^\star$。
7. 框架不能把策略目标写成硬编码动作约束。
8. baseline / exploit-aware 策略只能作为候选，不能强行覆盖 LLM 决策。
9. LLM 调用应合并同类推理，但 TOM、reflexion 和 strategy generation 仍应保持清晰边界。

## 13. Summary

当前 RHTP 的完整工作方式是：

$$
O^m
\rightarrow
M^m
\rightarrow
\left(
\mathrm{TOM}(h^{\star m},Z^m),
\mathrm{reflexion}(R^m)
\right)
\rightarrow
\Delta^m
\rightarrow
\delta^{\star m}
\rightarrow
\mathrm{environment}
$$

它把 HM 的假设池与假设评估机制作为 TOM 的核心，把 repeated-game RHM 的 regret-based reflexion 作为自我修正机制，再通过多候选策略代码生成和本地影子 rollout 选择来提高最终收益。

因此，RHTP 的性能提升应来自三个地方：

1. 更稳定的对手假设 $h^\star$。
2. 更有针对性的策略目标 $Z$ 和 reflection signal $R$。
3. 通过 strategy selection 在 6 个候选策略中选择真实预期收益更高的 $\delta^\star$。
