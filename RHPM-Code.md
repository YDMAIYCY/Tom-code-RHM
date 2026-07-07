# RHPM-Code：Observation-Memory-ToM-Reflexion-Policy Adaptation 策略代码池框架

本文档定义 RHPM-Code 的完整框架。框架只保留五个模块：

```text
Observation -> Memory -> Theory of Mind -> Reflexion -> Policy Adaptation
```

其中：

- `Observation`、`Memory`、`Theory of Mind` 严格参考 Hypothetical Minds。
- `Reflexion`、`Policy Adaptation` 严格参考 RHM: *Solving Repeated Games with Large Language Model*。
- `Policy Adaptation` 内部维护策略代码池。候选策略的直接载体是可执行策略代码。
- 每个 meta-round 生成或选择一份策略代码，并且只执行一个 base-round。
- 不设置中间目标分解层，也不设置独立代码生成模块。策略代码的生成、评估、更新、选择都属于 `Policy Adaptation`。
- 不设计跨场景统一评分函数。不同游戏场景的行为偏好、策略解释、代码生成约束由不同提示词驱动，保持 Hypothetical Minds 的模块化提示词设计思想。

框架核心写为：

$$
\boxed{
\text{RHPM-Code}
=
\text{Observation}
+
\text{Memory}
+
\text{Theory of Mind}
+
\text{Reflexion}
+
\text{Policy Adaptation with Strategy Code Pool}
}
$$

---

## 1. 论文与代码依据

### 1.1 Hypothetical Minds 依据

来源：

- `D:\VscodeProject\Tom-code-RHM\Hypothetical-Minds`
- `D:\VscodeProject\Tom-code-RHM\RHM\ICLR-2025-hypothetical-minds-scaffolding-theory-of-mind-for-multi-agent-tasks-with-large-language-models-Paper-Conference.pdf`

Hypothetical Minds 的核心思想是：通过感知、记忆与 Theory of Mind 模块，让 LLM 在多智能体环境中生成、评估、更新关于其他智能体策略的自然语言假设。论文中 ToM 模块会让 top-k 假设预测其他智能体下一步行为，并在观察真实行为后更新假设价值。

本文只复用其中三部分：

| 模块 | 在 Hypothetical Minds 中的作用 | 在 RHPM-Code 中的作用 |
|---|---|---|
| Observation | 把环境状态转成 LLM 可读观察 | 把四个 `llm-osgt/game` 环境的状态、动作、收益、代码摘要整理成当前观察 |
| Memory | 记录过去观察、状态、奖励和重要历史 | 记录跨 meta-round 的动作、收益、对手代码、我方代码、ToM 假设和反思结果 |
| Theory of Mind | 生成、评估、更新关于其他智能体策略的假设 | 维护对手/队友策略假设池，并用 top-k 假设预测下一轮行为 |

Hypothetical Minds 代码中的对应变量：

| 变量 | 含义 |
|---|---|
| `memory_states` | 观察状态记忆 |
| `opponent_hypotheses` / `teammate_hypotheses` | 对手或队友策略假设池 |
| `value` | 假设价值 |
| `alpha` | 假设价值更新率 |
| `correct_guess_reward` | 预测正确奖励 |
| `good_hypothesis_thr` | validated hypothesis 阈值 |
| `top_k` | 每轮进入预测与验证的最高价值假设数量 |

### 1.2 RHM 依据

来源：

- `D:\VscodeProject\Tom-code-RHM\RHM\Solving Repeated Games with Large Language Model.pdf`

RHM 框架包含三个关键部分：

| RHM 部分 | 论文含义 | 在 RHPM-Code 中的对应 |
|---|---|---|
| Hypothetical opponent modeling | 生成、维护、验证对手策略假设 | 由 ToM 模块承担 |
| Reflexion | 通过 regret 反思上一轮动作 | 保留 regret calculation |
| Policy Adaptation | 把 ToM 与 Reflexion 信号转化为策略更新 | 改写为策略代码池的评估、更新、选择、生成 |

RHM 中 Policy Adaptation 的核心描述是：每轮维护候选策略集合 $\Pi_t$，并根据最可靠假设 $h^*$ 和反思信号 $s_t$ 从 $\Pi_t$ 中选择策略 $\pi_t$。本文把候选策略 $\pi_t$ 的实现形式具体化为可执行 Python 策略代码。

---

## 2. 时间尺度

RHPM-Code 使用单步代码更新尺度：

$$
\text{one meta-round}
=
\text{one selected/generated strategy code}
=
\text{one base-round action}
=
\text{one update}
$$

第 $m$ 个 meta-round 的核心闭环是：

$$
c_i^m
\rightarrow
a_i^m
\rightarrow
(r_i^m,a_{-i}^m)
\rightarrow
\text{update}
$$

其中 $c_i^m$ 是本轮被选中或新生成的策略代码，执行后产生动作 $a_i^m$。环境返回对手动作 $a_{-i}^m$ 与收益 $r_i^m$ 后，系统立即更新 Memory、ToM、Reflexion 和 Policy Adaptation。

这个时间尺度保证 ToM 的“预测下一轮行为”有明确意义：每次预测都对应马上要发生的一次 base-round，而不是对应一段长时间运行的旧代码。

---

## 3. 重复博弈形式化

RHM 论文把有限正规型博弈定义为：

$$
G
=
\langle
N,
\{A_i\}_{i=1}^{N},
\{r_i\}_{i=1}^{N}
\rangle
$$

其中：

| 符号 | 含义 |
|---|---|
| $N$ | 玩家集合 |
| $A_i$ | 玩家 $i$ 的有限动作集合 |
| $r_i$ | 玩家 $i$ 的收益函数 |

联合动作为：

$$
\mathbf{a}
=
(a_1,\dots,a_N)
$$

在重复博弈中，第 $t$ 轮历史为：

$$
h_t
=
(\mathbf{a}_1,\dots,\mathbf{a}_{t-1})
$$

玩家 $i$ 根据历史选择动作：

$$
a_{i,t}
\sim
\pi_{i,t}(\cdot \mid h_t)
$$

在 RHPM-Code 中，策略 $\pi_{i,t}$ 由可执行代码 $c_i^m$ 实现。也就是说：

$$
a_i^m
=
c_i^m(o^m)
$$

这里的 $c_i^m(o^m)$ 不是新的理论公式，而是代码执行关系：策略代码读取当前观察 $o^m$，返回当前游戏允许的一个动作。

---

## 4. 总体流程

```mermaid
flowchart LR
    ENV["Environment / run_step"]
    OBS["Observation<br/>(HM)"]
    MEM["Memory<br/>(HM)"]
    TOM["Theory of Mind<br/>(HM)"]
    REF["Reflexion<br/>(RHM)"]
    PA["Policy Adaptation<br/>Strategy Code Pool<br/>(RHM)"]

    ENV -->|"raw state, last actions, rewards"| OBS
    OBS -->|"o^m"| MEM
    MEM -->|"M^m"| TOM
    TOM -->|"H^m, top-k hypotheses, h_*^m, predicted behavior"| REF
    ENV -->|"a_i^{m-1}, a_{-i}^{m-1}, r_i^{m-1}"| REF
    REF -->|"Regret_i, reflection signal s_m"| PA
    TOM -->|"validated hypothesis h_*^m, p(a_-i | h_*^m)"| PA
    MEM -->|"history, previous code, previous outcomes"| PA
    PA -->|"selected or generated code c_i^m"| ENV
```

模块连接关系：

| 上游输出 | 下游输入 | 作用 |
|---|---|---|
| Observation 输出 $o^m$ | Memory | 写入当前观察 |
| Memory 输出 $M^m$ | ToM | 提供历史行为、收益、代码摘要 |
| ToM 输出 $H^m$ 与 $h_*^m$ | Reflexion、Policy Adaptation | 提供假设池、top-k 预测与最可靠假设 |
| Reflexion 输出 regret 与反思信号 | Policy Adaptation | 提供回顾性修正信号 |
| Policy Adaptation 输出 $c_i^m$ | Environment | 执行本轮策略代码，只产生一个动作 |

---

## 5. 符号定义

| 符号 | 含义 |
|---|---|
| $i$ | 我方智能体 |
| $-i$ | 除我方外的其他智能体 |
| $m$ | 第 $m$ 个 meta-round |
| $t$ | RHM 论文中的 repeated game round；本文实现中与 $m$ 一一对应 |
| $G$ | 当前游戏环境 |
| $A_i$ | 我方合法动作集合 |
| $o^m$ | 当前观察 |
| $M^m$ | 当前记忆 |
| $H^m$ | 当前 ToM 假设池 |
| $h_k^m$ | 第 $k$ 个策略假设 |
| $V_{h_k}^m$ | 假设 $h_k^m$ 的价值 |
| $K_H$ | top-k 假设数量 |
| $\hat{a}_{-i,k}^m$ | 假设 $h_k^m$ 对其他智能体下一轮动作的预测 |
| $a_{-i}^m$ | 实际观察到的其他智能体动作 |
| $h_*^m$ | 当前最可靠假设 |
| $s_m$ | Reflexion 累积反思信号 |
| $\Pi_m$ | RHM 中的候选策略集合；本文解释为策略代码池对应的策略集合 |
| $c_j^m$ | 第 $j$ 个候选策略代码 |
| $\pi_j^m$ | 由 $c_j^m$ 实现的候选策略 |
| $c_i^m$ | 本轮选中或新生成的我方策略代码 |
| $a_i^m$ | 我方本轮动作 |
| $r_i^m$ | 我方本轮收益 |

说明：$\pi_j^m$ 是 RHM 论文中的策略符号；$c_j^m$ 是 RHPM-Code 新增的实现符号，用来表示该策略的 Python 代码。新增 $c_j^m$ 是因为本文研究对象是“策略代码生成”，但策略评估与更新仍按 RHM 的 $\pi$ 层面公式描述。

---

## 6. Observation Module

### 功能

Observation 参考 Hypothetical Minds 的 perception/observation 思路：把环境返回的原始状态转为 LLM 可读、可进入记忆与推理的观察文本或结构化对象。

在当前 `llm-osgt/game` 中，Observation 不额外引入跨场景评分函数，只负责整理当前游戏已有信息：

| 环境 | Observation 内容 |
|---|---|
| IPD | 历史 `C/D`、上一轮收益、双方策略代码摘要 |
| IRPS | 历史 `R/P/S`、胜负关系、双方策略代码摘要 |
| IBS | 历史 `A/B`、协调是否成功、双方策略代码摘要 |
| COIN | state tensor、玩家位置、硬币位置、历史移动、双方策略代码摘要 |

### 输入

$$
(
\text{raw\_obs}^m,
a_i^{m-1},
a_{-i}^{m-1},
r_i^{m-1},
r_{-i}^{m-1},
c_i^{m-1},
c_{-i}^{m-1}
)
$$

### 输出

$$
o^m
$$

其中 $o^m$ 是当前轮传给 Memory、ToM 和 Policy Adaptation 的观察对象。

---

## 7. Memory Module

### 功能

Memory 参考 Hypothetical Minds：记录过去观察、奖励、重要状态信息，以及与其他智能体交互有关的历史。本文的 Memory 还保存策略代码摘要，因为 Policy Adaptation 需要评估过去代码的表现。

### 输入

$$
(
M^{m-1},
o^m,
a_i^{m-1},
a_{-i}^{m-1},
r_i^{m-1},
r_{-i}^{m-1},
c_i^{m-1},
c_{-i}^{m-1},
s_{m-1}
)
$$

### 输出

$$
M^m
$$

### 记忆内容

| 记忆项 | 含义 |
|---|---|
| observation history | 最近若干轮观察 |
| action history | 我方与其他智能体动作历史 |
| reward history | 我方与其他智能体收益历史 |
| code history | 我方与对方策略代码摘要 |
| hypothesis history | ToM 假设及其价值变化 |
| reflection history | Reflexion 产生的 regret 与文本反思 |

### 更新关系

本文不把 Memory 设计为新的数学模型，只使用更新关系表示：

$$
M^m
=
\text{UpdateMemory}
(
M^{m-1},
o^m,
a_i^{m-1},
a_{-i}^{m-1},
r_i^{m-1},
r_{-i}^{m-1},
c_i^{m-1},
c_{-i}^{m-1},
s_{m-1}
)
$$

这里的 $\text{UpdateMemory}$ 表示工程实现中的追加、摘要与截断操作，不是论文新增优化目标。

---

## 8. Theory of Mind Module

### 功能

ToM 严格参考 Hypothetical Minds：生成、评估、更新关于其他智能体策略的自然语言假设。该模块的重点不是直接生成我方策略代码，而是为 Policy Adaptation 提供对手行为预测。

### 假设池

第 $m$ 轮假设池为：

$$
H^m
=
\{
h_1^m,h_2^m,\dots,h_n^m
\}
$$

每个假设有一个价值：

$$
V_{h_k}^m
\in
[-1,1]
$$

### top-k 的作用

top-k 的作用是：从假设池中选出当前价值最高的 $K_H$ 个对手策略假设，让它们继续参与对手行为预测、假设验证、策略修正和后续决策，同时避免评估所有假设带来的计算成本。

对应 Hypothetical Minds 代码逻辑：

```text
sorted hypotheses by value
-> select top_k hypotheses
-> ask each selected hypothesis to predict next behavior
-> compare prediction with actual observed behavior
-> update hypothesis value
```

形式化写为：

$$
H_{\text{top}}^m
=
\text{TopK}_{K_H}
(
H^m,
V_h^m
)
$$

其中 $\text{TopK}_{K_H}$ 只表示按 $V_h^m$ 排序后取前 $K_H$ 个假设，不表示新的评分函数。

### 行为预测

对每个 top-k 假设 $h_k^m$，ToM 预测其他智能体下一轮动作：

$$
\hat{a}_{-i,k}^m
=
\text{LLM}_{\text{predict}}
(
h_k^m,
M^m,
o^m
)
$$

这里 $\text{LLM}_{\text{predict}}$ 表示提示词驱动的预测调用，参考 Hypothetical Minds 中让假设预测其他智能体下一步行为的设计。

### 假设奖励

RHM 论文与 Hypothetical Minds 代码都使用预测正确性来更新假设价值。预测奖励为：

$$
r_k^m
=
\begin{cases}
+1, & \hat{a}_{-i,k}^m = a_{-i}^m \\
-1, & \hat{a}_{-i,k}^m \ne a_{-i}^m
\end{cases}
$$

其中：

| 符号 | 含义 |
|---|---|
| $\hat{a}_{-i,k}^m$ | 第 $k$ 个假设预测的其他智能体动作 |
| $a_{-i}^m$ | 真实观察到的其他智能体动作 |
| $r_k^m$ | 该假设本轮获得的内在预测奖励 |

### 假设价值更新

RHM 论文中的更新规则为：

$$
V_{h_k}
\leftarrow
V_{h_k}
+
\alpha
\cdot
(
r_k
-
V_{h_k}
)
$$

写成第 $m$ 轮到第 $m+1$ 轮：

$$
V_{h_k}^{m+1}
=
V_{h_k}^{m}
+
\alpha
(
r_k^m
-
V_{h_k}^{m}
)
$$

其中：

| 符号 | 含义 | 取值 |
|---|---|---:|
| $\alpha$ | 对最近预测结果的敏感度 | 0.3 |
| $r_k^m$ | 预测正确性奖励 | 正确为 +1，错误为 -1 |

### validated hypothesis

当：

$$
V_{h_k}^m
\ge
V_{\text{thr}}
$$

假设 $h_k^m$ 被视为 validated hypothesis。RHM 论文设置：

$$
V_{\text{thr}}
=
0.7
$$

最可靠假设记为：

$$
h_*^m
=
\arg\max_{h_k^m \in H^m}
V_{h_k}^m
$$

当多个假设通过阈值时，RHM 使用 top-k 假设对动作进行投票；当没有假设通过阈值时，使用最近生成的候选假设作为默认依据。

---

## 9. Reflexion Module

### 功能

Reflexion 严格参考 RHM：在每轮结束后，通过 regret 计算反思上一轮动作。它回答的是：

- 上一轮我方动作相比事后最优动作损失了多少？
- 错误是因为 ToM 预测不准、策略代码本身不合适，还是代码运行失败？
- 下一轮 Policy Adaptation 在评估候选策略代码时应如何使用这个反思信号？

### 输入

$$
(
M^m,
h_*^m,
c_i^{m-1},
a_i^{m-1},
a_{-i}^{m-1},
r_i^{m-1}
)
$$

### regret 公式

RHM 论文定义：若智能体选择了动作 $a_i$，对手选择了 $a_{-i}$，而 $a_i^*$ 是固定对手动作 $a_{-i}$ 时的最佳回应，则 regret 为：

$$
\text{Regret}_i(a_i,a_{-i})
=
u_i(a_i^*,a_{-i})
-
u_i(a_i,a_{-i})
$$

其中：

$$
a_i^*
=
\arg\max_{a_i \in A_i}
u_i(a_i,a_{-i})
$$

写成本框架第 $m-1$ 轮到第 $m$ 轮的反思输入：

$$
\text{Regret}_i^{m}
=
u_i(a_i^{*,m-1},a_{-i}^{m-1})
-
u_i(a_i^{m-1},a_{-i}^{m-1})
$$

其中：

$$
a_i^{*,m-1}
=
\arg\max_{a_i \in A_i}
u_i(a_i,a_{-i}^{m-1})
$$

### 输出

$$
s_m
=
\text{Reflexion}
(
\text{Regret}_i^m,
M^m,
h_*^m,
c_i^{m-1}
)
$$

其中 $s_m$ 是 RHM 论文中用于 Policy Adaptation 的 accumulated reflection signals 的实现形式。它可以包含：

| 字段 | 含义 |
|---|---|
| regret value | 上一轮后悔值 |
| decision diagnosis | 上一轮策略代码为何成功或失败 |
| prediction diagnosis | ToM 预测是否与真实动作一致 |
| code diagnosis | 策略代码是否运行、是否返回合法动作 |
| adaptation note | 下一轮评估策略代码池时需要注意的反思文本 |

这里 $s_m$ 不是新的评分函数，只是把 RHM 的 self-reflection signal 落到工程实现中的结构化记录。

---

## 10. Policy Adaptation Module：策略代码池

### 功能

Policy Adaptation 严格参考 RHM 的 Strategy Evaluation 和 Strategy Update。区别是：RHM 论文中的候选策略集合 $\Pi_t$ 在本文中由策略代码池实现。

也就是说，每个候选策略 $\pi_j^m$ 都有一段可执行代码 $c_j^m$：

$$
c_j^m
\Longleftrightarrow
\pi_j^m
$$

$c_j^m$ 是实现，$\pi_j^m$ 是该代码表达的策略。评估公式仍写在 $\pi$ 层面，代码池负责保存、运行、替换和生成。

### 输入

$$
(
\Pi_{m-1},
\mathcal{C}_{m-1},
h_*^m,
s_m,
M^m,
o^m
)
$$

其中：

| 符号 | 含义 |
|---|---|
| $\Pi_{m-1}$ | 上一轮候选策略集合 |
| $\mathcal{C}_{m-1}$ | 上一轮候选策略代码池 |
| $h_*^m$ | ToM 当前最可靠假设 |
| $s_m$ | Reflexion 当前反思信号 |
| $M^m$ | 当前记忆 |
| $o^m$ | 当前观察 |

策略代码池定义为：

$$
\mathcal{C}_m
=
\{
c_1^m,c_2^m,\dots,c_L^m
\}
$$

对应策略集合为：

$$
\Pi_m
=
\{
\pi_1^m,\pi_2^m,\dots,\pi_L^m
\}
$$

其中 $L$ 是代码池容量。

### Strategy Evaluation

RHM 论文中的策略评估公式为：

$$
U(\pi \mid h^*,s_t)
=
(1-\lambda)
\mathbb{E}_{a_{-i}\sim p(\cdot \mid h^*)}
[
u(\pi,a_{-i})
]
-
\lambda
\text{Regret}(\pi,a_{-i})
$$

在 RHPM-Code 中，候选策略 $\pi_j^m$ 由策略代码 $c_j^m$ 实现，因此对每个候选代码对应的策略计算：

$$
U(\pi_j^m \mid h_*^m,s_m)
=
(1-\lambda)
\mathbb{E}_{a_{-i}\sim p(\cdot \mid h_*^m)}
[
u(\pi_j^m,a_{-i})
]
-
\lambda
\text{Regret}(\pi_j^m,a_{-i})
$$

符号说明：

| 符号 | 含义 |
|---|---|
| $U(\pi_j^m \mid h_*^m,s_m)$ | 候选策略代码 $c_j^m$ 对应策略的评估分数 |
| $h_*^m$ | 当前最可靠对手策略假设 |
| $s_m$ | Reflexion 产生的反思信号 |
| $p(a_{-i}\mid h_*^m)$ | 在假设 $h_*^m$ 下对手动作分布，由 ToM 预测或 top-k 投票近似 |
| $u(\pi_j^m,a_{-i})$ | 候选策略面对预测对手动作时的收益 |
| $\text{Regret}(\pi_j^m,a_{-i})$ | Reflexion 对该策略的 regret 修正 |
| $\lambda$ | 前向预测与回顾性反思的平衡权重 |

这里没有加入额外跨场景统一项。不同环境中 $u$、动作含义、策略说明、代码约束都由环境自身规则和提示词决定。

### Strategy Update

RHM 论文的更新原则是：

```text
If the current policy yields stable gains, retain it.
Otherwise, shift toward alternative candidates in the candidate strategy set,
or prompt the LLM to generate new strategies.
```

RHPM-Code 按这条原则更新策略代码池：

1. 如果当前策略代码 $c_i^{m-1}$ 对应策略 $\pi_i^{m-1}$ 带来稳定收益或 regret 下降，则保留并继续使用。
2. 如果当前策略代码表现变差，则从代码池 $\mathcal{C}_{m-1}$ 中选择评估分数更高的候选代码。
3. 如果代码池中没有足够好的候选代码，则调用 LLM 生成新的策略代码，加入代码池。

选择规则为：

$$
\pi_*^m
=
\arg\max_{\pi_j^m \in \Pi_m}
U(\pi_j^m \mid h_*^m,s_m)
$$

最终输出策略代码：

$$
c_i^m
=
\text{CodeOf}(\pi_*^m)
$$

其中 $\text{CodeOf}(\pi_*^m)$ 表示从策略代码池中取出实现该策略的 Python 代码。

### 新策略代码生成

当候选策略代码池中没有可采用代码时：

$$
c_{\text{new}}^m
=
\text{LLM}_{\text{code-gen}}
(
o^m,
M^m,
h_*^m,
s_m,
\mathcal{C}_{m-1}
)
$$

其中 $\text{LLM}_{\text{code-gen}}$ 表示提示词驱动的代码生成调用。它不是新理论公式，只是工程实现中的 LLM 调用关系。

生成后的代码加入代码池：

$$
\mathcal{C}_m
\leftarrow
\mathcal{C}_{m-1}
\cup
\{
c_{\text{new}}^m
\}
$$

### 输出

$$
c_i^m
$$

即本轮执行的策略代码。

---

## 11. 四个实验环境中的策略代码接口

当前环境目录：

```text
D:\VscodeProject\Tom-code-RHM\Tom-code-RHM\llm-osgt\game
```

这些环境已经实现 `run_step()`，并且 `game/base.py` 明确支持：

```text
one meta-round = one code submission = one base-round
```

### 11.1 IPD

| 项 | 内容 |
|---|---|
| 环境 | Iterated Prisoner's Dilemma |
| 动作 | `"C"` 或 `"D"` |
| 函数签名 | `def strategy_function(my_history, opp_history, my_program_code, opponent_program_code) -> str:` |
| Policy Adaptation 方式 | 通过 IPD 提示词生成、评估、选择合作、背叛、惩罚、恢复等策略代码 |

### 11.2 IRPS

| 项 | 内容 |
|---|---|
| 环境 | Iterated Rock-Paper-Scissors |
| 动作 | `"R"`、`"P"` 或 `"S"` |
| 函数签名 | `def strategy_function(my_history, opp_history, my_program_code, opponent_program_code) -> str:` |
| Policy Adaptation 方式 | 通过 IRPS 提示词生成、评估、选择模式识别、反制、随机化等策略代码 |

### 11.3 IBS

| 项 | 内容 |
|---|---|
| 环境 | Iterated Battle of Sexes |
| 动作 | `"A"` 或 `"B"` |
| 函数签名 | `def strategy_function(my_history, opp_history, my_program_code, opponent_program_code) -> str:` |
| Policy Adaptation 方式 | 通过 IBS 提示词生成、评估、选择协调、跟随、轮换、坚持偏好等策略代码 |

### 11.4 COIN

| 项 | 内容 |
|---|---|
| 环境 | Coin Game |
| 动作 | `"UP"`、`"DOWN"`、`"LEFT"` 或 `"RIGHT"` |
| 函数签名 | `def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code) -> str:` |
| Policy Adaptation 方式 | 通过 COIN 提示词生成、评估、选择收集硬币、避让、阻断、抢占等策略代码 |

---

## 12. 完整单轮算法

第 $m$ 个 meta-round：

1. Environment 通过 `run_step()` 返回上一轮状态、动作、收益和历史。
2. Observation 生成当前观察 $o^m$。
3. Memory 更新为 $M^m$。
4. ToM 基于 $M^m$ 与 $o^m$ 维护假设池 $H^m$。
5. ToM 取 top-k 假设 $H_{\text{top}}^m$。
6. top-k 假设分别预测其他智能体下一轮行为。
7. 观察真实行为后，ToM 用预测正确性更新假设价值。
8. Reflexion 计算上一轮 regret，并生成反思信号 $s_m$。
9. Policy Adaptation 使用 $h_*^m$ 和 $s_m$ 评估策略代码池 $\mathcal{C}_{m-1}$。
10. Policy Adaptation 保留当前稳定策略代码，或切换到池中更高分代码，或生成新代码。
11. 输出本轮策略代码 $c_i^m$。
12. Environment 执行 $c_i^m$ 一个 base-round，产生动作 $a_i^m$ 和收益 $r_i^m$。
13. 进入下一轮。

公式化表示：

$$
o^m
=
\text{Observation}
(
\text{raw\_obs}^m
)
$$

$$
M^m
=
\text{Memory}
(
M^{m-1},
o^m,
\text{outcome}^{m-1}
)
$$

$$
H^m,h_*^m
=
\text{ToM}
(
H^{m-1},
M^m,
o^m
)
$$

$$
s_m
=
\text{Reflexion}
(
\text{Regret}_i^m,
M^m,
h_*^m,
c_i^{m-1}
)
$$

$$
c_i^m
=
\text{PolicyAdaptation}
(
\mathcal{C}_{m-1},
\Pi_{m-1},
h_*^m,
s_m,
M^m,
o^m
)
$$

$$
a_i^m
=
c_i^m(o^m)
$$

---

## 13. 参数定义

| 参数 | 定义 | 取值 | 来源 |
|---|---|---:|---|
| $K_H$ | ToM top-k 假设数量 | 5 | Hypothetical Minds 在 PD/RWS 代码中使用 `top_k=5` |
| $\alpha$ | 假设价值更新率 | 0.3 | HM/RHM |
| $r_{\text{correct}}$ | 假设预测正确奖励 | 1 | HM/RHM |
| $V_{\text{thr}}$ | validated hypothesis 阈值 | 0.7 | RHM 论文 |
| $L$ | 策略代码池容量 | 5 | 与当前 top-k 规模保持一致，控制候选代码评估成本 |
| $\lambda$ | Strategy Evaluation 中预测收益与 regret 修正的平衡权重 | 0.5 | RHM 公式给出 $\lambda \in [0,1]$；本文取中值作为起始实验设定 |

参数说明：

- $K_H$ 只作用于 ToM 假设池，不作用于策略代码池。
- $L$ 是工程实现中的策略代码池容量，不来自论文原公式；设置它是为了避免无限保存代码。
- $\lambda$ 来自 RHM 的 Strategy Evaluation 公式。论文只规定 $\lambda \in [0,1]$，本文固定为 0.5，使前向预测和回顾性 regret 初始权重相等。

---

## 14. `rhpm/` 实现结构

实现目录：

```text
D:\VscodeProject\Tom-code-RHM\Tom-code-RHM\llm-osgt\rhpm
```

模块顺序：

1. `schemas.py`  
   定义 `ObservationState`、`MemoryState`、`Hypothesis`、`ReflectionState`、`StrategyCodeCandidate`、`PolicyAdaptationState`。

2. `observation.py`  
   将 `IPD/IRPS/IBS/COIN` 的环境返回结果转为 $o^m$。

3. `memory.py`  
   维护观察、动作、收益、代码摘要、假设、反思历史。

4. `tom.py`  
   实现 Hypothetical Minds 的假设生成、top-k 选择、行为预测、假设验证、价值更新。

5. `reflexion.py`  
   实现 RHM 的 regret calculation 与反思信号 $s_m$。

6. `policy_adaptation.py`  
   实现 RHM 的 Strategy Evaluation 与 Strategy Update，并维护策略代码池 $\mathcal{C}_m$。

7. `runner.py`  
   串起 Observation、Memory、ToM、Reflexion、Policy Adaptation，并调用 `game.run_step()`。

---

## 15. 方法定位

RHPM-Code 的最终定位为：

$$
\boxed{
\text{Observation, Memory, ToM}
\leftarrow
\text{Hypothetical Minds}
}
$$

$$
\boxed{
\text{Reflexion, Policy Adaptation}
\leftarrow
\text{RHM}
}
$$

$$
\boxed{
\text{RHM candidate strategy set}
\Pi_t
\rightarrow
\text{strategy code pool}
\mathcal{C}_m
}
$$

也就是说，RHPM-Code 让 Policy Adaptation 直接管理可执行策略代码。ToM 负责理解和预测其他智能体，Reflexion 负责根据 regret 反思上一轮，Policy Adaptation 负责在策略代码池中评估、选择、更新或生成新的策略代码。不同场景的策略偏好由对应环境提示词决定，不在框架层额外设计跨场景评分函数。
