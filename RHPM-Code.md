# RHPM-Code：基于 Hypothetical Minds 与 RHM 的高层策略目标池代码生成框架

本文档定义 RHPM-Code 的完整框架。框架保留 Hypothetical Minds 的主干模块：

```text
Observation -> Memory -> Theory of Mind -> Subgoal
```

并引入 RHM 中的两个机制：

```text
Reflexion -> Policy Adaptation
```

其中 Policy Adaptation 不再只是一个普通的“策略修正”节点，而是维护一个高层策略目标池。每个高层策略目标都可以被评估、更新、保留、替换或扩展。最终选中的高层策略目标会进入 Subgoal Module，再由 Strategy Code Generation 生成只执行一个 base-round 的策略代码。

因此 RHPM-Code 的核心定义是：

$$
\boxed{
\text{RHPM-Code}
=
\text{HM 主干}
+
\text{RHM Reflexion}
+
\text{RHM 高层策略目标池式 Policy Adaptation}
+
\text{One-round Strategy Code Generation}
}
$$

本文档只描述框架、符号、模块、公式、参数与模块连接关系；提示词模板放在后续独立文档或 `rhpm/prompts/` 中维护。

---

## 1. 论文与代码依据

### 1.1 Hypothetical Minds 复用部分

来源：

- `D:\VscodeProject\Tom-code-RHM\Hypothetical-Minds`
- `D:\VscodeProject\Tom-code-RHM\RHM\ICLR-2025-hypothetical-minds-scaffolding-theory-of-mind-for-multi-agent-tasks-with-large-language-models-Paper-Conference.pdf`

复用模块：

| 模块 | 在 Hypothetical Minds 中的作用 | 在 RHPM-Code 中的作用 |
|---|---|---|
| Observation | 把局部环境状态转为 LLM 可读状态 | 把 `IPD/IRPS/IBS/COIN` 的原始状态与历史结果转为统一观察 |
| Memory | 记录观察过的状态、交互历史、奖励与任务进展 | 记录历史动作、收益、代码摘要、假设变化与策略目标表现 |
| Theory of Mind | 生成、评估、更新对其他智能体策略的假设 | 维护对手/队友策略假设池，并预测其下一步行为 |
| Subgoal | 把高层策略拆成当前可执行子目标 | 把被选中的高层策略目标转为本轮代码生成目标 |

Hypothetical Minds 代码中可直接对应的关键变量包括：

| 变量 | 含义 |
|---|---|
| `memory_states` | 已观察状态记忆 |
| `opponent_hypotheses` / `teammate_hypotheses` | 对手或队友假设池 |
| `value` | 假设价值 |
| `alpha` | 假设价值更新率 |
| `correct_guess_reward` | 预测正确奖励 |
| `good_hypothesis_thr` | 有效假设阈值 |
| `top_k` | 每轮进入评估的 top-k 假设数 |
| `generate_hls_user_message` | 高层策略生成入口 |
| `subgoal_module` | 子目标生成模块 |
| `get_actions_from_plan` | 把计划转换成动作 |

### 1.2 RHM 复用部分

来源：

- `D:\VscodeProject\Tom-code-RHM\RHM\Solving Repeated Games with Large Language Model.pdf`

RHM 的关键思想是：仅靠 ToM 建模对手不够，还需要把上一轮结果转化为反思信号，并把反思信号用于策略更新。RHM 中的 Policy Adaptation 包含：

| RHM 机制 | 在 RHPM-Code 中的定义 |
|---|---|
| Strategy Evaluation | 对高层策略目标池中的候选目标进行收益、后悔值、代码可执行性综合评分 |
| Strategy Update | 更新候选高层策略目标的价值，保留有效目标，淘汰低效目标 |
| Generate New Strategy | 当现有目标池中没有足够好的目标时，由 LLM 生成新的高层策略目标 |

RHPM-Code 对 RHM 的关键扩展是：RHM 的 candidate strategy set 被具体化为高层策略目标池，而不是低层动作集合。

---

## 2. 时间尺度

RHPM-Code 使用单步更新尺度：

$$
\text{one meta-round}
=
\text{one strategy code generation}
=
\text{one base-round action}
=
\text{one update}
$$

第 $m$ 个 meta-round 只生成一次策略代码：

$$
c_i^m \rightarrow a_i^m \rightarrow \text{environment step} \rightarrow \text{update}
$$

这解决了“生成一次策略代码却执行很多轮，导致 ToM 预测下一轮动作意义不清”的问题。每次 ToM 预测的对象就是下一次将发生的 base-round 行为；预测后立刻观察真实行为并更新假设、反思与高层策略目标池。

---

## 3. 总体流程

```mermaid
flowchart LR
    ENV["Environment"]
    OBS["Observation<br/>(HM)"]
    MEM["Memory<br/>(HM)"]
    TOM["Theory of Mind<br/>(HM)"]
    REF["Reflexion<br/>(RHM)"]
    PA["Policy Adaptation<br/>High-Level Goal Strategy Pool<br/>(RHM + RHPM)"]
    SUB["Subgoal<br/>(HM)"]
    CODE["Strategy Code Generation<br/>(RHPM-Code)"]

    ENV -->|"raw observation, last actions, rewards"| OBS
    OBS -->|"o^m"| MEM
    MEM -->|"M^m"| TOM
    TOM -->|"H^m, h_*^m, predicted opponent behavior"| REF
    MEM -->|"history, payoff, code summary"| REF
    ENV -->|"outcome^{m-1}"| REF
    TOM -->|"h_*^m, prediction distribution"| PA
    REF -->|"rho^m, R^m"| PA
    MEM -->|"historical performance"| PA
    PA -->|"selected high-level goal pi_*^m"| SUB
    OBS -->|"o^m"| SUB
    MEM -->|"M^m"| SUB
    TOM -->|"h_*^m"| SUB
    SUB -->|"g^m"| CODE
    CODE -->|"c_i^m"| ENV
```

模块连接关系：

| 上游输出 | 下游输入 | 含义 |
|---|---|---|
| Observation 输出 $o^m$ | Memory | 把当前观察写入记忆 |
| Memory 输出 $M^m$ | ToM | 为假设生成、预测、评估提供历史 |
| ToM 输出 $H^m,h_*^m$ | Reflexion、Policy Adaptation、Subgoal | 提供对手/队友模型与最高价值假设 |
| Reflexion 输出 $\rho^m,R^m$ | Policy Adaptation | 提供自我反思与后悔信号 |
| Policy Adaptation 输出 $\pi_*^m$ | Subgoal | 给出本轮采用的高层策略目标 |
| Subgoal 输出 $g^m$ | Strategy Code Generation | 给出本轮代码要实现的具体目标 |
| Strategy Code Generation 输出 $c_i^m$ | Environment | 代码运行一次，产生动作 $a_i^m$ |

---

## 4. 符号定义

| 符号 | 含义 |
|---|---|
| $i$ | 我方智能体 |
| $-i$ | 对手、队友或其他智能体 |
| $m$ | 第 $m$ 个 meta-round |
| $G$ | 当前游戏环境，$G \in \{\text{IPD},\text{IRPS},\text{IBS},\text{COIN}\}$ |
| $o^m$ | 第 $m$ 轮观察 |
| $M^m$ | 第 $m$ 轮记忆状态 |
| $H^m$ | 第 $m$ 轮 ToM 假设池 |
| $h_k^m$ | 第 $k$ 个对手/队友策略假设 |
| $V_k^m$ | 假设 $h_k^m$ 的价值 |
| $h_*^m$ | 当前最高价值或被验证的假设 |
| $\hat{\phi}_k^m$ | 假设 $h_k^m$ 对其他智能体下一轮行为的预测 |
| $\phi^m$ | 真实观察到的其他智能体行为 |
| $\rho^m$ | Reflexion 生成的反思文本与结构化信号 |
| $R^m$ | 本轮后悔值 |
| $\Pi^m$ | 第 $m$ 轮高层策略目标池 |
| $\pi_j^m$ | 第 $j$ 个候选高层策略目标 |
| $S_j^m$ | 候选目标 $\pi_j^m$ 的目标价值 |
| $U_j^m$ | 候选目标 $\pi_j^m$ 的本轮评估分数 |
| $\pi_*^m$ | 被选中的高层策略目标 |
| $g^m$ | 本轮子目标 |
| $c_i^m$ | 本轮生成的策略代码 |
| $a_i^m$ | 代码执行产生的本轮动作 |
| $r_i^m$ | 我方本轮收益 |
| $e_{\text{code}}^m$ | 代码错误指标 |

---

## 5. 模块定义

## 5.1 Observation Module

### 功能

把当前游戏环境返回的原始状态、历史动作、历史收益、当前可用动作、双方代码摘要整理成统一观察。

### 输入

$$
(
\text{raw\_obs}^m,
a_i^{m-1},
a_{-i}^{m-1},
r_i^{m-1},
r_{-i}^{m-1},
c_i^{m-1},
c_{-i}^{m-1},
\text{info}^{m-1}
)
$$

### 输出

$$
o^m
=
(
s_i^m,
s_{-i}^m,
h_{\text{act}}^m,
h_{\text{payoff}}^m,
\mathcal{A}_i^G,
\text{rules}^G
)
$$

| 输出项 | 含义 |
|---|---|
| $s_i^m$ | 我方可见状态 |
| $s_{-i}^m$ | 其他智能体可见状态或可推断状态 |
| $h_{\text{act}}^m$ | 历史动作序列 |
| $h_{\text{payoff}}^m$ | 历史收益序列 |
| $\mathcal{A}_i^G$ | 当前游戏的合法动作集合 |
| $\text{rules}^G$ | 当前游戏规则与收益说明 |

### 公式

$$
o^m
=
\text{ObsEncoder}_G
(
\text{raw\_obs}^m,
h_{\text{act}}^{m-1},
h_{\text{payoff}}^{m-1},
c_i^{m-1},
c_{-i}^{m-1}
)
$$

---

## 5.2 Memory Module

### 功能

维护跨轮记忆。Memory 不是单纯保存最后一轮结果，而是保存能支持 ToM、Reflexion 和策略目标池评估的历史摘要。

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
\rho^{m-1},
\pi_*^{m-1}
)
$$

### 输出

$$
M^m
=
(
M_{\text{obs}}^m,
M_{\text{act}}^m,
M_{\text{payoff}}^m,
M_{\text{code}}^m,
M_{\text{reflection}}^m,
M_{\text{goal}}^m
)
$$

| 记忆项 | 含义 |
|---|---|
| $M_{\text{obs}}^m$ | 近期观察 |
| $M_{\text{act}}^m$ | 双方动作历史 |
| $M_{\text{payoff}}^m$ | 双方收益历史 |
| $M_{\text{code}}^m$ | 双方策略代码摘要 |
| $M_{\text{reflection}}^m$ | 近期反思摘要 |
| $M_{\text{goal}}^m$ | 高层策略目标池表现历史 |

### 公式

$$
M^m
=
\text{UpdateMemory}
(
M^{m-1},
o^m,
\text{outcome}^{m-1},
\rho^{m-1},
\pi_*^{m-1}
)
$$

历史窗口固定为：

$$
W=10
$$

即：

$$
M_{\text{act}}^m
=
\text{Last}_{W}
\left(
M_{\text{act}}^{m-1}
\cup
\{(a_i^{m-1},a_{-i}^{m-1})\}
\right)
$$

---

## 5.3 Theory of Mind Module

### 功能

复用 Hypothetical Minds 的 ToM 思路，维护关于其他智能体的假设池。每个假设是一个自然语言策略解释，并带有可更新的价值。

### 输入

$$
(
M^m,
H^{m-1},
o^m
)
$$

### 输出

$$
H^m
=
\{(h_k^m,V_k^m,\hat{\phi}_k^m)\}_{k=1}^{K_H}
$$

并输出：

$$
h_*^m
=
\arg\max_{h_k^m \in H^m} V_k^m
$$

### 假设生成

当假设池为空，或没有假设达到有效阈值时，生成新假设：

$$
h_{\text{new}}^m
=
\text{LLM}_{\text{hyp-gen}}
(
M^m,
o^m,
H^{m-1}
)
$$

### 假设预测

对 top-k 假设预测其他智能体下一轮行为：

$$
\hat{\phi}_k^m
=
\text{LLM}_{\text{predict}}
(
h_k^m,
M^m,
o^m
)
$$

在四个环境中：

| 环境 | $\hat{\phi}_k^m$ 的含义 |
|---|---|
| IPD | 预测对方下一轮选择 `C` 或 `D` |
| IRPS | 预测对方下一轮选择 `R/P/S` |
| IBS | 预测对方下一轮选择 `A` 或 `B`，以及是否倾向协调 |
| COIN | 预测对方下一步移动方向、目标硬币或竞争/避让倾向 |

### 假设评估

真实行为为 $\phi^m$，预测是否正确定义为：

$$
I_k^m
=
\mathbb{I}
[
\hat{\phi}_k^m \approx \phi^m
]
$$

其中 $\approx$ 是环境相关匹配关系：矩阵博弈中通常是动作完全相同；COIN 中可以是目标方向、目标硬币或移动趋势一致。

### 假设价值更新

复用 Hypothetical Minds / RHM 的 Rescorla-Wagner 式更新：

$$
\delta_k^m
=
R_k^m
-
V_k^m
$$

$$
V_k^{m+1}
=
V_k^m
+
\alpha \delta_k^m
$$

其中：

$$
R_k^m
=
\begin{cases}
r_{\text{correct}}, & I_k^m=1 \\
-r_{\text{correct}}, & I_k^m=0
\end{cases}
$$

当：

$$
V_k^m \ge V_{\text{thr}}
$$

假设 $h_k^m$ 被视为 validated hypothesis，可进入后续策略目标池评估。

---

## 5.4 Reflexion Module

### 功能

Reflexion 参考 RHM，用来回答“上一轮我方决策哪里好、哪里错、是否后悔、错误来自 ToM 误判还是策略目标选择错误，还是代码实现错误”。

### 输入

$$
(
M^m,
H^m,
h_*^m,
\pi_*^{m-1},
g^{m-1},
c_i^{m-1},
a_i^{m-1},
a_{-i}^{m-1},
r_i^{m-1},
r_{-i}^{m-1},
e_{\text{code}}^{m-1}
)
$$

### 输出

$$
\rho^m
=
(
\rho_{\text{pred}}^m,
\rho_{\text{goal}}^m,
\rho_{\text{code}}^m,
\rho_{\text{rel}}^m,
R^m
)
$$

| 输出项 | 含义 |
|---|---|
| $\rho_{\text{pred}}^m$ | ToM 预测是否准确，误差在哪里 |
| $\rho_{\text{goal}}^m$ | 上一轮高层策略目标是否合理 |
| $\rho_{\text{code}}^m$ | 代码是否实现了目标，是否发生语法、接口、非法动作或运行错误 |
| $\rho_{\text{rel}}^m$ | 关系层面反馈：合作、冲突、协调、互惠、惩罚、恢复等 |
| $R^m$ | 后悔值 |

### 通用后悔值

对任意环境 $G$，定义事后最优动作：

$$
a_i^{*,m-1}
=
\arg\max_{a_i \in \mathcal{A}_i^G}
u_i^G
(
a_i,
a_{-i}^{m-1},
s^{m-1}
)
$$

后悔值为：

$$
R^m
=
u_i^G
(
a_i^{*,m-1},
a_{-i}^{m-1},
s^{m-1}
)
-
u_i^G
(
a_i^{m-1},
a_{-i}^{m-1},
s^{m-1}
)
$$

解释：

| 条件 | 含义 |
|---|---|
| $R^m=0$ | 上一轮动作在事后看没有可观后悔 |
| $R^m>0$ | 存在更优动作，策略目标池需要降低上一目标价值或切换目标 |
| $e_{\text{code}}^{m-1}=1$ | 错误优先归因给代码生成，不能直接否定 ToM 或高层目标 |

对 COIN 这种空间状态环境，使用局部候选动作近似事后最优：

$$
a_i^{*,m-1}
\approx
\arg\max_{a_i \in \mathcal{A}_{i,\text{local}}^G}
\hat{u}_i^G
(
a_i,
a_{-i}^{m-1},
s^{m-1}
)
$$

### 关系层面反思

为了适配对抗、协作、混合利益三类场景，关系层面反馈不使用 IPD 专属的“信任损失/循环损失/恢复损失”作为核心公式，而统一为关系向量：

$$
\mathbf{q}^m
=
(
q_{\text{conflict}}^m,
q_{\text{coord}}^m,
q_{\text{exploit}}^m,
q_{\text{recovery}}^m
)
$$

| 分量 | 含义 |
|---|---|
| $q_{\text{conflict}}^m$ | 当前行为是否加剧冲突或互相伤害 |
| $q_{\text{coord}}^m$ | 当前行为是否提升协调成功率 |
| $q_{\text{exploit}}^m$ | 当前行为是否利用了对方可预测性 |
| $q_{\text{recovery}}^m$ | 当前行为是否修复了失败协作或冲突关系 |

关系向量的环境实现由收益变化、动作匹配、目标接近度、对方响应变化共同计算：

$$
\mathbf{q}^m
=
\text{RelationSignal}_G
(
o^{m-1},
a_i^{m-1},
a_{-i}^{m-1},
r_i^{m-1},
r_{-i}^{m-1}
)
$$

---

## 5.5 Policy Adaptation Module：高层策略目标池

### 功能

Policy Adaptation 是 RHPM-Code 的核心新增模块。它把 ToM 和 Reflexion 的输出转化为一个可持续更新的高层策略目标池。

该模块不直接输出动作，也不直接输出代码。它输出本轮应采用的高层策略目标：

$$
\pi_*^m
$$

### 高层策略目标池定义

第 $m$ 轮的策略目标池为：

$$
\Pi^m
=
\{
(\pi_j^m,S_j^m,n_j^m,\tau_j^m)
\}_{j=1}^{K_\pi}
$$

| 字段 | 含义 |
|---|---|
| $\pi_j^m$ | 第 $j$ 个高层策略目标的自然语言或结构化描述 |
| $S_j^m$ | 该目标的长期价值 |
| $n_j^m$ | 该目标被选择和评估的次数 |
| $\tau_j^m$ | 该目标最近一次被更新的轮数 |

高层策略目标不是低层动作。它描述的是当前策略倾向，例如：

| 环境 | 高层策略目标示例 |
|---|---|
| IPD | “在对方合作稳定时维持互惠合作；若对方连续背叛则惩罚一轮后尝试恢复合作” |
| IRPS | “降低可预测性，同时优先克制 ToM 预测中概率最高的对手动作” |
| IBS | “优先建立协调惯例；当对方连续坚持某一选项时转向该选项以避免失配” |
| COIN | “优先收集己方硬币；当对方接近我方硬币时选择阻断或避让以降低负外部性” |

### 输入

$$
(
\Pi^{m-1},
M^m,
H^m,
h_*^m,
\rho^m,
R^m,
\mathbf{q}^m,
e_{\text{code}}^{m-1}
)
$$

### 输出

$$
(
\Pi^m,
\pi_*^m
)
$$

### 目标池生成

当目标池为空，或有效目标数不足时，LLM 基于当前记忆、ToM 假设和反思信号生成 top-k 高层策略目标：

$$
\Pi_{\text{new}}^m
=
\text{LLM}_{\text{goal-gen}}
(
M^m,
H^m,
h_*^m,
\rho^m,
\Pi^{m-1}
)
$$

目标池合并为：

$$
\Pi^m
=
\text{TopK}_{K_\pi}
(
\Pi^{m-1}
\cup
\Pi_{\text{new}}^m
)
$$

其中 $K_\pi=5$。

### 策略目标评估

RHM 的 Strategy Evaluation 在 RHPM-Code 中定义为高层策略目标评分：

$$
U_j^m
=
(1-\lambda)
\mathbb{E}_{a_{-i}\sim p(\cdot \mid h_*^m)}
\left[
u_i^G(\pi_j^m,a_{-i},s^m)
\right]
-
\lambda R_j^m
-
\mu e_{\text{code},j}^m
+
\gamma Q_j^m
$$

各项含义：

| 项 | 含义 |
|---|---|
| $\mathbb{E}_{a_{-i}\sim p(\cdot \mid h_*^m)}[u_i^G(\pi_j^m,a_{-i},s^m)]$ | 在当前 ToM 最可信假设下，该高层目标的预期收益 |
| $R_j^m$ | 使用该目标后对应的后悔惩罚 |
| $e_{\text{code},j}^m$ | 该目标对应代码是否出现错误 |
| $Q_j^m$ | 关系层面收益，来自 $\mathbf{q}^m$ |
| $\lambda$ | 收益与后悔的平衡系数 |
| $\mu$ | 代码错误惩罚权重 |
| $\gamma$ | 关系层面信号权重 |

关系层面收益统一定义为：

$$
Q_j^m
=
w_{\text{coord}}^G q_{\text{coord}}^m
-
w_{\text{conflict}}^G q_{\text{conflict}}^m
+
w_{\text{exploit}}^G q_{\text{exploit}}^m
+
w_{\text{recovery}}^G q_{\text{recovery}}^m
$$

不同游戏通过权重体现性质差异：

| 环境 | $w_{\text{coord}}^G$ | $w_{\text{conflict}}^G$ | $w_{\text{exploit}}^G$ | $w_{\text{recovery}}^G$ |
|---|---:|---:|---:|---:|
| IPD | 0.35 | 0.25 | 0.20 | 0.20 |
| IRPS | 0.05 | 0.10 | 0.80 | 0.05 |
| IBS | 0.75 | 0.10 | 0.05 | 0.10 |
| COIN | 0.25 | 0.35 | 0.25 | 0.15 |

### 策略目标价值更新

每个候选目标的长期价值按 RHM 的稳定收益/后悔下降思想更新：

$$
S_j^{m+1}
=
(1-\beta_\pi)S_j^m
+
\beta_\pi U_j^m
$$

选择次数更新：

$$
n_j^{m+1}
=
n_j^m
+
\mathbb{I}[\pi_j^m=\pi_*^m]
$$

更新时间更新：

$$
\tau_j^{m+1}
=
\begin{cases}
m, & \pi_j^m=\pi_*^m \\
\tau_j^m, & \pi_j^m\ne\pi_*^m
\end{cases}
$$

### 策略目标选择

选择目标池中价值最高的高层策略目标：

$$
\pi_*^m
=
\arg\max_{\pi_j^m \in \Pi^m}
S_j^m
$$

如果最高目标价值达到阈值：

$$
\max_j S_j^m \ge S_{\text{thr}}
$$

则直接采用该目标。

如果没有目标达到阈值：

$$
\max_j S_j^m < S_{\text{thr}}
$$

则执行目标池扩展：

$$
\Pi^m
\leftarrow
\text{Prune}
(
\Pi^m,
S_{\text{drop}}
)
\cup
\text{LLM}_{\text{goal-gen}}
(
M^m,
H^m,
h_*^m,
\rho^m,
\Pi^m
)
$$

再重新选择：

$$
\pi_*^m
=
\arg\max_{\pi_j^m \in \Pi^m}
S_j^m
$$

### 稳定性规则

当前目标 $\pi_*^{m-1}$ 被保留当且仅当：

$$
R^m \le R_{\text{stable}}
\quad
\land
\quad
e_{\text{code}}^{m-1}=0
\quad
\land
\quad
S_*^m \ge S_{\text{thr}}
$$

如果：

$$
R^m > R_{\text{stable}}
\quad
\lor
\quad
S_*^m < S_{\text{thr}}
$$

则从目标池中切换到更高价值目标；若没有更高价值目标，则生成新目标。

如果：

$$
e_{\text{code}}^{m-1}=1
$$

则优先保留高层目标并修正代码生成约束，不直接降低 ToM 假设价值或策略目标价值。

---

## 5.6 Subgoal Module

### 功能

复用 Hypothetical Minds 的 Subgoal 模块，把被 Policy Adaptation 选中的高层策略目标转为当前一轮可执行的子目标。

### 输入

$$
(
o^m,
M^m,
h_*^m,
\rho^m,
\pi_*^m
)
$$

### 输出

$$
g^m
=
\text{Subgoal}
(
o^m,
M^m,
h_*^m,
\rho^m,
\pi_*^m
)
$$

### 环境对应

| 环境 | $g^m$ 示例 |
|---|---|
| IPD | “本轮选择合作以测试对方是否恢复合作” |
| IRPS | “本轮选择克制对方最高概率动作的动作，同时避免固定周期” |
| IBS | “本轮选择对方连续坚持的协调点以恢复配合” |
| COIN | “本轮向最近己方硬币移动，若对手阻挡则选择替代方向” |

---

## 5.7 Strategy Code Generation Module

### 功能

Strategy Code Generation 替代 Hypothetical Minds 中的 Action Planner。它不输出多步动作计划，而是输出一段符合当前环境接口的 Python 策略函数。该函数只在当前 base-round 被调用一次。

### 输入

$$
(
o^m,
M^m,
H^m,
h_*^m,
\rho^m,
\pi_*^m,
g^m,
\mathcal{I}_{\text{code}}^G
)
$$

### 输出

$$
c_i^m
=
\text{CodeGen}
(
o^m,
M^m,
H^m,
h_*^m,
\rho^m,
\pi_*^m,
g^m,
\mathcal{I}_{\text{code}}^G
)
$$

运行：

$$
a_i^m
=
\text{Run}
(
c_i^m,
o^m
)
$$

### 代码错误指标

$$
e_{\text{code}}^m
=
\mathbb{I}
[
\text{syntax error}
\lor
\text{interface error}
\lor
\text{runtime error}
\lor
\text{invalid action}
]
$$

### 当前 `llm-osgt/game` 接口

| 环境 | 策略函数接口 | 合法输出 |
|---|---|---|
| IPD | `strategy_function(my_history, opp_history, my_program_code, opponent_program_code)` | `"C"` 或 `"D"` |
| IRPS | `strategy_function(my_history, opp_history, my_program_code, opponent_program_code)` | `"R"`、`"P"` 或 `"S"` |
| IBS | `strategy_function(my_history, opp_history, my_program_code, opponent_program_code)` | `"A"` 或 `"B"` |
| COIN | `strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code)` | `"UP"`、`"DOWN"`、`"LEFT"` 或 `"RIGHT"` |

---

## 6. 四个实验环境的统一适配

当前环境目录：

```text
D:\VscodeProject\Tom-code-RHM\Tom-code-RHM\llm-osgt\game
```

包含：

```text
COIN
IBS
IPD
IRPS
```

这些环境已经提供 `run_step()`，因此 RHPM-Code 直接按“每轮生成一次策略代码，只执行一次动作”的方式接入。

### 6.1 IPD

| 项 | 定义 |
|---|---|
| 游戏类型 | 混合利益重复博弈 |
| 动作空间 | $\mathcal{A}_i=\{C,D\}$ |
| ToM 假设 | 合作型、背叛型、报复型、宽恕型、条件合作型 |
| 高层策略目标池 | 互惠合作、试探、惩罚、恢复合作、利用 |
| Reflexion 重点 | 是否误判对方合作/背叛，是否破坏长期互惠 |
| Subgoal 输出 | 本轮选择 `C` 或 `D` 的意图 |
| Code 输出 | 返回 `"C"` 或 `"D"` 的函数 |

### 6.2 IRPS

| 项 | 定义 |
|---|---|
| 游戏类型 | 对抗型重复博弈 |
| 动作空间 | $\mathcal{A}_i=\{R,P,S\}$ |
| ToM 假设 | 固定偏好、周期策略、反制我方、随机策略 |
| 高层策略目标池 | 克制预测动作、提高随机性、反预测、探索 |
| Reflexion 重点 | 输是因为预测错误，还是因为我方过于可预测 |
| Subgoal 输出 | 本轮选择 `R/P/S` 的意图或混合倾向 |
| Code 输出 | 返回 `"R"`、`"P"` 或 `"S"` 的函数 |

### 6.3 IBS

| 项 | 定义 |
|---|---|
| 游戏类型 | 不对称协作/协调博弈 |
| 动作空间 | $\mathcal{A}_i=\{A,B\}$ |
| ToM 假设 | 对方偏好 A、偏好 B、愿意轮换、坚持己方收益点 |
| 高层策略目标池 | 建立协调惯例、跟随对方、坚持己方偏好、轮换 |
| Reflexion 重点 | 失配是否由我方没有识别对方协调意图导致 |
| Subgoal 输出 | 本轮选择 `A` 或 `B` 的协调理由 |
| Code 输出 | 返回 `"A"` 或 `"B"` 的函数 |

### 6.4 COIN

| 项 | 定义 |
|---|---|
| 游戏类型 | 空间混合利益博弈 |
| 动作空间 | $\mathcal{A}_i=\{\text{UP},\text{DOWN},\text{LEFT},\text{RIGHT}\}$ |
| ToM 假设 | 对方追己方硬币、抢我方硬币、避让、阻挡、随机移动 |
| 高层策略目标池 | 收集己方硬币、抢占收益、阻断对方、避开冲突、恢复互惠 |
| Reflexion 重点 | 移动是否导致错过硬币、撞入冲突或造成负外部性 |
| Subgoal 输出 | 本轮移动方向或目标硬币 |
| Code 输出 | 返回移动动作的函数 |

---

## 7. 完整单轮算法

第 $m$ 个 meta-round 执行：

1. Environment 返回当前原始观察与上一轮结果。
2. Observation 生成 $o^m$。
3. Memory 更新 $M^m$。
4. ToM 使用 $M^m,o^m,H^{m-1}$ 更新假设池 $H^m$。
5. ToM 对 top-k 假设预测其他智能体下一轮行为 $\hat{\phi}_k^m$。
6. ToM 选择当前最高价值假设 $h_*^m$。
7. Reflexion 根据上一轮动作、收益、代码结果与 ToM 误差生成 $\rho^m,R^m,\mathbf{q}^m$。
8. Policy Adaptation 评估高层策略目标池 $\Pi^{m-1}$。
9. Policy Adaptation 更新目标价值，必要时生成新的高层策略目标，得到 $\Pi^m$。
10. Policy Adaptation 选择本轮高层策略目标 $\pi_*^m$。
11. Subgoal 使用 $o^m,M^m,h_*^m,\rho^m,\pi_*^m$ 生成本轮子目标 $g^m$。
12. Strategy Code Generation 生成本轮策略代码 $c_i^m$。
13. Code Validation 检查接口、语法、非法动作与运行错误。
14. Environment 调用 `run_step()` 执行一次 base-round，得到 $a_i^m,a_{-i}^m,r_i^m,r_{-i}^m$。
15. 下一轮用真实结果更新 ToM、Reflexion、Memory 与策略目标池。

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
\rho^m,R^m,\mathbf{q}^m
=
\text{Reflexion}
(
M^m,
H^m,
h_*^m,
\text{outcome}^{m-1}
)
$$

$$
\Pi^m,\pi_*^m
=
\text{PolicyAdaptation}
(
\Pi^{m-1},
M^m,
H^m,
h_*^m,
\rho^m,
R^m,
\mathbf{q}^m
)
$$

$$
g^m
=
\text{Subgoal}
(
o^m,
M^m,
h_*^m,
\rho^m,
\pi_*^m
)
$$

$$
c_i^m
=
\text{CodeGen}
(
o^m,
M^m,
H^m,
h_*^m,
\rho^m,
\pi_*^m,
g^m
)
$$

$$
a_i^m
=
\text{Run}
(
c_i^m,
o^m
)
$$

---

## 8. 参数定义与固定取值

| 参数 | 定义 | 取值 | 来源或作用 |
|---|---|---:|---|
| $K_H$ | ToM 每轮评估的 top-k 假设数 | 5 | 对齐 HM 在 PD/RWS 中的 top-k 设置，并统一四个实验环境 |
| $\alpha$ | ToM 假设价值更新率 | 0.3 | HM / RHM 的假设价值更新 |
| $r_{\text{correct}}$ | 假设预测正确奖励 | 1.0 | HM 设置 |
| $V_{\text{thr}}$ | validated hypothesis 阈值 | 0.7 | HM 设置 |
| $V_0$ | 新假设初始价值 | 0.0 | HM 设置 |
| $W$ | Memory 最近历史窗口 | 10 | 保留足够短期策略变化 |
| $K_\pi$ | 高层策略目标池容量 | 5 | 与 ToM top-k 对齐 |
| $S_0$ | 新高层策略目标初始价值 | 0.0 | 中性初始值 |
| $\beta_\pi$ | 高层策略目标价值更新率 | 0.3 | 与 ToM 更新率一致 |
| $S_{\text{thr}}$ | 可直接采用的高层策略目标阈值 | 0.5 | 低于该值触发目标池扩展 |
| $S_{\text{drop}}$ | 策略目标淘汰阈值 | -0.3 | 长期负价值目标从池中移除 |
| $\lambda$ | 预期收益与后悔惩罚平衡系数 | 0.5 | 同等重视收益与后悔 |
| $\mu$ | 代码错误惩罚权重 | 1.0 | 代码错误必须强惩罚 |
| $\gamma$ | 关系层面信号权重 | 0.2 | 让协作/冲突信号影响策略目标 |
| $R_{\text{stable}}$ | 保留当前目标的后悔上限 | 0.0 | 只有无正后悔才视为稳定 |
| $N_{\text{retry}}$ | 代码生成失败重试次数 | 5 | 对齐当前 `llm-osgt` 代码生成流程 |

这些参数形成固定实验起点。后续消融实验可以只改变一类参数，例如去掉 Reflexion、固定 $\Pi^m$ 不扩展、或把 $K_\pi$ 从 5 改为 1，以验证每个模块贡献。

---

## 9. `rhpm/` 实现结构

RHPM-Code 在以下目录中实现：

```text
D:\VscodeProject\Tom-code-RHM\Tom-code-RHM\llm-osgt\rhpm
```

模块顺序固定为：

1. `schemas.py`  
   定义 `ObservationState`、`MemoryState`、`Hypothesis`、`ReflectionState`、`GoalStrategy`、`PolicyAdaptationState`、`SubgoalState`。

2. `observation.py`  
   把 `IPD/IRPS/IBS/COIN` 的 `run_step()` 状态、动作、收益、代码摘要编码为 $o^m$。

3. `memory.py`  
   实现 $M^m$ 更新，保存最近 $W=10$ 轮观察、动作、收益、代码、反思与目标池表现。

4. `tom.py`  
   实现 HM 的假设生成、top-k 预测、预测评估、价值更新与 validated hypothesis 选择。

5. `reflexion.py`  
   实现 RHM 的后悔计算、预测误差分析、代码错误归因与关系向量 $\mathbf{q}^m$。

6. `policy_adaptation.py`  
   实现高层策略目标池 $\Pi^m$ 的生成、评估、更新、选择、淘汰与扩展。

7. `subgoal.py`  
   复用 HM Subgoal 思路，把 $\pi_*^m$ 转为当前一轮的子目标 $g^m$。

8. `codegen.py`  
   根据 $g^m,\pi_*^m,\rho^m,h_*^m$ 生成符合当前游戏接口的 Python 策略函数。

9. `runner.py`  
   串起完整 one-step RHPM-Code 闭环，并调用 `game.run_step()`。

---

## 10. 方法定位

RHPM-Code 的最终方法定位为：

$$
\boxed{
\text{Observation, Memory, ToM, Subgoal}
\leftarrow
\text{Hypothetical Minds}
}
$$

$$
\boxed{
\text{Reflexion}
\leftarrow
\text{RHM regret/self-reflection}
}
$$

$$
\boxed{
\text{Policy Adaptation}
\leftarrow
\text{RHM strategy evaluation/update}
+
\text{high-level goal strategy pool}
}
$$

$$
\boxed{
\text{Action Planner}
\rightarrow
\text{One-round Strategy Code Generation}
}
$$

因此，高层目标没有从策略自适应中剔除；高层目标就是 Policy Adaptation 管理的核心对象。ToM 负责理解对方，Reflexion 负责理解上一轮自己的得失，Policy Adaptation 负责在高层策略目标池中选择、更新或生成更好的目标，Subgoal 负责把被选中的目标落到当前一轮，Code Generation 负责把当前子目标变成可运行代码。
