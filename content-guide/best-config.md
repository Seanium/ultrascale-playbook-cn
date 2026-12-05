<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Step 1 · 装入显存（Fit in Memory）</div>
    <p>先解决硬约束：让<strong>单个模型实例</strong>跑通完整前向与反向传播。按模型规模与卡数选用 TP / PP / ZeRO-3，必要时叠加 CP（长序列）或 EP（MoE）。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">Step 2 · 对齐全局批量（Hit Target GBS）</div>
    <p>围绕目标全局批量 $\text{GBS}_{\text{tokens}} = \text{DP} \times \text{MBS} \times \text{GAS} \times L$，通过增减 DP、梯度累积步数 GAS 与 CP 精确命中训练配方。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Step 3 · 压榨吞吐与 MFU（Maximize MFU）</div>
    <p>锁定模型与批量后，在节点内拉满 TP 吃透 NVLink，节点间按通信瓶颈权衡 DP/ZeRO 与 PP，并网格扫描微批量大小 MBS。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">实测校验 · 数千次 H100 集群基准</div>
    <p>理论复杂度只提供搜索起点。1–64 节点（8–512×H100）实测揭示小模型强扩展天花板、大模型显存墙，以及代码实现质量对胜负的决定性影响。</p>
  </div>
</div>

前面六章已经拆解了 5D 并行（DP/ZeRO、TP/SP、CP、PP、EP）的全部机制与通信特征。本章给出可直接落地的**三步系统化配置搜索流程**，并结合 Hugging Face Nanotron 团队在 1–64 个 `8×H100` 节点上完成的**数千次真实集群基准测试**，用一线实测数据检验理论直觉。

## <span class="step-badge">01</span> 三步系统化配置搜索流程

在开始调参前，先把决定整个并行配置搜索空间的两个基本守恒方程写清楚。几乎所有配置冲突（例如“加卡反而 MFU 暴跌”或“批量对不上”）都直接源于这两个约束。

<div markdown=1 class="formula-card">
<p class="box-label">核心守恒方程与代数推演</p>

1. **总 GPU 拓扑守恒**（密集模型，每节点通常 $G_{\text{node}} = 8$ 张 GPU）：

$$N_{\text{GPU}} = N_{\text{nodes}} \times G_{\text{node}} = \text{DP} \times \text{TP} \times \text{PP} \times \text{CP}$$

（若为 MoE 模型，通常将专家并行度 $\text{EP}$ 折叠进数据并行域内部，使非专家权重仍沿 $\text{DP}$ 复制/分片，专家权重沿 $\text{EP}$ 分片。）

2. **全局批量守恒**（以 Token 计与以序列条数计）：

$$\text{GBS}_{\text{tokens}} = \text{GBS}_{\text{seq}} \times L = \left(\text{DP} \times \text{MBS} \times \text{GAS}\right) \times L$$

其中 $L$ 为序列长度，$\text{MBS}$ 为单卡单微步处理的序列数（Micro-Batch Size），$\text{GAS}$ 为梯度累积步数（Gradient Accumulation Steps）。

3. **带入本章基准实验条件逐步展开**（$L = 4{,}096$，目标 $\text{GBS}_{\text{tokens}} = 1{,}048{,}576 \approx 1\text{M tokens}$）：

$$\text{GBS}_{\text{seq}} = \frac{1{,}048{,}576}{4{,}096} = 256 \implies \text{DP} \times \text{MBS} \times \text{GAS} = 256$$

**关键代数推论**：当总卡数扩至 $64$ 节点（$512$ GPU）时，若数据并行度达到 $\text{DP} = 128$，则每条 DP 通道上剩余的本地批量预算仅为：

$$\text{MBS} \times \text{GAS} = \frac{256}{128} = 2$$

这意味着要么 $\text{MBS}=2, \text{GAS}=1$，要么 $\text{MBS}=1, \text{GAS}=2$——几乎不存在可调的梯度累积步数来摊薄同步通信或流水线气泡。后文 64 节点小模型效率断崖式下跌，根源正在于此。

</div>

明确守恒约束后，配置搜索按以下三步依次收敛：

### Step 1：让单次训练步装入显存（Fit in Memory）

此阶段不追求最高吞吐，唯一目标是消除 OOM、让**单个完整模型实例**成功跑通前向、反向与优化器更新。按可用硬件预算分为两类策略：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>GPU 充裕场景（GPU-rich）</h4>
    <ul>
      <li><strong>&lt; 10B 模型</strong>：单一并行维度即可装下，例如单节点 8 卡使用 <code>TP=8</code>，或 <code>DP=8 + ZeRO-3 + Full Recompute</code>。</li>
      <li><strong>10B–100B 模型（&gt; 8 GPU）</strong>：三种主流组合起点：
        <ul>
          <li><code>TP=8</code> + 流水线并行（PP）；</li>
          <li><code>TP=8</code> + 数据并行（<code>ZeRO-3</code>）；</li>
          <li>纯数据并行（仅 <code>ZeRO-3</code>）。</li>
        </ul>
      </li>
      <li><strong>512+ GPU 规模</strong>：纯 <code>DP / ZeRO-3</code> 的全卡 <code>AllGather / ReduceScatter</code> 通信开销开始恶化，应将 DP 与 TP 或 PP 组合。</li>
      <li><strong>1024+ GPU 规模</strong>：推荐经典 3D 起点：<code>TP=8</code>（节点内）+ <code>DP (ZeRO-2)</code> + <code>PP</code>（节点间）。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>GPU 紧缺场景（GPU-poor）</h4>
    <ul>
      <li><strong>开启完全激活重计算（Full Activation Recomputation）</strong>：反向传播时重算前向激活，以额外约 $33\%$ 计算量换取大幅激活显存削减（训练略变慢，但可跨过 OOM 红线）。</li>
      <li><strong>增大梯度累积步数（GAS）</strong>：保持极小 $\text{MBS}$（如 $\text{MBS}=1$），在有限显存内通过时间换空间累积出大批量梯度。</li>
    </ul>
    <h4>特殊架构与任务叠加</h4>
    <ul>
      <li><strong>超长序列</strong>：跨节点引入上下文并行（<strong>CP</strong>），线性切分序列激活显存。</li>
      <li><strong>MoE 架构</strong>：跨节点引入专家并行（<strong>EP</strong>），将不同专家权重分布到不同节点。</li>
    </ul>
  </div>
</div>

<div markdown=1 class="intuition-box">
<p class="box-label">工程辨析 · 为什么 Step 1 会用到 DP（ZeRO-3）？</p>
容易混淆的一点是：数据并行（DP）通常被理解为“复制多份模型以提高批量”，但配合 <strong>ZeRO-3</strong> 时，DP 同时承担了<strong>参数、梯度与优化器状态三者全分片</strong>的职责。在 Step 1 中引入 <code>DP + ZeRO-3</code>，目的纯粹是为了把<strong>单个模型实例的参数与状态显存</strong>切分到多张卡上，使其跨过显存门槛，而非为了追求数据并发度。
</div>

### Step 2：达到目标全局批量大小（Achieve Target Global Batch Size）

Step 1 结束后，当前的 $\text{DP} \times \text{MBS} \times \text{GAS}$ 可能远小于或大于预设的目标 $\text{GBS}_{\text{seq}}$。本步只调整批量相关的维度：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>当前 GBS 偏小 → 需要扩容</h4>
    <ul>
      <li>优先扩大数据并行度 <code>DP</code>（消耗更多空闲节点，同步提高吞吐）；</li>
      <li>若节点数已封顶，则调大梯度累积步数 <code>GAS</code>（不增显存、几乎不增通信，但线性延长单步耗时）；</li>
      <li>长序列场景下，可引入或扩展 <code>CP</code> 释放激活显存，为更大批量腾出空间。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>当前 GBS 偏大 → 需要缩容</h4>
    <ul>
      <li>降低数据并行度 <code>DP</code>，将腾出的 GPU 划拨给 <code>TP</code> 或 <code>PP</code> 等模型并行维度；</li>
      <li>长序列场景下，可适当减小上下文并行度 <code>CP</code>。</li>
    </ul>
  </div>
</div>

### Step 3：优化训练吞吐与算力利用率（Maximize MFU）

模型跑通且全局批量锁定后，进入性能压榨阶段。在显存与通信未触顶的前提下，按以下优先级系统调优：

1. **优先吃满节点内高带宽（NVLink）**：逐步增大张量并行度 `TP` 至接近单节点卡数（如 `TP=4` 或 `TP=8`），从而缩小跨节点其他并行维度的通信压力；
2. **在目标 GBS 约束下调高 DP + ZeRO-3**：利用更大范围的参数分片释放显存，反哺更大的 `MBS` 以提升 Tensor Core 算术强度；
3. **DP 通信成为瓶颈时切换至 PP**：当跨节点 `AllReduce` / `AllGather` 拖慢步时间，将部分跨节点 `DP` 替换为流水线并行 `PP`（点对点通信量远低于 DP 集合通信）；
4. **单变量扫描各并行维度**：保持总 GPU 数与目标 GBS 恒定，逐个变动 `(TP, PP, DP, ZeRO)` 组合实测步时间；
5. **精细扫描微批量大小 `MBS`**：在显存余量允许范围内测试多组 `MBS`（对应联动调整 `GAS`），在矩阵乘计算效率、显存峰值与流水线气泡（气泡比 $\propto \frac{\text{PP}-1}{\text{GAS}}$）之间找到最优平衡。

<p markdown=1 class="takeaway"><strong>工程法则：</strong>配置寻优切忌一次性乱改全部超参。严格遵循 <strong>「Step 1 过显存线 → Step 2 锁死 GBS → Step 3 固定 GBS 扫描并行拓扑与 MBS」</strong> 的三阶段解耦顺序，才能在数千种组合中快速收敛到高 MFU 区间。</p>

---

## <span class="step-badge">02</span> 数千次 H100 集群实测：交互式基准探索器

理论推演只能给出候选起点。Hugging Face 团队使用 [Nanotron](https://github.com/huggingface/nanotron) 开源基准测试脚本，在 **1 至 64 个 `8×H100` 节点（8–512 张 H100 GPU）** 上，针对 **1B、3B、8B、80B** 四种典型稠密 Transformer 模型，统一固定：

- 序列长度：$L = 4{,}096$
- 全局批量大小：$\text{GBS}_{\text{seq}} = 256$ 条序列（即 $\text{GBS}_{\text{tokens}} = 1{,}048{,}576 \approx 1\text{M tokens}$）

对**数千种可行分布式配置**开展了真实集群基准测试（涵盖不同 `DP / TP / PP / ZeRO / MBS / GradAcc` 组合）。

<div markdown=1 class="intuition-box">
<p class="box-label">如何阅读下方的交互式基准探索器</p>

- **网格结构**：横向 **4 列**对应模型参数规模（`1B`、`3B`、`8B`、`80B`）；纵向 **7 行**对应集群节点数（`1` 到 `64` 节点，每节点 8 张 H100）。
- **圆点大小（`moar throughput [tok/s]`）**：圆点越大，该配置的总训练吞吐（`tokens/s`）越高；每个网格单元内按吞吐从高到低依次排布。
- **圆点颜色（`gpus go brrr [mfu]`）**：从**青蓝色**（低 MFU）→ **淡紫色**（中等 MFU）→ **粉红色**（高 MFU），直接反映 GPU 有效算力利用率。
- **灰色叉号 `×`（`crashed/oom`）**：表示该配置在实测中因显存溢出（OOM）或运行异常而失败。注意观察 `80B` 模型在 `1–2 nodes` 下全为失败，以及小模型在 `64 nodes` 下粉红高 MFU 点几乎消失的现象。
- **鼠标悬停**：任意点上悬停即可查看完整参数组合（`Nodes`、`MBS`、`GradAcc`、`GBS`、`DP`、`PP`、`TP`、`ZeRO`）与四项实测指标（`MFU`、`tok/s/gpu`、总 `tok/s`、`GPU memory`）。

</div>

<iframe src="{{ 'assets/data/benchmarks/benchmarks_interactive.html' | relative_url }}" title="数千种 GPU 集群并行配置交互式基准实测探索器" data-height="880"></iframe>

为了便于一目了然地对比每个 `(模型规模, 节点数)` 单元格中的**冠军配置**，原著同时将各格点的最优方案汇总绘制成了下方热力图（亮度越高代表 MFU 越高，并标注对应的 `DP / TP / PP / GAS / MBS / ZeRO` 参数）：

![不同模型规模与计算节点数（每节点 8 张 GPU）下最优训练配置的热力图可视化。每个组合标注了数据并行（DP）、张量并行（TP）、流水线并行（PP）、梯度累积步数（GAS）、微批量大小（MBS）以及 ZeRO 优化阶段。颜色亮度表示模型浮点算力利用率（MFU），颜色越亮代表效率越高。](assets/images/what_we_learnt_heatmap.svg)

---

## <span class="step-badge">03</span> 实测数据全景复盘与三大核心发现

将上方交互式基准探索器中每个 `(模型规模, 节点数)` 单元的**最高 MFU 配置**提取汇总为速查表，可以非常清晰地看到并行策略随集群扩展而发生的“相变”：

| 集群规模（8×H100） | 1B 最优 MFU 与配置 | 3B 最优 MFU 与配置 | 8B 最优 MFU 与配置 | 80B 最优 MFU 与配置 |
| :--- | :--- | :--- | :--- | :--- |
| **1 节点（8 GPU）** | **44.3%** · `311k tok/s`<br>`DP4 PP2 TP1 Z1 · MBS4 GA16` (41.8 GB) | **46.7%** · `131k tok/s`<br>`DP4 PP2 TP1 Z1 · MBS2 GA32` (56.9 GB) | **45.2%** · `60k tok/s`<br>`DP2 PP4 TP1 Z1 · MBS1 GA128` (63.1 GB) | *OOM（无法装入）* |
| **2 节点（16 GPU）** | **41.6%** · `584k tok/s`<br>`DP8 PP2 TP1 Z1 · MBS1 GA32` (19.4 GB) | **43.8%** · `246k tok/s`<br>`DP8 PP2 TP1 Z1 · MBS2 GA16` (54.3 GB) | **43.9%** · `117k tok/s`<br>`DP4 PP1 TP4 Z1 · MBS4 GA16` (58.3 GB) | *OOM（无法装入）* |
| **4 节点（32 GPU）** | **38.4%** · `1.08M tok/s`<br>`DP16 PP2 TP1 Z1 · MBS1 GA16` (16.4 GB) | **40.4%** · `455k tok/s`<br>`DP16 PP2 TP1 Z1 · MBS2 GA8` (53.3 GB) | **43.3%** · `230k tok/s`<br>`DP16 PP2 TP1 Z1 · MBS1 GA16` (61.1 GB) | **14.8%** · `9.1k tok/s`<br>`DP1 PP4 TP8 Z0 · MBS1 GA256` (66.0 GB) |
| **8 节点（64 GPU）** | **32.5%** · `1.82M tok/s`<br>`DP32 PP2 TP1 Z1 · MBS1 GA8` (16.3 GB) | **35.5%** · `800k tok/s`<br>`DP32 PP2 TP1 Z1 · MBS1 GA8` (36.7 GB) | **39.5%** · `420k tok/s`<br>`DP32 PP2 TP1 Z1 · MBS1 GA8` (59.1 GB) | **30.6%** · `42.6k tok/s`<br>`DP1 PP16 TP4 Z0 · MBS1 GA256` (63.1 GB) |
| **16 节点（128 GPU）** | **29.5%** · `3.86M tok/s`<br>`DP64 PP1 TP2 Z0 · MBS4 GA1` (38.8 GB) | **34.6%** · `1.71M tok/s`<br>`DP32 PP1 TP4 Z0 · MBS8 GA1` (66.2 GB) | **36.3%** · `772k tok/s`<br>`DP16 PP1 TP8 Z0 · MBS8 GA2` (66.9 GB) | **34.3%** · `84.8k tok/s`<br>`DP1 PP32 TP4 Z0 · MBS1 GA256` (61.2 GB) |
| **32 节点（256 GPU）** | **23.2%** · `6.09M tok/s`<br>`DP64 PP1 TP4 Z0 · MBS4 GA1` (19.6 GB) | **26.8%** · `2.64M tok/s`<br>`DP64 PP1 TP4 Z0 · MBS4 GA1` (39.0 GB) | **32.7%** · `1.39M tok/s`<br>`DP32 PP1 TP8 Z0 · MBS8 GA1` (63.4 GB) | **30.7%** · `152k tok/s`<br>`DP4 PP16 TP4 Z1 · MBS1 GA64` (64.2 GB) |
| **64 节点（512 GPU）** | **5.2%** · `2.36M tok/s`<br>`DP128 PP2 TP2 Z1 · MBS2 GA1` (8.4 GB) | **10.5%** · `2.07M tok/s`<br>`DP128 PP1 TP4 Z1 · MBS2 GA1` (16.4 GB) | **18.7%** · `1.59M tok/s`<br>`DP128 PP1 TP4 Z0 · MBS2 GA1` (57.8 GB) | **17.8%** · `176k tok/s`<br>`DP32 PP1 TP16 Z1 · MBS2 GA4` (53.5 GB) |

从热力图与上述实测全表中，可以提炼出三条贯穿大规模训练的底层规律：

### 发现一：固定 GBS 下，节点数上升导致效率衰减，小模型首当其冲

- **现象**：1B 模型在 1 节点上 MFU 达 **44.3%**，扩到 32 节点降至 **23.2%**，扩到 64 节点（512 卡）更是暴跌至 **5.2%**——总吞吐量反而从 32 节点的 `6.09M tok/s` **倒退**到 `2.36M tok/s`（翻倍加卡，速度反降超过一半！）。3B 模型同样在 64 节点出现总吞吐倒退（`2.64M → 2.07M tok/s`）。
- **物理与代数根因**：
  1. 小模型的隐藏维度 $h$ 较小，单次矩阵乘的计算量与参数量/通信量之比（计算-通信比）天然偏低；
  2. 在常规强扩展中，通常会同步放大全局批量来“喂饱”更多 GPU，但这里 $\text{GBS}_{\text{seq}}$ 被硬锁定在 $256$。当扩至 64 节点时，1B/3B/8B 的梯度累积步数全部被迫压到 $\text{GAS} = 1$，单卡计算时间极短，跨节点通信延迟和同步开销完全无法被计算隐藏。

### 发现二：大模型在少节点面临“显存墙”与“贴边运行低效”

- **现象**：80B 模型在 1 节点（8 卡）与 2 节点（16 卡）直接 OOM；在 **4 节点（32 卡）**上虽然勉强塞入显存（`DP=1, PP=4, TP=8, MBS=1, GA=256`，单卡占 66.0 GB），但 MFU 仅有 **14.8%**。反倒是继续加卡到 **8 节点（30.6%）**与 **16 节点（34.3%）**后，MFU 逆势翻倍攀升。
- **工程机理**：当模型参数、梯度、优化器状态和激活几乎顶满单卡 80 GB 显存极限时，系统被迫启用高开销的显存压缩手段（如极端切分、小微批量或重计算），使得算术强度和并行重叠空间严重受限。一旦节点数越过显存舒适阈值（对 80B 而言约为 8–16 节点），释放出的显存余量允许调度器选择更均衡的并行切分，MFU 随之迎来“拐点式跃升”，随后再在 64 节点因固定 GBS 约束进入通信受限区间（降至 17.8%）。

### 发现三：框架代码实现质量，足以彻底逆转“理论胜负”

- **实证案例**：Nanotron 团队在开发过程中亲历了 TP 与 PP 胜负关系的两次反转：
  1. **初版实现**：张量并行（TP）明显快于流水线并行（PP）；
  2. **优化多节点 PP 代码后**：PP 反超成为更快的选项（从上表 1–8 节点众多胜出配置含 `PP=2/4/16/32` 可见一斑）；
  3. **持续优化 TP 通信重叠后**：预计 TP 将重新夺回性能优势。
- **方法论启示**：任何纸面上的通信量公式都隐含着“各并行维度的重叠效率与内核质量相当”的前提。真实生产中，**代码路径的成熟度（通信重叠、CUDA Stream 编排、内存布局）往往比算法理论差异影响更大**——你必须在自己实际使用的框架版本与目标集群上跑小规模网格基准，而不是套用他人在其他代码库得出的旧经验。

---

## <span class="step-badge">04</span> 集群级大规模基准测试的工程实战教训

理论上，把所有可行的 `(DP, TP, PP, ZeRO, MBS, GAS)` 排成 Slurm 作业数组（Job Arrays）一键提交似乎轻而易举。但一旦在真实 H100 集群上启动数千次实验，分布式基础设施的脆弱性会瞬间暴露。

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>真实集群扫参中的高频故障</h4>
    <ul>
      <li><strong>PyTorch 残留进程</strong>：异常退出后僵尸进程未释放 GPU 显存与端口，污染后续作业。</li>
      <li><strong>Slurm 强杀引发节点故障</strong>：超限强杀作业有时会拖垮整台计算节点（Node Failure）。</li>
      <li><strong>耗时严重膨胀</strong>：原计划数分钟完成的单次短基准，因排队、初始化与异常重试拖成数小时。</li>
      <li><strong>作业无限期挂起（Hang）</strong>：集合通信失配或网络抖动导致多卡死锁，白白空转占卡。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>必须补齐的底层工程能力</h4>
    <ul>
      <li><strong>压缩集群重启与空转时间</strong>：自动化健康检查、超时熔断与快速故障隔离，最小化集群空闲率。</li>
      <li><strong>精读 NCCL 调试日志</strong>：通过 <code>NCCL_DEBUG=INFO/WARN</code> 定位拓扑识别错误、慢链路与死锁点。</li>
      <li><strong>掌控 CUDA 显存分配器行为</strong>：理解显存碎片、缓存池（Caching Allocator）与峰值抖动，避免临界 OOM。</li>
      <li><strong>多节点 PP 专项调优</strong>：排查跨节点 P2P 通信阻塞与调度气泡。</li>
    </ul>
  </div>
</div>

面对“理论看似简单、落地处处是坑”以及开源生产代码稀缺的现状，Hugging Face 开源了两套互补的代码库供社区直接复现与对照：

- **[Nanotron](https://github.com/huggingface/nanotron)**：生产级 5D 并行训练框架，内置本章全套基准测试脚本；
- **[Picotron](https://github.com/huggingface/picotron)**：教学导向的极简独立实现，方便单文件精读每种并行原理。

---

## <span class="step-badge">05</span> 突破 5D 并行的隐性假设：为什么必须深入 GPU 底层？

至此，我们完成了集群级 5D 并行的全景探索。但在收官之际，必须戳破贯穿前七章的一个**关键隐性假设**：

> 我们一直假定：**GPU 上的计算与通信可以高效重叠（Overlap），且通信执行不会拖慢并发进行的计算吞吐。**

<div markdown=1 class="intuition-box">
<p class="box-label">底层硬件真相 · SM 资源争用与同步失配</p>

1. **计算与通信争抢同一批 SM**：在调用 NCCL `send/recv` 等常见通信原语时，底层启动的通信内核（Communication Kernels）往往会直接占用 GPU 上的**流多处理器（Streaming Multiprocessors，SMs）**——这正是执行 GEMM 矩阵乘计算的核心资源。一旦通信内核抢走部分 SM，哪怕通信时间被“隐藏”在计算时间轴里，**计算本身的有效吞吐率也会暗中下降**。
2. **默认同步模式并非全局最优**：并行策略中计算与通信之间的同步屏障编排往往存在隐性空泡，例如 PyTorch 团队在 [TorchTitan 异步张量并行（Async Tensor Parallelism）博客](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487) 中展示的优化，正是通过打破常规同步粒度来进一步释放重叠收益。

</div>

<p markdown=1 class="takeaway"><strong>下一章预告（Part 8 · CUDA 模式）：</strong>要打破 SM 争用与显存带宽墙、真正把 H100 推向算力极限，仅在集群拓扑层编排 5D 并行还远远不够。下一章我们将关掉灯光、切入 <strong>CUDA 模式</strong>，直击 GPU 硬件层级（SM / Warp / 共享内存）、算子融合、FlashAttention 1–3 与 FP8 混合精度训练。</p>
