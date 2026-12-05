<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 专家并行（EP）与 MoE 路由</div>
    <p>沿专家维度分布稀疏 FFN，以 All-to-All 动态路由替代全量权重切分；核心挑战是容量因子权衡、负载均衡与跨机路由限制。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">02 · 深度轴路线：PP vs ZeRO-3</div>
    <p>二者均按整层粒度执行计算：ZeRO-3 通信权重（依赖大微批次掩盖），PP 通信激活（依赖大梯度累积摊薄气泡）；PP + ZeRO-1/2 为黄金搭档。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">03 · 子层协同：TP/SP + CP + EP</div>
    <p>TP/SP 锁定节点内高带宽互联，CP 通过 Ring Attention 击穿超长序列显存墙，EP 在稀疏 FFN 上独立扩展模型总参数容量。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 5D 全局显存与选型矩阵</div>
    <p>拆解单卡显存四项预算在 5D 并行与重计算下的精确缩减倍率，用交互式预测器实测不同并行拓扑的 OOM 边界。</p>
  </div>
</div>

## <span class="step-badge">01</span> 专家并行（EP）：MoE 架构、All-to-All 路由与容量因子

混合专家（Mixture-of-Experts，MoE）架构（代表模型：Switch Transformer、Mixtral、GPT-4、DeepSeek-V3/R1）将 Transformer 块中单一的稠密 FFN 替换为 $E$ 个彼此独立的前馈网络（专家），并通过轻量的门控路由网络（Router）为每个 token 动态选取 Top-$k$ 个专家执行前向计算。

![Switch Transformers 论文中的 MoE 层结构示意图](assets/images/ep_moe.png)

<div markdown=1 class="intuition-box">
<p class="box-label">核心原理 · 为什么 EP 比 TP 更轻量？</p>

张量并行（TP）把同一个线性层矩阵切分到多张卡，每次前向/反向都必须在隐藏维度做强同步 `AllReduce` / `ReduceScatter`。而在**专家并行（Expert Parallelism，EP）**中，每个专家 FFN 本身就是完整独立的子网络——我们只需把 $E$ 个专家均匀放置到 $N_{\text{EP}}$ 张 GPU 上（每卡存放 $E / N_{\text{EP}}$ 个完整专家），**无需切分单专家内部的矩阵乘法**，仅在进入和离开专家计算时通过 `All-to-All` 搬运 token 隐状态即可。

</div>

### 1.1 All-to-All 动态路由数据流

设单卡局部输入包含 $T_{\text{local}} = b \cdot s$ 个 token（隐状态维度 $h$），路由器为每个 token 选择 Top-$k$ 个专家。一次完整 MoE 层前向包含**两次对称的 `All-to-All` 通信**（反向传播同样对应两次 `All-to-All` 梯度回传）：

1. **门控打分（Router Gating）**：计算路由概率 $G(x) = \text{TopK}(\text{Softmax}(x W_g), k)$，确定每个 token 归属的目标专家 ID 与门控权重。
2. **All-to-All Dispatch（分发）**：每张 GPU 按目标专家所在 Rank 将 token 隐状态打包，执行跨卡 `All-to-All`，把每个 token 送往持有其目标专家的 GPU。
3. **局部专家计算（Local Expert FFN）**：每张 GPU 对收到的 token 执行本地 $E / N_{\text{EP}}$ 个专家的独立 FFN 计算（常采用 Grouped GEMM 提升张量核利用率）。
4. **All-to-All Combine（回传汇总）**：执行第二次 `All-to-All`，将专家输出传回 token 原始所在 GPU，并按门控权重加权求和恢复 `[b, s, h]` 布局。

```python
def moe_ep_forward(x, router, local_experts, ep_group, top_k=2):
    # x: [T_local, h] —— 当前 GPU 持有的局部 token 隐状态
    logits = router(x)                              # [T_local, E]
    gates, expert_ids = topk_softmax(logits, top_k) # [T_local, top_k]

    # 1) 按目标专家所在的 EP Rank 重排并打包待发送缓冲区
    send_buf, send_splits, recv_splits = pack_by_ep_rank(x, expert_ids, ep_group)

    # 2) 第一次 All-to-All：将 token 隐状态分发至对应专家所在 GPU
    dispatched = dist.all_to_all_single(send_buf, send_splits, recv_splits, group=ep_group)

    # 3) 局部计算：仅在持有相应专家的 GPU 上运行完整 FFN（无矩阵切分）
    expert_out = run_local_experts_grouped_gemm(dispatched, local_experts)

    # 4) 第二次 All-to-All：将专家输出按对称切分回传原 GPU
    combined = dist.all_to_all_single(expert_out, recv_splits, send_splits, group=ep_group)

    # 5) 按原 token 顺序解包，并使用门控权重加权累加 Top-k 输出
    return unpack_and_weighted_sum(combined, gates, expert_ids)
```

### 1.2 容量因子（Capacity Factor）与跨节点路由约束

动态路由天然面临**负载不均衡（Load Imbalance）**：如果某一批数据中大量 token 同时涌向少数热门专家，不仅会导致部分 GPU 成为木桶短板（straggler），还可能触发静态缓冲区溢出。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 专家容量（Expert Capacity）与 All-to-All 通信量</p>

设整个 EP 通信组内共 $N_{\text{EP}}$ 张 GPU，每卡处理 $T_{\text{local}}$ 个 token，总专家数为 $E$，每个 token 路由到 $k$ 个专家。

1. **理想完全均衡时，单个专家分摊的期望 token 数**：

$$\bar{T}_{\text{expert}} = \frac{N_{\text{EP}} \cdot T_{\text{local}} \cdot k}{E}$$

2. **引入容量因子 $C$（Capacity Factor，工程典型值 $1.0 \sim 1.5$）定义静态缓冲区上限**：

$$\text{Capacity}_{\text{expert}} = \left\lceil \bar{T}_{\text{expert}} \cdot C \right\rceil = \left\lceil \frac{N_{\text{EP}} \cdot T_{\text{local}} \cdot k}{E} \cdot C \right\rceil$$

- **$C$ 过小（如 $C = 1.0$）**：热门专家超出容量的 token 会被直接丢弃（**Token Dropping**，仅靠残差连接旁路通过），损害模型收敛质量。
- **$C$ 过大（如 $C \ge 2.0$）**：虽消除丢弃，但静态缓冲区产生大量无效零填充（padding），线性放大激活显存与 `All-to-All` 通信量；因此工程中配合**辅助负载均衡损失（Auxiliary Load-Balancing Loss）**或无辅损动态偏置（DeepSeek-V3 Auxiliary-Loss-Free Balancing）将 $C$ 控制在紧凑区间，或采用无丢弃的动态 Dropless Token Routing（如 MegaBlocks）。

3. **单层 EP 前向 + 反向单卡 All-to-All 通信量估算**：

每个 token（隐状态占 $2h$ 字节，BF16）被复制到 $k$ 个目标专家，其中约 $\frac{N_{\text{EP}} - 1}{N_{\text{EP}}}$ 的流量需要跨越当前卡；单层前向有 Dispatch + Combine 两次 `All-to-All`，反向再有对称两次，共 $4$ 次：

$$V_{\text{A2A, per-GPU}}^{\text{layer}} \approx 4 \cdot \frac{N_{\text{EP}} - 1}{N_{\text{EP}}} \cdot k \cdot T_{\text{local}} \cdot (2h) \text{ Bytes}$$

**DeepSeek-V3 节点受限路由（Node-Limited Routing）**：当专家数扩展至 $E = 256$ 且 EP 跨越多个物理节点时，全网 `All-to-All` 会打满跨机 IB/RoCE 带宽。DeepSeek-V3 在路由器中硬性约束每个 token **最多只发送至 $M$ 个物理节点（$M = 4$）**，把全集群散射压缩到受限节点子集，并结合 DualPipe 计算通信重叠，大幅压低跨节点通信开销。

</div>

### 1.3 EP 与 DP / TP 的组合模式

EP **不能单独用于整网并行**：因为 EP 仅切分 MoE 专家层，完全不切分输入 batch 或序列长度。如果只开 EP 而不开 DP，所有 GPU 在 Attention、LayerNorm、Embedding 等非 MoE 模块上都会对同一份数据执行 100% 冗余的重复计算。

![专家并行与数据并行结合示意图（来源：A Survey on Mixture of Experts）](assets/images/ep_schema.png)

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>EP + DP（最核心的标准组合）</h4>
    <p><strong>非 MoE 层（Attention / Norm / Router）</strong>：沿标准 DP 组运行，各卡处理互不相同的微批次数据，反向梯度在全局 DP 域内做 <code>AllReduce</code>。</p>
    <p><strong>MoE 专家层</strong>：将全局 DP 域拆分为正交的 <code>EP × EDP</code>（Expert Data Parallel）二维网格——每个专家的权重仅在 <code>EDP = DP / EP</code> 个副本间共享与同步梯度。</p>
    <p>因此许多框架直接把 EP 实现为 DP 的特化子群：输入批次天然切分，无冗余非 MoE 计算。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>EP + TP（超大单专家场景的组合）</h4>
    <p>当单个专家的中间维度 $h_{\text{ff}}$ 非常大（或配合节点内 Attention 的 TP 切分）时，可在节点内对每个专家的矩阵再叠加 TP 切分，此时并行拓扑形成正交的 <code>TP × EP × EDP</code> 三维进程组。</p>
    <p><strong>工程注意</strong>：随着细粒度 MoE（如 DeepSeek-V3 的 256 个细粒度小专家）流行，单专家权重本身很小，过度对专家叠加 TP 反而会切碎 GEMM 矩阵、降低 Tensor Core 算力利用率；因此细粒度 MoE 往往优先扩大 EP 而控制专家侧 TP 规模。</p>
  </div>
</div>

---

## <span class="step-badge">02</span> 深度轴并行对决：Pipeline Parallelism vs ZeRO-3（及 ZeRO-1/2）

完成 EP 后，我们已集齐全部 **5 维并行（DP / TP / SP-CP / PP / EP）** 与 **3 级 ZeRO（ZeRO-1 / 2 / 3）**。在设计组合方案前，首要厘清的是同样沿**模型深度轴（Depth Axis）**切分权重、且按**完整层（Full Layer）**粒度计算的两种方案：**流水线并行（PP）**与 **ZeRO-3**。

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>ZeRO-3（FSDP）：移动权重，就地算激活</h4>
    <p>每张 GPU 仅常驻每层参数的 $1/N_{\text{DP}}$；执行到第 $l$ 层前通过 <code>AllGather</code> 预取完整层权重，算完即释放，反向后用 <code>ReduceScatter</code> 回收梯度分片。</p>
    <p><strong>关键特征</strong>：通信对象是<strong>模型权重与梯度</strong>，无流水线气泡，但每轮微批次都可能需要重取权重。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>Pipeline Parallelism（PP）：常驻整层，移动激活</h4>
    <p>每张 GPU 永久保存连续 $L / N_{\text{PP}}$ 个完整层的权重；层间仅通过点对点 <code>Send/Recv</code> 传递微批次边界激活张量。</p>
    <p><strong>关键特征</strong>：通信对象是<strong>边界激活值</strong>，跨节点带宽需求极低，但引入流水线启动/排空<strong>空闲气泡（Bubble）</strong>。</p>
  </div>
</div>

| 对比维度 | **ZeRO-3** | **流水线并行（Pipeline Parallelism）** |
|---|---|---|
| 每张 GPU 常驻存储 | 仅存储每层参数的 $1/N_{\text{DP}}$ 分片 | 完整的若干连续层参数 |
| 跨卡通信传输对象 | **模型权重与梯度**（`AllGather` / `ReduceScatter`） | **层间边界激活值**（点对点 `P2P Send/Recv`） |
| 模型侵入性 | 模型无关（Model-Agnostic） | 模型无关（仅需配平首尾 Embedding / LM Head） |
| 核心工程难点 | 参数分片管理、动态预取与内存碎片控制 | 高效流水线调度（1F1B / 交错 / ZeroBubble） |
| 扩展偏好参数 | 偏好大微批次 $\text{mbs}$ 与长序列 $\text{seq\_len}$（增大算通比以掩盖权重预取） | 偏好大梯度累积步数 $\text{grad\_acc}$（稀释流水线气泡比例） |

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 为什么 ZeRO-3 偏好大 mbs/seq_len，而 PP 偏好大 grad_acc？</p>

考察单个 Transformer 层（参数量 $\Psi_{\text{layer}} \approx 12 h^2$，BF16 每参数 2 字节，单次前向计算量约 $F_{\text{layer}} \approx 2 \cdot (b \cdot s) \cdot \Psi_{\text{layer}}$ FLOPs）：

1. **ZeRO-3 的计算/通信时间比**：
   单层前向需要 `AllGather` 拉取完整层权重，通信量约 $V_{\text{ZeRO-3}} \approx 2 \Psi_{\text{layer}}$ 字节（与 $b, s$ 无关！）。因此计算与通信的时间比为：

$$\frac{T_{\text{comp}}}{T_{\text{comm}}^{\text{ZeRO-3}}} \propto \frac{2 \cdot b \cdot s \cdot \Psi_{\text{layer}} / \text{FLOPS}}{2 \Psi_{\text{layer}} / \text{BW}} = (b \cdot s) \cdot \frac{\text{BW}}{\text{FLOPS}}$$

可见 $\Psi_{\text{layer}}$ 完全消掉——**只有增大单步微批次 token 数 $b \cdot s$（即增大 $\text{mbs}$ 或 $\text{seq\_len}$）**，计算时间才能拉长并完全掩盖权重预取通信。

2. **Pipeline Parallelism 的跨卡通信量与气泡率**：
   阶段间每次仅传输单个微批次的边界激活，前向通信量仅 $V_{\text{PP}} = 2 \cdot b \cdot s \cdot h$ 字节（当 $h=8192$ 时通常远小于整层权重通信）。PP 的真正效率瓶颈在于气泡比例（以 1F1B 为例，$p = N_{\text{PP}}$，$m = \text{grad\_acc}$）：

$$\text{Bubble Ratio}_{\text{1F1B}} = \frac{p - 1}{m + p - 1}$$

可见要压低气泡率，必须使微批次数 $m = \text{grad\_acc} \gg p$。

</div>

<p markdown=1 class="takeaway"><strong>工程法则（PP 与 ZeRO 的组合边界）：</strong><br>
1. <strong>PP + ZeRO-1 / ZeRO-2（强烈推荐、天然互补）</strong>：ZeRO-1 切分优化器状态、ZeRO-2 进一步切分梯度，与 PP 切分模型层完全正交，无额外冲突（如 <strong>DeepSeek-V3</strong> 即采用 PP + ZeRO-1 组合）。<br>
2. <strong>PP + ZeRO-3（谨慎叠加）</strong>：两者同时启用往往需要极大全局批次（同时满足大 $m$ 压气泡与大 $b \cdot s$ 掩盖权重拉取）。若确需叠加，必须将 ZeRO-3 配置为<strong>在连续 $m$ 个 PP 微批次期间将权重常驻显存（pin weights）</strong>，避免每个微批次重复触发权重 <code>AllGather</code>。</p>

---

## <span class="step-badge">03</span> 子层、长序列与稀疏维度的协同：TP/SP、CP 与 EP

如果说 PP 和 ZeRO 是在“层间深度轴”发力，那么 **TP/SP、CP、EP** 则精准切入 Transformer 的**子层内部与序列维度**，三者彼此互补、可无缝叠加：

### 3.1 张量并行 + 序列并行（TP + SP）：节点内高速算力主力

TP 利用矩阵乘法的分配律（列切分 ColumnLinear + 行切分 RowLinear）将权重与矩阵乘激活沿隐藏维度 $h$ 均匀切分，SP 则顺势把残差连接、LayerNorm、Dropout 等逐元素区域的激活沿序列维度 $s$ 切分，将原本的 `AllReduce` 拆解为零额外流量的 `ReduceScatter` + `AllGather`。

![张量并行与序列并行示意图](assets/images/5d_nutshell_tp_sp.svg)

但 TP 在大规模集群上存在两条硬约束：
- **通信在关键路径上**：每次 Attention/MLP 结束后的集合通信直接阻塞后续算子，一旦跨越节点内高速 NVLink 进入低速跨机网络，通信延迟会瞬间吞噬加速比。
- **高模型侵入性**：必须精确追踪张量在“隐藏维度切分（TP 区域）”与“序列维度切分（SP 区域）”之间的转换，无法像 ZeRO/PP 那样模型无关地直接套用。

因此，**TP/SP 几乎总是严格限定在单机节点内部（如 8 卡 NVLink 域内，最大 $N_{\text{TP}} \le 8$）**。

### 3.2 上下文并行（CP）：击穿超长序列的注意力显存墙

当序列长度推向 128k+ tokens 时，即便开启全量激活重计算，单张 GPU 也装不下完整序列的注意力激活。CP 沿序列维度 $s$ 切分输入与所有层的激活：MLP、LayerNorm 等逐 token 算子直接本地独立计算，仅在 Attention 层通过 **Ring Attention（配合 Zig-Zag 因果负载均衡）**以点对点环形通信传递 Key/Value 块，并将通信完全重叠隐藏在 FlashAttention 计算背后。

![上下文并行示意图](assets/images/5d_nutshell_cp.svg)

### 3.3 专家并行（EP）：MoE 稀疏容量扩展引擎

EP 沿专家维度切分 MoE 层（取代标准稠密 MLP），通过 `All-to-All` 将 token 动态路由至各卡本地专家并汇总结果。当模型包含大规模专家（如 DeepSeek-V3 的 256 个专家）时，EP 是突破单卡专家参数显存上限的核心手段。

![专家并行示意图](assets/images/5d_nutshell_ep.svg)

### 3.4 子层并行作用范围速查对比

| 对比维度 | **张量 + 序列并行（TP + SP）** | **上下文并行（CP）** | **专家并行（EP）** |
|---|---|---|---|
| 切分对象与维度 | 沿隐藏维 / 序列维切分**权重与激活** | 沿序列维切分**激活** | 沿专家维切分**特化专家权重与激活** |
| 主要影响模块 | 贯穿整个模型（Attention / MLP / Norm / Emb） | 主要影响 **Attention 层**（其余层本地独立算） | 主要影响 **MoE 层**（Attention 等保持不变） |
| 核心通信场景 | 列/行切分线性层前后的集合通信 | 注意力层跨卡传递 Key / Value 分块 | Token 动态路由分发与结果回传 |
| 模型代码侵入性 | **高**（需针对架构精细设计切分模式） | **低**（除注意力层外基本模型无关） | **低**（除 MoE 层外基本模型无关） |
| 最佳适用场景 | 高带宽节点内互联（NVLink / NVSwitch） | 超长上下文训练（32k–128k+ tokens） | 具备大量专家的 MoE 架构模型 |

---

## <span class="step-badge">04</span> 5D 并行全景架构图与显存预测实验室

将前述所有并行维度汇聚到**单个 MoE Transformer 层**中，可以完整映射出每一处张量的切分轴（batch $b$、seq $s$、hidden $h$、layers $L$、experts $E$）以及对应的集合通信原语（`AllGather`、`ReduceScatter`、`Ring P2P`、`All-to-All`、`PP Send/Recv`）：

![单层 MoE Transformer 的 5D 并行全景架构与通信原语示意图](assets/images/5d_full.svg)

为了直观量化不同并行策略如何压低单卡显存峰值，下图对比了 **Llama 8B** 在不同序列长度以及**选择性重计算（Selective，上图）**与**全量重计算（Full，下图）**下，各策略对静态显存（参数/梯度/优化器）与动态显存（激活）的削减效果：

![8B 模型在不同序列长度及选择性/全量激活重计算下各并行策略的显存占用全景对比](assets/images/5Dparallelism_8Bmemoryusage.svg)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 5D 并行下的单卡显存总预算分解</p>

设模型包含稠密非专家参数 $\Psi_{\text{dense}}$ 与 MoE 专家参数 $\Psi_{\text{MoE}}$（对稠密模型 $\Psi_{\text{MoE}} = 0$），采用 BF16 混合精度训练（权重 2B、梯度 2B、AdamW FP32 主权重+一二阶矩共 12B，静态总系数 $2 + 2 + 12 = 16$ 字节/参数）。在 5D 并行配置 $(N_{\text{DP}}, N_{\text{TP}}, N_{\text{PP}}, N_{\text{CP}}, N_{\text{EP}})$ 及 ZeRO 阶段 $z \in \{0, 1, 2, 3\}$ 下：

1. **单卡静态显存（参数 + 梯度 + 优化器状态）**：
   先定义非专家权重经 TP/PP 切分后的单卡基础参数量 $\Psi_d' = \frac{\Psi_{\text{dense}}}{N_{\text{TP}} N_{\text{PP}}}$，以及专家权重经 EP/TP/PP 切分后的基础参数量 $\Psi_e' = \frac{\Psi_{\text{MoE}}}{N_{\text{EP}} N_{\text{TP}} N_{\text{PP}}}$（注意专家侧有效数据并行度为 $N_{\text{EDP}} = N_{\text{DP}} / N_{\text{EP}}$）：

$$M_{\text{static}} = \underbrace{\frac{2 \Psi_d'}{Z_p(z)} + \frac{2 \Psi_d'}{Z_g(z)} + \frac{12 \Psi_d'}{Z_o(z)}}_{\text{非专家静态状态（ZeRO 跨 } N_{\text{DP}} \text{ 切分）}} + \underbrace{\frac{2 \Psi_e'}{Z_p^{\text{exp}}(z)} + \frac{2 \Psi_e'}{Z_g^{\text{exp}}(z)} + \frac{12 \Psi_e'}{Z_o^{\text{exp}}(z)}}_{\text{专家静态状态（ZeRO 跨 } N_{\text{EDP}} \text{ 切分）}}$$

其中 ZeRO 分片系数随阶段逐级生效：
- **ZeRO-0**：$Z_p = Z_g = Z_o = 1$（静态显存 $16\Psi'$）
- **ZeRO-1**：$Z_o = N_{\text{DP}}$，其余为 $1$（静态显存 $(4 + 12/N_{\text{DP}})\Psi'$）
- **ZeRO-2**：$Z_o = Z_g = N_{\text{DP}}$，$Z_p = 1$（静态显存 $(2 + 14/N_{\text{DP}})\Psi'$）
- **ZeRO-3**：$Z_p = Z_g = Z_o = N_{\text{DP}}$（静态显存 $16\Psi' / N_{\text{DP}}$）

2. **单卡动态激活显存（以启用 SP 与选择性重计算为基准）**：
   每层激活量按序列维被 $N_{\text{CP}}$ 切分，配合 SP 按隐藏/序列维被 $N_{\text{TP}}$ 切分；层数按 $L / N_{\text{PP}}$ 切分，但 **1F1B 流水线首阶段需同时暂存 $N_{\text{PP}}$ 个在途微批次的激活**（与层数切分 $1/N_{\text{PP}}$ 恰好相抵！）：

$$M_{\text{act}}^{\text{stage 0}} \approx \underbrace{N_{\text{PP}}}_{\text{1F1B 在途微批数}} \cdot \underbrace{\frac{L}{N_{\text{PP}}}}_{\text{本阶段层数}} \cdot \frac{M_{\text{act, 1-layer}}(b, s, h)}{N_{\text{TP}} \cdot N_{\text{CP}}} = L \cdot \frac{M_{\text{act, 1-layer}}(b, s, h)}{N_{\text{TP}} \cdot N_{\text{CP}}}$$

这正是上图中一个极关键的反直觉现象的数学根源：**纯 PP 在 1F1B 调度下能大幅削减权重静态显存，但并不能降低 Stage 0 的峰值激活显存**——要压低激活显存，必须靠 **SP + TP、CP、重计算（Selective/Full）或减小微批次 $b$**！

</div>

### 交互实验室：原版 Nanotron 5D 显存占用预测器

使用下方直接移植自 Hugging Face 原版 `memory.js` 的显存预测器，动手验证以下 3 个关键工程结论：
1. **Llama-3 70B 装机验证**：切换至 `Llama-3 70B`，先看 `ZeRO-0 + TP=1 + PP=1` 的 OOM 爆表量，再依次开启 `TP=8`、`PP=4`、`ZeRO-1/3`，观察 80GB H100 安全红线何时达标。
2. **序列长度与 SP 威力**：将 `Seq Len` 拉到 `16384–32768`，对比勾选/取消 **序列并行 SP** 与切换 **选择性 vs 全量重计算** 对激活显存柱状图的剧烈影响。
3. **ZeRO-3 vs PP + ZeRO-1 对比**：在总卡数固定（如 64 卡：`DP=8, TP=8, PP=1, ZeRO-3` vs `DP=2/4, TP=8, PP=4, ZeRO-1`）下观察参数、优化器与激活四块显存的消长。

<div class="interactive-widget" data-widget="hf-memory-predictor"></div>

---

## <span class="step-badge">05</span> 5D 并行终极对照矩阵与选型原则

下表完整汇总了全部 5D 并行与 ZeRO-1/2/3 的**切分对象、通信原语、适配硬件域与核心利弊**，可作为日常集群架构设计速查表：

| 并行策略 | 切分维度 | 切分对象（显存收益） | 核心通信原语 | 适配硬件互联域 | 核心优势 | 主要瓶颈 / 代价 |
|---|---|---|---|---|---|---|
| **DP** | 批次（Batch） | 激活值（降低单卡 $\text{mbs}$） | 梯度 `AllReduce` | 节点内 / 跨节点（IB/RoCE） | 模型无关、实现简单、通信易与反向重叠 | 不切分静态显存；受最大有效全局 batch 限制 |
| **ZeRO-1** | DP 副本间 | **优化器状态**（削减约 75% 静态显存） | `ReduceScatter` + `AllGather`（与纯 DP 总流量等价） | 节点内 / 跨节点 | 几乎零额外通信开销，与 PP 完美互补 | 仍存完整参数与梯度副本 |
| **ZeRO-2** | DP 副本间 | **优化器状态 + 梯度** | `ReduceScatter` + `AllGather` | 节点内 / 跨节点 | 与 DP 通信量等价，进一步释放梯度显存 | 仍存完整模型参数副本 |
| **ZeRO-3** | DP 副本间 | **优化器状态 + 梯度 + 模型参数** | 层级 `AllGather`（参数）+ `ReduceScatter`（梯度） | 节点内 / 高速跨节点 | 模型无关地消除全部静态冗余；支持超大模型 | 通信量增至 1.5× DP；需大 $\text{mbs} \cdot \text{seq\_len}$ 掩盖通信 |
| **TP** | 隐藏层维度 $h$ | **线性层权重 + 矩阵乘激活** | `AllReduce`（配合 SP 为 `RS` + `AG`） | **严格节点内**（NVLink / NVSwitch） | 同时切分参数与激活，直接提升单样本算力 | 通信在计算关键路径上；高模型侵入性；跨机性能骤降 |
| **SP** | 序列维度 $s$（非矩阵区） | **LayerNorm / Dropout / 残差激活** | 复用 TP 的 `ReduceScatter` / `AllGather` | **严格节点内**（绑定 TP 组） | **零额外通信流量**消除 TP 残留激活冗余 | 必须依附 TP 使用，无法独立消除权重显存 |
| **CP** | 序列维度 $s$（全层） | **全层激活值**（重点突破 Attention 显存） | 环形 `P2P Send/Recv`（Ring Attention） | 节点内 / 跨节点（长序列算通比高） | 解决 128k+ 超长上下文 OOM；Zig-Zag 均衡负载 | 仅在长序列下算通比划算；需改造 Attention 内核 |
| **PP** | 模型层数 $L$ | **模型参数及对应静态状态** | 层间边界激活 `P2P Send/Recv` | **跨节点首选**（低带宽敏感） | 跨机通信量极小，不依赖高带宽集合通信 | 存在流水线气泡；Stage 0 峰值激活不减；首尾层难配平 |
| **EP** | 专家维度 $E$ | **MoE 专家参数与专家激活** | `All-to-All`（Dispatch + Combine） | 节点内或受限跨节点（如 $M \le 4$ 节点） | 不切分单专家 GEMM，高效扩展百亿至万亿稀疏容量 | 仅限 MoE 模型；面临路由负载均衡与跨机 All-to-All 瓶颈 |

<div markdown=1 class="intuition-box">
<p class="box-label">硬件拓扑映射心法（由内向外分配并行维度）</p>

大规模集群的通信带宽呈严格阶梯衰减：**片内 HBM（~3.35 TB/s） $\gg$ 节点内 NVLink/NVSwitch（~450–900 GB/s） $\gg$ 节点间 InfiniBand/RoCE（~50–400 GB/s）**。5D 并行的本质就是把**最频密、最难重叠的通信留在带宽最高的内层**：

1. **最内层（节点内 NVLink 域）**：优先放置 **TP + SP**（关键路径同步），若为 MoE 模型且单机放得下或跨少量节点则放置 **EP**。
2. **中间层（跨少量节点 / 机架内）**：按模型规模与序列长度放置 **PP**（带宽需求极低）与 **CP**（超长序列时与计算重叠）。
3. **最外层（全集群跨节点）**：扩展 **DP + ZeRO-1/2/3** 以吃满剩余 GPU 数量并推进全局吞吐（吞吐受限时优先 ZeRO-1/2 + PP，显存不足或不想引入 PP 气泡时切换 ZeRO-3）。

</div>

<p markdown=1 class="takeaway"><strong>工程法则：</strong>没有单一维度的并行“银弹”。理解 5D 并行的静态/激活显存缩减机理与硬件带宽层级后，下一步需要一套可落地的定量配置工作流——这正是下一章<strong>《Part 7：寻找最优训练配置》</strong>基于数千次真实集群基准实验将要给出的三步实战指南。</p>
