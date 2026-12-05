<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 单步循环与 Token 批次</div>
    <p>Forward → Backward → Optimizer 三阶段闭环；现代 LLM 预训练以 4M–60M tokens/步为有效批次甜点区。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">02 · 静态显存：16 B vs 20 B/param</div>
    <p>BF16 混合精度静态状态需 $2+2+4+4+4=16\text{ B/param}$（含 FP32 梯度累积为 $20\text{ B}$），7B 模型即击穿单卡 80 GB。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">03 · 激活爆炸与选择性重计算</div>
    <p>激活显存按 $O(bsh + bas^2)$ 增长；Selective 重计算丢弃注意力二次项，以 ~2.7% 算力换取 ~70% 激活显存削减。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">04 · 梯度累积与 Profiler 观测</div>
    <p>借 $B_{\text{global}} = \text{mbs} \times \text{grad\_acc} \times \text{dp}$ 解耦显存与批次大小，用 PyTorch Profiler 透视 CUDA Stream 瓶颈。</p>
  </div>
</div>

## <span class="step-badge">01</span> 单卡训练闭环与 Batch Size 权衡

在单张 GPU 上，一个标准训练步（Training Step）由严格串行的三阶段构成：**前向传播（Forward）**计算输出并缓存中间激活 → **反向传播（Backward）**逐层回传并求参数梯度 → **优化器步（Optimizer Step）**利用梯度与优化器状态更新权重。

![单卡单步训练流程示意图：上方与底部的方框代表连续网络层，粉色方框代表反向传播阶段生成的各层梯度](assets/images/first_steps_simple_training.svg)

在 LLM 预训练中，为消除不同序列长度（$s$）的统计口径差异，社区统一使用 **Token 批次大小（$B_{\text{tok}}$ / $bst$）**衡量每步更新覆盖的语料量：

$$
B_{\text{tok}} = B_{\text{global}} \times s \quad (\text{单卡无累积时 } bst = bs \times seq)
$$

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>Batch Size 过小</h4>
    <ul>
      <li><strong>收敛特征</strong>：训练初期梯度噪声有助快速逃离鞍点，但后期高方差梯度会阻碍模型收敛至最优损失。</li>
      <li><strong>系统开销</strong>：遍历等量语料需要更多次 Optimizer Step，优化器更新与通信开销占比上升，吞吐下降。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>Batch Size 过大</h4>
    <ul>
      <li><strong>收敛特征</strong>：梯度估计极精确，但超过临界批次（Critical Batch Size）后每个 token 的边际收敛收益递减，浪费算力<d-cite key="mccandlish2018largebatchtraining" />。</li>
      <li><strong>实践范式</strong>：主流区间为 <strong>4M–60M tokens/步</strong>（Llama 1 ~4M / 1.4T；DeepSeek-V3/R1 前 469B tokens 从 3,072 序列渐增至 15,360 序列，约 60M tokens<d-cite key="deepseekai2024deepseekv3technicalreport" />）。</li>
    </ul>
  </div>
</div>

<p markdown=1 class="takeaway"><strong>工程法则：</strong>最优批次附近存在较宽的平坦区，最终收敛性能对批次微调并不敏感；但要将单步吞吐推向 4M–60M tokens，第一道硬约束永远是 <strong>GPU 显存容量（OOM）</strong>。</p>

## <span class="step-badge">02</span> 显存时间线与静态显存（16 B/param 推导）

GPU 显存中的训练对象分为四大类：**模型权重（Weights）**、**模型梯度（Gradients）**、**优化器状态（Optimizer States）**和**前向激活（Activations）**（此外还有约 1–2 GB 的常驻 CUDA Kernels 上下文及少量缓冲区/显存碎片，可通过 `import torch; torch.ones((1, 1)).to("cuda")` + `nvidia-smi` 验证，分析中视为小常数项）。

### 动态显存时间线（PyTorch Profiler 实测）

<iframe src="{{ 'assets/data/benchmarks/memory-profile.html' | relative_url }}" title="单卡训练显存时间线剖析" data-height="540"></iframe>

<div markdown=1 class="intuition-box">
<p class="box-label">核心原理 · 为什么经常“第一步跑通，第二步 OOM”？</p>

1. **单步内起伏**：Forward 阶段激活值快速爬升 → Backward 阶段梯度逐层生成、同时已用激活逐层释放 → Optimizer Step 需要完整梯度并更新优化器状态。
2. **首步异象**：第 1 步中 PyTorch CUDA Caching Allocator 正在向驱动申请并预分配显存块，形成一段激活平台期，以消除后续步骤的分配器寻址开销；**同时 Adam 优化器状态直到第 1 步 `optimizer.step()` 时才延迟初始化**，直接将第 2 步及以后的显存基线整体抬高 $8N$ 字节——这就是“首步不炸、次步 OOM”的根因。
</div>

### 静态显存逐项推导（参数量 + 混合精度字节账本）

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 标准 Transformer 参数量 $N$ 与 BF16 混合精度 16 B/param</p>

**Step 1：标准 Transformer 参数量拆解**（不含固定位置编码，假设词表大小 $v$、隐藏维度 $h$、层数 $L$、FFN 宽度 $4h$、共享输入/输出 Embedding）：

- **词嵌入层**：$h \cdot v$
- **单个 Transformer 层**：
  - Self-Attention（$W_Q, W_K, W_V, W_O$ 及偏置）：$4h^2 + 4h$
  - FFN（$h \to 4h \to h$ 及偏置）：$(4h^2 + 4h) + (4h^2 + h) = 8h^2 + 5h$
  - 两个 LayerNorm（$\gamma, \beta$）：$2 \times 2h = 4h$
  - 单层合计：$12h^2 + 13h$
- **输出前最终 LayerNorm**：$2h$

汇总得总参数量（当 $h$ 增大时，$12Lh^2$ 平方项占绝对主导）：

$$
N = h \cdot v + L \cdot (12h^2 + 13h) + 2h
$$

**Step 2：FP32 vs BF16 混合精度静态显存逐字节拆解（AdamW 优化器）**<d-cite key="micikevicius2018mixedprecisiontraining" />

为防止极小梯度更新在低精度下被截断下溢（underflow），混合精度训练在 BF16 下执行前向/反向矩阵乘，但在 FP32 下维护主权重（Master Weights）与 Adam 一阶/二阶矩：

1. **纯 FP32 训练**：
   $$m_{\text{FP32}} = \underbrace{4N}_{\text{FP32 权重}} + \underbrace{4N}_{\text{FP32 梯度}} + \underbrace{4N}_{\text{Adam 动量 }m} + \underbrace{4N}_{\text{Adam 方差 }v} = 16N\text{ bytes}$$
2. **标准 BF16 混合精度（无额外 FP32 梯度副本）**：
   $$m_{\text{BF16}} = \underbrace{2N}_{\text{BF16 权重}} + \underbrace{2N}_{\text{BF16 梯度}} + \underbrace{4N}_{\text{FP32 主权重}} + \underbrace{4N}_{\text{Adam 动量 }m} + \underbrace{4N}_{\text{Adam 方差 }v} = (2+2+4+4+4)N = 16N\text{ bytes}$$
3. **BF16 混合精度 + FP32 梯度累积缓冲**（如 Nanotron 为避免 BF16 累加小梯度精度损失，额外维护一份 $4N$ 的 FP32 梯度缓冲）：
   $$m_{\text{BF16+FP32grad}} = (2 + 2 + 4 + 4 + 4 + 4)N = 20N\text{ bytes}$$

</div>

下表给出不同参数量级模型的静态显存下限（尚未计入任何激活值）：

| **模型参数量 $N$** | **FP32 或 BF16（16 B/param，无 FP32 梯度累积）** | **BF16（20 B/param，含 FP32 梯度累积）** | **能否放进单张 H100 (80 GB)？** |
|---|---|---|---|
| **1B** | 16 GB | 20 GB | 可以（剩余空间用于激活） |
| **7B** | 112 GB | 140 GB | **否（仅静态状态即 OOM）** |
| **70B** | 1,120 GB | 1,400 GB | **否（需至少 14–18 卡静态容积）** |
| **405B** | 6,480 GB | 8,100 GB | **否（需跨多节点 5D 并行）** |

<div markdown=1 class="intuition-box">
<p class="box-label">核心原理 · 混合精度并不省静态显存，那为何必用？</p>

BF16 混合精度的静态总字节（16 B 或 20 B）并不低于纯 FP32（16 B），它的真实收益来自两点：
1. **Tensor Core 算力翻倍+**：BF16/FP16 在现代 GPU Tensor Core 上吞吐远高于 FP32；
2. **激活显存直接减半**：前向传播中所有中间隐藏状态均以 2 字节（BF16）存储，而非 4 字节（FP32）。（进一步采用 FP8 可继续压缩，但数值稳定性更具挑战，详见[混合精度与 FP8 训练](../gpu-deep-dive/)。）
</div>

使用下方基于原版 Nanotron `memory.js` 公式汉化的交互式预测器，实时调整模型规模、微批次、序列长度、重计算与并行维度，观察四类显存构成的变化：

<div class="interactive-widget" data-widget="hf-memory-predictor"></div>

## <span class="step-badge">03</span> 激活显存爆炸：$O(bsh + bas^2)$ 逐算子推导

权重、梯度和优化器状态只取决于参数量 $N$，属于**静态显存**；而反向传播所需的**激活值（Activations）**直接与输入批次 $b$（$bs$）和序列长度 $s$（$seq$）绑定，属于**动态显存**。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 单层与 $L$ 层 Transformer 激活显存（BF16 混合精度）</p>

依据 Korthikanti 等人的经典核算<d-cite key="korthikanti2022recomputation" />，在 BF16 混合精度下（浮点张量 2 bytes/元素，Dropout 掩码 `uint8` 1 byte/元素），设序列长度 $s$、微批次 $b$、隐藏维 $h$、注意力头数 $a$（$n_{\text{heads}}$）、FFN 隐藏维 $4h$（GeLU 激活）：

**1. Self-Attention 模块**
- QKV 线性投影输入 $X$：$(s, b, h) \times 2\text{ B} = 2bsh$
- 用于 $QK^T$ 反向的 $Q, K$：$2 \times (s, b, h) \times 2\text{ B} = 4bsh$
- 用于 Softmax 反向的注意力分数矩阵 $QK^T$：$(b, a, s, s) \times 2\text{ B} = 2bas^2$
- 用于 Dropout 与 $PV$ 反向的 Softmax 概率矩阵 $P$：$(b, a, s, s) \times 2\text{ B} = 2bas^2$
- Attention Dropout 掩码：$(b, a, s, s) \times 1\text{ B} = bas^2$
- 用于 $PV$ 反向的 $V$：$(s, b, h) \times 2\text{ B} = 2bsh$
- 输出投影 $W_O$ 的输入：$(s, b, h) \times 2\text{ B} = 2bsh$
- Attention 输出残差前的 Dropout 掩码：$(s, b, h) \times 1\text{ B} = bsh$
- **Attention 小计**：$(2+4+2+2+1)bsh + (2+2+1)bas^2 = \mathbf{11bsh + 5bas^2}$

**2. MLP / FFN 模块（$h \to 4h \to h$）**
- 第一层线性输入：$(s, b, h) \times 2\text{ B} = 2bsh$
- GeLU 激活输入：$(s, b, 4h) \times 2\text{ B} = 8bsh$
- 第二层线性输入：$(s, b, 4h) \times 2\text{ B} = 8bsh$
- FFN 输出 Dropout 掩码：$(s, b, h) \times 1\text{ B} = bsh$
- **MLP 小计**：$(2+8+8+1)bsh = \mathbf{19bsh}$

**3. 两个 LayerNorm 层**（Pre-Attn LN 与 Pre-MLP LN）
- 每个 LN 保存输入 $(s, b, h) \times 2\text{ B} = 2bsh$，共 $\mathbf{4bsh}$

**4. 汇总 $L$ 层总激活显存**：

$$
\begin{aligned}
m_{\text{act}} &= L \cdot \bigl((11 + 19 + 4)bsh + 5bas^2\bigr) \\
               &= L \cdot \bigl(34bsh + 5bas^2\bigr) \\
               &= L \cdot s \cdot b \cdot h \cdot \left(34 + \frac{5 \cdot a \cdot s}{h}\right) = O(bsh + bas^2)
\end{aligned}
$$

</div>

观察上式的两个缩放维度：激活显存对微批次 $b$ 呈**线性增长**，对序列长度 $s$ 呈**二次方增长**（来自注意力矩阵项 $5Lbas^2$）。下图展示了 Llama 系列模型在 `bs=1` 下不同序列长度的激活显存占比：

<iframe src="{{ 'assets/data/benchmarks/memusage_activations.html' | relative_url }}" title="不同序列长度下的激活显存占比" data-height="460"></iframe>

<p markdown=1 class="takeaway"><strong>工程法则：</strong>短序列下激活显存几乎可以忽略；但当序列跨过 <strong>2K–4K tokens</strong> 门槛，或微批次增大时，$O(bsh + bas^2)$ 迅速超越权重与优化器成为绝对主角——且模型参数量越小，激活占比越极端。</p>

## <span class="step-badge">04</span> 激活重计算：Selective vs Full 算存权衡

**激活重计算（Activation Recomputation / Gradient Checkpointing）**的核心机制是：前向传播只保留少数检查点（checkpoints）张量，丢弃其余中间激活；反向传播推进到该子模块时，从最近检查点出发**重跑局部前向计算**恢复激活，以少量额外 FLOPs 换取显存峰值暴跌。

![激活重计算示意图：仅在关键检查点保留激活，反向传播时按需从检查点重算中间隐藏状态](assets/images/activation_recomputation.svg)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · Full vs Selective 重计算的显存收益与 FLOPs 代价</p>

设单步无重计算时，标准 Transformer 前向计算量约为 $2N$ FLOPs/token（每层矩阵乘约 $24bsh^2 + 4bs^2h$），反向计算量约为 $4N$ FLOPs/token（激活梯度 $2N$ + 权重梯度 $2N$），总计 $6N$ FLOPs/token：

**1. 全量重计算（Full Recomputation）**
- **策略**：仅在每两层 Transformer 交界处保存 1 份层输入张量 $(s, b, h)$。
- **激活显存**：从 $L \cdot bsh\left(34 + \frac{5as}{h}\right)$ 锐减至仅存每层入口（加当前活跃反传层的瞬时缓存）：
  $$m_{\text{act}}^{\text{full}} = 2Lbsh \quad (\text{几乎抹平绝大部分激活})$$
- **FLOPs 代价**：反向阶段需为每层重做 1 次完整前向，总计算量由 $6N$ 升至 $2N + 2N + 4N = 8N$：
  $$\Delta\text{FLOPs}_{\text{full}} = \frac{8N - 6N}{6N} = +33.3\% \quad (\text{实测端到端耗时增加 } 30\%\text{--}40\%)$$

**2. 选择性重计算（Selective Recomputation）**<d-cite key="korthikanti2022recomputation" />
- **策略**：保留计算密集、显存占比相对低的线性层与 FFN 激活；**只丢弃显存膨胀最大、但 FLOPs 极低的 Self-Attention 核心中间激活**（$QK^T$、Softmax、Attention Dropout、$PV$）。
- **激活显存**：彻底消去二次项 $5Lbas^2$ 及部分注意力线性项，将单层系数从 $34 + \frac{5as}{h}$ 压至线性级，在 GPT-3 175B 上**直接削减 70% 激活显存**。
- **FLOPs 代价**：每层只需重算 $QK^T$（$2bs^2h$）与 $PV$（$2bs^2h$）共 $4bs^2h$ FLOPs，占单层前向+反向总矩阵乘 $3(24bsh^2 + 4bs^2h)$ 的比例为：
  $$\frac{4bs^2h}{72bsh^2 + 12bs^2h} = \frac{s}{18h + 3s}$$
  当 $h$ 较大时（如 GPT-3 175B，$h=12288, s=2048$），纯矩阵乘增量仅约 $0.9\%$，计入 Softmax/Dropout 等访存算子后，端到端额外计算开销仅 **2.7%**。

</div>

<iframe src="{{ 'assets/data/benchmarks/memory-recomputation.html' | relative_url }}" title="无重计算 vs 选择性 vs 全量激活重计算显存对比" data-height="480"></iframe>

- **与 FlashAttention 的天然合一**：现代框架普遍采用 FlashAttention（详见[GPU 底层与 FlashAttention](../gpu-deep-dive/)），它在前向不将 $QK^T$ 与 $P$ 写入 HBM，反向直接在片上 SRAM 按块重算，因此启用 FlashAttention 就已内置了最核心的选择性重计算。在 GPU 上由于 HBM 访存远慢于算力，减少大激活读写甚至常使**总执行速度更快**。
- **架构级演进**：DeepSeek-V3 等模型通过**多头潜在注意力（MLA）**进一步压缩注意力潜在状态维度，与选择性重计算协同压低激活显存。

### 衡量算力效率：HFU vs MFU

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>HFU（Hardware FLOPS Utilization）</h4>
    <p>将<strong>激活重计算</strong>也计入分子（即 GPU 实际执行的硬件总运算量）：</p>
    $$\text{HFU} = \frac{\text{Forward + Backward + Recomputation FLOPs}}{\text{Step Time} \times \text{Peak GPU FLOPS}}$$
    <p>反映硬件算力单元的忙碌程度，但会“虚高”奖励做了大量重计算的低效方案。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>MFU（Model FLOPS Utilization）</h4>
    <p>分子<strong>只计入模型前向 + 反向所必需的理论 FLOPs</strong>（不计重计算）：</p>
    $$\text{MFU} = \frac{\text{Required (Forward + Backward) FLOPs}}{\text{Step Time} \times \text{Peak GPU FLOPS}}$$
    <p>与端到端训练时间严格对齐：若大显存硬件能跳过重计算跑得更快，MFU 更高，因此是跨硬件/跨方案对比的黄金指标。</p>
  </div>
</div>

## <span class="step-badge">05</span> 梯度累积与全局批次公式

即便启用激活重计算，激活显存依然与单次前向的批次大小呈线性关系。要在恒定显存下达到 4M–60M tokens 的目标全局批次，必须引入**梯度累积（Gradient Accumulation）**：把一个大 batch 切分成 `grad_acc` 个微批次（micro-batch, `mbs`），依次前向/反向并将梯度累加至常驻缓冲区，最后取均值执行一次 `optimizer.step()`。

![梯度累积流程示意图：多个微批次依次前向/反向并将梯度累加到梯度缓冲中，全部完成后执行一次参数更新](assets/images/gradaccumulation_diag.png)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 全局批次大小 $B_{\text{global}}$ 与梯度平均等价性</p>

1. **统一全局批次公式**（涵盖单卡 $\text{dp}=1$ 与后续多卡数据并行 $\text{dp}>1$）：
   $$B_{\text{global}} = \text{mbs} \times \text{grad\_acc} \times \text{dp}$$
   单卡场景下 $\text{dp} = 1$，退化为 $bs = gbs = \text{mbs} \times \text{grad\_acc}$；对应的全局 Token 批次大小为：
   $$B_{\text{tok}} = B_{\text{global}} \times s = \text{mbs} \times \text{grad\_acc} \times \text{dp} \times s$$
2. **数学严格等价性**（假设损失函数按样本线性平均，且不含跨样本统计量如 BatchNorm）：
   $$\nabla_\theta \mathcal{L}(B_{\text{global}}) = \frac{1}{K}\sum_{k=1}^{K} \nabla_\theta \mathcal{L}(\mathcal{B}_k), \qquad K = \text{grad\_acc}$$
   实际实现中对每个微批次反向得到的梯度除以 $K$（或累积后统一除以 $K$），即可保证参数更新量与 `grad_acc` 大小无关。
3. **显存与时间权衡**：
   - **激活显存**：同一时刻只需保存 **1 个 `mbs`** 的激活，峰值激活显存缩减为原来的 $\frac{1}{\text{grad\_acc}}$。
   - **峰值细节**：由于梯度累积缓冲区需在整个训练步内常驻显存（无法像单微批次那样在反向释放激活后再释放梯度），其常驻梯度缓冲略高于无累积场景。
   - **时间瓶颈**：`grad_acc` 个微批次**严格串行**执行，单步耗时线性放大 $K$ 倍——而这些微批次的前向/反向彼此完全独立，**将它们分发到多张 GPU 并行计算，就是下一章的[数据并行（Data Parallelism）](../data-parallelism/)**。

</div>

## <span class="step-badge">06</span> PyTorch Profiler 实战：透视计算与通信

进入多卡集群前，必须掌握分布式训练最核心的诊断仪器——PyTorch 原生 Profiler（详见[附录 A1：分布式训练性能剖析](../appendix/)）。以下标准模板可同时采集 CPU 与 CUDA 轨迹，并跳过冷启动步骤（`wait=1, warmup=1, active=3`）：

```python
with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=3),
    on_trace_ready=torch.profiler.tensorboard_trace_handler('./log/profile'),
    with_stack=True
) as prof:
    for step in range(steps):
        train_step()
        prof.step()
```

生成的 Trace 可在 TensorBoard 或 Chrome Trace Viewer（`chrome://tracing` / Perfetto）中展开，直接观测 CPU 异步算子发射、多条 CUDA Stream 并发执行以及显存分配事件：

![PyTorch Profiler 轨迹剖析示例：展示 CPU 线程异步向 GPU 发射算子核，以及计算核与通信算子在不同 CUDA 流上的并行重叠](assets/images/profile_trace_annotated.png)

<div markdown=1 class="intuition-box">
<p class="box-label">工程诊断清单 · Profiler 必查四类瓶颈</p>

1. **未重叠的计算与通信**：梯度 AllReduce 等通信算子排在 Backward 计算之后串行执行，未能压进独立 CUDA Stream 隐藏；
2. **数据加载气泡（Idle GPU）**：GPU 时间线出现大段空白，等待 Host→Device 数据拷贝或 DataLoader 阻塞；
3. **隐式 CUDA 同步与 Host-Device 搬运**：`.item()`、`print(loss)` 等调用触发 `cudaStreamSynchronize`，强行打断 CPU 异步流水；
4. **CPU 发射瓶颈（Kernel Launch Overhead）**：极碎的小算子导致 CPU 侧发射速度赶不上 GPU 执行速度，出现算子间微气泡（后续将通过算子融合与 CUDA Graph 解决）。
</div>

<p markdown=1 class="takeaway"><strong>工程法则：</strong>单卡优化的上限是把 1 张 GPU 的显存（重计算 + 梯度累积）与计算（BF16 + FlashAttention）压榨到极致；当 7B 以上模型连静态显存都塞不进单卡，或 `grad_acc` 串行耗时无法接受时，就必须迈向下一章的<strong>数据并行与 ZeRO 分片</strong>。</p>
