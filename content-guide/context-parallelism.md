<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 核心动机：破除长序列激活瓶颈</div>
    <p>TP + SP 下，TP 区域内仍需处理完整序列长度 $s$，即便开启全量重计算，层边界激活仍随 $s$ 线性膨胀。CP 将序列切分推广至整个模型，激活显存直接按 $\text{CP}$ 倍数压缩。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · Ring Attention 与 Online Softmax</div>
    <p>各卡固定持有本地 $Q$，将 $K, V$ 沿逻辑环异步接力传递，并通过 Online Softmax 精确增量融合局部输出；计算按 $(s/\text{CP})^2$ 增长、通信仅按 $s/\text{CP}$ 增长，序列越长越易隐藏通信。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · Zig-Zag 配对消除因果失衡</div>
    <p>因果掩码是下三角矩阵，顺序切分会让末尾 GPU 计算量达首卡的 $2\text{CP}-1$ 倍。将序列分为 $2\text{CP}$ 块并首尾镜像配对，可使所有 GPU 的有效计算量严格相等。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · All-Gather vs Ring P2P 权衡</div>
    <p>All-Gather 一步聚齐全部 KV、启动延迟低，但峰值显存为 $O(s)$；Ring P2P 仅需双缓冲单个分块 $O(s/\text{CP})$，在 128k+ 超长上下文下显存优势显著。</p>
  </div>
</div>

## <span class="step-badge">01</span> 为什么 TP + SP 仍扛不住超长上下文？

在 TP + SP 架构中，LayerNorm 与 Dropout 等算子已沿序列维度切分，但一旦进入 Attention 与 MLP 的 TP 区域，输入激活仍需经 All-Gather 恢复完整序列长度 $s$。当上下文窗口扩展到 64k、128k 甚至更长时，单节点显存依然会迅速告急：

- **非重计算场景**：TP 区域内的中间激活随 $s$ 线性膨胀（且未用 FlashAttention 时注意力矩阵甚至随 $s^2$ 膨胀）；
- **全量激活重计算场景**：即便付出约 $30\%$ 的额外算力开销做全量重计算，各 Transformer 层边界处仍需常驻输入激活，其显存占用依然与 $s$ 成正比（$O(b \cdot s \cdot h)$）。

下方交互式柱状图展示了 Llama-3 8B 模型在不同序列长度（1k → 128k）下，**无并行**、**`TP=2, CP=1`** 与 **`TP=2, CP=4`** 的单卡显存构成（红色虚线为 80 GB 显存上限）：

<iframe src="{{ 'assets/data/benchmarks/cp_8Bmemoryusage.html' | relative_url }}" title="Llama-3 8B 上下文并行（CP）显存占用实测" data-height="460"></iframe>

将上述实测数据整理为对照表，可以清晰看到 CP 对显存结构的精确作用：

| 并行配置 | 静态显存（权重 + 梯度 + 优化器） | 1k 激活 | 4k 激活 | 16k 激活 | 64k 激活 | 128k 激活 | 80 GB 单卡可容纳最大长度 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 无并行（1 GPU） | $89.74\text{ GB}$ | $4.25\text{ GB}$ | $17.0\text{ GB}$ | $68.0\text{ GB}$ | $272.0\text{ GB}$ | $544.0\text{ GB}$ | OOM（静态即超限） |
| `TP=2, CP=1`（2 GPUs） | $44.87\text{ GB}$ | $2.75\text{ GB}$ | $11.0\text{ GB}$ | $44.0\text{ GB}$ | $176.0\text{ GB}$ | $352.0\text{ GB}$ | $\le 4\text{k}$（16k 总计 $88.9\text{ GB}$ OOM） |
| `TP=2, CP=4`（8 GPUs） | $44.87\text{ GB}$ | $0.69\text{ GB}$ | $2.75\text{ GB}$ | $11.0\text{ GB}$ | $44.0\text{ GB}$ | $88.0\text{ GB}$ | 轻松容纳 $16\text{k}$（总计 $55.9\text{ GB}$），激活严格降 $4\times$ |

<div markdown=1 class="intuition-box">
<p class="box-label">核心原理 · 上下文并行如何作用于模型各层</p>

上下文并行（CP）把序列切分贯穿到**整个模型**（包括已经做了 TP 切分的模块），形成隐藏维度与序列维度的二维正交切分。它不切分权重矩阵，因此静态显存保持不变，而所有激活显存严格按 $1/\text{CP}$ 缩放：

| 模块类型 | 跨 token 依赖性 | 前向通信需求 | 反向通信需求 |
| :--- | :--- | :--- | :--- |
| **LayerNorm / RMSNorm / Dropout / MLP** | 无（逐 token 独立） | **零通信** | 参数梯度在 CP 组内 All-Reduce（同 DP） |
| **Attention（自注意力）** | 全局依赖（每个 $Q_i$ 需访问全部或历史 $K_j, V_j$） | **必须跨卡交换 $K, V$** | 跨卡交换 $K, V$ 及回传 $dK, dV$ 梯度 |

**CP 与 FlashAttention 的对偶关系**：两者均依托 **Online Softmax** 消除对完整 $s \times s$ 注意力矩阵的物化存储。区别在于层级不同——FlashAttention 在**单卡内**对 SRAM 与 HBM 做分块调度，而 CP 在**多卡间**沿序列维度分布式存储并流式交换 $K, V$。

</div>

---

## <span class="step-badge">02</span> Ring Attention 机制与跨块 Online Softmax 推导

若在注意力层朴素地阻塞等待所有卡聚齐 $K, V$ 再算，通信将成为纯粹瓶颈。**Ring Attention** <d-cite key="liu2023ringattentionblockwisetransformers"></d-cite> 将 $\text{CP}$ 张 GPU 组织为逻辑环：每张卡自始至终固定持有自己的本地查询块 $Q_r$，仅让键/值块 $(K, V)$ 沿环接力流转。

设共有 $\text{CP} = P$ 张 GPU，序列均匀切分为 $P$ 块，整个注意力计算共需 $P$ 个时间步。在每个时间步 $t \in \{0, 1, \dots, P-1\}$ 中，每张 GPU 依次执行三步：

1. **异步发送（非阻塞）**：将当前持有的 $(K, V)$ 分块通过 `isend` 发送给环中的下一张 GPU（最后一步 $t = P - 1$ 除外），不阻塞当前计算流；
2. **本地块计算 + Online Softmax 融合**：用本地 $Q_r$ 与当前 $(K, V)$ 计算局部注意力分数 $\mathrm{Softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V$，并在线合并到输出累加器；
3. **等待接收**：同步等待上一张 GPU 传来的新 $(K, V)$ 分块进入接收缓冲区，随后切换缓冲区指针并进入下一个时间步。

![Ring Attention 在 4 张 GPU 上的环状 KV 通信与计算流程动图](assets/images/ring-attention.gif)

为什么把整条序列拆成 $P$ 个独立分块分别计算、再增量合并，结果能与全局一次性 Softmax **数学上完全等价**？关键在于每张 GPU 为每一行查询额外维护两个标量统计量——当前全局最大值 $m$ 与归一化分母 $\ell$（或等价的对数指数和 $\mathrm{LSE} = m + \log \ell$）。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 跨序列分块的 Online Softmax 精确合并</p>

设 GPU $r$ 持有本地查询块 $Q_r \in \mathbb{R}^{L_q \times d}$（$L_q = s/\text{CP}$）。在第 $t$ 个时间步，它收到键/值分块 $(K^{(t)}, V^{(t)}) \in \mathbb{R}^{L_k \times d}$（$L_k = s/\text{CP}$）。

**第一步：计算当前分块的注意力打分与局部统计量**

$$S^{(t)} = \frac{Q_r \left(K^{(t)}\right)^\top}{\sqrt{d}} + M^{(t)} \in \mathbb{R}^{L_q \times L_k}$$

其中因果掩码矩阵 $M^{(t)}$ 对不合法的未来位置置 $-\infty$，合法位置置 $0$。对每一行独立计算局部最大值、数值稳定的局部指数权重、局部分母与局部未归一化输出：

$$\tilde{m}^{(t)} = \mathrm{rowmax}\!\left(S^{(t)}\right), \qquad \tilde{P}^{(t)} = \exp\!\left(S^{(t)} - \tilde{m}^{(t)}\right), \qquad \tilde{\ell}^{(t)} = \mathrm{rowsum}\!\left(\tilde{P}^{(t)}\right), \qquad \tilde{O}^{(t)} = \tilde{P}^{(t)} V^{(t)}$$

**第二步：将历史累计状态与当前分块对齐到统一指数基准**

设前 $t$ 步已累积出历史最大行值 $m_{\text{old}}$、历史分母 $\ell_{\text{old}}$ 以及已归一化的历史输出 $O_{\text{old}}$。根据定义，历史未归一化分子（以 $m_{\text{old}}$ 为指数基准）满足：

$$\sum_{\tau < t} \exp\!\left(S^{(\tau)} - m_{\text{old}}\right) V^{(\tau)} = \ell_{\text{old}} \cdot O_{\text{old}}$$

引入当前分块后，新的全局行最大值为：

$$m_{\text{new}} = \max\!\left(m_{\text{old}},\, \tilde{m}^{(t)}\right)$$

利用指数乘法法则 $e^{x - m_{\text{new}}} = e^{m_{\text{old}} - m_{\text{new}}} \cdot e^{x - m_{\text{old}}}$，将历史分母与当前分块分母同时缩放至新基准 $m_{\text{new}}$（注意 $m_{\text{old}} - m_{\text{new}} \le 0$ 与 $\tilde{m}^{(t)} - m_{\text{new}} \le 0$，保证指数项严格落在 $(0, 1]$，绝不上溢）：

$$\ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}} + e^{\tilde{m}^{(t)} - m_{\text{new}}} \tilde{\ell}^{(t)}$$

同理，将历史分子与当前分子缩放至同一基准 $m_{\text{new}}$ 相加，再除以新分母 $\ell_{\text{new}}$，即得更新后的精确归一化输出：

$$O_{\text{new}} = \frac{e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}}\, O_{\text{old}} + e^{\tilde{m}^{(t)} - m_{\text{new}}}\, \tilde{O}^{(t)}}{\ell_{\text{new}}}$$

**第三步：等价的 LSE（Log-Sum-Exp）紧凑形式（FlashAttention / Ring FlashAttention 标准实现）**

由于单卡 FlashAttention 内核直接返回块归一化输出 $\tilde{O}_{\text{norm}}^{(t)} = \tilde{O}^{(t)} / \tilde{\ell}^{(t)}$ 与对数分母 $\widetilde{\mathrm{LSE}}^{(t)} = \tilde{m}^{(t)} + \log \tilde{\ell}^{(t)}$，定义历史 $\mathrm{LSE}_{\text{old}} = m_{\text{old}} + \log \ell_{\text{old}}$，则 $e^{\mathrm{LSE}_{\text{old}}} = e^{m_{\text{old}}} \ell_{\text{old}}$。上下同乘 $e^{m_{\text{new}}}$ 后可化简为无显式 $m, \ell$ 拆分的形式：

$$\mathrm{LSE}_{\text{new}} = \log\!\left(e^{\mathrm{LSE}_{\text{old}}} + e^{\widetilde{\mathrm{LSE}}^{(t)}}\right) = \mathrm{LSE}_{\text{old}} + \mathrm{softplus}\!\left(\widetilde{\mathrm{LSE}}^{(t)} - \mathrm{LSE}_{\text{old}}\right)$$

$$O_{\text{new}} = \sigma\!\left(\mathrm{LSE}_{\text{old}} - \widetilde{\mathrm{LSE}}^{(t)}\right) O_{\text{old}} + \sigma\!\left(\widetilde{\mathrm{LSE}}^{(t)} - \mathrm{LSE}_{\text{old}}\right) \tilde{O}_{\text{norm}}^{(t)}$$

其中 $\sigma(x) = \frac{1}{1 + e^{-x}}$ 为 Sigmoid 函数。经过全部 $\text{CP}$ 步迭代后，归纳即得 $O_{\text{final}} = \mathrm{Softmax}(S_{\text{full}}) V_{\text{full}}$，**零近似误差**，且全过程仅需常驻 $O(L_q)$ 大小的 $\mathrm{LSE}$ 向量，无需存储 $O(L_q \cdot s)$ 的注意力矩阵。

</div>

下方伪代码展示了双缓冲（double buffering）异步环状通信与 FlashAttention Online Softmax 融合的核心工程骨架：

```python
def ring_attention_forward(q_local, k_local, v_local, cp_group, rank, cp_size):
    out, lse = None, None
    kv_cur = torch.stack([k_local, v_local], dim=0)
    kv_next = torch.empty_like(kv_cur)
    next_rank = (rank + 1) % cp_size
    prev_rank = (rank - 1) % cp_size

    for step in range(cp_size):
        # 1. 非阻塞异步发起下一轮 KV 通信（最后一步无需发送）
        reqs = []
        if step + 1 < cp_size:
            reqs = dist.batch_isend_irecv([
                dist.P2POp(dist.isend, kv_cur, next_rank, group=cp_group),
                dist.P2POp(dist.irecv, kv_next, prev_rank, group=cp_group),
            ])

        # 2. 本地调用 FlashAttention 计算当前分块，并按 LSE 权重在线融合
        k_blk, v_blk = kv_cur[0], kv_cur[1]
        if not should_skip_causal_block(rank, step, cp_size):
            blk_out, blk_lse = flash_attn_block(q_local, k_blk, v_blk, causal=is_diag_step(rank, step))
            if out is None:
                out, lse = blk_out.float(), blk_lse
            else:
                w_blk = torch.sigmoid(blk_lse - lse)
                out = out * (1.0 - w_blk) + blk_out.float() * w_blk
                lse = lse + F.softplus(blk_lse - lse)

        # 3. 等待接收完成，交换双缓冲指针进入下一轮
        for r in reqs:
            r.wait()
        kv_cur, kv_next = kv_next, kv_cur

    return out.to(q_local.dtype), lse
```

---

## <span class="step-badge">03</span> 计算通信比推导：Ring Attention 何时能完全隐藏通信？

与张量并行（TP）不同，Ring Attention 具有极佳的通信隐藏潜力——甚至在某些超长序列场景下可以跨越节点边界。其根本原因在于**注意力计算量随单卡序列分块长度呈平方增长，而 KV 通信量仅呈线性增长**。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 单步计算时间 $T_{\text{math}}$ vs 通信时间 $T_{\text{comms}}$</p>

设微批次大小为 $b$，总序列长度为 $s$，上下文并行度为 $\text{CP}$，单卡序列分块长度为 $c = \frac{s}{\text{CP}}$。模型查询头数为 $n_q$，KV 头数为 $n_{\text{kv}}$（对于 GQA/MQA 有 $n_{\text{kv}} \le n_q$），单头维度为 $d_h$，故 $h = n_q d_h$，$h_{\text{kv}} = n_{\text{kv}} d_h$。张量通信精度为 $B_{\text{dtype}}$ 字节/元素（BF16 下 $B_{\text{dtype}} = 2$）。

**1. 单步前向计算量与计算时间 $T_{\text{math}}$**

每个 Ring 时间步内，每张 GPU 需计算两次矩阵乘：
- 打分矩阵 $Q_i K_j^\top$：维度 $[b, n_q, c, d_h] \times [b, n_q, d_h, c]$，计算量为 $2 b n_q c^2 d_h = 2 b h c^2$ FLOPs；
- 加权求和 $P_{ij} V_j$：维度 $[b, n_q, c, c] \times [b, n_q, c, d_h]$，计算量为 $2 b n_q c^2 d_h = 2 b h c^2$ FLOPs。

全注意力单步总计算量为 $4 b h c^2$。在**因果注意力**下，整张下三角矩阵的有效计算量减半，均摊到每个时间步的有效计算量为：

$$F_{\text{step}}^{\text{causal}} = 2 b h c^2 = 2 b h \left(\frac{s}{\text{CP}}\right)^2$$

设单卡实际有效算力为 $C_{\text{gpu}}$（FLOP/s），则单步计算时间为：

$$T_{\text{math}} = \frac{2 b h}{C_{\text{gpu}}} \left(\frac{s}{\text{CP}}\right)^2 \propto \left(\frac{s}{\text{CP}}\right)^2$$

**2. 单步环状通信量与通信时间 $T_{\text{comms}}$**

每个时间步内，每张 GPU 仅向相邻卡发送一份 $K$ 分块和一份 $V$ 分块（全双工链路上收发同时进行），单向发送字节数为：

$$V_{\text{step}} = 2 \cdot b \cdot c \cdot n_{\text{kv}} \cdot d_h \cdot B_{\text{dtype}} = 2 b h_{\text{kv}} B_{\text{dtype}} \left(\frac{s}{\text{CP}}\right)$$

设单卡单向点对点有效带宽为 $\text{BW}_{\text{p2p}}$（Bytes/s），则单步通信时间为：

$$T_{\text{comms}} = \frac{2 b h_{\text{kv}} B_{\text{dtype}}}{\text{BW}_{\text{p2p}}} \left(\frac{s}{\text{CP}}\right) \propto \frac{s}{\text{CP}}$$

**3. 完全隐藏通信的临界条件（$T_{\text{math}} \ge T_{\text{comms}}$）**

将两式相除，$2b$ 精确消去，得到计算通信比（Compute-to-Communication Ratio）：

$$\frac{T_{\text{math}}}{T_{\text{comms}}} = \left(\frac{s}{\text{CP}}\right) \cdot \left(\frac{n_q}{n_{\text{kv}}}\right) \cdot \frac{\text{BW}_{\text{p2p}}}{B_{\text{dtype}} \cdot C_{\text{gpu}}}$$

要使通信被计算完全掩盖（$\frac{T_{\text{math}}}{T_{\text{comms}}} \ge 1$），单卡序列分块长度 $c = s/\text{CP}$ 必须满足：

$$c = \frac{s}{\text{CP}} \ge \frac{B_{\text{dtype}} \cdot C_{\text{gpu}}}{\text{BW}_{\text{p2p}}} \cdot \frac{n_{\text{kv}}}{n_q}$$

**工程量级验算（以 H100 BF16 为例：$B_{\text{dtype}} = 2\text{ B}$，$C_{\text{gpu}} \approx 600\text{ TFLOP/s}$）**：
- **节点内 NVLink**（$\text{BW}_{\text{p2p}} \approx 400\text{ GB/s}$）：
  - 标准 MHA（$n_q / n_{\text{kv}} = 1$）：要求 $c \ge \frac{2 \times 600 \times 10^{12}}{400 \times 10^9} = 3{,}000$ tokens；
  - **GQA-4**（如 Llama-3 8B，$n_q = 32, n_{\text{kv}} = 8$）：通信量再降 $4\times$，仅需 $c \ge 750$ tokens 即可完全隐藏！
- **跨节点 InfiniBand**（$\text{BW}_{\text{p2p}} \approx 45\text{ GB/s}$）：
  - **GQA-4** 下仅需 $c \ge \frac{2 \times 600 \times 10^{12}}{45 \times 10^9} \times \frac{1}{4} \approx 6{,}667$ tokens。因此在训练 $128\text{k}$ 序列且 $\text{CP}=16$（每卡 $c = 8{,}192$ tokens）时，即使跨节点做 Ring Attention，通信依然可以基本完全重叠！

</div>

---

## <span class="step-badge">04</span> 因果掩码负载失衡与 Zig-Zag 配对证明

上述推导假设各张 GPU 的因果计算量是均匀均摊的。但如果我们直接按顺序将序列切分给各张 GPU，就会遇到**严重的负载失衡**。

![因果注意力掩码矩阵下的朴素 Ring Attention 负载不均示意图](assets/images/cp_attnmask.svg)

观察上图 16 个 token 在 4 张 GPU 上的因果掩码矩阵：
- Softmax 按行计算，GPU 1 持有 token 1–4，无需等待任何其他 GPU 的 KV，第一轮就全部算完，且只需计算左上角极小的三角形区域；
- GPU 2 必须等到第二轮收到 token 1–4 才能算完 token 5–8；
- GPU 4 持有末尾 token 13–16，必须收齐全部 4 轮 KV，承担的计算量远超其他 GPU，迫使 GPU 1/2/3 在同步点长时间空转。

**解决之道：Zig-Zag Ring Attention**。不再按顺序分配连续的 1 个大块，而是把序列切成 $2\text{CP}$ 个更小的半块，并将**最轻的头部块与最重的尾部块对称配对**分配给同一张 GPU（例如 4 卡 8 块时配对为 `[0, 7]`、`[1, 6]`、`[2, 5]`、`[3, 4]`）：

![Zig-Zag Ring Attention 通过首尾配对实现因果掩码计算负载均衡示意图](assets/images/cp_zigzagmask.svg)

> **📝 补充说明：**
>
> 这里展示的是 **Zig-Zag Attention**，它与 **Striped Attention** <d-cite key="brandon2023fasterring"></d-cite>（按步长 $\text{CP}$ 逐 token 交错分配）略有不同。Zig-Zag 仅将序列切为 $2\text{CP}$ 个连续块，能更好地兼容标准分块因果 FlashAttention 内核且负载均衡更精确。二者差异详见 [GitHub 讨论](https://github.com/zhuzilin/ring-flash-attention/issues/2#issuecomment-2236746166)。

点击下方交互实验室，对比 4 张 GPU 在「朴素顺序切分」与「Zig-Zag 首尾配对」下的因果注意力计算负载分布：

<div class="interactive-widget" data-widget="hf-ring-attn"></div>

下面我们用严格代数推导证明：**Zig-Zag 首尾配对对任意序列长度 $s$ 与并行度 $P = \text{CP}$ 都能实现 100% 精确的负载均衡**。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 朴素切分失衡度 vs Zig-Zag 精确负载均衡证明</p>

设共有 $P = \text{CP}$ 张 GPU，序列共有 $s$ 个 token（编号 $t = 1, 2, \dots, s$）。在因果注意力下，第 $t$ 个查询 token 需与前 $t$ 个键（$1, \dots, t$）计算点积，即有效注意力元素数为 $t$。

**情况 A：朴素顺序切分（每卡 1 块，块长 $c = s / P$）**

GPU $r \in \{0, 1, \dots, P-1\}$ 持有 token 区间 $[rc + 1,\, (r+1)c]$，其总有效计算量为等差数列之和：

$$W_{\text{naive}}(r) = \sum_{t = rc + 1}^{(r+1)c} t = \frac{c\bigl((rc + 1) + (r+1)c\bigr)}{2} = \left(r + \frac{1}{2}\right)c^2 + \frac{c}{2}$$

当 $c \gg 1$ 时，最重卡（$r = P - 1$）与最轻卡（$r = 0$）的负载比值为：

$$\frac{W_{\text{naive}}(P - 1)}{W_{\text{naive}}(0)} \approx \frac{P - \frac{1}{2}}{\frac{1}{2}} = 2P - 1$$

以图中 $s = 16, P = 4$（$c = 4$）为例，四张卡的有效方格数分别为：
- GPU 0（token 1–4）：$1 + 2 + 3 + 4 = 10$（相对最重卡仅 $17.2\%$）
- GPU 1（token 5–8）：$5 + 6 + 7 + 8 = 26$（$44.8\%$）
- GPU 2（token 9–12）：$9 + 10 + 11 + 12 = 42$（$72.4\%$）
- GPU 3（token 13–16）：$13 + 14 + 15 + 16 = 58$（$100\%$）

集群整体算力利用率上限（平均负载 / 最大负载）仅为：

$$\eta_{\text{naive}} = \frac{\frac{1}{P}\sum_{r=0}^{P-1} W_{\text{naive}}(r)}{W_{\text{naive}}(P-1)} \approx \frac{P/2}{P - 1/2} = \frac{P}{2P - 1} \xrightarrow{P \to \infty} 50\%$$

即并行度越大，越接近一半的 GPU 算力在等待同步中被白白浪费！

**情况 B：Zig-Zag 对称配对（共 $2P$ 块，半块长 $c' = \frac{s}{2P}$）**

将序列划分为 $2P$ 个连续半块 $k \in \{0, 1, \dots, 2P - 1\}$。第 $k$ 块包含 token $[kc' + 1,\, (k+1)c']$，其精确计算量为：

$$w(k) = \sum_{t = kc' + 1}^{(k+1)c'} t = \left(k + \frac{1}{2}\right)(c')^2 + \frac{c'}{2}$$

将互补块对 $\{r,\, 2P - 1 - r\}$ 分配给 GPU $r$（$r = 0, 1, \dots, P - 1$），则 GPU $r$ 的总有效计算量为：

$$W_{\text{zigzag}}(r) = w(r) + w(2P - 1 - r) = \left[\left(r + \frac{1}{2}\right) + \left(2P - 1 - r + \frac{1}{2}\right)\right](c')^2 + c' = 2P(c')^2 + c'$$

变量 $r$ **恒等消去**！代入 $c' = \frac{s}{2P}$，得到与设备编号 $r$ 完全无关的常数：

$$W_{\text{zigzag}}(r) = \frac{s^2}{2P} + \frac{s}{2P} = \frac{s(s + 1)}{2P}, \qquad \forall\, r \in \{0, 1, \dots, P - 1\}$$

代回 $s = 16, P = 4$（$c' = 2$）验算：
- GPU 0（`[0, 7]` $\to$ token `{1,2,15,16}`）：$1 + 2 + 15 + 16 = 34$
- GPU 1（`[1, 6]` $\to$ token `{3,4,13,14}`）：$3 + 4 + 13 + 14 = 34$
- GPU 2（`[2, 5]` $\to$ token `{5,6,11,12}`）：$5 + 6 + 11 + 12 = 34$
- GPU 3（`[3, 4]` $\to$ token `{7,8,9,10}`）：$7 + 8 + 9 + 10 = 34$

所有 GPU 计算量**严格 100% 相等**（$\eta_{\text{zigzag}} = 100\%$），同时每个节点都需要与其他所有节点交换 KV，使环状通信步调也完全对齐。

</div>

---

## <span class="step-badge">05</span> 通信重叠实现对比：All-Gather vs Ring P2P

在实际分布式框架（如 Megatron-LM、Nanotron、Ring FlashAttention）中，上下文并行的 KV 交换与计算重叠主要有两种工程实现路线：

![基于 All-Gather 的上下文并行计算与通信重叠时间线](assets/images/cp_overlap_allgather.svg)

![基于 All-to-All（Ring P2P）的上下文并行计算与通信重叠时间线](assets/images/cp_overlap_all2all.svg)

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>方案 1：All-Gather 实现（类 ZeRO-3 预取）</h4>
    <ul>
      <li><strong>通信模式</strong>：所有 GPU 通过一次集合通信同时汇聚完整序列的 $K, V$；</li>
      <li><strong>显存开销</strong>：较高，每张卡在注意力期间必须一次性缓存完整长度 $s$ 的 $K, V$ 张量；</li>
      <li><strong>延迟特性</strong>：单步完成通信，内核启动与握手开销极低，可直接复用标准 FlashAttention，并可跨层预取下一层的 $K, V$。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>方案 2：All-to-All / Ring P2P 实现</h4>
    <ul>
      <li><strong>通信模式</strong>：各 GPU 沿环形拓扑逐块异步传递 $K, V$，每次只收发一个分块；</li>
      <li><strong>显存开销</strong>：极低，每张卡仅需为接收缓冲区多开辟 $1$ 个额外分块（$s/\text{CP}$）的临时显存；</li>
      <li><strong>延迟特性</strong>：通信被切分为 $\text{CP}-1$ 步并与计算重叠，但多步点对点通信会引入额外的基础延迟（base latency）与调度复杂度。</li>
    </ul>
  </div>
</div>

| 对比维度 | All-Gather 实现 | All-to-All（Ring P2P）实现 |
| :--- | :--- | :--- |
| **核心通信原语** | `all_gather`（一次聚齐） | 环状异步 `isend` / `irecv`（$\text{CP}-1$ 步接力） |
| **临时 KV 峰值显存** | $O(b \cdot s \cdot h_{\text{kv}})$（完整序列） | $O\!\left(b \cdot \frac{s}{\text{CP}} \cdot h_{\text{kv}}\right)$（仅双缓冲 1 块） |
| **基础通信延迟** | 低（单次集合调用） | 较高（$\text{CP}-1$ 次同步与内核启动） |
| **注意力内核形态** | 聚齐后直接调用标准因果 FlashAttention | 每步需结合 Zig-Zag 掩码跳过无效半块并做 Online Softmax 融合 |
| **典型适用场景** | 中长序列（16k–64k）、高比例 GQA（KV 极小）、显存余量尚可 | 超长上下文（128k–1M+）、显存极度吃紧的大规模集群 |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>单卡或 TP+SP 仍因长序列激活 OOM 时开启上下文并行（CP），并务必搭配 <strong>Zig-Zag 切分</strong>消除因果掩码负载失衡；在 GQA 架构下，只要单卡分块长度 $s/\text{CP}$ 跨过计算通信比阈值，Ring Attention 即使跨越节点仍可高效隐藏通信。至此，我们已用 TP 切分节点内大权重、用 CP 驯服长序列激活；当模型参数量本身超出单节点显存上限（且 TP 不宜跨节点扩展）时，下一章的<strong>流水线并行（Pipeline Parallelism）</strong>将成为关键解法。</p>
