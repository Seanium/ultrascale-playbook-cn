<div class="guide-hero-grid">
  <div markdown=1 class="guide-card accent-blue">
    <div class="guide-card-title">01 · 列行切分（Megatron TP）</div>
    <p>沿隐藏维将 MLP 与 MHA 拆为「先列并行、后行并行」，消除层间通信，每子层仅需 1 次前向 AllReduce。</p>
  </div>
  <div markdown=1 class="guide-card accent-green">
    <div class="guide-card-title">02 · 序列并行（SP）</div>
    <p>将 LayerNorm / Dropout 沿序列维 $s$ 切分，消除残余 $(b, s, h)$ 全量激活拷贝，峰值激活显存严格降至 $1/\text{TP}$。</p>
  </div>
  <div markdown=1 class="guide-card accent-amber">
    <div class="guide-card-title">03 · 零额外通信字节</div>
    <p>将 AllReduce 拆为 ReduceScatter + AllGather：每层通信次数翻倍（2→4），但单卡总通信字节数严格相等。</p>
  </div>
  <div markdown=1 class="guide-card accent-red">
    <div class="guide-card-title">04 · 节点内硬边界（$\text{TP}\le 8$）</div>
    <p>TP 集合通信位于前向关键路径、难以完全重叠；跨出 NVLink 节点进入 EFA/IB 后单卡吞吐断崖下跌。</p>
  </div>
</div>

## <span class="step-badge">01</span> 矩阵分块代数：列并行与行并行的前反向推导

<div markdown=1 class="intuition-box">
<p class="box-label">核心原理 · 为什么需要张量并行（TP）？</p>
ZeRO-1/2/3 解决了静态显存（权重、梯度、优化器状态）的跨卡分片，但每张 GPU 仍独立保存完整的动态**激活值（activations）**，且 ZeRO-3 计算前必须 AllGather 恢复完整权重。**张量并行（TP）**直接利用矩阵乘法分块线性性，在**不预先聚合完整权重**的前提下同时切分参数、梯度、优化器状态与中间激活。
</div>

对于神经网络线性层 $Y = X W$（其中 $X \in \mathbb{R}^{(b\cdot s) \times h_{\text{in}}}$，$W \in \mathbb{R}^{h_{\text{in}} \times h_{\text{out}}}$，张量并行度为 $N$），矩阵乘法的两种基本分块恒等式对应两种基本并行算子：

$$
\begin{aligned}
&\text{1. 列分块（Column-Linear）：} \quad A\cdot B = A \cdot \begin{bmatrix} B_1 & B_2 & \cdots & B_N \end{bmatrix} = \begin{bmatrix} AB_1 & AB_2 & \cdots & AB_N \end{bmatrix} \\
&\text{2. 行分块（Row-Linear）：} \quad A\cdot B = \begin{bmatrix} A_1 & A_2 & \cdots & A_N \end{bmatrix} \begin{bmatrix} B_1 \\ B_2 \\ \vdots \\ B_N \end{bmatrix} = \sum_{i=1}^N A_i B_i
\end{aligned}
$$

![神经网络线性层矩阵乘法 X × W 示意图](assets/images/tp_diagram.svg)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · Column-Linear 与 Row-Linear 的前向与反向通信推导</p>

设目标损失为 $\mathcal{L}$，令第 $i \in \{1,\dots,N\}$ 张 GPU 持有局部权重分片 $W_i$。

**情况 A：列并行（Column-Linear）**

1. **权重切分**：按输出列维度切分 $W = [W_1 \mid W_2 \mid \dots \mid W_N]$，每卡持有 $W_i \in \mathbb{R}^{h_{\text{in}} \times (h_{\text{out}}/N)}$。
2. **前向传播**：每卡拥有完整输入 $X$（独立使用时需 **Broadcast** 同步；层内级联时已默认同步），本地计算：
   $$
   Y_i = X W_i \in \mathbb{R}^{(b\cdot s) \times (h_{\text{out}}/N)}
   $$
   若需输出完整张量 $Y = [Y_1 \mid \dots \mid Y_N]$，则执行一次 **AllGather**；若后接 Row-Linear，则可**跳过 AllGather**。
3. **反向传播**：设上游回传的局部输出梯度为 $\frac{\partial \mathcal{L}}{\partial Y_i}$，由链式法则：
   $$
   \frac{\partial \mathcal{L}}{\partial W_i} = X^\top \frac{\partial \mathcal{L}}{\partial Y_i} \quad \text{（完全本地计算，零通信）}
   $$
   $$
   \frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top = \sum_{i=1}^N \underbrace{\frac{\partial \mathcal{L}}{\partial Y_i} W_i^\top}_{\text{第 } i \text{ 张 GPU 的局部贡献}} \quad \Longrightarrow \text{必须执行一次 } \mathbf{AllReduce}\text{！}
   $$

**情况 B：行并行（Row-Linear）**

1. **输入与权重切分**：输入按列切分 $X = [X_1 \mid \dots \mid X_N]$（独立使用时需 **Scatter**，即第四种分布式通信原语；接在 Column-Linear 之后则天然满足），权重按行切分 $W = [W_1^\top \mid \dots \mid W_N^\top]^\top$，每卡持有 $W_i \in \mathbb{R}^{(h_{\text{in}}/N) \times h_{\text{out}}}$。
2. **前向传播**：各卡先算局部乘积 $Y^{(i)} = X_i W_i \in \mathbb{R}^{(b\cdot s) \times h_{\text{out}}}$，再跨卡求和：
   $$
   Y = \sum_{i=1}^N X_i W_i \quad \Longrightarrow \text{必须执行一次 } \mathbf{AllReduce}\text{！}
   $$
3. **反向传播**：上游所有 GPU 拿到完整的输出梯度 $\frac{\partial \mathcal{L}}{\partial Y}$，由链式法则：
   $$
   \frac{\partial \mathcal{L}}{\partial W_i} = X_i^\top \frac{\partial \mathcal{L}}{\partial Y}, \qquad \frac{\partial \mathcal{L}}{\partial X_i} = \frac{\partial \mathcal{L}}{\partial Y} W_i^\top \quad \text{（均完全本地计算，零通信！）}
   $$
</div>

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>列并行（Column-Linear）</h4>
    <ul>
      <li><strong>权重切分</strong>：沿 <code>out_features</code> 列切分（$h_{\text{in}} \times \frac{h_{\text{out}}}{N}$）</li>
      <li><strong>独立输入要求</strong>：完整 $X$（Broadcast）</li>
      <li><strong>独立输出通信</strong>：AllGather（级联 Row-Linear 时省略）</li>
      <li><strong>反向通信</strong>：对 $\nabla_X \mathcal{L}$ 执行 <strong>AllReduce</strong></li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>行并行（Row-Linear）</h4>
    <ul>
      <li><strong>权重切分</strong>：沿 <code>in_features</code> 行切分（$\frac{h_{\text{in}}}{N} \times h_{\text{out}}$）</li>
      <li><strong>独立输入要求</strong>：列切分 $X_i$（Scatter）</li>
      <li><strong>前向输出通信</strong>：对局部和 $X_i W_i$ 执行 <strong>AllReduce</strong></li>
      <li><strong>反向通信</strong>：$\nabla_{X_i}\mathcal{L}$ 局部独立，<strong>零通信（no-op）</strong></li>
    </ul>
  </div>
</div>

![列并行（Column-Linear）张量切分与通信示意图](assets/images/tp_diagram2.png)

![行并行（Row-Linear）张量切分与通信示意图](assets/images/tp_diagram3.png)

{% details 👉 Picotron 原版列并行（ColumnParallelLinear）与行并行（RowParallelLinear）源码实现 %}
源码出处：[huggingface/picotron — `tensor_parallel.py` (L54–L189)](https://github.com/huggingface/picotron/blob/1004ae37b87887cde597c9060fb067faa060bafe/picotron/tensor_parallel/tensor_parallel.py#L54-L189)

```python
class ColumnParallelLinear(torch.nn.Module):
    """Column Parallel Linear layer: Y = XW + b, W = [W_1, ..., W_p]"""
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        gather_output: bool = False,
        async_all_reduce: bool = False,
    ) -> None:
        super(ColumnParallelLinear, self).__init__()
        self.tp_world_size = pgm.process_group_manager.tp_world_size
        self.tp_rank = pgm.process_group_manager.tp_rank
        self.in_features = in_features
        self.out_features = out_features
        assert out_features % self.tp_world_size == 0
        self.output_size_per_partition = out_features // self.tp_world_size
        self.gather_output = gather_output
        self.async_all_reduce = async_all_reduce
        # torch.nn.functional.linear 计算 XW^T + b，故权重形状为 (out/tp, in)
        self.weight = nn.Parameter(torch.Tensor(self.output_size_per_partition, self.in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(self.output_size_per_partition))
            with torch.no_grad():
                self.bias.zero_()
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        master_weight = torch.empty(
            self.out_features, self.in_features,
            dtype=self.weight.dtype, device=self.weight.device, requires_grad=False
        )
        bound = math.sqrt(1 / master_weight.size(1))
        torch.nn.init.uniform_(master_weight, -bound, bound)
        weight_list = torch.split(master_weight, self.output_size_per_partition, dim=0)
        self.weight.data = weight_list[self.tp_rank].contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.async_all_reduce:
            output = linear_with_async_all_reduce(x, self.weight, self.bias)
        else:
            output = linear_with_all_reduce(x, self.weight, self.bias)
        if self.gather_output:
            output = GatherFromModelParallelRegion.apply(output)
        return output


class RowParallelLinear(nn.Module):
    """Linear layer with row parallelism: W 按行切分，X 按列切分，前向 AllReduce 求和"""
    def __init__(self, in_features: int, out_features: int, bias: bool):
        super(RowParallelLinear, self).__init__()
        self.tp_world_size = pgm.process_group_manager.tp_world_size
        self.tp_rank = pgm.process_group_manager.tp_rank
        self.in_features = in_features
        self.out_features = out_features
        assert in_features % self.tp_world_size == 0
        self.input_size_per_partition = in_features // self.tp_world_size
        # 权重形状为 (out, in/tp)
        self.weight = nn.Parameter(torch.Tensor(self.out_features, self.input_size_per_partition))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(self.out_features))
            with torch.no_grad():
                self.bias.zero_()
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        master_weight = torch.empty(
            self.out_features, self.in_features,
            dtype=self.weight.dtype, device=self.weight.device, requires_grad=False
        )
        bound = math.sqrt(1 / master_weight.size(1))
        torch.nn.init.uniform_(master_weight, -bound, bound)
        weight_list = torch.split(master_weight, self.input_size_per_partition, dim=1)
        self.weight.data = weight_list[self.tp_rank].contiguous()

    def forward(self, x):
        output_parallel = F.linear(x, self.weight)
        output = ReduceFromModelParallelRegion.apply(output_parallel)
        return output if self.bias is None else output + self.bias
```
{% enddetails %}

## <span class="step-badge">02</span> Megatron 经典配对：MLP 与 MHA 的列+行切分推导

Transformer 由 **MLP** 与 **MHA（多头注意力）** 两大子模块构成。两者均可无缝套用「**先 Column-Linear、后 Row-Linear**」的 Megatron 切分范式。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 为何必须「先列后行」而非「先行后列」？</p>

**1. MLP 块：$\text{MLP}(X) = \sigma(X W_1) W_2$**（其中 $\sigma$ 为 GELU / SwiGLU 等逐元素非线性激活）

- **先列后行（Megatron 方案）**：
  1. $W_1 = [W_{1,1} \mid \dots \mid W_{1,N}]$ 按列切分，$W_2 = [W_{2,1}^\top \mid \dots \mid W_{2,N}^\top]^\top$ 按行切分。
  2. 因为 $\sigma(\cdot)$ 是**逐元素运算**，满足分块可交换性：
     $$
     Z = \sigma\!\left(X [W_{1,1} \mid \dots \mid W_{1,N}]\right) = \big[\underbrace{\sigma(X W_{1,1})}_{Z_1} \;\big|\; \dots \;\big|\; \underbrace{\sigma(X W_{1,N})}_{Z_N}\big]
     $$
     每卡直接算出列切分激活 $Z_i \in \mathbb{R}^{(b\cdot s) \times (h_{\text{ff}}/N)}$，**中间零通信**！
  3. 紧接着 $Z_i$ 的分片形态恰好是 Row-Linear 所需的输入形态，各卡计算 $Z_i W_{2,i}$ 后执行 **1 次 AllReduce**：
     $$
     Y = \sum_{i=1}^N Z_i W_{2,i} = \sum_{i=1}^N \sigma(X W_{1,i}) W_{2,i}
     $$
  - **通信总量**：前向仅 **1 次 AllReduce**（开头的 Broadcast 因输入已同步可省略），反向仅在 $W_1$ 输入处 **1 次 AllReduce**。

- **反例：如果改为「先行后列」会怎样？**
  - 第一层 Row-Linear 得到局部和 $U^{(i)} = X_i W_{1,i}$。由于非线性函数**不满足可加性**：
    $$
    \sigma\!\left(\sum_{i=1}^N U^{(i)}\right) \neq \sum_{i=1}^N \sigma(U^{(i)})
    $$
    必须在激活函数**之前**强制插入一次 AllReduce，再在第二层 Column-Linear 输出处执行 AllGather——通信次数直接翻倍，彻底丧失切分衔接优势！

**2. MHA / GQA 块：沿注意力头维度天然独立切分**

- 将 $W_Q, W_K, W_V$ 沿 `num_attention_heads` 维度**列并行**切分，每张 GPU 持有 $a / N$ 个**完整注意力头**：
  $$
  Q_i = X W_{Q,i},\quad K_i = X W_{K,i},\quad V_i = X W_{V,i}
  $$
- 由于每个注意力头的 $\text{Attention}(Q_i, K_i, V_i) = \text{Softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}}\right) V_i$ 彼此完全独立，各卡本地即可完成全部注意力计算，输出 $O_i \in \mathbb{R}^{b \times s \times (h/N)}$ 天然处于列切分状态。
- 随后直接送入按行切分的输出投影矩阵 $W_{O,i}$，最后通过 **1 次 AllReduce** 汇总：
  $$
  Y_{\text{attn}} = \sum_{i=1}^N O_i W_{O,i}
  $$
</div>

![Transformer MLP 块「列并行 + 行并行」组合示意图](assets/images/tp_diagram4.png)

![完整 Transformer 层（MHA + MLP）的张量并行结构图](assets/images/tp_full_diagram.png)

<p markdown=1 class="takeaway"><strong>工程法则（GQA / MQA 的 TP 上限约束）：</strong>该方法同样适用于 <a href="https://arxiv.org/abs/1911.02150">MQA</a> 与 <a href="https://arxiv.org/abs/2305.13245">GQA</a>，但必须保证每个 TP rank 持有完整的注意力头。在 GQA 下，模型拥有 <code>num_attention_heads</code> 个 Q 头和 <code>num_kv_heads</code> 个 K/V 头（例如 Llama-3 8B 为 32 个 Q 头、8 个 KV 头）：通常应保持 $\text{TP} \le \text{num\_kv\_heads}$（即 $\text{TP} \le 8$）；若强行扩展至 $\text{TP}=16$ 甚至 32，则必须跨卡复制 K/V 头并在反向传播中额外维护同步。</p>

## <span class="step-badge">03</span> 关键路径通信暴露与 TP 扩展性实测

与 ZeRO 可将通信完全隐藏在计算流背后不同，TP 将 AllReduce 直接嵌入到了每一层前向/反向的**关键路径（critical path）**之中——必须先完成 AllReduce，后续的 LayerNorm 才能启动。

![张量并行前向传播中的计算与暴露通信时间线](assets/images/tp_overlap.svg)

- **部分重叠优化**：通过分块矩阵乘法 + 异步通信/计算，可实现部分隐藏（例如 Megatron-LM / Nanotron 将 AllGather 与 FC1 计算切块异步流水；Domino <d-cite key="wang2024domino"></d-cite> 进一步探索细粒度张量切片重叠）。
- **LayerNorm 与 Dropout 的微妙细节**：在纯 TP 中，各卡经 AllReduce 看到的激活完全一致，因此 LayerNorm 权重在反向传播后**天然同步**，无需额外梯度 AllReduce；但 Dropout 必须在各 TP rank 间**同步随机数种子**以保证 mask 一致。
- **单节点 NVLink vs 跨节点网络断崖**：实测表明，当 TP 从 8 跨入 16 / 32 时，互联带宽从节点内高速 NVLink 骤降为节点间 EFA/IB 网络，暴露通信迅速吞噬计算时间，单卡吞吐断崖下跌。

<iframe src="{{ 'assets/data/benchmarks/tp_scaling.html' | relative_url }}" title="张量并行（TP）节点内 vs 跨节点扩展效率" data-height="460"></iframe>

尽管吞吐随 TP 升高而下降（左图），但显存压力大幅释放使单次可容纳的 batch size 显著增大（右图）。在 70B 参数模型上，增大 TP 将参数、梯度、优化器状态和线性层中间激活同步分摊到各卡，使 70B 模型首次能放进单节点 8 卡内：

<iframe src="{{ 'assets/data/benchmarks/tp_memoryusage.html' | relative_url }}" title="张量并行（TP）单卡显存占用实测" data-height="460"></iframe>

## <span class="step-badge">04</span> 序列并行（SP）：零额外通信压榨残余激活显存

<div markdown=1 class="intuition-box">
<p class="box-label">核心原理 · SP 与上下文并行（CP）的术语区分</p>
纯 TP 之后，LayerNorm 与 Dropout 仍需完整隐藏维 $h$ 来求均值与方差：
$$
\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \qquad \mu = \text{mean}_h(x),\;\sigma^2 = \text{var}_h(x)
$$
因此它们无法沿 $h$ 切分，被迫在每卡保存完整 $(b, s, h)$ 激活。**序列并行（Sequence Parallelism，SP）**<d-cite key="korthikanti2022recomputation"></d-cite> 将这部分残余区域改沿**序列维 $s$** 切分为 $(b, s/\text{TP}, h)$。注意：**SP 必须与 TP 紧耦合使用**，仅切分 LayerNorm/Dropout 等非 TP 区域；而针对超长序列 Attention 瓶颈的 Ring Attention 技术，本书统一称为**上下文并行（Context Parallelism，CP）**，可独立于 TP 使用。
</div>

![纯 TP 与 TP+SP 的集合通信算子对照（前向：f = 空操作，f* = AllReduce，g = AllGather，g* = ReduceScatter；反向：f = AllReduce，f* = 空操作，g = ReduceScatter，g* = AllGather）](assets/images/tp_sp_diagram.png)

### 共轭算子对变换与零额外通信字节证明

在纯 TP 中，前向使用共轭对 $(f, f^*) = (\text{no-op}, \text{AllReduce})$，反向对调为 $(\text{AllReduce}, \text{no-op})$。
引入 SP 后，将其替换为共轭对 $(g, g^*)$：
- **前向**：$g = \text{AllGather}$（SP → TP 入口，拼回完整序列 $s$），$g^* = \text{ReduceScatter}$（TP → SP 出口，一步完成行线性归约求和 + 沿序列维 $s$ 重新切分）。
- **反向**：共轭对调为 $g = \text{ReduceScatter}$，$g^* = \text{AllGather}$。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 A · 为什么 AllReduce 拆为 ReduceScatter + AllGather 严格零额外通信字节？</p>

设单层激活张量总字节数为 $M = b \cdot s \cdot h \cdot \text{bytes}$，张量并行度为 $N = \text{TP}$。在标准 Ring 集合通信算法下，单张 GPU 的通信数据量为：
- 一次 **AllGather**（还原完整 $M$）：$\displaystyle V_{\text{AG}} = \frac{N-1}{N} M$
- 一次 **ReduceScatter**（归约并切分 $M$）：$\displaystyle V_{\text{RS}} = \frac{N-1}{N} M$
- 一次 **AllReduce**（本质即 1 次 ReduceScatter + 1 次 AllGather）：
  $$
  V_{\text{AR}} = V_{\text{RS}} + V_{\text{AG}} = \frac{2(N-1)}{N} M
  $$

现在对比**单个 Transformer 层（1 个 Attention + 1 个 MLP）**的每卡总通信字节数：

1. **原生 TP（Vanilla TP）**：
   - 前向：2 次 AllReduce $\implies 2 \times \frac{2(N-1)}{N} M = \frac{4(N-1)}{N} M$
   - 反向：2 次 AllReduce $\implies 2 \times \frac{2(N-1)}{N} M = \frac{4(N-1)}{N} M$
   - **单层总通信量**：$\displaystyle V_{\text{TP}} = \frac{8(N-1)}{N} M$

2. **TP + SP**：
   - 前向：2 次 AllGather ($g$) + 2 次 ReduceScatter ($g^*$)
     $$
     2 \times \frac{N-1}{N} M + 2 \times \frac{N-1}{N} M = \frac{4(N-1)}{N} M
     $$
   - 反向：2 次 ReduceScatter ($g$) + 2 次 AllGather ($g^*$)
     $$
     2 \times \frac{N-1}{N} M + 2 \times \frac{N-1}{N} M = \frac{4(N-1)}{N} M
     $$
   - **单层总通信量**：$\displaystyle V_{\text{TP+SP}} = \frac{8(N-1)}{N} M \equiv V_{\text{TP}}$

**结论**：TP+SP 将单层前向通信原语个数从 2 次变为 4 次，但**总通信字节数严格零增加**！在大模型大张量带宽主导区间，额外 kernel 启动延迟几乎可忽略，相当于**免费换取 SP 区域的巨额激活显存削减**。
</div>

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 B · SP 如何将 LayerNorm / Dropout / 残余激活显存精确削减至 $1/\text{TP}$？</p>

按 Megatron-LM <d-cite key="korthikanti2022recomputation"></d-cite> 与 Nanotron `memory.js` 的 BF16 混合精度显存模型（激活每元素 2 字节，Dropout 布尔掩码每元素 1 字节），观察**选择性激活重计算**下单个 Transformer 层的激活显存构成：

1. **仅用 TP 时，无法沿 $h$ 切分的复制态激活**（每卡均存完整 $(b, s, h)$）：
   - 2 个 LayerNorm 输入（Attention 前 + MLP 前）：$2 \times (2 b s h) = 4 b s h$ 字节
   - 2 个 Dropout 掩码（Attention 后 + MLP 后）：$2 \times (1 b s h) = 2 b s h$ 字节
   - 2 个 Column-Linear 输入（QKV 投影输入 + MLP FC1 输入）：$2 \times (2 b s h) = 4 b s h$ 字节
   - **未切分项小计**：$\displaystyle M_{\text{replicated}}^{\text{TP}} = 10\, b s h \text{ 字节/层}$（外加输出交叉熵 logits $4 b s v$ 字节）

   此时单层线性相关激活总量（以 GELU MLP 为例，令 $h_{\text{ff}} = 4h$）为：
   $$
   M_{\text{layer}}^{\text{TP}} = \underbrace{10\, b s h}_{\text{不随 TP 缩小！}} + \frac{24\, b s h}{\text{TP}}
   $$
   可见当 $\text{TP}=8$ 时，原本只占一小部分的 $10 b s h$ 竟反超成为全层最大的激活显存大户（占总激活的 $10 / (10 + 3) \approx 77\%$）！

2. **启用 TP + SP 后**：
   - 所有处于 SP 区域的张量均按序列维切分为 $(b, s/\text{TP}, h)$：LayerNorm 输入变为 $\frac{2 b s h}{\text{TP}}$，Dropout 掩码变为 $\frac{b s h}{\text{TP}}$；
   - 进入 Column-Linear 前经 AllGather 临时还原的 $(b, s, h)$ 输入张量在完成前向矩阵乘后**立即释放**，反向传播时再按需重新 AllGather 一次，因此只需持久化存储 $(b, s/\text{TP}, h)$ 分片；
   - **SP 区域激活显存严格缩小为 $1/\text{TP}$**：
     $$
     M_{\text{SP-region}}^{\text{TP+SP}} = \frac{10\, b s h}{\text{TP}} \implies M_{\text{layer}}^{\text{TP+SP}} = \frac{34\, b s h}{\text{TP}}
     $$
   - 整个网络各处需要驻留显存的最大单张量激活体积，从 $(b, s, h)$ 彻底降至：
     $$
     \max \text{Activation Tensor Size} = \frac{b \cdot s \cdot h}{\text{TP}}
     $$
</div>

### 逐步追踪：TP+SP（TP=2）中 MLP 的张量形状流转

1. **初始 LayerNorm（SP 区域）**：输入 $X_1^*, X_2^*$ 形状为 $(b, s/2, h)$，各卡独立完成 LayerNorm，输出 $Y_1^*, Y_2^*$。
2. **SP → TP 切换（$g = \text{AllGather}$）**：沿序列维拼回完整 $Y$ $(b, s, h)$，满足后续列线性层的完整输入要求。
3. **第一线性层 + GELU（TP 区域）**：列线性层 $A_1, A_2$ 输出切分隐藏维，本地独立做 GELU，得到 $Z_1^*, Z_2^*$，形状为 $(b, s, h/2)$（对应扩维后的 $h_{\text{ff}}/2$）。
4. **第二线性层（TP 区域）**：行线性层 $B_1, B_2$ 将隐藏维投影回 $h$，局部结果 $W_1, W_2$ 形状为 $(b, s, h)$，尚待求和。
5. **TP → SP 切换（$g^* = \text{ReduceScatter}$）**：一步完成跨卡求和归约 + 沿序列维切分，直接输出 $W_1^*, W_2^*$，形状回到 $(b, s/2, h)$。

![TP+SP 单个 MLP 模块张量形状与集合通信逐步演变图](assets/images/tp_sp_diagram_zoomed.png)

### 激活张量（`hidden_states`）维度分片速查表

**Transformer 层内部前向流转：**

| 区域 | 仅 TP（TP only） | TP + SP（TP with SP） |
| --- | --- | --- |
| 进入 TP（Column-Linear） | $h$：切分（`weight_out` 切分）<br>$s$：完整 | $h$：切分（`weight_out` 切分）<br>$s$：**AllGather** 恢复完整 |
| TP 区域内部 | $h$：切分<br>$s$：完整 | $h$：切分<br>$s$：完整 |
| 离开 TP（Row-Linear） | $h$：完整（`weight_out` 完整 + **AllReduce** 保证正确性）<br>$s$：完整 | $h$：完整（`weight_out` 完整 + **ReduceScatter** 保证正确性）<br>$s$：**ReduceScatter** 切分为分片 |
| SP 区域（LN / Dropout） | $h$：完整<br>$s$：完整 | $h$：完整<br>$s$：切分 |

**词嵌入层（Embedding Layer）：**

| 区域 | 原生 TP（Vanilla TP） | TP + SP（TP with SP） |
| --- | --- | --- |
| 嵌入层（按词表维度切分的 Row-Linear） | $h$：完整（`weight_out` 完整 + **AllReduce** 保证正确性）<br>$s$：完整 | $h$：完整（`weight_out` 完整 + **ReduceScatter** 保证正确性）<br>$s$：**ReduceScatter** 切分为分片 |

![TP+SP 模式下 MLP 层计算与通信（AllGather / ReduceScatter）时间线](assets/images/tp_sp_overlap.svg)

> **工程细节（SP 下 LayerNorm 的梯度同步）：** 开启 SP 后，各 TP rank 上的 LayerNorm 处理的是不同序列片段，其反向梯度不再天然一致，因此必须在反向传播时对 LayerNorm 参数梯度执行一次 AllReduce（类似 DP）。好在每层 LayerNorm 仅含 $2h$ 量级参数，通信开销几乎可忽略不计。

## <span class="step-badge">05</span> 交互显存实验、TP+SP 基准实测与架构边界

在下方交互显存预测器中，建议选中 **Llama-3 70B**，将并行配置设为 **`TP=8`、`DP=1`、`ZeRO-0`**，然后反复勾选/取消 **`序列并行 SP`**，实时验证上述公式推导中激活显存的大幅回落：

<div class="interactive-widget" data-widget="hf-memory-predictor"></div>

在 70B 参数模型实测中，启用 TP+SP 进一步压低单卡峰值显存，使得 $\text{TP+SP}=16$ 下即可容纳 16k 序列长度（显著优于纯 TP）：

<iframe src="{{ 'assets/data/benchmarks/tp_sp_memoryusage.html' | relative_url }}" title="张量并行 + 序列并行（TP+SP）显存对比" data-height="460"></iframe>

而在 3B 参数、序列长度 4096 的扩展性基准测试中，TP+SP 呈现出与纯 TP 相同的「节点内高效、跨节点断崖」规律——但相同 TP 度下能够塞进远大于纯 TP 的批次大小：

<iframe src="{{ 'assets/data/benchmarks/tp_sp_scaling.html' | relative_url }}" title="TP+SP 吞吐扩展效率实测" data-height="460"></iframe>

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>仅张量并行（Vanilla TP）</h4>
    <ul>
      <li><strong>单层通信量</strong>：$\frac{8(N-1)}{N} M$（前向 2 AR + 反向 2 AR）</li>
      <li><strong>LN / Dropout 激活</strong>：全量复制 $(b, s, h)$，不随 TP 缩小</li>
      <li><strong>LayerNorm 梯度</strong>：天然一致，无需同步</li>
      <li><strong>适用范围</strong>：单节点 NVLink 内（$\text{TP} \le 8$）</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>张量并行 + 序列并行（TP + SP）</h4>
    <ul>
      <li><strong>单层通信量</strong>：$\frac{8(N-1)}{N} M$（前向 2 AG + 2 RS，反向共轭），<strong>零额外字节</strong></li>
      <li><strong>LN / Dropout 激活</strong>：按序列维切分 $(b, s/\text{TP}, h)$，严格降至 $1/\text{TP}$</li>
      <li><strong>LayerNorm 梯度</strong>：需小体积 AllReduce 同步（开销可忽略）</li>
      <li><strong>工程默认选择</strong>：只要开启 TP，<strong>几乎总是同时开启 SP</strong>（同样限于节点内 $\text{TP} \le 8$）</li>
    </ul>
  </div>
</div>

<p markdown=1 class="takeaway"><strong>TP + SP 的两大架构硬边界：</strong>① 当序列长度 $s$ 持续拉长（如 64k/128k）时，TP 区域内部仍持有完整序列长度 $s$，Attention 激活与计算依然会爆显存 → 需引入下一章的<strong>上下文并行（Context Parallelism，Part 4）</strong>；② 当模型参数规模超过单节点 $\text{TP}=8$ 的显存容量时，跨节点扩展 TP 会因 EFA/IB 通信带宽骤降而严重失速 → 需引入跨节点低通信量的<strong>流水线并行（Pipeline Parallelism，Part 5）</strong>。</p>
