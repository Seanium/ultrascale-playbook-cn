<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">按层切分 · 跨节点通信友好</div>
    <p>将 $L$ 层 Transformer 沿深度切分到 $p$ 张卡，参数/梯度/优化器显存均降至 $1/p$。仅在阶段边界做点对点（P2P）激活传输，通信量远低于 TP 的层内集合通信。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">两大本质瓶颈 · 气泡与激活</div>
    <p>层间串行依赖制造了流水线空等（Bubble）；拆出 $m$ 个微批次可压低气泡至 $\frac{p-1}{m+p-1}$，但朴素 AFAB 须囤积全部 $m$ 份激活，导致显存爆炸。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">1F1B → 交错 1F1B（Llama 3.1）</div>
    <p>1F1B 提前穿插反向，峰值激活从 $m$ 降至 $p$；交错 1F1B 为每卡分配 $v$ 个虚拟块，气泡再降 $v\times$，代价是 P2P 通信量同步放大 $v\times$。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">细粒度拆解 · ZeroBubble / DualPipe</div>
    <p>把反向 $B$ 拆成输入梯度 $B_x$（关键路径）与权重梯度 $B_w$（可延迟填充空隙），结合双向流（DeepSeek-V3 DualPipe），将气泡压至近零。</p>
  </div>
</div>

## <span class="step-badge">01</span> 跨节点瓶颈与按层切分：为什么需要流水线并行？

张量并行（TP）要求在**每一层内部**执行多次 AllReduce / ReduceScatter + AllGather。当模型规模达到 70B+、单节点 4–8 张 GPU 放不下完整权重时，若强行把 TP 跨节点扩展，通信会撞上带宽陡降的节点间网络（IB / RoCE），实测跨节点带宽如下：

<iframe src="{{ 'assets/data/benchmarks/pp_comm_bandwidth.html' | relative_url }}" title="流水线并行（PP）点对点通信带宽分析" data-height="460"></iframe>

*集群实测：跨不同节点数（每节点 8 卡）时 AllReduce、AllGather、ReduceScatter 的有效带宽中位数（实线）与 5%–95% 分位区间（阴影）。节点数一旦大于 1，集合通信带宽迅速衰减。*

**流水线并行（Pipeline Parallelism，PP）** 沿**模型深度（层）**切分，而非层内隐藏维度：例如 8 张 GPU 训练 32 层模型时，GPU 0 持有第 1–4 层，GPU 1 持有第 5–8 层，依此类推。每张卡只存储 $1/p$ 的权重、梯度与优化器状态，只在阶段边界通过轻量 **Send / Recv（P2P）** 传递隐藏状态张量。先看 8B 模型在不同 PP 并行度下的单卡显存实测：

<iframe src="{{ 'assets/data/benchmarks/pp_memoryusage.html' | relative_url }}" title="流水线并行（PP）单卡显存占用实测" data-height="460"></iframe>

<div markdown=1 class="intuition-box">
<p class="box-label">核心原理 · 为什么参数降为 1/p，激活显存却几乎没变？</p>

观察上方 8B 显存实测图：参数、梯度、优化器状态随 $p$ 成反比缩减，但**单卡峰值激活显存几乎保持水平**。原因在于流水线调度中的在途微批次（in-flight micro-batches）数量：

- 每张 GPU 仅持有总层数的 $1/p$，单微批次激活量确实缩小为 $A_{\text{full}} / p$；
- 但在标准 1F1B 调度下，第 0 号阶段在收到第一个微批次的反向梯度之前，必须先向流水线中连续灌入 $p$ 个微批次的前向计算，并把它们的激活全部留在显存中；
- 因此第 0 号阶段的峰值激活显存为：

$$
M_{\text{act, stage 0}} \approx p \times \frac{A_{\text{full}}}{p} = A_{\text{full}}
$$

简言之，**PP 切分了静态模型状态（参数/梯度/优化器），但本身不减少峰值激活显存**。若显存瓶颈由长序列激活引起，必须配合激活重计算、SP 或 CP。
</div>

<p markdown=1 class="takeaway"><strong>工程法则：</strong>将高带宽敏感的 <strong>TP 限制在单节点 NVLink 域内</strong>（$TP \le 8$），将低通信频次的 <strong>PP 用于跨节点扩展</strong>；同时注意 PP 与 ZeRO-3 均按层切分权重（详见 Part 6 对比），工程中常将 PP 与 ZeRO-1/2 组合（如 DeepSeek-V3 使用 PP + ZeRO-1）。</p>

## <span class="step-badge">02</span> 朴素串行与 AFAB 调度：气泡公式分步推导

把模型层顺次放到 $p$ 张卡上后，每张卡的输入强依赖于上一张卡的输出，反向梯度强依赖于下一张卡的回传。如果把整个批次当作 1 个整体顺序跑完（Naive PP），任一时刻只有 1 张卡在工作，其余 $p-1$ 张卡全部空转：

![16 层模型分布在 4 张 GPU 上的朴素流水线并行示例，数字代表层编号（Layer ID）。灰色区域即为算力空转的气泡（Bubble）。](assets/images/pp_afab.svg)

为了并行利用各阶段算力，第一步改进是将全局批次切分为 $m$ 个更小的**微批次（micro-batch）**：当 GPU 1 在算微批次 1 时，GPU 0 立即开始算微批次 2。先连续跑完所有 $m$ 个微批次的前向、再统一跑完所有 $m$ 个微批次的反向，即 **AFAB（All-Forward, All-Backward）调度**：

![使用 8 个微批次的 AFAB 调度时间线。从此图起，方块数字均表示微批次编号（Micro-batch ID），每个方块对应当前卡负责的一整段层。](assets/images/pp_afab2.svg)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · AFAB 气泡占比 $f_{\text{bubble}} = \frac{p-1}{m+p-1}$ 与原文 $r_{\text{bubble}} = \frac{p-1}{m}$</p>

设单微批次在单个流水线阶段上的前向耗时为 $t_f$，反向耗时为 $t_b$（通常 $t_b \approx 2 t_f$），流水线阶段数为 $p$，微批次总数为 $m$。以第 0 号阶段（Stage 0）或全卡统一时间窗口来精确记账：

1. **理想有效计算时间（无空等）**：每张 GPU 必须完成 $m$ 次前向和 $m$ 次反向，总有效算力耗时为：

$$
t_{\text{id}} = m(t_f + t_b)
$$

2. **精确计算步长与气泡耗时 $t_{\text{pb}}$**：
   - 在 AFAB 中，微批次 $0$ 从 Stage $0$ 传到 Stage $p-1$ 需要经过 $p$ 个前向块；随后 Stage $0$ 连续完成剩余 $m-1$ 个前向块，耗时共 $m t_f$。
   - 但最后一个微批次（编号 $m-1$）离开 Stage $0$ 后，还要依次流过 Stage $1, \dots, p-1$ 共 $(p-1)$ 个阶段的前向，耗时 $(p-1)t_f$，紧接着末级 Stage $p-1$ 启动微批次 $0$（或末级反向链路）回传，反向波阵面从 Stage $p-1$ 回到 Stage $0$ 再耗时 $(p-1)t_b$。
   - 因此，每张 GPU 在一个完整 step 内的累计空闲气泡时间均为：

$$
t_{\text{pb}} = (p - 1)t_f + (p - 1)t_b = (p - 1)(t_f + t_b)
$$

3. **实际总耗时 $T_{\text{total}}$**：

$$
T_{\text{total}} = t_{\text{id}} + t_{\text{pb}} = m(t_f + t_b) + (p - 1)(t_f + t_b) = (m + p - 1)(t_f + t_b)
$$

4. **两个等价的气泡指标（务必区分分母）**：
   - **气泡占总耗时比例（Bubble Fraction，工程最常用，亦对应本页交互计算器）**：

$$
f_{\text{bubble}} = \frac{t_{\text{pb}}}{T_{\text{total}}} = \frac{(p - 1)(t_f + t_b)}{(m + p - 1)(t_f + t_b)} = \frac{p - 1}{m + p - 1}
$$

   - **气泡与理想计算时间之比（原著所用的 $r_{\text{bubble}}$）**：

$$
r_{\text{bubble}} = \frac{t_{\text{pb}}}{t_{\text{id}}} = \frac{(p - 1)(t_f + t_b)}{m(t_f + t_b)} = \frac{p - 1}{m}
$$

   二者满足精确换算关系 $f_{\text{bubble}} = \frac{r_{\text{bubble}}}{1 + r_{\text{bubble}}}$，有效计算利用率则为 $\eta = 1 - f_{\text{bubble}} = \frac{m}{m + p - 1}$。当 $m = 1$（朴素 PP）时，立刻退化为 $r_{\text{bubble}} = p - 1$，$f_{\text{bubble}} = \frac{p - 1}{p}$。

5. **AFAB 致命短板——峰值激活显存**：由于所有 $m$ 个前向全部结束后才启动第一个反向，Stage 0 必须同时驻留全部 $m$ 个微批次的中间激活：

$$
M_{\text{act}}^{\text{AFAB}} = m \cdot A_{\text{stage}} = \frac{m}{p} A_{\text{full}}
$$

想要压低气泡就必须令 $m \gg p$，但这会直接让激活显存按 $m$ 线性爆炸！
</div>

{% details 👉 Picotron 中的 AFAB 流水线并行源码实现（点击展开） %}
```python
def train_step_pipeline_afab(model, data_loader, tensor_shapes, device, dtype):
    logging_loss: torch.float32 = 0.0
    input_tensors, output_tensors = [], []
    requires_grad_sync = pgm.process_group_manager.cp_dp_world_size > 1

    for _ in range(data_loader.grad_acc_steps): # All forward passes
        input_tensor = pipeline_communicate(operation='recv_forward', shapes=tensor_shapes, device=device, dtype=dtype)
        batch = next(data_loader)
        batch["hidden_states"] = input_tensor.to(device) if input_tensor is not None else input_tensor
        output_tensor = model.forward(input_ids=batch["input_ids"].to(device), position_ids=batch["position_ids"].to(device), hidden_states=batch["hidden_states"])
        pipeline_communicate(operation='send_forward', tensor=output_tensor, device=device, dtype=dtype)
        
        # calculate loss on the last stage
        if pgm.process_group_manager.pp_is_last_stage:
            output_tensor = F.cross_entropy(output_tensor.transpose(1, 2), batch["target_ids"].to(device), reduction='mean')
            logging_loss += output_tensor.item() / data_loader.grad_acc_steps

        input_tensors.append(input_tensor)
        output_tensors.append(output_tensor)

    for ith_microbatch in range(data_loader.grad_acc_steps): # All backward passes
        if requires_grad_sync:
            is_last_iteration = (ith_microbatch == data_loader.grad_acc_steps - 1)
            model.require_backward_grad_sync = is_last_iteration
        output_tensor_grad = pipeline_communicate(operation='recv_backward', shapes=tensor_shapes, device=device, dtype=dtype)
        input_tensor, output_tensor = input_tensors.pop(0), output_tensors.pop(0)
        input_tensor_grad = model.backward(input_tensor, output_tensor, output_tensor_grad)
        pipeline_communicate(operation='send_backward', tensor=input_tensor_grad, device=device, dtype=dtype)

    return logging_loss
```
*代码要点：`input_tensors` 与 `output_tensors` 在第一个 `for` 循环中不断 `append` 直至存满 `grad_acc_steps`（即 $m$）个微批次的完整计算图，直到第二个循环才开始 `pop(0)` 释放——这就是 AFAB 激活显存随 $m$ 线性增长的直接根源。*
{% enddetails %}

## <span class="step-badge">03</span> 1F1B 调度：如何把峰值激活从 $m$ 降至 $p$？

既然显存爆炸是因为反向开始得太晚，**1F1B（One-Forward-One-Backward）调度**的核心改动就是：**一旦最早的微批次抵达最后阶段，立即启动反向传播**；中间稳态阶段每张 GPU 严格交替执行“1 次前向 + 1 次反向”，算完一次反向就立即释放该微批次的激活！

![1F1B（一前向一反向）流水线调度时间线：包含预热（Warmup）、稳态（1F1B Steady）与收尾（Cooldown）三个阶段。](assets/images/pp_1f1b.svg)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 1F1B 峰值激活严格由 $m$ 降至 $p$，且总气泡不变</p>

对任意流水线阶段编号 $r \in \{0, 1, \dots, p-1\}$（以 $m \ge p$ 为例），将整个 step 拆为三阶段并追踪其在途激活队列长度 $Q_r$：

1. **Warmup（预热）阶段**：阶段 $r$ 需要等待微批次 $0$ 向下穿过剩余的 $(p - 1 - r)$ 个阶段并在末级启动反向，因此阶段 $r$ 先连续执行的前向次数为：

$$
w_r = \min(p - 1 - r,\; m)
$$

   预热结束时，阶段 $r$ 显存中暂存了 $w_r$ 份激活（$Q_r = w_r$）。例如 $p = 4$ 时，Stage 0 预热 3 次，Stage 1 预热 2 次，Stage 2 预热 1 次，Stage 3 预热 0 次。

2. **Steady（1F1B 稳态）阶段**：剩余微批次数为 $m - w_r$。在每一轮稳态迭代中：
   - 先执行 **1 次前向**：在途激活数瞬时上升为 $Q_r^{\text{peak}} = w_r + 1 = p - r$；
   - 紧接着执行最早微批次的 **1 次反向** 并立刻弹出释放其激活：队列长度回落至 $w_r$。
   - 由此形成“进一出一”的动态平衡，在途激活数量在稳态期间**恒定封顶**，不再随 $m$ 增长！

3. **Cooldown（收尾）阶段**：依次对队列中残留的 $w_r$ 个微批次执行反向并释放，直至 $Q_r = 0$。

4. **全卡最大峰值激活（发生在 Stage 0，$r = 0$）**：

$$
Q_{\max}^{\text{1F1B}} = \max_{0 \le r \le p-1} (p - r) = p \qquad (\text{当 } m \ge p \text{ 时})
$$

   与 AFAB 对比，峰值激活从 **$m$ 份骤降至 $p$ 份**（显存节省倍数 $m / p$），彻底解耦了激活显存与微批次数 $m$！

5. **气泡耗时为何与 AFAB 相同？**
   - 考察 Stage 0：微批次 $0$ 从发起前向到最终回到 Stage 0 准备做反向，期间必须串行经过其余 $(p-1)$ 阶段的前向与反向，这一段因果延迟固定为 $(p-1)(t_f + t_b)$。
   - 稳态期间每次前向与反向紧凑衔接无空隙，总步长仍为 $T_{\text{total}} = (m + p - 1)(t_f + t_b)$，故气泡占比仍为：

$$
f_{\text{bubble}}^{\text{1F1B}} = \frac{p - 1}{m + p - 1}, \qquad r_{\text{bubble}}^{\text{1F1B}} = \frac{p - 1}{m}
$$

   **真正的吞吐收益是间接实现的**：因为激活显存不再随 $m$ 爆炸，工程上可以大幅提高 $m$，从而将 $\frac{p-1}{m+p-1}$ 压低。
</div>

{% details 👉 Picotron 中的 1F1B 流水线并行源码实现（点击展开） %}
```python
def train_step_pipeline_1f1b(model, data_loader, tensor_shapes, device, dtype):    
    num_warmup_microbatches = min(pgm.process_group_manager.pp_world_size - pgm.process_group_manager.pp_rank - 1, data_loader.grad_acc_steps)
    num_microbatches_remaining = data_loader.grad_acc_steps - num_warmup_microbatches
    logging_loss, input_tensors, output_tensors  = 0.0, [], []
    requires_grad_sync = pgm.process_group_manager.cp_dp_world_size > 1
    
    def _forward_step(input_tensor):
        batch = next(data_loader)
        batch["hidden_states"] = input_tensor.to(device) if input_tensor is not None else input_tensor
        output_tensor = model.forward(input_ids=batch["input_ids"].to(device), position_ids=batch["position_ids"].to(device), hidden_states=batch["hidden_states"])
        
        # calculate loss on the last stage
        if pgm.process_group_manager.pp_is_last_stage:
            output_tensor = F.cross_entropy(output_tensor.transpose(1, 2), batch["target_ids"].to(device), reduction='mean')
            nonlocal logging_loss
            logging_loss += output_tensor.item() / data_loader.grad_acc_steps
        return output_tensor

    for _ in range(num_warmup_microbatches): # Warmup forward passes
        input_tensor = pipeline_communicate(operation='recv_forward', shapes=tensor_shapes, device=device, dtype=dtype)
        output_tensor = _forward_step(input_tensor)
        pipeline_communicate(operation='send_forward', tensor=output_tensor, device=device, dtype=dtype)
        input_tensors.append(input_tensor)
        output_tensors.append(output_tensor)

    if num_microbatches_remaining > 0:
        input_tensor = pipeline_communicate(operation='recv_forward', shapes=tensor_shapes, device=device, dtype=dtype)
    
    if requires_grad_sync:
        model.require_backward_grad_sync = False

    for ith_microbatch in range(num_microbatches_remaining):  # 1F1B steady state
        is_last_iteration = (ith_microbatch == num_microbatches_remaining - 1)
        output_tensor = _forward_step(input_tensor)
        output_tensor_grad = bidirectional_pipeline_communicate(operation='send_fwd_recv_bwd', send_tensor=output_tensor, recv_shapes=tensor_shapes, device=device, dtype=dtype)
        input_tensors.append(input_tensor)
        output_tensors.append(output_tensor)
        input_tensor, output_tensor = input_tensors.pop(0), output_tensors.pop(0)
        
        # Trigger gradient sync on the last microbatch but only when last rank (the one that has num_warmup_microbatches = 0) has finished computing its backward pass.
        if num_warmup_microbatches == 0 and is_last_iteration:
            model.require_backward_grad_sync = True

        input_tensor_grad = model.backward(input_tensor, output_tensor, output_tensor_grad)
        
        if is_last_iteration:
            input_tensor = None
            pipeline_communicate(operation='send_backward', tensor=input_tensor_grad, device=device, dtype=dtype)
        else:
            input_tensor = bidirectional_pipeline_communicate(operation='send_bwd_recv_fwd', send_tensor=input_tensor_grad, recv_shapes=tensor_shapes, device=device, dtype=dtype)

    for ith_warmup_microbatches in range(num_warmup_microbatches): # Cooldown backward passes
        if requires_grad_sync:
            is_last_iteration = (ith_warmup_microbatches == num_warmup_microbatches - 1)
            model.require_backward_grad_sync = (ith_warmup_microbatches == num_warmup_microbatches - 1)
        input_tensor, output_tensor = input_tensors.pop(0), output_tensors.pop(0)
        output_tensor_grad = pipeline_communicate(operation='recv_backward', shapes=tensor_shapes, device=device, dtype=dtype)
        input_tensor_grad = model.backward(input_tensor, output_tensor, output_tensor_grad)
        pipeline_communicate(operation='send_backward', tensor=input_tensor_grad, device=device, dtype=dtype)

    return logging_loss
```
*代码要点：第 86 行精确计算 $w_r = \min(p - r - 1, m)$；稳态循环中使用 `bidirectional_pipeline_communicate`（`send_fwd_recv_bwd` / `send_bwd_recv_fwd`）同时双向收发，防止死锁并重叠通信；每轮 `append` 一个新激活后立即 `pop(0)` 消费最早的激活，因此 `len(input_tensors)` 永远不超过 $w_r + 1 = p - r \le p$。*
{% enddetails %}

下面看 1F1B 在集群上的真实吞吐量扩展表现：

![不同微批次规模下 1F1B 流水线并行的实测吞吐量扩展曲线。](assets/images/pp_1f1b_scaling.png)

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>微批次数与气泡约束</h4>
    - **左图（$m = p - 1$）**：气泡占比高达 $\frac{p-1}{2(p-1)} = 50\%$，吞吐惨淡，增加 PP 甚至倒退。
    - **右图（$m = 32 \gg p - 1$）**：低 PP 度下吞吐明显拉升，但受限于目标全局批次大小（Global Batch Size），$m$ 无法无限增大，超大 PP 下气泡依然抬头。
  </div>
  <div markdown=1 class="compare-card">
    <h4>跨节点扩展韧性（PP vs TP）</h4>
    - 从单节点（$p = 8$）跨到双节点（$p = 16$）时，即使在较小微批次数下，PP 性能**仅下降 14%**；
    - 相比之下，TP 在同等跨节点扩展中通常损失约 **43%** 吞吐。这决定了大规模多节点集群必选 PP 跨机。
  </div>
</div>

## <span class="step-badge">04</span> 交错 1F1B（Interleaved Stages）与 Llama 3.1 调度

当目标全局批次大小锁死了 $m$ 的上限、无法再靠增大 $m$ 来稀释气泡时，**交错阶段（Interleaved 1F1B）** 提供了一条用“通信换气泡”的新路径：不再把连续层块放进同一张卡，而是给每张 GPU 分配 $v$ 个**不连续的虚拟模型块（virtual stages / model chunks）**，例如 2 卡 8 层时，GPU 0 持有第 1, 3, 5, 7 层，GPU 1 持有第 2, 4, 6, 8 层，微批次在卡间**循环绕行 $v$ 圈**完成全模型前向与反向。

![4 张 GPU 上的交错 1F1B 流水线调度示意：数字仍表示微批次编号，深浅颜色区分模型前半段与后半段的虚拟阶段块。](assets/images/pp_1f1b_interleaved.svg)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 交错 1F1B（$v$ 个虚拟阶段）：气泡 $\div v$，P2P 通信 $\times v$</p>

设模型总层数为 $L$，分配到 $p$ 张卡，每张卡持有 $v$ 个不连续虚拟块（要求 $m$ 为 $p$ 的整数倍以便对齐调度）：

1. **单虚拟块耗时缩放**：原本每张卡的单阶段含 $L/p$ 层，耗时 $t_f, t_b$；拆成 $v$ 个虚拟块后，每个块仅含 $\frac{L}{p \cdot v}$ 层，单块前向与反向耗时缩小 $v$ 倍：

$$
t'_f = \frac{t_f}{v}, \qquad t'_b = \frac{t_b}{v}
$$

2. **气泡时间缩小 $v$ 倍**：流水线首尾填充与排空时，微批次只需跨过 $(p-1)$ 个“瘦身后的虚拟块”即可触达末卡或回传首卡，因此总气泡时间降至：

$$
t_{\text{pb}}^{\text{interleaved}} = (p - 1)(t'_f + t'_b) = \frac{(p - 1)(t_f + t_b)}{v}
$$

3. **有效计算总耗时不变**：每张卡仍需对 $m$ 个微批次各执行 $v$ 个虚拟块的前向与反向：

$$
t_{\text{id}} = m \cdot v \cdot (t'_f + t'_b) = m(t_f + t_b)
$$

4. **最终气泡比与气泡占比**：

$$
r_{\text{bubble}}^{\text{interleaved}} = \frac{t_{\text{pb}}^{\text{interleaved}}}{t_{\text{id}}} = \frac{p - 1}{v \cdot m}, \qquad f_{\text{bubble}}^{\text{interleaved}} = \frac{t_{\text{pb}}^{\text{interleaved}}}{t_{\text{id}} + t_{\text{pb}}^{\text{interleaved}}} = \frac{p - 1}{v \cdot m + p - 1}
$$

5. **通信代价精确放大 $v$ 倍**：原本一个微批次前向穿过全模型只需跨越 $(p-1)$ 次（循环计 $p$ 次）卡间边界；交错后需要循环绕行 $v$ 圈，每次均需传送形状为 $[b, s, h]$ 的隐藏状态（前向）与梯度（反向），**总 P2P 通信字节量严格变为原来的 $v$ 倍**：

$$
V_{\text{comm}}^{\text{interleaved}} = v \cdot V_{\text{comm}}^{\text{1F1B}}
$$
</div>

下图直观展示了 $p = 8$ 固定时，不同微批次数 $m$ 与虚拟块数 $v$ 下的气泡规模变化（$m=1, v=1$ 为朴素 PP；$v=1$ 为 AFAB / 1F1B；$v > 1$ 为交错 1F1B）：

<iframe src="{{ 'assets/data/benchmarks/pp_bubblesize.html' | relative_url }}" title="流水线并行气泡占比随微批次数变化" data-height="460"></iframe>

进入交错调度后，同一张 GPU 往往同时面对“来自较早微批次的较深虚拟块”和“来自较晚微批次的较浅虚拟块”，由此引出《Breadth-First Pipeline Parallelism》 <d-cite key="lamypoirier2023breadthfirstpipelineparallelism"></d-cite> 讨论的核心调度优先级权衡：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>深度优先（Depth-First，DF）</h4>
    - **策略**：优先推进较早微批次通过后续层块，尽快闭合单个微批次的前向—反向闭环。
    - **优缺点**：尽早释放激活，**峰值激活显存更低**；但流水线填充偏慢，且与 DP 权重通信重叠机会略少。
  </div>
  <div markdown=1 class="compare-card">
    <h4>广度优先（Breadth-First，BF）</h4>
    - **策略**：优先让新微批次进入较早层块，以最快速度把所有流水线阶段塞满。
    - **优缺点**：**流水线利用率更高、且更利于重叠 FSDP/DP 通信**；代价是同一时刻在途激活略多。
  </div>
</div>

**Llama 3.1** 的流水线并行正是这一体系的集大成者——采用**交错 1F1B**，并开放了在 **Depth-First 与 Breadth-First 之间连续可调的优先级参数**：

![Llama 3.1 采用的带可调 DF/BF 优先级的交错 1F1B 流水线并行调度示意。](assets/images/pp_llama3.1_schedule.png)

## <span class="step-badge">05</span> ZeroBubble 与 DeepSeek-V3 DualPipe：逼近理论零气泡

上述所有调度都把一次反向传播 $B$ 视作不可分割的原子块。Sea AI Lab 提出的 **Zero Bubble** <d-cite key="qi2023zerobubblepipelineparallelism"></d-cite> 以及 DeepSeek 在 V3/R1 中打造的 **DualPipe** <d-cite key="deepseekai2024deepseekv3technicalreport"></d-cite>，通过**打破反向传播的原子性**，将气泡推进到逼近理论零值的区间。

![Zero Bubble 计算图拆解：将反向传播分解为强依赖关键路径的输入梯度 B（即 B_x）与无跨阶段依赖的权重梯度 W（即 B_w）。](assets/images/pp_zerobubble_compgraph.png)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 拆分 $B \to B_x + B_w$、ZeroBubble 与 DualPipe 零气泡机制</p>

考察 Transformer 中任意线性层（GEMM）的前向计算 $Y = X W$，其中输入激活 $X \in \mathbb{R}^{b \times d_{\text{in}}}$，权重 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，输出 $Y \in \mathbb{R}^{b \times d_{\text{out}}}$。反向传播收到上游梯度 $G_Y = \frac{\partial \mathcal{L}}{\partial Y}$ 时，实际上包含**两次完全独立的矩阵乘法**：

1. **对激活输入的梯度 $B_x$（原论文记作 $B$）**：

$$
G_X = \frac{\partial \mathcal{L}}{\partial X} = G_Y W^\top \qquad (\text{计算量 } \approx 2 b d_{\text{in}} d_{\text{out}},\; \text{耗时 } t_{B_x} \approx t_F)
$$

   **强关键路径依赖**：前一个流水线阶段必须等待本阶段算出 $G_X$ 并通过 `send_backward` 发回，才能继续执行它的反向传播。

2. **对模型权重的梯度 $B_w$（原论文记作 $W$）**：

$$
G_W = \frac{\partial \mathcal{L}}{\partial W} = X^\top G_Y \qquad (\text{计算量 } \approx 2 b d_{\text{in}} d_{\text{out}},\; \text{耗时 } t_{B_w} \approx t_F)
$$

   **无任何跨阶段下游依赖**：$G_W$ 仅依赖本卡本地已缓存的激活 $X$ 与上游传来的 $G_Y$，只需要在本步 `optimizer.step()` 执行前算完并累加即可！因此 $B_w$ 可以被自由“滞后”并塞入流水线的空闲气泡中。

3. **气泡缩减的定量推导**（经典近似 $t_F \approx t_{B_x} \approx t_{B_w}$，即 $t_b = t_{B_x} + t_{B_w} \approx 2 t_F$）：
   - **传统 1F1B 气泡**：

$$
t_{\text{pb}}^{\text{1F1B}} = (p - 1)(t_F + t_{B_x} + t_{B_w}) \approx 3(p - 1)t_F
$$

   - **ZB-H1（与 1F1B 维持相同峰值显存上限）**：在 Cooldown 阶段将滞后的 $B_w$ 填入原本空等的间隙，每个阶段省去 $2 t_{B_w}$ 的等待跨度，总气泡骤降为：

$$
t_{\text{pb}}^{\text{ZB-H1}} = (p - 1)(t_F + t_{B_x} - t_{B_w}) \approx (p - 1)t_F
$$

   代回总耗时 $T_{\text{total}} = 3m t_F + (p-1)t_F$，气泡占比降至：

$$
f_{\text{bubble}}^{\text{ZB-H1}} \approx \frac{(p - 1)t_F}{3m t_F + (p - 1)t_F} = \frac{p - 1}{3m + p - 1}
$$

   **无需增加任何 P2P 通信量，仅靠拆分重排就把气泡压缩为 1F1B 的 $1/3$！**
   - **ZB-H2（放宽激活显存限制）**：在 Warmup 阶段多发射额外前向，并利用充足的 $B_w$ 块填满尾部与中段全部间隙，理论上可达到 **$t_{\text{pb}}^{\text{ZB-H2}} \to 0$**（真实系统仅剩极小优化器同步开销）。

4. **DeepSeek-V3 DualPipe 的双向跃迁**：
   - 将微批次流分为两路，**同时从流水线两端（Rank $0 \to p-1$ 与 Rank $p-1 \to 0$）相向发射**，每张卡持有对称位置的两段模型块；
   - 在稳态核心单元内，将一路的 $F$、另一路的 $B_x/B_w$ 与 MoE 的 **All-to-All** 及 PP 的 **P2P** 通信深度重叠；
   - 理论气泡进一步压缩至 $\left(\frac{p}{2} - 1\right)(t_{F\&B} + t_{B_x} - 3 t_{B_w})$ 量级（接近零气泡），并实现近乎为零的 All-to-All 通信暴露开销；其代价是**每卡权重显存翻倍（$2\times$）**，且调度表需实测算子耗时后用**整数线性规划（ILP）**求解生成。
</div>

对比经典 1F1B 与 ZeroBubble（ZB-H1 / ZB-H2）的排期差异：

![上方（Zero Bubble 论文图 2）：经典粗粒度 1F1B 调度。下方两图（Zero Bubble 论文图 3）：拆分 B（即 B_x）与 W（即 B_w）后的手工调度，其中最下方 ZB-H2 展示了理论零气泡效果。](assets/images/pp_zerobubble_ppschedule.png)

再看 DeepSeek-V3 技术报告中的 **DualPipe** 双向调度图（注意两端对称发射的蓝/橙双流如何相互填补空隙）：

![DeepSeek-V3 提出的 DualPipe 双向零气泡流水线调度时间线。](assets/images/pp_zerobubble_dualpipe.png)

## <span class="step-badge">06</span> 交互实验台与全调度方案对比总表

拖动下方滑块调整流水线阶段数 $p$、微批次数 $m$ 与交错虚拟块数 $v$，实时对比四种主流调度的气泡占比与峰值激活显存：

<div class="interactive-widget" data-widget="hf-pp-schedule"></div>

下面将本章全部流水线并行调度方案的核心定量指标汇总对照，便于工程架构选型：

| 调度方案 | 气泡占总耗时 $f_{\text{bubble}}$ | 原文气泡比 $r_{\text{bubble}}$ | 峰值在途激活数 | 参数显存（相对单卡） | P2P 通信量（相对 1F1B） | 工程复杂度 / 代表实践 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Naive PP ($m=1$)** | $\dfrac{p-1}{p}$ | $p-1$ | $1$ | $1/p$ | $1\times$ | 极低 / 仅作教学基线 |
| **AFAB** | $\dfrac{p-1}{m+p-1}$ | $\dfrac{p-1}{m}$ | $m$（随 $m$ 爆炸） | $1/p$ | $1\times$ | 低 / Picotron 入门实现 |
| **1F1B** | $\dfrac{p-1}{m+p-1}$ | $\dfrac{p-1}{m}$ | $p$（与 $m$ 解耦） | $1/p$ | $1\times$ | 中 / Megatron-LM、Picotron 标配 |
| **交错 1F1B ($v$ 块)** | $\dfrac{p-1}{vm+p-1}$ | $\dfrac{p-1}{vm}$ | $\approx p\left(1 + \frac{1}{v}\right)$ | $1/p$ | $v\times$ | 较高 / Megatron-LM、**Llama 3.1**（DF/BF 可调） |
| **ZeroBubble (ZB-H1)** | $\approx \dfrac{p-1}{3m+p-1}$ | $\approx \dfrac{p-1}{3m}$ | $p$（同 1F1B） | $1/p$ | $1\times$ | 高 / 拆 $B_x, B_w$、需算子耗时建模 |
| **ZeroBubble (ZB-H2)** | $\approx 0$（理论零气泡） | $\approx 0$ | $\approx 2p$ | $1/p$ | $1\times$ | 很高 / 需 ILP 自动排期与同步优化 |
| **DualPipe** | $\approx 0$（近零气泡） | $\approx 0$ | $\approx p + 1$ | $2/p$（双份权重） | $1\times$（且与 MoE 重叠） | 极高 / **DeepSeek-V3 / R1** |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>① 常规多节点预训练起步直接选 <strong>1F1B</strong>，并尽量让微批次数满足 $m \ge 4p$（将气泡压至 $< 20\%$）；② 当全局批次大小限制 $m$ 无法继续增大且节点间网络仍有余量时，开启<strong>交错 1F1B（$v=2\sim 4$）</strong>并用 DF/BF 平衡显存与吞吐；③ 超大规模 MoE 集群或极致压榨 MFU 时，才考虑引入 <strong>ZeroBubble / DualPipe</strong>（须权衡实现复杂度及 DualPipe 的 $2\times$ 参数显存开销）。</p>
