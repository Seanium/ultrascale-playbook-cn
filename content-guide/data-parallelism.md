<div class="guide-hero-grid">
  <div markdown=1 class="guide-card accent-blue">
    <div class="guide-card-title">1. 数据并行与通信隐藏</div>
    <p>沿 Batch 轴并行切分样本，用反向 Hook、梯度分桶（Bucketing）与 <code>no_sync()</code> 将 $2\Psi$ 梯度 All-Reduce 藏进反向计算中。</p>
  </div>
  <div markdown=1 class="guide-card accent-green">
    <div class="guide-card-title">2. ZeRO-1 / 2：免费省显存</div>
    <p>将 All-Reduce 拆解为 <strong>Reduce-Scatter + All-Gather</strong>，总通信量严格保持 $2\Psi$ 不变，单卡静态显存最高直降 $8\times$。</p>
  </div>
  <div markdown=1 class="guide-card accent-amber">
    <div class="guide-card-title">3. ZeRO-3 / FSDP：通信换显存</div>
    <p>参数也全分片，前/反向逐层按需 All-Gather 并用后即释放；通信量升至 $3\Psi$（$1.5\times$），依赖 Prefetching 掩盖。</p>
  </div>
  <div markdown=1 class="guide-card accent-red">
    <div class="guide-card-title">4. 两大硬天花板</div>
    <p>① $N_d > 512$ 时环延迟与网络拥塞击穿重叠；② ZeRO <strong>不切分激活值</strong>，长序列与超大单层必须交给张量并行（TP）。</p>
  </div>
</div>

## <span class="step-badge">01</span> 数据并行（DP）本质与 Ring-AllReduce $2\Psi$ 推导

**数据并行（Data Parallelism，DP）**是 5D 并行的第一维度（1D 并行）：每张 GPU 持有完整模型参数副本，各自处理不同的微批次（micro-batch）数据并独立完成前向与反向计算；在执行 `optimizer.step()` 之前，所有 DP rank 通过 **All-Reduce** 对梯度求平均，确保每张卡更新后权重严格一致。

![数据并行（DP）多卡模型复制与梯度同步架构示意图](assets/images/dp_diagram.png)

> 集合通信原语（Broadcast、Gather、All-Gather、Reduce-Scatter、All-Reduce）速查请见[附录 A0：并行编程速成](../appendix/)。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 为什么 Ring-AllReduce 的每卡通信量是 $2\Psi$？</p>

**记号约定**：记模型参数总数为 $\Psi$，每份完整半精度（BF16/FP16）梯度张量大小为 $\Psi$ 个元素（即 $2\Psi$ 字节）。本文沿用 ZeRO 论文 <d-cite key="rajbhandari2020zero"/> 惯例，以“单份完整参数/梯度张量的元素量 $\Psi$”作为通信量基准单位（乘以单元素字节数 $b_{\text{grad}} = 2\text{ B}$ 即为实际字节数）。

设数据并行度为 $N_d$（$N_d$ 张 GPU 构成逻辑环）。带宽最优的 **Ring-AllReduce** 严格等价于两步串联：**Reduce-Scatter + All-Gather**。先将长度为 $\Psi$ 的梯度向量均分为 $N_d$ 个分片，每片大小为 $\frac{\Psi}{N_d}$：

1. **阶段一：Reduce-Scatter（归约散射）**
   共执行 $N_d - 1$ 轮。每轮中，每张 GPU 向环上下一跳发送 $1$ 份分片（大小 $\frac{\Psi}{N_d}$），同时接收上一跳发来的分片并与本地对应位置累加。$N_d - 1$ 轮结束后，每张 GPU 恰好持有 $1$ 份完全归约好的全局梯度分片。单卡累计发送（等价于接收）通信量为：

$$V_{\text{RS}} = (N_d - 1) \cdot \frac{\Psi}{N_d} = \frac{N_d - 1}{N_d}\Psi \xrightarrow{N_d \gg 1} \Psi$$

2. **阶段二：All-Gather（全收集）**
   再执行 $N_d - 1$ 轮。每张 GPU 将自己持有的已归约分片沿环依次接力转发给其余节点。$N_d - 1$ 轮结束后，每张 GPU 集齐全部 $N_d$ 份归约后的完整梯度。单卡发送通信量为：

$$V_{\text{AG}} = (N_d - 1) \cdot \frac{\Psi}{N_d} = \frac{N_d - 1}{N_d}\Psi \xrightarrow{N_d \gg 1} \Psi$$

3. **合并：Ring-AllReduce 总通信量与 $\alpha\text{-}\beta$ 耗时模型**

$$V_{\text{AR}} = V_{\text{RS}} + V_{\text{AG}} = 2\cdot \frac{N_d - 1}{N_d}\Psi \xrightarrow{N_d \gg 1} 2\Psi$$

代入点对点通信的 $\alpha\text{-}\beta$ 模型（单跳固定延迟 $\alpha$，单向链路带宽 $B_{\text{link}}$，每元素 $b_{\text{grad}}$ 字节）：

$$T_{\text{AR}}(\Psi) = \underbrace{2(N_d - 1)\alpha}_{\text{环延迟项（随 }N_d\text{ 线性增长）}} + \underbrace{2\frac{N_d - 1}{N_d}\cdot \frac{\Psi \cdot b_{\text{grad}}}{B_{\text{link}}}}_{\text{带宽传输项（有上界 }2\Psi b_{\text{grad}}/B_{\text{link}}\text{）}}$$

**两条核心推论**：
- **Reduce-Scatter 比 All-Reduce 严格快 $2\times$**：因为 $V_{\text{RS}} = \frac{1}{2}V_{\text{AR}}$ 且通信跳数也减半为 $N_d - 1$（这是后面 ZeRO-1/2 实现“零额外通信量”的数学根源）。
- **大规模 $N_d$ 下的延迟墙**：传输字节量虽不随 $N_d$ 爆炸，但总跳数 $2(N_d-1)$ 随 $N_d$ 线性增长，当 $N_d \ge 512$ 时环延迟与跨机柜网络拥塞会击穿计算-通信重叠。
</div>

---

## <span class="step-badge">02</span> DP 通信隐藏三板斧：反向重叠、梯度分桶与 `no_sync()`

朴素 DP 在反向传播全部结束后再同步发起一次整网 All-Reduce，导致 GPU 算力在通信窗口内完全空转：

![朴素数据并行：反向计算完成后再串行执行梯度 All-Reduce 的时间线](assets/images/dp_overlap1.svg)

工业级 DDP（如 PyTorch DDP、Picotron）通过**三级递进优化**，将同步耗时最大限度地隐藏在反向传播算力流之后：

### 优化一：逐参数 Backward Hook 重叠

反向传播沿网络层从输出向输入逆序执行：第 $L$ 层梯度就绪的瞬间，其值已不再依赖前面 $1\dots L-1$ 层的计算，可直接异步发起 All-Reduce，与前层反向计算并行。

![优化一：逐参数注册反向钩子，将梯度 All-Reduce 与前层反向计算重叠](assets/images/dp_overlap2.svg)

PyTorch 通过 `register_post_accumulate_grad_hook` 为每个需要梯度的参数注册回调：

```python
def register_backward_hook(self, hook):
    """Registers a backward hook for all parameters that require gradients."""
    for p in self.module.parameters():
        if p.requires_grad is True:
            p.register_post_accumulate_grad_hook(hook)
```

{% details 👉 Picotron `DataParallelNaive` 完整实现（点击展开） %}
源码出处：[huggingface/picotron `data_parallel.py` L10–L60](https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/data_parallel/data_parallel.py#L10-L60)

```python
class DataParallelNaive(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.require_backward_grad_sync = True
        self.register_backward_hook(self._allreduce_grads)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def register_backward_hook(self, hook):
        for p in self.module.parameters():
            if p.requires_grad is True:
                p.register_hook(hook)

    def _allreduce_grads(self, grad):
        if self.require_backward_grad_sync:
            dist.all_reduce(
                grad, op=dist.ReduceOp.SUM, group=pgm.process_group_manager.cp_dp_group
            )
            grad /= pgm.process_group_manager.cp_dp_world_size
        return grad

    @contextlib.contextmanager
    def no_sync(self):
        self.require_backward_grad_sync = False
        yield
        self.require_backward_grad_sync = True
```
{% enddetails %}

### 优化二：梯度分桶（Gradient Bucketing）

现代 Transformer 含有数百至上千个独立参数张量（权重、LayerNorm 缩放向量等）。逐参数触发 All-Reduce 会引发海量小张量通信内核启动，不仅累加启动延迟，还无法打满 NVLink / InfiniBand 有效带宽。**梯度分桶**将反向逆序中连续就绪的多个参数梯度合并拷贝到固定容量（如 $25\text{ MB}$）的**连续显存缓冲区（Bucket）**，桶满即触发单次大粒度 All-Reduce：

![优化二：将多个参数的梯度合并打包进桶（Bucket），以更少次数、更大粒度的 All-Reduce 重叠反向计算](assets/images/dp_overlap3.svg)

{% details 👉 Picotron `DataParallelBucket` 完整实现（点击展开） %}
源码出处：[huggingface/picotron `data_parallel.py` L62–L171](https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/data_parallel/data_parallel.py#L62-L171)

```python
class DataParallelBucket(nn.Module):
    def __init__(self, module, bucket_cap_mb=25, grad_type=torch.float32):
        super().__init__()
        self.module = module
        self.require_backward_grad_sync = True
        grad_size = 2 if grad_type == torch.bfloat16 else 4
        bucket_size = bucket_cap_mb * 1024 * 1024 // grad_size
        self.bucket_manager = BucketManager(
            module.parameters(), pgm.process_group_manager.cp_dp_group, bucket_size, grad_type
        )
        self.register_backward_hook()
        self._post_backward_callback_set = False

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def register_backward_hook(self):
        self.grad_accs = []
        for param in self.module.parameters():
            if param.requires_grad:
                param_tmp = param.expand_as(param)
                grad_acc_fn = param_tmp.grad_fn.next_functions[0][0]
                grad_acc_fn.register_hook(self._make_param_hook(param, self.bucket_manager))
                self.grad_accs.append(grad_acc_fn)

    def _make_param_hook(self, param: torch.nn.Parameter, bucket_manager: BucketManager):
        def param_hook(*unused):
            if param.requires_grad:
                assert param.grad is not None
                param.main_grad.add_(param.grad.data)
                param.grad = None
                if self.require_backward_grad_sync:
                    if not self._post_backward_callback_set:
                        Variable._execution_engine.queue_callback(self._post_backward)
                        self._post_backward_callback_set = True
                    bucket_manager.mark_param_as_ready(param)
        return param_hook

    @contextlib.contextmanager
    def no_sync(self):
        self.require_backward_grad_sync = False
        yield
        self.require_backward_grad_sync = True

    def _post_backward(self):
        self.bucket_manager.wait()
        self._post_backward_callback_set = False
        for p in self.module.parameters():
            if p.requires_grad:
                p.grad = p.main_grad.to(p.dtype)

    def reset(self):
        self.bucket_manager.reset()
```
{% enddetails %}

### 优化三：结合梯度累积使用 `model.no_sync()`

若梯度累积步数为 $G = \text{grad\_acc}$，前 $G-1$ 个 micro-batch 只需在本地显存累加梯度，**无需跨卡同步**；仅在第 $G$ 个 micro-batch 放开同步，即可在数学完全等价的前提下把通信量削减 $G$ 倍。PyTorch 通过 [`model.no_sync()`](https://github.com/pytorch/pytorch/blob/5ea67778619c31b13644914deef709199052ee55/torch/nn/parallel/distributed.py#L1408-L1435) 上下文管理器实现（见上文 `DataParallelBucket.no_sync`）。

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 分桶大小 $B$、尾部暴露延迟与梯度累积协同</p>

设单次前向/反向计算耗时分别为 $T_{\text{fwd}}, T_{\text{bwd}}$，模型共有 $P$ 个参数张量，打包进 $B$ 个等容梯度桶（每桶元素数 $\frac{\Psi}{B}$）。

1. **串行朴素 DP 总步时**（通信完全暴露）：

$$T_{\text{naive}} = T_{\text{fwd}} + T_{\text{bwd}} + T_{\text{AR}}(\Psi)$$

2. **逐参数 Hook 总延迟代价**：共发起 $P$ 次独立 All-Reduce，累计固定启动/环延迟高达 $P \cdot 2(N_d - 1)\alpha$，且小张量有效带宽 $B_{\text{eff}} \ll B_{\text{link}}$。

3. **$B$-桶重叠时间模型**：每个桶的 All-Reduce 耗时为：

$$T_{\text{bucket}} = 2(N_d - 1)\alpha + 2\frac{N_d - 1}{N_d}\cdot \frac{(\Psi / B)\cdot b_{\text{grad}}}{B_{\text{link}}}$$

第 $1, 2, \dots, B-1$ 个桶依次在反向进行到 $\frac{1}{B}, \frac{2}{B}, \dots, \frac{B-1}{B}$ 时启动并与剩余反向计算重叠；但**第 $B$ 个桶**（靠近输入嵌入层，反向最后完成）必须在反向全部结束时才刚刚发出，因此形成不可消除的**尾部暴露通信（exposed tail）**：

$$T_{\text{step}}^{\text{bucket}} \ge T_{\text{fwd}} + \max\!\Big(T_{\text{bwd}} + T_{\text{bucket}},\;\; \frac{T_{\text{bwd}}}{B} + B \cdot T_{\text{bucket}}\Big)$$

- 若桶过多（$B \to P$）：固定延迟总和 $B \cdot 2(N_d - 1)\alpha$ 飙升，且单桶过小打不满链路带宽；
- 若桶过少（$B \to 1$）：首桶等待时间 $\frac{T_{\text{bwd}}}{B}$ 与尾部暴露时间 $T_{\text{bucket}} \propto \frac{1}{B}$ 均趋近整个 $T_{\text{AR}}(\Psi)$，重叠失效；
- **完全隐藏的近似临界条件**：$B \cdot T_{\text{bucket}} \lesssim T_{\text{bwd}}$（通信总时长不超过反向计算时长），且 $B$ 足够大以压低尾部 $T_{\text{bucket}}$（工程默认每桶 $25\text{ MB}$）。

4. **叠加 $G$ 步梯度累积与 `no_sync()`**：
   - 未用 `no_sync()`：通信量 $G \cdot 2\Psi$；
   - 使用 `no_sync()`：前 $G-1$ 步零通信，第 $G$ 步通信 $2\Psi$，通信占比被稀释 $G$ 倍，每步平均通信开销降至 $\frac{2\Psi}{G}$。
</div>

| 优化阶段 | 通信发起次数 / 步 | 总通信量 | 尾部暴露延迟 | 显存额外开销 |
|---|---:|---:|---|---|
| 朴素串行 DP | $1$ | $2\Psi$ | 完整 $T_{\text{AR}}(\Psi)$ | 连续通信缓冲区 |
| 逐参数 Hook 重叠 | $P$（数百~数千） | $2\Psi$ | 末参数耗时（但小包延迟极高） | 较低 |
| **分桶重叠（Bucket DP）** | $B$（通常每桶 $25\text{ MB}$） | $2\Psi$ | 仅末桶 $T_{\text{bucket}} \approx \frac{1}{B}T_{\text{AR}}$ | 预分配连续桶缓冲区（计入峰值显存） |
| **Bucket DP + `no_sync()`** | $B$（仅末累积步） | $2\Psi$（相对 $G$ 步降 $G\times$） | 仅末累积步末桶 $T_{\text{bucket}}$ | 同上 |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>集合通信要求张量在显存中<strong>严格连续（contiguous）</strong>以避免隐式拷贝；因此系统会为梯度桶/激活预分配连续通信缓冲区——这是换取高通信带宽的必要代价，必须纳入训练峰值显存预算。</p>

---

## <span class="step-badge">03</span> 全局批次配置法则与纯 DP 的两大硬瓶颈

引入数据并行度 $dp$ 与梯度累积步数 $\text{grad\_acc}$ 后，全局批次大小满足：

$$bs = gbs = mbs \times \text{grad\_acc} \times dp$$

<div markdown=1 class="intuition-box">
<p class="box-label">核心原理 · 1D 数据并行四步配置法（实践配方）</p>

1. **定 `GBST`（Global Batch Size in Tokens）**：依据文献或收敛性实验确定最优全局 token 批次（如 $4\text{M}$ tokens）。
2. **定序列长度 $\text{seq\_len}$**：主预训练阶段通常取 $2\text{k}\text{–}8\text{k}$（如 DeepSeek、Llama 主预训练均为 $4\text{k}$，因互联网长文档稀缺，详见 [Harm de Vries 的分析](https://www.harmdevries.com/post/context-length/)；超长上下文通常在训练末期微调扩展），据此算得样本数口径 $gbs = \text{GBST} / \text{seq\_len}$。
3. **测单卡最大 $mbs$**：在单卡上调大微批次直至 OOM 边缘，确定单卡最大吞吐 $mbs$。
4. **优先填满 $dp$，不足再补 $\text{grad\_acc}$**：因为 $dp$ 是时间并行的，而 $\text{grad\_acc}$ 是时间串行的：

$$\text{grad\_acc} = \frac{gbs}{mbs \times dp}$$

**实例演算**：设 $\text{GBST} = 4\text{M}$、$\text{seq\_len} = 4\text{k} \implies gbs = 1024$ 样本；单卡上限 $mbs = 2$。
- 若有 $128$ 张 GPU：$\text{grad\_acc} = \frac{1024}{2 \times 128} = 4$；
- 若扩至 $512$ 张 GPU：保持 $mbs = 2$，$\text{grad\_acc} = \frac{1024}{2 \times 512} = 1$，数学过程完全等价，训练速度直翻 $4\times$；
- 若算得 $\text{grad\_acc} < 1$（GPU 过剩）：可少用部分卡、探索更大 $gbs$，或主动调小 $mbs$（牺牲少许单卡算力利用率换取更低墙钟步时）。
</div>

### 瓶颈一：跨卡扩展的通信延迟墙（实测基准）

下方的真实集群基准测试直接揭示了纯 DP 的吞吐折损与显存僵化：

<iframe src="{{ 'assets/data/benchmarks/dp_scaling.html' | relative_url }}" title="数据并行跨 GPU 扩展吞吐效率" data-height="460"></iframe>

- **左图（吞吐量）**：DP 从 $8$ 扩至 $256$ 时，单卡吞吐从 $40.15\text{k}$ tokens/s/GPU 一路跌至 $15.70\text{k}$ tokens/s/GPU（仅从 $128 \to 256$ 一档就暴跌 $-40.6\%$），因为 $2(N_d - 1)\alpha$ 环延迟与跨节点网络拥塞破坏了反向重叠。
- **右图（显存占用）**：单卡显存严格停留在 $36.66\text{ GB}$ 纹丝不动——增加 DP 卡数对显存毫无缓解。

### 瓶颈二：超大模型单卡根本装不下（实测基准）

纯 DP 要求单张 GPU 至少装得下 $mbs = 1$ 的完整模型状态。快速心算：BF16 权重本身就占 $2\Psi$ 字节（如 $70\text{B} \to 140\text{ GB} \approx 133\text{ GiB}$），加上梯度与优化器状态高达 $16\Psi = 1120\text{ GB}$。即使开启激活重计算，大模型依然在单卡上直接 OOM：

<iframe src="{{ 'assets/data/benchmarks/dp_ourjourney_memoryusage.html' | relative_url }}" title="数据并行与 ZeRO 各阶段单卡显存演变" data-height="460"></iframe>

解决单卡显存瓶颈有两大正交范式：**分片共享（Sharding：DeepSpeed ZeRO / PyTorch FSDP）**与**模型并行（TP / CP / PP）**。先看与 DP 血缘最近的 **ZeRO**。

---

## <span class="step-badge">04</span> ZeRO 静态显存与通信量精确推导（$2\Psi$ vs $3\Psi$）

DeepSpeed **ZeRO（Zero Redundancy Optimizer）**<d-cite key="rajbhandari2020zero"/> 指出：纯 DP 在每张卡上完整复制参数、梯度与优化器状态，造成巨大冗余；只需沿 DP 轴对这些静态状态做 $N_d$ 路分片，计算时再按需重建，即可消除冗余。

> **为何 ZeRO 不切分激活值？** 因为不同 DP rank 处理的是不同的 micro-batch 数据，各卡激活值本身互不相同、不存在冗余副本，因此无法沿 DP 轴去重分片。

![DP 基准与 ZeRO-1/2/3 各阶段单卡静态显存公式对比图](assets/images/zero_memory.svg)

先在下方交互实验室拖动参数量 $\Psi$ 与并行度 $N_d$，直观看清四档方案的显存与通信量落差，再看完整代数推导：

<div class="interactive-widget" data-widget="hf-zero-compare"></div>

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · ZeRO-0 / 1 / 2 / 3 单卡静态显存与总通信量逐项推演</p>

**基准静态显存（BF16/FP16 混合精度 + AdamW，记参数量为 $\Psi$，优化器状态乘数 $k = 12$）**：
- 半精度权重（BF16/FP16）：$2\Psi$ 字节
- 半精度梯度（BF16/FP16）：$2\Psi$ 字节
- 优化器状态（FP32 主权重 $4\Psi$ + 一阶动量 $4\Psi$ + 二阶动量 $4\Psi$）：$k\Psi = 12\Psi$ 字节
- （可选）若启用 **FP32 梯度累积**，额外需 $4\Psi$ 字节梯度缓冲（纯 DP 总静态显存由 $16\Psi$ 变为 $20\Psi$；在 ZeRO-2/3 中该项同步被切分为 $\frac{4\Psi}{N_d}$）。

下面分阶段推导（以不含 FP32 梯度累积的 $16\Psi$ 基准展开）：

1. **ZeRO-0（纯 DP 基准）**
   - 静态显存：$M_0 = 2\Psi + 2\Psi + k\Psi = 16\Psi$
   - 通信量：反向梯度执行一次 Ring-AllReduce，$V_0 = 2\frac{N_d-1}{N_d}\Psi \approx 2\Psi$。

2. **ZeRO-1（切分优化器状态 $P_{os}$）**
   - 静态显存：仅优化器状态除以 $N_d$：

$$M_1 = 2\Psi + 2\Psi + \frac{k\Psi}{N_d} = \left(4 + \frac{12}{N_d}\right)\Psi \xrightarrow{N_d \to \infty} 4\Psi \quad (\text{最高节省 } 4\times)$$

   - 通信量分解：
     - 反向阶段：每卡只需自己那 $\frac{1}{N_d}$ 归约梯度去更新本地优化器分片 $\implies$ 用 **Reduce-Scatter** 替代 All-Reduce，通信量 $V_{\text{RS}} = \frac{N_d-1}{N_d}\Psi \approx \Psi$；
     - 更新后：每卡将更新好的 $\frac{1}{N_d}$ BF16 权重通过 **All-Gather** 同步给全员以备下次前向，通信量 $V_{\text{AG}} = \frac{N_d-1}{N_d}\Psi \approx \Psi$；
     - 合计：

$$V_1 = V_{\text{RS}}^{\text{grad}} + V_{\text{AG}}^{\text{param}} = 2\frac{N_d - 1}{N_d}\Psi \approx 2\Psi = V_0$$

3. **ZeRO-2（切分优化器状态 + 梯度 $P_{os+g}$）**
   - 静态显存：反向逐层算完梯度即刻 Reduce-Scatter 并**当场释放**非本地分片，每卡仅常驻 $\frac{1}{N_d}$ 梯度：

$$M_2 = 2\Psi + \frac{2\Psi + k\Psi}{N_d} = \left(2 + \frac{14}{N_d}\right)\Psi \xrightarrow{N_d \to \infty} 2\Psi \quad (\text{最高节省 } 8\times)$$

   - 通信量分解：仍为反向 **Reduce-Scatter**（$\Psi$）+ 更新后 **All-Gather**（$\Psi$），唯一变化是“边归约边释放显存”：

$$V_2 = V_{\text{RS}}^{\text{grad}} + V_{\text{AG}}^{\text{param}} = 2\frac{N_d - 1}{N_d}\Psi \approx 2\Psi = V_0$$

4. **ZeRO-3 / FSDP（切分优化器状态 + 梯度 + 参数 $P_{os+g+p}$）**
   - 静态显存：三项全部除以 $N_d$（计算当前层时仅临时缓冲该层完整参数，用完即 `free`）：

$$M_3 = \frac{2\Psi + 2\Psi + k\Psi}{N_d} = \frac{16\Psi}{N_d} \xrightarrow{N_d \to \infty} 0 \quad (\text{静态显存随 } N_d \text{ 线性缩减})$$

   - 通信量分解（为何多出 $50\%$，从 $2\Psi$ 涨至 $3\Psi$）：
     - **前向参数重建**：逐层按需 All-Gather 完整 BF16 参数，用完立即丢弃，遍历全部 $L$ 层累计：

$$V_{\text{AG}}^{\text{fwd}} = \sum_{\ell=1}^{L}\frac{N_d - 1}{N_d}\Psi_\ell = \frac{N_d - 1}{N_d}\Psi \approx \Psi$$

     - **反向参数重建**：因前向用完即释放，反向算梯度时必须**再次逐层 All-Gather** 完整参数（除最后一层外需重取 $L-1$ 次，与前向合计比 ZeRO-2 多出 $2L - 1$ 次细粒度 All-Gather 延迟开销），累计数据量近似再增 $\Psi$：

$$V_{\text{AG}}^{\text{bwd}} \approx \frac{N_d - 1}{N_d}\Psi \approx \Psi$$

     - **反向梯度归约分片**：逐层算完梯度执行 Reduce-Scatter，仅留本地 $\frac{1}{N_d}$ 分片：

$$V_{\text{RS}}^{\text{bwd}} = \frac{N_d - 1}{N_d}\Psi \approx \Psi$$

     - **合计**：

$$V_3 = V_{\text{AG}}^{\text{fwd}} + V_{\text{AG}}^{\text{bwd}} + V_{\text{RS}}^{\text{bwd}} \approx 3\Psi = 1.5 \times V_0$$
</div>

---

## <span class="step-badge">05</span> ZeRO-1 / 2 / 3 逐步执行流程与通信重叠机制

### ZeRO-1：优化器分片（Optimizer State Partitioning）

单步执行序列：① 各卡用完整 BF16 权重跑各自微批次前向 $\to$ ② 反向算完整本地梯度 $\to$ ③ 对梯度做 **Reduce-Scatter** $\to$ ④ 各卡仅更新本地 $\frac{1}{N_d}$ 优化器状态与 FP32 主权重并转为 BF16 分片 $\to$ ⑤ 对更新后的 BF16 参数做 **All-Gather** 拼回完整权重。

![ZeRO-1 单步前向、反向、Reduce-Scatter 梯度与 All-Gather 参数全流程动图](assets/images/dp_zero1.gif)

![ZeRO-1 通信与计算重叠时间线：反向重叠 Reduce-Scatter，更新后执行 All-Gather](assets/images/dp_zero1_overlap.svg)

新增的参数 All-Gather 可通过两种策略重叠：**在优化器步期间**（第一片更新完即启动 All-Gather）或**在前向期间**逐层重叠。因手工编写 Hook/Bucketing 复杂度较高，工程中常直接用 PyTorch FSDP 并将 `FSDPUnit` 设为整网来等价实现。

### ZeRO-2：+ 梯度分片（Gradient Partitioning）

在反向传播中，每算完一层梯度立刻触发 Reduce-Scatter，**只保留本卡负责更新的那 $\frac{1}{N_d}$ 梯度分片，其余当场释放**（若开启 FP32 梯度累积，也只需保存 $\frac{1}{N_d}$ 份 FP32 累积梯度）。

![ZeRO-2 边反向边 Reduce-Scatter 释放非本地梯度分片的全流程动图](assets/images/dp_zero2.gif)

![ZeRO-2 通信与计算重叠时间线：反向边计算边 Reduce-Scatter 释放梯度](assets/images/dp_zero2_overlap.svg)

<p markdown=1 class="takeaway"><strong>工程法则：</strong>ZeRO-2 相比 ZeRO-1 通信量完全相同（均为 $2\Psi$）、几乎无额外性能损耗，却将显存压缩极限从 $4\times$ 翻倍至 $8\times$。只要框架支持，<strong>默认直接选 ZeRO-2 而非 ZeRO-1</strong>。</p>

### ZeRO-3 / FSDP：+ 参数分片（Parameter Partitioning）与预取（Prefetching）

所有参数按 DP 路数完全切分，前向与反向逐层按需 All-Gather、用完立刻 `free`：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>前向传播（Forward）</h4>
    逐层 All-Gather 当前层完整权重 $\to$ 计算激活值 $\to$ 立即释放非本地权重分片；同时异步**预取（Prefetch）**第 $n+1$ 层权重。
  </div>
  <div markdown=1 class="compare-card">
    <h4>反向传播（Backward）</h4>
    逆序逐层再次 All-Gather 第 $n$ 层权重（同时预取第 $n-1$ 层）$\to$ 计算激活梯度与权重梯度 $\to$ 释放非本地权重并 Reduce-Scatter 权重梯度。
  </div>
</div>

![ZeRO-3 前向传播示意图：逐层按需 All-Gather 完整参数，计算完即释放](assets/images/dp_zero3_fwd.svg)

![ZeRO-3 反向传播示意图：逐层再次 All-Gather 参数以计算梯度，再 Reduce-Scatter 保留本地梯度分片](assets/images/dp_zero3_bwd.svg)

![ZeRO-3 前向与反向逐层 All-Gather 参数、及时 Free 显存及反向 Reduce-Scatter 梯度时间线](assets/images/dp_zero3_overlap.svg)

虽然 ZeRO-3 多出 $2\cdot\text{num\_layers} - 1$ 次 All-Gather 基础延迟（总通信量 $3\Psi$），但只要 **Prefetching（计算第 $n$ 层时提前 All-Gather 第 $n\pm 1$ 层）** 能跟上计算节奏，额外通信几乎可以被完全掩盖——前提是 DP 规模不要过大（经验上限 **$N_d \le 512$**）。

> 延伸阅读：关于 PyTorch FSDP1 / FSDP2 的底层实现差异与调度细节，可参阅[这篇 FSDP 进阶笔记](https://christianjmills.com/posts/mastering-llms-course-notes/conference-talk-012/)。

---

## <span class="step-badge">06</span> 全景对比与激活显存瓶颈：为什么需要张量并行（TP）？

| 方案 | 切分对象 | 单卡静态显存（BF16+AdamW） | $N_d \to \infty$ 显存降幅 | 每步通信原语与总量 | 激活显存是否切分 | 典型适用场景 |
|---|---|---|---:|---|---|---|
| **纯 DP（ZeRO-0）** | 无 | $16\Psi$ | $1\times$ | All-Reduce（$2\Psi$） | 否 | 小模型（单卡轻松装下全套状态） |
| **ZeRO-1** | 优化器状态 | $4\Psi + \frac{12\Psi}{N_d}$ | 最高 $4\times$ | RS + AG（$2\Psi$） | 否 | 过渡方案（通常被 ZeRO-2 取代） |
| **ZeRO-2** | 优化器 + 梯度 | $2\Psi + \frac{14\Psi}{N_d}$ | 最高 $8\times$ | RS + AG（$2\Psi$） | 否 | **中等模型默认首选**（零额外通信） |
| **ZeRO-3 / FSDP** | 优化器 + 梯度 + 参数 | $\frac{16\Psi}{N_d}$ | 线性 $N_d\times$ | 前/反向 AG + RS（$3\Psi$） | **否** | 超大模型（单卡装不下权重，且 $N_d \le 512$） |

下方的 8B 模型实测显存图（固定 $DP = 8$，横向增大序列长度）一针见血地暴露了 ZeRO-3 的终极局限：

<iframe src="{{ 'assets/data/benchmarks/zero3_memoryusage.html' | relative_url }}" title="ZeRO-3 单卡显存占用实测" data-height="460"></iframe>

观察图中从 `DP=8` $\to$ `ZeRO-1` $\to$ `ZeRO-2` $\to$ `ZeRO-3` 的变化：
- 优化器状态、梯度、模型参数依次被压到几乎消失；
- **唯独激活显存（Activations）在四个子图中完全相同、纹丝不动**，并且随着序列长度拉长迅速成为绝对主导项！

此外，ZeRO-3 仍要求单张 GPU 至少能临时容纳**完整一层**的参数与计算。要想在不牺牲序列长度的前提下，把**参数、梯度、优化器状态连同激活值一并切分**且无需在卡间搬运权重，我们必须开启与数据并行正交的下一条并行维度——**[Part 3：张量并行与序列并行（TP & SP）](../tensor-parallelism/)**。
