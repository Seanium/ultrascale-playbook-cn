<div class="guide-hero-grid">
  <div markdown=1 class="guide-card accent-blue">
    <div class="guide-card-title">01 · 全局闭环与 4D/5D 并行</div>
    <p>从单卡显存到 Llama-3 / DeepSeek-V3 千卡集群：将并行选型、通信重叠与定制 Kernel 串成完整工程方法论。</p>
  </div>
  <div markdown=1 class="guide-card accent-green">
    <div class="guide-card-title">02 · A0 集合通信与 Ring AllReduce</div>
    <p>掌握 Broadcast、AllReduce、AllGather、ReduceScatter 与 Barrier 原语，理解 Ring 算法的 $2K$ 带宽最优性。</p>
  </div>
  <div markdown=1 class="guide-card accent-amber">
    <div class="guide-card-title">03 · A1 剖析工具栈与 A2 规模速算</div>
    <p>CUDA Event → PyTorch Profiler → Nsight Compute 三层定位瓶颈；用 $16h^2$ 与 $6ND$ 快速心算显存与算力。</p>
  </div>
  <div markdown=1 class="guide-card accent-red">
    <div class="guide-card-title">04 · A3 重叠数学不等式</div>
    <p>逐行推导 DP、ZeRO-3、TP 与 PP 的 $t_{\text{comm}}/t_{\text{compute}} \le 1$ 判据，定量界定通信何时成为瓶颈。</p>
  </div>
</div>

## <span class="step-badge">01</span> 全书总结：从单卡到千卡集群

经过前八章的系统拆解，我们已经完成了从单张 GPU 基础训练到数千张 GPU 上训练 Llama-405B 与 DeepSeek-V3 等超大规模模型的完整技术路径。现在再回看 Llama 3 的 4D 并行拓扑图，每个维度的职责与通信边界都已清晰可辨：

![Llama 3 的 4D 并行架构示意图](assets/images/conclusion_llama3_parallelism.png)

<div markdown=1 class="intuition-box">
<p class="box-label">核心原理</p>

高效编排大规模 GPU 集群本质上是三个工程层面的协同优化：

1. **并行维度匹配硬件拓扑**：依据模型规模、序列长度与集群规模组合 DP/ZeRO、TP/SP、CP、PP 与 EP，把高带宽通信留在节点内 NVLink，把低频通信放到节点间 InfiniBand。
2. **通信与计算重叠**：利用异步通信流、分桶归约、权重预取与流水线调度，尽量满足 $t_{\text{comm}} \le t_{\text{compute}}$。
3. **底层算子逼近硬件极限**：结合 SM、Warp、SRAM 与内存合并访问设计融合 Kernel（如 FlashAttention、FP8 GEMM），减少 HBM 往返。

</div>

随着模型规模增长与 [AI 开发者社区](https://huggingface.co) 普及，分布式技术早已不再局限于少数预训练团队，而是广泛渗透到微调与大模型推理部署中。建议的下一步深入路线：

* **精读核心论文**：结合本章末尾的参考文献清单系统阅读经典与最新论文。
* **从零手写实现**：亲手实现一次 Ring AllReduce、1F1B 流水线或 FSDP，核心机制往往在代码落地时才真正融会贯通。
* **参与开源框架贡献**：在 Nanotron、Megatron-LM、DeepSpeed 或 torchtitan 等框架中修复 Bug、解答 Issue 或开发新特性。

> **说明与社区交流**：作者团队曾向首批读者限量寄送 100–150 页实体印刷版（登记入口：[Google 表单](https://forms.gle/e1GkAShUCtgcwnne8)）；对全书内容的提问与勘误讨论可前往 [Hugging Face 讨论区](https://huggingface.co/spaces/nanotron/ultrascale-playbook/discussions)。原作者亦特别致谢 [Elie](https://huggingface.co/eliebak)（审校与 NotebookLM 音频）、[Hynek](https://huggingface.co/hynky)（前端性能优化）及 [Simon](https://huggingface.co/sbrandeis)（Hub 问题修复）。

---

## <span class="step-badge">02</span> 附录 A0：分布式并行编程与集合通信速成

在多机多卡训练中，每个节点（CPU 核心、单张 GPU 或计算节点）完成本地计算后，必须通过标准化的**集合通信原语（Collective Operations）**同步权重、梯度或激活值，以推进到下一步计算 $t+1$：

![分布式节点计算与跨节点通信同步的通用模式](assets/images/a0_general.png)

### 集合通信原语全景速查表

设参与通信的进程组共有 $N$ 张 GPU（`world_size` $= N$），单卡参与通信的完整张量规模为 $K$（或每个分片为 $K/N$）：

| 原语（Collective） | 数据流向与语义 | PyTorch API | 单卡算法流量（Ring/Tree 近似） | 大模型训练典型场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Broadcast** | 1 → All：将 `src` 的完整张量原样复制给所有节点 | `dist.broadcast(tensor, src=0)` | $\approx K$ | 初始化同步模型权重、超参数广播 |
| **Reduce** | All → 1：对所有节点的张量执行归约（如求和，见 [ReduceOp 文档](https://pytorch.org/docs/stable/distributed.html#torch.distributed.ReduceOp)），仅写入 `dst` | `dist.reduce(tensor, dst=0, op=SUM)` | $\approx K$ | 汇总全局 Loss / 评估指标到 Rank 0 |
| **AllReduce** | All → All：归约所有节点的张量，结果广播到每个节点 | `dist.all_reduce(tensor, op=SUM)` | $2\frac{N-1}{N}K \approx 2K$ | 标准 DP 梯度同步、TP 行并行输出求和 |
| **Gather** | All → 1：将各节点不同分片拼接收集到 `dst`（不运算） | `dist.gather(tensor, gather_list, dst=0)` | $\frac{N-1}{N}K \approx K$（仅 `dst` 接收） | 汇总分片预测结果或日志到主节点 |
| **AllGather** | All → All：各节点收集所有分片，最终每卡均持有完整拼接张量 | `dist.all_gather(gather_list, tensor)` | $\frac{N-1}{N}K \approx K$ | ZeRO-3 参数重建、SP 激活重建 |
| **Scatter** | 1 → All：`src` 将张量切分，每卡分发不同分片（Gather 逆操作） | `dist.scatter(tensor, scatter_list, src=0)` | $\frac{N-1}{N}K \approx K$（仅 `src` 发送） | 将主节点数据切分派发给各工作节点 |
| **ReduceScatter** | All → All：先按元素归约，再把结果均匀切片分发给各卡 | `dist.reduce_scatter(out, in_list, op=SUM)` | $\frac{N-1}{N}K \approx K$ | ZeRO-2/3 梯度归约分片、SP 梯度切分 |
| **Barrier** | 全局控制流同步：等待所有节点到达后才继续执行 | `dist.barrier()` | 控制信令（极小） | Checkpoint 落盘同步、计时对齐（慎用） |

### 各原语图解与 PyTorch 最小实现

所有分布式脚本均先初始化进程组并绑定本地 GPU（使用 `torchrun --nproc_per_node=3 dist_op.py` 启动）：

```python
import time
import torch
import torch.distributed as dist

def init_process():
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(dist.get_rank())
```

#### 1. Broadcast（一对多复制）

![Broadcast 操作示意图：将根节点数据完整复制到所有节点](assets/images/a0_broadcast.png)

```python
def example_broadcast():
    tensor = (
        torch.tensor([1, 2, 3, 4, 5], dtype=torch.float32).cuda()
        if dist.get_rank() == 0
        else torch.zeros(5, dtype=torch.float32).cuda()
    )
    dist.broadcast(tensor, src=0)  # 执行后所有 rank 均变为 [1., 2., 3., 4., 5.]
```

#### 2. Reduce 与 AllReduce（归约汇总）

![Reduce 与 AllReduce 操作对比示意图](assets/images/a0_reduce_allreduce.png)

```python
def example_reduce_and_allreduce():
    rank = dist.get_rank()
    tensor = torch.tensor([rank + 1] * 5, dtype=torch.float32).cuda()

    # Reduce：仅 dst=0 更新为 [6., 6., 6., 6., 6.]，其余 rank 保持原值
    dist.reduce(tensor.clone(), dst=0, op=dist.ReduceOp.SUM)

    # AllReduce：所有 rank 均更新为 [6., 6., 6., 6., 6.]（支持的操作见 dist.ReduceOp）
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
```

#### 3. Gather 与 AllGather（分片收集）

图中虚线代表原本就在本卡、无需跨卡搬运的数据分片：

![Gather 与 AllGather 操作对比示意图（虚线表示已在本地、无需搬运的数据）](assets/images/a0_gather_allgather.png)

```python
def example_gather_and_allgather():
    rank, world_size = dist.get_rank(), dist.get_world_size()
    tensor = torch.tensor([rank + 1] * 5, dtype=torch.float32).cuda()

    # Gather：仅 rank 0 需要分配接收容器 gather_list
    gather_list = [torch.zeros(5, dtype=torch.float32).cuda() for _ in range(world_size)] if rank == 0 else None
    dist.gather(tensor, gather_list, dst=0)

    # AllGather：所有 rank 均分配容器并获得全部 3 份张量
    all_list = [torch.zeros(5, dtype=torch.float32).cuda() for _ in range(world_size)]
    dist.all_gather(all_list, tensor)
```

#### 4. Scatter 与 ReduceScatter（切片分发与归约分片）

![Scatter 与 ReduceScatter 操作对比示意图](assets/images/a0_scatter_reducescatter.png)

```python
def example_scatter_and_reducescatter():
    rank, world_size = dist.get_rank(), dist.get_world_size()

    # Scatter（Gather 的逻辑逆操作）：rank 0 将 3 个分片分别发给 rank 0/1/2
    scatter_list = [torch.tensor([i + 1] * 5, dtype=torch.float32).cuda() for i in range(world_size)] if rank == 0 else None
    out = torch.zeros(5, dtype=torch.float32).cuda()
    dist.scatter(out, scatter_list, src=0)

    # ReduceScatter：每卡提供 world_size 个 2 元向量，rank j 收到所有卡第 j 个向量之和
    in_list = [
        torch.tensor([(rank + 1) * i for i in range(1, 3)], dtype=torch.float32).cuda() ** (j + 1)
        for j in range(world_size)
    ]
    rs_out = torch.zeros(2, dtype=torch.float32).cuda()
    dist.reduce_scatter(rs_out, in_list, op=dist.ReduceOp.SUM)
    # 3 卡输出：rank0=[6.,12.], rank1=[14.,56.], rank2=[36.,288.]
```

#### 5. Ring AllReduce：为什么通信量与 GPU 数量 $N$ 基本无关？

**Ring AllReduce** 通过将所有 GPU 组织成逻辑环，把一次 AllReduce 拆分为两个完全对等的阶段，彻底消除了单点中心瓶颈：

1. **阶段一（ReduceScatter）**：每卡将数据切成 $N$ 块，沿环发送 1 块同时从另一侧接收 1 块并累加。经过 $N-1$ 步，每张 GPU 持有 1 块完整的全局归约结果（图中橙色块）。
2. **阶段二（AllGather）**：每卡将自己持有的完整归约块沿环转发给邻居，持续 $N-1$ 步，最终每卡都集齐全部 $N$ 块完整归约结果。

![Ring AllReduce 第一阶段：ReduceScatter 动画演示（5 张 GPU）](assets/images/a0_reduce_scatter.gif)

![Ring AllReduce 第二阶段：AllGather 动画演示（5 张 GPU）](assets/images/a0_all_gather.gif)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · Ring AllReduce 通信复杂度</p>

设参与归约的完整张量元素数（或字节数）为 $K$，GPU 数量为 $N$，每个数据分片大小为 $\frac{K}{N}$：

1. **ReduceScatter 阶段**：每卡发送并接收 $N-1$ 次，每次传输 $\frac{K}{N}$，单卡通信量为：

$$V_{\text{RS}} = (N - 1) \cdot \frac{K}{N} = \frac{N-1}{N} K$$

2. **AllGather 阶段**：同理，每卡发送并接收 $N-1$ 次，每次传输 $\frac{K}{N}$，单卡通信量为：

$$V_{\text{AG}} = (N - 1) \cdot \frac{K}{N} = \frac{N-1}{N} K$$

3. **Ring AllReduce 总通信量**：两阶段之和为：

$$V_{\text{AR}} = V_{\text{RS}} + V_{\text{AG}} = 2 \cdot \frac{N-1}{N} K \xrightarrow{N \gg 1} 2K$$

**两条核心结论**：
* 当 $N$ 较大时，AllReduce 单卡通信成本趋近常数 $2K$，**不随卡数线性膨胀**，带宽利用率极高。
* **AllReduce = ReduceScatter + AllGather**，二者各自的通信成本恰好是 AllReduce 的一半（$\approx K$）——这正是 ZeRO-2/3 与序列并行（SP）能够把通信拆分到前/反向不同阶段的核心数学基础。

</div>

<div class="interactive-widget" data-widget="hf-collectives-lab"></div>

#### 6. Barrier（同步屏障）与通信后端选型（NCCL vs Gloo vs MPI）

![Barrier 同步屏障示意图：所有节点必须全部到达后才继续执行](assets/images/a0_barrier.png)

```python
def example_barrier():
    rank = dist.get_rank()
    t0 = time.time()
    time.sleep(rank)       # rank 0/1/2 分别休眠 0s/1s/2s
    dist.barrier()         # 所有 rank 均耗时 ~2.0025s 才通过屏障
    print(f"Rank {rank} delta: {time.time() - t0:.4f}s")
```

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>NCCL（NVIDIA 集合通信库）</h4>
    <ul>
      <li><strong>定位</strong>：专为 <strong>GPU–GPU</strong> 通信优化（NVLink / PCIe / InfiniBand RDMA）。</li>
      <li><strong>原则</strong>：凡是 GPU 分布式训练，一律优先选择 <code>backend='nccl'</code>。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>Gloo / MPI</h4>
    <ul>
      <li><strong>定位</strong>：面向 <strong>CPU–CPU</strong> 或 CPU–GPU 通信（Gloo 由 Meta 维护，PyTorch 内置）。</li>
      <li><strong>原则</strong>：CPU 训练使用 <code>backend='gloo'</code>；详见 <a href="https://pytorch.org/docs/stable/distributed.html#which-backend-to-use">PyTorch 后端决策树</a>。</li>
    </ul>
  </div>
</div>

<p markdown=1 class="takeaway"><strong>工程法则：</strong>训练主循环中应避免随意插入 <code>dist.barrier()</code>——它会强制所有快节点空等最慢节点，放大抖动（straggler）效应；正常情况下各节点在不同迭代中的微小耗时波动会自动抵消。</p>

---

## <span class="step-badge">03</span> 附录 A1：GPU Kernel 与分布式训练性能剖析

CUDA 操作对 Python 主线程是**异步发射（Asynchronous Launch）**的：直接用 Python `time.time()` 包裹算子调用，测到的只是 CPU 发起 kernel launch 的微秒级开销，而非 GPU 实际计算耗时。工程上应按「单算子微基准 → 端到端 Timeline → 硬件微架构」三层递增工具栈进行剖析：

| 工具层 | 代表工具 | 剖析粒度 | 核心作用 | 关键注意事项 |
| :--- | :--- | :--- | :--- | :--- |
| **L1 · 精准计时** | `torch.cuda.Event` + `synchronize()` | 单个函数 / Kernel | 获取排除 launch 异步误差的毫秒级 GPU 真实耗时 | 必须先做 Warmup（如 10 次）消除初始化/JIT 抖动 |
| **L2 · 全链路追踪** | `torch.profiler.profile` + `chrome://tracing/` | CPU 算子栈 + CUDA 流 + 通信 | 定位 CPU 瓶颈、气泡、算子耗时排名与计算/通信重叠情况 | 使用 `wait/warmup/active` 调度；`profile_memory=True` 会增大 trace 体积 |
| **L3 · 硬件微架构** | NVIDIA Nsight Compute（`ncu`） | 单 Kernel 指令 / 访存 / 占用率 | 诊断 Compute-bound vs Memory-bound、Occupancy 与 Roofline | 运行开销极大，仅用于离线分析单个热点 Kernel |

### L1：基于 `torch.cuda.Event` 的异步安全计时

```python
def profile_pytorch(func, input):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # 预热消除首次运行开销
    for _ in range(10):
        func(input)
    start.record()
    func(input)
    end.record()
    # 必须同步 CUDA 流，等待 GPU 执行完毕再读取耗时
    torch.cuda.synchronize()
    return start.elapsed_time(end)  # 单位：ms
```

### L2：PyTorch Profiler 汇总表与 Timeline 追踪

```python
import torch
import torch.nn.functional as F

def pytorch_layer_norm(input):
    return F.layer_norm(input, input.size()[1:])

a = torch.randn(10000, 10000).cuda()

with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    schedule=torch.profiler.schedule(wait=1, warmup=3, active=2, repeat=1),
    on_trace_ready=torch.profiler.tensorboard_trace_handler('.'),
) as p:
    for _ in range(10):
        pytorch_layer_norm(a)
        p.step()

print(p.key_averages().table(sort_by="cuda_time_total", row_limit=8))
```

聚合输出表格可直接按 CUDA 总耗时锁定热点算子：

![PyTorch Profiler 输出的 LayerNorm 算子 CUDA 耗时汇总表](assets/images/a1_kernels.png)

将导出的 trace 文件载入 `chrome://tracing/`（左右方向键平移，按住 **Alt** + 滚轮缩放），可自上而下看清完整调用链：CPU 侧 `aten::layer_norm` → `aten::native_layer_norm` → `cudaLaunchKernel` → GPU 侧执行 `vectorized_layer_norm_kernel`。

![chrome://tracing 中放大后的 layer_norm CPU 到 GPU 执行链路追踪图](assets/images/a1_profile_trace.png)

### L3：Nsight Compute（`ncu`）深度硬件分析

```bash
# 直接在终端输出全套硬件指标
ncu --set full python layer_norm.py

# 导出 .ncu-rep 报告并用 Nsight Compute GUI 打开分析 Roofline 与瓶颈告警
ncu --set full -o output python layer_norm.py
```

![NVIDIA Nsight Compute（ncu）对 LayerNorm kernel 的计算与显存利用率分析报告](assets/images/a1_ncu.png)

### 自定义 CUDA Kernel 的即时编译与剖析（`cpp_extension`）

对于尚未合入 PyTorch 的自研 CUDA 算子，只需编写 `.cu` 文件并通过 `torch.utils.cpp_extension.load` 即时编译加载，随后即可直接接入上述 PyTorch Profiler 或 `ncu` 流程：

```cpp
// add_kernel.cu
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void add_kernel(float* x, float* y, float* output, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        output[index] = x[index] + y[index];
    }
}

void add_cuda(torch::Tensor x, torch::Tensor y, torch::Tensor output) {
    int threads = 1024;
    int blocks = (x.size(0) + threads - 1) / threads;
    add_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), output.data_ptr<float>(), x.size(0)
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_cuda", &add_cuda, "Vector addition (CUDA)");
}
```

```python
import torch
from torch.utils.cpp_extension import load

vector_add = load(name="vector_add", sources=["add_kernel.cu"], verbose=True)
size = 10000
x, y = torch.randn(size, device='cuda'), torch.randn(size, device='cuda')
output = torch.empty(size, device='cuda')
vector_add.add_cuda(x, y, output)
```

---

## <span class="step-badge">04</span> 附录 A2：LLM 训练典型规模速查表

在估算显存与计算量时，通常先以**张量元素数（elements）**计数，再乘以单个元素的字节宽度 $b$（**BF16/FP16 为 2 字节，FP32 为 4 字节**）换算为实际字节数。

### 核心张量与算力量级速查表

| 物理量 | 规模公式（元素数 / FLOPs） | 换算字节数（混合精度 BF16/FP32） | 符号与说明 |
| :--- | :--- | :--- | :--- |
| **每微批次 Token 数** | $\text{seq} \cdot \text{mbs}$ | — | $\text{seq}$：序列长度；$\text{mbs}$：微批次大小 |
| **单层隐藏状态（激活）** | $\text{seq} \cdot \text{mbs} \cdot h$ | $2 \cdot \text{seq} \cdot \text{mbs} \cdot h\text{ B}$ | $h$：隐藏维度（hidden size） |
| **单个线性层权重 / 梯度** | $\approx h^2$ | $2h^2\text{ B}$（BF16） | 梯度与权重形状一致 |
| **单权重矩阵 Adam 优化器状态** | $6h^2$（按 BF16 等效元素计） | $12h^2\text{ B}$ | FP32 动量($4h^2\text{B}$) + 方差($4h^2\text{B}$) + 主权重($4h^2\text{B}$) |
| **前向传播计算量（FLOPs）** | $\approx 2 \cdot \text{num\_tokens} \cdot \text{num\_params}$ | — | 矩阵乘法乘加记为 2 FLOPs |
| **反向传播计算量（FLOPs）** | $\approx 4 \cdot \text{num\_tokens} \cdot \text{num\_params}$ | — | 梯度对激活($2$) + 梯度对权重($2$)，前向的 2 倍 |
| **前向 + 反向总计算量** | $\approx 6 \cdot \text{num\_tokens} \cdot \text{num\_params}$ | — | 标准 $6ND$ 经验估算公式 |

### Transformer 参数量逐模块拆解表

| 模块组成 | 子层明细 | 参数量公式 | 备注 |
| :--- | :--- | :--- | :--- |
| **Attention 模块** | QKV 投影（$3h^2$）+ Output 投影（$h^2$） | $4h^2$ | 标准 MHA 估算（GQA 会略减少 KV 参数） |
| **MLP 模块（含 GLU / SwiGLU）** | Gate + Up（$2 \times h \times 4h = 8h^2$）+ Down（$4h \times h = 4h^2$） | $12h^2$ | 若不含 GLU，为 $h\times 4h + 4h\times h = 8h^2$ |
| **单个 Transformer Block** | Attention + MLP | **$16h^2$**（含 GLU） / **$12h^2$**（无 GLU） | 现代 LLM（Llama/Qwen 等）普遍采用 GLU 变体 |
| **模型主体（$L$ 层）** | $\text{num\_layers}$ 个 Block 堆叠 | $16h^2 \cdot \text{num\_layers}$ | 主体参数占比通常超过 90% |
| **词表与位置附加参数** | Input Emb + LM Head + Pos Emb | $\text{vocab\_size}\cdot h \times (1\text{ 或 }2) + \text{max\_seq\_len}\cdot h$ | 若权重共享则只计 1 份；RoPE 无可学习位置参数 |

<div markdown=1 class="formula-card">
<p class="box-label">公式补充 · 计入 Attention 二次项的精确 FLOPs</p>

上述 $6 \cdot \text{num\_tokens} \cdot \text{num\_params}$ 仅包含线性投影开销。若考虑自注意力机制 $QK^\top$ 与 $\text{Attn}\cdot V$ 随序列长度呈平方增长的计算量，单条序列完整前向 + 反向的更精确公式为：

$$\text{FLOPs}_{\text{fwd+bwd}} = 6 \cdot \text{seq\_len} \cdot \text{num\_params} + 12 \cdot \text{num\_layers} \cdot h \cdot \text{seq\_len}^2$$

将第二项与第一项（$\approx 96 \cdot \text{num\_layers} \cdot h^2 \cdot \text{seq\_len}$）做比，可得比值为 $\frac{\text{seq\_len}}{8h}$：
* 当 $\text{seq\_len} \ll 8h$（常规短/中序列训练）时，线性层占绝对主导，可直接忽略二次项以简化通信重叠分析；
* 当进入超长上下文（如 $\text{seq\_len} \ge 32\text{k} \sim 128\text{k}$）时，Attention 二次项不可忽略（参见 Part 4 上下文并行）。

</div>

---

## <span class="step-badge">05</span> 附录 A3：计算与通信重叠的完整数学推导

本节利用 A2 的规模公式与 [NCCL 官方总线带宽（Bus Bandwidth）公式](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#summary)，对 **DP（ZeRO-0）、ZeRO-3（FSDP）、TP 与 PP** 四种并行策略推导通信能否被计算完全掩盖的充要条件：

$$\frac{t_{\text{comm}}}{t_{\text{compute}}} \leq 1$$

<div markdown=1 class="intuition-box">
<p class="box-label">符号与单位统一说明（避免 2 倍因子踩坑）</p>

* $\text{peak\_flops}$：单卡有效峰值算力（FLOP/s）。
* $\text{peak\_bw}$：单卡互连有效带宽。**注意单位一致性**：原文推导将 $\text{peak\_bw}$ 直接写作**与参数/激活同单位（elements/s）**（例如 BF16 2 字节/元素下，900 GB/s 的单向/双向带宽换算为 elements/s 需除以 $b=2$）。若你在工程计算中习惯将 $\text{peak\_bw}$ 代入 **Bytes/s**，只需在下列每个 $t_{\text{comm}}$ 分子上显式乘以元素字节数 $b$（BF16 取 $b=2$，FP32 取 $b=4$）即可。
* **NCCL Ring 算法通信时间因子**：
  * AllReduce：$t = \frac{\text{size}}{\text{peak\_bw}} \cdot \frac{2(N-1)}{N}$
  * AllGather / ReduceScatter：$t = \frac{\text{size}}{\text{peak\_bw}} \cdot \frac{N-1}{N}$
  * 点对点 P2P（Send/Recv）：$t = \frac{\text{size}}{\text{peak\_bw}}$

</div>

### A3.1 数据并行（DP / ZeRO-0）重叠推导

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · DP（ZeRO-0）反向梯度 AllReduce 重叠</p>

1. **通信量与单桶通信时间**：需要同步的梯度总量等于模型总参数量 $\text{num\_params} \approx \text{num\_layers} \cdot 16h^2$。反向传播期间按桶（默认 25 MB）发起 Ring AllReduce，单桶耗时：

$$t_{\text{comm\_bucket}} = \frac{\text{bucket\_size} \cdot 2(\text{DP}-1)}{\text{DP} \cdot \text{peak\_bw}}$$

将所有桶累加（$\sum \text{bucket\_size} = \text{num\_params}$），覆盖整轮反向传播的总通信时间为：

$$t_{\text{comm}} = \frac{\text{num\_params} \cdot 2(\text{DP}-1)}{\text{DP} \cdot \text{peak\_bw}}$$

2. **反向传播计算时间**（每卡处理 $\text{num\_tokens} = \text{gas} \cdot \text{mbs} \cdot \text{seq\_len}$ 个 token）：

$$t_{\text{compute}} = \frac{4 \cdot \text{num\_tokens} \cdot \text{num\_params}}{\text{peak\_flops}}$$

3. **逐行作比与化简**（分子、分母同含 $\text{num\_params}$，直接消去）：

$$\frac{t_{\text{comm}}}{t_{\text{compute}}} = \frac{\dfrac{\text{num\_params} \cdot 2(\text{DP}-1)}{\text{DP} \cdot \text{peak\_bw}}}{\dfrac{4 \cdot \text{num\_tokens} \cdot \text{num\_params}}{\text{peak\_flops}}} = \frac{2 \cdot \text{num\_params}}{4 \cdot \text{num\_tokens} \cdot \text{num\_params}} \cdot \frac{\text{DP}-1}{\text{DP}} \cdot \frac{\text{peak\_flops}}{\text{peak\_bw}}$$

化简后得到严格的重叠判据（按元素带宽计；若 $\text{peak\_bw}$ 为 Bytes/s 则分子乘 $b$）：

$$\frac{t_{\text{comm}}}{t_{\text{compute}}} = \frac{1}{2 \cdot \text{num\_tokens}} \cdot \frac{\text{DP}-1}{\text{DP}} \cdot \frac{\text{peak\_flops}}{\text{peak\_bw}} \leq 1$$

> **勘误备注**：原版博客正文在此处笔误多写了一个未约去的分子 $\text{num\_params}$（写作 $\frac{\text{num\_params}}{2\cdot\text{num\_tokens}}\cdots$）。实际上，总通信量与总计算量均线性正比于 $\text{num\_params}$，作比时必然消去——这意味着 **DP 通信重叠只取决于单卡每步处理的 Token 总数 $\text{num\_tokens}$ 与硬件算力/带宽比，而与模型参数量大小无关**。增大梯度累积步数（$\text{gas}$）或 $\text{mbs}$ 可直接降低通信占比。

</div>

### A3.2 ZeRO-3（FSDP）重叠推导

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · ZeRO-3（FSDP）逐层参数 AllGather 重叠</p>

1. **单层通信模式**（每层 Transformer Block 含 $16h^2$ 参数，均匀分片到 $\text{DP}$ 张卡，每卡存 $16h^2/\text{DP}$）：
   * **前向传播**：参数 AllGather（每卡贡献分片 $16h^2/\text{DP}$）。
   * **反向传播**：参数 AllGather（重取权重）+ 梯度 ReduceScatter（归约分片），共 $2 \times 16h^2/\text{DP}$。
   * **单层总分片通信量**：$3 \cdot 16h^2/\text{DP}$；**全模型总计**：$3 \cdot \text{num\_layers} \cdot 16h^2/\text{DP}$。

2. **单次前向 AllGather 通信时间**（重建整层 $16h^2$ 参数，每卡需从其余 $\text{DP}-1$ 张卡收集分片）：

$$t_{\text{comm}} = 16h^2 \cdot \frac{\text{DP}-1}{\text{DP} \cdot \text{peak\_bw}}$$

3. **单个解码器层的前向计算时间**（注意：ZeRO-3 在每个微批次前向都要逐层预取，无法靠梯度累积摊薄前向 AllGather，故此处 Token 数为单个微批次 $\text{seq\_len}\cdot\text{mbs}$）：

$$t_{\text{compute}} = \frac{2 \cdot (\text{seq\_len} \cdot \text{mbs}) \cdot 16h^2}{\text{peak\_flops}} = \frac{32 \cdot \text{seq\_len} \cdot \text{mbs} \cdot h^2}{\text{peak\_flops}}$$

4. **逐行作比与化简**（分子 $16h^2$ 与分母 $32h^2$ 约分得到 $\frac{1}{2}$）：

$$\frac{t_{\text{comm}}}{t_{\text{compute}}} = \frac{16h^2 \cdot \dfrac{\text{DP}-1}{\text{DP} \cdot \text{peak\_bw}}}{\dfrac{32 \cdot \text{seq\_len} \cdot \text{mbs} \cdot h^2}{\text{peak\_flops}}} = \frac{16h^2}{32h^2 \cdot \text{seq\_len} \cdot \text{mbs}} \cdot \frac{\text{DP}-1}{\text{DP}} \cdot \frac{\text{peak\_flops}}{\text{peak\_bw}}$$

$$\frac{t_{\text{comm}}}{t_{\text{compute}}} = \frac{1}{2 \cdot \text{seq\_len} \cdot \text{mbs}} \cdot \frac{\text{DP}-1}{\text{DP}} \cdot \frac{\text{peak\_flops}}{\text{peak\_bw}} \leq 1$$

**物理直觉**：只要满足上式，下一层的参数预取 AllGather 就能完全隐藏在当前层的前向计算中；但与 ZeRO-0 不同，这里分母是**单微批次 Token 数** $\text{seq\_len}\cdot\text{mbs}$（而非累积总 Token 数），因此 ZeRO-3 需要足够大的 $\text{mbs}\cdot\text{seq\_len}$ 或高带宽互连。

</div>

### A3.3 张量并行（TP + SP）重叠推导

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · TP 激活 AllGather 与线性层计算重叠</p>

1. **单层通信模式**（TP + 序列并行下，每层含 2 个列并行线性层和 2 个行并行线性层）：
   * 每个列并行线性层：前向 AllGather 激活（每卡分片 $\text{seq}\cdot\text{mbs}\cdot h/\text{TP}$），反向 ReduceScatter 梯度（同规模）。
   * 每个行并行线性层：前向 ReduceScatter，反向 AllGather（正好相反）。
   * **单层块总计**：$4\text{ 个线性层} \times 2\text{（前反向）} = 8 \cdot \text{seq}\cdot\text{mbs}\cdot h/\text{TP}$；**全模型总计**：$8 \cdot \text{num\_layers} \cdot \text{seq}\cdot\text{mbs}\cdot h/\text{TP}$。

2. **单次激活 AllGather 通信时间**（重建完整激活张量 $\text{seq}\cdot\text{mbs}\cdot h$）：

$$t_{\text{comm}} = \frac{\text{seq} \cdot \text{mbs} \cdot h \cdot (\text{TP}-1)}{\text{TP} \cdot \text{peak\_bw}}$$

3. **下一个线性层的计算时间**（原始权重参数量为 $h^2$，切分到 $\text{TP}$ 张卡上后每卡执行 $h^2/\text{TP}$ 参数的前向计算）：

$$t_{\text{compute}} = \frac{2 \cdot (\text{seq} \cdot \text{mbs}) \cdot (h^2 / \text{TP})}{\text{peak\_flops}} = \frac{2 \cdot \text{seq} \cdot \text{mbs} \cdot h^2}{\text{TP} \cdot \text{peak\_flops}}$$

4. **逐行作比与化简**（将分子分母中的 $\text{seq} \cdot \text{mbs} \cdot h / \text{TP}$ 整体约去）：

$$\frac{t_{\text{comm}}}{t_{\text{compute}}} = \frac{\dfrac{\text{seq} \cdot \text{mbs} \cdot h \cdot (\text{TP}-1)}{\text{TP} \cdot \text{peak\_bw}}}{\dfrac{2 \cdot \text{seq} \cdot \text{mbs} \cdot h^2}{\text{TP} \cdot \text{peak\_flops}}} = \frac{\text{TP}-1}{2h} \cdot \frac{\text{peak\_flops}}{\text{peak\_bw}} \leq 1$$

**关键洞察**：TP 重叠判据**与序列长度 $\text{seq}$ 和批次大小 $\text{mbs}$ 完全无关**！它只取决于隐藏维度 $h$、张量并行度 $\text{TP}$ 以及硬件的算力/带宽比——这就是为什么模型越宽（$h$ 越大）越适合开大 TP，而一旦跨节点导致 $\text{peak\_bw}$ 骤降（NVLink → IB），比值会瞬间远超 1，因此 TP 几乎必须严格限制在单节点（$\text{TP} \le 8$）内！

</div>

### A3.4 流水线并行（PP）重叠推导

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · PP 跨阶段 P2P 通信重叠</p>

1. **微批次 P2P 通信量**：
   * 前向（收 + 发激活）：$2 \cdot \text{seq} \cdot \text{mbs} \cdot h$
   * 反向（收 + 发梯度）：$2 \cdot \text{seq} \cdot \text{mbs} \cdot h$
   * 单微批次合计：$4 \cdot \text{seq} \cdot \text{mbs} \cdot h$；经过 $\text{gas}$ 步梯度累积总计：$4 \cdot \text{gas} \cdot \text{seq} \cdot \text{mbs} \cdot h$。

2. **单次 P2P 传输时间**：

$$t_{\text{comm}} = \frac{\text{seq} \cdot \text{mbs} \cdot h}{\text{peak\_bw}}$$

3. **下一个流水线阶段的计算时间**（设该阶段包含 $L_{\text{next}} = \text{num\_layers\_in\_next\_pp}$ 个 Transformer Block，每层 $16h^2$ 参数）：

$$t_{\text{compute}} = \frac{2 \cdot (\text{seq} \cdot \text{mbs}) \cdot (16h^2 \cdot L_{\text{next}})}{\text{peak\_flops}} = \frac{32 \cdot \text{seq} \cdot \text{mbs} \cdot h^2 \cdot L_{\text{next}}}{\text{peak\_flops}}$$

4. **逐行作比与化简**（将分子分母中的 $\text{seq} \cdot \text{mbs} \cdot h$ 约去）：

$$\frac{t_{\text{comm}}}{t_{\text{compute}}} = \frac{\dfrac{\text{seq} \cdot \text{mbs} \cdot h}{\text{peak\_bw}}}{\dfrac{32 \cdot \text{seq} \cdot \text{mbs} \cdot h^2 \cdot L_{\text{next}}}{\text{peak\_flops}}} = \frac{\text{peak\_flops}}{32 \cdot h \cdot \text{num\_layers\_in\_next\_pp} \cdot \text{peak\_bw}} \leq 1$$

**关键洞察**：与 TP 相同，PP 的通信重叠比值也**与序列长度和批次大小无关**；但由于分母中同时存在系数 $32$、隐藏维度 $h$ 以及单阶段层数 $L_{\text{next}}$，其比值比 TP 小一到两个数量级——这从数学上解释了为什么 **PP 的通信极易掩盖，非常适合跨越低带宽的节点间网络部署**。

</div>

### 四大并行策略重叠判据全景对比

| 并行策略 | 核心通信原语 | 掩盖计算窗口 | 重叠判据（$\le 1$ 可完全隐藏，按元素带宽计） | 决定性杠杆（独立变量） | 集群拓扑落位建议 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DP（ZeRO-0）** | 分桶 AllReduce（梯度） | 整轮反向传播 | $\dfrac{1}{2 \cdot \text{num\_tokens}} \cdot \dfrac{\text{DP}-1}{\text{DP}} \cdot \dfrac{\text{peak\_flops}}{\text{peak\_bw}}$ | 单卡每步总 Token 数（$\text{gas}\cdot\text{mbs}\cdot\text{seq}$） | 跨节点（依赖大全局批次摊薄） |
| **ZeRO-3（FSDP）** | 逐层 AllGather / ReduceScatter | 单层前向 / 反向 | $\dfrac{1}{2 \cdot \text{seq\_len} \cdot \text{mbs}} \cdot \dfrac{\text{DP}-1}{\text{DP}} \cdot \dfrac{\text{peak\_flops}}{\text{peak\_bw}}$ | 单微批次 Token 数（$\text{mbs}\cdot\text{seq}$） | 节点内优先；跨节点需足够大 $\text{mbs}\cdot\text{seq}$ |
| **TP（+ SP）** | 逐线性层 AllGather / ReduceScatter | 单个切分线性层 | $\dfrac{\text{TP}-1}{2h} \cdot \dfrac{\text{peak\_flops}}{\text{peak\_bw}}$ | 隐藏维度 $h$、并行度 $\text{TP}$、互连带宽 | **严格限制在单节点 NVLink 内**（$\text{TP}\le 8$） |
| **PP** | 阶段间 P2P Send/Recv | 下一 Stage 全部层 | $\dfrac{1}{32 \cdot h \cdot L_{\text{next}}} \cdot \dfrac{\text{peak\_flops}}{\text{peak\_bw}}$ | 隐藏维度 $h$、每阶段层数 $L_{\text{next}}$ | **最适合跨节点**（通信极易隐藏，瓶颈在气泡） |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>遇到通信瓶颈时，直接套用上表判断「调什么参数有效」：DP/ZeRO-3 瓶颈靠增大有效批次或单微批次 Token 数缓解；TP 瓶颈无法靠调大 Batch Size 或序列长度消除，只能靠减小 TP 度数或提升互连带宽（切回单机 NVLink）；PP 的带宽压力最小，跨机扩展时只需权衡微批次数以压低流水线气泡。</p>

---

## <span class="step-badge">06</span> 参考文献索引与引用格式

### 里程碑式大语言模型扩展论文

* [**Megatron-LM**](https://arxiv.org/abs/1909.08053) — 提出张量并行与高效 LLM 模型并行技术。
* [**Megatron-Turing NLG 530B**](https://developer.nvidia.com/blog/using-deepspeed-and-megatron-to-train-megatron-turing-nlg-530b-the-worlds-largest-and-most-powerful-generative-language-model/) — 结合 DeepSpeed 与 Megatron-LM 训练 530B 模型。
* [**PaLM**](https://arxiv.org/abs/2204.02311) — Google Pathways 语言模型与大规模多任务推理。
* [**Gemini**](https://arxiv.org/abs/2312.11805) — Google 原生多模态模型架构（文本/图像/音频/视频）。
* [**Llama 3**](https://arxiv.org/abs/2407.21783) — *The Llama 3 Herd of Models*（4D 并行与 16k H100 集群实践）。
* [**DeepSeek-V3**](https://arxiv.org/abs/2412.19437v1) — DeepSeek-V3 模型架构、DualPipe 与 FP8 训练报告。

### 训练框架

* [**Nanotron**](https://github.com/huggingface/nanotron) — Hugging Face 开源多维并行 LLM 训练框架。
* [**Megatron-LM**](https://github.com/NVIDIA/Megatron-LM) — NVIDIA 开源大规模 Transformer 训练框架。
* [**DeepSpeed**](https://www.deepspeed.ai/) — 微软深度学习优化库（ZeRO 各阶段与多维并行）。
* [**FairScale**](https://github.com/facebookresearch/fairscale/tree/main) — PyTorch 大规模并行与显存优化扩展库。
* [**ColossalAI**](https://colossalai.org/) — 集成多种并行与优化技术的大模型训练系统。
* [**torchtitan**](https://github.com/pytorch/torchtitan) — PyTorch 原生大模型训练参考库。
* [**GPT-NeoX**](https://github.com/EleutherAI/gpt-neox) — EleutherAI 训练框架（用于训练 GPT-NeoX-20B）。
* [**LitGPT**](https://github.com/Lightning-AI/litgpt) — Lightning AI 注重可复现性的前沿开源 LLM 实现。
* [**DiLoCo**](https://github.com/PrimeIntellect-ai/OpenDiLoCo) — 跨分布式集群低通信训练语言模型的开源实现。
* [**torchgpipe**](https://github.com/kakaobrain/torchgpipe) — PyTorch 中的 GPipe 流水线并行实现。
* [**OSLO**](https://github.com/EleutherAI/oslo) — Open Source for Large-scale Optimization。

### 调试与性能剖析

* [**Speed profiling**](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) — PyTorch 官方 Profiler 性能瓶颈分析教程。
* [**Memory profiling**](https://pytorch.org/blog/understanding-gpu-memory-1/) — 深入理解与优化 PyTorch GPU 显存使用指南。
* [**Memory profiling walkthrough on a simple example**](https://huggingface.co/blog/train_memory) — 基于简明示例可视化剖析 PyTorch 显存。
* [**TensorBoard Profiler Tutorial**](https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html) — TensorBoard PyTorch 性能剖析工具教程。

### 分布式训练技术

* [**Data parallelism**](https://siboehm.com/articles/22/data-parallel-training) — 深度学习数据并行训练系统详解。
* [**ZeRO**](https://arxiv.org/abs/1910.02054) — 零冗余优化器（Zero Redundancy Optimizer）原论文。
* [**FSDP**](https://arxiv.org/abs/2304.11277) — PyTorch 全分片数据并行论文与实现。
* [**Tensor and Sequence Parallelism + Selective Recomputation**](https://arxiv.org/abs/2205.05198) — 张量并行、序列并行与选择性激活重计算。
* [**Pipeline parallelism**](https://developer.nvidia.com/blog/scaling-language-model-training-to-a-trillion-parameters-using-megatron/#pipeline_parallelism) — NVIDIA 万亿参数级流水线并行实现指南。
* [**Breadth-First Pipeline Parallelism**](https://arxiv.org/abs/2211.05953) — 广度优先及各类 PP 调度策略深度讨论。
* [**All-reduce**](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/) — Ring AllReduce 算法详尽图解与解析。
* [**Ring-flash-attention**](https://github.com/zhuzilin/ring-flash-attention) — Ring Attention 与 FlashAttention 融合的高效实现。
* [**Ring attention tutorial**](https://coconut-mode.com/posts/ring-attention/) — Ring Attention 概念与代码教程。
* [**ZeRO and 3D**](https://www.deepspeed.ai/tutorials/large-models-w-deepspeed/#understanding-performance-tradeoff-between-zero-and-3d-parallelism) — DeepSpeed 关于 ZeRO 与 3D 并行权衡分析。
* [**Mixed precision training**](https://arxiv.org/abs/1710.03740) — 混合精度训练奠基论文。
* [**Visualizing 6D Mesh Parallelism**](https://main-horse.github.io/posts/visualizing-6d/) — 可视化解析 6D 并行网格中的集合通信。

### 硬件与集群

* [**Fire-Flyer — 万卡 PCIe 芯片集群**](https://www.arxiv.org/abs/2408.14158) — DeepSeek 万卡 PCIe GPU 集群设计报告。
* [**Meta's 24k H100 Pods**](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/) — Meta 2.4 万卡 H100 AI 基础设施架构详解。
* [**SemiAnalysis — 100k H100 cluster**](https://www.semianalysis.com/p/100000-h100-clusters-power-network) — 十万卡 H100 集群电力、网络与基础设施分析。
* [**Modal GPU Glossary**](https://modal.com/gpu-glossary/readme) — 面向工程师的 CUDA 与 GPU 硬件术语表。

### 其他推荐资源

* [**Stas Bekman's Handbook**](https://github.com/stas00/ml-engineering) — LLM 训练工程实战百科全书。
* [**BLOOM training chronicles**](https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/chronicles.md) — BLOOM-176B 完整训练日志与故障实录。
* [**OPT logbook**](https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/chronicles/OPT175B_Logbook.pdf) — Meta OPT-175B 训练过程详细记录。
* [**Harm's law for training smol models longer**](https://www.harmdevries.com/post/model-size-vs-compute-overhead/) — 小模型长训练与计算开销关系研究。
* [**Harm's blog for long context**](https://www.harmdevries.com/post/context-length/) — 长上下文训练的数据与算力成本分析。
* [**GPU Mode**](https://www.youtube.com/@GPUMODE/videos) — GPU 底层内核与性能工程社区视频。
* [**EleutherAI YouTube 频道**](https://youtube.com/playlist?list=PLvtrkEledFjqOLuDB_9FWL3dgivYqc6-3&si=fKWPotx8BflLAUkf) — ML 可扩展性与性能论文研读组。
* [**Google JAX Scaling Book**](https://jax-ml.github.io/scaling-book/) — *How to Scale Your Model*（TPU/XLA 视角扩展指南）。
* [**@fvsmassa & @TimDarcet FSDP**](https://github.com/facebookresearch/capi/blob/main/fsdp.py) — 约 500 行代码的独立 FSDP 极简实现。
* [**thonking.ai**](https://www.thonking.ai/) — Horace He 经典博客（*Making GPUs go BRRR...*）。
* [**Aleksa's ELI5 Flash Attention**](https://gordicaleksa.medium.com/eli5-flash-attention-5c44017022ad) — FlashAttention 直观原理解析。
* [**TunibAI's 3D parallelism tutorial**](https://github.com/tunib-ai/large-scale-lm-tutorials) — PyTorch 大规模语言模型 3D 并行教程。

### 学术引用（Citation）

```text
Tazi et al., "The Ultra-Scale Playbook: Training LLMs on GPU Clusters", 2025.
```

```bibtex
@misc{ultrascale_playbook,
      title={The Ultra-Scale Playbook: Training LLMs on GPU Clusters},
      author={Nouamane Tazi, Ferdinand Mom, Haojun Zhao, Phuc Nguyen, Mohamed Mekkouri, Leandro Werra, Thomas Wolf},
      year={2025},
}
```
