<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · GPU 计算与存储层级</div>
    <p>SM → Warp（32 线程 SIMD）→ Thread；Registers → SMEM/L1 → L2 → HBM，带宽相差超两个数量级。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 访存与融合优化</div>
    <p>内存合并（10× 提速）、共享内存 Tiling（全局访存降为 1/T）、线程粗化与算子融合（2K → 2 次 HBM 读写）。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · FlashAttention 1–3</div>
    <p>SRAM 分块 + Online Softmax 递推，消除 S/P 矩阵物化，激活显存 O(S²) → O(S)，全面主导精确注意力计算。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 混合精度与 FP8</div>
    <p>解析 FP32/FP16/BF16/FP8(E4M3, E5M2) 比特布局与机器精度，掌握动态分块量化缩放与 H100 2× FLOPS 释放路径。</p>
  </div>
</div>

前七章围绕分布式集群视角拆解了 5D 并行策略；本章将视角彻底下沉至**单张 GPU 硅片内部**，沿着**硬件微架构 → CUDA/Triton Kernel 调优 → 算子融合与 FlashAttention → 混合精度与 FP8 数值表示**四条主线，揭示榨干硬件理论算力（TFLOPS）与显存带宽（TB/s）的底层工程机制。

---

## <span class="step-badge">01</span> GPU 硬件计算与存储层级

现代 GPU（以 NVIDIA H100 为代表）的性能设计遵循一条核心物理铁律：**计算单元极度廉价且密集，而跨越芯片边界的数据搬运（HBM 访存）极其昂贵且缓慢**。所有底层优化本质上都在做同一件事——让数据尽可能停留在离算术单元最近的片上高速存储中，同时保持所有计算管线满载。

![NVIDIA GPU 计算架构层级示意：SM（流式多处理器）与核心阵列](assets/images/diving_primergpu.svg)

![GPU 存储层级结构：寄存器、共享内存 / L1 缓存、L2 缓存与全局显存](assets/images/diving_primergpu2.svg)

### 硬件执行层级与存储层级对照

| 层级维度 | 组成实体 | H100 典型规格 / 作用域 | 关键工程约束 |
| :--- | :--- | :--- | :--- |
| **计算层级 · 芯片级** | GPU / Grid | 132 个 SM，总计 16,896 个核心 + 528 个 Tensor Core | 一个 Kernel 启动对应一个 Grid，包含成千上万个 Block |
| **计算层级 · 块级** | Thread Block → 单个 SM | 常见 128 / 256 / 512 线程；整体绑定至单个 SM | 受 SM 寄存器总量与 SMEM 容量限制，超额 Block 排队等待 |
| **计算层级 · 调度级** | Warp（线程束） | 固定 32 个线程，SIMD 锁步执行 | 硬件最小调度与指令发射单元，分支不同会触发串行化 |
| **存储层级 · 极速片上** | Registers（寄存器） | 归单个线程私有（~1 周期延迟，最高片上带宽） | 单线程消耗寄存器过多会直接压低 SM 活跃 Warp 数（Occupancy） |
| **存储层级 · 块内共享** | Shared Memory (SMEM) / L1 | 归同一 SM / Block 内所有线程共享（H100 单 SM 可配至 228 KB，~20–30 周期） | 显式软件可控缓存，是 Tiling 与 FlashAttention 的核心舞台 |
| **存储层级 · 片上全局** | L2 Cache | 跨所有 SM 共享（H100 为 50 MB） | 硬件自动管理，缓冲跨 Block 的数据复用 |
| **存储层级 · 片外主存** | Global Memory（HBM） | 80 GB（H100 SXM 带宽 3.35 TB/s，延迟 ~400–600 周期） | 容量最大但相对算力最慢，是绝大多数 LLM 算子的首要瓶颈 |

### Host/Device 协同执行与线程全局索引映射

GPU 程序由运行在 CPU 上的 **Host Code**（负责 `cudaMalloc`、`cudaMemcpy` 与 Kernel 启动）和运行在 GPU 上的 **Device Kernel**（编译为 **PTX** 虚拟汇编并在 SM 上并行执行）两部分组成。

```cuda
// Host Code：分配设备显存、拷贝数据、配置 Grid/Block 并启动 Kernel
void vecAdd(float* h_A, float* h_B, float* h_C, int N) {
    int size = N * sizeof(float);
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    VecAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
}

// Device Code：每个线程根据自身在 Grid/Block 中的坐标定位唯一数据元素
__global__ void VecAdd(float* A, float* B, float* C, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}
```

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 线程全局 ID 与 Warp 归属映射</p>

1. **一维 Grid 向上取整块数**：为了覆盖全部 $N$ 个元素，给定每块线程数 $B = \text{threadsPerBlock}$，所需总块数为：

$$
G = \left\lceil \frac{N}{B} \right\rceil = \left\lfloor \frac{N + B - 1}{B} \right\rfloor
$$

2. **线程全局线性索引与边界守卫**：第 $\text{blockIdx.x}$ 个 Block 内的第 $\text{threadIdx.x}$ 个线程处理的全局元素下标为 $i = B \cdot \text{blockIdx.x} + \text{threadIdx.x}$。由于最后一个 Block 中可能存在满足 $i \ge N$ 的多余线程，必须添加 `if (i < N)` 防止越界读写。

3. **二维 Block 到 Warp 的硬件线性化规则**：对于形状为 $(\text{blockDim.x}, \text{blockDim.y})$ 的二维 Block，CUDA 硬件按照**`threadIdx.x` 变化最快**的规则展平为一维局部 ID：

$$
\text{tid}_{\text{linear}} = \text{threadIdx.y} \cdot \text{blockDim.x} + \text{threadIdx.x}, \qquad \text{warp\_id} = \left\lfloor \frac{\text{tid}_{\text{linear}}}{32} \right\rfloor
$$

因此，同一个 Warp 中的 32 个线程必然具有**连续递增的 `threadIdx.x`**。这一硬件映射规则直接决定了下文内存合并（Memory Coalescing）的成败。
</div>

---

## <span class="step-badge">02</span> Kernel 演进阶梯与四大 CUDA 底层优化

面对需要加速的新算子，工程实践中应遵循**自顶向下、逐级下沉**的优化路径，而非一上来就手写汇编级 CUDA：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>Level 1–2：PyTorch → <code>torch.compile</code></h4>
    <ul>
      <li><strong>PyTorch Eager</strong>：开发最快，但每个算子独立启动一次 Kernel，中间张量频繁落地 HBM。</li>
      <li><strong><code>@torch.compile</code></strong>：加一行装饰器即可由 TorchInductor 自动融合并生成高效 Triton Kernel，零心智负担获得数倍提速。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>Level 3–4：Triton → CUDA</h4>
    <ul>
      <li><strong>Triton</strong>：面向 Block 级编程，可通过 <code>TORCH_LOGS="output_code"</code> 导出编译产物作为调优起点；但无法精细控制 SM 内部 SMEM 排布与 Warp 级调度。</li>
      <li><strong>CUDA</strong>：门槛最高、灵活性极致，可直接操控合并访存、SMEM Tiling、Warp 级指令与 Tensor Core 异步流水线。</li>
    </ul>
  </div>
</div>

### 实例：从 `@torch.compile` 一步导出并改写 Triton Kernel

以激活函数 **ELU** 为例：

$$
\text{ELU}(x) = \begin{cases} e^x - 1 & \text{if } x < 0 \\ x & \text{if } x \geq 0 \end{cases}
$$

仅需在标准 PyTorch 函数上方添加 `@torch.compile`，并通过 `export TORCH_LOGS="output_code"` 即可捕获自动生成的 Triton Kernel，经变量重命名与注释整理后得到生产级自定义 Kernel：

```python
# 1. PyTorch + @torch.compile 入口
@torch.compile
def elu(x, alpha=1.0):
    return torch.where(x < 0, alpha * (torch.exp(x) - 1), x)
```

```python
# 2. 基于 TORCH_LOGS="output_code" 导出产物重构的高可读性 Triton Kernel
@triton.jit
def elu_kernel(input_ptr, output_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_indices = block_start + tl.arange(0, BLOCK_SIZE)[:]
    valid_mask = block_indices < num_elements

    input_values = tl.load(input_ptr + block_indices, valid_mask)
    negative_mask = input_values < 0.0
    shifted_exp_values = tl.math.exp(input_values) - 1.0
    output_values = tl.where(negative_mask, shifted_exp_values, input_values)

    tl.store(output_ptr + block_indices, output_values, valid_mask)
```

![普通 PyTorch 实现与 @torch.compile 自动编译版本的 ELU 性能对比（N 为列数）](assets/images/torch-compile-triton.png)

![独立 Triton Kernel 与 PyTorch 及 @torch.compile 的 ELU 性能基准对比](assets/images/torch-compile-triton-kernel.png)

---

### CUDA 底层优化 ①：内存合并（Memory Coalescing）

GPU 全局显存由 **DRAM** 构成，其物理读取以**连续突发（Burst）**为单位（典型缓存行 / 扇区粒度为 32 B 或 128 B）。当同一个 Warp 内的 32 个线程在同周期访问连续内存地址（$M, M+1, \dots, M+31$）时，硬件将 32 路访存合并为一次 128 B 突发事务；反之，若地址存在跨步（Strided Access），硬件被迫发起最多 32 次独立内存事务，带宽利用率暴跌至 $1/32$。

![朴素 CUDA 矩阵乘法 Kernel 的线程网格与矩阵元素访问示意](assets/images/memorycoalescing.png)

![Nsight Compute（ncu）剖析朴素矩阵乘法：极低的显存吞吐量报告](assets/images/memorycoalescing2.png)

![Nsight Compute（ncu）剖析朴素矩阵乘法：非合并全局内存访问告警](assets/images/memorycoalescing3.png)

![行主序（Row-Major）矩阵在物理显存中的线性排布示意](assets/images/memorycoalescing4.png)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 为什么改写 (x, y) 坐标映射能立刻提速 10 倍？</p>

设矩阵 $A \in \mathbb{R}^{M \times K}$、$B \in \mathbb{R}^{K \times N}$ 均按**行主序（Row-Major）**存储（`float` 占 4 B）。考察同一个 Warp 内两个相邻线程 $t_0$ 与 $t_1$（满足 $\text{threadIdx.x}$ 相差 1）：

1. **朴素 2D 映射**（`x = blockIdx.x * blockDim.x + threadIdx.x`, `y = blockIdx.y * blockDim.y + threadIdx.y`）：
   - 在内层循环第 $i$ 步，线程 $t_0=(0,0)$ 读取 `A[0*K + i]`，线程 $t_1=(1,0)$ 读取 `A[1*K + i]`。
   - **地址跨步（Stride）**为 $\Delta \text{addr}_A = 4K$ 字节（当 $K=4096$ 时相隔 16 KB！）。32 个线程落在 32 条完全不同的 DRAM 缓存行中，**合并效率仅 $4/128 = 3.125\%$**；写回 `C[x*N + y]` 同样跨步 $4N$ 字节。

2. **合并访存映射**（`x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE)`, `y = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE)`，取 `BLOCKSIZE = 32`）：
   - 同一 Warp 内 32 个线程的 `threadIdx.x / 32` 完全相同，即**共享同一行号 $x$**，而 `threadIdx.x % 32` 依次为 $0, 1, \dots, 31$（**连续列号 $y$**）。
   - 访问 $A$：全部 32 个线程读取同一个地址 `A[x*K + i]` $\Rightarrow$ 触发硬件 **Broadcast（单次读取广播给全 Warp）**；
   - 访问 $B$：32 个线程分别读取 `B[i*N + y_0 + 0..31]` $\Rightarrow$ 地址跨步 $\Delta \text{addr}_B = 4$ 字节，**32 × 4 B = 128 B 完美合并为 1 次缓存行事务**；
   - 写回 $C$：同样沿列方向连续写入 128 B，100% 合并。
</div>

```cuda
// 朴素版本：threadIdx.x 沿行变化，导致 A 与 C 跨步访存（非合并）
const uint x = blockIdx.x * blockDim.x + threadIdx.x;
const uint y = blockIdx.y * blockDim.y + threadIdx.y;

// 合并访存版本：同一 Warp 固定行 x，沿连续列 y 展开，显存吞吐量与耗时双双提升 ~10x
const int x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
const int y = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);
if (x < M && y < N) {
    float tmp = 0.0f;
    for (int i = 0; i < K; ++i) {
        tmp += A[x * K + i] * B[i * N + y];
    }
    C[x * N + y] = tmp;
}
```

![修复坐标映射实现内存合并后的 Nsight Compute 性能剖析结果：显存吞吐量提升约 10 倍](assets/images/memorycoalescing5.png)

---

### CUDA 底层优化 ②：共享内存分块（Tiling）

合并访存解决了“单次访存浪费带宽”的问题，但并没有减少**全局显存的总访问次数**：在朴素 GEMM 中，计算输出矩阵 $C$ 的每一个元素仍需从 HBM 读取 $2K$ 个浮点数。**Tiling** 的本质是利用 SM 内部高速的 **Shared Memory** 建立显式数据复用缓冲。

![利用共享内存实现分块（Tiling）矩阵乘法的数据加载与复用示意](assets/images/tiling.png)

```cuda
// 正方形分块（TILE_SIZE x TILE_SIZE）矩阵乘法核心循环
A += blockRow * TILE_SIZE * K;
B += blockCol * TILE_SIZE;
C += blockRow * TILE_SIZE * N + blockCol * TILE_SIZE;

float sum = 0.0f;
for (int tileIdx = 0; tileIdx < K; tileIdx += TILE_SIZE) {
    // 1. 全 Block 线程协作从 HBM 合并搬运当前 Tile 至高速 SMEM
    sharedA[localRow * TILE_SIZE + localCol] = A[localRow * K + localCol];
    sharedB[localRow * TILE_SIZE + localCol] = B[localRow * N + localCol];
    __syncthreads(); // 屏障 1：确保所有线程写完 SMEM 后再开始读

    A += TILE_SIZE;
    B += TILE_SIZE * N;

    // 2. 在片上 SMEM 完成当前 Tile 的局部点积累加
    for (int i = 0; i < TILE_SIZE; ++i) {
        sum += sharedA[localRow * TILE_SIZE + i] * sharedB[i * TILE_SIZE + localCol];
    }
    __syncthreads(); // 屏障 2：确保所有线程算完再进入下一轮覆盖 SMEM
}
C[localRow * N + localCol] = sum;
```

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · Tiling 如何将全局显存流量压缩至 1/T？</p>

设分块边长为 $T = \text{TILE\_SIZE}$，单个 Block 负责计算 $T \times T$ 块输出矩阵 $C$：

- **无 Tiling 时**：$T^2$ 个线程各自独立读取 $A$ 的一行（$K$ 元素）与 $B$ 的一列（$K$ 元素），该 Block 触发的全局显存读取总量为：

$$
\text{Loads}_{\text{naive}} = T^2 \cdot 2K
$$

- **启用 Tiling 后**：沿 $K$ 维共执行 $K / T$ 轮外层循环。每轮中，$T^2$ 个线程协作只加载 $1$ 个 $T \times T$ 的 `sharedA` 与 $1$ 个 $T \times T$ 的 `sharedB`（合计 $2T^2$ 个元素），之后在 SMEM 中复用 $T$ 次。该 Block 的全局显存读取总量为：

$$
\text{Loads}_{\text{tiled}} = \frac{K}{T} \cdot 2T^2 = 2KT = \frac{1}{T}\,\text{Loads}_{\text{naive}}
$$

- **算术强度（Arithmetic Intensity）跃升**：总浮点计算量为 $2 T^2 K$ FLOPs，字节流量（FP32）为 $4 \cdot 2KT = 8KT$ Bytes，算术强度从未分块时的 $0.25\text{ FLOP/B}$ 提升 $T$ 倍至 $T/4\text{ FLOP/B}$。实测中，仅引入单级 SMEM Tiling 就让显存吞吐升至 **410 GB/s**、执行时间再降 **~43%**（达 **~6.6 TFLOPs**）。
</div>

---

### CUDA 底层优化 ③ & ④：线程粗化与最小化控制分歧

启用 SMEM Tiling 后，使用 `ncu` 观测 **Warp Stall Reasons**，瓶颈立刻从全局显存转移到了片上共享内存指令管线：

![Nsight Compute 中的 Warp 停顿原因（Warp Stall Reasons）剖析：mio_throttle 占比最高](assets/images/threadcoarsening.png)

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>③ 线程粗化（Thread Coarsening）</h4>
    <p><strong>瓶颈诊断</strong>：<code>mio_throttle</code> 居高不下，表明 Warp 频繁阻塞在共享内存（MIO）指令发射队列上——每个线程算 1 个输出元素就得执行 2 次 SMEM 读取 + 1 次 FMA，SMEM 带宽反成新瓶颈。</p>
    <p><strong>优化机制</strong>：将原本多个线程的工作合并给 1 个粗化线程（例如单线程计算 $R \times R$ 个输出元素）。加载 $R$ 个 <code>sharedA</code> 和 $R$ 个 <code>sharedB</code> 至寄存器（共 $2R$ 次 SMEM 读）即可完成 $R^2$ 次 FMA 运算，将 <strong>SMEM 访问次数再压低至 $1/R$</strong>。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>④ 最小化控制分歧（Control Divergence）</h4>
    <p><strong>瓶颈诊断</strong>：Warp 内 32 个线程采用严格 SIMD 锁步执行。若同一 Warp 内出现条件分支分裂（部分走 <code>if</code>，部分走 <code>else</code>），硬件必须串行回放所有活跃分支并掩码屏蔽非对应线程。</p>
    <p><strong>代价量化</strong>：若分支耗时分别为 $t_1, t_2$，存在分歧时 Warp 总耗时为 $t_1 + t_2$（而非 $\max(t_1, t_2)$），有效算力直接腰斩。应通过数据对齐、无分支算术化或谓词执行（Predication）消除 Warp 内分歧。</p>
  </div>
</div>

<p markdown=1 class="takeaway"><strong>工程法则：</strong>高性能 CUDA 调优是一场逐层转移瓶颈的接力赛：先用<strong>内存合并</strong>打通 HBM 突发通道，再用 <strong>SMEM Tiling</strong> 把 HBM 流量降为 $1/T$，接着用<strong>线程粗化（寄存器 Tiling）</strong>把 SMEM 压力降为 $1/R$，最后用<strong>无分支设计</strong>保住 SIMD 满槽利用率。</p>

---

## <span class="step-badge">03</span> 算子融合（Kernel Fusion）与访存带宽墙

除了在单个 GEMM 内部做精细优化，大模型中充斥着大量**低算术强度的逐元素（Element-wise）与归约算子**（如 Bias Add、LayerNorm/RMSNorm、GeLU/SiLU、Dropout、残差连接）。如果按顺序分别启动独立 Kernel，每次算子结束都要把庞大的激活张量写回 HBM，下一个算子再原封不动读回来。

![未融合的串行 Kernel：中间结果不得不在计算单元与全局显存之间反复读写往返](assets/images/fused_kernels1.png)

![算子融合（Fused Kernel）：将数据留在片上高速存储中一口气完成全部连续运算](assets/images/fused_kernels2.png)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 算子融合如何线性消减 HBM 带宽开销</p>

假设连续执行 $K$ 个逐元素算子（每个元素体积为 $b$ 字节，总张量体积 $V = N \cdot b$ 字节），且每个算子仅执行少量浮点操作（处于典型的 **Memory-Bound** 区域，耗时由 HBM 读写主导，H100 峰值带宽 $B_{\text{HBM}} \approx 3.35\text{ TB/s}$）：

- **未融合（Unfused）**：每个算子需从 HBM 读入 $V$、算完写回 $V$，总 HBM 流量与耗时为：

$$
\text{Traffic}_{\text{unfused}} = 2KV, \qquad T_{\text{unfused}} \approx \frac{2KV}{B_{\text{HBM}}} + K \cdot t_{\text{launch}}
$$

- **算子融合（Fused Kernel）**：输入张量从 HBM **仅读取一次**进入寄存器/SMEM，连续完成全部 $K$ 步运算后**仅写回一次** HBM：

$$
\text{Traffic}_{\text{fused}} = 2V, \qquad T_{\text{fused}} \approx \frac{2V}{B_{\text{HBM}}} + t_{\text{launch}}
$$

- **理论加速比**：在访存受限场景下，融合 $K$ 个逐元素算子直接削减 $(K-1)/K$ 的 HBM 流量，带来接近 **$K\times$ 的端到端延迟加速**，并消除了 $(K-1)$ 次 CPU→GPU Kernel 启动开销。
</div>

拖动下方滑块，直观测算不同融合算子数 $K$ 与张量体积下，算子融合在 H100 上砍掉的 HBM 往返流量与访存耗时：

<div class="interactive-widget" data-widget="hf-gpu-kernel"></div>

---

## <span class="step-badge">04</span> FlashAttention 1–3：SRAM 分块与在线 Softmax 推导

标准缩放点积注意力 $O = \text{softmax}(QK^\top / \sqrt{d})\,V$（设序列长度为 $S$，单头维度为 $d$）是 Memory-Bound 瓶颈的终极缩影。在常规实现中，哪怕 $Q, K, V, O$ 的尺寸都仅为 $O(Sd)$，中间生成的注意力打分矩阵 $S_{\text{mat}} = QK^\top$ 与概率矩阵 $P = \text{softmax}(S_{\text{mat}})$ 尺寸却高达 **$S \times S$**，必须完整写回 HBM 再读出，导致显存占用与 HBM 读写量双双随序列长度呈 **$O(S^2)$ 爆炸**。

![标准注意力实现与 FlashAttention 的访存路径对比：消除 S 和 P 矩阵在 HBM 中的物化与往返搬运](assets/images/flashattn.png)

**FlashAttention**（Tri Dao）将前文的 **Tiling（片上 SRAM 分块）** 与 **Kernel Fusion（算子融合）** 推向极致：绝不把 $S_{\text{mat}}$ 和 $P$ 写入 HBM，而是把 $Q$ 切成行块 $Q_i \in \mathbb{R}^{B_r \times d}$、把 $K, V$ 切成列块 $K_j, V_j \in \mathbb{R}^{B_c \times d}$，在 SM 的片上 SRAM 中一边流式扫描 $K_j, V_j$，一边通过 **Online Softmax** 实时修正归一化分母与输出累加器。

![FlashAttention 片上分块计算流程与 GPU 存储层级带宽对比](assets/images/flashattn2.png)

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · Online Softmax 分块递推与 HBM 访存降维证明</p>

**问题核心**：数值稳定的 Softmax 需要整行的全局最大值 $m = \max_k s_k$ 和指数和 $\ell = \sum_k e^{s_k - m}$。如果只能逐块看到 $S_{ij} = Q_i K_j^\top \in \mathbb{R}^{B_r \times B_c}$，如何在不回头重读 $S_{i,1\dots j-1}$ 的前提下精确算出整行输出 $O_i$？

**Step 1 · 维护滚动统计量 $(m^{(j)}, \ell^{(j)})$**：
设处理完前 $j-1$ 个 $K,V$ 块后，已记录局部行最大值 $m^{(j-1)}$、局部指数和 $\ell^{(j-1)}$ 以及局部未最终归一化（或已局部归一化）的输出 $O_i^{(j-1)}$。当第 $j$ 块 $S_{ij}$ 到达 SRAM 时：

1. 计算当前块的局部最大值 $\tilde{m}_{ij} = \text{rowmax}(S_{ij})$ 与局部非归一化概率 $\tilde{P}_{ij} = \exp(S_{ij} - \tilde{m}_{ij})$，局部行和 $\tilde{\ell}_{ij} = \text{rowsum}(\tilde{P}_{ij})$；
2. 更新截至第 $j$ 块的全局最大值：

$$
m^{(j)} = \max\left(m^{(j-1)},\; \tilde{m}_{ij}\right)
$$

3. 用指数修正因子将旧的局部和与新块局部和统一对齐到新基准 $m^{(j)}$：

$$
\ell^{(j)} = e^{m^{(j-1)} - m^{(j)}}\,\ell^{(j-1)} + e^{\tilde{m}_{ij} - m^{(j)}}\,\tilde{\ell}_{ij}
$$

**Step 2 · 精确修正输出块 $O_i^{(j)}$**：
因为前 $j-1$ 块的加权分子实际上是 $\text{diag}(\ell^{(j-1)}) O_i^{(j-1)}$（以 $m^{(j-1)}$ 为指数基准），将其乘以 $e^{m^{(j-1)} - m^{(j)}}$ 即可无损重缩放到基准 $m^{(j)}$，再加上当前块贡献 $e^{\tilde{m}_{ij} - m^{(j)}} \tilde{P}_{ij} V_j$，最后除以新分母 $\ell^{(j)}$：

$$
O_i^{(j)} = \text{diag}\!\left(\ell^{(j)}\right)^{-1}\!\left(\text{diag}\!\left(\ell^{(j-1)}\right) e^{m^{(j-1)} - m^{(j)}} O_i^{(j-1)} + e^{\tilde{m}_{ij} - m^{(j)}} \tilde{P}_{ij} V_j\right)
$$

当 $j$ 遍历完所有 $T_c = \lceil S / B_c \rceil$ 个分块后，$O_i^{(T_c)}$ 与标准全矩阵 Softmax Attention 在数学上**完全精确等价**（零近似误差）！

**Step 3 · 激活显存与 HBM 读写量复杂度**：
- **激活显存**：反向传播只需保存最终输出 $O \in \mathbb{R}^{S \times d}$ 和每行的 LogSumExp 标量 $L = m + \log \ell \in \mathbb{R}^{S}$（反向时在 SRAM 中即时重算局部 $P_{ij}$），显存开销从 **$O(S^2)$ 骤降至 $O(S)$**。
- **HBM 访存字节数**：设片上 SRAM 容量为 $M$，取 $B_c = \Theta(M/d)$、$B_r = \Theta(\min(M/d, d))$。外层扫描 $K, V$ 共读写 $O(Sd)$，内层每块遍历 $Q$ 需 $T_c = S/B_c$ 次，总 HBM 读写量为：

$$
\text{HBM IO}_{\text{Flash}} = \Theta\!\left(\frac{S^2 d^2}{M}\right) \quad \text{vs.} \quad \text{HBM IO}_{\text{Std}} = \Theta\!\left(S d + S^2\right)
$$

典型场景下 $d=64\text{–}128$、$M \approx 100\text{–}228\text{ KB}$，$\frac{d^2}{M} \ll 1$，因此 FlashAttention 将 HBM 访问量削减了数倍至一个数量级。
</div>

### FlashAttention 1 → 2 → 3 与 FlexAttention 演进对照

| 版本 | 核心硬件优化突破 | 典型收益 / 适用场景 |
| :--- | :--- | :--- |
| **FlashAttention-1** | 提出 SRAM Tiling + Online Softmax + 反向重计算，彻底消除 $S, P$ 的 HBM 物化 | 激活显存 $O(S^2) \to O(S)$，相对 PyTorch 标准实现提速 2–4× |
| **FlashAttention-2** | ① 减少非 Matmul 浮点指令（延迟最终除以 $\ell$ 到循环末尾，吃满 Tensor Core）；② 改为在序列长度维度并行分配 Thread Block；③ 改为跨 Warp 切分 $Q$ 而非 $K/V$，大幅削减 SMEM 通信 | 算力利用率提升至 ~50–73% 理论峰值，较 FA-1 再提速 ~2× |
| **FlashAttention-3** | 深度针对 NVIDIA **Hopper (H100)** 架构：① 利用 TMA（张量内存加速器）与 WGMMA 实现**异步生产者-消费者流水线**，将 GEMM 与 Softmax 指数运算完全重叠；② 原生支持 **FP8** 低精度（含块级非相干处理降误差） | 在 H100 上 FP16 达 ~75% 峰值利用率（~740 TFLOPs），FP8 逼近 ~1.2 PFLOPs |
| **FlexAttention** | PyTorch 编译器级灵活注意力抽象，允许通过 Python 函数自定义任意 Mask / Score Mod 并自动融合编译为类 FlashAttention 高效 Kernel | 打破 FlashAttention 对固定掩码模式的限制，兼顾灵活性与速度 |

---

## <span class="step-badge">05</span> 浮点数位结构与 FP16 / BF16 混合精度训练

当 Kernel 融合与通信重叠全部拉满后，训练速度最终撞上硬件本身的理论峰值算力墙（FLOPS Ceiling）。突破天花板的直接路径是**降低数值位宽**：在相同芯片面积和显存带宽下，将位宽减半不仅直接砍半激活与权重显存，更能让 Tensor Core 吞吐成倍暴涨。

![浮点数的三位一体比特结构：符号位（Sign）、指数位（Exponent）与尾数位（Mantissa）](assets/images/sign-mantissa-exponent.svg)

### IEEE 754 浮点格式位宽与数学特性全景

任意正规（Normal）浮点数由 $1$ 位符号位 $s$、$E$ 位指数位 $e$（偏置 $B = 2^{E-1} - 1$）和 $M$ 位尾数位 $m$ 共同编码：

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 浮点编码通式、动态范围与机器精度 $\epsilon$</p>

$$
x = (-1)^s \times \left(1 + \frac{m}{2^M}\right) \times 2^{e - B}, \qquad B = 2^{E-1} - 1
$$

由此可直接导出决定训练稳定性的两个核心物理量：
1. **动态范围（由指数位 $E$ 决定）**：最小正规正数为 $2^{1 - B}$，最大有限正规数（当全 1 指数留作 Inf/NaN 时）为 $(2 - 2^{-M}) \times 2^{(2^E - 2) - B}$。$E$ 每少 1 位，可表示的最大数量级近似开一次平方根！
2. **相对分辨率 / 机器精度（由尾数位 $M$ 决定）**：在区间 $[1, 2)$ 内，指数固定为 $2^0$，相邻两个可表示数的间隔（即严格大于 $1.0$ 的第一个可表示数与 $1.0$ 之差）为：

$$
\epsilon = 2^{-M}
$$

区间 $[1, 2)$ 内（不含端点 $1$）总共只能表示 $2^M - 1$ 个离散点！
- **FP32**（$M=23$）：$\epsilon = 2^{-23} \approx 1.19 \times 10^{-7}$；
- **FP16**（$M=10$）：$\epsilon = 2^{-10} \approx 9.77 \times 10^{-4}$；
- **BF16**（$M=7$）：$\epsilon = 2^{-7} \approx 7.81 \times 10^{-3}$（精度比 FP16 粗约 8 倍）；
- **FP8 E4M3**（$M=3$）：$\epsilon = 2^{-3} = 0.125$，$[1, 2)$ 内仅 **7** 个开区间离散点；
- **FP8 E5M2**（$M=2$）：$\epsilon = 2^{-2} = 0.25$，$[1, 2)$ 内仅 **3** 个开区间离散点！
</div>

| 格式（Format） | 总比特 | 符号 ($s$) | 指数 ($E$) | 尾数 ($M$) | 偏置 ($B$) | 近似最大正值 | 最小正规正值 | 机器精度 ($\epsilon = 2^{-M}$) | 工程定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`float32`** | 32 | 1 | 8 | 23 | 127 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-38}$ | $1.19 \times 10^{-7}$ | 主权重 / 累加器 / 优化器状态基准 |
| **`float16`** | 16 | 1 | 5 | 10 | 15 | $6.55 \times 10^{4}$ | $6.10 \times 10^{-5}$ | $9.77 \times 10^{-4}$ | 精度较高但极易上/下溢，**必须配 Loss Scaling** |
| **`bfloat16`** | 16 | 1 | 8 | 7 | 127 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-38}$ | $7.81 \times 10^{-3}$ | Google Brain 提出，与 FP32 同动态范围，现代 LLM 训练主力 |
| **`float8 (e4m3)`** | 8 | 1 | 4 | 3 | 7 | $448$* | $1.56 \times 10^{-2}$ | $1.25 \times 10^{-1}$ | 精度相对更高，适合**前向激活与权重** |
| **`float8 (e5m2)`** | 8 | 1 | 5 | 2 | 15 | $5.73 \times 10^{4}$ | $6.10 \times 10^{-5}$ | $2.50 \times 10^{-1}$ | 沿用 FP16 动态范围，适合**反向梯度** |

*\*注：IEEE 衍生规范中 FP8 E4M3 通常不保留独立 Inf 编码，仅保留单个 NaN，从而将最大有限正值推高至 $1.75 \times 2^8 = 448$。*

![FP32、BF16、FP16、FP8 (E5M2) 与 FP8 (E4M3) 的动态表示范围对比](assets/images/mixedprecision.png)

![区间 1 到 2 内 10,000 个采样点在各浮点格式下的量化舍入分辨率对比](assets/images/mixedprecision_2.png)

### 为什么不能纯 16-bit 训练？混合精度三大核心机制

<div markdown=1 class="intuition-box">
<p class="box-label">核心原理 · “大数吃小数”下溢条件</p>

在 SGD / Adam 更新步 $w_{t+1} = w_t - \eta g_t$ 中，通常权重 $|w_t| \sim 10^{-1}$，而学习率与梯度乘积 $|\eta g_t| \sim 10^{-6}$。在浮点加法对齐指数时，若满足：

$$
|\eta g_t| < \frac{1}{2}\,\epsilon\,|w_t|
$$

则更新项 $\eta g_t$ 的有效位会在右移对齐时被**彻底舍入抹零**，模型参数停滞不前！对 BF16（$\epsilon \approx 7.8 \times 10^{-3}$），只要更新量小于权重的 $\sim 0.4\%$ 就会丢失全部更新信息。
</div>

因此，工业界标准的 16-bit 混合精度训练必须坚持三大核心机制：

1. **FP32 主权重副本（Master Weights）**：前向/反向 GEMM 使用 FP16/BF16 权重副本跑高速 Tensor Core；优化器更新全部在 FP32 主权重上执行，彻底避免小更新量被吞噬或极小权重永久归零。
2. **动态损失缩放（Dynamic Loss Scaling，针对 FP16）**：FP16 最小正规数仅为 $6.1 \times 10^{-5}$，而真实梯度常落在 $10^{-6}\text{–}10^{-8}$ 区间直接下溢成 0。反向传播前将 Loss 乘以缩放因子 $S_{\text{loss}}$（把梯度整体抬升进 FP16 有效区间），反向结束后在梯度裁剪与优化器步之前除以 $S_{\text{loss}}$ 还原（Unscale）。（**BF16** 拥有 8 位指数，通常无需 Loss Scaling。）
3. **FP32 内部累加（FP32 Accumulation）**：在矩阵乘长点积（$K$ 维达数千至上万）与 LayerNorm / Softmax 归约求和中，使用 FP32 寄存器累加中间结果，避免舍入误差累积与中间溢出，仅在最终写回 HBM 时转回 16-bit。

---

## <span class="step-badge">06</span> FP8 预训练：细粒度分块缩放与 DeepSeek-V3 架构

在 NVIDIA H100 上，**FP8 Tensor Core GEMM 的理论峰值算力是 BF16 的 2 倍**（约 1,979 TFLOPS vs. 989 TFLOPS）。然而，由于 FP8 仅有 8 位，动态范围与有效精度极其脆弱——一旦学习率偏高或激活值中出现极端离群值（Outliers），训练极易发生剧烈发散。

下方交互式 Plotly 曲线直观对比了 BF16 基线与典型 FP8 失稳发散的 Loss 走势（支持缩放与图例切换）：

<iframe src="{{ 'assets/data/fp8/fp8_training_loss_curves.html' | relative_url }}" title="FP8 vs BF16 混合精度训练 Loss 曲线对比" data-height="540"></iframe>

### 动态缩放与细粒度分块量化（Per-Tile Quantization）推导

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 从 Per-Tensor 缩放到 DeepSeek-V3 细粒度分块量化</p>

将高精度张量 $X$（FP32/BF16）投射到 FP8（设最大可表示幅值为 $Q_{\max}$，如 E4M3 取 $448$）的标准对称线性量化过程为：

$$
s_X = \frac{\max_{i}|X_i|}{Q_{\max}}, \qquad \hat{X} = \text{cast\_fp8}\!\left(\frac{X}{s_X}\right), \qquad X \approx s_X \cdot \hat{X}
$$

对于一次线性层矩阵乘法 $Y = X W^\top$，在 FP8 Tensor Core 内执行低精度乘积后再反缩放：

$$
Y \approx (s_X \cdot s_W) \cdot \left(\hat{X}\hat{W}^\top\right)
$$

**Per-Tensor 缩放的致命缺陷**：若整个张量 $X$ 仅共享 1 个缩放因子 $s_X$，只要激活中出现个别幅值高达 $100$ 的离群通道（Outlier），$s_X$ 就被迫放大百倍，导致其余 99.9% 幅值在 $0.1$ 左右的正常元素全部被压缩到 0 附近，产生灾难性下溢与截断误差。

**DeepSeek-V3 的破局方案（Fine-Grained Tile-Wise / Block-Wise Scaling）**：
- 对输入/激活张量按 **`1 × 128`** 向量分块独立计算缩放因子 $s_{X,\text{tile}}$；
- 对权重矩阵按 **`128 × 128`** 二维分块独立计算缩放因子 $s_{W,\text{tile}}$；
- 矩阵乘的内层每推进 $128$ 个 $K$ 维元素，就将 FP8 Tensor Core 的局部累加结果提升至 **FP32 CUDA Core 累加器**并乘上该分块的联合缩放因子 $s_{X,\text{tile}} \cdot s_{W,\text{tile}}$：

$$
Y_{m,n} = \sum_{b=1}^{K/128} \left(s_{X,m,b} \cdot s_{W,n,b}\right) \cdot \text{GEMM}_{\text{FP8}}\!\left(\hat{X}_{m,b},\; \hat{W}_{n,b}^\top\right)
$$

这一设计将离群值的破坏严格隔离在单个 128 维局部块内，同时将硬件累加精度的截断误差降到可忽略水平，成功支撑了 DeepSeek-V3 671B 超大规模模型在 FP8 下的全程稳定预训练。
</div>

![DeepSeek-V3 FP8 混合精度训练计算流图：前向（Fprop）、激活反向（Dgrad）与权重反向（Wgrad）的精度编排](assets/images/fp8_diagram.png)

### 主流 FP8 混合精度训练方案显存全景对比

从下表可见，各方案的核心差异在于：**在保持三大 GEMM（Fprop / Dgrad / Wgrad）运行于 FP8 的前提下，主权重、梯度与优化器状态分别能压到多低的精度而不触发发散**：

| 训练方案 | GEMM 精度 | 主权重（Master） | 梯度累加（Accum Grads） | 前向权重 | 梯度 | 优化器状态 | 每参数总显存（相对 20 B 基线） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **BF16 + FP32 混合精度基线** | `bf16` | `fp32` (4 B) | `fp32` (4 B) | `bf16` (2 B) | `bf16` (2 B) | `fp32 + fp32` (8 B) | $4+4+2+2+4+4 = \mathbf{20\text{ B}}$（基线） |
| **BF16（无 FP32 梯度累加）** | `bf16` | `fp32` (4 B) | n/a | `bf16` (2 B) | `bf16` (2 B) | `fp32 + fp32` (8 B) | $4+2+2+4+4 = \mathbf{16\text{ B}}$（-20%） |
| **NVIDIA Transformer Engine** | `fp8` | n/a | n/a | `fp32` (4 B) | `fp32` (4 B) | `fp32 + fp32` (8 B) | $4+4+4+4 = \mathbf{16\text{ B}}$（-20%） |
| **DeepSeek-V3** | `fp8` | `fp32` (4 B) | `fp32` (4 B) | `fp8` (1 B) | `bf16` (2 B) | `bf16 + bf16` (4 B) | $4+4+1+2+2+2 = \mathbf{15\text{ B}}$（-25%） |
| **nanotron FP8** | `fp8` | `bf16` (2 B) | `fp32` (4 B) | `fp8` (1 B) | `fp8` (1 B) | `fp8 + fp8` (2 B) | $2+4+1+1+1+1 = \mathbf{10\text{ B}}$（-50%） |
| **FP8-LM（O3 级别）** | `fp8` | `fp16` (2 B) | `fp16` (2 B) | `fp8` (1 B) | `fp8` (1 B) | `fp8 + fp16` (3 B) | $2+2+1+1+1+2 = \mathbf{9\text{ B}}$（-55%） |

<p markdown=1 class="takeaway"><strong>工程法则：</strong>截至 2025 年初，BF16 + FP32 主权重仍是最稳健的通用工业默认配置；但在 H100/H200 等具备原生 FP8 Tensor Core 的大规模集群上，采用 <strong>DeepSeek-V3 式的细粒度分块量化（1×128 激活 / 128×128 权重）+ 高精度 FP32 块间累加</strong> 已成为兼顾 2× 算力红利与收敛稳定性的最佳实践。开源实现可参考 <a href="https://github.com/huggingface/nanotron/pull/70">nanotron FP8 PR</a>；而面向下一代 NVIDIA <strong>Blackwell</strong> 架构的 <strong>FP4</strong> 原生训练，正将低精度数值工程推向新的边界。</p>
