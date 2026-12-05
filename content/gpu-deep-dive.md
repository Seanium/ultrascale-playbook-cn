到目前为止，我们的讨论主要集中在模型运算的高层组织方式上：我们在各类加速器之间调配计算任务，并围绕通用的显存约束与高层计算单元调度来设计分布式策略。

然而，这些高层视角忽略了一个事实——只要深入理解模型算子在**单张 GPU 内部**是如何被调度和执行的，我们就能在更底层的维度上挖掘出极其可观的性能优化空间。

本章将深入剖析 GPU 架构的底层细节（以 NVIDIA GPU 架构为例，但正如前面章节一样，这些核心思想同样适用于其他同类加速器）。我们将先简要介绍 GPU 的硬件组织方式，随后探讨如何编写与优化 GPU Kernel、算子融合与引发变革的 FlashAttention，最后深入讲解如何在 GPU 上高效利用不同数值精度进行混合精度训练。

## GPU 架构入门

从整体上看，GPU 具有高度层级化的组织结构。在这个入门导览中，我们将聚焦于后续内容所必需的核心硬件概念。

在**计算侧**，GPU 由一组称为**流式多处理器（Streaming Multiprocessor，SM）**的计算单元阵列组成。每个 SM 包含并控制一组流式处理器，也就是通常所说的**核心（Core）**。例如，一颗 NVIDIA H100 GPU 拥有 132 个 SM，每个 SM 包含 128 个核心，总计多达 16,896 个核心（关于 Tensor Core 的详细信息可参阅 [NVIDIA Tensor Core 文档](https://resources.nvidia.com/en-us-tensor-core)），且每个核心都可以同时处理多个线程。

![NVIDIA GPU 计算架构层级示意：SM（流式多处理器）与核心阵列（来源：blog.codingconfessions.com/p/gpu-computing）](assets/images/diving_primergpu.svg)

在**存储侧**，GPU 同样具有高度层级化的缓存与显存体系：

- **寄存器（Registers）**：容量最小、速度最快的存储单元，在执行期间归单个线程私有；
- **共享内存（Shared Memory，SMEM）与 L1 缓存（L1 Cache）**：由运行在同一个 SM 上的线程共享；
- **L2 缓存（L2 Cache）**：位于更高一层，由 GPU 上的所有 SM 共享；
- **全局显存（Global Memory）**：GPU 上容量最大的存储介质（例如 H100 标称的 80 GB 显存），但访问延迟最高、查询速度最慢。

![GPU 存储层级结构：寄存器、共享内存 / L1 缓存、L2 缓存与全局显存（来源：YouTube ZQKMZIP3Fzg）](assets/images/diving_primergpu2.svg)

GPU 的核心设计目标，就是充分利用这套计算与存储的层级结构，让尽可能多的工作负载在 GPU 核心上并行执行。

运行在 GPU 核心上的一段程序被称为 **Kernel（核函数）**。你可以用 **CUDA** 或 **Triton** 等较高级语言编写 Kernel，随后由编译器将其编译为 **PTX（Parallel Thread Execution）**——即 NVIDIA GPU 使用的底层虚拟汇编指令集。

为了启动并运行一个 Kernel，你还需要编写一段运行在 **CPU（主机端，Host）** 上的代码，称为 **Host Code（主机端代码）**，它负责显存分配、主机与设备间的数据拷贝以及 Kernel 的启动调度。

```cuda
// Host code（主机端代码）
void vecAdd(float* h_A, float* h_B, float* h_C, int N) {
    // 在设备（GPU）全局显存中分配向量空间
    int size = N * sizeof(float);
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    // 将输入向量从主机内存拷贝到设备显存
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    // 启动 GPU Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    VecAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    // 将计算结果从设备显存拷贝回主机内存
    // 拷贝完成后，h_C 中即保存着主机端结果
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    // 释放设备显存
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}
```

*用于实现两个向量相加的 CUDA 主机端（Host）代码。改编自 [NVIDIA CUDA C 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) 与 [GPU Computing 博客](https://blog.codingconfessions.com/p/gpu-computing)。*

```cuda
// Device code（设备端代码）
__global__ void VecAdd(float* A, float* B, float* C, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}
```

*向量加法 Kernel 的设备端（Device）定义代码。改编自 [NVIDIA CUDA C 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) 与 [GPU Computing 博客](https://blog.codingconfessions.com/p/gpu-computing)。*

GPU 通常按照以下两级粒度调度 Kernel 的执行：

- **Warp（线程束）**：每 32 个线程组成一个 Warp。同一个 Warp 内的所有线程步调一致，同时执行相同的指令，但各自处理不同的数据元素；
- **Thread Block（线程块）**：多个 Warp 组成尺寸更灵活的 Block（例如 256 个线程），每个 Block 会被整体分配到**单个 SM** 上执行。一个 SM 可以并发运行多个 Block，但受限于寄存器、共享内存等硬件资源，并非所有 Block 都能立刻获得执行槽位，其余 Block 会进入等待队列，直到所需资源释放。

这些底层细节中最核心的要点在于：GPU 存在一系列容量与分配约束（包括各级存储的容量、SM 上可并发驻留的 Block 数量以及 Warp 中的线程调度方式），只有充分尊重这些约束，才能最高效地发挥 GPU 架构的性能。

在大多数日常场景下，你并不需要亲自深入到这个精度层级，完全可以直接复用社区已经打磨好的高性能 Kernel。但无论如何，我们还是希望为你提供一份面向实践的 Kernel 性能调优入门指南！

## 如何通过 Kernel 提升性能？

当你希望引入一个尚无优化实现的新算子，或者加速现有的 PyTorch 函数时，从零手写 CUDA Kernel 似乎是最直接的路径。然而，从头编写高性能 CUDA Kernel 需要极其深厚的底层经验，学习曲线也十分陡峭。通常更好的起点是使用 `torch.compile`——它能够动态捕获你的 PyTorch 运算图，并将其自动编译为底层高性能的 **Triton** Kernel。

假设我们需要为一个名为 **指数线性单元（Exponential Linear Unit，ELU）** 的激活函数编写高性能 Kernel：

$$
\text{ELU}(x) = \begin{cases} e^x - 1 & \text{if } x < 0 \\ x & \text{if } x \geq 0 \end{cases}
$$

你可以先写一个极简的 PyTorch 实现，然后仅仅在函数上方添加一个 `@torch.compile` 装饰器：

```python
@torch.compile
def elu(x, alpha=1.0):
    return torch.where(x < 0, alpha * (torch.exp(x) - 1), x)
```

仅仅加上这一行装饰器，编译版与未编译版之间的性能差距就已经非常惊人。下图直观展示了二者的吞吐量对比（其中 $N$ 为矩阵的列数）：

![普通 PyTorch 实现与 @torch.compile 自动编译版本的 ELU 性能对比（N 为列数）](assets/images/torch-compile-triton.png)

如果 `@torch.compile` 带来的加速仍然无法满足需求，你可以进一步考虑手写 Triton Kernel。作为一个绝佳的起点，我们可以直接查看 `@torch.compile` 自动生成的 Triton 代码——只需将环境变量 `TORCH_LOGS` 设置为 `"output_code"`：

```bash
export TORCH_LOGS="output_code"
```

再次运行带有 `@torch.compile` 装饰器的 Python 脚本，终端就会打印出编译器生成的对应 Triton Kernel。在本例中，生成的代码如下：

```python
@triton.jit
def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xnumel = 100000000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = 0.0
    tmp2 = tmp0 < tmp1
    tmp3 = tl_math.exp(tmp0)
    tmp4 = 1.0
    tmp5 = tmp3 - tmp4
    tmp6 = tl.where(tmp2, tmp5, tmp0)
    tl.store(out_ptr0 + (x0), tmp6, xmask)
```

为了提升代码可读性，我们可以重命名变量、补充注释并做些许整理（甚至直接让 LLM 帮忙重构），得到如下清晰版本：

```python
@triton.jit
def elu_kernel(input_ptr, output_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    # 计算当前 Block 处理数据的起始索引
    block_start = tl.program_id(0) * BLOCK_SIZE
    # 生成当前 Block 负责的索引数组
    block_indices = block_start + tl.arange(0, BLOCK_SIZE)[:]
    # 构造掩码，确保只处理未越界的有效索引
    valid_mask = block_indices < num_elements
    # 按有效索引从输入指针加载数据
    input_values = tl.load(input_ptr + block_indices, valid_mask)

    # 计算 ELU 激活
    zero_value = 0.0  # ELU 分段阈值
    negative_mask = input_values < zero_value
    exp_values = tl.math.exp(input_values)
    one_value = 1.0  # ELU 负半轴偏移量
    shifted_exp_values = exp_values - one_value
    output_values = tl.where(negative_mask, shifted_exp_values, input_values)

    # 将计算结果写回输出指针
    tl.store(output_ptr + block_indices, output_values, valid_mask)
```

在这段 Triton 代码中，`tl.program_id(0)` 为每个 Block 提供唯一的 ID，用于确定该 Block 负责的数据分片；`block_start` 据此算出分片起点，而 `block_indices` 则定义了该分片内的具体索引范围。`valid_mask` 保证所有读写都不会越过 `num_elements` 边界，随后通过 `tl.load` 安全地加载数据、依据正负号完成 ELU 运算，最后用 `tl.store` 写回显存。

使用 `triton.testing.Benchmark` 对这个独立生成的 Triton Kernel 进行基准测试，结果如下：

![独立 Triton Kernel 与 PyTorch 及 @torch.compile 的 ELU 性能基准对比](assets/images/torch-compile-triton-kernel.png)

可以看到，这个独立的 Triton Kernel 在较小张量规模下甚至表现得比 `@torch.compile` 还要好（这很可能是因为规避了 `@torch.compile` 自身的调度/编译开销）。无论如何，请记住你完全不必从零写起：先从编译器生成的代码出发，再把精力集中在针对性的性能调优上，能够为你节省大量时间。

不过，即便使用 Triton，有时我们仍然无法榨干硬件的峰值性能。原因在于 Triton 的抽象层级受限于 Block 粒度以及 Block 在 SM 间的调度，难以精细掌控 SM 内部的共享内存布局与指令调度细节。想要获得最底层的完全掌控力，你必须直接下沉到 **CUDA**，在那里你可以直接操控硬件的一切细节。

进入 CUDA 世界后，有多种关键技术可以显著提升 Kernel 效率。这里我们重点介绍其中最核心的几项：优化访存模式以降低延迟、利用共享内存缓存高频复用数据，以及合理管理线程负载以消除空闲停顿。

在深入具体的 CUDA 示例之前，先总结一下目前用于编写 GPU 执行代码的四种工具及其定位：

1. **PyTorch**：最容易上手，但速度较慢；
2. **`torch.compile`**：使用简单、速度很快，但灵活性有限；
3. **Triton**：有一定学习门槛、速度更快，且灵活性更强；
4. **CUDA**：难度最高，但只要写得好，速度最快、灵活性也达到极致。

下面我们先来看 CUDA 中最常见也最立竿见影的优化手段：**优化全局显存访问**。如前所述，全局显存（Global Memory）容量最大，但相比各级缓存延迟极高、带宽极低，因此往往是绝大多数 GPU 应用的首要瓶颈。仅仅改善全局显存的访问方式，就能让性能产生数量级的跃升。

### 内存合并（Memory Coalescing）

要想吃满全局显存的带宽，必须先理解它的底层物理实现。在 CUDA 设备中，全局显存是由 **DRAM** 构建的。

**内存合并（Memory Coalescing）**利用的正是 DRAM 的突发传输（Burst）特性：每当访问某个 DRAM 地址时，DRAM 芯片内部的多个感应放大器会并行读取该地址及其周围一整段连续存储单元的数据，随后以“突发（Burst）”的方式高速传回处理器。在 CUDA 中，内存合并正是借助这一硬件行为来最大化访存效率——只要确保同一个 Warp 内的 32 个线程（以 SIMD 锁步方式同时执行相同指令）访问的是**连续的内存地址**（例如 Thread 0 访问地址 $M$，Thread 1 访问 $M+1$，Thread 2 访问 $M+2$，以此类推），GPU 硬件就会把这 32 次独立请求合并为极少数高效的大块 DRAM 突发事务，而不必逐个串行处理。

让我们以矩阵乘法为例。最直观的朴素实现是让每个线程负责计算输出矩阵 $C$ 中的一个元素：

```cuda
__global__ void matmul_naive(int M, int N, int K,
                             const float *A, const float *B, float *C) {
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < M && y < N) {
        float tmp = 0.0f;
        for (int i = 0; i < K; ++i) {
            tmp += A[x * K + i] * B[i * N + y];
        }
        C[x * N + y] = tmp;
    }
}
```

下面这张来自[这篇精彩博客](https://siboehm.com/articles/22/CUDA-MMM)的示意图，直观展示了该朴素矩阵乘法 Kernel 的线程与数据映射方式：

![朴素 CUDA 矩阵乘法 Kernel 的线程网格与矩阵元素访问示意（来源：siboehm.com/articles/22/CUDA-MMM）](assets/images/memorycoalescing.png)

然而，当我们用 `ncu`（NVIDIA Nsight Compute）剖析这个 Kernel 时，立刻会看到严重警告：显存吞吐量极低，且存在大量**非合并访存（Uncoalesced Memory Accesses）**。

![Nsight Compute（ncu）剖析朴素矩阵乘法：极低的显存吞吐量报告](assets/images/memorycoalescing2.png)

![Nsight Compute（ncu）剖析朴素矩阵乘法：非合并全局内存访问告警](assets/images/memorycoalescing3.png)

问题出在哪里？在这个 Kernel 中，同一个 Block 内线程 ID 为 `(0, 0)` 和 `(1, 0)` 的两个线程（它们会被编入同一个 Warp）在每次迭代中都去加载矩阵 `B` 的同一列，却分别去加载矩阵 `A` 的**不同行**。由于 C/CUDA 中的矩阵按**行主序（Row-Major）**排布（即同一行的元素在物理内存中紧挨着存放，如下图所示），在第一次迭代 `i = 0` 时，线程 `(0, 0)` 读取 $A_{0,0}$，而线程 `(1, 0)` 读取 $A_{1,0}$。这两个元素在内存中相隔了整整一行的跨度 $K$，并不相邻；而且这种跨步错位在循环的每一次迭代中都会重演，彻底破坏了内存合并。

![行主序（Row-Major）矩阵在物理显存中的线性排布示意](assets/images/memorycoalescing4.png)

要解决这一问题，我们只需修改线程坐标 `x` 和 `y` 的计算方式：

```cuda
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

这里我们放弃了原先让 `threadIdx.x` 对应行号的 2D Block 映射，改为 1D Block 并重新定义了 `x` 和 `y`。在这一新映射下，同一个 Warp 内 `threadIdx.x` 连续递增的线程将共享相同的行号 `x`，而拥有连续递增的列号 `y`。这意味着同一 Warp 中的线程会同时访问矩阵 `A` 的同一个元素（触发广播），并连续访问矩阵 `B` 同一行中的相邻列元素，写回 `C` 时也是按行连续写入——行主序下的内存访问得以完美合并！

再次使用 `ncu` 剖析修改后的 Kernel，非合并访存的警告完全消失，**GPU 的显存吞吐量暴涨了约 10 倍**：

![修复坐标映射实现内存合并后的 Nsight Compute 性能剖析结果：显存吞吐量提升约 10 倍](assets/images/memorycoalescing5.png)

与此同时，Kernel 的整体执行耗时也直接**缩短了 10 倍**！效果极其震撼。

接下来，我们来看文献与工程实践中最常被提及的另一项核心技术：**分块（Tiling）**。

### 分块（Tiling）

**分块（Tiling）**是一种利用**共享内存（Shared Memory）**来优化访存模式的技术。正如前文所述，共享内存是位于 SM 内部的一块小而快的片上存储，可被同一个 Block 内的所有线程共同访问。它能让高频使用的数据在片上被多个线程反复复用，从而大幅减少对慢速全局显存的重复读取。

仍以矩阵乘法为例：Block 中的每个线程都需要读取矩阵 $A$ 的一行和矩阵 $B$ 的一列。如果每个线程都各自直接从全局显存加载所需数据，就会造成海量冗余读取——因为同一 Block 中的许多线程会反复访问高度重叠的行和列。采用 Tiling 后，我们可以把矩阵 $A$ 和 $B$ 的一小块（Tile）一次性加载到共享内存中，让整个 Block 内的所有线程共同复用这块片上数据。

具体而言，在分块矩阵乘法的每一次外层迭代中，一个 Block 内的所有线程会协作完成两块子矩阵的搬运：从矩阵 $A$ 加载一块大小为 `BLOCK_SIZE_M` $\times$ `BLOCK_SIZE_K` 的 Tile，从矩阵 $B$ 加载一块大小为 `BLOCK_SIZE_K` $\times$ `BLOCK_SIZE_N` 的 Tile，将它们放入共享内存。搬运完成后，所有线程直接从高速共享内存中读取数据完成该对 Tile 的局部矩阵乘，并将结果累加到各自的寄存器累加器中。随着外层循环沿 $K$ 维度推进，每一轮分块乘积的结果不断累加，直至遍历完所有分块。

![利用共享内存实现分块（Tiling）矩阵乘法的数据加载与复用示意（来源：cnugteren.github.io/tutorial/pages/page4.html）](assets/images/tiling.png)

下面我们来看这一实现中最关键的核心代码（为简化起见，这里考虑正方形分块 `TILE_SIZE` $\times$ `TILE_SIZE`）：

```cuda
// 将指针定位到当前 Block 对应的起始位置
A += blockRow * TILE_SIZE * K;                        // 起始位置：行 = blockRow，列 = 0
B += blockCol * TILE_SIZE;                            // 起始位置：行 = 0，列 = blockCol
C += blockRow * TILE_SIZE * N + blockCol * TILE_SIZE; // 起始位置：行 = blockRow，列 = blockCol

float sum = 0.0f;

// 外层循环沿 K 维度滑动：矩阵 A 沿列方向前进，矩阵 B 沿行方向前进
for (int tileIdx = 0; tileIdx < K; tileIdx += TILE_SIZE) {
    // 每个线程协作将 A、B 当前 Tile 中的一个元素载入共享内存
    sharedA[localRow * TILE_SIZE + localCol] = A[localRow * K + localCol];
    sharedB[localRow * TILE_SIZE + localCol] = B[localRow * N + localCol];

    // 块内同步：确保所有线程都已完成数据加载
    __syncthreads();

    // 将全局指针推进到下一个 Tile
    A += TILE_SIZE;
    B += TILE_SIZE * N;

    // 基于共享内存计算当前 Tile 的部分点积
    for (int i = 0; i < TILE_SIZE; ++i) {
        sum += sharedA[localRow * TILE_SIZE + i] * sharedB[i * TILE_SIZE + localCol];
    }

    // 再次同步：防止某些线程提前覆盖共享内存而其他线程尚未算完
    __syncthreads();
}

C[localRow * N + localCol] = sum;
```

在每一轮循环开始时，每个线程分别从**矩阵 A** 和**矩阵 B** 中加载一个元素到共享内存。在此场景下实现内存合并非常简单：只需把 `threadIdx.x` 映射为**局部列索引（`localCol`）**，同一 Warp 内的线程就会自动访问两个矩阵中的相邻元素。随后通过 `__syncthreads()` 确保整个 Block 的共享内存填充完毕，再进行 Tile 内的点积累加。当外层循环沿水平方向扫过矩阵 A、沿垂直方向扫过矩阵 B 的所有 Tile 后，累加得到的最终结果 `sum` 被写回矩阵 C 的对应位置。

使用 `ncu` 对该分块 Kernel 进行实测后可以看到，显存吞吐量提升到了 410 GB/s，Kernel 执行时间进一步缩短了约 43%，算力达到了约 6.6 TFLOPs。

### 线程粗化（Thread Coarsening）

分块技术虽然显著提升了 Kernel 性能，但如果我们继续查看 `ncu` 中量化每个周期 Warp 所处状态的 **Warp States** 分布，会发现如下瓶颈：

![Nsight Compute 中的 Warp 停顿原因（Warp Stall Reasons）剖析：mio_throttle 占比最高](assets/images/threadcoarsening.png)

这些晦涩难懂的指标名称可以在 [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-reference) 的 **Warp Stall Reasons** 章节中查到。其中排名首位的指标含义如下：

> `smsp__pcsamp_warps_issue_stalled_mio_throttle`：Warp 因等待 MIO（Memory Input/Output）指令队列出现空位而停顿。当 MIO 流水线（包含特殊数学指令、动态分支以及**共享内存指令**）处于极高负载时，该停顿占比就会飙升。如果是由共享内存访问引起的，尝试使用**次数更少但位宽更宽的加载指令**可以有效缓解流水线压力。

换句话说，Warp 正在原地等待共享内存读写请求返回！为了解决这一瓶颈，我们可以采用**线程粗化（Thread Coarsening）**技术——将原本由多个线程分别承担的工作合并到单个“粗化线程”中。由于每个粗化线程同时负责计算多个输出元素，它从共享内存加载一次数据后就可以在寄存器中复用于多次乘加运算，从而大幅降低共享内存的访问频次与 MIO 流水线压力。

在结束 CUDA 底层优化技巧之前，让我们再简要回顾最后一项极其重要的原则：**最小化控制分歧（Minimizing Control Divergence）**。

### 最小化控制分歧（Minimizing Control Divergence）

流式多处理器（SM）按照**单指令多数据（Single Instruction, Multiple Data，SIMD）**模型执行同一个 Warp 内的所有线程。这意味着在任意时刻，硬件只取指一次，并让 Warp 内的 32 个线程同时执行这条相同的指令，只不过每个线程处理的是各自不同的数据片段。SIMD 的核心优势在于极高的硬件面积效率：负责取指与分派的控制电路被大量执行单元共享，从而把更多芯片晶体管预算留给了真正的算术计算吞吐单元。

**控制分歧（Control Divergence）**发生在同一个 Warp 内的不同线程走向了不同的执行分支时。例如，遇到一条 `if` 条件语句，一部分线程进入 `if` 分支，另一部分线程进入 `else` 分支。此时，Warp 必须**串行**执行这两个分支：执行 `if` 分支时，走 `else` 分支的线程只能被掩码屏蔽而空转等待；反之亦然。为了最小化控制分歧，我们在设计 Kernel 时应尽量保证同一个 Warp 内的线程走完全一致的执行路径——例如通过重构代码减少条件分支、调整数据排布使同一分支的数据聚集在相同 Warp 内，或利用谓词执行（Predication）替代显式跳转。

---

至此，我们已经涵盖了编写自定义 Kernel、提升 GPU 算子性能与降低显存开销的几项核心底层技术。不过，在步入真实工业级典范之前，还有一个至关重要的概念需要掌握：**算子融合（Fusing Kernels）**。

## 算子融合（Fused Kernels）

在前面多个章节中，我们多次提到 GPU 与 CPU 的执行是异步的——主机端 CPU 代码可以以非阻塞的方式向 GPU 提交任务。

非阻塞调度不仅可以用于实现通信与计算重叠（我们在分布式并行章节中已反复运用），它还可以进一步延伸为一个更普适的底层优化原则：**不惜一切代价避免在主机端命令与 GPU 全局显存之间反复往返**。

[Horace He 的经典文章](https://horace.io/brrr_intro.html)用下面两张极具表现力的插画完美诠释了这一思想：

![未融合的串行 Kernel：中间结果不得不在计算单元与全局显存之间反复读写往返（来源：Horace He）](assets/images/fused_kernels1.png)

*一组未融合的连续 Kernel 迫使数据在全局显存与计算单元之间频繁往返。*

![算子融合（Fused Kernel）：将数据留在片上高速存储中一口气完成全部连续运算（来源：Horace He）](assets/images/fused_kernels2.png)

*与其把加工到一半的“三角形”写回全局显存再立刻读出来，不如直接在片上一鼓作气完成所有连续操作。*

如何消除这种低效的往返搬运？最直接的方法就是尽可能让 GPU “自治”——把一连串相继执行的计算操作打包进**同一个 Kernel** 中一次性跑完，这就是所谓的**融合算子（Fused Kernel）**。

对于连续的一系列**逐元素（Point-wise）操作**（即每个输入元素彼此独立地经历若干步变换），算子融合不仅效果拔群，编写起来也最为直接。在这种场景下，完全没有必要先把第一步的计算结果写回全局显存，再启动下一个 Kernel 把它搬回 SM 内部；把所有中间值留在寄存器或共享内存中，直到整串计算全部完成再一次性写回全局显存，效率会高出数倍。

在 Transformer 架构中，存在大量适合采用这种“融合”思路的环节：只要出现一连串连续的逐元素操作（例如 LayerNorm / RMSNorm 中的一系列均值、方差、缩放与平移运算，以及残差加法 + 激活函数 + Dropout），都可以通过算子融合获得立竿见影的加速。

现在，我们已经集齐了所有底层知识拼图，可以真正领略 Kernel 工程领域的一座不朽丰碑——**FlashAttention**！

## FlashAttention 1–3

**FlashAttention** 由 [Tri Dao](https://tridao.me) 提出，它通过编写高度定制的 CUDA Kernel 来优化注意力机制的计算，同时实现了**速度大幅提升**与**显存占用剧烈下降**。FlashAttention 的核心思想非常纯粹：充分利用 GPU 内部的存储层级结构，尽量减少对最慢那一层存储——GPU 全局显存（HBM）的访问。

> 注：GPU 的全局显存有一个相当容易令人困惑的学名——“高带宽内存”（High Bandwidth Memory，HBM）🫠（尽管它相比主机内存带宽极高，但相比 GPU 片上的 SRAM 共享内存而言依然慢了一个数量级）。

标准（朴素）的注意力机制实现会在计算单元与 HBM 之间产生极其庞大的数据搬运。它必须将庞大的注意力打分矩阵 $S = QK^\top$ 和归一化后的概率矩阵 $P = \text{softmax}(S)$ 完整地物化（Materialize）并写回 HBM，随后再从 HBM 搬回片上 SRAM 执行下一步计算：

![标准注意力实现与 FlashAttention 的访存路径对比：消除 S 和 P 矩阵在 HBM 中的物化与往返搬运](assets/images/flashattn.png)

由于 HBM 的带宽远低于片上 SRAM，这种反复读写立刻成为注意力计算的严重瓶颈。我们能做得更好吗？Tri Dao 给出了肯定的回答！

破局的关键在于**分块（Tiling）与算子融合**：将 $Q$、$K$、$V$ 切分为能够装入 SM 片上小型共享内存（SRAM）的小块，在 SRAM 中逐块计算局部的 $S$ 矩阵。更妙的是，我们甚至完全不需要把完整的巨型 $S$ 矩阵物化到 HBM 中——只需在片上维护计算 Softmax 归一化因子所需的少量统计量（在线 Softmax 技巧），就能直接在 SRAM 中一口气算出输出矩阵 $O$ 的对应分块，而无需将任何中间结果在 HBM 与 SRAM 之间来回折腾。如此一来，我们不仅吃满了片上共享内存的超高带宽，还彻底消除了长上下文训练中最大激活显存杀手——$S \times S$ 注意力矩阵的显存占用。

![FlashAttention 片上分块计算流程与 GPU 存储层级带宽对比（来源：FlashAttention 论文）](assets/images/flashattn2.png)

FlashAttention 的这一设计一举击破了大模型训练中的多重瓶颈，因而迅速成为所有现代 Transformer 模型计算注意力的默认标准：

- 通过避免物化 $S$ 和 $P$ 矩阵，**大幅降低了注意力层的显存负担**；
- 在实际运行时间上，极大消解了标准注意力机制中 **$S^2$ 复杂度带来的访存开销**。

其直接影响之一是：在 Transformer 诞生初期涌现出的各种线性注意力（Linear Attention）与亚二次（Sub-quadratic）近似注意力变体，大多已被业界束之高阁——因为 FlashAttention 既能做到**数学上完全精确**，又能跑得飞快。

在 FlashAttention-1 之后，同一研究团队又陆续推出了两个迭代升级版：**FlashAttention-2** 和 **FlashAttention-3**。相较于初代，第 2 代和第 3 代的演进重点不再是注意力算法本身的框架，而是针对 GPU 硬件微架构进行更加极致的底层定制优化：

1. 尽可能减少非矩阵乘（Non-Matmul）算子的浮点指令占比（因为 Tensor Core 的矩阵乘算力远高于普通 CUDA Core 的标量/向量算力）；
2. 在 **FlashAttention-2** 中，更精细地跨 Warp 与 Thread Block 切分工作负载，减少共享内存读写并提升并行度；
3. 在 **FlashAttention-3** 中，面向 NVIDIA 最新的 Hopper（H100）架构，深度优化了异步流水线执行、FP8 低精度计算以及新一代 Tensor Core 支持。

> 提示：FlashAttention 对支持的注意力掩码模式存在一定限制。如果你需要兼顾高性能与高度自定义的注意力模式，不妨了解一下 PyTorch 推出的 [FlexAttention](https://pytorch.org/blog/flexattention/)——一种既**快速**又**灵活**的新一代方案。

FlashAttention 堪称底层系统工程的教科书级范例：只要真正吃透现代 GPU 加速器的内部计算与存储结构，就能撬动突破性的性能红利。

---

截至目前，本章讨论的算子融合与定制 Kernel 技术都需要我们修改模型代码或为特定算子编写底层 Kernel 来换取加速。

在底层计算剖析的最后一节，我们将转向另一类完全**与模型结构代码解耦**的通用加速利器——它们几乎适用于任何模型，且由于收益过于显著，早已成为整个行业的默认标配：**混合精度训练（Mixed Precision Training）**！

## 混合精度训练

在本书前面的多个章节中，我们反复提到低精度格式及其对激活值、模型参数和优化器状态显存占用的巨大影响。现在，是时候深入这些数值格式的内部比特结构，透彻理解它们各自的权衡、优势与局限了。

顾名思义，**混合精度训练（Mixed Precision Training）**是指在训练过程中混合使用多种不同的数值精度。PyTorch 张量的默认精度是单精度浮点数，即 **FP32（float32）**，每个数值占用 32 位（4 字节）。一个浮点数的所有可用比特被划分为三个部分：

- **符号位（Sign）**：最高位，决定该数值为正还是为负；
- **指数位（Exponent）**：控制数值的量级（即表示范围）；
- **尾数位（Mantissa / Fraction）**：决定数值的有效数字精度（即分辨率）。

![浮点数的三位一体比特结构：符号位（Sign）、指数位（Exponent）与尾数位（Mantissa）](assets/images/sign-mantissa-exponent.svg)

浮点数的原理可以类比大家熟悉的科学计数法，例如 $-5.734 \times 10^{7}$：最前面是符号，随后是有效数字（尾数），最后是幂次（指数）。借助这种表示方法，浮点数能够以自适应的精度覆盖极其宽广的数量级范围。虽然 `float32` 是默认格式，但 PyTorch 提供了多种不同位宽的浮点格式：

| 格式（Format） | 总比特数（Total bits） | 符号位（Sign） | 指数位（Exponent） | 尾数位（Mantissa） |
| :--- | :---: | :---: | :---: | :---: |
| `float32` | 32 | 1 | 8 | 23 |
| `float16` | 16 | 1 | 5 | 10 |
| `bfloat16` | 16 | 1 | 8 | 7 |
| `float8 (e4m3)` | 8 | 1 | 4 | 3 |
| `float8 (e5m2)` | 8 | 1 | 5 | 2 |

> 注：你可能好奇 `bfloat16` 中的字母 “b” 从何而来——该格式由 Google Brain 团队发明，因此 “b” 正是 “Brain” 的缩写。

缩减总比特数自然是有代价的（这里同样没有免费的午餐），但我们可以自主决定“在哪里付代价”——究竟是牺牲更多尾数位（损失精度），还是牺牲更多指数位（损失表示范围）。正因如此，8 比特浮点数也衍生出了两种主流格式，并直接以各自的指数位与尾数位命名（`e4m3` 与 `e5m2`），方便工程师按需选用。我们先来看看各种浮点格式能够覆盖的数值范围：

![FP32、BF16、FP16、FP8 (E5M2) 与 FP8 (E4M3) 的动态表示范围对比](assets/images/mixedprecision.png)

从图中可以清楚看到：`float32` 横跨了约 80 个数量级；`float16` 牺牲了大量动态范围，而 `bfloat16` 凭借同样的 8 位指数完整保留了 `float32` 的庞大范围。下探到 `float8` 后，范围进一步收窄，其中 `e5m2` 还能维持与 `float16` 相当的范围，而 `e4m3` 的动态范围则更为局促。

为什么某些格式能够保住表示范围，另一些却不能？让我们在区间 $[1, 2]$ 内均匀采样 10,000 个点，并将每个点舍入到对应格式中最近的可表示数值，以此直观考察它们的**分辨率（精度）**：

![区间 1 到 2 内 10,000 个采样点在各浮点格式下的量化舍入分辨率对比](assets/images/mixedprecision_2.png)

一目了然：`bfloat16` 之所以能在 16 比特下守住与 `float32` 相同的动态范围，付出的代价就是比 `float16` 牺牲了更多有效精度（尾数只有 7 位）。而在 `float8` 下情况更是严峻：在 $[1, 2]$ 区间内，`e4m3` 只能表示 7 个离散数值，`e5m2` 甚至只能表示 3 个！

衡量浮点格式分辨率的一个常用指标是**机器精度（Epsilon，即严格大于 1.00 的最小可表示数与 1.00 之差）**。从图中可以看出，`float32` 的 epsilon 远小于 $10^{-4}$（精确值为 $2^{-23} \approx 1.19 \times 10^{-7}$）；`float16` 约为 $10^{-3}$（$2^{-10} \approx 9.77 \times 10^{-4}$）；而 `bfloat16` 则还要再粗大约一个数量级（$2^{-7} \approx 7.81 \times 10^{-3}$）。

混合精度训练的核心目标，正是尽可能多地利用这些低精度格式来提速降显存，同时确保最终训练效果不逊于全精度（FP32）训练。事实证明，我们**无法**彻底抛弃 `float32`，通常仍须将训练流程中的若干关键环节保留在全精度下——这也是为什么低精度训练被称为**“混合精度（Mixed Precision）”训练**。

下面，我们先审视已经非常成熟的 16 比特（FP16/BF16）训练方案，再探索能否进一步突破到 8 比特（FP8）！

### FP16 与 BF16 训练

如果简单粗暴地把所有张量和算子直接切换为 `float16`，训练几乎必然失败，通常很快就会出现 Loss 发散（Divergence）。不过，开创性的混合精度训练论文提出了三项关键技巧，成功让 16 比特训练追平了 `float32` 的收敛质量：

1. **维护一份 FP32 主权重副本（Master Weights）**：纯 `float16` 权重面临两大隐患。一方面，训练过程中某些权重可能变得非常小，直接被舍入为 0；另一方面，即便权重本身并不接近 0，只要单步参数更新量（$\eta \cdot g$）过小，由于权重与更新量之间存在巨大的数量级悬殊，二者相加时更新量会被直接截断归零（下溢，Underflow）。一旦权重归零，后续再也没有梯度信号回传，参数就会永久“死亡”。保留一份 FP32 精度主权重并在 FP32 下执行参数更新，即可彻底规避此问题。
2. **损失缩放（Loss Scaling）**：梯度也面临同样的下溢风险——反向传播中的梯度值通常远小于 1，在 `float16` 有限的指数范围内极易下溢为 0。一个简单却极其有效的策略是：在反向传播前先将 Loss 乘以一个较大的缩放因子，让所有梯度整体上移到 `float16` 的安全表示区间内；反向传播结束后，在进行梯度裁剪（Gradient Clipping）和优化器更新之前，再将梯度除以同一因子还原（Unscale）。这样既防止了反向传播过程中的梯度下溢，又不会改变最终的数学更新结果。（注：由于 `bfloat16` 拥有与 `float32` 相同的 8 位指数，通常不再需要 Loss Scaling。）
3. **高精度累加（FP32 Accumulation）**：在 16 比特下执行求和、求平均等归约运算（以及矩阵乘内部的长点积累加）时，同样容易遭遇上溢或下溢。解决方案是在算子内部用 `float32` 累加中间结果，仅在最终写回输出张量时才将其转换回 16 比特精度。

凭借这三板斧，我们既获得了稳定的训练收敛，又借助更快的低精度硬件计算单元大幅拉升了训练吞吐量。

当然，作为一名充满好奇心的读者——而且一路读到这里，你多半已经对压榨极致吞吐量“上了瘾”——你一定会顺理成章地发问：我们还能比 16 比特更进一步、跑得更快吗？

答案是：也许可以！

### FP8 预训练

即便我们把通信与计算重叠做到尽善尽美，最终也一定会撞上硬件本身底层的理论 FLOPS 天花板——即硬件上单个算子的计算效率极限。这正是数值精度大显身手的时刻。例如，在 NVIDIA H100 GPU 上，**FP8 矩阵乘法（GEMM）的理论峰值 FLOPS 是 BF16 的整整 2 倍**，这使得更低精度的训练成为进一步突破性能瓶颈的诱人方向。

近期一系列前沿研究——包括 **FP8-LM**、**torchao** 以及 **DeepSeek-V3**——已经充分验证了 FP8 在大规模模型训练中的巨大潜力。然而，FP8 预训练也带来了一项严峻挑战：**训练稳定性**。在极低精度下，数值误差极易引发 Loss 发散，使得模型难以稳定复现高精度训练的最终效果。

众所周知，在固定模型规模下，学习率越高，训练就越容易失稳——这使得 FP8 预训练的调参尤为棘手。下面展示了一个典型的 FP8 训练 Loss 发散曲线与 BF16 基准的对比（支持交互式缩放查看）：

<iframe src="{{ 'assets/data/fp8/fp8_training_loss_curves.html' | relative_url }}" title="FP8 vs BF16 混合精度训练 Loss 曲线对比" data-height="540"></iframe>

首个公开报道的、超大规模且完全成功的 FP8 混合精度训练实践来自 **DeepSeek-V3**。作者对前向传播（Fprop）以及反向传播中的激活梯度计算（Dgrad）和权重梯度计算（Wgrad）进行了逐一精细拆解：与 BF16 混合精度训练的思路一脉相承，部分累加运算与主权重仍保留在高精度下，而最核心的三大矩阵乘法运算本身则在 FP8 下高速执行。

![DeepSeek-V3 FP8 混合精度训练计算流图：前向（Fprop）、激活反向（Dgrad）与权重反向（Wgrad）的精度编排](assets/images/fp8_diagram.png)

为了将数值从高精度（如 FP32 或 BF16）安全地映射到动态范围窄得多的低精度（如 FP16 或 FP8），我们必须对激活值的范围进行归一化缩放（例如除以张量的绝对值最大值 $\max|x|$）。在此基础上，DeepSeek-V3 进一步提出了一套**细粒度分块量化（Per-Tile Quantization）方案**：对输入/激活张量按 `1×128` 分块归一化，对权重按 `128×128` 分块归一化，并配套记录各分块的缩放因子（Scaling Factors）。这一细粒度策略极大地削弱了激活值中极端离群值（Outliers）对整个张量量化精度的破坏。此外，DeepSeek-V3 还在其技术报告的第 3.3 节中提出了一系列额外技巧，以进一步压低显存与通信开销。

下表汇总了几种具有代表性的 FP8 训练方案及其每参数显存开销对比：

| 训练方案 | GEMM 计算精度 | 主权重（Master Weights） | 梯度累加（Accumulated Grads） | 前向权重（Model Weights） | 梯度（Gradients） | 优化器状态（Optimizer States） | 每参数总显存占用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| BF16 + FP32 混合精度基线 | `bf16` | `fp32` | `fp32` | `bf16` | `bf16` | `fp32 + fp32` | $4 + 4 + 2 + 2 + 4 + 4 = 20$ bytes |
| 同上（无 FP32 梯度累加） | `bf16` | `fp32` | n/a | `bf16` | `bf16` | `fp32 + fp32` | $4 + 2 + 2 + 4 + 4 = 16$ bytes |
| Transformer Engine | `fp8` | n/a | n/a | `fp32` | `fp32` | `fp32 + fp32` | $4 + 4 + 4 + 4 = 16$ bytes（降低 20%） |
| FP8-LM（O3 级别） | `fp8` | `fp16` | `fp16` | `fp8` | `fp8` | `fp8 + fp16` | $2 + 2 + 1 + 1 + 1 + 2 = 9$ bytes（降低 55%） |
| DeepSeek-V3 | `fp8` | `fp32` | `fp32` | `fp8` | `bf16` | `bf16 + bf16` | $4 + 4 + 1 + 2 + 2 + 2 = 15$ bytes（降低 25%） |
| nanotron FP8 | `fp8` | `bf16` | `fp32` | `fp8` | `fp8` | `fp8 + fp8` | $2 + 4 + 1 + 1 + 1 + 1 = 10$ bytes（降低 50%） |

总体来看，截至 2025 年初，FP8 训练仍属于前沿演进中的实验性技术，相关方法仍在快速迭代。但鉴于其在算力翻倍与显存压缩上的显著优势，它极有可能在不久的将来取代 BF16 混合精度成为新一代行业标准。如果你想跟进开源的 FP8 训练工程实现，可以关注 Hugging Face nanotron 仓库中的[这份 PR](https://github.com/huggingface/nanotron/pull/70)。

将目光投向更远的未来，NVIDIA 下一代 **Blackwell** 架构芯片[已正式宣布](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)原生支持 **FP4** 训练——这无疑将再次推高训练速度上限，同时也必将把训练稳定性挑战推向全新的高度。

---

至此，我们跨越数十乃至数千张 GPU 的超大规模模型高速训练之旅便告一段落。现在，是时候让 GPU 集群缓缓降速，退后一步，全面总结我们一路走来所掌握的全部核心方法与工程智慧。
