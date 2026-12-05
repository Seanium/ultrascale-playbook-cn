## 数据并行（Data Parallelism）

> 🎧 **播客提示**：原版在线手册在此处附带了一段由 NotebookLM 生成的音频播客（*Data Parallelism and ZeRO: Scaling Model Training*），供边听边读。以下正文为本节的完整技术内容。

**数据并行（Data Parallelism，DP）**的核心思想是将完整模型复制到多张 GPU 上（我们将这些副本称为“模型实例”，model instances），并让每张 GPU 并行地在不同的微批次（micro-batch）数据上执行前向传播与反向传播——这正是“数据并行”名称的由来。你很可能已经在简单的训练示例中见过数据并行，但接下来我们会深入剖析其底层机制与高阶优化，因此即使你熟悉其大致思路，这一节依然值得细读。

![数据并行（DP）多卡模型复制与梯度同步架构示意图](assets/images/dp_diagram.png)

> 如果你对广播（broadcast）、聚集（gather）或全归约（all-reduce）等分布式集合通信模式尚不熟悉，可以先参阅[附录 A0：并行编程速成](../appendix/)。

由于每张 GPU 处理的是不同的微批次数据，因此每张 GPU 上计算出的梯度也各不相同。为了确保不同 GPU 上的模型实例在参数更新后保持完全一致，我们需要在反向传播阶段、优化器更新（optimizer step）之前，通过一种名为 **all-reduce（全归约）** 的操作对各模型实例的梯度求平均。

由此我们引入了第一个“分布式通信”原语——**all-reduce**，它负责在各个 GPU 实例与计算节点之间完成数据同步与通信。

![朴素数据并行：反向计算完成后再串行执行梯度 All-Reduce 的时间线](assets/images/dp_overlap1.svg)

一种朴素的数据并行实现会一直等到整个反向传播结束、拿齐全部梯度之后，再在所有 DP rank 之间触发一次 all-reduce 来同步这些梯度。然而，这种“先计算、再通信”的串行执行方式在工程上是**绝对的大忌**！正如上图所示，我们绝不希望 GPU 在通信期间处于空转等待状态。

相反，只要条件允许，我们就应当尽可能让通信与计算**重叠（overlap）**，使二者最大限度地并行发生。

接下来，我们依次看三项能够大幅超越朴素实现的关键优化！

#### **优化一：**将梯度同步与反向传播计算重叠

上述朴素 DDP 方案的主要缺陷在于：反向传播（*计算*）结束后，我们必须干等梯度同步（*通信*）完成才能更新参数。我们能否把这段通信与计算重叠起来？答案是肯定的！

正如前图与下图所示，某一层的梯度（粉色方块）完全不需要等到更靠前网络层（左侧粉色方块）的梯度算完才去归约求和。例如，只要最后一层的反向传播刚刚完成（最右侧方块），就可以立即启动该层梯度的聚集与求和，与此同时继续向左推进前面各层的反向计算。

![优化一：逐参数注册反向钩子，将梯度 All-Reduce 与前层反向计算重叠](assets/images/dp_overlap2.svg)

在 PyTorch 中，这可以通过为每个参数挂载一个 **all-reduce 钩子函数（hook function）** 来实现：一旦某个参数的梯度就绪，便立即触发它的 all-reduce 通信，而此时其他参数的梯度仍在计算之中。这样就能将绝大部分 all-reduce 通信与梯度计算重叠起来，显著提升训练效率。下面是一个用于挂载钩子的简洁实现：

```python
def register_backward_hook(self, hook):
    """
    Registers a backward hook for all parameters of the model that
    require gradients.
    """
    for p in self.module.parameters():
        if p.requires_grad is True:
            p.register_post_accumulate_grad_hook(hook)
```

将计算与通信重叠，可以大幅缩短等待整网梯度同步的停顿时间；在同一个训练步内，梯度同步（至少部分地）与反向传播并行执行，从而显著加速数据并行。下面给出 Picotron 中带通信重叠的朴素 DP 完整实现：

{% details 👉 Picotron 中带反向重叠的朴素 DP 实现（点击展开） %}
源码出处：[huggingface/picotron `data_parallel.py` L10–L60](https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/data_parallel/data_parallel.py#L10-L60)

```python
class DataParallelNaive(nn.Module):
    """
    Naive Data Parallelism. Not used in practice. But it is a good starting point
    to understand how data parallelism works. It implements a simple all-reduce
    operation to synchronize gradients across multiple processes, and a `no_sync`
    context manager to disable gradient synchronization.
    """
    def __init__(self, module):
        super().__init__()
        self.module = module
        # 是否在反向传播时同步梯度；梯度累积的非最后一步需设为 False
        self.require_backward_grad_sync = True
        self.register_backward_hook(self._allreduce_grads)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def register_backward_hook(self, hook):
        """Registers a backward hook for all parameters that require gradients."""
        for p in self.module.parameters():
            if p.requires_grad is True:
                p.register_hook(hook)

    def _allreduce_grads(self, grad):
        """Performs an all-reduce operation to synchronize gradients across processes."""
        if self.require_backward_grad_sync:
            dist.all_reduce(
                grad, op=dist.ReduceOp.SUM, group=pgm.process_group_manager.cp_dp_group
            )
            grad /= pgm.process_group_manager.cp_dp_world_size
        return grad

    @contextlib.contextmanager
    def no_sync(self):
        """Temporarily disable gradient synchronization during gradient accumulation."""
        self.require_backward_grad_sync = False
        yield
        self.require_backward_grad_sync = True
```
{% enddetails %}

这是我们在本书中遇到的第一个“**计算与通信重叠（overlapping computation and communication）**”范例——后续章节还会多次回到这一核心思想，它是榨干大规模集群扩展效率的必备手段。不过，我们还可以把效率再往前推进一步！

#### **优化二：**梯度分桶（Bucketing gradients）

GPU 上的操作处理大张量时，通常远比反复执行大量小张量操作更高效；分布式通信操作同样遵循这一规律。因此，我们可以把多个参数的梯度打包归入若干个**桶（bucket）**中，对同一桶内的所有梯度仅发起一次统一的 all-reduce，而不再为每个参数单独启动一次 all-reduce。其执行时间线大致如下图所示：

![优化二：将多个参数的梯度合并打包进桶（Bucket），以更少次数、更大粒度的 All-Reduce 重叠反向计算](assets/images/dp_overlap3.svg)

这就好比发货前先把散件装进大纸箱：运送少数几个大箱子，显然比逐个寄送成百上千个小包裹高效得多。通过对每个桶执行单次 all-reduce，我们能够显著降低通信启动开销并提升通信吞吐。

下面是带梯度分桶的 DP 实现代码：

{% details 👉 Picotron 中带梯度分桶（Bucketing）的 DP 实现（点击展开） %}
源码出处：[huggingface/picotron `data_parallel.py` L62–L171](https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/data_parallel/data_parallel.py#L62-L171)

```python
class DataParallelBucket(nn.Module):
    """
    Data Parallelism with gradients grouped into buckets to reduce communication overhead.
    """
    def __init__(self, module, bucket_cap_mb=25, grad_type=torch.float32):
        super().__init__()
        self.module = module
        self.require_backward_grad_sync = True
        grad_size = 2 if grad_type == torch.bfloat16 else 4  # float32 梯度占 4 字节
        bucket_size = bucket_cap_mb * 1024 * 1024 // grad_size
        self.bucket_manager = BucketManager(
            module.parameters(), pgm.process_group_manager.cp_dp_group, bucket_size, grad_type
        )
        self.register_backward_hook()
        self._post_backward_callback_set = False

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def backward(self, input_tensor, output_tensor, output_tensor_grad):
        return self.module.backward(input_tensor, output_tensor, output_tensor_grad)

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
                param.main_grad.add_(param.grad.data)  # 累加至连续主梯度缓冲区
                param.grad = None

                if self.require_backward_grad_sync:
                    if not self._post_backward_callback_set:
                        Variable._execution_engine.queue_callback(self._post_backward)
                        self._post_backward_callback_set = True
                    bucket_manager.mark_param_as_ready(param)
        return param_hook

    @contextlib.contextmanager
    def no_sync(self):
        """A context manager to disable gradient synchronization."""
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

#### **优化三：**与梯度累积的协同配合

最后，正如我们在[上一章](../single-gpu/)所见，**梯度累积（gradient accumulation）**通过连续执行多轮前向与反向传播来累加梯度，之后才调用 `optimizer.step()` 更新参数。当梯度累积与数据并行结合使用时，必须谨慎控制触发梯度同步的时机。

在朴素写法下，梯度累积期间的每一次反向传播都会自动触发一次 all-reduce，这显然是次优的——事实上，只需在最后一个累积步执行一次归约，数学效果完全等价，却能省下大量通信开销。

在 PyTorch 中，标准做法是在不需要执行归约的前若干次反向传播上使用 [`model.no_sync()`](https://github.com/pytorch/pytorch/blob/5ea67778619c31b13644914deef709199052ee55/torch/nn/parallel/distributed.py#L1408-L1435) 上下文管理器（装饰器）来临时关闭梯度同步。

> **📝 注：**
> 执行集合通信操作时，参与通信的张量在显存中必须是**连续（contiguous）**的，以避免额外的冗余内存拷贝。为了实现最优性能，系统通常会专门为通信预分配与激活值或模型参数同等大小的连续缓冲区（continuous buffers）。这一做法虽然加速了通信，但同时也会占用一部分训练期的峰值显存。

现在，让我们看看引入数据并行后，全局批次大小（global batch size）的计算公式发生了什么变化。

### 重新审视全局批次大小

加入数据并行路数与梯度累积步数后，我们可以将批次大小公式更新为：

$$bs = gbs = mbs \times \text{grad\_acc} \times dp$$

其中，$\text{grad\_acc}$ 表示梯度累积步数，$dp$ 表示用于数据并行的模型实例数量（并行度）。

在给定目标全局批次大小的前提下，我们就可以用数据并行进程数来置换梯度累积步数，从而直接加速训练。

在实践中，工程师总是倾向于尽可能增大数据并行规模（$dp$）而非依赖梯度累积（$\text{grad\_acc}$），因为数据并行天然是并行的，而梯度累积本质上是串行执行的。只有当可用 GPU 数量已经用满、单靠扩展数据并行仍不足以达到目标全局批次大小时，才会在数据并行之上叠加梯度累积。

> 延伸阅读：关于数据并行的深入剖析，推荐阅读这篇高质量技术文章：<https://siboehm.com/articles/22/data-parallel-training>。

能够将训练分布到不同样本上，为我们打开了第一个并行维度——我们称之为 **1D 并行**（后续章节将循序渐进地介绍另外 4 个并行维度）。

### 阶段小结：1D 数据并行配置实践

让我们快速总结一下配置首个 1D 数据并行训练任务的标准流程（一套实用的最优 DP 配置清单）：

1. **确定全局批次大小（按 token 计，`GBST`）**：通过查阅文献或运行收敛性消融实验，确定最优的全局批次 token 数。
2. **选定训练序列长度**：同样依据文献或实验选定序列长度。对于当前主流评测基准而言，2k–8k token 通常表现非常稳健（本文不展开具体训练配方，但各团队通常会在训练末期提升序列长度，混入更长上下文的样本，以获得现代模型的超长上下文能力）。
3. **测得单卡最大微批次（$mbs$）**：此时我们已确定样本数口径的全局批次大小（$gbs$）。在单张 GPU 上不断调大本地微批次大小 $mbs$，直至接近显存上限（OOM 之前的最大值）。
4. **计算梯度累积步数**：确定可用于目标 $dp$ 的 GPU 总数，用 $gbs$ 除以 $mbs \times dp$，即得到为凑齐目标 $gbs$ 所需的梯度累积步数。

> 例如，DeepSeek 和 Llama 系列模型在主预训练阶段均采用 4k token 的序列长度。
>
> 2k–8k 在预训练阶段效果良好的原因在于，互联网语料中更长的文档其实相当罕见。详细数据分析可参见 [Harm de Vries 的博客文章](https://www.harmdevries.com/post/context-length/)。

如果算出来的梯度累积步数小于 1——也就是说我们手头的 GPU 多到用不完（俗称“GPU 富豪” 🤑！）——我们有三种选择：不使用全部 GPU、探索更大的 $gbs$，或者测试调小 $mbs$ 能否进一步加快训练速度。在最后一种情况下，我们实际上是在用更小的 $mbs$ 换取更高的总体训练吞吐（牺牲了一部分单卡计算利用率以缩短总墙钟时间）。

来看一个具体算例：假设我们要训练一个现代大模型，目标 $gbs$ 为 4M tokens，序列长度为 4k，则每个训练步的全局批次为 $1024$ 条样本（取最接近的 2 的幂）。假设实测单张 GPU 显存最多只能放下 $mbs = 2$，且手头有 $128$ 张 GPU 可用：此时配合 $\text{grad\_acc} = 4$ 步梯度累积，就能精确达到每步 $2 \times 4 \times 128 = 1024$ 条样本（即 4M tokens）。那么，假如我们突然有了 $512$ 张 GPU 呢？只需保持 $mbs = 2$、把梯度累积步数设为 $1$，就能在保持 $gbs$ 与训练数学过程完全一致的同时，把训练速度直接拉高！

> **📝 注：**
> 必须牢记：当扩展到 $512+$ 张 GPU 规模时，取决于底层网络架构，通信操作会开始受限于**环延迟（ring latency，即信号沿通信环传播一圈所需的时间）**，导致我们不再能够完全掩盖 DP 通信耗时。这会拉低计算效率并拖累整体吞吐。一旦触及这一瓶颈，我们就应当开始探索其他并行维度。

尽管数据并行能够优雅地将梯度 all-reduce 同步与反向计算重叠起来以节省时间，但这种红利在大规模集群上会逐渐瓦解。原因何在？随着接入的 GPU 数量增至数百乃至数千张，跨卡协调的开销急剧膨胀，对网络带宽与延迟的要求超出了收益本身。结果是每新增一张 GPU，系统的整体扩展效率反而越来越低。

让我们通过一组真实基准测试，亲眼看看这一现象在实战中是如何发生的：

<iframe src="{{ 'assets/data/benchmarks/dp_scaling.html' | relative_url }}" title="数据并行跨 GPU 扩展吞吐效率" data-height="460"></iframe>

从上图可以清晰看到：一旦超过某个规模拐点，单卡吞吐量便开始大幅滑坡（例如从 DP=8 的约 $40.1\text{k}$ tokens/s/GPU 跌至 DP=256 的约 $15.7\text{k}$ tokens/s/GPU），而与此同时，**每张 GPU 的显存占用却纹丝不动**（恒定在约 $36.66\text{ GB}$），完全不会因为增加更多 DP rank 而下降。

**数据并行是我们跨多张 GPU 扩展训练的第一种（也是最简单的）策略。它的数学效果与梯度累积等价，但通过并行执行各微批次的前向与反向传播，直接提升了训练吞吐！**

然而，敏锐的读者想必已经注意到：这套方案隐含了一个前提——**单张 GPU 的显存至少得装得下一条输入样本（$mbs = 1$）的前向与反向计算**。现实却往往并非如此！如下图所示，参数量更大的模型即便开启了激活重计算（activation recomputation），单张 GPU 依然根本装不下：

> 提示：你可以用一个简单的心算法快速估算模型半精度权重本身的最低显存占用——把参数量乘以 2，例如 $70\text{B} \to 140\text{ GB}$（约 $133\text{ GiB}$）。

<iframe src="{{ 'assets/data/benchmarks/dp_ourjourney_memoryusage.html' | relative_url }}" title="数据并行与 ZeRO 各阶段单卡显存演变" data-height="460"></iframe>

此外我们也已经看到，超过一定扩展规模后，纯数据并行会遭遇显著的通信瓶颈。面对这些更大的模型或大批量训练场景，我们还有哪些出路？幸运的是，我们确实有办法——要么把一部分张量卸载（offload）到 CPU 内存，要么将权重、梯度和优化器状态张量**拆分（split）**到多张 GPU 设备上！接下来我们就深入剖析拆分策略。

张量拆分主要有两条技术路线：**并行化（parallelism，包括张量并行、上下文并行与流水线并行）**与**分片共享（sharding，如 DeepSpeed ZeRO 或 PyTorch FSDP）**。这两条路线在很大程度上彼此正交，在实战中完全可以组合使用！

由于分片（sharding）范式与数据并行血缘最近，我们先从研究 **ZeRO** 方法入手！

### ZeRO（零冗余优化器，Zero Redundancy Optimizer）

本节我们将介绍 DeepSpeed **ZeRO（Zero Redundancy Optimizer，零冗余优化器）**<d-cite key="rajbhandari2020zero"/>，这是一种专为消除 LLM 训练中显存冗余而设计的内存优化技术。

虽然数据并行是扩展训练规模的高效方式，但在每个 DP rank 上朴素地完整复制优化器状态、梯度和模型参数，造成了极其严重的显存冗余。ZeRO 通过沿着数据并行维度对优化器状态、梯度和模型参数进行**分区切分（partitioning）**来消除这种冗余，同时仍然允许各卡使用完整参数完成前向与反向计算。代价是它有时需要在 DP rank 之间引入更多通信，而这些通信未必总能被计算完全掩盖——我们很快就会逐一分析其中的权衡！

> 本书将重点剖析 ZeRO-1 到 ZeRO-3，这足以让你全面掌握 ZeRO 如何削减显存以及需要权衡哪些通信成本。若想了解 ZeRO-Offload、ZeRO-Infinity 等更多变体，可参阅 [DeepSpeed 官方文档](https://www.deepspeed.ai/tutorials/zero/)。

ZeRO 将显存切分划分为三个递进的优化阶段：

* **ZeRO-1**：切分优化器状态（optimizer state partitioning）
* **ZeRO-2**：切分优化器状态 + 梯度（optimizer state + gradient partitioning）
* **ZeRO-3**（在 PyTorch 中亦称 **FSDP**，即“完全分片数据并行”，Fully-Sharded Data Parallelism）：切分优化器状态 + 梯度 + 模型参数（optimizer state + gradient + parameter partitioning）

> 这里的“切分（partitioning）”特指沿 **DP 轴**进行的切分，因为 ZeRO 本质上属于数据并行范畴。后续章节我们还会看到如何沿其他维度切分。

你可能会疑惑：为什么能切分的清单里唯独少了**激活值（activations）**？因为每个 DP 模型副本接收的是**互不相同的微批次数据**，各 DP rank 上产生的中间激活值本来就各不相同、并不存在冗余副本，因此无法沿 DP 轴进行去冗余分片！

下面让我们精确算一算，ZeRO 的每一个阶段究竟能省下多少显存！

#### 重新审视显存占用

你可能还记得我们在[第一章](../single-gpu/)中剖析过标准训练下优化器状态、梯度与模型参数的显存开销。这里我们记模型的总参数量为 $\Psi$（此前记作 $N$，此处沿用 ZeRO 原论文 <d-cite key="rajbhandari2020zero"/> 的符号约定）。在使用 Adam 优化器的混合精度训练（详见[第 8 章混合精度训练](../gpu-deep-dive/)）中，各项需要存储的显存大小分别为：

* **模型参数**（半精度，即 BF16 / FP16）：$2\Psi$ 字节
* **模型梯度**（半精度，即 BF16 / FP16）：$2\Psi$ 字节
* **FP32 模型主权重与优化器状态**：$4\Psi + (4\Psi + 4\Psi) = 12\Psi$ 字节
* **FP32 模型梯度**：$4\Psi$ 字节（可选，仅在需要将梯度以 FP32 精度累积时计入）

若不以 FP32 累积梯度，单卡静态显存总计为 $2\Psi + 2\Psi + 12\Psi = 16\Psi$ 字节；若开启 FP32 梯度累积，则为 $2\Psi + 6\Psi + 12\Psi = 20\Psi$ 字节。为了分析简洁，下文先以不含 FP32 梯度累积的情形为主；如果你启用了 FP32 梯度累积，只需把额外的字节数加到受 ZeRO-2 与 ZeRO-3 影响的梯度项中即可。

ZeRO 的核心思路正是将这些对象沿 DP rank 均匀分片：每张卡只长期保存其中一片，仅在真正需要用到完整张量时才动态重建，从而将对应显存除以数据并行度 $N_d$：

![DP 基准与 ZeRO-1/2/3 各阶段单卡静态显存公式对比图](assets/images/zero_memory.svg)

图中，$\Psi$ 表示模型参数量，$k$ 表示优化器状态的显存乘数（如前所述，混合精度 Adam 下 $k = 12$），$N_d$ 表示数据并行度（DP degree）。

> 如果在 ZeRO-2 或 ZeRO-3 中同时启用了 FP32 梯度累积，只需在梯度显存项上额外加上 $\frac{4\Psi}{N_d}$ 即可。

你可以用下方的交互式计算器，亲手调节模型参数量 $\Psi$ 与数据并行路数 $N_d$，直观对比 ZeRO-0 / 1 / 2 / 3 的单卡静态显存与通信量变化：

<div class="interactive-widget" data-widget="hf-zero-compare"></div>

接下来，让我们逐一拆解每个 ZeRO 阶段的执行细节，看看上面这些公式究竟是如何得来的。先从 **ZeRO-1** 开始。

#### ZeRO-1：切分优化器状态

在朴素数据并行（vanilla DP）中，所有 rank 在反向传播后都会收集齐完全相同的梯度，然后各自并行执行一模一样的优化器更新。这显然存在大量重复计算与重复存储。我们能否在消除重复计算的同时省下显存？

在 **ZeRO-1** 中，优化器状态被均匀切分为 $N_d$ 份（$N_d$ 为 DP 路数）。这意味着分布在不同 DP rank 上的每个模型副本，只需维护总优化器状态的 $\frac{1}{N_d}$；在优化器更新步骤中，每张卡也只需更新自己负责的那 $\frac{1}{N_d}$ 份 FP32 主权重。

然而，到了下一个训练步的前向传播时，每个副本依然需要全部完整的模型参数。因此，我们必须在优化器更新之后新增一次 **all-gather**（这是我们遇到的第二种集合通信原语！），把各卡更新好的参数分片重新汇聚，使每个模型副本都拿到完整的新权重。

这正好解释了前图中的显存公式：$2\Psi + 2\Psi + \frac{k\Psi}{N_d}$！下面总结 ZeRO-1 单个训练步的完整操作序列：

1. **前向传播**：每个副本使用相同且完整的 BF16 参数，在各自的微批次数据上执行前向计算。
2. **反向传播**：每个副本在各自微批次上执行反向计算，得到完整的一套本地梯度。
3. **梯度 Reduce-Scatter**：对梯度执行一次 **reduce-scatter（归约散射）**（我们马上用动图直观解释这个原语）。
4. **局部优化器更新**：每个副本仅在本地维护的 $\frac{1}{N_d}$ 优化器状态上执行优化器更新，得到更新后的 $\frac{1}{N_d}$ 份 FP32 参数，并将其转换为对应的 $\frac{1}{N_d}$ 份 BF16 参数。
5. **参数 All-Gather**：对 BF16 参数执行一次 **all-gather**，将每张卡缺失的其余参数分片补齐回传到各个副本。这是 ZeRO 新引入的操作，朴素 DP 中并不存在。

> 注：**reduce-scatter 的速度是 all-reduce 的 2 倍！** *太棒了，我们又解锁了第三个通信原语！*

你可能会好奇这个“reduce-scatter”具体是怎么运转的、整个流程又长什么样——让我们通过下面这张动图，逐步走一遍完整的前向/反向/更新周期：

![ZeRO-1 单步前向、反向、Reduce-Scatter 梯度与 All-Gather 参数全流程动图](assets/images/dp_zero1.gif)

从实际通信的角度看，与朴素 DP 相比，ZeRO-1 只是把梯度的 all-reduce 替换成了 reduce-scatter，并在优化器步之后新增了一次全参数的 all-gather。其时间线如下图所示：

![ZeRO-1 通信与计算重叠时间线：反向重叠 Reduce-Scatter，更新后执行 All-Gather](assets/images/dp_zero1_overlap.svg)

如果你一直紧跟前面的讨论，一定还记得在朴素 DP 中可以把梯度 all-reduce 与反向传播计算重叠起来。在 ZeRO-1 中，我们同样可以研究如何高效地重叠新增的 BF16 参数 all-gather，主要有两种策略：

* **在优化器更新期间重叠**：一旦优化器完成第一片参数的更新，便立即发起该片的 all-gather，从而让通信与其余参数的更新计算并行。
* **在前向传播期间重叠**：将每一层参数的 all-gather 与前向计算逐层重叠。

> **📝 注：**
> 遗憾的是，上述精细重叠技巧手工实现起来并不轻松，往往需要复杂的钩子（hooks）与分桶（bucketing）机制。在实际工程中，我们完全可以直接使用 PyTorch 原生的 ZeRO-3/FSDP 实现，并将 `FSDPUnit` 设为整个模型（详见后文）。

在 ZeRO-1 中，优化器状态已经切分，这意味着每个副本只更新 $\frac{1}{N_d}$ 的参数状态。敏锐的读者或许已经察觉：既然本地优化器更新只需要那 $\frac{1}{N_d}$ 的梯度，那各个 DP rank 一开始就根本没必要把整套完整梯度都留在显存里！于是，**ZeRO-2** 顺理成章地登场了！

#### ZeRO-2：进一步加入**梯度切分**

既然每个副本只需要持有与自己那份优化器状态相对应的梯度分片，那么顺势把梯度也像优化器状态一样切分就再自然不过了。在反向传播过程中，我们不再对梯度执行全量 all-reduce，而是仅执行 **reduce-scatter**——每张卡只在显存中保留自己真正需要的那 $\frac{1}{N_d}$ 梯度分片，算完并归约好的其余梯度随用随释放，从而比 ZeRO-1 省下更多显存。

> 若启用 FP32 梯度累积，每张卡也只需维护 $\frac{1}{N_d}$ 份 FP32 梯度，用于累加从 reduce-scatter 收到的 BF16 梯度分片；在优化器步中，直接使用这 $\frac{1}{N_d}$ 份 FP32 梯度更新本地优化器状态分片即可。

![ZeRO-2 边反向边 Reduce-Scatter 释放非本地梯度分片的全流程动图](assets/images/dp_zero2.gif)

现在很容易看出，切分梯度后单卡静态显存公式变为：

$$2\Psi + \frac{2\Psi + k\Psi}{N_d}$$

随着 $N_d$ 增大，相比 DP 基准最高可节省接近 **$8\times$** 的显存！而在通信量方面，ZeRO-2 的过程与 ZeRO-1 完全一致（唯一区别在于反向过程中边通信边释放非本卡梯度）：二者都需要一次针对梯度的 reduce-scatter 以及一次针对全参数的 all-gather。因此，**ZeRO-2 在通信总量上依然与朴素 DP 完全等价**！

![ZeRO-2 通信与计算重叠时间线：反向边计算边 Reduce-Scatter 释放梯度](assets/images/dp_zero2_overlap.svg)

> 注：你会发现，除了实现略微复杂之外，相比 ZeRO-1 使用 ZeRO-2 几乎**没有任何额外开销**；正因如此，实战中 **ZeRO-2 通常是优于 ZeRO-1 的默认首选**。

既然优化器状态和梯度都切分掉了，我们到此为止了吗，还是能更进一步把剩下的最后一块也切掉？当然可以——**ZeRO-3** 来了！

#### ZeRO-3：进一步加入**模型参数切分**（FSDP）

到了第三阶段，我们将前述沿 DP 副本切分优化器状态与梯度的思想贯彻到底，把**模型参数本身**也一并切分到各个 DP 副本上。

> **📝 注：**
> 这一阶段在 PyTorch 原生实现中被称为 **FSDP（Fully Sharded Data Parallelism，完全分片数据并行）**。本书正文统一称之为 ZeRO-3，但凡看到 ZeRO-3 的地方，你都可以直接将其与 FSDP 等同理解。

那么问题来了：如果模型的全部参数都分散在不同 GPU 上，我们在实战中该怎么执行前向传播和反向传播呢？思路其实非常直白——**按需临时聚集（gather on demand）**！前向传播的执行过程如下图所示：

![ZeRO-3 前向传播示意图：逐层按需 All-Gather 完整参数，计算完即释放](assets/images/dp_zero3_fwd.svg)

在前向传播逐层推进时，我们按需把当前层所需的完整参数拉取到显存，用完之后立刻将其清空释放（flush），绝不在显存中多留一刻。反向传播的逻辑完全相同，只是沿网络层逆序执行，并在每层算完梯度后立即生成并归约各自的梯度分片：

![ZeRO-3 反向传播示意图：逐层再次 All-Gather 参数以计算梯度，再 Reduce-Scatter 保留本地梯度分片](assets/images/dp_zero3_bwd.svg)

另一个需要关注的开销在于：我们必须在整个前向与反向过程中持续不断地发起逐层 all-gather。相比 ZeRO-2，单个训练步总共多出了 $2 \cdot \text{num\_layers} - 1$ 次 all-gather 操作，而每一次通信都会伴随一小段**基础延迟（base latency）**开销，如下图所示：

![ZeRO-3 前向与反向逐层 All-Gather 参数、及时 Free 显存及反向 Reduce-Scatter 梯度时间线](assets/images/dp_zero3_overlap.svg)

让我们精确核算通信量：

* **前向传播阶段**：逐层按需对参数执行 all-gather，累计产生 $\Psi$ 的通信开销。
* **反向传播阶段（参数重建）**：由于前向用完参数后立刻就丢弃了，反向传播计算每层梯度时必须再做一次参数 all-gather，又产生 $\Psi$ 的通信开销。
* **反向传播阶段（梯度归约）**：与 ZeRO-2 相同，对梯度执行一次 reduce-scatter，同样产生 $\Psi$ 的通信开销。

三项相加，ZeRO-3 的总通信量为 **$3\Psi$**，而 ZeRO-2（及纯 DP）为 **$2\Psi$**。

听起来似乎增加了 $50\%$ 的通信负担，但在实践中往往并没有那么可怕——因为我们可以借助**预取（prefetching）**机制，将下一层参数的通信与当前层的计算重叠起来：在前向计算第 $n$ 层的同时，异步 all-gather 第 $n+1$ 层的权重；类似地，在反向计算第 $n$ 层的同时，异步 all-gather 第 $n-1$ 层的权重。当然，这种完美重叠同样存在规模上限——前提是 DP 规模不能扩得太大（经验法则：**DP 通常不应超过 512**）。

> 注：本书中我们用“DP”同时指代数据并行技术本身以及用于数据并行的 GPU 数量（即 $\text{DP} = \text{DP size} = \text{DP degree}$）。

回到显存公式，现在它终于演化到了终极形态：

$$\frac{2\Psi + 2\Psi + k\Psi}{N_d}$$

这意味着，只要不断增大 DP 规模 $N_d$，理论上我们可以把与模型状态（参数、梯度、优化器状态）相关的显存一路压低下去。但请务必注意：**ZeRO-3 对中间激活值显存毫无帮助**——要缓解激活显存，仍需配合前文讲过的激活重计算（activation checkpointing）与梯度累积。

**让我们总结一下迄今为止的数据并行与 ZeRO 之旅：借助 DP，我们只需增加模型副本就能大幅提升训练吞吐；而借助 ZeRO，通过将参数、梯度和优化器状态切分到各个 DP 副本上，哪怕原本单张 GPU 根本装不下的超大模型，现在也只需付出很小的通信代价就能顺利训练。**

> 如果想深入了解 FSDP1、FSDP2 以及它们背后的工程实现细节，推荐阅读[这篇优质的进阶博客](https://christianjmills.com/posts/mastering-llms-course-notes/conference-talk-012/)。

然而，这条路线依然存在天花板：首先，DP / ZeRO 要求单张 GPU 至少装得下模型的**单个层（layer）**；其次，ZeRO 只能切分参数、梯度和优化器状态，**无法切分激活显存**！回想我们在[激活显存剖析](../single-gpu/)中的结论：激活显存随序列长度和批次大小线性（甚至二次）增长。诚然我们可以强行压小序列长度和微批次，但在实际训练中，我们绝不想因为硬件显存限制而被迫只训练短序列。

<iframe src="{{ 'assets/data/benchmarks/zero3_memoryusage.html' | relative_url }}" title="ZeRO-3 单卡显存占用实测" data-height="460"></iframe>

为了彻底攻克这一瓶颈，是时候引入一条全新的、与数据并行正交的并行轴——**张量并行（Tensor Parallelism，TP）**。与依赖频繁参数通信的 ZeRO-3 截然不同，TP 主张同时跨设备切分参数、梯度、优化器状态**以及激活值**，并且完全不需要在 GPU 之间来回传输模型参数！

什么？这怎么可能做到？！让我们在[下一章](../tensor-parallelism/)一起揭开这套看似神奇的机制吧。🙂
