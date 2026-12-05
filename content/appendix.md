## 总结

恭喜你，亲爱的读者，你已经坚持读到了最后！我们一起完成了一段相当精彩的旅程：从理解如何在单张 GPU 上训练一个简单模型出发，一路掌握了在数千张 GPU 上高效训练 Llama-405B 和 DeepSeek-V3 等超大规模语言模型所需的各项精密技术。到了现在，你已经能够（相对）轻松地看懂像 Llama 3 的 4D 并行架构这样的系统示意图：

![Llama 3 的 4D 并行架构示意图](assets/images/conclusion_llama3_parallelism.png)

编排大规模 GPU 集群来高效训练大语言模型绝非易事。我们学习了如何优化 GPU 之间的计算与通信，使其在任何时刻都保持尽可能高的利用率。这包括根据给定模型和集群规模选择合适的并行策略、在可能的地方将通信与计算重叠，以及结合硬件底层布局编写自定义 kernel，以尽可能快的速度在 GPU 上执行算子。

你或许仍会觉得这门知识有些小众，只与少数从事大语言模型预训练的人有关。在历史上这或许确实如此，但随着 [AI 开发者社区](https://huggingface.co) 和模型规模的飞速增长，在推理、微调与训练中使用分布式技术的人群也在呈指数级扩大，分布式训练配置正变得越来越普遍。因此，深入钻研分布式技术的方方面面正逢其时。

这是一段漫长的学习之旅，但不仅对你如此！在 GPU 集群上运行数千次基准测试比我们预想的更具挑战性，我们也希望能与你分享自己在这段旅程中的一些收获与体会。

### 接下来做什么？

你现在已经对主要的分布式训练概念有了良好的全局认知，但与此同时，我们在不少工具和技术上还只是触及了表层。深入一个领域的方法有很多，以下是我们推荐的几个步骤：

* 精读一些里程碑式或最新的前沿论文。你可以在下方的「参考文献」中找到一份非常详尽的高影响力论文、博客文章与书籍清单。
* 从零开始亲手实现一个算法。通常只有自己完整写过一遍，一种方法才会真正「豁然开朗」。
* 深入一个广泛使用的训练框架并开始参与贡献：修复 bug、回复 issue 或实现新特性。这是进入任何机器学习领域最有效的方式！

我们希望这本手册能助你迈出分布式训练的第一步，并在 GPU 集群的轰鸣声中训练出下一代令人惊叹的模型！

---

**写给首批读者的最后几句话**：我们对这篇作品非常满意，因此决定印制一批限量实体印刷版，作为礼物赠予首批读者。

如果你是前 50 位在下方填写邮箱地址的读者，我们将在今年晚些时候完成印刷排版后联系你，寄出一本真正的实体书。

我们预计实体书大约在 100–150 页，涵盖与本博客相同的内容，但也会根据纸质书的阅读体验酌情精简或扩充部分内容。

如需申领实体版，请在以下 [Google 表单](https://forms.gle/e1GkAShUCtgcwnne8) 中填写你的邮箱地址。

无论你是首批读者，还是在很久之后才读到这篇手册，我们都非常高兴看到你享受这次知识分享。愿开源与开放科学的力量永远与你同在。

### 致谢

感谢 [Elie](https://huggingface.co/eliebak) 进行的细致审校，并使用 NotebookLM 制作了音频内容。特别感谢 [Hynek](https://huggingface.co/hynky) 对前端性能的优化。同时感谢 [Simon](https://huggingface.co/sbrandeis) 协助解决了 Hub 上的一些问题。

### 讨论区

如果你想讨论本手册的内容、提出问题、建议修改或只是打个招呼，欢迎在 [讨论区（Discussion Page）](https://huggingface.co/spaces/nanotron/ultrascale-playbook/discussions) 开启一个话题。

## 参考文献

### 里程碑式大语言模型扩展论文

[**Megatron-LM**](https://arxiv.org/abs/1909.08053)

提出了张量并行（Tensor Parallelism）以及用于训练大语言模型的高效模型并行技术。

[**Megatron-Turing NLG 530B**](https://developer.nvidia.com/blog/using-deepspeed-and-megatron-to-train-megatron-turing-nlg-530b-the-worlds-largest-and-most-powerful-generative-language-model/)

详细介绍了如何结合 DeepSpeed 与 Megatron-LM 框架训练 530B 参数规模的大模型。

[**PaLM**](https://arxiv.org/abs/2204.02311)

介绍了 Google 的 Pathways 语言模型，展示了其在数百项语言任务和推理能力上的卓越表现。

[**Gemini**](https://arxiv.org/abs/2312.11805)

介绍了 Google 的多模态模型架构，能够同时处理文本、图像、音频和视频输入。

[**Llama 3**](https://arxiv.org/abs/2407.21783)

《The Llama 3 Herd of Models》技术报告。

[**DeepSeek-V3**](https://arxiv.org/abs/2412.19437v1)

DeepSeek 关于 DeepSeek-V3 模型架构与训练系统的技术报告。

### 训练框架

[**Nanotron**](https://github.com/huggingface/nanotron)

Hugging Face 开源的大语言模型训练框架，支持多种并行策略。

[**Megatron-LM**](https://github.com/NVIDIA/Megatron-LM)

NVIDIA 开源的大语言模型训练框架，支持多种并行策略。

[**DeepSpeed**](https://www.deepspeed.ai/)

微软的深度学习优化库，提供 ZeRO 各阶段优化及多种并行策略。

[**FairScale**](https://github.com/facebookresearch/fairscale/tree/main)

面向大规模训练的 PyTorch 扩展库，提供多种并行与显存优化技术。

[**ColossalAI**](https://colossalai.org/)

集成多种优化技术的大规模模型训练系统。

[**torchtitan**](https://github.com/pytorch/torchtitan)

PyTorch 原生的大模型训练库。

[**GPT-NeoX**](https://github.com/EleutherAI/gpt-neox)

EleutherAI 的大语言模型训练框架，曾用于训练 GPT-NeoX-20B。

[**LitGPT**](https://github.com/Lightning-AI/litgpt)

Lightning AI 实现的前沿开源 LLM 训练库，注重可复现性。

[**DiLoCo**](https://github.com/PrimeIntellect-ai/OpenDiLoCo)

使用 DiLoCo 跨计算集群训练语言模型的开源实现。

[**torchgpipe**](https://github.com/kakaobrain/torchgpipe)

GPipe 流水线并行在 PyTorch 中的实现。

[**OSLO**](https://github.com/EleutherAI/oslo)

OSLO：面向大规模优化的开源框架（Open Source for Large-scale Optimization）。

### 调试与性能剖析

[**Speed profiling（速度性能剖析）**](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)

PyTorch 官方关于使用 Profiler 分析模型性能与瓶颈的教程。

[**Memory profiling（显存剖析）**](https://pytorch.org/blog/understanding-gpu-memory-1/)

全面理解并优化 PyTorch 中 GPU 显存使用的指南。

[**Memory profiling walkthrough on a simple example（基于简单示例的显存剖析演练）**](https://huggingface.co/blog/train_memory)

可视化并深入理解 PyTorch 中的 GPU 显存分配。

[**TensorBoard Profiler Tutorial（TensorBoard Profiler 教程）**](https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html)

使用 TensorBoard 性能剖析工具分析 PyTorch 模型的指南。

### 分布式训练技术

[**Data parallelism（数据并行）**](https://siboehm.com/articles/22/data-parallel-training)

深度学习中数据并行训练的详尽解析。

[**ZeRO**](https://arxiv.org/abs/1910.02054)

提出零冗余优化器（Zero Redundancy Optimizer），通过显存分片优化实现大模型训练。

[**FSDP**](https://arxiv.org/abs/2304.11277)

PyTorch 中的全分片数据并行（Fully Sharded Data Parallel）训练实现。

[**Tensor and Sequence Parallelism + Selective Recomputation（张量并行、序列并行与选择性重计算）**](https://arxiv.org/abs/2205.05198)

结合多种并行策略与选择性激活重计算以实现高效大规模训练的进阶技术。

[**Pipeline parallelism（流水线并行）**](https://developer.nvidia.com/blog/scaling-language-model-training-to-a-trillion-parameters-using-megatron/#pipeline_parallelism)

NVIDIA 关于在大模型训练中实现流水线并行的技术指南。

[**Breadth-First Pipeline Parallelism（广度优先流水线并行）**](https://arxiv.org/abs/2211.05953)

包含关于流水线并行（PP）各种调度策略的广泛讨论。

[**All-reduce**](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/)

对分布式训练中 Ring AllReduce 算法的详细解析。

[**Ring-flash-attention**](https://github.com/zhuzilin/ring-flash-attention)

将 Ring Attention 机制与 FlashAttention 相结合的高效长序列训练实现。

[**Ring attention tutorial（Ring Attention 教程）**](https://coconut-mode.com/posts/ring-attention/)

讲解 Ring Attention 核心概念与实现细节的教程。

[**ZeRO and 3D（ZeRO 与 3D 并行权衡）**](https://www.deepspeed.ai/tutorials/large-models-w-deepspeed/#understanding-performance-tradeoff-between-zero-and-3d-parallelism)

DeepSpeed 关于理解 ZeRO 与 3D 并行策略性能权衡的指南。

[**Mixed precision training（混合精度训练）**](https://arxiv.org/abs/1710.03740)

提出深度学习中的混合精度训练技术。

[**Visualizing 6D Mesh Parallelism（可视化 6D 网格并行）**](https://main-horse.github.io/posts/visualizing-6d/)

解释 6D 并行网格（Mesh）中所涉及的集合通信模式。

### 硬件与集群

[**Fire-Flyer — 万卡 PCIe 芯片集群**](https://www.arxiv.org/abs/2408.14158)

DeepSeek 关于设计 10,000 张 PCIe GPU 集群架构的技术报告。

[**Meta's 24k H100 Pods（Meta 2.4 万卡 H100 集群）**](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)

Meta 对其基于 NVIDIA H100 GPU 构建的超大规模 AI 基础设施的详细综述。

[**SemiAnalysis — 100k H100 cluster（十万卡 H100 集群剖析）**](https://www.semianalysis.com/p/100000-h100-clusters-power-network)

针对十万卡级 H100 GPU 集群及其对 AI 基础设施（电力与网络）影响的深度分析。

[**Modal GPU Glossary（Modal GPU 术语表）**](https://modal.com/gpu-glossary/readme)

写给人看的 CUDA 概念文档。

### 其他资源

[**Stas Bekman's Handbook（Stas Bekman 的 ML 工程手册）**](https://github.com/stas00/ml-engineering)

涵盖大语言模型训练方方面面的综合工程手册。

[**BLOOM training chronicles（BLOOM 训练编年史）**](https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/chronicles.md)

详实记录 BLOOM-176B 模型训练过程与挑战的工程日志。

[**OPT logbook（OPT 训练日志）**](https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/chronicles/OPT175B_Logbook.pdf)

Meta 记录 OPT-175B 模型训练全过程的详细日志。

[**Harm's law for training smol models longer（长训小模型的缩放规律）**](https://www.harmdevries.com/post/model-size-vs-compute-overhead/)

关于模型规模与训练计算开销关系的深入研究。

[**Harm's blog for long context（长上下文训练博客）**](https://www.harmdevries.com/post/context-length/)

从数据与训练成本角度对长上下文训练的研究。

[**GPU Mode**](https://www.youtube.com/@GPUMODE/videos)

一个专注于 GPU 底层优化的论文研读组与开发者社区。

[**EleutherAI YouTube 频道**](https://youtube.com/playlist?list=PLvtrkEledFjqOLuDB_9FWL3dgivYqc6-3&si=fKWPotx8BflLAUkf)

机器学习可扩展性与性能（ML Scalability & Performance）论文研读组视频。

[**Google JAX Scaling Book（Google JAX 扩展手册）**](https://jax-ml.github.io/scaling-book/)

《How to Scale Your Model》——TPU 与模型扩展系统指南。

[**@fvsmassa & @TimDarcet FSDP**](https://github.com/facebookresearch/capi/blob/main/fsdp.py)

约 500 行代码的独立 FSDP 实现。

[**thonking.ai**](https://www.thonking.ai/)

Horace He 的经典博客系列——《Making GPUs go BRRR...》。

[**Aleksa's ELI5 Flash Attention**](https://gordicaleksa.medium.com/eli5-flash-attention-5c44017022ad)

通俗易懂的 FlashAttention 原理解析。

[**TunibAI's 3D parallelism tutorial（TunibAI 3D 并行教程）**](https://github.com/tunib-ai/large-scale-lm-tutorials)

基于 PyTorch 的大规模语言模型训练教程。

## 附录

### A0：并行编程速成课

贯穿整本手册，我们将大语言模型的训练从单张 GPU 扩展到了数百乃至数千张 GPU。这一过程离不开在多台设备之间对权重、梯度与数据进行通信和同步。为了实现这一目标，分布式计算中有一套标准化的通信模式，称为***集合通信操作（collective operations）***。在本节中，我们将速览这些核心原语，包括 *Broadcast*、*AllReduce*、*Scatter* 等。让我们立刻开始！

最通用的设定是：我们拥有若干独立节点（node），它们可以是 CPU 核心、GPU 或计算服务器。每个节点先执行一部分本地计算，随后我们需要将计算结果或其一部分传递给其他节点，以便进入下一个计算步骤（$t+1$）：

![分布式节点计算与跨节点通信同步的通用模式](assets/images/a0_general.png)

有时我们需要将单个节点的结果发送给所有其他节点，有时则需要将各个节点的中间结果求和以得到全局汇总结果。通常情况下，会有一个具有特殊地位的节点扮演中心角色，在这里记为 `root`（根节点），它作为某些操作的目标节点或源节点。让我们从最简单的原语之一开始：**Broadcast（广播）**。

#### Broadcast（广播）

一种非常常见的模式是：Node 1 上存有一份数据，你想把它共享给所有其他节点，以便它们都基于这份数据进行计算。Broadcast 操作完成的正是这件事：

![Broadcast 操作示意图：将根节点数据完整复制到所有节点](assets/images/a0_broadcast.png)

PyTorch 原生提供了集合通信操作，因此我们可以轻松编写一个小示例来演示广播的工作方式。我们首先需要通过 `dist.init_process_group` 初始化一个进程组（process group），它会配置通信后端（我们稍后会介绍 NCCL），确定总共有多少个工作进程（即节点，world size），并为每个进程分配一个编号 `rank`（可通过 `dist.get_rank()` 获取），最后在各工作进程之间建立连接。

为了演示 `dist.broadcast` 操作，我们在 `rank=0` 上创建一个非零张量，而在其他工作进程上创建全零张量。接着，使用 `dist.broadcast(tensor, src=0)` 将 `rank=0` 的张量广播给所有其他 rank：

```python
import torch
import torch.distributed as dist

def init_process():
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(dist.get_rank())

def example_broadcast():
    if dist.get_rank() == 0:
        tensor = torch.tensor([1, 2, 3, 4, 5], dtype=torch.float32).cuda()
    else:
        tensor = torch.zeros(5, dtype=torch.float32).cuda()
    print(f"Before broadcast on rank {dist.get_rank()}: {tensor}")
    dist.broadcast(tensor, src=0)
    print(f"After broadcast on rank {dist.get_rank()}: {tensor}")

init_process()
example_broadcast()
```

你可以使用 `torchrun --nproc_per_node=3 dist_op.py` 运行上述脚本（需要 3 张 GPU，或根据实际 GPU 数量调整 `nproc_per_node`），你将看到如下输出：

```text
Before broadcast on rank 0: tensor([1., 2., 3., 4., 5.], device='cuda:0')
Before broadcast on rank 1: tensor([0., 0., 0., 0., 0.], device='cuda:1')
Before broadcast on rank 2: tensor([0., 0., 0., 0., 0.], device='cuda:2')

After broadcast on rank 0: tensor([1., 2., 3., 4., 5.], device='cuda:0')
After broadcast on rank 1: tensor([1., 2., 3., 4., 5.], device='cuda:1')
After broadcast on rank 2: tensor([1., 2., 3., 4., 5.], device='cuda:2')
```

很好，运行结果完全符合预期。注意，各 rank 打印的消息在实际运行时可能是乱序输出的，因为我们无法控制哪个进程的 `print` 语句先执行（这里为了便于阅读做了排序整理）。接下来，让我们转向 Reduce 和 AllReduce 模式！

#### Reduce 与 AllReduce（归约与全归约）

Reduce（归约）是分布式数据处理中最基础的模式之一。其核心思想是：通过某个函数 `f()`（例如求和或取平均）将分布在每个节点上的数据合并起来。在 Reduce 模式中，合并后的结果仅发送到 `root`（根节点）；而在 AllReduce 模式中，最终结果会被广播到所有节点：

![Reduce 与 AllReduce 操作对比示意图](assets/images/a0_reduce_allreduce.png)

当然，现实中并不存在一个神奇的「悬空」中央节点来执行这种归约操作；通常每个节点会在环形（ring）或树形（tree）拓扑结构中完成部分计算。举个简单例子：假设我们需要对每个节点上的数字求和，且节点按环形相连。第一个节点将它的数字发给相邻节点，该邻居把自己的数字加上收到的数字后再转发给下一个邻居。沿着环形走完一圈后，第一个节点就收到了总和。

下面是用代码执行简单 Reduce 求和操作的示例，我们通过 `op=dist.ReduceOp.SUM` 指定归约操作（更多支持的操作请参阅 [PyTorch 官方文档](https://pytorch.org/docs/stable/distributed.html#torch.distributed.ReduceOp)）：

```python
def example_reduce():
    rank = dist.get_rank()
    tensor = torch.tensor([rank + 1] * 5, dtype=torch.float32).cuda()
    print(f"Before reduce on rank {rank}: {tensor}")
    dist.reduce(tensor, dst=0, op=dist.ReduceOp.SUM)
    print(f"After reduce on rank {rank}: {tensor}")

init_process()
example_reduce()
```

注意，在 Reduce 操作中，只有目标节点 `dst` 上的张量会被更新：

```text
Before reduce on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
Before reduce on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
Before reduce on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')

After reduce on rank 0: tensor([6., 6., 6., 6., 6.], device='cuda:0')
After reduce on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
After reduce on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')
```

类似地，我们可以执行 AllReduce（此时无需指定目标节点 `dst`）：

```python
def example_all_reduce():
    tensor = torch.tensor([dist.get_rank() + 1] * 5, dtype=torch.float32).cuda()
    print(f"Before all_reduce on rank {dist.get_rank()}: {tensor}")
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    print(f"After all_reduce on rank {dist.get_rank()}: {tensor}")

init_process()
example_all_reduce()
```

此时，所有节点上都获得了相同的归约结果：

```text
Before all_reduce on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
Before all_reduce on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
Before all_reduce on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')

After all_reduce on rank 0: tensor([6., 6., 6., 6., 6.], device='cuda:0')
After all_reduce on rank 1: tensor([6., 6., 6., 6., 6.], device='cuda:1')
After all_reduce on rank 2: tensor([6., 6., 6., 6., 6.], device='cuda:2')
```

接下来看看下一组分布式通信操作。在许多实际场景中，每个节点独立完成复杂的局部计算后，我们需要在节点间共享各自的最终结果。此时用到的正是 **Gather** 与 **AllGather**。

#### Gather 与 AllGather（收集与全收集）

Gather 和 AllGather 与 Broadcast 很相似，因为它们都是在节点间分发数据而不修改数据内容。与 Broadcast 的主要区别在于：它们并非把单个节点的一份值复制给所有人，而是每个节点各自持有一块独立的数据，我们希望要么将所有数据收集到单个节点上（Gather），要么让每个节点都收集到全部数据（AllGather）。一图胜千言，让我们直接看图：

![Gather 与 AllGather 操作对比示意图（虚线表示已在本地、无需搬运的数据）](assets/images/a0_gather_allgather.png)

注意，图中的虚线表示部分数据实际上无需移动（因为它原本就已经位于该节点上）。

在 Gather 操作中，我们需要在目标节点上预先准备一个容器对象来存放收集到的张量，在本例中即 `gather_list`：

```python
def example_gather():
    tensor = torch.tensor([dist.get_rank() + 1] * 5, dtype=torch.float32).cuda()
    if dist.get_rank() == 0:
        gather_list = [
            torch.zeros(5, dtype=torch.float32).cuda()
            for _ in range(dist.get_world_size())
        ]
    else:
        gather_list = None
    print(f"Before gather on rank {dist.get_rank()}: {tensor}")
    dist.gather(tensor, gather_list, dst=0)
    if dist.get_rank() == 0:
        print(f"After gather on rank 0: {gather_list}")

init_process()
example_gather()
```

可以看到，`gather_list` 确实包含了所有 rank 的张量：

```text
Before gather on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
Before gather on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
Before gather on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')

After gather on rank 0: [tensor([1., 1., 1., 1., 1.], device='cuda:0'),
                         tensor([2., 2., 2., 2., 2.], device='cuda:0'),
                         tensor([3., 3., 3., 3., 3.], device='cuda:0')]
```

改为 AllGather 示例时，唯一需要调整的就是让每个节点都准备好接收结果的占位容器：

```python
def example_all_gather():
    tensor = torch.tensor([dist.get_rank() + 1] * 5, dtype=torch.float32).cuda()
    gather_list = [
        torch.zeros(5, dtype=torch.float32).cuda()
        for _ in range(dist.get_world_size())
    ]
    print(f"Before all_gather on rank {dist.get_rank()}: {tensor}")
    dist.all_gather(gather_list, tensor)
    print(f"After all_gather on rank {dist.get_rank()}: {gather_list}")

init_process()
example_all_gather()
```

可以看到，现在每个节点都拥有了全部数据：

```text
Before all_gather on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
Before all_gather on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
Before all_gather on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')

After all_gather on rank 0: [tensor([1., 1., 1., 1., 1.], device='cuda:0'),
                             tensor([2., 2., 2., 2., 2.], device='cuda:0'),
                             tensor([3., 3., 3., 3., 3.], device='cuda:0')]
After all_gather on rank 1: [tensor([1., 1., 1., 1., 1.], device='cuda:1'),
                             tensor([2., 2., 2., 2., 2.], device='cuda:1'),
                             tensor([3., 3., 3., 3., 3.], device='cuda:1')]
After all_gather on rank 2: [tensor([1., 1., 1., 1., 1.], device='cuda:2'),
                             tensor([2., 2., 2., 2., 2.], device='cuda:2'),
                             tensor([3., 3., 3., 3., 3.], device='cuda:2')]
```

那么 Gather 的逆操作是什么呢？假设所有数据都在一个节点上，我们希望将其切片并分发给各个节点，甚至在分发前对来自各节点的数据先执行某种归约运算？这时就可以使用 **Scatter**，或者在中间包含归约运算时使用 **ReduceScatter**。

#### Scatter 与 ReduceScatter（散射与归约散射）

顾名思义，Scatter（散射）的目标是将单个节点上的数据切分成片，分别分发给所有节点。因此它不同于将完整副本发给所有节点的 Broadcast，而是 Gather 的逻辑逆操作。

ReduceScatter 模式则稍复杂一些：类似 AllReduce，你先对来自所有节点的数据执行归约运算（如求和），但不同于 AllReduce 让每个节点都收到完整结果张量，ReduceScatter 只把归约结果均匀切分并分发，每个节点仅收到结果张量中的一个分片：

![Scatter 与 ReduceScatter 操作对比示意图](assets/images/a0_scatter_reducescatter.png)

在代码写法上，Scatter 与 Gather 恰好相反：我们不是准备一个目标张量列表，而是在源节点上准备一个待分发的源张量列表，并指定 `src`：

```python
def example_scatter():
    if dist.get_rank() == 0:
        scatter_list = [
            torch.tensor([i + 1] * 5, dtype=torch.float32).cuda()
            for i in range(dist.get_world_size())
        ]
        print(f"Rank 0: Tensor to scatter: {scatter_list}")
    else:
        scatter_list = None
    tensor = torch.zeros(5, dtype=torch.float32).cuda()
    print(f"Before scatter on rank {dist.get_rank()}: {tensor}")
    dist.scatter(tensor, scatter_list, src=0)
    print(f"After scatter on rank {dist.get_rank()}: {tensor}")

init_process()
example_scatter()
```

运行后可以看到，原本全零的张量被 `scatter_list` 中对应的分片填充了：

```text
Rank 0: Tensor to scatter: [tensor([1., 1., 1., 1., 1.], device='cuda:0'),
                            tensor([2., 2., 2., 2., 2.], device='cuda:0'),
                            tensor([3., 3., 3., 3., 3.], device='cuda:0')]
Before scatter on rank 0: tensor([0., 0., 0., 0., 0.], device='cuda:0')
Before scatter on rank 1: tensor([0., 0., 0., 0., 0.], device='cuda:1')
Before scatter on rank 2: tensor([0., 0., 0., 0., 0.], device='cuda:2')

After scatter on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
After scatter on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
After scatter on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')
```

为了更清晰地演示 ReduceScatter 的逻辑，我们来构造一组更有趣的数据：在每个节点上创建一个由 2 元向量组成的列表，向量元素根据节点 rank 带有偏移与幂次（单靠想象有点抽象，直接看下面的代码和输出即可）：

```python
def example_reduce_scatter():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    input_tensor = [
        torch.tensor([(rank + 1) * i for i in range(1, 3)], dtype=torch.float32).cuda()**(j + 1)
        for j in range(world_size)
    ]
    output_tensor = torch.zeros(2, dtype=torch.float32).cuda()
    print(f"Before ReduceScatter on rank {rank}: {input_tensor}")
    dist.reduce_scatter(output_tensor, input_tensor, op=dist.ReduceOp.SUM)
    print(f"After ReduceScatter on rank {rank}: {output_tensor}")

init_process()
example_reduce_scatter()
```

打印结果清楚地展示了我们构造的数据模式以及 ReduceScatter 的效果：rank 0 收到了所有节点第 1 个张量的和，rank 1 收到了所有节点第 2 个张量的和，以此类推：

```text
Before ReduceScatter on rank 0: [tensor([1., 2.], device='cuda:0'),
                                 tensor([1., 4.], device='cuda:0'),
                                 tensor([1., 8.], device='cuda:0')]
Before ReduceScatter on rank 1: [tensor([2., 4.], device='cuda:1'),
                                 tensor([4., 16.], device='cuda:1'),
                                 tensor([8., 64.], device='cuda:1')]
Before ReduceScatter on rank 2: [tensor([3., 6.], device='cuda:2'),
                                 tensor([9., 36.], device='cuda:2'),
                                 tensor([27., 216.], device='cuda:2')]

After ReduceScatter on rank 0: tensor([6., 12.], device='cuda:0')
After ReduceScatter on rank 1: tensor([14., 56.], device='cuda:1')
After ReduceScatter on rank 2: tensor([36., 288.], device='cuda:2')
```

接下来，让我们快速了解一种借助 ReduceScatter 和 AllGather 实现 AllReduce 的常见高效算法：**Ring AllReduce**。

#### 重点聚焦：Ring AllReduce

***Ring AllReduce*** 是 AllReduce 的一种专为可扩展性优化的经典实现。相比于让所有设备两两直接通信（容易造成通信瓶颈），Ring AllReduce 将整个过程拆解为两个核心阶段：**ReduceScatter** 与 **AllGather**。具体工作原理如下：

1. **ReduceScatter 阶段**
   * 每台设备将自己的数据（例如梯度）切分为 $N$ 块（$N$ 为 GPU 数量），并将其中一块发送给环形拓扑中的下一个邻居；与此同时，从另一个邻居接收一块数据。
   * 每当设备收到一块数据，就将其累加（归约）到自己对应的本地数据块上。
   * 该过程沿环持续推进 $N-1$ 步，直至每台设备都持有一块完整的归约结果——即所有设备在该分片上的梯度总和。
2. **AllGather 阶段**
   * 接下来，每台设备需要收集其他设备上已经完成归约的数据块。
   * 每台设备将自己持有的完整归约块发送给邻居，并从另一侧邻居接收归约块。
   * 各设备不断转发收到的完整归约块，持续 $N-1$ 步，直到每台设备都拥有所有完整归约块，从而得到全局求和后的完整梯度。

下面用两组动图来演示这一过程，假设有 5 张 GPU，每张 GPU 持有一个长度为 5 的张量。第一张动图展示 ReduceScatter 阶段，结束时每张 GPU 都获得了对应分片的完整归约结果（橙色矩形）：

![Ring AllReduce 第一阶段：ReduceScatter 动画演示（5 张 GPU）](assets/images/a0_reduce_scatter.gif)

第二张动图展示 AllGather 阶段，结束时每张 GPU 都获得了 AllReduce 的完整结果：

![Ring AllReduce 第二阶段：AllGather 动画演示（5 张 GPU）](assets/images/a0_all_gather.gif)

你可能已经注意到，在 ReduceScatter 和 AllGather 两个阶段中，$N$ 张 GPU 中的每一张都需要分别发送和接收 $N-1$ 次。设参与求和的数组总元素数为 $K$，则每次传输中每张 GPU 发送 $\frac{K}{N}$ 个数值。因此，每张 GPU 在整个过程中总共传输的数据量为：

$$2 \times (N-1) \times \frac{K}{N}$$

当 GPU 数量 $N$ 较大时，$\frac{N-1}{N} \to 1$，因此每张 GPU 的总通信量近似为 $2 \times K$（其中 $K$ 为总参数量）。

**关于 AllReduce，有两条核心结论需要牢记：**

1. 当 GPU 数量 $N$ 较大时，AllReduce 的单卡通信开销近似为 $2K$。
2. 一次 AllReduce 操作可以拆解为一次 ReduceScatter 加上一次 AllGather；这两者各自的通信开销均为 AllReduce 的一半，即近似为 $K$。

可以看到，即使节点间的互连带宽有限，Ring AllReduce 也能将其充分利用起来。

至此我们已经掌握了分布式通信的主要构建模块，但在进入实战前，让我们先看一种用于同步的特殊操作：**Barrier（屏障）**。

#### Barrier（屏障同步）

***Barrier*** 是一种用于同步所有节点的简单原语。在所有节点全部到达屏障之前，屏障不会解除；只有当全部节点就位后，它们才被允许继续执行后续计算：

![Barrier 同步屏障示意图：所有节点必须全部到达后才继续执行](assets/images/a0_barrier.png)

我们可以通过给不同节点设置不同的休眠时间来模拟慢节点，观察它们全部通过屏障所需的耗时：

```python
import time

def example_barrier():
    rank = dist.get_rank()
    t_start = time.time()
    print(f"Rank {rank} sleeps {rank} seconds.")
    time.sleep(rank)  # 模拟各节点不同的处理耗时
    dist.barrier()
    print(f"Rank {rank} after barrier time delta: {time.time() - t_start:.4f}")

init_process()
example_barrier()
```

可以看到，尽管 rank 0 完全没有休眠，它仍然等待了 2 秒才通过屏障：

```text
Rank 0 sleeps 0 seconds.
Rank 1 sleeps 1 seconds.
Rank 2 sleeps 2 seconds.

Rank 0 after barrier time delta: 2.0025
Rank 1 after barrier time delta: 2.0025
Rank 2 after barrier time delta: 2.0024
```

使用这种全局同步时需要格外谨慎，因为它会打破并行独立执行带来的优势，从而可能拖慢整体进度。在许多场景下，允许较快的节点提前开始处理下一个任务反而是完全合理的，因为它在下一次迭代中可能变慢，整体延迟会在多次迭代中被自然摊平。

在进入实际的分布式训练实现之前，让我们先解开最后一个谜题：NCCL 究竟是什么？

#### NCCL：NVIDIA 集合通信库

在多张 GPU 上训练大模型时，我们未必总能挖到真金，但几乎总会遇到「镍」（NCCL，发音同 nickel 🥁）！它究竟是什么？

PyTorch 支持多个实现集合通信的底层库：经典的 ***MPI***（Message Passing Interface）、Meta 开发的 ***Gloo***，以及 ***NCCL***（NVIDIA Collective Communications Library）。它们在集合通信模式上提供相似的功能，但针对不同的硬件架构进行了优化：NCCL 专为高效的 GPU–GPU 通信而设计，而 MPI 和 Gloo 主要面向 CPU–CPU 或 CPU–GPU 通信。PyTorch 官方提供了一份[极佳的后端选型指南](https://pytorch.org/docs/stable/distributed.html#which-backend-to-use)，归结起来核心原则如下：

* GPU 训练：使用 **NCCL**
* CPU 训练：使用 **Gloo**

决策树中还有一些更细致的考量，留给读者查阅上述 PyTorch 官方文档深入探索。

现在你已经掌握了分布式训练的基础通信原语，应该能够轻松顺畅地理解本手册的全部内容了。

### A1：分布式训练性能剖析

#### Kernel（算子内核）性能剖析

我们先假设待剖析的 kernel 已经集成在 PyTorch 中。以一个简单的算子为例：PyTorch 中实现的层归一化函数 `torch.nn.functional.layer_norm`。剖析其底层 kernel 有多种方式。最直接的方法似乎是使用 Python 的 `time` 模块；然而，由于 CUDA 操作是**异步执行**的，用这种方式计时只会测得 Python 端发起 kernel 启动（kernel launch）的开销，而非 kernel 在 GPU 上的真实执行时间。

为解决这一问题，我们可以使用 `torch.cuda.Event` 进行精确计时，并调用 `torch.cuda.synchronize()` 确保等待 GPU 上的 kernel 全部执行完毕。代码示例如下：

```python
def profile_pytorch(func, input):
    # 创建 CUDA Event 以追踪时间（CUDA 操作是异步执行的）
    start = torch.cuda.Event(enable_timing=True)  # 标记起始时间的 Event
    end = torch.cuda.Event(enable_timing=True)    # 标记结束时间的 Event
    # 预热（Warmup），消除首次运行的初始化开销，避免影响真实性能测量
    for _ in range(10):
        func(input)
    # 在执行目标函数前记录起始时间
    start.record()
    func(input)  # 调用待剖析的函数
    # 在函数调用后记录结束时间
    end.record()
    # 同步 CUDA 流，确保在计算耗时前所有 GPU 操作均已执行完成
    torch.cuda.synchronize()
    # 计算并返回耗时（单位：毫秒）
    return start.elapsed_time(end)
```

一种更高效的方法是像前文所述那样使用 **PyTorch Profiler**。来看下面这段示例：

```python
import torch
import torch.nn.functional as F

def pytorch_layer_norm(input):
    return F.layer_norm(input, input.size()[1:])

a = torch.randn(10000, 10000).cuda()

with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,   # 剖析 CPU 活动
        torch.profiler.ProfilerActivity.CUDA,  # 剖析 CUDA 活动
    ],
    # 定义 Profiler 的调度计划
    schedule=torch.profiler.schedule(
        wait=1,    # 等待 1 个迭代后再开始剖析
        warmup=3,  # 预热 3 个迭代使性能趋于稳定
        active=2,  # 正式记录 2 个活跃迭代
        repeat=1,  # 整个调度周期重复 1 次
    ),
    on_trace_ready=torch.profiler.tensorboard_trace_handler('.'),
) as p:
    for iter in range(10):
        pytorch_layer_norm(a)
        p.step()

# 按 CUDA 总耗时排序打印汇总剖析结果（限制显示前 8 行）
print(p.key_averages().table(sort_by="cuda_time_total", row_limit=8))
```

这段代码会按总 CUDA 耗时排序打印聚合后的剖析表，输出如下：

![PyTorch Profiler 输出的 LayerNorm 算子 CUDA 耗时汇总表](assets/images/a1_kernels.png)

你也可以像前文介绍的那样，在 `chrome://tracing/` 中加载并查看 trace 文件。

> **💡 提示**
>
> 如果你是第一次使用该工具，可以用键盘左右方向键在时间轴上平移，按住 **Alt** 键同时左右滚动鼠标滚轮（或配合触控板手势）进行缩放。

放大后，你可以在 trace 中清晰观察到调用 `layer_norm` 时的完整操作流水：

![chrome://tracing 中放大后的 layer_norm CPU 到 GPU 执行链路追踪图](assets/images/a1_profile_trace.png)

整个调用链从 CPU 侧（上半部分）的 `aten::layer_norm` 开始，进入 `aten::native_layer_norm`，随后调用 `cudaLaunchKernel`。由此过渡到 GPU 侧，最终执行 `vectorized_layer_norm_kernel`。

> **📝 说明**
>
> 你可以通过在 profiler 中设置 `profile_memory=True` 来开启显存剖析，但这会使生成的 trace 文件变得更复杂。

PyTorch Profiler 适合快速获得性能概览，而 **NVIDIA Nsight Compute（`ncu`）** 则能提供更深层次的 GPU 硬件洞察，包括每个 kernel 的详细执行时间与显存带宽利用率。运行它的命令非常简单：

```bash
ncu --set full python layer_norm.py
```

其中 `layer_norm.py` 是一个仅执行层归一化函数的简单脚本。上述命令会在终端输出日志，而更高效的可视化方式是通过 `-o` 参数导出报告文件：

```bash
ncu --set full -o output python layer_norm.py
```

随后用 Nsight Compute GUI 打开 `output.ncu-rep` 文件，你将看到类似下方的界面：

![NVIDIA Nsight Compute（ncu）对 LayerNorm kernel 的计算与显存利用率分析报告](assets/images/a1_ncu.png)

界面中会给出关于计算与显存利用率的明确告警，以及如何进一步平衡计算与访存、提升占用率（occupancy）的优化建议。

#### C++ 扩展（CPP Extension）

如果你想剖析的 kernel 尚未集成到 PyTorch 中，可以借助 PyTorch 的 `cpp_extension` 模块轻松编译并运行自定义 CUDA 代码。流程非常直接：只需将 CUDA kernel 写入一个 `.cu` 文件，然后在 Python 中通过 `cpp_extension.load` 加载即可。

以下是一个简单向量加法 `add` kernel 的 `.cu` 文件示例：

```cpp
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
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        output.data_ptr<float>(),
        x.size(0)
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_cuda", &add_cuda, "Vector addition (CUDA)");
}
```

以及用于编译并加载该 kernel 的 Python 脚本：

```python
import torch
from torch.utils.cpp_extension import load

# 加载并实时编译 CUDA 扩展
vector_add = load(
    name="vector_add",
    sources=["add_kernel.cu"],
    verbose=True
)

# 定义输入张量
size = 10000
x = torch.randn(size, device='cuda')
y = torch.randn(size, device='cuda')
output = torch.empty(size, device='cuda')

# 运行自定义 CUDA kernel
vector_add.add_cuda(x, y, output)
```

借助这一方法，你就可以像前面演示的那样，使用 PyTorch Profiler 或 NVIDIA Nsight 工具对任意自定义 CUDA kernel 进行性能剖析。

### A2：LLM 训练中的典型规模

让我们对大语言模型训练中各类张量与计算量的典型规模建立直观量感。在讨论显存或计算时，我们经常以「元素（elements）」为单位计数——可以将其理解为张量中的数值个数。要换算为实际字节数（bytes），只需乘以每个数值的位宽即可（例如 BF16 为 2 字节，FP32 为 4 字节）。

以下是一些快速估算的参考量级：

* **输入 token 数**：每个微批次（micro-batch）处理 $\text{seq} \cdot \text{mbs}$ 个 token，其中 $\text{mbs}$ 为微批次大小（micro-batch size），$\text{seq}$ 为序列长度。
* **激活值（隐藏状态，hidden states）**：对于单个 Transformer 层，隐藏状态张量的规模为 $\text{seq} \cdot \text{mbs} \cdot h$ 个元素。
* **模型权重与梯度**：模型中的每个权重矩阵（例如线性层）大约包含 $h^2$ 个元素（按单个权重矩阵计）。梯度的大小与权重相同。
* **优化器状态**：对于每个权重矩阵（含 $h^2$ 个元素），如果使用 Adam 优化器并配合混合精度训练，需要以 FP32 精度保存一阶动量（momentum）和二阶方差（variance）状态（按 BF16 等效元素计为 $2 \times 2h^2$），外加 FP32 主权重（master weights，按 BF16 等效元素计为 $2h^2$）。因此每个权重矩阵的优化器状态总计约占 $6h^2$（按 BF16 元素规模计，即 $12h^2$ 字节）。
* **模型总参数量**：每个 Transformer 块（block）包含：
  * 注意力（Attention）参数：
    * QKV 投影：$3h^2$ 个参数
    * 输出投影：$h^2$ 个参数
  * 采用门控线性单元（GLU）的 MLP 参数：
    * Gate 与 Up 投影：$8h^2$ 个参数（2 个尺寸为 $h \times 4h$ 的矩阵）
    * Down 投影：$4h^2$ 个参数（1 个尺寸为 $4h \times h$ 的矩阵）
  * 单层块总参数量：使用 GLU MLP 时为 $16h^2$，不使用 GLU 时为 $12h^2$。
  * 整个模型主体参数量：$16h^2 \cdot \text{num\_layers}$（使用 GLU）。
  * 额外参数：
    * 输入词嵌入（Input embeddings）：$\text{vocab\_size} \cdot h$
    * 语言模型输出头（LM head）：$\text{vocab\_size} \cdot h$（若未与输入词嵌入共享权重）
    * 位置编码嵌入（若使用可学习位置编码）：$\text{max\_seq\_len} \cdot h$
* **前向与反向传播计算量（FLOPs）**：前向传播的粗略计算量估计为 $2 \cdot \text{num\_tokens} \cdot \text{num\_params}$，反向传播计算量是前向的两倍，即 $4 \cdot \text{num\_tokens} \cdot \text{num\_params}$。

> **📝 说明**
>
> 更精确的前向 + 反向传播总 FLOPs 公式为 $6 \cdot \text{seq\_len} \cdot \text{num\_params} + 12 \cdot \text{num\_layers} \cdot h \cdot \text{seq\_len}^2$（单条序列计），其中第二项计入了注意力机制随序列长度呈二次方增长的计算开销；但为了简化推导，我们在后文近似假设 $\text{seq\_len} \ll h$（或相对线性层占比较小）。

### A3：计算与通信重叠的数学分析

利用上一节的量级公式，我们可以定量估算在分布式训练中，计算与通信何时能够有效重叠。我们先以数据并行（ZeRO-0）为例。

#### 数据并行通信分析

需要通信的总梯度规模为：

* 梯度量 = 参数量 $\approx \text{num\_layers} \cdot 16h^2$

在反向传播期间，这些梯度会被分桶（bucket，默认大小 25 MB）进行通信。对每个桶执行 AllReduce 的通信时间为：

$$t_{\text{comm}} = t_{\text{comm\_bucket}} = \frac{\text{bucket\_size} \cdot 2(\text{DP}-1)}{\text{DP} \cdot \text{peak\_bw}}$$

> **📝 说明**
>
> 在带宽计算中，我们使用的是 [NCCL 官方文档](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#summary) 中的总线带宽（bus bandwidth）公式。这些公式在计算 GPU 间有效带宽时考虑了具体集合通信算法的流量因子。

反向传播的计算时间为：

$$t_{\text{compute}} = \frac{4 \cdot \text{num\_tokens} \cdot \text{num\_params}}{\text{peak\_flops}}$$

为了实现有效重叠，我们需要通信时间不超过计算时间（原文公式如下）：

$$\frac{t_{\text{comm}}}{t_{\text{compute}}} = \frac{\text{num\_params}}{2 \cdot \text{num\_tokens}} \cdot \frac{\text{DP}-1}{\text{DP}} \cdot \frac{\text{peak\_flops}}{\text{peak\_bw}} \leq 1$$

> **💡 译注（公式勘误与单位说明）**
>
> 原文此处推导在分子保留了 $\text{num\_params}$ 属于笔误：当把所有桶的梯度总通信时间 $t_{\text{comm,total}} = \frac{\text{num\_params} \cdot 2(\text{DP}-1)}{\text{DP} \cdot \text{peak\_bw}}$ 除以 $t_{\text{compute}} = \frac{4 \cdot \text{num\_tokens} \cdot \text{num\_params}}{\text{peak\_flops}}$ 时，分子与分母中的 $\text{num\_params}$ 会**相互约去**，正确化简结果为 $\frac{1}{2 \cdot \text{num\_tokens}} \cdot \frac{\text{DP}-1}{\text{DP}} \cdot \frac{\text{peak\_flops}}{\text{peak\_bw}} \leq 1$（若 $\text{peak\_bw}$ 以字节/秒计且采用 BF16 的 2 字节/元素，分子还需乘以元素字节数 $b=2$）。这一结果与下方 ZeRO-3 推导中参数项 $16h^2$ 消去的结构完全一致。

这一比值有助于判断通信是否会成为训练瓶颈。当比值小于 1 时，通信可以完全被计算掩盖。

#### ZeRO-3（FSDP）通信分析

在 ZeRO-3 中，参数和梯度均按 GPU 分片存储。我们来分析每个 Transformer 块含 $16h^2$ 参数的模型所对应的通信模式：

* 前向传播中每个 Transformer 块：
  * 参数 AllGather：每张卡接收/发送 $16h^2 / \text{DP}$ 的分片数据（按元素/字节计）
* 反向传播中每个 Transformer 块：
  * 参数 AllGather：$16h^2 / \text{DP}$
  * 梯度 ReduceScatter：$16h^2 / \text{DP}$
* 每个块的总通信量：$3 \cdot 16h^2 / \text{DP}$
* 整个模型的总通信量：$3 \cdot \text{num\_layers} \cdot 16h^2 / \text{DP}$

执行一次 AllGather 操作的通信时间为：

$$t_{\text{comm}} = 16h^2 \cdot \frac{\text{DP}-1}{\text{DP} \cdot \text{peak\_bw}}$$

单个解码器层前向传播的计算时间为：

$$t_{\text{compute}} = \frac{2 \cdot \text{seq\_len} \cdot \text{mbs} \cdot (16h^2)}{\text{peak\_flops}} = \frac{32 \cdot \text{seq\_len} \cdot \text{mbs} \cdot h^2}{\text{peak\_flops}}$$

为了使计算与通信有效重叠，我们需要满足：

$$\frac{t_{\text{comm}}}{t_{\text{compute}}} = \frac{1}{2 \cdot \text{seq\_len} \cdot \text{mbs}} \cdot \frac{\text{DP}-1}{\text{DP}} \cdot \frac{\text{peak\_flops}}{\text{peak\_bw}} \leq 1$$

当该比值小于 1 时，下一层参数的预取通信就可以隐藏在当前层的计算过程之中。

#### 张量并行（TP）通信分析

在张量并行（TP）结合序列并行的设定下，激活值在进入线性层前按序列维度切分在多张 GPU 上。让我们分析其通信模式：

* 前向传播中的每个列并行线性层（column linear）：
  * 激活值 AllGather：每张卡贡献 $\text{seq} \cdot \text{mbs} \cdot h / \text{TP}$
* 反向传播中的每个列并行线性层：
  * 梯度 ReduceScatter：每张卡获得 $\text{seq} \cdot \text{mbs} \cdot h / \text{TP}$
* 行并行线性层（row linear）则正好相反。每个 Transformer 块包含 2 个列并行线性层和 2 个行并行线性层。
* 每个块的总通信量：$8 \cdot \text{seq} \cdot \text{mbs} \cdot h / \text{TP}$
* 整个模型的总通信量：$8 \cdot \text{num\_layers} \cdot \text{seq} \cdot \text{mbs} \cdot h / \text{TP}$

下面我们分析：能否将某一层的 AllGather 通信与下一个线性层的计算重叠。AllGather 操作的通信时间为：

$$t_{\text{comm}} = \frac{\text{seq} \cdot \text{mbs} \cdot h \cdot (\text{TP}-1)}{\text{TP} \cdot \text{peak\_bw}}$$

而下一个线性层（参数量为 $h^2$，切分到 $\text{TP}$ 张卡上后每卡计算 $h^2 / \text{TP}$ 参数）的计算时间为：

$$t_{\text{compute}} = \frac{2 \cdot \text{seq} \cdot \text{mbs} \cdot h^2}{\text{TP} \cdot \text{peak\_flops}}$$

为了实现有效重叠，我们希望通信时间小于等于计算时间：

$$\frac{t_{\text{comm}}}{t_{\text{compute}}} = \frac{\text{TP}-1}{2 \cdot h} \cdot \frac{\text{peak\_flops}}{\text{peak\_bw}} \leq 1$$

这一比值告诉我们能否成功将 AllGather 通信隐藏在下一个线性层的计算背后。有趣的是，该比值**只取决于隐藏层维度 $h$ 和张量并行度 $\text{TP}$**，而与序列长度或批次大小无关。

#### 流水线并行（PP）通信分析

在流水线并行（PP）中，激活值和梯度需要在相邻的流水线阶段（pipeline stage）之间传递。其通信模式如下：

* 前向传播中每个微批次（micro-batch）：
  * 接收并发送激活值：$2 \cdot \text{seq} \cdot \text{mbs} \cdot h$
* 反向传播中每个微批次：
  * 接收并发送梯度：$2 \cdot \text{seq} \cdot \text{mbs} \cdot h$
* 每个微批次的总通信量：$4 \cdot \text{seq} \cdot \text{mbs} \cdot h$
* 在梯度累积步数为 $\text{gas}$ 时，总通信量为：$4 \cdot \text{gas} \cdot \text{seq} \cdot \text{mbs} \cdot h$

下面分析能否将激活值/梯度的点对点（P2P）通信与下一个 Transformer 块的计算重叠。下一个流水线阶段中所有 Transformer 块的计算时间为：

$$t_{\text{compute}} = \frac{32 \cdot \text{seq} \cdot \text{mbs} \cdot h^2 \cdot \text{num\_layers\_in\_next\_pp}}{\text{peak\_flops}}$$

而单次 P2P 传输的通信时间为：

$$t_{\text{comm}} = \frac{\text{seq} \cdot \text{mbs} \cdot h}{\text{peak\_bw}}$$

为了实现有效重叠，我们需要满足：

$$\frac{t_{\text{comm}}}{t_{\text{compute}}} = \frac{\text{peak\_flops}}{32 \cdot h \cdot \text{num\_layers\_in\_next\_pp} \cdot \text{peak\_bw}} \leq 1$$

与 TP 类似，该比值同样与序列长度和批次大小无关。它仅取决于隐藏层维度 $h$、下一个流水线阶段包含的层数 $\text{num\_layers\_in\_next\_pp}$，以及硬件算力与点对点通信带宽之比。

### 引用格式

如在学术场景中引用本作品，请按如下格式标注：

```text
Tazi et al., "The Ultra-Scale Playbook: Training LLMs on GPU Clusters", 2025.
```

BibTeX 引用格式：

```bibtex
@misc{ultrascale_playbook,
      title={The Ultra-Scale Playbook: Training LLMs on GPU Clusters},
      author={Nouamane Tazi, Ferdinand Mom, Haojun Zhao, Phuc Nguyen, Mohamed Mekkouri, Leandro Werra, Thomas Wolf},
      year={2025},
}
```
