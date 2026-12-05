<iframe src="{{ 'assets/data/benchmarks/banner.html' | relative_url }}" title="Ultra-Scale Playbook GPU 集群训练概览" data-height="380"></iframe>

> 我们在最多 512 张 GPU 的集群上运行了超过 4,000 次扩展性实验，测量了训练吞吐量（图中散点大小）与 GPU 利用率（图中散点颜色）。注意：在该可视化图表中，这两项指标均已按各模型规模进行了归一化处理。

成千上万张 GPU 完美协同、高速运转——这正是训练当今最强大 AI 模型所需的算力交响乐。直到不久前，这种能力还几乎只掌握在少数顶级研究实验室手中。开源社区极大地改变了这一格局，但还不够彻底：是的，你可以下载最新的 [Llama](https://huggingface.co/meta-llama) 或 [DeepSeek](https://huggingface.co/deepseek-ai) 模型，也可以阅读它们的[技术报告](https://ai.meta.com/research/publications/the-llama-3-herd-of-models/)和[实验报告](https://github.com/deepseek-ai/DeepSeek-R1/blob/main/DeepSeek_R1.pdf)；然而其中最具挑战性的核心部分——训练代码、以及协调大规模 GPU 集群去训练这些庞大系统所需的系统知识与工程技术——依然笼罩在重重复杂性之中，散落在彼此割裂的论文和往往不公开的私有代码库里。

> **建议阅读时间**：2–4 天。  
> 为获得最佳阅读与交互图表体验，建议不要在手机端阅读。

这本开源手册正是为了改变这一现状而写。我们将从最基础的单卡训练出发，循序渐进地带你掌握将大语言模型（LLM）训练从 1 张 GPU 扩展到数十、数百乃至数千张 GPU 所需的全部核心知识，并结合实用的代码示例与可复现的集群基准测试来印证理论。

随着模型训练所用集群规模的不断增长，为了确保 GPU 始终保持高利用率，社区陆续发明了数据并行（Data Parallelism）、张量并行（Tensor Parallelism）、流水线并行（Pipeline Parallelism）、上下文并行（Context Parallelism），以及 ZeRO 和算子融合（Kernel Fusion）等一系列技术。这些技术显著缩短了训练时间，也让昂贵的硬件资源发挥出最大价值。更重要的是，大规模 AI 训练的挑战并不止步于从零预训练（Pre-training）——越来越多团队发现，在专业领域数据上微调（Fine-tuning）大模型往往能取得最佳效果，而这一过程同样离不开相同的分布式训练技术。在本书中，我们将沿着一条连贯的主线，由简入繁、层层递进地剖析每一种技术，帮助你真正理解每种方法诞生的动机与演进脉络。

如果你在阅读过程中有任何疑问或建议，欢迎前往原版 [Community 讨论区](https://huggingface.co/spaces/nanotron/ultrascale-playbook/discussions?status=open&type=discussion)发起讨论！

本书假设你对现代 LLM 架构已有基础了解，并大致熟悉深度学习模型的训练流程，但可以完全没有分布式训练经验。如果需要回顾模型训练基础，可以参考 [DeepLearning.ai](https://www.deeplearning.ai) 的优质课程或 [PyTorch 官方入门教程](https://pytorch.org/tutorials/beginner/basics/intro.html)。本书也可以看作我们预训练三部曲的第二部，承接此前关于预训练数据处理的博客——即广为人知的[《FineWeb 博客》](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)。读完这两篇长文后，你几乎就掌握了当今构建高性能 LLM 所需的全部核心知识，距离完整配方只差最后关于数据配比与架构选择的“点睛之笔”（敬请期待第三部……）。

我们由衷感谢整个 [distill.pub](https://distill.pub/) 团队，本手册原版的交互式网页模板正是基于他们的工作构建的。

---

## 本书的三大基石

本书围绕以下**三大总体基石**展开：

### 1. 清晰简明的理论与概念入门

在深入代码实现与基准实验之前，我们希望先从宏观层面理解每种方法的工作原理、核心优势与适用边界。你将学到：语言模型的哪些部分在吞噬你的显存、以及显存峰值在训练的哪个阶段出现；你还将学到如何通过模型并行化突破显存瓶颈，以及如何通过扩展 GPU 规模提升训练吞吐。读完本书后，你将彻底理解下面这个用于计算 Transformer 模型显存拆解的交互组件背后的原理：

> 注：原版博客中的显存拆解组件暂未包含流水线并行（Pipeline Parallelism），作者将其留作了读者练习。在本中文版的汉化交互计算器中，我们完整保留了原版 `memory.js` 的核心公式（含注意力头数 $a$、混合精度、微批次大小 $b$、序列并行、隐藏维度 $h$、重计算模式 `None / Selective / Full`、前馈维度 $h_{\text{ff}}$、ZeRO 阶段 `0 / 1 / 2 / 3`、层数 $L$、前馈激活函数 `ReLU / GELU / SwiGLU`、序列长度 $s$、词表大小 $v$、张量并行 $t$、优化器参数系数 $k$、数据并行 $d$ 与 Llama 3 各档模型预设），并额外补齐了流水线并行 $p$ 选项，方便直接实操验证。

<div class="interactive-widget" data-widget="hf-memory-predictor"></div>

（如果现在对这个组件里的各项参数和曲线还毫无头绪，完全不用担心——这正是我们编写本书的原因。）

上述组件给出的是理论显存拆解；除此之外，我们还制作了[在线显存预测工具（Predict Memory Tool）](https://huggingface.co/spaces/nanotron/predict_memory)，可用于在实际训练启动前预测真实训练过程中的显存占用：

![在线显存预测工具（Predict Memory Tool）](assets/images/predict_memory_tool.png)

### 2. 清晰可读的代码实现

理论是一回事，但真正动手写代码时，我们总会遇到各种边界情况和关键工程细节。因此，我们在书中会尽可能附上对应的实现代码链接。根据不同场景，我们会引用两套代码参考：

- **[picotron](https://github.com/huggingface/picotron)**：专为教学打造的代码库，通常将核心分布式概念浓缩在单个、自包含的简短文件中，极易逐行精读。
- **[nanotron](https://github.com/huggingface/nanotron)**：面向生产环境的训练框架，也是 Hugging Face 内部实际使用的生产级代码库，可用于对照工业级实现细节。

如果你更喜欢通过视频而非阅读长文或 `picotron` 源码来学习分布式训练，也可以观看 [Ferdinand 的 YouTube 频道](https://www.youtube.com/watch?v=u2VSwDDpaBM&list=PL-_armZiJvAnhcRr6yTJ0__f3Oi-LLi9S)。

### 3. 真实的训练效率基准测试

最后，究竟该如何*真正*扩展你的 LLM 训练，很大程度上取决于你的底层基础设施（例如芯片型号、互联拓扑与带宽等），因此不存在放之四海而皆准的单一“万能配方”。但我们能提供一套系统化的方法，教你如何对多种配置方案进行基准测试（Benchmark）——而这正是我们在自家集群上实际完成的工作！我们在最多 512 张 GPU 上运行了超过 **4,100 次分布式训练实验**（如果算上测试轮次，则超过 16,000 次），全面扫描了各种分布式并行布局与不同参数规模的模型表现。

如你所见，本书涵盖的内容非常扎实且广阔。在正式扎进分布式训练的“战壕”之前，让我们先从高空俯瞰全书将反复面对的核心挑战。

---

## 高层概览（High level overview）

本书涵盖的所有技术，本质上都在攻克以下三个核心挑战中的一个或多个——你会发现我们在全书各个章节都在不断与它们打交道：

1. **显存占用（Memory Usage）**：这是一道硬性约束——只要单个训练步（Training Step）装不进显存，训练就根本无法继续。
2. **计算效率（Compute Efficiency）**：我们希望硬件把绝大多数时间都花在有效计算上，因此必须尽量压缩数据搬运时间以及等待其他 GPU 完成任务的空转时间。
3. **通信开销（Communication Overhead）**：通信会直接导致 GPU 闲置等待，因此必须将其降到最低。为此，我们会设法充分利用节点内（Intra-node，高带宽）与节点间（Inter-node，较低带宽）互联的层次特性，并尽可能将通信过程与计算过程重叠（Overlap）。

在很多场景下，我们会看到这三者（计算、通信、显存）之间可以相互置换与权衡——例如通过激活重计算（用额外计算换取显存）或张量并行（用通信换取显存与单步延迟）。在三者之间找到最佳平衡点，正是大规模分布式训练的核心所在。

由于本书篇幅庞大、内容密集，我们专门制作了一张[全景速查表（Ultra-Scale Cheatsheet）]({{ 'assets/images/ultra-cheatsheet.svg' | relative_url }})，帮助你把握全书脉络、随时回顾核心结论。在这片波涛汹涌的超大规模训练海域中航行时，请务必把它常伴身侧！

![超大规模训练全景速查表（Ultra-Scale Cheatsheet）](assets/images/ultra-cheatsheet.svg)

---

## 全书章节导航与学习路线

你可以借助下方的交互知识地图快速了解全书 5D 并行与 GPU 底层体系的演进顺序，或点击任意章节直接进入阅读：

<div class="interactive-widget" data-widget="hf-roadmap"></div>

- **Part 1**：[第一步：在单张 GPU 上训练（显存组成、激活重计算与梯度累积）](single-gpu/)
- **Part 2**：[数据并行与 ZeRO 优化（通信重叠、桶化归约与 ZeRO-1/2/3）](data-parallelism/)
- **Part 3**：[张量并行与序列并行（Megatron 列/行切分与 SP）](tensor-parallelism/)
- **Part 4**：[上下文并行与 Ring Attention（长序列切分与 Zig-Zag 均衡）](context-parallelism/)
- **Part 5**：[流水线并行（AFAB、1F1B、交错调度与 ZeroBubble / DualPipe）](pipeline-parallelism/)
- **Part 6**：[专家并行与 5D 并行全景总结（MoE 路由与五维并行速查）](5d-parallelism/)
- **Part 7**：[寻找最优训练配置（三步法与数千次集群实测交互探索）](best-config/)
- **Part 8**：[深入 GPU：算子融合、线程模型与混合精度（FlashAttention 1–3 与 FP8）](gpu-deep-dive/)
- **Part 9**：[总结、参考文献与附录 A0–A3（集合通信、性能剖析与重叠数学推导）](appendix/)
