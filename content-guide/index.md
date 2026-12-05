<div class="guide-hero-grid">
  <div class="guide-card accent-red">
    <div class="guide-card-title">核心约束一 · 显存墙（Memory）</div>
    <p>硬性门槛：权重、梯度、优化器状态与激活值若超出单卡 HBM（如 H100 80 GB），训练步直接 OOM 无法启动。</p>
  </div>
  <div class="guide-card accent-blue">
    <div class="guide-card-title">核心约束二 · 计算效率（Compute）</div>
    <p>最大化 GPU 有效算力（MFU），压缩 HBM 搬运、小算子发射与多卡同步等待导致的空转时间。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">核心约束三 · 通信开销（Comms）</div>
    <p>按硬件层次匹配并行维度：高频通信留在节点内 NVLink，跨节点 InfiniBand 通信尽量与计算重叠。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">三大工程支柱 · 理论 + 代码 + 实测</div>
    <p>第一性原理推导 + <code>picotron</code>/<code>nanotron</code> 双源码对照 + 最多 512 GPU 上 4,100+ 组实测基准。</p>
  </div>
</div>

## <span class="step-badge">01</span> 4,100+ 集群实测全景与本书定位

开源权重（如 [Llama](https://huggingface.co/meta-llama)、[DeepSeek](https://huggingface.co/deepseek-ai)）与[技术报告](https://ai.meta.com/research/publications/the-llama-3-herd-of-models/)、[实验报告](https://github.com/deepseek-ai/DeepSeek-R1/blob/main/DeepSeek_R1.pdf)已经公开，但**真正将 LLM 从 1 张 GPU 扩展到数百乃至数千张 GPU 的训练系统工程知识**，长期散落在孤立论文与闭源框架中。本手册由 Hugging Face Nanotron 团队编写，是其预训练三部曲的第二部（承接数据处理长文 [FineWeb 博客](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)，后续第三部将聚焦数据配比与架构选择；网页交互模板致谢 [distill.pub](https://distill.pub/)）。

<iframe src="{{ 'assets/data/benchmarks/banner.html' | relative_url }}" title="Ultra-Scale Playbook GPU 集群训练概览" data-height="380"></iframe>

> **图表解读**：横跨最多 **512 张 GPU** 的 **4,000+ 次**扩展实验（总计 4,100+ 正式分布式实验，含测试轮次超 16,000 次）。散点**大小**表示吞吐量（Throughput），散点**颜色**表示 GPU 利用率（MFU），两者均按各自模型规模做了归一化。

- **适用场景**：既覆盖大规模**从零预训练（Pre-training）**，也完全适用于**大模型领域微调（Fine-tuning）**——两者共享同一套分布式显存切分与通信隐藏原语。
- **前置基础**：熟悉基本 Transformer 结构与 PyTorch 单卡训练循环即可（零分布式基础友好；如需补基础可看 [DeepLearning.ai](https://www.deeplearning.ai) 或 [PyTorch 官方教程](https://pytorch.org/tutorials/beginner/basics/intro.html)）。
- **阅读建议**：全书完整精读约需 **2–4 天**，建议使用桌面端浏览器以便操作交互图表与公式对照；问题反馈可至 [Hugging Face Community 讨论区](https://huggingface.co/spaces/nanotron/ultrascale-playbook/discussions?status=open&type=discussion)。

---

## <span class="step-badge">02</span> 分布式训练的三角权衡：显存、算力与通信

全书涵盖的全部技术（梯度累积、激活重计算、ZeRO、DP、TP、SP、CP、PP、EP、算子融合、FP8），本质上都是在以下三维约束构成的帕累托前沿上做置换：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>1. 显存占用（硬约束）</h4>
    <p>单个训练步必须在单卡显存内同时容纳<strong>模型参数、梯度、优化器状态、前向激活值</strong>及框架临时缓冲区。显存不足是分布式切分的第一驱动力。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>2. 计算效率（目标函数）</h4>
    <p>目标是将 GPU Tensor Core 推向满载。若算子受限于 HBM 带宽（Memory-bound）或被流水线气泡、长尾同步阻塞，集群有效算力会急剧下跌。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>3. 通信开销（扩展瓶颈）</h4>
    <p>节点内（NVLink，数百 GB/s）与节点间（InfiniBand/RoCE，低一个量级）存在显著带宽断层。不能与计算<strong>重叠（Overlap）</strong>的通信会直接转化为 GPU 空转。</p>
  </div>
</div>

<div markdown=1 class="intuition-box">
<p class="box-label">核心原理 · 资源互换（Trade-off）思维</p>

大规模训练没有“零代价午餐”，几乎所有优化手段都是用**充裕资源换稀缺资源**：
- **激活重计算（Recomputation）**：用约 $+33\%$ 额外前向计算，换取激活显存从线性/平方级大幅下降。
- **ZeRO-3 / FSDP**：用额外 $1\Psi$ 的前向/反向 AllGather 通信，换取参数、梯度、优化器状态按 $N_d$ 线性切分。
- **张量并行（TP）**：用每层两次同步 AllReduce/AllGather 通信，换取单层权重与激活显存按 $t$ 切分及单步延迟下降。

</div>

<p markdown=1 class="takeaway"><strong>工程法则：</strong>遇到 OOM 先定位是<strong>静态显存</strong>（参数+梯度+优化器）还是<strong>动态激活显存</strong>超标；优先把高频大通信（TP/SP）锁在单节点 NVLink 内，把低频或可重叠通信（DP/ZeRO、PP 点对点）放到跨节点网络上。</p>

---

## <span class="step-badge">03</span> 显存拆解数学模型与实时交互实验室

在深入各章之前，先建立一张**单卡显存总账**。下方交互计算器忠实移植并汉化了原版 `src/memory.js`（并补齐了原版留作读者练习的流水线并行 $p$ 维度），你可以实时调节模型规模、微批次、序列长度与并行策略，观察单卡是否突破 H100 80 GB 红线：

<div class="interactive-widget" data-widget="hf-memory-predictor"></div>

<div markdown=1 class="formula-card">
<p class="box-label">公式推导 · 单卡显存的四项拆解（对应上方计算器底层方程）</p>

设 Transformer 参数为：注意力头数 $a$、隐藏维度 $h$、前馈维度 $h_{\text{ff}}$、层数 $L$、词表大小 $v$、序列长度 $s$、微批次大小 $b$；分布式维度为数据并行 $d$、张量并行 $t$、流水线并行 $p$。

1. **总参数量与单卡局部参数量 $\Psi_{\text{local}}$**（以 SwiGLU FFN 为例，每层含 $4h^2$ 注意力投影、$3h\cdot h_{\text{ff}}$ 门控前馈、$13h$ 归一化与偏置项）：

$$N_{\text{total}} = h(v + s) + L(4h^2 + 3h \cdot h_{\text{ff}} + 13h) + 2h$$

$$\Psi_{\text{local}} = \frac{N_{\text{total}}}{t \cdot p}$$

2. **静态显存（权重 $M_w$ + 梯度 $M_g$ + 优化器状态 $M_{\text{opt}}$）**：
   在 BF16 混合精度（每元素 $c = 2\text{ B}$）与 AdamW 优化器（FP32 主权重 $4\text{ B}$ + 一阶矩 $4\text{ B}$ + 二阶矩 $4\text{ B}$，共 $k = 12\text{ B/param}$）下，未启用 ZeRO 时每参数静态显存高达 $2 + 2 + 12 = 16\text{ B}$。启用不同阶段 ZeRO 后，$d$ 逐级成为分母：

$$M_{\text{static}} = \underbrace{\frac{c \cdot \Psi_{\text{local}}}{d^{\mathbb{I}[\text{ZeRO} \ge 3]}}}_{M_w} + \underbrace{\frac{c \cdot \Psi_{\text{local}}}{d^{\mathbb{I}[\text{ZeRO} \ge 2]}}}_{M_g} + \underbrace{\frac{k \cdot \Psi_{\text{local}}}{d^{\mathbb{I}[\text{ZeRO} \ge 1]}}}_{M_{\text{opt}}}$$

3. **动态激活显存 $M_{\text{act}}$**：
   本地层数为 $L_{\text{local}} = L / p$。无重计算时，单层激活同时包含线性项 $\propto s b h$ 与注意力分数矩阵的**序列平方项** $\propto a s^2 b / t$；开启**选择性重计算（Selective Recomputation）**可直接消去 $a s^2 b / t$ 项，开启**序列并行（SP）**则把原本未切分的 LayerNorm / Dropout 线性项再除以 $t$；**全量重计算（Full）**仅保留每层边界输入 $s b h \cdot c \cdot (L/p)$ 与输出交叉熵缓存。

</div>

除了上述理论公式拆解外，Nanotron 团队还提供了面向真实训练任务的在线工具 [Predict Memory Tool](https://huggingface.co/spaces/nanotron/predict_memory)，可在正式拉起大规模训练前预估端到端显存水位：

![在线显存预测工具（Predict Memory Tool）](assets/images/predict_memory_tool.png)

---

## <span class="step-badge">04</span> 理论、双代码库与 4,100+ 基准实验体系

本书拒绝“只讲概念不落代码”或“只给单一经验配方”，而是建立了一套三层闭环的工程学习体系：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>理论直觉与数学建模</h4>
    <p>先拆解显存生命周期、通信原语流量与时间线重叠条件，再推导精确计算式，确保每个并行维度都知其然且知其所以然。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>教学 + 生产双代码库</h4>
    <ul>
      <li><a href="https://github.com/huggingface/picotron">picotron</a>：教学向，单个自包含短文件实现核心并行机制。</li>
      <li><a href="https://github.com/huggingface/nanotron">nanotron</a>：生产向，Hugging Face 实际运行的工业级训练框架。</li>
      <li>视频补充：<a href="https://www.youtube.com/watch?v=u2VSwDDpaBM&list=PL-_armZiJvAnhcRr6yTJ0__f3Oi-LLi9S">Ferdinand 的分布式训练 YouTube 频道</a>。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>4,100+ 真实集群基准</h4>
    <p>不同芯片架构与互联拓扑不存在唯一万能配置。作者在最多 512 GPU 上实测超 4,100 组分布式布局（含测试共 16,000+ 轮），提炼出可迁移的配置搜索方法论。</p>
  </div>
</div>

---

## <span class="step-badge">05</span> 5D 并行全景速查表与章节路线图

建议在阅读后续章节时随时对照原版[超大规模训练速查表（Ultra-Scale Cheatsheet）]({{ 'assets/images/ultra-cheatsheet.svg' | relative_url }})，快速核对每种并行策略对显存、通信、计算效率及适用范围的影响：

![超大规模训练全景速查表（Ultra-Scale Cheatsheet）](assets/images/ultra-cheatsheet.svg)

点击下方交互地图或章节速查表，按顺序推进全书学习：

<div class="interactive-widget" data-widget="hf-roadmap"></div>

| 章节 | 主题 | 核心攻克问题与关键技术 |
| --- | --- | --- |
| **Part 1** | [单卡训练基础](single-gpu/) | 四大显存组成、BF16 混合精度、选择性激活重计算、梯度累积 |
| **Part 2** | [数据并行与 ZeRO](data-parallelism/) | 反向通信重叠、桶化 AllReduce、ZeRO-1/2/3 分片与通信量推导 |
| **Part 3** | [张量与序列并行（TP & SP）](tensor-parallelism/) | Megatron 列/行切分、LayerNorm/Dropout 序列并行、NVLink 边界 |
| **Part 4** | [上下文并行（CP）](context-parallelism/) | 长序列激活爆炸、Ring Attention 通信隐藏、Zig-Zag 因果掩码均衡 |
| **Part 5** | [流水线并行（PP）](pipeline-parallelism/) | 跨节点层切分、AFAB / 1F1B / 交错 1F1B、ZeroBubble 与 DualPipe |
| **Part 6** | [专家并行与 5D 全景](5d-parallelism/) | MoE All-to-All 路由、五维并行显存/通信全景对照与组合策略 |
| **Part 7** | [寻找最优训练配置](best-config/) | 三步并行选型法、1B/8B/70B 跨节点实测规律与交互配置探索 |
| **Part 8** | [深入 GPU 底层与 FP8](gpu-deep-dive/) | SM/Warp/内存合并、算子融合、FlashAttention 1–3 与 FP8 混合精度 |
| **Part 9** | [总结、参考与附录 A0–A3](appendix/) | NCCL 集合通信原语、Nsight 性能剖析、典型模型规模与重叠数学推导 |
