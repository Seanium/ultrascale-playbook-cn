## 张量并行（Tensor Parallelism）

> **🎧 播客伴读说明：** 如需在阅读过程中获得播客式的听觉体验，可前往[原版 Hugging Face Space 页面](https://huggingface.co/spaces/nanotron/ultrascale-playbook)收听 NotebookLM 主持人对本部分（张量并行、序列并行与上下文并行）的英文音频讨论。

至此，我们已经通过 ZeRO 对模型的参数、梯度和优化器状态完成了分片；但一旦激活值（activation）显存超出单卡预算，我们就会再次撞上显存墙。接下来登场的便是**张量并行（Tensor Parallelism，简称 TP）**——一种能够同时切分权重、梯度、优化器状态以及激活值，并且无需在计算前将它们全部聚合还原的方法。听起来简直像做梦一样！我们先从最简单的矩阵乘法（matmul）入手，看看张量并行是如何运作的。

张量并行利用了矩阵乘法 $A \times B$ 的数学性质。要理解它的工作原理，我们先看使这种并行化成为可能的两条基本恒等式：

$$
\begin{aligned}
&\text{1.} \quad A\cdot B = A \cdot \begin{bmatrix} B_1 & B_2 & \cdots \end{bmatrix} = \begin{bmatrix} AB_1 & AB_2 & \cdots \end{bmatrix} \\
&\text{2.} \quad A\cdot B =\begin{bmatrix} A_1 & A_2 & \cdots \end{bmatrix} \begin{bmatrix} B_1 \\ B_2 \\ \vdots \end{bmatrix} = \sum_{i=1}^n A_i B_i
\end{aligned}
$$

这意味着，计算矩阵乘积有两种等价方式：1）分别用 $A$ 去乘 $B$ 的每一列分块再拼接结果；或者 2）将 $A$ 按列、$B$ 按行分别切分相乘，再将部分和相加得到最终结果。在神经网络中，矩阵乘法通常写作 $X \times W$ 的形式，其中：

- $X$ 表示输入张量或激活值（activation）；
- $W$ 表示 `nn.Linear` 线性层的权重矩阵。

在实际中，这个操作的小规模示例如下所示：

![神经网络线性层中的矩阵乘法 X × W 示意图](assets/images/tp_diagram.svg)

现在让我们看看如何将这个操作并行化！在张量并行中，张量会沿某个特定维度被切分为 $N$ 份分片（shard），并分布到 $N$ 张 GPU 上。矩阵既可以按列切分，也可以按行切分，从而分别得到**列并行**与**行并行**。正如我们接下来会看到的，选择按列切分还是按行切分，需要搭配不同的分布式通信原语。

第一种方案是**按列切分（column-wise sharding，又称列线性 *column-linear*）**：我们将完整的输入矩阵复制到每一个工作节点（worker），这需要一次称为**广播（*broadcast*）**的通信操作；同时将权重矩阵按列切分。随后，各节点将完整输入与各自的权重列分片相乘，最后通过一次**全收集（*all-gather*）**操作把结果拼接还原。

![列并行（Column-Linear）张量切分、广播输入与 AllGather 拼接输出示意图](assets/images/tp_diagram2.png)

以下是列并行张量切分的代码实现：

{% details 👉 Picotron 中的列并行 TP 实现（点击展开） %}
代码来源：[huggingface/picotron — `picotron/tensor_parallel/tensor_parallel.py` (L54–L123)](https://github.com/huggingface/picotron/blob/1004ae37b87887cde597c9060fb067faa060bafe/picotron/tensor_parallel/tensor_parallel.py#L54-L123)

```python
class ColumnParallelLinear(torch.nn.Module):
    """Column Parallel Linear layer
    Y = XW + b, where weight matrix W is parallelized along its second dimension. W = [W_1, ..., W_p]
    This module returns the results of Y_i = XW_i + b_i in the forward method, Y_i is parallelized in the second dimension.
    Arguments:
        in_features: first dimension of weight matrix W.
        out_features: second dimension of weight matrix W.
        bias: If true, add bias
        init_method: method to initialize weights
        gather_output: If true, gather the output from all the partitions. This is used for the last linear layer
    """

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
        assert out_features % self.tp_world_size == 0, "Hidden dimension must be divisible by the tensor parallel world size"
        self.output_size_per_partition = out_features // self.tp_world_size
        self.gather_output = gather_output
        self.async_all_reduce = async_all_reduce
        # Allocate space for the weight and bias
        # Note: torch.nn.functional.linear performs XW^T + b so we exchange the order of dimensions
        self.weight = nn.Parameter(torch.Tensor(self.output_size_per_partition, self.in_features)) # W_i
        if bias:
            self.bias = nn.Parameter(torch.Tensor(self.output_size_per_partition))
            with torch.no_grad():
                self.bias.zero_()
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weight tensor with the default initialization method used for nn.Linear in PyTorch
        master_weight = torch.empty(
            self.out_features, 
            self.in_features, 
            dtype=self.weight.dtype,
            device=self.weight.device,
            requires_grad=False
        )
        
        # Calculate bound based on master weight's input dimension
        k = 1 / master_weight.size(1)
        bound = math.sqrt(k)
        torch.nn.init.uniform_(master_weight, -bound, bound)
        
        # Split the model into size of self.output_size_per_partition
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
```
{% enddetails %}

第二种方案称为**按行切分（row-wise sharding，又称行线性 *row-linear*）**。细心的读者可能已经猜到，行线性意味着我们将权重矩阵按行切成若干块。不过，这也要求我们同步对输入矩阵进行切分，因此这里需要的不再是列线性中的广播（broadcast），而是一次**散射（*scatter*）**操作。此时每个工作节点算出的结果在形状上已经与最终输出一致，但必须将所有节点的局部结果求和才能得到正确的最终结果，因此这种场景需要一次**全归约（*all-reduce*）**操作。

这里我们见到了第四种分布式通信原语：**散射（*scatter*）**！

![行并行（Row-Linear）张量切分、Scatter 分发输入与 AllReduce 归约求和示意图](assets/images/tp_diagram3.png)

以下是行并行张量切分的代码实现：

{% details 👉 Picotron 中的行并行 TP 实现（点击展开） %}
代码来源：[huggingface/picotron — `picotron/tensor_parallel/tensor_parallel.py` (L125–L189)](https://github.com/huggingface/picotron/blob/1004ae37b87887cde597c9060fb067faa060bafe/picotron/tensor_parallel/tensor_parallel.py#L125-L189)

```python
class RowParallelLinear(nn.Module):
    """Linear layer with row parallelism.
    Y = XW + b. W is parallelized along its first dimension and X along its second dimension as:
               -   -
              | W_1 |
              | .   |
          W = | .   |        X = [X_1, ..., X_p]
              | .   |
              | W_p |
               -   -
    We assume that X is already parallelized. This is the case after ColumnParallelLinear.
    This module returns the results of Y = sum(X_i * W_i + b_i) in the forward method.
    Arguments:
        in_features: first dimension of matrix W.
        out_features: second dimension of matrix W.
        bias: If true, add bias
        init_method: method to initialize weights.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool):
        super(RowParallelLinear, self).__init__()

        self.tp_world_size = pgm.process_group_manager.tp_world_size
        self.tp_rank = pgm.process_group_manager.tp_rank 

        self.in_features = in_features
        self.out_features = out_features
        assert in_features % self.tp_world_size == 0, "Hidden dimension must be divisible by the tensor parallel world size"
        self.input_size_per_partition = in_features // self.tp_world_size

        self.weight = nn.Parameter(torch.Tensor(self.out_features, self.input_size_per_partition))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(self.out_features))
            # Always initialize bias to zero.
            with torch.no_grad():
                self.bias.zero_()
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weight tensor with same dtype and device as self.weight
        master_weight = torch.empty(
            self.out_features, 
            self.in_features, 
            dtype=self.weight.dtype,
            device=self.weight.device,
            requires_grad=False
        )
        
        # Calculate bound based on master weight's input dimension
        k = 1 / master_weight.size(1)
        bound = math.sqrt(k)    
        torch.nn.init.uniform_(master_weight, -bound, bound)
        
        # Split the model into size of self.input_size_per_partition
        weight_list = torch.split(master_weight, self.input_size_per_partition, dim=1)
        self.weight.data = weight_list[self.tp_rank].contiguous()

    def forward(self, x):
        # X_i * W_i^T + b
        output_parallel = F.linear(x, self.weight)
        # All-reduce across all the partitions.
        output = ReduceFromModelParallelRegion.apply(output_parallel)
        return output if self.bias is None else output + self.bias
```
{% enddetails %}

掌握了张量并行的这两个基本构件之后，接下来让我们看看如何将它们高效地组合进一个 Transformer 层中！

### Transformer 块中的张量并行

为了制定切实可行的并行策略，我们从上面的玩具示例过渡到真实的模型构件。一个 Transformer 模型主要由两大模块组成：前馈多层感知机层（Feedforward / MLP）与多头注意力层（Multi-Head Attention，MHA）。我们可以对这两个模块同时应用张量并行。

前馈网络（MLP）部分可以通过**先接一个「列线性（Column-Linear）」，再接一个「行线性（Row-Linear）」**来实现并行化。在前向传播中，这相当于先用一次广播复制输入，最后用一次 AllReduce 汇总输出。需要注意的是，在实际训练中甚至连开头的广播都不需要，因为我们可以直接保证输入在各个 TP rank 之间原本就是同步的。相比于「先行线性再列线性」的顺序，这种「先列后行」的组合要高效得多，因为它直接省去了两个切分线性层中间原本必须执行的一次 AllReduce。

![Transformer 前馈网络（MLP）采用「列并行 + 行并行」组合的切分与通信流程](assets/images/tp_diagram4.png)

既然我们已经为 Transformer 的前馈网络找到了高效切分方案，现在来看看多头注意力模块（MHA）。

在这里我们总体上可以沿用相同的思路：将 Query（$Q$）、Key（$K$）和 Value（$V$）投影矩阵以**列并行**方式切分，而将输出投影矩阵（Output Projection）作为**行线性**层按行切分。在多头注意力机制下，这种列并行切分拥有非常自然的物理含义：每张 GPU 负责独立计算单个或一组完整注意力头的注意力结果。同样的方法也完全适用于[**多查询注意力（Multi-Query Attention，MQA）**](https://arxiv.org/abs/1911.02150)或[**分组查询注意力（Grouped Query Attention，GQA）**](https://arxiv.org/abs/2305.13245)——即多个 Query 头共享 Key 和 Value 头的架构。

![完整 Transformer 块（MHA 与 MLP）的张量并行架构图](assets/images/tp_full_diagram.png)

我们之所以能够如此高效地把张量并行同时应用在 Attention 与 MLP 两个模块上，是因为它们各自都存在天然相互独立的维度：Attention 模块可以沿 `num_attention_heads` 维度并行，因为各个注意力头彼此独立计算；类似地，MLP 模块可以沿 `hidden_dim` 维度并行，因为前馈网络内部的逐元素激活计算在该维度上是独立的。

不过需要注意的是，张量并行度（TP degree）不应超过注意力头的数量，因为每个 TP rank 都需要持有完整的注意力头（否则就无法在每张 GPU 上独立完成注意力计算，从而引入额外的通信开销）。当使用分组查询注意力（GQA）时，模型拥有 `num_attention_heads` 个 Query 头，但只有 `num_kv_heads` 个 Key/Value 头（满足 $\text{num\_attention\_heads} \ge \text{num\_kv\_heads}$），此时张量并行度通常最好不超过 K/V 头的数量。例如，LLaMA-3 8B 拥有 32 个 Query 头，但仅有 8 个 Key/Value 头，因此将 TP 并行度控制在 8 以内是最有利的；如果在这种模型上强行使用 $\text{TP}=16$（或理论上高至 32），我们就不得不在多张 GPU 上复制 K/V 头，并在实现上小心维护它们在各个 TP 工作节点之间的同步。

最后必须指出，张量并行同样不是训练加速的万能银弹。由于我们将多个分布式通信原语直接嵌入到了模型的前向与反向计算路径中，它们很难像 ZeRO 那样被计算完全隐藏或重叠（overlap）。因此，最终的训练性能本质上是「计算/显存收益」与「新增通信开销」之间权衡的结果。下图直观地展示了这一过程：

![张量并行前向传播中的计算与通信重叠时间线](assets/images/tp_overlap.svg)

当然，通过将分块矩阵乘法（block matrix multiplication）与异步通信/计算相结合，我们是有可能**部分隐藏**这部分通信开销的。

观察张量并行 MLP（Attention 同理）的操作时间线，我们可以更清楚地理解其中的权衡。在每一个解码器（decoder）层的前向传播中，我们都会撞上一个无法与计算重叠的 AllReduce 同步点。这种**暴露在外的通信开销（*exposed communication overhead*）**是必不可少的——只有先跨 TP rank 归约合并局部结果，才能接着执行最终的 LayerNorm 运算。

例如，Megatron-LM 和 Nanotron 实现了 AllGather 与第一个全连接层（FC1）计算的部分重叠：当矩阵乘法仍在计算剩余分块时，已经算完的那部分结果就会率先异步发送给其他 GPU。

张量并行确实有助于降低矩阵乘法相关的激活值显存，因为中间激活值被切分到了多张 GPU 上。然而，像 LayerNorm 这样的操作依然需要汇集完整的激活值，这意味着我们还没有榨干所有潜在的显存收益。此外，TP 引入了非常繁重的通信需求，极其依赖集群的网络互联基础设施。由于这次关键的 AllReduce 无法完全隐藏在计算背后，它直接叠加在了前向传播的**关键路径（critical path）**上——所谓关键路径，正是决定完成一次前向传播所需最短时间的操作序列。

如何最大化 TP 通信与计算的重叠至今仍是一个活跃的研究方向，例如 Domino <d-cite key="wang2024domino"></d-cite> 等近期工作就在探索更精细的张量切片与流水重叠技术。

下面让我们更直观地看看随着 TP 并行度不断扩大，吞吐效率与显存容量之间的权衡：

<iframe src="{{ 'assets/data/benchmarks/tp_scaling.html' | relative_url }}" title="张量并行（TP）节点内 vs 跨节点扩展效率" data-height="460"></iframe>

可以看到，提高 TP 并行度虽然会导致单卡吞吐量下降（左图），却让系统能够容纳更大的批次大小（batch size，右图），这鲜明地体现了分布式训练中计算效率与可用显存之间的权衡。

在实际训练中，正如上面左图所示，一旦 TP 规模超过 8 张 GPU，张量并行的通信开销就会急剧恶化。单节点内的张量并行可以充分利用高速的 NVLink 互联，而一旦跨越节点边界，就必须走带宽低得多的跨节点网络。可以看到，当 TP 从 8 增加到 16 时，吞吐出现明显断崖下跌；而从 16 增加到 32 时，跌幅更加陡峭。在更高的并行度下，通信开销会迅速膨胀并彻底主导整体计算耗时。

话虽如此，张量并行通过将模型参数、梯度、优化器状态以及（一定程度上的）激活值分散到多张 GPU 上，仍然带来了非常可观的显存收益。让我们在一个 70B 参数模型上考察这一效果：

<iframe src="{{ 'assets/data/benchmarks/tp_memoryusage.html' | relative_url }}" title="张量并行（TP）单卡显存占用实测" data-height="460"></iframe>

增大张量并行度显著降低了单张 GPU 上存储模型参数、梯度和优化器状态所需的显存，使我们终于能够将大模型装进单个 8 卡节点中。

那么，还有办法从这项技术中压榨出更多显存收益吗？前面我们已经看到，LayerNorm 和 Dropout 仍然需要在每张 GPU 上保留完整的激活值，这在一定程度上抵消了 TP 的显存节省。如果能把这些残余操作也并行化，我们就能做得更好。

> **📝 注：** 关于张量并行训练中的 LayerNorm，有一个很有意思的细节：由于每个 TP rank 在 AllReduce / AllGather 之后看到的激活值都是完全相同的，LayerNorm 的权重在反向传播结束后实际上**不需要**执行 AllReduce 来同步梯度——它们在各个 rank 之间会天然保持一致。但对于 Dropout 操作，我们必须确保各个 TP rank 之间同步随机数种子（random seed），以维持确定性的行为。

接下来，我们将探讨张量并行的一个精巧而自然的扩展——**序列并行（Sequence Parallelism）**，它正是为了解决上述问题而生的。

### 序列并行（Sequence Parallelism）

**序列并行（Sequence Parallelism，简称 SP）**的核心思想，是将张量并行（TP）尚未覆盖的模型部分（例如 Dropout 和 LayerNorm）的激活值与计算也切分到多张 GPU 上，但切分维度不再是隐藏层维度（hidden dimension），而是**输入序列维度（sequence dimension）**。

> **📝 注：** 「序列并行（Sequence Parallelism）」这个术语在社区里存在一定程度的语义重载。本节讨论的序列并行是与张量并行紧密耦合的，专门作用于 Dropout 和 LayerNorm 操作。然而，当我们继续扩展到更长序列时，注意力（Attention）计算本身会成为瓶颈，这时需要用到诸如 Ring Attention 之类的技术——它们有时也被称为*序列并行*，但为了区分这两种方法，本书将后者统一称为**上下文并行（Context Parallelism）**。因此，每当你在本书中看到「序列并行」时，请记住它是与张量并行协同使用的（而上下文并行则可以独立使用）。

之所以必须沿序列维度切分，是因为 LayerNorm 这类操作需要访问**完整的隐藏维度**才能正确计算。例如，LayerNorm 必须跨越整个隐藏维度 $h$ 来求均值与方差：

$$
\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

其中 $\mu = \text{mean}(x)$ 和 $\sigma^2 = \text{var}(x)$ 都是沿隐藏维度 $h$ 计算的。

因此，尽管 LayerNorm 和 Dropout 的计算开销很低，但因为必须保留完整隐藏维度，它们仍会占用相当可观的激活显存。序列并行通过改沿序列维度切分，成功把这部分**显存**负担均匀分摊到了各个 GPU 上。

在实践中，我们会将左图所示的纯 TP 架构改造为右图所示的 TP + SP 架构。下图展示了我们如何借助不同的集合通信操作（分别标记为 $f$ 和 $g$）在张量并行区域与序列并行区域之间切换：

![纯 TP 与 TP+SP 的集合通信算子对照（前向：f = 空操作，f* = AllReduce，g = AllGather，g* = ReduceScatter；反向：f = AllReduce，f* = 空操作，g = ReduceScatter，g* = AllGather；SP 区域需要完整 hidden_dim）](assets/images/tp_sp_diagram.png)

这里的核心挑战在于：如何在维持低显存占用与数学严格正确性的前提下，高效地管理这些区域之间的切换。

在纯张量并行（TP）中，对于前向传播：

- $f$ 是一个空操作（no-op），因为进入 TP 区域前激活值在各个 rank 上本来就是完全相同的副本；
- $f^*$ 是一次 AllReduce，用于汇总同步各卡局部计算结果，确保输出正确。

而在反向传播中：

- $f^*$ 是一个空操作（no-op），因为梯度在各个 rank 上已经是同步的副本；
- $f$ 是一次 AllReduce，用于同步梯度。

之所以称 $f$ 和 $f^*$ 为**共轭算子对（*conjugate pairs*）**，是因为它们恰好彼此互补——在前向传播中一个是空操作、另一个是 AllReduce，到了反向传播时则正好对调。

而在序列并行（SP）中，我们改用另一对共轭算子，记作 $g$ 和 $g^*$。具体来说，我们在 SP 区域刻意避免使用 AllReduce，因为 AllReduce 会在每张卡上汇总出完整的激活张量，直接推高峰值显存，这就违背了引入 SP 的初衷。

那么，数据在 TP + SP 中究竟经历了什么变化？正如某位著名大语言模型爱说的那样，让我们一步一步拆解来看（以 $\text{TP}=2$ 为例）：

**初始 LayerNorm 层（SP 区域）**

- 输入张量 $X_1^*$ 和 $X_2^*$ 形状为 $(b, s/2, h)$，进入 LayerNorm 时已经沿序列维度完成切分；
- 每张 GPU 在各自的序列分块上独立计算 LayerNorm，得到 $Y_1^*$ 和 $Y_2^*$。

**第一次切换（SP → TP）**

- $g$ 操作（AllGather）将 $Y_1^*$ 和 $Y_2^*$ 沿序列维度拼接回完整的序列长度；
- 还原得到完整形状的 $Y$ $(b, s, h)$，因为紧随其后的列线性层需要完整的输入张量（以及完整的隐藏维度 $h$）。

**第一层线性变换（TP 区域）**

- $A_1$ 与 $A_2$ 为列线性层（column-linear），将 $Y$ 映射到沿隐藏维度切分的输出；
- 在每张 GPU 上独立施加 GELU 激活函数；
- 输出 $Z_1^*$ 与 $Z_2^*$ 的形状为 $(b, s, h/2)$（注：在 MLP 中对应隐藏扩维 $h_{\text{ff}}/2$）。

**第二层线性变换（TP 区域）**

- $B_1$ 与 $B_2$ 为行线性层（row-linear），将隐藏维度重新投影回 $h$；
- 各卡局部输出 $W_1$ 与 $W_2$ 形状均为 $(b, s, h)$，需要求和才能得到正确结果。

**最终切换（TP → SP）**

- $g^*$ 操作（ReduceScatter）一步到位完成两件事：既对前面行线性层的局部结果执行归约求和以确保数学正确性，又顺手把结果沿序列维度重新散射切分；
- 最终得到的 $W_1^*$ 与 $W_2^*$ 形状回到 $(b, s/2, h)$。

![TP+SP 单个 MLP 模块内部张量形状与集合通信逐步演变图](assets/images/tp_sp_diagram_zoomed.png)

序列并行的核心优势在于大幅降低了我们需要在显存中保存的**最大激活张量尺寸**。在单纯的张量并行下，我们在多处仍不得不保存完整形状 $(b, s, h)$ 的激活张量；而引入序列并行后，由于激活张量始终要么沿序列维度切分、要么沿隐藏维度切分，需要驻留显存的最大激活尺寸直接缩减为 $\frac{b \cdot s \cdot h}{\text{tp}}$。

在 TP 与 TP+SP 模式下追踪每一处张量究竟按哪个维度切分确实有点绕——相信我们，连我们自己有时也很难在脑子里把所有位置映射清楚！因此，我们整理了下面这张简明对照表，汇总前向传播过程中激活值（即 `hidden_states`）在隐藏维度 $h$ 与序列维度 $s$ 上的形状变化：

| 区域 | 仅 TP（TP only） | TP + SP（TP with SP） |
| --- | --- | --- |
| 进入 TP 区域（Column-Linear） | $h$：已切分（`weight_out` 已切分）<br>$s$：完整 | $h$：已切分（`weight_out` 已切分）<br>$s$：经 **AllGather** 恢复完整 |
| TP 区域内部 | $h$：已切分<br>$s$：完整 | $h$：已切分<br>$s$：完整 |
| 离开 TP 区域（Row-Linear） | $h$：完整（`weight_out` 完整 + **AllReduce** 保证正确性）<br>$s$：完整 | $h$：完整（`weight_out` 完整 + **ReduceScatter** 保证正确性）<br>$s$：经 **ReduceScatter** 切分为分片 |
| SP 区域 | $h$：完整<br>$s$：完整 | $h$：完整<br>$s$：已切分 |

对于词嵌入层（Embedding Layer），对应的形状变化如下：

| 区域 | 原生 TP（Vanilla TP） | TP + SP（TP with SP） |
| --- | --- | --- |
| 嵌入层（按词表维度切分的 Row-Linear） | $h$：完整（`weight_out` 完整 + **AllReduce** 保证正确性）<br>$s$：完整 | $h$：完整（`weight_out` 完整 + **ReduceScatter** 保证正确性）<br>$s$：经 **ReduceScatter** 切分为分片 |

借助序列并行，我们能够获得更深度的激活显存节省，从而把批次大小（batch size）和序列长度推向纯张量并行所无法企及的高度。让我们看看这对前面的 70B 参数模型意味着什么：

<iframe src="{{ 'assets/data/benchmarks/tp_sp_memoryusage.html' | relative_url }}" title="张量并行 + 序列并行（TP+SP）显存对比" data-height="460"></iframe>

可以看到，我们再次大幅压低了单张 GPU 的峰值显存占用，使得在 $\text{TP+SP}=16$ 下能够容纳长达 16k token 的序列——相比原生 TP 是一次显著提升！（当然，正如上一节所看到的，$\text{TP}=16$ 的并行度仍然偏大，我们会在下一节讨论如何进一步改进这一点。）

此时你可能会问一个很自然的问题：启用 TP+SP 会不会比原生 TP 带来**更多的通信开销**？答案是「既是，也不是」。在原生 TP 的前向传播中，每个 Transformer 块包含 2 次 AllReduce；而在 SP 中，每个 Transformer 块则包含 2 次 AllGather 和 2 次 ReduceScatter。因此从**通信操作次数**来看，SP 确实是纯 TP 的两倍。但别忘了，一次 AllReduce 操作本质上就可以拆解为一次 AllGather 加一次 ReduceScatter（参见附录中的「Ring AllReduce 速览」一节），因此从**总通信数据量**来看，两者其实是完全等价的！反向传播的推理完全相同，因为我们只需将每个前向算子替换为其共轭算子（$\text{no-op} \leftrightarrow \text{AllReduce}$ 以及 $\text{AllGather} \leftrightarrow \text{ReduceScatter}$）。

如果你仔细数过，就会发现每一层现在包含 4 次集合通信操作（Attention 2 次，MLP 2 次）。下图展示了开启张量并行 + 序列并行后 MLP 层的性能剖析时间线：

![TP+SP 模式下 MLP 层的计算与通信（AllGather / ReduceScatter）时间线](assets/images/tp_sp_overlap.svg)

与原生 TP 一样，TP+SP 中的通信同样难以与计算完全重叠，因此吞吐性能高度依赖底层通信带宽。同样地，与原生 TP 一致，TP+SP 在工程实践中通常也只限制在**单个节点内部**使用（保持 TP 并行度不超过单节点的 GPU 数量，例如 $\text{TP} \le 8$）。

我们可以通过基准测试量化这种通信开销随 TP 并行度增长而恶化的程度。下面我们在一个序列长度为 4096 的 3B 参数模型上，实测扩展 TP+SP 时的单卡吞吐与最大可容纳批大小：

<iframe src="{{ 'assets/data/benchmarks/tp_sp_scaling.html' | relative_url }}" title="TP+SP 吞吐扩展效率实测" data-height="460"></iframe>

我们再次看到了计算效率（左图）与显存容量（右图）之间的经典权衡。更高的并行度通过压缩激活显存使系统能塞进大得多的批次大小，但同时也拉低了单卡吞吐——尤其是在越过单节点 GPU 数量这一临界点之后。

让我们总结一下从上述基准测试中得到的关键结论：

- 无论是纯 TP 还是 TP+SP，最大的性能断崖都出现在 $\text{TP}=8 \to \text{TP}=16$ 这一步，因为这正是通信从**单节点内部（NVLink）**跨入**跨节点网络（EFA）**的分界线；
- TP+SP 在激活值上的额外显存节省，使我们能够比单独使用 TP 塞进大得多的批次大小（batch size）。

**我们已经看到，张量并行（TP）如何通过沿隐藏维度切分注意力和前馈运算来分片激活值，以及序列并行（SP）如何作为天然搭档，通过沿序列维度切分将其余操作也纳入分片体系。**

> **📝 注：** 由于 SP 区域中的 LayerNorm 在各个 TP rank 上处理的是序列的不同片段，它们在反向传播中算出的梯度彼此不同。为了确保 LayerNorm 权重在各卡之间保持同步，我们在反向传播时必须对它们的梯度执行一次 AllReduce（这与数据并行 DP 同步权重的原理类似）。不过，由于 LayerNorm 的参数量极小，这部分额外通信开销几乎可以忽略不计。

尽管如此，TP 与 SP 依然存在两大硬性局限：1）如果继续拉长序列长度，TP 区域内部的激活显存依然会发生爆炸；2）如果模型本身庞大到连 $\text{TP}=8$ 都装不下，强行跨节点扩展 TP 就会遭遇严重的网络通信降速。

为了攻克第一个问题，我们需要引入**上下文并行（Context Parallelism）**；而要解决第二个问题，则需要**流水线并行（Pipeline Parallelism）**。下面，我们先来看上下文并行！
