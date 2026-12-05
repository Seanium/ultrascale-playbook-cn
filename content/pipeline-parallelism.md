在张量并行（Tensor Parallelism）一节中，我们看到一旦试图将张量并行扩展到超出单个节点的 GPU 数量（通常为 4 张或 8 张），就会撞上带宽更低的“节点间互联网络（inter-node connection）”，从而严重损害训练性能。我们在集群上跨多个节点（每个节点包含 8 张 GPU）对集合通信操作进行基准测试，可以清楚地看到节点间通信对 AllReduce 等操作的影响：

<iframe src="{{ 'assets/data/benchmarks/pp_comm_bandwidth.html' | relative_url }}" title="流水线并行（PP）点对点通信带宽分析" data-height="460"></iframe>

*不同节点数量下的节点间通信带宽实测：图中实线表示中位数，阴影区域表示第 5 至第 95 百分位区间，涵盖 AllReduce、AllGather 与 ReduceScatter 操作。*

序列并行与上下文并行能够有效应对长序列问题，但如果显存瓶颈的根源不在于序列长度，而在于模型本身的体积，它们就帮不上太大忙了。对于超大规模模型（70B 及以上参数），仅模型权重本身就可能突破单个节点 4–8 张 GPU 的显存上限。为了解决这一难题，我们可以祭出第四个（也是最后一个通用维度之一的）并行维度：**流水线并行（Pipeline Parallelism，PP）**。

流水线并行的思想既简洁又强大——将模型的各个层切分到多张 GPU 上！例如，如果我们有 8 张 GPU，可以把第 1–4 层放在 GPU 1 上，第 5–8 层放在 GPU 2 上，依此类推。如此一来，每张 GPU 只需要存储和计算模型的一部分层，单卡显存需求随之大幅下降。下面我们在一个 8B 参数模型上实际观察流水线并行对显存占用的影响：

> **提示**：这一技术可能会让你联想到此前讨论的 ZeRO-3，二者都会将模型参数切分到多张 GPU 上。我们将在后续的“5D 并行全景总结”一节中对这两种技术进行详细对比。

<iframe src="{{ 'assets/data/benchmarks/pp_memoryusage.html' | relative_url }}" title="流水线并行（PP）单卡显存占用实测" data-height="460"></iframe>

观察上图，我们会发现一个很有意思的现象：虽然模型参数被非常整齐地切分到了多张 GPU 上，但**每张 GPU 上的激活（activation）显存几乎保持不变**！这意味着流水线并行本身并不能帮我们节省激活显存。

> **注**：原因在于每张 GPU 在启动第一次反向传播之前，都需要先执行 $\text{PP}$ 次前向传播。尽管每张 GPU 只负责全部层数的 $1/\text{PP}$，但它必须在第一次反向传播开始前缓存 $\text{PP}$ 个微批次的激活，最终存储的总激活量为 $\text{PP} \times (\text{activs} / \text{PP}) \approx \text{activs}$；换言之，每张 GPU 仍然需要处理完整批次的数据（只是在不同层上），因此单卡激活显存需求与不使用流水线并行时大致相同。上一张 GPU 计算完所负责层的激活后，会将其发送给下一张 GPU 继续执行前向传播。

由此引入了一种全新的通信模式：我们不再像数据并行中的 ZeRO-3 那样在卡间传输模型参数，而是在一条“流水线”上依次在相邻 GPU 之间传递激活张量。虽然概念上非常直观，但要想高效地实现流水线并行却相当棘手。下面让我们深入剖析其中的核心细节！

## 在多节点间切分层：全前向、全反向（AFAB）

首先，假设我们只是简单地将模型的各层分散到多张设备上——比如第一张 GPU 负责前几层，第二张 GPU 负责接下来的几层，以此类推。此时，整个模型的前向传播就变成：将这批数据沿着模型依次传递，从而**顺次**调用每一张计算设备。

这种做法带来了一个立竿见影的优势：所需的互联带宽非常低，因为我们只需沿着模型深度在寥寥几个切分边界处发送中等体积的激活张量。与张量并行（TP）在**每一层内部**都要执行多次集合通信相比，这是一个巨大的差别。

不过，你可能已经隐约嗅到了麻烦的气息：**“依次（sequentially）”**、**“顺次（successively）”**？！在并行计算的世界里，尤其是在我们前面花大力气讨论过计算与通信重叠之后，这两个词听起来可一点也不高效。

没错，读者朋友！流水线并行的核心挑战，就在于如何巧妙地绕开 PP 天然的串行依赖，让所有 GPU 始终保持忙碌，避免出现“一张卡在算、其余卡都在干等”的窘境。下面展示了对模型执行一次朴素的前向与反向传播时，各张 GPU 的利用率分布（图中的数字表示模型层编号）：

![16 层模型分布在 4 张 GPU 上的朴素流水线并行示例，数字对应模型层编号（Layer ID）。](assets/images/pp_afab.svg)

图中灰色区域代表的空闲等待时间通常被称为**“气泡（bubble）”**。在我们前面倾注了那么多心血压榨吞吐量之后，看到如此巨大的灰色空白恐怕会让你心痛不已。

我们可以通过量化因气泡损失的时间，来评估一种流水线配置的效率。设 $t_f$ 和 $t_b$ 分别表示单个微批次在流水线单个阶段（stage）上的前向传播和反向传播耗时（一个常见且简单的经验假设是 $t_b \approx 2 \times t_f$，如上图所示）。如果能够实现完美并行，理想总耗时应为 $t_{\text{id}} = t_f + t_b$。但从上图中可以数出，由于流水线气泡的存在，会产生额外的等待时间：

$$
t_{\text{pb}} = (p - 1)(t_f + t_b)
$$

其中 $p$ 为流水线并行度（即上图中参与流水线的 GPU 数量），$t_{\text{pb}}$ 表示每张 GPU 在其他 GPU 计算时不得不空等的时间总和。

由此可以计算额外气泡时间与理想计算时间之比：

$$
r_{\text{bubble}} = \frac{(p - 1)(t_f + t_b)}{t_f + t_b} = p - 1
$$

可见，随着流水线阶段数增加，气泡时间不断扩大，硬件利用率急剧下滑。在朴素实现中，气泡的代价极其惊人！

好在研究者们已经设计出多种流水线并行调度方案，专门用于**压缩气泡的规模**。

让我们先从工具箱里拿出第一件利器：像之前在数据并行中那样，把整个批次（batch）切分成若干更小的微批次（micro-batch），使它们能够并行或近乎并行地流过流水线。这样一来，当第二张 GPU 正在处理第 1 个微批次时，第一张 GPU 就可以立刻开始处理第 2 个微批次。下图展示了使用 8 个微批次时的调度时间线：

![使用 8 个微批次的 AFAB（全前向、全反向）流水线并行调度示意。](assets/images/pp_afab2.svg)

> **注**：在上一张图中，方块里的数字代表模型层编号；但从本图开始，后续所有流水线并行调度图中的数字均代表**微批次编号（micro-batch ID）**。你可以把这里的每一个方块理解为包含若干个模型层的完整阶段（stage），正如上一张图所示。

上述调度方案被称为**全前向、全反向（All-Forward, All-Backward，简称 AFAB）**调度，因为我们先执行完所有微批次的前向传播，再统一执行所有微批次的反向传播。它的优点在于前向与反向阶段在整体上依然是顺次进行的，从而最大程度保留了常规模型训练代码的组织结构，使其成为最容易实现的流水线并行方案之一。

你可以在 Picotron 中查看 AFAB 流水线的完整实现：

{% details 👉 Picotron 中的 AFAB 流水线并行实现（点击展开） %}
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
*代码来源：`huggingface/picotron` (`picotron/pipeline_parallel/pipeline_parallel.py`, L54–L83)。*
{% enddetails %}

现在我们来估算 AFAB 方案中的气泡大小。与第一个朴素例子相比，唯一的区别在于处理 $m$ 个微批次的理想计算时间现在变成了 $t_{\text{id}} = m(t_f + t_b)$：

$$
r_{\text{bubble}} = \frac{(p - 1)(t_f + t_b)}{m(t_f + t_b)} = \frac{p - 1}{m}
$$

由此可见，我们可以通过增加微批次数量 $m$ 来缓解流水线阶段的低效问题，将气泡比例缩小 $m$ 倍。

然而，与气泡同样令人头疼的，是保存所有激活所需的显存开销。在 AFAB 中，我们必须把全部 $m$ 个微批次的激活一直保存在显存里，直到进入反向传播阶段才能陆续释放——这很快就会引发严重的**显存爆炸**。我们能否做得更好，避免这种显存爆炸呢？

既然显存爆炸是由“为反向传播暂存的大量激活”引起的，不妨换个思路：我们能不能在还在执行其余微批次前向计算的同时，就**尽早开始执行反向传播**？这样就能在第一时间释放反向传播用完的激活显存。

## 一前向一反向（1F1B）与 Llama 3.1 方案

这种调度方案被称为**一前向一反向（One-Forward-One-Backward，简称 1F1B）**，因为在其中间的稳态阶段（steady state），每张 GPU 会严格交替执行一次前向传播和一次反向传播。其核心理念就是尽可能早地启动反向传播。调度时间线如下图所示：

![一前向一反向（1F1B）流水线并行调度示意。](assets/images/pp_1f1b.svg)

如果你仔细数一数图中的灰色区域，会发现气泡的总大小其实与 AFAB **完全相同**，因此单看固定 $m$ 时的训练效率并没有显著提升。但关键在于，我们现在只需要同时缓存 $p$ 个微批次的激活（$p$ 为流水线并行度），而不再需要缓存全部 $m$ 个微批次的激活（$m$ 为微批次总数），这就彻底缓解了 AFAB 调度中的激活显存爆炸问题。反过来，由于显存压力大幅下降，我们就能放入更多的微批次 $m$，从而间接把气泡压得更小。

从上图中也能清晰看出 1F1B 引入的一大工程复杂度：前向传播和反向传播不再是泾渭分明地顺序执行，而是在多张设备间并行且交错地推进。这意味着我们必须在**每张设备上独立地调度从前向到反向的切换**，而无法继续使用传统那种简单统一的中央训练循环。

这也是为什么在工程上实现流水线并行，通常需要对训练框架代码以及模型定义代码同时进行相当大范围的改造。

同样，你可以在 Picotron 中查看 1F1B 的完整实现：

{% details 👉 Picotron 中的 1F1B 流水线并行实现（点击展开） %}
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
*代码来源：`huggingface/picotron` (`picotron/pipeline_parallel/pipeline_parallel.py`, L85–L145)。*
{% enddetails %}

接下来，我们通过集群上的实测基准，看看 1F1B 流水线并行调度在实际扩展时的表现如何：

![不同微批次配置下 1F1B 流水线并行的吞吐量扩展曲线。](assets/images/pp_1f1b_scaling.png)

在左图中，当微批次数量等于或小于流水线并行度减一（$m = p - 1$）时，我们可以直观感受到流水线气泡的破坏力——不仅吞吐量很低，甚至在扩大 PP 规模时性能还会进一步下滑。右图则表明，当微批次数量远大于 PP 并行度（$m = 32 \gg p - 1$）时，低 PP 度下的性能得到显著改善，但在非常高的 PP 度下依然会受到制约。在真实训练任务中，我们不可能无限制地增加微批次数量来维持 $m \gg p - 1$ 的比例，因为最终受限于目标全局批次大小（global batch size）。一旦达到允许的最大微批次数，继续增大 PP 并行度就必然会按照 $r_{\text{bubble}} = \frac{p - 1}{m}$ 推高气泡占比。

颇具启发性的是，即使在微批次数较少的情况下，当流水线从单节点（$p = 8$）扩展到双节点（$p = 16$）时，性能也仅仅下降了 **14%**——这远优于张量并行在类似跨节点场景下通常高达约 **43%** 的性能折损。正因其在面对低带宽节点间网络时的稳健表现，流水线并行在多节点分布式训练中极具吸引力。

尽管 1F1B 显著降低了激活显存占用，但从上面这张扩展图仍然可以看出，流水线气泡依旧是制约效率的主要瓶颈。只要气泡规模仍然与流水线阶段数 $p$ 成正比，我们就会白白浪费宝贵的 GPU 算力。我们能否设计出更聪明的调度方式，把这部分浪费掉的计算时间压到最低？

## 交错阶段（Interleaving Stages）

1F1B 调度帮我们优化了显存占用，但对空闲气泡的大小并没有太大改观。还有办法继续突破这一边界吗？

答案是肯定的——前提是我们愿意引入少量额外的通信操作。是时候介绍**交错阶段（Interleaved Stages）**调度了！

到目前为止，我们都是沿着模型深度方向做连续的朴素切分，例如在第一张 GPU 上放第 1–4 层，在第二张 GPU 上放第 5–8 层。但其实还有其他切分层的思路——例如，让第一张 GPU 持有奇数层（第 1、3、5、7 层），让第二张 GPU 持有偶数层（第 2、4、6、8 层）。

从宏观上看，这相当于构造了一条**“循环流水线（looping pipeline）”**：每一个微批次在前向传播穿过整个模型的过程中，会在各张 GPU 之间循环流转多圈。下面通过图示直观地看看它的运行方式：

![4 张 GPU 上的交错 1F1B 流水线并行示例。数字仍对应微批次编号（micro-batch ID），为清晰起见，图中用不同颜色区分了模型的前半段层与后半段层，以展示层在各 GPU 间的交错分布。](assets/images/pp_1f1b_interleaved.svg)

显而易见，这里会产生额外的跨卡通信，因为完成原本单次穿过各卡就能算完的计算量，现在微批次需要多次经过每一张 GPU。但回报同样丰厚：由于每个模型块（chunk）更小、前向与反向传播能够更紧密地交错执行，单次前向与反向块耗时都缩小了 $v$ 倍（其中 $v$ 是每张 GPU 负责的虚拟阶段数或模型块数量）：

$$
\begin{aligned}
t_{\text{pb}} &= \frac{(p - 1)(t_f + t_b)}{v} \\
r_{\text{bubble}} &= \frac{1}{v} \frac{(p - 1)(t_f + t_b)}{m(t_f + t_b)} = \frac{p - 1}{v \cdot m}
\end{aligned}
$$

如此一来，我们既可以通过增加微批次数 $m$，也可以通过增加每卡交错阶段数 $v$ 来压缩气泡；但定量来看，通信总量也会同步放大 **$v$ 倍**，因此这是一个典型的“以通信换气泡”的权衡。下图展示了 $p = 8$ 时的多种配置对比：其中特例 $m = 1, v = 1$ 对应朴素流水线并行，$v = 1$ 的配置对应 AFAB 或 1F1B，而 $v \neq 1$ 则对应交错流水线配置。

<iframe src="{{ 'assets/data/benchmarks/pp_bubblesize.html' | relative_url }}" title="流水线并行气泡占比随微批次数变化" data-height="460"></iframe>

与此同时，调度决策在这里也变得更加复杂：在某一时刻、某一张 GPU 上，我们需要决定究竟是优先让**较早的微批次**继续通过**较后的模型层**——即尽快闭合前向与反向循环（称为**深度优先，depth-first**，优先让已有微批次尽早完成出队），还是优先让**较晚的微批次**进入**较早的模型层**（称为**广度优先，breadth-first**，优先尽可能把流水线填满）。这一调度策略选择在《Breadth-First Pipeline Parallelism》论文中有着详尽的剖析 <d-cite key="lamypoirier2023breadthfirstpipelineparallelism"></d-cite>。

至此，你已经掌握了理解 **Llama 3.1** 流水线并行架构所需的全部拼图：它采用的正是**带交错阶段的 1F1B 调度**，并配有可在深度优先与广度优先之间灵活调节的优先级配置：

![Llama 3.1 采用的带可调深度优先/广度优先优先级的交错 1F1B 流水线调度示意。](assets/images/pp_llama3.1_schedule.png)

不过，流水线调度的演化之路还没有走到终点——近来已有多种新方法被提出，能够**把气泡几乎压缩至零**！例如，DeepSeek-V3/R1 的训练实现中就应用了这类前沿技术 <d-cite key="deepseekai2024deepseekv3technicalreport"></d-cite>。勾起你的好奇心了吗？在离开流水线并行的世界之前，让我们快速一窥这些堪称“魔法”的零气泡调度方案！

## Zero Bubble 与 DualPipe

近来学界与业界提出了更加精密的调度方法，使流水线能够逼近“零气泡（zero bubble）”状态，例如 DeepSeek-V3/R1 所采用的流水线实现 **DualPipe**。其中的奥秘在于：将反向计算过程在**更细的粒度上进一步拆分**，从而以极高的效率交错编排各个子操作。

> **注**：在 DeepSeek-V3 技术报告 <d-cite key="deepseekai2024deepseekv3technicalreport"></d-cite> 中，作者颇为自豪地指出，其 DualPipe 方案实现了“近乎为零的 All-to-All 通信开销（near-zero all-to-all communication overhead）”。

让我们通过概括 DualPipe 的先驱工作——Sea AI Lab 提出的 **Zero Bubble（零气泡流水线并行）** <d-cite key="qi2023zerobubblepipelineparallelism"></d-cite>——来快速理解背后的原理。Zero Bubble 的核心洞察十分简洁：一次矩阵乘法的反向传播实际上包含两个彼此独立的操作——**对输入的反向计算（记作 $B$）**与**对权重的反向计算（记作 $W$）**。

其中，$B$（输入梯度）的计算结果是执行前一层反向传播的必要输入；但 $W$（权重梯度）的输出并不会被后续任何层的反向传播所依赖，通常只需要在优化器更新（optimizer step）之前计算完毕即可。我们可以在 Zero Bubble 论文的如下计算图中清楚地看到这一依赖结构：

![Zero Bubble 计算图：将矩阵乘法反向传播拆分为依赖关键路径的输入梯度 B 与可延迟调度的权重梯度 W。](assets/images/pp_zerobubble_compgraph.png)

这意味着，只要在同一个阶段内对应的 $B$ 执行之后，**$W$ 可以被灵活地调度到任意时刻**！这就允许我们有策略地把 $W$ 塞进流水线的空闲气泡里。下图展示了这种细粒度拆分的威力——最下方的 ZB-H2 调度便是一个充分利用 $B/W$ 拆分实现的（理论）零气泡调度示例：

![上方（Zero Bubble 论文图 2）：经典 1F1B 调度，交错执行前向与粗粒度反向。下方两图（Zero Bubble 论文图 3）：将反向拆分为细粒度 B 与 W 后的两种手工调度方案，其中最下方的 ZB-H2 展示了理论上可实现的零气泡调度。](assets/images/pp_zerobubble_ppschedule.png)

DeepSeek 在 V3 技术报告 <d-cite key="deepseekai2024deepseekv3technicalreport"></d-cite> 中提出的 **DualPipe**，则在这一细粒度拆分思想的基础上更进一步：它沿 PP 维度的**两端同时发射两路相向传播的流水线数据流**，并将两路数据流的计算与通信深度交错，从而把 GPU 空闲时间压榨到极致。下图展示了 DualPipe 的调度时间线——正如你所见，它的编排复杂度远超之前的方案：

![DeepSeek-V3 提出的 DualPipe 双向零气泡流水线调度示意。](assets/images/pp_zerobubble_dualpipe.png)

一般来说，要想彻底优化这类高度复杂的调度方案，必须精确测量各项细粒度操作的真实耗时，并借助**整数线性规划（Integer Linear Programming，ILP）**求解器来最小化最终气泡时间（具体启发式策略与调度算法可参阅 Zero Bubble 原论文 <d-cite key="qi2023zerobubblepipelineparallelism"></d-cite>）。正因 Zero Bubble 与 DualPipe 的工程实现过于庞大复杂，我们无法在此直接贴出精简的代码片段，但通过上述剖析，你应当已经掌握了它们背后的核心机制。

至此，我们的流水线调度与气泡优化之旅告一段落，希望这段探索让你收获颇丰！

接下来，是时候转向我们将要详述的最后一种并行范式——用于高效训练超大规模稀疏模型的**专家并行（Expert Parallelism）**。
