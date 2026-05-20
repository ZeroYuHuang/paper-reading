# Muon 优化器读书笔记

**日期:** 2026-03-07
**标签:** #优化器 #预训练 #LLM #效率
**来源:**
1.  [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/) (Keller Jordan)
2.  [Muon is Scalable for LLM Training](https://github.com/MoonshotAI/Moonlight) (Moonshot AI Technical Report)

---

## 1. 预备知识：AdamW 基准
要理解 Muon，我们需要先回顾目前 LLM 训练的标准优化器：**AdamW**。

### 什么是 AdamW？
AdamW (Adam with Weight Decay) 是一种**逐坐标自适应 (Coordinate-wise Adaptive)** 优化器。它根据每个参数的历史梯度来调整其学习率。

> **定义：逐坐标 (Coordinate-wise / Element-wise)**
> 如果一个操作将矩阵或向量中的每个数字视为独立的，就像它们只是一个分离的数字列表一样，那么这个操作就是逐坐标的。它忽略了数字之间的空间或结构关系（例如矩阵中的行与列）。

> **定义：自适应优化器 (Adaptive Optimizer)**
> 一种能够自动为每个参数调整学习率的优化器。如果某个参数的梯度非常大（变化很大），优化器会降低其学习率以防止超调。如果梯度很小，优化器会增加学习率以加速学习。

### 算法简述
对于每个参数 $w$ 和梯度 $g$：
1.  **动量 ($m$)**: 梯度的指数移动平均。
    $$ m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t $$
    > **定义：动量 (Momentum / Exponential Moving Average)**
    > 一种平滑噪声梯度的技术。我们不直接使用当前的梯度，而是使用过去梯度的加权平均值。这有助于优化器即使在当前批次数据噪声很大的情况下，也能继续朝着正确的方向移动。

2.  **方差 ($v$)**: 梯度平方的指数移动平均。
    $$ v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2 $$
    > **定义：方差 / 二阶矩 (Variance / Second Moment)**
    > 在优化中，“方差”或“二阶矩”指的是梯度*平方*的平均值。它衡量了参数梯度的“幅度”或“能量”。我们除以这个值的平方根来归一化更新量。

3.  **更新**:
    $$ w_{t+1} = w_t - \eta \left( \frac{m_t}{\sqrt{v_t} + \epsilon} + \lambda w_t \right) $$
    > **定义：权重衰减 (Weight Decay, $\lambda w_t$)**
    > 一种正则化技术，我们在每一步都减去权重值的一小部分。这可以保持权重较小并防止过拟合。在 AdamW 中，这与梯度更新是分开进行的，这就是为什么它被称为“解耦权重衰减 (Decoupled Weight Decay)”。

### 为什么它是基准？
*   **优点**: 它能很好地处理不同尺度的参数（例如偏置 vs 权重），并且在复杂的损失地形上比 SGD 收敛得更快。
*   **缺点**:
    *   **显存**: 需要为每个参数存储 2 个状态（$m$ 和 $v$）。
    *   **逐坐标**: 它将权重矩阵中的每个元素视为独立的，忽略了矩阵内部的相关结构（例如 $W$ 是一个线性变换这一事实）。

---

## 2. 什么是 Muon？
**Muon (Momentum Orthogonalized)** 是一种专门为神经网络中的 **2D 权重矩阵**（隐藏层）设计的新型优化器。

### 核心直觉
Muon 不是像 AdamW 那样逐元素地缩放更新，而是**逐矩阵**地缩放更新。它强制更新步长为一个**正交矩阵**。

> **Q: 为什么要强制更新为正交矩阵？（为什么不是正定？）**
>
> 1.  **纠正概念：正交 $\neq$ 正定**
>     *   **正定矩阵 (Positive Definite)**: 代表“拉伸”或缩放（如曲率）。
>     *   **正交矩阵 (Orthogonal)**: 代表“旋转”或反射（改变方向但不改变长度）。
>     > **定义：正交矩阵 (Orthogonal Matrix)**
>     > 一个方阵 $Q$ 如果其转置等于其逆矩阵：$Q^T Q = I$，则称其为正交矩阵。几何上它代表旋转或反射，保持向量长度不变。
>
> 2.  **“极分解”直觉**: 任何梯度 $G$ 都可以分解为 $G = U \cdot P$（方向 $\cdot$ 大小）。Muon 实际上是**保留了 $U$（方向）并丢弃了 $P$（大小）**。
> 3.  **为什么要丢弃 $P$（大小）?**: 在深度学习中，梯度的奇异值（大小）往往差异巨大（病态条件）。通过丢弃大小，Muon **平等对待所有方向**，相当于在矩阵层面做了一次“归一化”，防止梯度爆炸或消失。

可以这样理解：
*   **AdamW**: “这个特定的权重 $w_{ij}$ 梯度很大，所以我们要缩小它的更新幅度。”
*   **Muon**: “这整个权重矩阵 $W$ 应该朝着 $M$ 的方向移动，但我们要归一化 $M$，使其不拉伸或压缩信号，只进行旋转。”

### 算法
对于 2D 参数矩阵 $W$ 和其动量矩阵 $M$：

```mermaid
graph TD
    A[开始: 梯度 G_t] --> B[动量更新: M_t]
    B --> C[Newton-Schulz 迭代循环 (5次)]
    C --> D{是否正交?}
    D -- 否 --> C
    D -- 是 --> E[获得正交更新 O_t]
    E --> F[应用权重衰减 & RMS 缩放]
    F --> G[更新权重: W_{t+1}]
```

1.  **动量**: 与 SGD/Adam 相同。
    $$ M_t = \beta M_{t-1} + (1-\beta) G_t $$
2.  **正交化 (魔法步骤)**:
    Muon 将动量矩阵 $M_t$ 变换为一个正交矩阵 $O_t$，使得 $O_t^T O_t = I$。
    *   这是通过 **Newton-Schulz 迭代** 高效完成的（见下文）。

> **Q: 什么是 Newton-Schulz 迭代？它在这里起什么作用？**
>
> 它是 Muon 实现正交化的“魔法步骤”。计算真正的正交化 (SVD) 太慢了，而 Newton-Schulz 是一种**仅使用矩阵乘法**的迭代近似算法，非常适合 GPU。
>
> *   **定义：Newton-Schulz 迭代**
>     一种迭代算法，用于近似计算矩阵的极分解（正交化）。公式为 $X_{k+1} = \frac{1}{2} X_k (3I - X_k^T X_k)$。经过约 5 次迭代，矩阵就会变得非常接近正交矩阵。
>
> *   **定义：奇异值分解 (Singular Value Decomposition, SVD)**
>     寻找矩阵正交分量的“标准方法”，但计算成本高达 $O(N^3)$，在训练循环中使用过于昂贵。Muon 用 Newton-Schulz 代替了它。

3.  **更新**:
    $$ W_{t+1} = W_t - \eta \cdot O_t $$

### Newton-Schulz 迭代
计算真正的正交化 (SVD) 对于训练来说太慢了。Muon 使用了一种完全在 GPU Tensor Core 上运行的迭代近似方法：

$$ X_0 = \frac{M_t}{\|M_t\|} $$
$$ X_{k+1} = \frac{1}{2} X_k (3I - X_k^T X_k) $$

经过几次迭代（通常为 5 次），$X_k$ 就会变得非常接近正交矩阵。

---

## 3. 扩展规模：Moonshot AI 的 "Moonlight" 报告
**"Muon is Scalable for LLM Training"**

### 挑战
Muon 最初是用于小规模实验（NanoGPT）的“黑客工具”。将其扩展到 16B+ 参数最初失败了，因为：
1.  **缺乏正则化**: 纯正交更新本质上不会衰减权重。
2.  **尺度不匹配**: 不同的层（Embedding vs Attention vs MLP）需要不同的更新幅度。

### 关键解决方案
1.  **添加权重衰减**:
    $$ W_{t+1} = W_t - \eta (O_t + \lambda W_t) $$
2.  **RMS 缩放**:
    他们归一化了更新尺度，使得 Muon 更新的均方根 (RMS) 与参数本身的 RMS 相匹配，确保了跨层的稳定性。
    > **定义：均方根 (Root Mean Square, RMS)**
    > 衡量变化量幅度的统计指标。对于一组值 $x_1, ..., x_n$，$RMS = \sqrt{\frac{1}{n}\sum x_i^2}$。它类似于平均值，但给予较大值更高的权重。在深度学习中，通常用于衡量权重或梯度的“尺度”。

### 结果

#### 性能对比 (MMLU & 训练效率)

| 模型 | 总参数量 | 激活参数量 | 训练 Token 数 | 优化器 | MMLU (英文) | MMLU-pro |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Moonlight** | **16B** | **3B** | **5.7T** | **Muon** | **70.0** | **42.4** |
| Llama3.2-3B | 3B | 3B | 9T | AdamW | 54.75 | 25.0 |
| Qwen2.5-3B | 3B | 3B | 18T | AdamW | 65.6 | 34.6 |
| DeepSeek-V2-Lite | 16B | 2.4B | 5.7T | AdamW | 58.3 | 25.5 |

> **关键结论**: Moonlight 相比 Qwen2.5-3B 取得了显著更高的 MMLU 分数 (70.0 vs 65.6)，尽管它只使用了约 1/3 的训练 Token (5.7T vs 18T)。这验证了 **2倍样本效率** 的主张。

*(完整 Scaling Law 曲线请参考 [Moonlight 技术报告](https://github.com/MoonshotAI/Moonlight) 中的图 1)*

*   **效率**: 相比 AdamW 达到 **2倍样本效率**。（用一半的数据达到相同的损失）。
    > **定义：样本效率 (Sample Efficiency)**
    > 衡量模型需要多少数据（多少样本）才能达到特定性能水平的指标。样本效率越高意味着模型用更少的数据学得越快。

*   **显存**: Muon 仅跟踪动量（1 个状态），相比 AdamW（2 个状态）节省了显存。
*   **性能**: Moonlight-16B 模型（使用 Muon 训练）优于使用更多计算资源训练的 Llama/Qwen 模型。
    > **定义：帕累托前沿 (Pareto Frontier)**
    > 在多目标优化（例如性能 vs 成本）中，帕累托前沿是指一组最优解，在这些解中，你无法在不牺牲一个目标的情况下改善另一个目标。如果一个模型“推倒了帕累托前沿”，这意味着它实现了比以前任何模型更好的权衡（例如，以相同的训练成本获得更好的准确性）。

> **Q: 为什么说“纯正交本质上不会权重衰减”？**
>
> 这是一个常见的误区。
> *   **权重衰减 (Weight Decay)**: 公式是 $W_{new} = W - \lambda W$。几何上，这相当于把 $W$ 向原点 $(0,0)$ 拉近，使其模长变小。
> *   **正交更新 (Orthogonal Update)**: 公式是 $W_{new} = W - \eta O$。$O$ 是正交矩阵，意味着它的“长度”（范数）固定为 1。
> *   **区别**: Muon 的正交更新就像是告诉参数“往这个方向走 1 米”。**往某个方向走，并不代表会离原点更近！** 如果没有显式的 $\lambda W$ 项，参数可能会在空间中越走越远，导致模长失控。因此，Moonlight 必须显式地把 Weight Decay 加回来。

---

## 5. 分布式 Muon 实现 (ZeRO & 并行策略)

在 16B+ 参数规模下，Muon 必须结合分布式训练技术。以下是关于 **ZeRO-1 通信负载** 及各并行策略如何优化的详细分析。

### 论文解读：分布式 Muon vs ZeRO-1 AdamW
> 基于 Moonlight 论文中的 "Analysis" 章节对比。

| 对比维度 | ZeRO-1 AdamW | Distributed Muon | 优势/差异 |
| :--- | :--- | :--- | :--- |
| **显存占用** | **2 个状态** ($m, v$) | **1 个状态** ($m$) | Muon 显存占用减半 (50%) |
| **通信开销** | **8 单位** (4+4) | **10 单位** (4+2+4) | Muon 略高 (1.25倍)，但可接受 |
| **延迟** | 低 (逐元素操作) | 略高 (Newton-Schulz) | Muon 增加 1-3% 总体时间 (可忽略) |

#### 1. 显存占用 (Memory Usage)
*   **AdamW**: 需要存储一阶动量 $m$ 和二阶动量 $v$（通常为 FP32），因此每个参数需要额外的 2 个状态缓冲区。
*   **Muon**: 只需要存储一阶动量 $m$。由于它不使用二阶动量 $v$ 来归一化，因此**显存占用直接减半**。

#### 2. 通信开销详解 (Communication Overhead)
论文中提到 Distributed Muon 的通信负载是 Distributed AdamW 的 **$(1, 1.25]$ 倍**。这是如何计算的？

假设通信单位为“每个参数的字节数”：
*   **Distributed AdamW (ZeRO-1)**:
    1.  **Reduce-Scatter (Gradients)**: 4 字节 (FP32)。将梯度求和并分片到各 GPU。
    2.  **All-Gather (Parameters)**: 4 字节 (FP32)。优化器更新后，同步新的 FP32 参数。
    *   **总计**: $4 + 4 = 8$。

*   **Distributed Muon**:
    1.  **Reduce-Scatter (Gradients)**: 4 字节 (FP32)。同上。
    2.  **Gather (Momentum for Newton-Schulz)**: **2 字节 (BF16)**。
        *   *原因*: Newton-Schulz 需要对完整的动量矩阵 $M$ 进行矩阵乘法 ($M^T M$)。由于 ZeRO-1 将 $M$ 切分存储在不同 GPU 上，计算前必须先**Gather** 完整的 $M$ 块到本地。
        *   *优化*: 这一步使用 **BF16** 进行通信和计算，因此只占 2 字节。
    3.  **All-Gather (Parameters)**: 4 字节 (FP32)。同上。
    *   **总计**: $4 + 2 + 4 = 10$。

*   **结论**: $10 / 8 = 1.25$。这就是论文中 "1.25x upper-bound" 的来源。而在实际的多机多卡 (Multi-node DP) 训练中，由于部分 Gather 操作只在局部节点内进行，实际开销更接近 **1.0x**。

#### 3. 延迟 (Latency)
*   **来源**: Muon 需要执行 5 次 Newton-Schulz 迭代（矩阵乘法），这比 AdamW 的逐元素操作要慢。此外还有额外的 Gather 通信。
*   **影响**: 尽管优化器步长变慢了，但这部分时间通常只占整个训练步（前向+后向传播）的 **1% 到 3%**。
*   **优化**: 通过**计算与通信重叠 (Overlapping)** 技术（例如在 Gather 参数的同时计算 Newton-Schulz），可以将这部分延迟进一步隐藏。

---

### ZeRO-1 通信负载计算 (通用理论)

在标准数据并行 (Data Parallelism, DP) 配合 ZeRO-1 (Optimizer State Sharding) 的场景下，通信主要由梯度的 Reduce-Scatter 和参数的 All-Gather 组成。

假设模型总参数量为 $\Phi$ (Model Size)，参与 ZeRO 的设备数为 $N$。
单步训练的通信量（每个 GPU 发送/接收的数据量）计算如下：

1.  **Reduce-Scatter (梯度)**: 每个 GPU 计算出完整梯度后，将其分片平均并分发给负责对应参数碎片的 GPU。
    *   通信量 $\approx \Phi$ (更精确为 $\frac{N-1}{N} \Phi$)
2.  **All-Gather (参数)**: 优化器更新完分片参数后，需要将更新后的参数广播回所有 GPU。
    *   通信量 $\approx \Phi$ (更精确为 $\frac{N-1}{N} \Phi$)

**ZeRO-1 总通信负载 (每步):**
$$ C_{total} \approx 2\Phi $$

> **注意**: 这与标准 DDP (Distributed Data Parallel) 的 All-Reduce 通信量是一样的。ZeRO-1 的主要贡献是**减少显存** (将优化器状态 $M, V$ 切分存储)，而不是减少通信量。

### 并行策略如何降低通信负载？

当引入 TP (张量并行), PP (流水线并行), EP (专家并行) 时，它们通过**切分模型**，使得每个 GPU 上需要参与 ZeRO 同步的参数量 $\Phi$ 变小，从而降低了 ZeRO 的通信压力。

#### 1. TP (Tensor Parallelism)
TP 将每一层的权重矩阵 $W$ 切分到多个 GPU 上。
*   **效果**: 单个 GPU 只需要维护 $\frac{1}{TP}$ 的参数。
*   **ZeRO 负载**: 参与 ZeRO 同步的参数量从 $\Phi$ 变为 $\frac{\Phi}{TP}$。
*   **代价**: 引入了 TP 组内的 All-Reduce 通信（在前向和后向传播中）。

#### 2. PP (Pipeline Parallelism)
PP 将模型的不同层（Layers）分配到不同 GPU 上。
*   **效果**: 单个 GPU 只需要维护 $\frac{1}{PP}$ 的层。
*   **ZeRO 负载**: 参与 ZeRO 同步的参数量从 $\Phi$ 变为 $\frac{\Phi}{PP}$。
*   **代价**: 引入了点对点 (P2P) 通信（在流水线阶段之间），可能会产生气泡 (Bubble)。

#### 3. EP (Expert Parallelism)
针对 MoE 模型，专家层 (Experts) 被分配到不同 GPU。
*   **效果**: 每个 GPU 只持有部分专家。对于 EP 负责的参数，通常**不需要**进行 ZeRO 风格的梯度同步（因为不同 GPU 训练的是不同的专家，梯度不共享）。
*   **ZeRO 负载**: 专家参数完全**移出**了 ZeRO 通信环路（或者仅在极小的 EP 组内同步）。这对于 MoE 模型至关重要，因为专家参数通常占总参数的绝大部分。
*   **代价**: 引入了 All-to-All 通信（用于分发 Token 到对应的专家）。

#### 4. DP (Data Parallelism)
*   **误区**: 增加 DP 并行度 (增加 GPU 数量) 本身**不会**减少单个 GPU 的 ZeRO 通信量（始终维持在 $2\Phi$）。
*   **Muon 的贡献**: 虽然 DP 不减少单步通信，但 Muon 的**2倍样本效率**意味着达到同样效果所需的总步数减半，从而使**总训练通信时间减半**。

### Muon 的额外考量：Newton-Schulz 通信

Distributed Muon 引入了一个新的通信开销：**Newton-Schulz 迭代**。
因为 Newton-Schulz 需要计算 $X^T X$，如果矩阵被 TP 切分了，这需要一次额外的 All-Reduce。

$$ C_{Muon} = C_{ZeRO} + \Delta_{NS} $$

*   **优化方案 (Tiling)**: 为了避免对全量大矩阵进行昂贵的正交化，DeepSeek/Moonlight 等实现通常采用**分块 (Tiling)** 策略，将大矩阵切分为小块独立进行 Newton-Schulz，或者利用 TP 切分后的局部矩阵特性，尽量减少跨节点的额外通信。

---

## 6. 论文深度解读：Muon 的理论优势

> **Q: [进阶] 为什么论文说 Muon 的范数约束比 Adam "更合理"？**
>
> 这是一个基于“算子理论”的视角：
> 1.  **优化视角**: 优化可以看作是“在限制步长大小的前提下，寻找下降最快的方向”。不同的优化器定义“步长大小”（范数）的方式不同。
> 2.  **Adam (Max-of-Max Norm)**: Adam 类似于限制**每个独立参数**的变化幅度（$\ell_\infty$ 范数）。它把权重矩阵看作一堆无关的数字。
> 3.  **Muon (Spectral Norm)**: Muon 限制的是矩阵的**谱范数**（Spectral Norm，即最大奇异值）。
> **结论**: 神经网络的权重本质上是作用于向量的**算子 (Operator)**。在欧几里得空间下，衡量算子大小最自然的方式是**谱范数**。因此，Muon 尊重了权重的矩阵结构，而 Adam 忽略了这一点。

> **Q: [进阶] 为什么论文强调要修正 Muon 的 "Update RMS"（更新均方根）？**
>
> *   **Adam 的特性**: Adam 的更新量的 RMS（平均幅度）通常保持在 1 左右，与参数矩阵的大小无关。
> *   **Muon 的问题**: 原始 Muon 的更新量 RMS 与矩阵形状 $[A, B]$ 有关，近似为 $\sqrt{1/\max(A, B)}$。
>     *   **大矩阵 (Large Shape)**: 如巨大的 MLP 层，$\max(A, B)$ 很大，导致 RMS 很小。结果：**更新太慢**，模型学不动。
>     *   **小矩阵 (Small Shape)**: 如 GQA 中的独立 KV head，$\max(A, B)$ 很小，导致 RMS 很大。结果：**更新太猛**，训练不稳定。
> *   **Moonlight 的改进**: 强制对 Muon 的更新进行缩放，使其 RMS 保持一致（类似于 Adam），从而解决了跨层级的尺度不匹配问题。

> **Q: [进阶] 为什么 AdamW 更新量的 RMS（均方根）通常接近 1？**
>
> 这是一个关于 AdamW 归一化机制的数学特性：
> 1.  **AdamW 的更新项**: 忽略 $\epsilon$ 和偏置修正，更新步长近似为 $\Delta w \approx \eta \cdot \frac{m_t}{\sqrt{v_t}}$。
> 2.  **分母的含义**: $v_t$ 是梯度平方的移动平均，即 $v_t \approx \mathbb{E}[g^2]$。因此，$\sqrt{v_t} \approx \sqrt{\mathbb{E}[g^2]} = \text{RMS}(g)$（梯度的均方根）。
> 3.  **分子的含义**: $m_t$ 是梯度的移动平均，即 $m_t \approx \mathbb{E}[g]$。
> 4.  **比率**: 更新量的大小主要由 $\frac{g}{\text{RMS}(g)}$ 决定。
>     *   如果梯度是随机噪声，这个比率的幅度在每个坐标上都接近 1（或者是 -1/+1，类似于 SignSGD）。
>     *   因此，AdamW 本质上把每个参数的更新幅度“标准化”到了 1 左右的量级，而不受梯度原始大小的影响。
> 5.  **对比**: 这就是为什么 Muon 需要手动修正 RMS，因为它使用的是矩阵级的正交化，而不是逐元素的归一化，如果不干预，其更新幅度会随矩阵尺寸变化。

---

## 5. 总结与比较

| 特性 | AdamW | Muon |
| :--- | :--- | :--- |
| **权重视角** | 独立数字的集合 | 线性变换矩阵 |
| **更新逻辑** | 除以 $\sqrt{\text{方差}}$ (逐元素) | 正交化动量 (逐矩阵) |
| **计算成本** | 低 (逐元素操作) | 中等 (矩阵乘法) |
| **显存成本** | 高 (2 个状态: $m, v$) | **低** (1 个状态: $m$) |
| **最适用于** | Embeddings, Norms, Biases | **大型线性/密集层** |
