# GPU 分布式通信原语 (Communication Primitives)

**日期:** 2026-03-07
**标签:** #分布式训练 #NCCL #通信 #并行策略

在分布式深度学习（特别是 LLM 训练）中，GPU 之间的通信效率往往是系统扩展性的瓶颈。理解底层的通信原语对于理解 **ZeRO, DDP, TP, EP** 等高级策略至关重要。

几乎所有的现代 GPU 通信都通过 **NVIDIA NCCL** (NVIDIA Collective Communications Library) 库实现。

---

## 1. 核心通信原语图解

假设我们有 **4 个 GPU** (Rank 0 ~ Rank 3)，每个 GPU 持有数据块。

### 深入底层：Ring All-Reduce 算法详解
> 为什么 All-Reduce 的通信量是 $2\Phi$？
> 这并非拍脑袋得出的数字，而是基于经典的 **Ring（环形）算法** 推导出来的。

假设有 $N$ 个 GPU，待同步的总数据量为 $\Phi$（例如模型梯度）。
我们将数据切分为 $N$ 个小块，每块大小为 $\frac{\Phi}{N}$。

**阶段一：Reduce-Scatter (归约散播)**
*   **目标**: 让每个 GPU 得到**其中一块**的完整累加和。
*   **过程**:
    *   GPU 0 发送第 0 块给 GPU 1，接收 GPU $N-1$ 的第 $N-1$ 块...
    *   这个过程像接力赛一样进行 $N-1$ 步。
*   **通信量计算**:
    *   每个 GPU 在每一步发送 1 个小块 ($\frac{\Phi}{N}$)。
    *   总共进行了 $N-1$ 步。
    *   单卡发送总量 = $(N-1) \times \frac{\Phi}{N} \approx 1 \cdot \Phi$ (当 $N$ 很大时)。
*   **结果**: 数据虽然累加好了，但分散在各处。GPU 0 只有第 1 块的和，GPU 1 只有第 2 块的和...

**阶段二：All-Gather (全收集)**
*   **目标**: 把分散的结果同步给所有人。
*   **过程**:
    *   GPU 0 把自己手里那块完整的和发送给 GPU 1...
    *   同样进行 $N-1$ 步，让所有块传遍整个环。
*   **通信量计算**:
    *   每个 GPU 在每一步发送 1 个小块 ($\frac{\Phi}{N}$)。
    *   总共进行了 $N-1$ 步。
    *   单卡发送总量 = $(N-1) \times \frac{\Phi}{N} \approx 1 \cdot \Phi$。

**总账单 (Total Cost)**
$$ \text{All-Reduce} = \text{Reduce-Scatter} + \text{All-Gather} $$
$$ \text{总通信量} \approx 1\Phi + 1\Phi = 2\Phi $$

这也是为什么 ZeRO 能够通过只做 Reduce-Scatter (1$\Phi$) 或只做 All-Gather (1$\Phi$) 来将通信量减半或者分摊到不同阶段的原因。

### 1.1 Broadcast (广播)
*   **定义**: 某个主节点（Root）将一份数据发送给所有其他节点。
*   **用途**: 模型初始化时同步参数（Rank 0 读取权重，广播给其他 Rank）。
*   **图解**:
    ```mermaid
    graph LR
        subgraph Before
        R0[Rank 0: A]
        R1[Rank 1: -]
        R2[Rank 2: -]
        R3[Rank 3: -]
        end
        
        R0 --> R1
        R0 --> R2
        R0 --> R3
        
        subgraph After
        R0'[Rank 0: A]
        R1'[Rank 1: A]
        R2'[Rank 2: A]
        R3'[Rank 3: A]
        end
    ```

### 1.2 Scatter (散播)
*   **定义**: 主节点将一份大数据切分成 N 块，分发给 N 个节点。
*   **图解**: Rank 0 有 `[A, B, C, D]` $\to$ Rank 0:`A`, Rank 1:`B`, ...

### 1.3 Gather (收集)
*   **定义**: 所有节点将自己的数据发送给主节点，主节点将其拼接到一起。
*   **图解**: Rank 0:`A`, Rank 1:`B`... $\to$ Rank 0 拥有 `[A, B, C, D]`。

---

## 2. LLM 训练中的“四大金刚”

在实际训练中，简单的 Broadcast/Gather 很少直接使用，更多使用的是以下复合操作。

### 2.1 All-Reduce (全归约)
*   **定义**: 所有节点都持有数据（如梯度），需要对这些数据进行**归约**（如求和 Sum, 取平均 Mean），最终**所有节点**都获得相同的归约结果。
*   **公式**: $Y = \sum_{i=0}^{N-1} X_i$ (所有 GPU 上的 $Y$ 都一样)
*   **场景**: **DDP (Distributed Data Parallel)** 的反向传播。每个 GPU 算出自己的梯度，通过 All-Reduce 求和，使所有 GPU 获得相同的平均梯度来更新权重。
*   **通信量**: $2\Phi$ (Ring 算法下，$\Phi$ 为数据量)。
*   **分解**: All-Reduce 等价于 **Reduce-Scatter + All-Gather**。

### 2.2 Reduce-Scatter (归约散播)
*   **定义**: 所有节点对数据进行归约（求和），但结果**不完整保留**在任何一个节点上，而是**切分**后分散存储在各个节点。
*   **图解**:
    *   Rank 0: $[A_0, B_0]$
    *   Rank 1: $[A_1, B_1]$
    *   **操作**: 求和 $A = A_0+A_1$, $B = B_0+B_1$。
    *   **结果**: Rank 0 只有 $A$，Rank 1 只有 $B$。
*   **场景**: **ZeRO-1 / ZeRO-2**。
    *   DDP 需要每个 GPU 都有完整的梯度（All-Reduce）。
    *   ZeRO 认为这很浪费显存。通过 Reduce-Scatter，每个 GPU 只维护**一部分**梯度的和，并只负责更新这一部分参数。
*   **通信量**: $\Phi$。

### 2.3 All-Gather (全收集)
*   **定义**: 每个节点持有一部分数据，操作后，**所有节点**都获得了所有数据的拼接结果（即完整数据）。
*   **图解**:
    *   Rank 0: $A$
    *   Rank 1: $B$
    *   **结果**: 所有 Rank 都有 $[A, B]$。
*   **场景**: **ZeRO-3** 的前向传播。
    *   在 ZeRO-3 中，参数被切分存储。当需要计算某一层时，所有 GPU 执行 All-Gather 临时重组出完整参数，计算完后立即释放。
*   **通信量**: $\Phi$。

### 2.4 All-to-All (全对全)
*   **定义**: 每个节点都有 N 块数据，分别发给 N 个不同的目标节点。相当于矩阵转置 (Transpose)。
*   **区别**:
    *   All-Gather: 广播自己的一份数据给所有人（复制）。
    *   All-to-All: 给每个人发的数据是**不一样**的（分发）。
*   **场景**: **MoE (Mixture of Experts)** / **EP**。
    *   Token Dispatch: Rank 0 上的 Token 可能属于 Expert 1 (在 Rank 1) 和 Expert 2 (在 Rank 2)。它需要把 Token A 发给 Rank 1，Token B 发给 Rank 2。
*   **通信量**: $\Phi$。

---

## 3. 通信量与成本分析 (Ring Algorithm)

假设数据量为 $\Phi$ (Bytes)，GPU 数量为 $N$。
基于环形算法 (Ring Algorithm)，各操作的通信量（每个 GPU 发送的数据量）如下：

| 操作 (Operation) | 发送数据量 (Send Volume) | 解释 | 典型应用 |
| :--- | :--- | :--- | :--- |
| **Broadcast** | $\Phi$ | 1 发 N 收 | 参数初始化 |
| **Reduce-Scatter** | $\frac{N-1}{N} \Phi \approx \Phi$ | 每个人负责归约 $1/N$ 的数据 | **ZeRO-1/2** (梯度归约) |
| **All-Gather** | $\frac{N-1}{N} \Phi \approx \Phi$ | 每个人收集其他人的 $N-1$ 份 | **ZeRO-3** (参数收集) |
| **All-Reduce** | $2 \frac{N-1}{N} \Phi \approx 2\Phi$ | = Reduce-Scatter + All-Gather | **DDP** (梯度同步) |
| **All-to-All** | $\frac{N-1}{N} \Phi \approx \Phi$ | 每个人发给其他人不同的数据 | **MoE / EP** (Token 路由) |

### 关键结论
1.  **ZeRO 的通信优势**:
    *   DDP 使用 **All-Reduce** ($2\Phi$)。
    *   ZeRO 将其拆分为 **Reduce-Scatter** ($\Phi$) 和 **All-Gather** ($\Phi$)。
    *   虽然总通信量 $1\Phi + 1\Phi = 2\Phi$ 看起来没变，但 ZeRO 允许我们将这两步操作**拆开**，分别放在反向传播（梯度产生时）和下一次前向传播（参数需要时），从而更好地与计算流水线重叠 (Overlap)。

2.  **带宽限制**:
    *   **All-to-All** (MoE) 通常是受限最严重的。因为它的通信模式是不规则的，且经常受限于**跨节点 (Inter-node)** 带宽，容易导致拥塞。

---

## 4. 总结：并行策略与通信操作的映射

| 并行策略 | 主要通信操作 | 传输的数据 | 发生时机 |
| :--- | :--- | :--- | :--- |
| **Data Parallel (DDP)** | **All-Reduce** | 梯度 (Gradients) | 反向传播结束时 |
| **ZeRO-1/2** | **Reduce-Scatter** | 梯度 (Gradients) | 反向传播期间 |
| **ZeRO-3** | **All-Gather** | 参数 (Parameters) | 前向/反向传播计算前 |
| **Tensor Parallel (TP)** | **All-Reduce** | 激活值 (Activations) | 前向/反向传播的每一层 |
| **Pipeline Parallel (PP)** | **P2P (Send/Recv)** | 边界激活值 | Stage 切换时 |
| **Expert Parallel (EP)** | **All-to-All** | Tokens / 梯度 | MoE 路由层 (Router) |
