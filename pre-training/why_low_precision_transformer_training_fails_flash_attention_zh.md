# Why Low-Precision Transformer Training Fails: An Analysis on Flash Attention 读书笔记

**日期:** 2026-03-11
**标签:** #预训练 #低精度训练 #BF16 #FlashAttention #数值稳定性
**来源:**
1. [Why Low-Precision Transformer Training Fails: An Analysis on Flash Attention](https://arxiv.org/abs/2510.04212)

---

## 1. 一句话总结

这篇论文解释了一个很具体但影响很大的失败案例：`BF16 + Flash Attention` 训练 GPT 类模型时，前向输出 `O` 的 BF16 舍入误差会通过 backward 中的 `delta = rowsum(dO o O)` 进入梯度；这些误差在某些 head 上不会相互抵消，而会沿着相似的低秩方向持续累积，最终推高权重谱范数并导致 loss explosion。

---

## 2. 论文试图回答什么问题？

社区已经观察到一个持续多年的现象：

- 用标准 attention 训练，模型稳定。
- 切到 Flash Attention，并在低精度尤其是 `BF16` 下训练，模型可能在若干千步后突然 loss 爆炸。
- 经验上把某些路径改回高精度可以稳定训练，但长期缺少一个机制级解释：到底是哪里错了，为什么错，误差又是如何一步步放大成训练崩溃的？

这篇论文的价值不只是“找到一个 patch”，而是把这条链条拆开：

- 问题不是泛泛的“低精度噪声更大”；
- 而是 Flash Attention 某个具体数值路径在 BF16 下产生了带偏置的误差；
- 这个偏置再通过 softmax backward 结构化地进入参数更新。

---

## 3. 读这篇论文前必须补齐的基础

### 3.1 FP32、FP16、BF16 的精度差异

对正规化浮点数，可以写成：

```text
x = (-1)^s * 2^(e-bias) * (1.f)
```

- `s` 是符号位
- `e` 是指数位
- `f` 是尾数位
- `1.f` 表示隐含最高位 1

三种常见格式如下：

| 格式 | sign | exponent | fraction | 有效精度位数 p | 特点 |
|---|---:|---:|---:|---:|---|
| FP32 | 1 | 8 | 23 | 24 | 范围大，精度高 |
| FP16 | 1 | 5 | 10 | 11 | 精度比 BF16 高，但范围小 |
| BF16 | 1 | 8 | 7 | 8 | 范围接近 FP32，但精度粗很多 |

其中：

- 指数位决定动态范围
- 尾数位决定精度

因此：

- `BF16` 和 `FP32` 指数位一样，所以动态范围接近；
- `BF16` 尾数位远少于 `FP32`，所以舍入更粗；
- `FP16` 尾数位比 `BF16` 多，但指数位少，因此更容易 underflow/overflow。

### 3.2 unit roundoff：BF16 到底有多粗

在数值分析里，单次浮点运算通常写成：

```text
fl(z) = z * (1 + delta),   |delta| <= u
```

这里 `u` 是 unit roundoff。

- `FP32`: `u = 2^-24 ~= 5.96e-8`
- `FP16`: `u = 2^-11 ~= 4.88e-4`
- `BF16`: `u = 2^-8  ~= 3.91e-3`

这意味着在 `1` 附近，BF16 的可表示格点很稀。更具体地说，在区间 `[1, 2)` 内：

- `FP32` 间隔约为 `2^-23`
- `FP16` 间隔约为 `2^-10`
- `BF16` 间隔约为 `2^-7 = 0.0078125`

所以 BF16 在 `1` 附近只能表示：

```text
1.0000000
1.0078125
1.0156250
...
```

这也是为什么 BF16 的问题通常不是“装不下”，而是“装得下但装不细”。

### 3.3 mixed precision 训练到底混了什么

现代训练通常不是“所有东西都用 BF16”，而是：

- 权重和激活常用 `BF16` 存储
- matmul 的输入可能是 `BF16`
- matmul 累加器常用 `FP32`
- optimizer state 常保留 `FP32`
- master weights 常保留 `FP32`

所以分析低精度训练时，一定要区分：

- input precision
- accumulation precision
- output precision

很多训练失败不是因为“输入是 BF16”，而是因为某个关键累加或中间输出最终被 cast 到 BF16，形成了带偏置的数值误差。

### 3.4 为什么加法/累加比直觉中更危险

点积或矩阵乘并不是一个乘法，而是很多乘加：

```text
s = sum_i a_i b_i
```

误差来自三层：

- `a_i` 被低精度量化
- `b_i` 被低精度量化
- partial sums 在累加中不断舍入

如果长度为 `n` 的和式完全在低精度中顺序累加，误差常用：

```text
gamma_n = n*u / (1 - n*u)
```

做粗略界定。对于 BF16，`u ~= 0.0039`，当 `n` 很大时，累加误差会非常差。所以工程实现中常见策略是：

- 输入用低精度
- 累加尽量用高精度

Flash Attention 恰恰有很多“长和式 + 在线累加”的数值路径，这也是它容易出现稳定性问题的背景之一。

---

## 4. Attention 与 Flash Attention 的最小必要公式

### 4.1 标准 attention 前向

设：

```text
Q = X W_Q
K = X W_K
V = X W_V
S = alpha * Q K^T,   alpha = 1 / sqrt(d)
P = softmax(S)
O = P V
```

其中：

- `X`: `N x d_model`
- `Q, K, V`: `N x d_head`
- `S`: `N x N`
- `P`: `N x N`
- `O`: `N x d_head`

数值上最敏感的是：

- `softmax(S)`
- `O = P V`

### 4.2 safe softmax

softmax 实现时一定会写成：

```text
m_i = max_j S[i,j]
P_bar[i,j] = exp(S[i,j] - m_i)
P[i,j] = P_bar[i,j] / sum_k P_bar[i,k]
```

这里：

- `P_bar` 是未归一化权重
- `P` 是真正参与加权平均的概率分布

如果某个位置达到行最大值，则：

```text
S[i,j] = m_i  =>  P_bar[i,j] = exp(0) = 1
```

如果一行有多个相同最大值，就会出现多个 `P_bar = 1`。

### 4.3 Flash Attention 的核心数值路径

Flash Attention 不显式存完整 `N x N` attention matrix，而是维护在线统计量，逐块更新：

```text
m = running max
l = running exp-sum
o = running weighted sum
```

实质上仍然是在计算：

```text
P_bar = exp(S - m)
O_bar = P_bar V
O = O_bar / rowsum(P_bar)
```

它的优势是减少 HBM 访问，但代价是数值路径更依赖“有限精度在线累加”的行为。

### 4.4 为什么标准 attention 会占用很多显存

标准 attention 的一个直接实现流程是：

1. 先算完整的 `S = QK^T`，shape 是 `N x N`
2. 对 `S` 每一行做 softmax，得到完整的 `P`，shape 仍是 `N x N`
3. 再算 `O = PV`

如果序列长度 `N` 很大，问题在于：

- `S` 必须完整写入 HBM
- `P` 也必须完整写入 HBM
- backward 还要再次读取这些中间量

所以瓶颈不只是 FLOPs，更是：

- 大矩阵的物化
- HBM 读写
- 中间结果的带宽成本

Flash Attention 的核心思想不是“换一个 attention 数学公式”，而是：

- 不把完整的 `S` 和 `P` 落到 HBM 上
- 改成按 block 处理
- 在 SRAM / shared memory 中做尽可能多的局部计算和归约

### 4.4.1 标准 attention 与 Flash Attention 的流程对照

| 维度 | 标准 attention | Flash Attention |
|---|---|---|
| score 计算 | 一次性算完整 `S = QK^T` | 按 block 算局部 `S_ij = Q_i K_j^T` |
| softmax | 对完整 `S` 每行做 softmax | 用在线 `m/l` 统计量跨 block 恢复整行 softmax |
| 中间结果存储 | 通常显式物化 `S`、`P` | 不显式物化完整 `S`、`P` |
| 输出计算 | 直接做 `O = PV` | 在线维护 `o_i`，最后做 `O_i = o_i / l_i` |
| HBM 访问 | 很高，尤其是 `N x N` 中间矩阵 | 显著更低，重点依赖 on-chip memory |
| backward | 直接读取保存的 `P` 或相关中间量 | 重算局部 `S_ij` 和 `P_ij`，分块累积梯度 |
| 数值风险点 | softmax 与 `PV` | 在线重标定、`P_bar V` 累加、重算 backward |
| 论文关心的热点 | 一般讨论不细分实现 | `o_i_new = alpha_i * o_i + P_bar_ij V_j` 与 `delta = rowsum(dO * O)` |

### 4.5 Flash Attention forward：按块处理的完整流程

为了方便描述，设：

- `Q` 被分成 query blocks：`Q_1, Q_2, ..., Q_r`
- `K, V` 被分成 key/value blocks：`K_1, K_2, ..., K_c` 与 `V_1, V_2, ..., V_c`
- 每个 `Q_i` shape 大致是 `B_r x d`
- 每个 `K_j, V_j` shape 大致是 `B_c x d`

对某个固定的 query block `Q_i`，Flash Attention forward 可以理解成以下步骤。

#### Step 1：初始化该 query block 的在线状态

对 `Q_i` 中每一行 query，维护三个运行中的量：

```text
m_i = -inf      # 到目前为止见过的最大 score
l_i = 0         # 到目前为止的 exp-sum
o_i = 0         # 到目前为止的未归一化输出和
```

shape 上可以理解为：

- `m_i`: `B_r`
- `l_i`: `B_r`
- `o_i`: `B_r x d`

#### Step 2：读入一个 key/value block

对于每个 `j = 1 ... c`：

```text
S_ij = Q_i K_j^T
```

它的 shape 是：

```text
B_r x B_c
```

这表示：

- `Q_i` 中这一小块 query
- 和 `K_j` 中这一小块 key
- 的局部 attention scores

#### Step 3：更新该 block 的局部最大值

先求当前 block 内每一行的局部最大值：

```text
m_ij_local = rowmax(S_ij)
```

然后和之前保存的运行最大值合并：

```text
m_i_new = max(m_i, m_ij_local)
```

这个 `m_i_new` 很关键，因为 softmax 需要对“到目前为止见过的所有 key”统一做稳定化。

#### Step 4：在新的基准下重标定旧状态，并计算当前 block 的贡献

当前 block 在新基准 `m_i_new` 下的未归一化权重是：

```text
P_bar_ij = exp(S_ij - m_i_new)
```

同时，旧状态 `l_i, o_i` 原来是基于旧最大值 `m_i` 定义的，所以要重标定到新基准：

```text
alpha_i = exp(m_i - m_i_new)
```

于是更新规则为：

```text
l_i_new = alpha_i * l_i + rowsum(P_bar_ij)
o_i_new = alpha_i * o_i + P_bar_ij V_j
```

这里：

- `rowsum(P_bar_ij)` 的 shape 是 `B_r`
- `P_bar_ij V_j` 的 shape 是 `B_r x d`

这一步是 Flash Attention forward 的核心。

它做的事情其实非常朴素：

- `l_i_new` 累加所有 block 的未归一化 softmax 分母
- `o_i_new` 累加所有 block 的未归一化加权和
- `alpha_i` 保证“旧 block 的贡献”和“新 block 的贡献”被放到同一个 softmax 基准下

#### Step 5：覆盖在线状态并继续下一个 block

```text
m_i = m_i_new
l_i = l_i_new
o_i = o_i_new
```

对所有 `K_j, V_j` blocks 重复上述过程。

#### Step 6：得到最终输出

当 `Q_i` 对所有 `K_j, V_j` blocks 都扫描完之后：

```text
O_i = o_i / l_i
```

这里的除法按行 broadcast。

因此：

- `o_i` 是该 query block 的未归一化输出
- `l_i` 是该 query block 的未归一化分母
- 二者相除后得到和标准 softmax 完全等价的输出 `O_i`

### 4.6 一个 forward 视角下最重要的直觉

如果你只记一件事，那就是：

- 标准 attention 是“先把整行 softmax 全算出来，再乘 `V`”
- Flash Attention 是“边扫描 `K/V` block，边在线维护 softmax 的分母和加权和”

也就是说，Flash Attention 并没有改变：

```text
O_i = sum_j softmax(S_i)[j] * V_j
```

它只是把“整行一次性求和”改写成了“多次局部求和 + 在线重标定”。

而论文关注的数值问题正是在这里出现的：

- `o_i_new = alpha_i * o_i + P_bar_ij V_j`

这一步既包含：

- 指数
- 矩阵乘
- 累加
- 在线重标定

所以它是非常敏感的数值热点。

### 4.6.1 一个 block-wise forward toy example

下面给一个最小的 block-wise 例子，专门展示 `m / l / o` 是怎么更新的。

设只有 1 个 query 行，但 key/value 被分成两个 blocks。为了简化，不从 `Q, K` 真正去乘，而是直接给出这一行 query 对两个 blocks 的 score：

```text
block 1 scores: [2, 1]
block 2 scores: [0, 2]
```

对应的 value 为：

```text
V_1 = [ [10],
        [ 1] ]

V_2 = [ [4],
        [8] ]
```

这里我们只看 1 维输出，所以：

- `m` 是标量
- `l` 是标量
- `o` 是标量

#### 先看标准 attention 的答案

整行 score 是：

```text
[2, 1, 0, 2]
```

safe softmax 用全行最大值 `m = 2`：

```text
P_bar = [exp(0), exp(-1), exp(-2), exp(0)]
      = [1, e^-1, e^-2, 1]
```

分母为：

```text
l = 1 + e^-1 + e^-2 + 1 = 2 + e^-1 + e^-2
```

未归一化输出为：

```text
o = 1*10 + e^-1*1 + e^-2*4 + 1*8
  = 18 + e^-1 + 4e^-2
```

最终：

```text
O = o / l
```

Flash Attention 必须得到完全相同的结果，只是计算过程不同。

#### Step A：初始化

开始扫描 block 之前：

```text
m = -inf
l = 0
o = 0
```

#### Step B：处理 block 1

block 1 的局部 scores 是：

```text
S_1 = [2, 1]
```

局部最大值：

```text
m_local = 2
```

更新后的运行最大值：

```text
m_new = max(-inf, 2) = 2
```

由于旧的 `m = -inf`，所以：

```text
alpha = exp(m - m_new) = exp(-inf) = 0
```

在新基准下的未归一化权重：

```text
P_bar_1 = [exp(2-2), exp(1-2)] = [1, e^-1]
```

因此：

```text
l_new = alpha * l + rowsum(P_bar_1)
      = 0 * 0 + (1 + e^-1)
      = 1 + e^-1
```

```text
o_new = alpha * o + P_bar_1 V_1
      = 0 * 0 + [1, e^-1] · [10, 1]
      = 10 + e^-1
```

所以处理完 block 1 后：

```text
m = 2
l = 1 + e^-1
o = 10 + e^-1
```

#### Step C：处理 block 2

block 2 的局部 scores 是：

```text
S_2 = [0, 2]
```

局部最大值：

```text
m_local = 2
```

更新后的运行最大值仍然是：

```text
m_new = max(2, 2) = 2
```

所以这次：

```text
alpha = exp(m - m_new) = exp(2-2) = 1
```

当前 block 的未归一化权重：

```text
P_bar_2 = [exp(0-2), exp(2-2)] = [e^-2, 1]
```

更新 `l`：

```text
l_new = alpha * l + rowsum(P_bar_2)
      = (1 + e^-1) + (e^-2 + 1)
      = 2 + e^-1 + e^-2
```

更新 `o`：

```text
o_new = alpha * o + P_bar_2 V_2
      = (10 + e^-1) + [e^-2, 1] · [4, 8]
      = 10 + e^-1 + 4e^-2 + 8
      = 18 + e^-1 + 4e^-2
```

所以处理完 block 2 后：

```text
m = 2
l = 2 + e^-1 + e^-2
o = 18 + e^-1 + 4e^-2
```

#### Step D：最终归一化

```text
O = o / l = (18 + e^-1 + 4e^-2) / (2 + e^-1 + e^-2)
```

这和标准 attention 直接算出来的结果完全一样。

#### 这个例子里要特别注意什么

这个 toy example 显示了 Flash Attention 的两个本质：

1. 每个 block 只看到局部 scores，但 `m/l/o` 让它最终等价于全局 softmax。
2. 数值核心不在“是不是分块”，而在每个 block 都会执行：

```text
o_new = alpha * o + P_bar V
```

如果把这里放到 BF16 下，`P_bar V` 的乘加和 `o_new` 的在线累加就可能引入论文讨论的误差。

这个例子里还出现了：

```text
P_bar_1 = [1, e^-1]
P_bar_2 = [e^-2, 1]
```

也就是说，在两个 block 中都出现了精确等于 `1` 的未归一化权重。论文的核心担忧正是：在真实训练中，这些 `1` 会改变 `P_bar V` 的低精度累加分布，并在一些敏感 head 上形成有偏舍入误差。

### 4.7 Flash Attention backward：它要重新做什么

forward 结束后，Flash Attention 通常不会把完整 `P` 保存下来，因为那样又会回到 `N x N` 存储成本。

所以 backward 的策略是：

- 利用 forward 保存下来的少量统计量，比如 `O` 和 `LSE`/`l,m` 相关信息
- 再次按块重算局部 score 和局部 softmax 权重
- 在重算过程中累积 `dQ, dK, dV`

这就是论文里为什么反复提到：

- backward 并不是直接从完整 `P` 读梯度
- 而是通过重新构造 softmax 所需的局部量来算

### 4.8 Flash Attention backward 的逐步流程

设上游梯度为 `dO`，对于某个 query block `Q_i` 与 key/value block `K_j, V_j`，可以按下面理解。

#### Step 1：先准备 `delta`

对整个 query block，先计算：

```text
delta_i = rowsum(dO_i * O_i)
```

这是每个 query 行一个标量，shape 是 `B_r`。

它等价于 softmax backward 中的：

```text
rowsum(P_i * dP_i)
```

Flash Attention 喜欢用这个形式，因为：

- `O_i` 已经在 forward 得到了
- 不需要显式物化整行 `P_i`

#### Step 2：重算当前 block 的局部 score

```text
S_ij = Q_i K_j^T
```

然后利用 forward 的最大值/归一化信息恢复这一块的 softmax 权重：

```text
P_ij = softmax_block_recomputed_from_saved_stats(S_ij)
```

更具体地说，本质上还是：

```text
P_ij = exp(S_ij - m_i) / l_i
```

只是 `m_i, l_i` 来自 forward 保存的在线统计量。

#### Step 3：先算 `dV`

对于这一块：

```text
dV_j += P_ij^T dO_i
```

这和标准 attention backward 完全一致，只是改成分块累加。

#### Step 4：算 `dP`

```text
dP_ij = dO_i V_j^T
```

这表示：

- 当前 query block 的输出梯度
- 对当前 key/value block 的注意力权重的敏感度

#### Step 5：结合 `delta` 得到 `dS`

这一步就是论文最关键的地方：

```text
dS_ij = P_ij * (dP_ij - delta_i)
```

这里 `delta_i` 会按行 broadcast 到这一整个 block。

注意这个公式的重要性：

- 只要 `delta_i` 有偏差
- 那么这个 block 内整行 `dS_ij` 都会被系统性地改掉
- 不只是某一个元素变错

#### Step 6：累加 `dQ` 和 `dK`

```text
dQ_i += alpha * dS_ij K_j
dK_j += alpha * dS_ij^T Q_i
```

对所有 `i, j` blocks 重复，最后得到完整的：

- `dQ`
- `dK`
- `dV`

### 4.9 forward/backward 中论文真正盯住的是哪一步

如果把论文的问题压缩成一句话，就是：

- forward 中 `O` 的数值误差，经过 backward 中的 `delta = rowsum(dO * O)`，会系统性地污染 `dS`

更细一点，就是这两步：

```text
forward:  o_i_new = alpha_i * o_i + P_bar_ij V_j
backward: delta_i = rowsum(dO_i * O_i)
```

论文的核心发现是：

- 失败源头不是 tiling 本身
- 而是 `P_bar V` 这条 forward 累加路径在 BF16 下会形成有偏误差
- 这个误差通过 `delta` 传进 backward，最终改变参数更新

### 4.10 把操作流程和论文结论对齐

现在可以把完整流程和论文中的结论一一对齐：

1. forward 扫描 `K/V` blocks，反复执行 `o_i_new = alpha_i * o_i + P_bar_ij V_j`
2. 若某些行出现 repeated max，则一些 `P_bar_ij` 元素会精确等于 `1`
3. 在 BF16 下，这会改变 `P_bar_ij V_j` 以及后续 `o_i` 累加的舍入行为
4. 最终得到带偏置误差的 `O_i`
5. backward 开始时，用 `delta_i = rowsum(dO_i * O_i)` 计算 softmax backward 所需的行标量
6. 若 `O_i` 已经带偏差，则 `delta_i` 也带偏差
7. `dS_ij = P_ij * (dP_ij - delta_i)` 使得整行梯度一起被偏移
8. 这些偏移最终传到 `dQ`、`dK`、`dW_Q` 等参数梯度中

从“操作流程”视角看，这篇论文其实是在做一次非常细的 fault localization：

- 不是 attention 的概念错了
- 不是 softmax 的公式错了
- 不是 tiling 这个工程技巧天然有问题
- 而是某条具体的 fused low-precision 数值路径，在有限精度下表现出系统性偏差

---

## 5. 什么是 `delta = rowsum(dO o O)`

这是这篇论文最关键的中间量之一。

### 5.1 attention backward 的标准公式

设上游梯度为 `dO`，则：

```text
dV = P^T dO
dP = dO V^T
dS = P * (dP - rowsum(P * dP))
dQ = alpha * dS K
dK = alpha * dS^T Q
```

其中 `rowsum(P * dP)` 是 softmax backward 中每一行都需要的一个标量。

### 5.2 `delta` 的定义

论文里把它记成：

```text
delta = rowsum(dO * O)
```

这里：

- `*` 表示逐元素乘
- `rowsum` 表示按行求和
- `delta` 的 shape 是 `N`

更具体地说，第 `i` 行的 `delta_i` 是：

```text
delta_i = sum_t dO[i,t] * O[i,t] = <dO_i, O_i>
```

也就是：

- 第 `i` 个 token 的输出向量 `O_i`
- 和它对应的上游梯度 `dO_i`
- 做一个 dot product

### 5.3 为什么它等于 `rowsum(P * dP)`

因为：

```text
O_i = P_i V
dP_i = dO_i V^T
```

于是：

```text
sum_j P_i[j] * dP_i[j]
= sum_j P_i[j] * <dO_i, V_j>
= <dO_i, sum_j P_i[j] V_j>
= <dO_i, O_i>
```

所以：

```text
rowsum(P * dP) = rowsum(dO * O) = delta
```

这不是近似，而是数学上完全等价。

### 5.4 `delta` 在 backward 里起什么作用

它直接进入 softmax backward：

```text
dS = P * (dP - delta)
```

注意这里的 `delta` 会按 broadcasting 方式，从该行 `dP` 的每个元素里都减一次。它的作用是：

- 让 softmax 梯度满足概率约束
- 把梯度投影到“每行和为 0”的方向上

因此 `delta` 一旦有误差，整行 `dS` 都会被系统性地偏移，而不是只影响一个局部元素。

### 5.5 一个可以手算的 toy example

下面给一个极小的 2-token、2 维 value 的例子，直接把 `P_bar`、`P`、`O`、`dP`、`delta` 和 `dS` 都算出来。

设 score matrix 为：

```text
S = [ [2, 2],
      [0, ln2] ]
```

value matrix 为：

```text
V = [ [2, -1],
      [4,  3] ]
```

上游梯度为：

```text
dO = [ [1, -2],
       [3,  1] ]
```

#### 第一步：计算 `P_bar` 和 `P`

对第 1 行，最大值 `m_1 = 2`，所以：

```text
P_bar[1,:] = [exp(2-2), exp(2-2)] = [1, 1]
P[1,:]     = [1/2, 1/2]
```

这里正好出现了论文关心的 repeated max，因此这一行的未归一化权重中有两个精确的 `1`。

对第 2 行，最大值 `m_2 = ln2`，所以：

```text
P_bar[2,:] = [exp(0-ln2), exp(ln2-ln2)] = [1/2, 1]
P[2,:]     = [1/3, 2/3]
```

因此：

```text
P_bar = [ [1,   1],
          [1/2, 1] ]

P = [ [1/2, 1/2],
      [1/3, 2/3] ]
```

#### 第二步：计算前向输出 `O = P V`

第 1 行：

```text
O[1,:] = (1/2)[2, -1] + (1/2)[4, 3]
       = [3, 1]
```

第 2 行：

```text
O[2,:] = (1/3)[2, -1] + (2/3)[4, 3]
       = [10/3, 5/3]
```

所以：

```text
O = [ [3,    1],
      [10/3, 5/3] ]
```

#### 第三步：按定义计算 `delta = rowsum(dO * O)`

第 1 行：

```text
delta_1 = [1, -2] · [3, 1]
        = 1*3 + (-2)*1
        = 1
```

第 2 行：

```text
delta_2 = [3, 1] · [10/3, 5/3]
        = 3*(10/3) + 1*(5/3)
        = 35/3
```

因此：

```text
delta = [1, 35/3]
```

这一步清楚说明：`delta_i` 就是第 `i` 行 `dO_i` 和 `O_i` 的 dot product。

#### 第四步：验证 `delta = rowsum(P * dP)`

先算：

```text
dP = dO V^T
```

由于：

```text
V^T = [ [ 2, 4],
        [-1, 3] ]
```

所以：

```text
dP[1,:] = [1, -2] V^T = [4, -2]
dP[2,:] = [3,  1] V^T = [5, 15]
```

即：

```text
dP = [ [4, -2],
       [5, 15] ]
```

现在按 `rowsum(P * dP)` 来算。

第 1 行：

```text
(1/2)*4 + (1/2)*(-2) = 1
```

第 2 行：

```text
(1/3)*5 + (2/3)*15 = 5/3 + 10 = 35/3
```

因此：

```text
rowsum(P * dP) = [1, 35/3] = delta
```

和前面通过 `rowsum(dO * O)` 得到的结果完全一致。

#### 第五步：看看 `delta` 如何进入 `dS`

softmax backward 为：

```text
dS = P * (dP - delta)
```

这里 `delta` 会按行 broadcast。

第 1 行：

```text
dS[1,:] = [1/2, 1/2] * ([4, -2] - [1, 1])
        = [1/2, 1/2] * [3, -3]
        = [3/2, -3/2]
```

第 2 行：

```text
dS[2,:] = [1/3, 2/3] * ([5, 15] - [35/3, 35/3])
        = [1/3, 2/3] * [-20/3, 10/3]
        = [-20/9, 20/9]
```

所以：

```text
dS = [ [ 3/2,  -3/2],
       [-20/9, 20/9] ]
```

这里可以看到每一行都满足：

```text
sum_j dS[i,j] = 0
```

这正是 `delta` 的作用之一：它保证 softmax backward 的每一行梯度满足概率约束。

#### 这个 toy example 和论文的关系

这个例子里最值得注意的是第 1 行：

```text
P_bar[1,:] = [1, 1]
```

也就是说，`O_bar[1,:]` 的对应部分会包含两个“`1 * V[j,:]` 直接进入累加器”的项。论文的核心观点是：在真实大模型训练中，如果这类模式反复出现在某些敏感 head 上，`O_bar = P_bar V` 的 BF16 累加可能出现带偏置的舍入误差；这个误差再通过上面手算出的 `delta = rowsum(dO * O)` 路径进入 backward，最终污染梯度更新。

---

## 6. 为什么前向 `O` 的误差会直接污染 `delta`

假设低精度前向输出是：

```text
O_lp = O_hp + E_O
```

那么 backward 中的 `delta` 变成：

```text
delta_lp = rowsum(dO * O_lp)
         = rowsum(dO * O_hp) + rowsum(dO * E_O)
         = delta_hp + E_delta
```

其中：

```text
E_delta = rowsum(dO * E_O)
```

所以：

- 前向 `O` 的误差不会停留在前向；
- 它会通过 `delta` 直接进入 backward；
- `delta` 又会进入 `dS`，从而影响 `dQ / dK / dV`；
- 最终会进入参数梯度。

这就是论文为什么能通过“把 `O` 改为高精度计算”来稳定训练：因为它切断了 `O -> delta -> gradient` 这条误差传递链。

---

## 7. 为什么 `P_bar = 1` 会触发坏的 BF16 rounding pattern

这是论文里最容易误解的一点。关键并不是“数字 1 神秘”，而是它改变了 `O_bar = P_bar V` 的低精度累加行为。

### 7.1 先看 `O_bar` 的单个元素

对固定行 `i` 和输出维度 `k`：

```text
O_bar[i,k] = sum_j P_bar[i,j] * V[j,k]
```

如果某些位置有：

```text
P_bar[i,j] = 1
```

那么对应项就是：

```text
1 * V[j,k] = V[j,k]
```

也就是说，这些 `V[j,k]` 会以“原始幅度”直接进入累加器。

而如果某些权重是：

```text
0.25, 0.03, 0.004
```

它们对应的贡献会先被缩小，再进入累加链。两种情况下，partial sums 的分布和舍入边界触发方式都不一样。

### 7.2 为什么这会让误差带偏置

如果在某些输出维度上，参与 repeated max 的那些 `V[j,k]` 大多同号，例如大多为负，那么 `P_bar = 1` 会让：

```text
... + V[j1,k] + V[j2,k] + ...
```

不断以原幅度进入 BF16 累加器。

此时 BF16 加法每一步都要做舍入：

```text
fl(a + b)
```

如果：

- 输入分布很特殊；
- 某些维度在很多 token / step 上重复出现相似的符号模式；
- 累加器的值频繁落在类似的 BF16 格点附近；

那么舍入方向就不一定是“正负均衡”的，而可能长期偏向一侧。论文观测到的是：在某些特征维上，`O_lp - O_hp` 持续偏负。

这就是所谓的 **biased rounding error**：

- 不是单次误差大；
- 而是很多次误差长期偏一个方向。

### 7.3 为什么“让所有 `P_bar < 1`”会有帮助

论文提出的最小修改是：

- 当一行出现 repeated max 时，不让最大项对应的 `P_bar` 精确等于 `1`；
- 而是调整 shift，让所有 `P_bar` 都严格小于 `1`。

这样做的效果不是改变 softmax 的数学定义，而是改变有限精度下：

- `P_bar V` 的数值分布
- partial sums 的落点
- BF16 rounding pattern

于是原来容易出现的系统性偏差被显著减弱，训练也随之稳定。

---

## 8. 论文的核心因果链条

论文给出的机制链条可以整理为：

1. 某些 layer/head 中出现 repeated row maxima；
2. 于是未归一化权重 `P_bar` 中出现若干个精确等于 `1` 的项；
3. `O_bar = P_bar V` 在 BF16 下出现带偏置的舍入误差；
4. 这个误差进入前向输出 `O`；
5. backward 中 `delta = rowsum(dO * O)` 被污染；
6. `delta` 的误差进入 `dS`，再进入 `dQ` 与 `W_Q` 的梯度；
7. 某些 token / step 的误差更新具有相似低秩结构，且系数长期偏正；
8. 误差无法相互抵消，而是持续累积；
9. 某些 head 的权重谱范数和激活异常增大；
10. 最终触发 loss explosion。

---

## 9. 按论文 Section 3-4 顺一遍关键公式

前面我们已经把 forward / backward 的操作流程拆开了。这里再按论文机制分析的顺序，把最关键的公式链条压成一条连续推导。

### 9.1 从前向输出误差开始

把高精度参考输出记为 `O`，低精度 Flash Attention 的实际输出记为：

```text
O_lp = O + E_O
```

其中 `E_O` 是 forward 在 `P_bar V` 在线累加路径上产生的输出误差。

论文的重点不是泛泛地说“`O` 有噪声”，而是说：

- 这个 `E_O` 不是完全无结构白噪声
- 在 repeated max 和 BF16 rounding pattern 的共同作用下，它会在某些 head / feature 上表现出稳定偏向

### 9.2 `delta` 如何直接吃进这个误差

backward 里需要：

```text
delta = rowsum(dO * O)
```

如果用的是低精度前向输出 `O_lp`，那么实际上算到的是：

```text
delta_lp = rowsum(dO * O_lp)
         = rowsum(dO * (O + E_O))
         = rowsum(dO * O) + rowsum(dO * E_O)
         = delta + E_delta
```

所以：

```text
E_delta = rowsum(dO * E_O)
```

这一步非常关键，因为它说明：

- `delta` 的误差不是凭空来的
- 它就是前向输出误差 `E_O` 在上游梯度 `dO` 方向上的行内投影

对第 `i` 行来说：

```text
E_delta[i] = <dO_i, E_O_i>
```

如果某一行里 `dO_i` 和 `E_O_i` 在若干维度上经常同号，那么 `E_delta[i]` 就会长期偏正；如果经常反号，就会长期偏负。论文真正关心的是“长期偏一侧”，而不是“偶尔偏一点”。

### 9.3 `delta` 的误差如何把整行 `dS` 一起带偏

softmax backward 是：

```text
dS = P * (dP - delta)
```

把低精度 `delta_lp = delta + E_delta` 代进去：

```text
dS_lp = P * (dP - delta - E_delta)
      = dS - P * E_delta
```

因此梯度扰动满足：

```text
E_dS = dS_lp - dS = - P * E_delta
```

按行看更清楚。对第 `i` 行：

```text
E_dS[i, :] = - E_delta[i] * P[i, :]
```

这说明两件事：

1. `delta` 是一个行标量，但会把这一整行的 `dS` 都一起改掉。
2. 这一行的误差方向被 `P[i, :]` 固定住了，所以它不是随机散开的，而是高度结构化的。

这也是论文为什么强调“biased low-rank updates”：误差不是在矩阵里胡乱抖动，而是在重复地沿着某些 attention 行分布方向注入。

### 9.4 为什么这会进一步传到 `dQ`、`dK` 和参数梯度

有了 `dS` 之后：

```text
dQ = alpha * dS K
dK = alpha * dS^T Q
```

所以若只看 `delta` 误差贡献的那一部分：

```text
E_dQ = alpha * E_dS K = - alpha * (P * E_delta) K
E_dK = alpha * E_dS^T Q
```

对单行 `i`：

```text
E_dQ_i = - alpha * E_delta[i] * (P_i K)
```

这说明：

- 每一行 query 的梯度误差，近似是一个标量 `E_delta[i]`
- 乘上一个由当前 attention 模式决定的方向 `(P_i K)`

再往参数上推，以 `W_Q` 为例：

```text
dW_Q = X^T dQ
```

因此误差项是：

```text
E_dW_Q = X^T E_dQ
```

如果许多 token 的 `P_i` 模式相似，而 `E_delta[i]` 又长期同号，那么这些外积型更新就不会互相抵消，而会不断叠加到相近的方向上。

### 9.5 为什么论文会观察到“低秩 + 谱范数增长”

把训练中的误差更新单独抽出来，可以粗略写成：

```text
W_{t+1} = W_t - eta * (G_t + E_t)
```

其中：

- `G_t` 是正常梯度
- `E_t` 是由 `O -> delta -> dS -> dQ` 这条链传来的误差更新

如果在一些 step 上，`E_t` 总能近似写成：

```text
E_t ~= c_t * u v^T
```

而且：

- `u, v` 的方向变化不大
- `c_t` 长期同号

那么累计误差：

```text
sum_t eta * E_t
```

就会沿着相似的低秩方向越来越大。对谱范数来说，这比“零均值噪声”危险得多，因为零均值噪声倾向于互相抵消，而同向低秩更新会直接推高主奇异值。

这就是论文从 kernel 数值误差一路连到“权重谱范数增长”和“loss explosion”的桥。

### 9.6 用一句话概括 Section 3-4 的逻辑

如果把 Section 3-4 压到最短，可以记成：

```text
BF16 rounding in P_bar V
-> biased E_O
-> biased E_delta = rowsum(dO * E_O)
-> structured E_dS = - P * E_delta
-> low-rank-aligned gradient updates
-> spectral norm growth
-> training instability
```

这条链里的每一环都不算神秘，但它们串起来之后，就解释了为什么一个看似很小的 forward 舍入偏差，最后能变成训练级别的灾难。

---

## 10. 一个更细的 `delta` 污染数值例子

前面的 toy example 已经展示了如何从 `P_bar`、`P`、`O`、`dP` 算出精确的 `delta`。这里再往前走一步：直接手工注入一个很小的前向输出误差，看它如何通过 `delta` 把整行 `dS` 一起带偏。

### 10.1 从前面的第 1 行结果开始

我们沿用前面第 5 节 toy example 的第 1 行：

```text
P[1,:]  = [1/2, 1/2]
dP[1,:] = [4, -2]
dO[1,:] = [1, -2]
O[1,:]  = [3, 1]
delta_1 = <dO_1, O_1> = 1
```

因此高精度下：

```text
dS[1,:] = P[1,:] * (dP[1,:] - delta_1)
        = [1/2, 1/2] * ([4, -2] - [1, 1])
        = [3/2, -3/2]
```

这一行的和为：

```text
3/2 + (-3/2) = 0
```

这正是精确 softmax backward 应有的性质。

### 10.2 现在给前向输出加一个小误差

假设 Flash Attention 的 BF16 forward 在这一行输出上产生了一个误差：

```text
E_O[1,:] = [-1/4, 0]
```

也就是说低精度输出变成：

```text
O_lp[1,:] = O[1,:] + E_O[1,:]
          = [3, 1] + [-1/4, 0]
          = [11/4, 1]
```

这里我们故意选了一个很小、很简单的误差，只是为了把传播路径算清楚。

### 10.3 这个误差如何进入 `delta`

低精度 `delta` 为：

```text
delta_lp,1 = <dO[1,:], O_lp[1,:]>
           = [1, -2] · [11/4, 1]
           = 11/4 - 2
           = 3/4
```

所以：

```text
E_delta,1 = delta_lp,1 - delta_1 = 3/4 - 1 = -1/4
```

和公式完全一致：

```text
E_delta,1 = <dO[1,:], E_O[1,:]>
          = [1, -2] · [-1/4, 0]
          = -1/4
```

这一步很值得记住：

- 前向只是在 `O` 的一个维度上错了 `-1/4`
- backward 里的行标量 `delta` 就立刻跟着错了 `-1/4`

### 10.4 被污染的 `delta` 如何改变整行 `dS`

现在用错误的 `delta_lp,1 = 3/4` 去算：

```text
dS_lp[1,:] = P[1,:] * (dP[1,:] - delta_lp,1)
           = [1/2, 1/2] * ([4, -2] - [3/4, 3/4])
           = [1/2, 1/2] * [13/4, -11/4]
           = [13/8, -11/8]
```

也就是：

```text
dS_lp[1,:] = [1.625, -1.375]
```

和高精度结果相比：

```text
dS[1,:] = [1.5, -1.5]
```

误差为：

```text
E_dS[1,:] = dS_lp[1,:] - dS[1,:]
          = [1/8, 1/8]
```

这正好等于：

```text
- P[1,:] * E_delta,1
= - [1/2, 1/2] * (-1/4)
= [1/8, 1/8]
```

也就是说：

- `delta` 只是错了一个标量 `-1/4`
- 但这一整行 `dS` 的两个元素都一起被抬高了 `1/8`

### 10.5 一个很重要但容易忽略的现象：行和被破坏了

现在这一行 `dS_lp` 的和变成：

```text
13/8 + (-11/8) = 2/8 = 1/4
```

不再是 `0`。

为什么？因为精确情况下：

```text
delta_1 = rowsum(P[1,:] * dP[1,:])
```

它正好保证 softmax backward 的每行和为 `0`。但如果我们把 `delta_1` 错算成 `3/4`，那么：

```text
sum_j dS_lp[1,j]
= rowsum(P[1,:] * dP[1,:]) - delta_lp,1
= 1 - 3/4
= 1/4
```

所以错误的 `delta` 不只是“让数值有点偏”，而是直接破坏了 softmax backward 本来应满足的结构约束。

### 10.6 再往下一步：它会怎样影响 `dQ`

设这一行对应的两个 key 向量是：

```text
K = [ [1, 2],
      [3, 4] ]
```

并暂时取 `alpha = 1`。那么高精度时：

```text
dQ_1 = dS[1,:] K
     = [3/2, -3/2] [ [1, 2],
                     [3, 4] ]
     = [-3, -3]
```

低精度时：

```text
dQ_lp,1 = dS_lp[1,:] K
        = [13/8, -11/8] [ [1, 2],
                          [3, 4] ]
        = [-5/2, -9/4]
```

因此：

```text
E_dQ,1 = dQ_lp,1 - dQ_1 = [1/2, 3/4]
```

同样可以从结构公式直接看出来：

```text
E_dQ,1 = E_dS[1,:] K
       = [1/8, 1/8] K
       = [1/2, 3/4]
```

这说明一个很小的 `O` 误差，不会停留在输出端，而是会沿着一条非常具体的线性路径一路传到 query 梯度里。

### 10.7 这个例子真正说明了什么

这个更细的 toy example 说明了论文机制里的 4 个关键点：

1. forward 中 `O` 的误差会一比一地进入 `E_delta = <dO, E_O>`。
2. `delta` 是行标量，但会把整行 `dS` 一起带偏。
3. 一旦 `delta` 错了，softmax backward 的结构约束也会被破坏。
4. 这个偏差会继续线性传播到 `dQ`、`dK` 和参数梯度里。

所以论文真正抓到的，不只是“某个 kernel 输出有误差”，而是“这个误差正好落在 softmax backward 最敏感、最结构化的入口量 `delta` 上”。

---

## 11. 这篇论文最值得记住的点

- 它讨论的不是“BF16 一般不稳定”，而是“Flash Attention 某条具体数值路径在 BF16 下会形成系统性偏差”。
- 关键中间量是 `delta = rowsum(dO * O)`，因为它把前向输出 `O` 的误差直接带进 softmax backward。
- `P_bar = 1` 危险，不是因为数字 1 本身特殊，而是因为它会让某些 `V` 项以原幅度直接进入 BF16 累加链，从而触发特定的坏舍入模式。
- 真正导致训练崩溃的不是一次误差，而是“同方向、同结构”的误差更新长期累积。
- 论文的修复很小，但很有说服力：只改一个数值等价的 shift 规则，就能显著稳定训练，这强烈支持了其机制分析。

---

## 12. 我接下来还想继续搞懂什么

- 论文里分析的 biased rounding 是否能推广到更激进的 `FP8` 训练？
- repeated maxima 与 attention sink 之间的关系是否可以更系统地建模？
- 哪些 attention 结构或归一化手段能从根上减少这类 “`P_bar = 1` + biased accumulation” 问题？
- 这种基于 `delta` 的误差传播，在别的 fused attention kernel 中是否也会出现？
