# Alternating Updates for Efficient Transformers 读书笔记

**日期:** 2026-03-10
**标签:** #预训练 #Transformer #效率 #模型结构 #AltUp
**来源:**
1. [Alternating Updates for Efficient Transformers](https://arxiv.org/abs/2301.13310)

---

## 1. 一句话总结

这篇论文提出了 **AltUp (Alternating Updates)**：让 token representation 变宽到 `K d`，但每一层仍然只对其中一个 `d` 维子块做真正的 Transformer 计算，其余子块通过一个轻量的 **predict-compute-correct** 机制更新，从而在接近原始计算成本的前提下提升模型容量。

我认为它最值得关注的点不是“又一个稀疏技巧”，而是它把效率问题放在了 **表示宽度** 上，而不是只放在参数路由或注意力稀疏上。

---

## 2. 论文试图解决什么问题？

标准 Transformer 如果想提升能力，一个自然思路是把 hidden representation 从 `d` 扩到 `K d`。

但问题在于：

- 如果直接把每层宽度也扩到 `K d`，FFN 和 attention 的计算都会显著上升。
- 对很多场景来说，尤其是推理场景，延迟上涨会非常明显。
- 于是就有一个问题：**能不能享受更宽表示的好处，但不承担每层都变宽的代价？**

AltUp 给出的回答是：

- 表示可以变宽；
- 但每层不必完整刷新整个宽表示；
- 只要每层真实更新一部分，其余部分用轻量近似补上即可。

---

## 3. 方法核心：Predict -> Compute -> Correct

设一层输入表示为：

```text
x_old = concat(x_old^1, x_old^2, ..., x_old^K),  x_old^i in R^d
```

也就是说，原来一个 `d` 维向量，现在被扩成了 `K` 个子块，每个子块还是 `d` 维。

### 3.1 Predict

先为每个子块做预测：

```text
x_hat^i = sum_j p_{i,j} x_old^j
```

直觉上，这一步是在说：

- 即使这一层没有真正算到第 `i` 个 block；
- 也可以根据所有旧 block 的信息，先线性猜一个新值出来。

这里的 `p_{i,j}` 是可学习标量，所以 predictor 很轻量，不是完整的大矩阵变换。

### 3.2 Compute

从 `K` 个 block 里选一个 active block `j*`，只对它做真正的 Transformer layer 计算：

```text
x_tilde^{j*} = L(x_old^{j*})
```

关键点：

- 这里的 `L` 仍然是宽度为 `d` 的普通层；
- 不是 `K d` 宽层；
- 所以主计算量仍接近原模型。

### 3.3 Correct

利用真实计算出来的 active block，去修正所有 block 的预测值：

```text
x_new^i = x_hat^i + g_i (x_tilde^{j*} - x_hat^{j*})
```

这里最关键的是误差项：

```text
x_tilde^{j*} - x_hat^{j*}
```

它表示：

- 对 active block 来说，真实更新和预测更新之间的差；
- 论文把这个差当作一层 computation 的“校正信号”；
- 再用 `g_i` 把这个信号传播到所有 block。

我的理解是：

- predictor 先给所有 block 一个便宜的粗估计；
- active block 拿到真正的高质量更新；
- correction 再把真实 computation 带来的增量广播给全体 block。

---

## 4. 为什么叫 Alternating Updates？

因为每一层只真实更新一个 block，而这个 block 默认是轮流切换的。

论文比较了两种简单策略：

- `same`: 每层都更新同一个 block
- `alternating`: 第 `l` 层更新 `l mod K` 对应的 block

论文默认使用 `alternating`，而且经验上效果更好。

直觉也合理：

- 如果总是只更新一个 block，其余 block 长期只能靠猜；
- 轮流更新至少能保证每个 block 周期性拿到真实非线性更新。

---

## 5. 复杂度和参数量

### 5.1 计算量

AltUp 每层新增的主要开销来自 prediction 和 correction，量级大约是：

```text
O(d K^2)
```

相比之下，如果真的把整层宽度扩到 `K d`，FFN 单独就会接近：

```text
O(d^2 K^2)
```

因此当 `K << d` 时，AltUp 的附加成本相对很小。

### 5.2 额外参数

每层只新增：

- `K^2` 个 predictor 标量 `p_{i,j}`
- `K` 个 corrector 标量 `g_i`

也就是每层总共 `K^2 + K` 个可学习参数，几乎可以忽略。

真正更明显的额外参数主要来自：

- 更宽的 embedding table
- 最后的 output projection / softmax head

这也是后面 Recycled-AltUp 想进一步解决的问题。

---

## 6. 从表达能力角度怎么看？

这是我觉得这篇论文最值得追问的地方。

### 6.1 它确实限制了每层表达力

对于 inactive block 来说，这一层的更新不是独立的完整非线性变换，而是：

- 所有旧 block 的线性组合；
- 再加一个来自 active block 的共享 correction。

所以每一层里：

- 只有一个 block 拿到真正的 full nonlinear update；
- 其他 block 只能拿到“线性预测 + 共享残差修正”。

这意味着它牺牲了 **单层的独立表达能力**。

### 6.2 为什么还可能有效？

论文隐含依赖几个假设：

- 宽表示里的不同 block 之间存在相关性和冗余；
- 不需要每层都对每个 block 做完整刷新；
- 多层堆叠后，block 会轮流拿到真实更新，误差可以逐层补回来。

所以更准确地说，AltUp 不是“白嫖宽度”，而是：

- 用一部分 per-layer expressivity，换取更高的总表示容量和更低计算。

### 6.3 一个重要 trade-off

论文也明确提到：

- `K` 越大，表示越宽；
- 但每个 block 被真实激活的频率越低；
- trainability 可能变差。

这和上面的表达力限制是同一个问题的两面。

---

## 7. 和预训练有什么关系？

我觉得 AltUp 对预训练最有价值的点有三个：

### 7.1 它提供了一种不同于 MoE 的扩容方式

MoE 主要扩的是参数量，AltUp 主要扩的是 **表示宽度**。

也就是说：

- MoE 更像“让不同 token 访问不同专家”；
- AltUp 更像“让每个 token 持有更宽的内部状态，但不在每层都全量刷新”。

这两者是正交的，所以论文认为可以叠加。

### 7.2 它更适合深层模型

AltUp 的 embedding 和 output head 会变宽，开销集中在模型开头和结尾。

因此：

- 模型越深，中间层的主干计算占比越大；
- 头尾 widening 的额外成本越容易被摊薄；
- 所以它在更大模型上通常更有吸引力。

### 7.3 它更像“训练期效率”技巧，而不是纯推理压缩

虽然论文也报告了推理速度，但我觉得它更重要的意义在于：

- 训练时你可以探索更宽的表示；
- 但不需要承担完整宽层的代价；
- 这使它更像一种 pretraining architecture choice。

---

## 8. 实验设置（与预训练直接相关）

论文使用 T5 系列模型进行实验。

### 8.1 预训练设置

- 架构：T5 small / base / large / 3B
- 数据集：C4
- 预训练步数：`500,000`
- 预训练 batch size：`256`
- 预训练指标：hold-out validation 上的 span prediction accuracy

### 8.2 微调设置

- 微调步数：`50,000`
- 微调任务：GLUE / SuperGLUE / SQuAD / TriviaQA (closed-book)

---

## 9. 关键实验数据

### 9.1 AltUp 提升了预训练准确率

下表是论文 Table 1 中我觉得最值得记住的一组结果：

| 模型 | Baseline 预训练准确率 | AltUp `K=2` | AltUp `K=4` |
| :--- | :--- | :--- | :--- |
| T5-Small | 61.21 | 61.86 | 62.00 |
| T5-Base | 66.42 | 66.96 | 67.18 |
| T5-Large | 69.13 | 69.32 | 69.55 |

我的解读：

- `K=2` 和 `K=4` 都稳定提高了预训练准确率；
- `K=4` 在预训练指标上始终强于 `K=2`；
- 这说明更宽表示在 pretraining 阶段确实能装下更多信息。

### 9.2 但更高的预训练准确率不一定对应更好的微调

论文的一个很有意思的观察是：

- 对 small / base 模型，`K=4` 虽然 pretrain accuracy 更高；
- 但 fine-tune 时并不总是优于 `K=2`；
- 对 large 模型，`K=4` 的优势才更明显。

这说明：

- “更宽表示” 和 “更好下游表现” 之间并不是线性关系；
- block 更新频率下降可能会带来 trainability / transfer 的问题；
- 大模型更能消化这种结构改动。

### 9.3 速度-效果 trade-off 也相当不错

论文报告：T5-Large + AltUp (`K=2`) 在相同准确率附近，相对 dense baseline 的速度提升为：

- GLUE: `27%`
- SuperGLUE: `39%`
- SQuAD: `87%`
- TriviaQA: `29%`

这组数据说明 AltUp 不是只在理论 FLOPs 上好看，而是在实际 latency 上也有收益。

---

## 10. 两个扩展也很有意思

### 10.1 Recycled-AltUp

动机：

- AltUp 虽然每层便宜；
- 但 embedding table 和 final head 仍要变宽；
- 如果词表很大，这部分开销并不完全可以忽略。

做法：

- 不再真的把 embedding 扩到 `K d`；
- 而是把原始 `d` 维 embedding 复制 `K` 份；
- 最后输出前再把多个 block 直接相加 down-project 回 `d` 维。

论文结论：

- Recycled-AltUp 几乎不增加参数；
- 训练和推理几乎没有可感知 slowdown；
- 但预训练准确率仍然严格优于 baseline。

### 10.2 Sequence-AltUp

这个扩展把 AltUp 的思想从“表示维度”迁移到了“序列维度”。

论文在 T5-Base 上给出的预训练结果：

| 方法 | 预训练准确率 | 训练速度 |
| :--- | :--- | :--- |
| Baseline | 66.42 | 52.4 |
| Average Pooling | 63.89 | 91.9 |
| Stride-and-Skip | 65.02 | 79.4 |
| Sequence-AltUp | 65.39 | 74.9 |

我的解读：

- Average pooling 虽然最快，但质量掉得太多；
- Stride-and-skip 已经能提供不错的加速；
- Sequence-AltUp 稍微慢一点，但精度更接近 baseline；
- 它的本质是在被跳过的 token 上补回上下文信息。

---

## 11. 我自己的判断

### 11.1 这篇论文最有价值的地方

- 它提出了一个很“工程化但不粗暴”的想法：**宽表示不等于宽计算**。
- 方法非常简单，额外参数极少。
- 它补上了高效 Transformer 文献里一个经常被忽略的点：表示宽度本身也是容量来源。

### 11.2 我认为它的边界

- inactive block 的更新形式受限，表达力一定不是免费的；
- 当 `K` 很大时，每个 block 的真实刷新频率会变得过低；
- 论文主要在 T5 上验证，是否能同样有效迁移到今天主流 decoder-only LLM，还值得继续看。

### 11.3 我最想继续追的问题

1. 它更像 low-rank / block-compressed approximation，还是更像 block coordinate descent？
2. 在 decoder-only、长上下文、大 batch pretraining 下，这种 alternating 机制是否仍稳定？
3. 如果把 predictor / corrector 做得更强一些，收益会不会更大，还是会抵消效率优势？

---

## 12. 最终 takeaway

AltUp 的核心启发是：

- 模型容量不一定只能靠“每层都更大”来获得；
- 也可以让表示空间更宽，但只局部地、交替地做高成本更新；
- 如果 block 之间有足够相关性，这种近似就能成立。

对预训练来说，它提供了一个很有意思的结构设计方向：

- **用少量 per-layer 计算，换取更大的跨层表示容量。**

这条路未必是终点，但很值得继续挖。
