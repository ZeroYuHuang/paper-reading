# Step 3.5 Flash 技术报告深度解析

**日期:** 2026-03-08
**标签:** #MoE #Agent #推理优化 #SpeculativeDecoding #稀疏专家 #RL
**论文链接:** https://arxiv.org/abs/2602.10604

---

## 一、核心概览

Step 3.5 Flash 是一个稀疏 Mixture-of-Experts (MoE) 模型，其核心目标是在前沿智能水平与计算效率之间取得平衡。关键指标：
- 总参数量：196B
- 活跃参数量：11B
- 架构设计：稀疏 MoE + 3:1 滑动窗口/全注意力交错 + GQA-8

---

## 二、架构设计详解

### 2.1 Sliding-Window Attention (SWA)

#### 设计选择：SWA vs. 线性注意力

线性注意力采用递归状态更新机制：
$$
\begin{split}
S_0 &= 0 \\
S_t &= S_{t-1} + K_t \odot V_t
\end{split}
$$

该机制存在两个关键问题：
1. 每一步 token 生成严格依赖前序状态 $S_{t-1}$，无法并行生成
2. 与推测解码不兼容：推测解码需要 Draft Tree Generation（生成多个候选 token）和 Parallel Tree Verification（并行验证），线性注意力的状态分支爆炸问题无法支持这一范式

SWA 采用标准注意力机制，仅通过掩码限制注意力范围：
$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} \odot \text{mask}\right)V
$$

窗口大小配置为 $W=512$。SWA 具有以下优势：
1. 保留标准注意力语义
2. 通过 KV Masking 实现并行验证
3. 无递归状态依赖，上下文 KV Cache 可完全复用

---

### 2.2 Hardware-Aligned Grouped-Query Attention (GQA-8)

#### 硬件对齐设计

针对标准 8-GPU 服务器节点，配置 8 个 KV Head（GQA-8）：
- KV-Cache Sharding 与 8-way 张量并行对齐
- 每个 GPU 负责 1 个 KV Head，负载均匀分布

GQA-8 将 Query Head 分组，每组共享一组 Key/Value Head，带来三个关键变化：
1. KV Cache 容量显著降低，减少内存带宽需求
2. 注意力计算量相应减少
3. 计算瓶颈从计算受限转变为内存带宽受限，GPU 计算单元（ALU）出现空闲

#### 计算余量利用

GQA-8 释放的计算余量用于吸收推测解码开销：
- 推测解码包含 Drafting（候选生成）和 Verification（并行验证）两个阶段
- Verification 阶段需要额外计算资源
- GQA-8 带来的 ALU 空闲时间恰好可用于该阶段的计算

该设计允许进行激进的多 token 推测，而不会引入额外的延迟惩罚。

---

## 三、Speculative Decoding

### 3.1 基本流程

推测解码通过三步加速自回归生成：
1. Drafting：使用小模型或快速方法生成多个候选 token
2. Verification：使用大模型并行验证候选
3. Acceptance：接受连续正确的前缀，一次性输出

### 3.2 Parallel Tree Verification 机制

候选序列拼接至上下文后，通过 KV 掩码控制不同位置的可见性。每个候选 token 的验证仅依赖：
1. 原始上下文
2. 该候选前序 token

单次前向传播即可完成所有候选验证，避免串行检查。

### 3.3 单模型推测解码：无需独立 Draft 模型

标准推测解码需要两个模型（小 draft 模型 + 大 target 模型），但 Step 3.5 Flash 通过 MTP-3 实现单模型推测解码。

单模型推测解码的常见范式：

1. **Multi-Token Prediction (MTP)**
   - 训练时模型学习预测多个后续 token，而非仅下一个 token
   - 推理时通过单次前向传播直接获得多个 token 的预测分布
   - 可视为训练目标与推理策略的端到端对齐

2. **Medusa / Lookahead Decoding**
   - 在主干模型上添加额外的 "Medusa heads"
   - 每个 head 预测不同位置的后续 token
   - 通过并行验证选择连续正确的前缀

3. **Self-Speculation**
   - 利用模型浅层作为 draft，深层作为 verification
   - 浅层计算速度快，生成候选；深层验证保证质量

论文中采用的 MTP-3 属于第一类范式，将多 token 预测作为训练目标的一部分。

---

## 四、混合注意力策略

采用交错配置：每 3 层使用 Sliding-Window Attention，每 1 层使用 Full Attention。该设计在效率与长距离依赖建模之间取得平衡。

---

## 五、Multi-Token Prediction (MTP-3)

目标：减少多轮 Agent 交互的延迟与成本。MTP-3 允许模型一次性预测多个 token，针对 Agent 多轮对话场景进行优化。

---

## 六、强化学习训练框架

### 核心设计原则
1. 结合可验证信号与偏好反馈
2. 大规模 Off-Policy 训练稳定性
3. 在数学、代码、工具使用三个领域实现持续自改进

---

## 七、性能

| Benchmark | Score |
|---------|-------|
| IMO-AnswerBench | 85.4% |
| LiveCodeBench-v6 | 86.4% |
| tau2-Bench | 88.2% |
| BrowseComp | 69.0% |
| Terminal-Bench 2.0 | 51.0% |

性能与 GPT-5.2 xHigh、Gemini 3.0 Pro 相当。

---

## 八、关键要点

1. MoE 架构实现 196B 总参数、11B 活跃参数的效率与性能权衡
2. GQA-8 针对 8-GPU 服务器的硬件对齐设计
3. 计算余量的巧妙利用：GQA-8 释放的 ALU 空闲时间用于推测解码
4. Agent 场景的针对性优化：SWA、MTP-3

---

## 九、待深入研究

- 完整 PDF 中的强化学习训练框架细节
- MoE 路由策略
- 3:1 混合注意力的消融实验结果
- MTP-3 的具体实现方式
