# Parallelism Strategies in LLM Training

**Date:** 2026-03-07
**Tags:** #DistributedTraining #Parallelism #LLM #MemoryOptimization

In Large Language Model (LLM) training, a single GPU's memory and compute power are far from sufficient. To train models with hundreds of billions of parameters, we typically mix four main parallelism strategies: **Data Parallelism (DP)**, **Tensor Parallelism (TP)**, **Pipeline Parallelism (PP)**, and **Expert Parallelism (EP)**.

---

## 1. Data Parallelism (DP)

The most basic and commonly used strategy.

*   **Principle**:
    *   **Replicate Model**: Each GPU holds a **complete** copy of the model.
    *   **Split Data**: The global batch is split into multiple micro-batches, assigned to different GPUs.
    *   **Sync Gradients**: Each GPU computes gradients independently, then averages them across all GPUs via communication (All-Reduce) before updating weights.
*   **Communication**: **All-Reduce** (Sync Gradients).
*   **Pros**:
    *   Simple implementation, high compute efficiency (communication only happens at the end of backward pass).
    *   Does not change model structure.
*   **Cons**:
    *   **Memory Bottleneck**: Each GPU must store a full copy of parameters, optimizer states, and gradients. Impossible for large models (e.g., >10B) on a single card.
*   **Advanced**: **ZeRO (Zero Redundancy Optimizer)** / **FSDP**.
    *   Solves DP's redundancy by **sharding** parameters, gradients, and optimizer states across GPUs, at the cost of slightly increased communication (frequent Gather of parameters).

---

## 2. Tensor Parallelism (TP)

Also known as "Intra-layer Parallelism". Typically used for Transformer MLP and Attention layers.

*   **Principle**:
    *   **Split Matrix**: A large weight matrix $W$ is sliced into multiple chunks, assigned to different GPUs.
    *   **Parallel Compute**: Each GPU computes only a part of the matrix multiplication (e.g., $Y = X \cdot W_i$).
    *   **Merge Results**: After computation, results are merged via communication (All-Reduce or All-Gather).
*   **Communication**: **All-Reduce** (Happens in every layer's forward and backward pass).
*   **Pros**:
    *   **Reduces Memory**: A single GPU only stores $1/N$ of the layer parameters.
    *   **Reduces Latency**: Multiple GPUs compute one layer in parallel, shortening per-layer compute time.
*   **Cons**:
    *   **Extremely High Communication**: Communication happens at every layer and cannot be overlapped with compute.
    *   **Bandwidth Dependent**: Must be used within a single node with extremely high bandwidth (e.g., **NVLink**). Cross-node usage is very inefficient.

---

## 3. Pipeline Parallelism (PP)

Also known as "Inter-layer Parallelism".

*   **Principle**:
    *   **Split Layers**: Different layers of the model are assigned to different GPUs. E.g., GPU 1 holds Layers 1-10, GPU 2 holds Layers 11-20.
    *   **Pipeline**: Data flows through GPUs like an assembly line. GPU 1 finishes and sends to GPU 2.
*   **Communication**: **P2P (Point-to-Point)** (Send/Recv). Only transfers activations at stage boundaries.
*   **Pros**:
    *   **Low Communication**: Only transfers data at split points; much less overhead than TP.
    *   **Cross-Node Scaling**: Suitable for cross-node environments with lower bandwidth.
*   **Cons**:
    *   **Pipeline Bubbles**: Due to dependencies, GPUs often have to wait for data from others, leading to idle time (bubbles). Requires complex scheduling (e.g., 1F1B) to minimize bubbles.
    *   **Memory Imbalance**: If some layers consume significantly more memory, load becomes unbalanced.

---

## 4. Expert Parallelism (EP)

Specifically for **MoE (Mixture of Experts)** models.

*   **Principle**:
    *   **Split Experts**: MoE models contain multiple "Expert" networks. EP assigns different experts to different GPUs.
    *   **Routing**: Data (Tokens) is routed to the GPU hosting the corresponding expert.
    *   **Shared Parameters**: Non-expert layers (like Attention, LayerNorm) are typically replicated (like DP) or use TP.
*   **Communication**: **All-to-All**.
    *   Each GPU may hold tokens destined for experts on all other GPUs. This is a dense "many-to-many" exchange.
*   **Pros**:
    *   **Huge Model Capacity**: Can train models with trillions of parameters while keeping compute (FLOPs) relatively low (since each token only activates a few experts).
*   **Cons**:
    *   **Communication Bottleneck**: All-to-All communication is prone to network bandwidth limits and degrades as node count increases.
    *   **Load Balancing**: If some experts are very popular (Load Imbalance), the GPU hosting them becomes a hotspot, making others wait.

---

## 5. Summary & Comparison

| Strategy | Split Object | Comm Frequency | Typical Op | Best For | Key Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DP / ZeRO** | Batch (Data) | Low (Per Step) | All-Reduce / Reduce-Scatter | General Purpose | Memory Capacity (Standard DP) |
| **TP** | Tensor (Matrix) | **Very High** (Per Layer) | All-Reduce | Intra-Node (NVLink) | Bandwidth & Latency |
| **PP** | Layer (Model Depth) | Medium (Boundaries) | P2P (Send/Recv) | Cross-Node Scale | Pipeline Bubbles |
| **EP** | Expert (MoE) | Medium | **All-to-All** | MoE Models | Network Congestion & Load Balance |

### 3D Parallelism: How They Work Together

The key to understanding 3D parallelism is visualizing the GPU cluster as a 3D cube. Suppose we have 32 GPUs (4 nodes, 8 GPUs per node) and want to train a massive model.

1.  **Bottom Layer: TP (Tensor Parallelism)**
    *   **Mapping**: Typically mapped **Intra-node** (within a single machine).
    *   **Reason**: TP requires extremely high bandwidth (communication at every layer). Only intra-node **NVLink** (400GB/s - 900GB/s) can sustain this.
    *   **Example**: The 8 GPUs in Node 1 form a TP Group. They effectively "stitch together" to compute a single layer's matrix multiplication.

2.  **Middle Layer: PP (Pipeline Parallelism)**
    *   **Mapping**: Typically mapped **Inter-node** (across machines).
    *   **Reason**: PP has lower communication volume (only activations), which can be handled by inter-node networks (InfiniBand/RoCE).
    *   **Example**: The TP Group in Node 1 handles Layers 1-10. The TP Group in Node 2 handles Layers 11-20. Data flows from Node 1 to Node 2. These two nodes form a complete Model Replica.

3.  **Top Layer: DP / ZeRO (Data Parallelism)**
    *   **Mapping**: Mapped **across Model Replicas**.
    *   **Reason**: We might have enough resources to run multiple "full model pipelines".
    *   **Example**: Node 1+2 form Model Replica 1. Node 3+4 form Model Replica 2. These two replicas consume different data batches (Batch A and Batch B) and synchronize gradients.

**Visual Perspective**:
*   **TP**: Splits **Width** (Matrix dimensions).
*   **PP**: Splits **Depth** (Layers).
*   **DP**: Splits **Data** (Batch).

---

## 6. ZeRO Explained (ZeRO-1, 2, 3)

ZeRO (Zero Redundancy Optimizer) is a core technology from DeepSpeed, designed to solve the memory redundancy problem in Data Parallelism (DP).
Standard DP requires every GPU to store a full copy of:
1.  **P (Parameters)**: Model weights (fp16/bf16).
2.  **G (Gradients)**: Gradients (fp16/bf16).
3.  **OS (Optimizer States)**: Typically fp32 momentum and variance (the biggest memory consumer).

ZeRO **shards** these states across GPUs instead of replicating them.

### ZeRO Stage 1: Optimizer State Sharding
*   **Shards**: Only **OS**.
*   **Mechanism**:
    *   Each GPU still holds full Parameters $P$ and Gradients $G$.
    *   However, each GPU is responsible for updating only **a fraction** (1/N) of the parameters. Thus, it only needs to store the Optimizer States $OS$ for that fraction.
*   **Memory Savings**: ~**4x**.
    *   OS usually dominates memory (for Adam, it's 2x parameter size and in fp32). Eliminating OS redundancy gives the biggest bang for the buck.
*   **Communication**: **No extra cost**. Same volume as standard DP.

### ZeRO Stage 2: Gradient Sharding
*   **Shards**: **OS + G**.
*   **Mechanism**:
    *   During backward pass, as soon as a gradient is computed, it is reduced (summed) via Reduce-Scatter and sharded.
    *   Each GPU only keeps the gradient shard corresponding to the parameters it updates. Other gradients are discarded.
*   **Memory Savings**: ~**8x**.
*   **Communication**: **No extra cost**. Same volume as standard DP (just splits All-Reduce into Reduce-Scatter + All-Gather).

### ZeRO Stage 3: Parameter Sharding
*   **Shards**: **OS + G + P**.
*   **Mechanism**:
    *   Each GPU doesn't even store the full model weights, only the shard of $P$ it owns.
    *   **Forward Pass**: When a layer needs to be computed, all GPUs perform **All-Gather** to fetch the full parameters for that layer from others. Once computed, parameters are discarded.
    *   **Backward Pass**: Similarly, All-Gather is triggered again when parameters are needed for gradient computation.
*   **Q: If we All-Gather full parameters during forward pass, doesn't memory explode again?**
    *   **No**. Because ZeRO-3 operates **Layer-by-Layer** (or group-by-group).
    *   **Transient Memory**: It only holds the full parameters for Layer $i$ temporarily while computing Layer $i$. Once done, it **immediately releases** the full parameters, keeping only its own shard.
    *   Thus, peak memory depends only on the size of **a single layer**, not the whole model.
    *   *(Note: To hide communication latency, systems often "prefetch" the next layer's parameters, so actual peak might be 2-3 layers' worth, but still far smaller than the full model)*.
*   **Memory Savings**: **Linear with GPU count** ($N$ times).
    *   Theoretically allows training infinitely large models (as long as you have enough GPUs).
*   **Communication**: **Increases by ~50%**.
    *   Compared to DP, there is an extra parameter communication during the forward pass. Network bandwidth is often the bottleneck here.

### ZeRO-Offload & ZeRO-Infinity (Bonus)
*   **ZeRO-Offload**: Uses CPU RAM to store Optimizer States. Gradients are sent to CPU for update, then weights sent back. Good for fine-tuning large models on limited GPUs.
*   **ZeRO-Infinity**: Uses NVMe SSDs to store model states. Slower, but allows training trillion-parameter models on modest hardware.
