# GPU Distributed Communication Primitives

**Date:** 2026-03-07
**Tags:** #DistributedTraining #NCCL #Communication #Parallelism

In distributed deep learning (especially LLM training), communication efficiency between GPUs is often the bottleneck for system scalability. Understanding the underlying communication primitives is crucial for grasping advanced strategies like **ZeRO, DDP, TP, and EP**.

Almost all modern GPU communication is implemented via the **NVIDIA NCCL** (NVIDIA Collective Communications Library).

---

## 1. Core Primitives Illustrated

Assume we have **4 GPUs** (Rank 0 ~ Rank 3), and each GPU holds a block of data.

### 1.1 Broadcast
*   **Definition**: A root node sends a copy of its data to all other nodes.
*   **Usage**: Synchronizing model parameters during initialization (Rank 0 reads weights, broadcasts to others).
*   **Diagram**:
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

### 1.2 Scatter
*   **Definition**: The root node splits a large chunk of data into N pieces and distributes them to N nodes.
*   **Analogy**: Dealing cards to players.

### 1.3 Gather
*   **Definition**: All nodes send their data to the root node, which concatenates them into one large chunk.
*   **Analogy**: Collecting cards back from players.

---

## 2. The "Big 4" in LLM Training

In actual training, simple Broadcast/Gather are rarely used directly. Instead, the following composite operations are the workhorses.

### 2.1 All-Reduce
*   **Definition**: All nodes hold data (e.g., gradients). We want to **reduce** (e.g., Sum, Mean) this data so that **every node** ends up with the exact same reduced result.
*   **Formula**: $Y = \sum_{i=0}^{N-1} X_i$ (Y is the same on all GPUs)
*   **Scenario**: **DDP (Distributed Data Parallel)** Backward Pass. Each GPU calculates its own gradients, then All-Reduce sums them up so all GPUs have the same average gradient to update weights.
*   **Volume**: $2\Phi$ (where $\Phi$ is data size).
*   **Decomposition**: All-Reduce is equivalent to **Reduce-Scatter + All-Gather**.

### 2.2 Reduce-Scatter
*   **Definition**: All nodes reduce (sum) the data, but the result is **not kept fully** on any single node. Instead, the result is **scattered** (sharded) across all nodes.
*   **Diagram**:
    *   Rank 0: $[A_0, B_0]$
    *   Rank 1: $[A_1, B_1]$
    *   **Op**: Sum $A = A_0+A_1$, $B = B_0+B_1$.
    *   **Result**: Rank 0 has $A$, Rank 1 has $B$.
*   **Scenario**: **ZeRO-1 / ZeRO-2**.
    *   DDP requires every GPU to have full gradients (All-Reduce).
    *   ZeRO considers this wasteful. With Reduce-Scatter, each GPU only maintains a **shard** of the summed gradients and updates only that shard of parameters.
*   **Volume**: $\Phi$.

### 2.3 All-Gather
*   **Definition**: Each node holds a part of the data. After the operation, **every node** has the concatenation of all data (the full data).
*   **Diagram**:
    *   Rank 0: $A$
    *   Rank 1: $B$
    *   **Result**: All Ranks have $[A, B]$.
*   **Scenario**: **ZeRO-3** Forward Pass.
    *   In ZeRO-3, parameters are sharded. When a layer needs to be computed, all GPUs perform All-Gather to temporarily reconstruct the full parameters, compute, and then discard them.
*   **Volume**: $\Phi$.

### 2.4 All-to-All
*   **Definition**: Each node has N blocks of data, intended for N different destination nodes. Equivalent to Matrix Transpose.
*   **Difference**:
    *   All-Gather: Broadcasts *my single piece* to everyone (Copy).
    *   All-to-All: Sends *different pieces* to different people (Distribute).
*   **Scenario**: **MoE (Mixture of Experts)** / **EP**.
    *   Token Dispatch: Rank 0 holds Token A (for Expert 1 on Rank 1) and Token B (for Expert 2 on Rank 2). It routes them accordingly.
*   **Volume**: $\Phi$.

---

## 3. Communication Cost Analysis (Ring Algorithm)

Assume Data Size is $\Phi$ (Bytes) and Number of GPUs is $N$.
Based on the Ring Algorithm, the communication volume (data sent per GPU) is:

| Operation | Send Volume | Explanation | Typical Usage |
| :--- | :--- | :--- | :--- |
| **Broadcast** | $\Phi$ | 1 sends, N receive | Init Params |
| **Reduce-Scatter** | $\frac{N-1}{N} \Phi \approx \Phi$ | Everyone reduces $1/N$ of data | **ZeRO-1/2** (Grad Reduce) |
| **All-Gather** | $\frac{N-1}{N} \Phi \approx \Phi$ | Everyone collects from others | **ZeRO-3** (Param Gather) |
| **All-Reduce** | $2 \frac{N-1}{N} \Phi \approx 2\Phi$ | = Reduce-Scatter + All-Gather | **DDP** (Grad Sync) |
| **All-to-All** | $\frac{N-1}{N} \Phi \approx \Phi$ | Everyone sends distinct data | **MoE / EP** (Routing) |

### Key Insights
1.  **ZeRO's Efficiency**:
    *   DDP uses **All-Reduce** ($2\Phi$).
    *   ZeRO splits it into **Reduce-Scatter** ($\Phi$) and **All-Gather** ($\Phi$).
    *   While Total Volume $1\Phi + 1\Phi = 2\Phi$ looks unchanged, ZeRO allows us to **decouple** these steps. Reduce-Scatter happens in Backward, and All-Gather happens in the *next* Forward, allowing better overlap with computation.

2.  **Bandwidth Bottlenecks**:
    *   **All-to-All** (MoE) is usually the most constrained. Its communication pattern is irregular and often limited by **Inter-node** bandwidth, leading to congestion.

---

## 4. Summary: Mapping Strategies to Operations

| Strategy | Main Operation | Data Transferred | Timing |
| :--- | :--- | :--- | :--- |
| **Data Parallel (DDP)** | **All-Reduce** | Gradients | End of Backward |
| **ZeRO-1/2** | **Reduce-Scatter** | Gradients | During Backward |
| **ZeRO-3** | **All-Gather** | Parameters | Before Fwd/Bwd Compute |
| **Tensor Parallel (TP)** | **All-Reduce** | Activations | Every Layer (Fwd/Bwd) |
| **Pipeline Parallel (PP)** | **P2P (Send/Recv)** | Boundary Activations | Stage Switch |
| **Expert Parallel (EP)** | **All-to-All** | Tokens / Gradients | MoE Router |
