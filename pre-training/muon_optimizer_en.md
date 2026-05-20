# Muon Optimizer Reading Notes

**Date:** 2026-03-07
**Tags:** #Optimizer #Pre-training #LLM #Efficiency
**Sources:**
1.  [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/) (Keller Jordan)
2.  [Muon is Scalable for LLM Training](https://github.com/MoonshotAI/Moonlight) (Moonshot AI Technical Report)

---

## 1. Preliminary: The AdamW Baseline
To understand Muon, we first need to review the current standard for LLM training: **AdamW**.

### What is AdamW?
AdamW (Adam with Weight Decay) is a **coordinate-wise adaptive** optimizer. It scales the learning rate for *each individual parameter* based on the history of its gradients.

> **Definition: Coordinate-wise (Element-wise)**
> An operation is coordinate-wise if it treats every number in a matrix or vector independently, as if they were just a list of separate numbers. It ignores the spatial or structural relationships between them (e.g., rows vs. columns in a matrix).

> **Definition: Adaptive Optimizer**
> An optimizer that adjusts the learning rate automatically for each parameter. If a parameter has very large gradients (changes a lot), the optimizer reduces its learning rate to prevent overshooting. If it has small gradients, the optimizer increases the rate to speed up learning.

### The Algorithm (Simplified)
For each parameter $w$, gradient $g$:
1.  **Momentum ($m$)**: Exponential moving average of gradients.
    $$ m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t $$
    > **Definition: Momentum (Exponential Moving Average)**
    > A technique to smooth out noisy gradients. Instead of using the current gradient directly, we use a weighted average of past gradients. This helps the optimizer continue moving in the right direction even if the current batch of data is noisy.

2.  **Variance ($v$)**: Exponential moving average of squared gradients.
    $$ v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2 $$
    > **Definition: Variance / Second Moment**
    > In optimization, "variance" or "second moment" refers to the average of the *squared* gradients. It measures the "magnitude" or "energy" of the gradients for a parameter. We divide by the square root of this value to normalize the updates.

3.  **Update**:
    $$ w_{t+1} = w_t - \eta \left( \frac{m_t}{\sqrt{v_t} + \epsilon} + \lambda w_t \right) $$
    > **Definition: Weight Decay ($\lambda w_t$)**
    > A regularization technique where we subtract a small fraction of the weight's value at each step. This keeps the weights small and prevents overfitting. In AdamW, this is done separately from the gradient update, which is why it's called "Decoupled Weight Decay".

### Why is it the baseline?
*   **Pros**: It handles different scales of parameters well (e.g., bias vs. weights) and converges faster than SGD on complex landscapes.
*   **Cons**:
    *   **Memory**: Requires storing 2 states ($m$ and $v$) for every parameter.
    *   **Coordinate-wise**: It treats every element in a weight matrix as independent, ignoring the correlation structure within the matrix (e.g., the fact that $W$ is a linear transformation).

---

## 2. What is Muon?
**Muon (Momentum Orthogonalized)** is a new optimizer designed specifically for **2D weight matrices** (hidden layers) in neural networks.

### Core Intuition
Instead of scaling updates element-by-element (like AdamW), Muon scales updates **matrix-by-matrix**. It forces the update step to be an **orthogonal matrix**.

> **Definition: Orthogonal Matrix**
> A square matrix $Q$ is orthogonal if its transpose is equal to its inverse: $Q^T Q = I$. Geometrically, this means the matrix represents a **rotation** or reflection. It preserves lengths and angles, meaning it changes the direction of a vector but not its magnitude (length).

> **Q: Why Orthogonal? (And why not Positive Definite?)**
>
> 1.  **Correction: Orthogonal $\neq$ Positive Definite**
>     *   **Positive Definite**: Represents "stretching" or scaling (like curvature).
>     *   **Orthogonal**: Represents "rotation" or reflection (changes direction but preserves length).
>
> 2.  **The "Polar Decomposition" Intuition**: Any gradient $G$ can be decomposed into $G = U \cdot P$ (Direction $\cdot$ Magnitude). Muon effectively **keeps $U$ (Direction) and discards $P$ (Magnitude)**.
> 3.  **Why discard $P$ (Magnitude)?**: In deep learning, singular values (magnitudes) can vary wildly (ill-conditioned). By discarding magnitude, Muon **treats all spectral directions equally**, effectively normalizing the update at the matrix level to prevent explosion or vanishing.

Think of it this way:
*   **AdamW**: "This specific weight $w_{ij}$ has a large gradient, so let's shrink its update."
*   **Muon**: "This entire weight matrix $W$ should move in direction $M$, but let's normalize $M$ so it doesn't stretch or shrink the signal, only rotates it."

### The Algorithm
For a 2D parameter matrix $W$ and its momentum matrix $M$:

```mermaid
graph TD
    A[Start: Gradient G_t] --> B[Momentum Update: M_t = beta*M_{t-1} + (1-beta)*G_t]
    B --> C[Newton-Schulz Iteration Loop (5x)]
    C --> D{Is Orthogonal?}
    D -- No --> C
    D -- Yes --> E[Obtain Orthogonal Update O_t]
    E --> F[Apply Weight Decay & RMS Scaling]
    F --> G[Update Weights: W_{t+1}]
```

1.  **Momentum**: Same as SGD/Adam.
    $$ M_t = \beta M_{t-1} + (1-\beta) G_t $$
2.  **Orthogonalization (The Magic Step)**:
    Muon transforms the momentum matrix $M_t$ into an orthogonal matrix $O_t$ such that $O_t^T O_t = I$.
    *   This is done efficiently using **Newton-Schulz Iteration** (see below).

> **Q: What is Newton-Schulz Iteration?**
>
> It is the "magic step" for efficient orthogonalization. Computing true SVD is too slow, so Newton-Schulz provides an iterative approximation using **only matrix multiplication**, which is extremely fast on GPUs.
>
> *   **Definition: Newton-Schulz Iteration**
>     An iterative algorithm to approximate matrix polar decomposition (orthogonalization). Formula: $X_{k+1} = \frac{1}{2} X_k (3I - X_k^T X_k)$. Converges to an orthogonal matrix in ~5 steps.
>
> *   **Definition: Singular Value Decomposition (SVD)**
>     The "standard way" to find orthogonal components, but costs $O(N^3)$. Muon replaces it with Newton-Schulz.

3.  **Update**:
    $$ W_{t+1} = W_t - \eta \cdot O_t $$

### Newton-Schulz Iteration
Calculating the true orthogonalization (SVD) is too slow for training. Muon uses an iterative approximation that runs entirely on GPU Tensor Cores:

$$ X_0 = \frac{M_t}{\|M_t\|} $$
$$ X_{k+1} = \frac{1}{2} X_k (3I - X_k^T X_k) $$

After a few iterations (usually 5), $X_k$ becomes very close to an orthogonal matrix.

> **Definition: Singular Value Decomposition (SVD)**
> SVD is a way to factorize any matrix into three parts: a rotation, a scaling (diagonal matrix of singular values), and another rotation. It's the "true" way to find the orthogonal component of a matrix, but it's computationally expensive ($O(N^3)$) and hard to parallelize. Muon uses Newton-Schulz as a cheaper approximation.

---

## 3. Scaling Up: Moonshot AI's "Moonlight" Report
**"Muon is Scalable for LLM Training"**

### The Challenge
Muon was originally a "hacker's tool" for small experiments (NanoGPT). Scaling it to 16B+ parameters failed initially because:
1.  **Lack of Regularization**: Pure orthogonal updates don't inherently decay weights.
2.  **Scale Mismatch**: Different layers (Embedding vs. Attention vs. MLP) need different update magnitudes.

### Key Solutions
1.  **Added Weight Decay**:
    $$ W_{t+1} = W_t - \eta (O_t + \lambda W_t) $$
2.  **RMS Scaling**:
    They normalized the update scale so that the Root Mean Square (RMS) of the Muon update matches the RMS of the parameter itself, ensuring stability across layers.
    > **Definition: Root Mean Square (RMS)**
    > A statistical measure of the magnitude of a varying quantity. For a set of values $x_1, ..., x_n$, $RMS = \sqrt{\frac{1}{n}\sum x_i^2}$. It's similar to the average, but gives more weight to larger values. In Deep Learning, it's often used to measure the "scale" of weights or gradients.

### Results

#### Performance Comparison (MMLU & Training Efficiency)

| Model | Total Params | Activated Params | Training Tokens | Optimizer | MMLU (En) | MMLU-pro |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Moonlight** | **16B** | **3B** | **5.7T** | **Muon** | **70.0** | **42.4** |
| Llama3.2-3B | 3B | 3B | 9T | AdamW | 54.75 | 25.0 |
| Qwen2.5-3B | 3B | 3B | 18T | AdamW | 65.6 | 34.6 |
| DeepSeek-V2-Lite | 16B | 2.4B | 5.7T | AdamW | 58.3 | 25.5 |

> **Key Takeaway**: Moonlight achieves significantly higher MMLU scores (70.0 vs 65.6) compared to Qwen2.5-3B, despite using only ~1/3 of the training tokens (5.7T vs 18T). This validates the **2x sample efficiency** claim.

*(See Figure 1 in the [Moonlight Technical Report](https://github.com/MoonshotAI/Moonlight) for the full Scaling Law curves)*

*   **Efficiency**: **2x Sample Efficiency** vs. AdamW. (Reaches the same loss with half the data).
    > **Definition: Sample Efficiency**
    > A measure of how much data (how many samples) a model needs to reach a certain performance level. Higher sample efficiency means the model learns faster with less data.

*   **Memory**: Muon only tracks momentum (1 state), saving memory compared to AdamW (2 states).
*   **Performance**: The Moonlight-16B model (trained with Muon) outperforms Llama/Qwen models trained with significantly more compute.
    > **Definition: Pareto Frontier**
    > In multi-objective optimization (e.g., performance vs. cost), the Pareto Frontier is the set of optimal solutions where you cannot improve one objective without making the other worse. If a model "pushes the Pareto Frontier", it means it achieves a better trade-off (e.g., better accuracy for the same training cost) than any previous model.

---

## 5. Distributed Muon Implementation (ZeRO & Parallelism)

At the 16B+ scale, Muon must be combined with distributed training techniques. Below is a detailed analysis of the **ZeRO-1 communication workload** and how different parallelism strategies optimize it.

### ZeRO-1 Communication Workload Calculation

In a standard Data Parallelism (DP) setup combined with ZeRO-1 (Optimizer State Sharding), communication mainly consists of gradient Reduce-Scatter and parameter All-Gather.

Assume the total model parameters are $\Phi$ (Model Size) and the number of devices participating in ZeRO is $N$.
The communication volume per training step (amount of data sent/received by each GPU) is calculated as:

1.  **Reduce-Scatter (Gradients)**: Each GPU computes full gradients, shards them, and distributes them to the GPU responsible for the corresponding parameter shard.
    *   Volume $\approx \Phi$ (More precisely $\frac{N-1}{N} \Phi$)
2.  **All-Gather (Parameters)**: After the optimizer updates the parameter shards, the updated parameters need to be broadcast back to all GPUs.
    *   Volume $\approx \Phi$ (More precisely $\frac{N-1}{N} \Phi$)

**Total ZeRO-1 Communication Workload (Per Step):**
$$ C_{total} \approx 2\Phi $$

> **Note**: This is the same as the All-Reduce communication volume in standard DDP. ZeRO-1's main contribution is **memory reduction** (sharding optimizer states $M, V$), not communication reduction.

### How Parallelism Strategies Reduce Communication

When introducing TP (Tensor Parallelism), PP (Pipeline Parallelism), and EP (Expert Parallelism), they **shard the model**, effectively reducing the parameter size $\Phi$ that each GPU needs to synchronize via ZeRO, thereby lowering the ZeRO communication pressure.

#### 1. TP (Tensor Parallelism)
TP shards the weight matrix $W$ of each layer across multiple GPUs.
*   **Effect**: A single GPU only needs to maintain $\frac{1}{TP}$ of the parameters.
*   **ZeRO Workload**: Parameters participating in ZeRO sync reduce from $\Phi$ to $\frac{\Phi}{TP}$.
*   **Cost**: Introduces All-Reduce communication within the TP group (during forward and backward passes).

#### 2. PP (Pipeline Parallelism)
PP assigns different layers of the model to different GPUs.
*   **Effect**: A single GPU only needs to maintain $\frac{1}{PP}$ of the layers.
*   **ZeRO Workload**: Parameters participating in ZeRO sync reduce from $\Phi$ to $\frac{\Phi}{PP}$.
*   **Cost**: Introduces Point-to-Point (P2P) communication (between pipeline stages), which may cause bubbles.

#### 3. EP (Expert Parallelism)
For MoE models, expert layers are distributed across different GPUs.
*   **Effect**: Each GPU holds only a subset of experts. For EP-managed parameters, **no ZeRO-style gradient synchronization** is typically needed (since different GPUs train different experts, gradients are not shared).
*   **ZeRO Workload**: Expert parameters are completely **removed** from the ZeRO communication loop (or only synced within a tiny EP group). This is crucial for MoE models as expert parameters usually make up the vast majority of total parameters.
*   **Cost**: Introduces All-to-All communication (for routing tokens to corresponding experts).

#### 4. DP (Data Parallelism)
*   **Misconception**: Increasing DP degree (adding more GPUs) itself **does not** reduce the ZeRO communication volume per GPU (it remains $2\Phi$).
*   **Muon's Contribution**: Although DP doesn't reduce per-step communication, Muon's **2x sample efficiency** means the total number of steps required to reach the same result is halved, thus **halving the total training communication time**.

### Muon's Additional Consideration: Newton-Schulz Communication

Distributed Muon introduces a new communication overhead: **Newton-Schulz Iteration**.
Because Newton-Schulz requires computing $X^T X$, if the matrix is sharded by TP, this requires an additional All-Reduce.

$$ C_{Muon} = C_{ZeRO} + \Delta_{NS} $$

*   **Optimization (Tiling)**: To avoid expensive orthogonalization of the full large matrix, DeepSeek/Moonlight implementations typically use a **Tiling** strategy, splitting large matrices into smaller blocks for independent Newton-Schulz, or leveraging the properties of TP-sharded matrices to minimize cross-node communication.

---

## 6. Paper Deep Dive: Theoretical Advantages

> **Q: [Advanced] Why is Muon's norm constraint considered "more reasonable" than Adam's?**
>
> This is based on an "Operator Theory" perspective:
> 1.  **Optimization Perspective**: Optimization can be seen as "Steepest Descent under Norm Constraints". Different optimizers define the "step size" (norm) differently.
> 2.  **Adam (Max-of-Max Norm)**: Adam is like constraining the change of **each individual parameter** ($\ell_\infty$ norm). It treats the weight matrix as a bag of unrelated numbers.
> 3.  **Muon (Spectral Norm)**: Muon constrains the **Spectral Norm** (largest singular value) of the matrix.
> **Conclusion**: Neural network weights are essentially **Operators** acting on vectors. In Euclidean space, the natural way to measure the size of an operator is the **Spectral Norm**. Therefore, Muon respects the matrix structure of the weights, whereas Adam ignores it.

> **Q: [Advanced] Why does the paper emphasize correcting Muon's "Update RMS"?**
>
> *   **Adam's Property**: Adam maintains a consistent update RMS (average magnitude) around 1, regardless of parameter shape.
> *   **Muon's Issue**: Theoretical analysis shows Muon's update RMS depends on the matrix shape $[A, B]$, scaling as $\sqrt{1/\max(A, B)}$.
>     *   **Large Matrices**: (e.g., large MLPs) Have large $\max(A, B)$, leading to tiny updates. Result: **Underfitting / Slow learning**.
>     *   **Small Matrices**: (e.g., specific heads) Have small $\max(A, B)$, leading to huge updates. Result: **Instability**.
> *   **Moonlight's Solution**: They rescale Muon's updates to ensure a consistent RMS across all layers, matching the stability of Adam.

> **Q: [Advanced] Why is the RMS of AdamW's update approximately 1?**
>
> This is a mathematical property of AdamW's normalization mechanism:
> 1.  **AdamW's Update Term**: Ignoring $\epsilon$ and bias correction, the update step is approximately $\Delta w \approx \eta \cdot \frac{m_t}{\sqrt{v_t}}$.
> 2.  **Denominator**: $v_t$ is the moving average of squared gradients, so $v_t \approx \mathbb{E}[g^2]$. Thus, $\sqrt{v_t} \approx \sqrt{\mathbb{E}[g^2]} = \text{RMS}(g)$ (Root Mean Square of gradients).
> 3.  **Numerator**: $m_t$ is the moving average of gradients, so $m_t \approx \mathbb{E}[g]$.
> 4.  **The Ratio**: The magnitude of the update is determined by $\frac{g}{\text{RMS}(g)}$.
>     *   This ratio effectively normalizes the gradient by its own scale. In the extreme case (SignSGD), it becomes exactly $\pm 1$.
>     *   Therefore, AdamW "standardizes" the update magnitude of every parameter to be roughly around 1, regardless of the original gradient scale.
> 5.  **Comparison**: This explains why Muon needs manual RMS correction. Muon uses matrix-level orthogonalization, not element-wise normalization. Without intervention, its update magnitude scales with matrix dimensions.

---

## 5. Summary & Comparison

| Feature | AdamW | Muon |
| :--- | :--- | :--- |
| **View of Weights** | Collection of independent numbers | Linear transformation matrices |
| **Update Logic** | Divide by $\sqrt{\text{variance}}$ (Element-wise) | Orthogonalize Momentum (Matrix-wise) |
| **Compute Cost** | Low (Element-wise) | Moderate (Matrix Multiplications) |
| **Memory Cost** | High (2 states: $m, v$) | **Low** (1 state: $m$) |
| **Best For** | Embeddings, Norms, Biases | **Large Linear/Dense Layers** |
