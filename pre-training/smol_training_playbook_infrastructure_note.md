# The Smol Training Playbook: Infrastructure — The Unsung Hero 深度学习笔记

> **原文来源**: [Hugging Face - The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)
> **核心主题**: 基础设施不仅是硬件堆砌，更是关于发现和解决瓶颈（Bottlenecks）。本文档是对原文基础设施章节的详尽拆解与学习笔记。

---

## 1. 核心理念：基础设施是幕后英雄

基础设施是训练大规模语言模型（LLM）的基石。SmolLM3 在 **384 张 H100** 上训练了一个月，期间经历了节点故障、存储问题和重启。
*   **目标**: 并非追求硬件的理论峰值数据，而是最大化 **端到端训练效率 (Model FLOPs Utilization, MFU)** 和 **系统稳定性**。
*   **现实挑战**: 硬件故障是常态，必须建立应对机制。
*   **核心能力**: 建立对数据流动的直觉——理解数据在 Cache、HBM、NVLink 和网络之间的流动，从而设计最优的并行策略。

---

## 2. GPU 内部架构 (Inside a GPU)

GPU 是一个针对吞吐量（Throughput）而非延迟（Latency）优化的海量并行处理器。

### 2.1 计算单元与 FLOPs (Compute Units and FLOPs)

*   **基本单元**:
    *   **SM (Streaming Multiprocessor)**: 独立的处理单元。H100 (SXM5) 拥有 **132 个 SM**。
    *   **Warps**: 每个 SM 并行执行 32 个线程的组。
    *   **Tensor Cores**: 专为矩阵乘法设计的核心，是 Transformer 训练的动力源。

*   **精度与理论峰值 (H100)**:
    精度越低，吞吐越高。FP8 相比 BF16 理论上有 4 倍提升。
    *   **FP64**: 34 TFLOPs
    *   **FP32**: 67 TFLOPs
    *   **TF32**: ~495 TFLOPs (Dense) / 989 TFLOPs (Sparse)
    *   **BF16/FP16**: **990 TFLOPs**
    *   **FP8**: **3,960 TFLOPs**

*   **实测性能 vs. 理论峰值**:
    通过 `SemiAnalysis GEMM benchmark` 测试 (基于 Llama 70B 的矩阵形状)：
    *   **FP64**: 达成率 74-84%。
    *   **BF16**: 达成率 **72-77%** (714-758 TFLOPs)。这是 Kernel 层面的上限。
    *   **FP8**: 达成率 **31-37%** (1210-1457 TFLOPs)。
        *   *注意*: FP8 利用率低是因为计算太快，导致受限于内存带宽 (**Memory-bound**)。
        *   *Kernel 选择至关重要*: `torch._scaled_mm` 比 Transformer Engine 的 `TE.Linear` 快 2-3 倍。

*   **MFU (Model FLOPs Utilization)**:
    *   定义: 有效模型计算 FLOPs / 理论峰值 FLOPs。
    *   **SOTA 参考值**:
        *   Llama 3 405B: **38-41%**
        *   DeepSeek-V3: **20-30%** (受限于 MoE 通信)
        *   SmolLM3: **~30%**
    *   结论: 实际训练中，能达到理论峰值的 30-50% 已是非常优秀的水平。

*   **Compute Capability (计算能力)**:
    *   必须确保 Kernel 针对正确的 GPU 架构编译。例如 H100 是 **SM90**。如果 PyTorch 错误地选择了 SM75 (Turing) 的 Kernel，性能会大幅下降。
    *   *检查命令*: `nvidia-smi --query-gpu=compute_cap`

### 2.2 显存层级 (Memory Hierarchy)

现代 AI 训练通常是 **Memory-bound** 的，瓶颈在于移动数据而非计算数据。

*   **层级结构 (由快到慢)**:
    1.  **Registers (寄存器)**: 最快 (~100 TB/s/SM)，紧邻计算单元。
    2.  **L1 Cache / Shared Memory (SMEM)**: 每个 SM 独享，H100 上每 SM 256KB (~31 TB/s/SM)。
    3.  **L2 Cache**: 所有 SM 共享，H100 上 50MB (~13 TB/s)。
    4.  **HBM (High Bandwidth Memory)**: 主存，最慢但最大。H100 使用 HBM3，理论带宽 **3.35 TB/s**。

*   **优化核心思想**:
    *   **Operator Fusion (算子融合)**: 如 **Flash Attention**。
    *   原理: 将多个操作合并，中间结果保留在 SRAM (L1/Shared) 中，避免频繁读写慢速的 HBM。
    *   Flash Attention 将 HBM 访问从 $O(N^2)$ 降低到 $O(N)$。

*   **带宽实测 (NVBandwidth)**:
    *   使用 `nvbandwidth` 工具测试。
    *   小包数据受限于延迟 (Latency-bound)。
    *   大包数据 (>1MB) 达到稳定带宽 **~3 TB/s** (双向 1.5TB/s 读 + 1.5TB/s 写)，接近理论值。

*   **Roofline Model**:
    *   用于可视化 Kernel 性能瓶颈。
    *   **Memory-bound 区域**: 斜线下方。增加算力无效，需减少内存访问。
    *   **Compute-bound 区域**: 水平线下方。需优化算法或利用 Tensor Cores。

---

## 3. GPU 外部通信 (Outside a GPU)

GPU 不会孤立工作，必须通过四种链路与外界通信。理解这些链路的带宽级差至关重要。

### 3.1 CPU-to-GPU 通信
*   **物理链路**: **PCIe Gen4 x8** (AWS P5 实例拓扑)。
    *   CPU -> PCIe Switch (Gen4 x8, **15.75 GB/s**) -> GPU (Gen5 x16, 63 GB/s)。
    *   **瓶颈**: 第一跳的 PCIe Gen4 x8，实测带宽约 **14.2 GB/s**。
*   **延迟**:
    *   实测往返延迟约 **1.4 μs**。
    *   影响: Kernel Launch Overhead。如果大量发射小 Kernel，CPU 调度会成为瓶颈。
*   **优化方案**:
    *   **CUDA Graphs**: 将多个 Kernel 录制为图，一次性发射，消除 CPU 调度开销。
    *   **Grace Hopper**: 使用 NVLink-C2C 替代 PCIe，带宽提升至 900 GB/s。
*   **NUMA Affinity**:
    *   多 Socket CPU 系统中，进程必须绑定在与 GPU 直连的 CPU Socket (NUMA node) 上。
    *   跨 NUMA 访问会导致延迟增加 3 倍以上。

### 3.2 GPU-to-GPU (Intranode / 节点内)
同一台服务器内的 8 张 GPU 通信。

*   **三种路径对比**:
    1.  **Via CPU (P2P Disable)**: 经过 PCIe 和 CPU 内存。带宽仅 **~3 GB/s** (极慢，还会阻塞 CPU)。
    2.  **Via EFA (GPUDirect RDMA)**: 经过 PCIe Switch 和网卡。带宽约 **38 GB/s**。
    3.  **Via NVLink (推荐)**: GPU 直连。H100 NVLink 4.0 理论带宽 **900 GB/s**。

*   **NVLink 性能实测**:
    *   **P2P 带宽**: 实测 **786 GB/s** (双向)，是 EFA 的 18 倍。
    *   **All-Reduce (NVLS 加速)**: 利用 NVSwitch 的硬件加速 (SHARP)，实测带宽达 **480 GB/s** (甚至超过单向理论值)。
    *   **All-to-All**: 无硬件加速，实测带宽约 **340 GB/s**。

### 3.3 GPU-to-GPU (Internode / 节点间)
跨服务器通信，决定了集群扩展性。

*   **网络技术**:
    *   **EFA (Elastic Fabric Adapter)**: AWS 的定制网络，支持 OS-bypass 和 GPUDirect RDMA。
    *   **带宽**: 400 GB/s (3200 Gbps) 聚合带宽 (8 GPU x 4 NICs x 100 Gbps)。

*   **扩展性实测 (Scaling Behavior)**:
    *   **All-Reduce**:
        *   单节点: 480 GB/s。
        *   跨节点 (2-16节点): 稳定在 **320-350 GB/s**。
        *   *结论*: 扩展性极好 (对数级)，适合 **Data Parallelism**。
    *   **All-to-All**:
        *   单节点: 344 GB/s。
        *   跨节点: 骤降至 **45-58 GB/s**。
        *   延迟: 从 7.6μs (单节点) 激增至 **621μs** (16节点)。
        *   *结论*: 扩展性差，严重限制 **MoE** (Mixture of Experts) 训练。

*   **MoE 优化**:
    *   **NVSHMEM**: 相比 MPI/NCCL，支持 GPU 发起的异步通信，小包吞吐提升 9.5 倍，适合 MoE 的细粒度通信。

*   **故障排查 (Troubleshooting)**:
    *   检查库版本 (NCCL, EFA, CUDA)。
    *   检查 CPU Affinity (避免跨 NUMA)。
    *   检查网络拓扑 (使用 `Instance Topology API` 确保实例位于同一交换机下)。

### 3.4 GPU-to-Storage 通信
存储性能直接影响 Dataloader 和 Checkpointing。

*   **存储分层与实测 (Throughput / IOPS)**:
    1.  **Local NVMe RAID (/scratch)**:
        *   配置: 8 x 3.5TB NVMe RAID 0。
        *   吞吐: **26.59 GiB/s**。
        *   IOPS: **337k**。
        *   *评价*: 性能之王，最适合 Checkpoint 和热数据。
    2.  **WekaFS (/fsx)**:
        *   吞吐: 4.21 GiB/s。
        *   IOPS: 51k。
        *   *评价*: 均衡，适合共享数据集。
    3.  **EBS / FSx Lustre**:
        *   吞吐: ~1.1 GiB/s。
        *   IOPS: EBS 极低 (730)，Lustre 较好 (17k)。

*   **GPUDirect Storage (GDS)**:
    *   允许 GPU 直接读取 NVMe，绕过 CPU 内存拷贝 (Bounce Buffer)。
    *   能显著降低延迟并提升 IOPS。

---

## 4. 构建弹性系统 (Building Resilient Systems)

### 4.1 节点健康监控与热节流
*   **工具**:
    *   **DCGM Diagnostics**: NVIDIA 官方工具 (推荐运行 r3/r4 级别测试)。
    *   **GPU Fryer**: 内部压力测试工具。
*   **热节流 (Thermal Throttling)**:
    *   现象: GPU 温度过高自动降频。
    *   影响: **木桶效应**。SmolLM3 案例中，单个节点热节流导致整个集群的 All-Reduce 带宽从 350 GB/s 跌至 100 GB/s。
    *   监控: 关注 `DCGM_FI_DEV_CLOCK_THROTTLE_REASONS` 指标。

### 4.2 Checkpoint 管理
*   **痛点**: 24天训练产生 144 个 Checkpoint，存储压力大。
*   **策略**:
    *   **异步保存**: 避免阻塞训练。
    *   **S3 Offload**: 本地只保留最新 Checkpoint，其余上传 S3。
    *   **自动化 Resume**: Slurm 脚本中使用 `SBATCH --requeue`，任务失败自动从最新 Checkpoint 重启。
*   **教训**: 不要把 `rm -rf` 写在生产脚本里！(SmolLM 团队曾因此误删 Checkpoint)。

### 4.3 自动化评估 (Automated Evals)
*   **原则**: 永远不要手动跑 Eval。
*   **实践**: 使用 `LightEval` 配合 Nanotron，每个 Checkpoint 保存后自动触发 Eval Job，结果推送到 Weights & Biases。

---

## 5. 优化训练吞吐 (Optimizing Training Throughput)

### 5.1 算力估算 (Sizing)
如何决定需要多少张 GPU？

$$ \text{GPU count} = \frac{\text{Total FLOPs required}}{\text{Per-GPU throughput} \times \text{Target training time}} $$

*   **SmolLM3 计算案例**:
    *   模型: 3B 参数。
    *   Tokens: 11 Trillion。
    *   Total FLOPs: $6 \times 3B \times 11T \approx 1.98 \times 10^{23}$。
    *   目标时间: 4 周。
    *   **关键假设**: **MFU = 30%** (而非 100%)。
    *   有效吞吐: $720 \text{ TFLOPs} \times 0.3 = 216 \text{ TFLOPs}$。
    *   结果: 需要 **~380 张 H100**。实际使用了 384 张。

### 5.2 Amdahl's Law (阿姆达尔定律)
*   **反直觉**: 加 GPU 不一定变快。
*   **原因**: 串行部分 (主要是通信) 限制了加速上限。
*   随着 GPU 增加，通信占比通常会增加 (All-Reduce 参与者变多，网络拥塞)。

### 5.3 并行策略选择框架 (The 3-Step Framework)

**Step 1: Fit in Memory (塞进显存)**
*   使用工具: `nanotron.predict_memory`。
*   SmolLM3 (3B) 显存占用峰值 74GB (接近 H100 80GB 上限)。
*   决策: 需要并行策略来降低单卡显存压力。

**Step 2: Achieve Target Batch Size (达到目标 Batch Size)**
*   目标 GBS: 2M tokens。
*   公式: $\text{GBS} = \text{DP} \times \text{MBS} \times \text{GRAD\_ACC} \times \text{SEQLEN}$。
*   硬件约束: $\text{DP} \times \text{TP} \times \text{PP} = 384$。

**Step 3: Optimize Throughput (优化吞吐)**
*   **核心依据**: 匹配硬件拓扑带宽。
    *   **节点内 (NVLink 900 GB/s)**: 适合高通信量的 **TP (Tensor Parallelism)**。
    *   **节点间 (EFA 50 GB/s)**: 适合低通信量的 **DP (Data Parallelism)** 或 **PP (Pipeline Parallelism)**。
*   **SmolLM3 最终配置**:
    *   **DP = 192**: 利用 EFA 进行梯度同步 (ZeRO-0, 避免 ZeRO-3 的额外通信)。
    *   **TP = 2**: 利用 NVLink 进行层内切分。
    *   **PP = 0**: 避免 Pipeline Bubble (对于小模型 PP 开销大于收益)。
    *   **MBS = 3**: 平衡显存占用与计算效率。

---

## 6. 总结与建议
1.  **验证一切**: 不要相信标称参数。实测带宽 (nvbandwidth, nccl-tests) 和 FLOPs。
2.  **监控一切**: 温度、电压、时钟频率、网络带宽。使用 Grafana 面板。
3.  **自动化一切**: 故障恢复、Checkpoint、评估。
4.  **从小开始**: 在大规模训练前，先在小规模节点上验证并行策略和超参。
