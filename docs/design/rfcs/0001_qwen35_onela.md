# RFC：vLLM-GR 中 Qwen3.5-0.8B 的 OneLA 解码方案

- 状态：草案，欢迎反馈
- 日期：2026-12-24
- 参考论文：*OneLA: Scaling Linear-Attention Decoding to Large Beams in Generative Recommendation*（arXiv:2609.12399v1）

## 动机

Qwen3.5 是混合架构模型：大部分层使用 Gated DeltaNet（GDN）线性注意力，每四层有一个 full attention 层。生成式推荐需要大 Beam 解码，一个 prompt 在每一步 Decode 可能维持数百个活跃 Beam。如果为每个 Beam 物化完整的 GDN 递推状态，每个 request 需要 `O(W * d_v * d_k)` 的持久状态；同时 Beam 选择会对 Beam 重排或复制，导致状态必须被复制、重建或重算。

当前 vLLM-GR 假设模型是均匀的 full-attention decoder：

- 启动校验拒绝 hybrid 模型；
- persistent GR 要求只有一个均匀 KV cache group，且所有层都使用 `BeamAttentionImpl`；
- Beam Decode 只管理共享 prompt KV 和每 Beam 的 suffix KV，并在每次选择后重排 suffix KV。

OneLA 针对 GDN 的递推状态问题：同一 request 的所有 Beam 共享一份 post-prefill 状态 `S_ctx`，每个 Beam 的分叉历史用紧凑、只追加的 GDN Transition Record（GTR）表示，Decode 每步只对当前真正需要的两个投影做 replay。本 RFC 定义如何在 vLLM-GR 中为 CUDA 上的 Qwen3.5-0.8B 实现该方案。

## 范围

第一期实现包含：

- Qwen3.5-0.8B dense（`qwen3_5_text`），纯文本路径。
- 仅 CUDA。
- 目标运行时为 vLLM 0.36.0rc1（仓库当前 pin 为 `0.36.0rc0`；rc1 只包含无关的 KV、warmup 和 CI 修复）。
- Prefill 使用原生 vLLM 的计算与 KV / Mamba cache 管理。
- Decode 使用 OneLA：共享 prompt state、只追加 GTR 和 ancestry。
- 分支感知的因果卷积历史（下文的方案 B）。

第一期不包含：

- Qwen3.5 MoE、其他模型尺寸、Ascend NPU。
- MTP / speculative decoding、LoRA、量化、KV transfer 和多模态包装。
- sliced / transposed / streaming LM head 优化。在精度确认前，Decode 使用模型原生 `compute_logits`。

## Qwen3.5-0.8B 模型几何

以下几何来自 Qwen3.5-0.8B 配置，启动时仍需根据实际加载的模型和 cache spec 重新校验。

| 项 | 值 |
| --- | --- |
| 层数 | 24 |
| 层类型 | 每 4 层为 3 个 GDN 层 + 1 个 full attention 层；full attention 位于 3、7、11、15、19、23，GDN 为其余 18 层 |
| Full attention | 8 个 query heads、2 个 KV heads、head size 256 |
| GDN | 16 个 key heads、16 个 value heads、K = V = 128、卷积宽度 4 |
| Hidden / intermediate size | 1024 / 3584 |
| GDN 递推状态 | FP32 `[16, 128, 128]`，每层每个 request slot |
| GDN 卷积状态 | `[6144, 3]`（6144 = 2 × 16 × 128 + 16 × 128）；布局可能转置 |
| 卷积输入 | 卷积前的 raw mixed QKV，宽度 4 的 depthwise causal conv，后接 SiLU |

在 vLLM 0.36 中，文本模型为 `vllm/models/qwen3_5/nvidia/model.py` 里的 `Qwen3_5ForCausalLM`，声明了 `HasInnerState`、`IsHybrid` 和 `SupportsReplaySSM`。GDN 层位于 `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`，使用 `GDNAttentionBackend` 和 `MambaSpec` KV cache group。上游 ReplaySSM（`vllm/config/cache.py`）按 request 跟踪状态，不会在 Beam 之间共享 replay 历史。

## 方案设计

### 架构总览

```mermaid
flowchart LR
    P["Prompt tokens"] --> N["Native vLLM Prefill<br/>GDN kernels + full-attention KV"]
    N --> SNAP["Per-request snapshot<br/>S_ctx + 3-frame conv tail"]
    N --> KV["Shared prompt KV pages"]
    SNAP --> STORE["GR session storage"]
    KV --> STORE
    STORE --> ATT["Full-attention layers<br/>shared prefix + suffix pool"]
    STORE --> GDN["GDN layers<br/>OneLA replay"]
    GDN --> OUT["GDN output + append GTR and raw QKV"]
    ATT --> LOGITS["Logits and candidate scoring"]
    OUT --> LOGITS
    LOGITS --> SEL["Beam selection"]
    SEL --> ANC["Update ancestry only"]
    ANC --> ATT
    ANC --> GDN
    classDef shared fill:#d9f2d9,stroke:#2e7d32;
    classDef work fill:#ffe0b2,stroke:#ef6c00;
    classDef state fill:#f8bbd0,stroke:#c2185b;
    classDef output fill:#b2ebf2,stroke:#00838f;
    class P,KV shared;
    class N,ATT,GDN,SEL work;
    class SNAP,STORE,ANC state;
    class OUT,LOGITS output;
```

| 颜色 | 含义 |
| --- | --- |
| 绿色 | 共享输入：prompt tokens、共享 prompt KV pages。 |
| 橙色 | 计算：Prefill、attention 层、GDN replay、Beam 选择。 |
| 粉色 | 持久状态：快照、GR session storage、ancestry 元数据。 |
| 青色 | 输出：GDN 输出、logits 与候选分数。 |

### OneLA 概述

OneLA 用三个部分表示每个 Beam 的递推状态：

1. **共享上下文状态。** 每个 request、每个 GDN 层在 Prefill 后保存一份 `S_ctx`，包含 prompt 尾部。
2. **GTR 与投影 replay。** GDN 单步可写为 `S_t = alpha_t * S_{t-1} + delta_t * k_t^T`。OneLA 保存 `(alpha_t, delta_t, k_t)`，而不是完整 `d_v * d_k` 矩阵。Decode 时直接沿祖先 GTR 链对当前步真正需要的两个投影 `S q_t` 和 `S k_t` 做 replay，不物化中间状态矩阵，也不回写完整状态。每条记录开销为 `O(d_v + d_k)`，而不是 `O(d_v * d_k)`。
3. **Ancestry 索引。** Beam 选择、重排和 fan-out 只改变 Beam 引用的记录，记录始终以只追加方式留在原物理槽位，不搬移、不复制。

与 vLLM-GR 的对应关系：

- `BeamSearchState` 已经保存 `parent_ids` 和 `history_parent_ids`，长度为 n 的记录引用 `history[n - 2, parent]`，这正是 OneLA 需要的 Beam 祖先关系。
- GR Decode 已有共享 prompt KV 加每 Beam suffix 的结构。引入 OneLA 后，GDN 层不再参与 suffix KV 重排，只更新 ancestry 映射。
- GR batch 最多 8 个 prompt，SID 输出较短（参考负载为 3~7 步），符合 OneLA 对 replay 深度的假设。

### Prefill 与交接

Prefill 保持原生：

- GDN 层继续使用原生 vLLM GDN Prefill kernel 和 `MambaSpec` 状态组，不引入新的 Prefill kernel。
- Full attention 层保留现有 GR prompt KV 路径。
- 在 Prefill → Decode 交界处，对每个 request、每个 GDN 层只做一次快照：
    - 从原生 Mamba state slot 读取递推状态 `S_ctx`（FP32 `[16, 128, 128]`），按 OneLA 格式打包；
    - 复制原生卷积窗口（3 帧 raw pre-conv QKV）。

交接后，Decode 不再读写原生 Mamba state slot。原因有两点：原生 packed GDN Decode 会原地更新状态，多个 sibling Beam 共享同一个 state index 会互相污染；原生 state slot 的生命周期绑定原生 request，而 GR session 需要独立的 Decode 生命周期。

### Prefill 交接与 Decode 时序

```mermaid
sequenceDiagram
    autonumber
    participant E as EngineCore and Scheduler
    participant W as GR Worker
    participant M as Native vLLM model
    participant G as GDN OneLA owner
    participant B as Beam state
    E->>W: Dispatch prompt batch
    W->>M: Native Prefill forward
    M-->>W: Hidden rows and GDN state slot indices
    W->>G: Snapshot S_ctx and 3-frame conv tail
    W->>B: Initialize beam ancestry and first candidates
    loop Each Decode step
        E->>W: Dispatch W beam rows
        W->>M: Forward full-attention and GDN layers
        M->>G: GDN layer Decode call
        G->>G: Conv history and projection replay, append GTR and raw QKV
        G-->>M: GDN output
        M-->>W: Logits
        W->>B: Candidate scoring, constraints and beam selection
        B-->>G: Selected parent indices
        G->>G: Update ancestry only
    end
```

### Decode 数据流

每个 request、每个 GDN 层维护：

| 数据 | 内容 | 生命周期 |
| --- | --- | --- |
| `S_ctx` | Prefill 后的递推状态，按 OneLA 格式打包 | 整个 session |
| Prompt 卷积尾部 | Prefill 后的 3 帧 raw pre-conv 向量 | 整个 session |
| GTR log | 每步每 Beam 一条 `(alpha, delta, k)`；参考实现每层每 Beam 约 4128 个 BF16 值 | 全部 step，只追加 |
| Raw QKV log | 每步每 Beam 一条 raw pre-conv 向量（6144 个 BF16 值，12 KiB） | 最近 3~4 步 ring |
| Ancestry | 现有 GR parent history 或紧凑祖先槽位表 | 每次 Beam 选择后更新 |

每个 Decode 步：

1. Full attention 层沿用现有共享 prefix、suffix pool 和 cascade attention 路径。
2. GDN 层：
   - 读取 `S_ctx` 和该 Beam 祖先链上的 GTR；
   - 对当前 query/key 做投影 replay，得到 `S_{t-1} q_t` 和 `S_{t-1} k_t`；
   - 按 ancestry 回放最近最多 3 帧 raw QKV（不足时接 prompt conv tail），做 width-4 depthwise conv 和 SiLU；
   - 计算当前步的 `alpha_t`、`delta_t` 和输出 `o_t`，并追加当前 GTR 与 raw QKV 记录；
   - 不物化任何 per-beam 递推状态矩阵。
3. Beam 选择只更新 ancestry 映射，不搬移、不复制 GTR 和 raw QKV 记录。

### Conv State 处理

因果卷积依赖最近 3 个 **卷积前** mixed QKV 向量。卷积后的 QKV 无法反推该窗口，因此设计选择保存每步每 Beam 的 raw 向量，而不是维护每 Beam 卷积状态。

```mermaid
flowchart LR
    P["Prompt conv tail<br/>3 raw pre-conv frames"] --> W["Convolution window<br/>raw_{t-3} .. raw_t"]
    H["Last 3 ancestral raw records"] --> W
    C["Current raw QKV"] --> W
    W --> K["Width-4 depthwise conv + SiLU"]
    K --> QKV["q, k, v"]
    classDef shared fill:#d9f2d9,stroke:#2e7d32;
    classDef state fill:#f8bbd0,stroke:#c2185b;
    classDef work fill:#ffe0b2,stroke:#ef6c00;
    classDef output fill:#b2ebf2,stroke:#00838f;
    class P shared;
    class H,C,W state;
    class K work;
    class QKV output;
```

| 颜色 | 含义 |
| --- | --- |
| 绿色 | 来自 prompt 的卷积尾部。 |
| 粉色 | raw 卷积前历史和当前卷积窗口。 |
| 橙色 | depthwise 卷积与 SiLU。 |
| 青色 | 送入 GDN 当前步的卷积后 QKV。 |

| 维度 | 每 Beam 保存卷积状态 + 重排 | 只追加 raw history + ancestry（采用） |
| --- | --- | --- |
| 每层每 Beam 持久状态 | 3 × 6144 BF16 = 36 KiB | 每步一条 12 KiB raw 记录，保留最近 3~4 步 |
| W = 256、18 层容量 | 约 162 MiB / request | 约 162 MiB / request |
| W = 256 每步写入 | 约 162 MiB 加 reorder 读 | 约 54 MiB，无 reorder |
| Beam fan-out | 复制或散射状态 | 只追加当前行，子 Beam 通过 ancestry 读取 |
| 与 OneLA 一致性 | 重新引入 per-beam 状态搬移 | 完全只追加，与 GTR 共享 ancestry |
| Kernel 逻辑 | 直接读 3 帧状态 | gather 3 帧祖先记录再卷积；回放深度固定为 3 |

具体处理流程：

1. **Prefill 交接。** 原生 vLLM Prefill 的 `conv_state` 本身是最近 3 帧 raw pre-conv QKV，形状约 `[6144, 3]`。Prefill 结束后，每个 request、每个 GDN 层复制一份到 GR session storage，作为 prompt conv tail，只复制一次。
2. **Decode 每步。** GDN 层计算 `in_proj_qkvz` 后、进入卷积前拿到当前 token 的 raw mixed QKV（6144 通道）。当前步的卷积窗口 = prompt conv tail（深度不足 3 时）+ 沿 ancestry 找到的最近最多 3 条 raw 记录。对窗口做 width-4 depthwise causal conv（含 bias），再 SiLU，得到当前步 q/k/v 输入。当前 raw QKV 向量追加到 `[layer, step, row, 6144]` 记录，BF16，12 KiB / 层 / Beam / step。
3. **不做 per-beam 状态更新和搬移。** Beam 选择只更新 ancestry；raw 记录保留最近 3 步（实现上可用 3~4 槽 ring，便于当前步写入和最近 3 步读取），GTR 保留全部 step。
4. **多 prompt batch。** 按 request 划分独立的 `S_ctx`、GTR log 和 raw ring 区域；inactive 行不写、不 replay。
5. **数值与边界。** raw 记录按原生卷积输入 BF16 保存；卷积、SiLU 和 GDN 的舍入顺序需针对 vLLM 0.36 重新对齐（参考实现针对 0.34）。需要覆盖 prompt 长度小于 3、Decode 第 0/1/2 步窗口不足、inactive Beam mask 等情况。图执行时 raw ring 地址固定，祖先表通过设备张量传入，不在 host 侧读取 replay 深度。

### Full Attention 处理

Qwen3.5-0.8B 只有 6 层 full attention（索引 3、7、11、15、19、23），这部分完全复用 GR 现有 Beam Attention 路径，不需要新的 attention 算法：

- 共享 prompt 的 paged KV + 每 Beam 的 suffix KV pool + cascade attention；
- Beam 选择后继续对 full attention 的 suffix KV 做 `select_unshared_kv` 重排；
- 几何为 8 Q heads、2 KV heads、head_dim 256、无 sliding window、BF16，现有 `BeamAttentionImpl` 支持；
- 平台 attention 选择上，`CUSTOM` 只覆盖这 6 个 full attention 层，GDN 层保留原生 `GDNAttentionBackend`，并在 `initialize_gr_attention` / Worker 校验里按层类型分开处理。

### Full Attention 的调度适配

Qwen3.5 在 vLLM 中会创建两个 KV cache group：

- 1 个 `FullAttentionSpec` group：6 个 full attention 层；
- 1 个 `MambaSpec` group：18 个 GDN 层。

当前 GR 调度器假设只有一个 KV group，主要阻塞点：

- `vllm_gr/v1/core/sched/beam_async_scheduler.py`：`manager.num_kv_cache_groups != 1` 直接报错；准入和容量计算按单 group 处理；
- `vllm_gr/v1/beam/dispatch.py`：`kv_blocks` 一行对应一个 request 的单 group block table；
- `vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py`：要求单 KV group，且所有层都是 `BeamAttentionImpl`。

需要做的调度适配：

1. **放开 hybrid 准入。** 只对精确匹配的 Qwen3.5-0.8B OneLA 路径允许 `num_kv_cache_groups > 1`，其他 hybrid 模型继续拒绝；同时要求 fresh Prefill、关闭 prefix caching、无 User KV。
2. **明确 dense / full-attention group。** 用 `dense_group_index` 从 KV groups 中选出唯一的 `FullAttentionSpec` group：
   - 现有 `kv_blocks[request][block]` 调度/传输契约继续只承载 full attention group 的 block table；
   - GR Beam Decode 的 prefix/suffix block 计算只作用于该 group；
   - 原生 Prefill 仍接收所有 group 的 metadata。
3. **Mamba group 的分配与生命周期。**
   - 首次 Prefill 使用 vLLM 原生 hybrid coordinator 计算所有 group 的 block 分配（参考实现调用 `manager.coordinator.get_num_blocks_to_allocate`），处理 retained pages、watermark 和 rollback。
   - Prefill forward 期间从 GDN metadata 捕获 `non_spec_state_indices_tensor` 等 state slot 映射；在 OneLA 快照完成前，调度器保留所有 group 的 lease。
   - 快照完成后，Decode 不再依赖原生 mamba state slot；GDN 不参与 Decode 阶段的 KV block 调度和 reorder；原生 mamba 状态按正常生命周期释放。
4. **Decode 调度基本不变。**
   - Full attention 层继续走现有 prefix + suffix pool 调度和 `step_complete` 重排；
   - GDN 层只做 OneLA replay 和记录追加，不申请 Decode KV block，不参与 KV reorder；
   - Beam selection、候选评分、约束和动态宽度等调度逻辑本身不需要重写，主要是跳过 GDN 层并正确选择 dense group。
5. **Worker 侧校验。**
   - 允许 full-attention + mamba 多 group；
   - 只对 full attention 层检查 `BeamAttentionImpl`、sliding window、KV dtype 等；
   - 对 GDN 层检查 `GDNAttentionBackend`、state shape/dtype、conv 宽度等；
   - 确认 full attention group 的 block size、层数和 OneLA 存储参数匹配。

总结：Full attention 的计算和 attention 调度复用现有 GR 路径；调度层需要改的是 hybrid 多 KV group 的准入、分配、lease/释放和 dense group 选择，以及把 GDN 从 Decode KV reorder 中摘出去。

### 存储与生命周期

- OneLA 存储由 GR session 持有，不使用原生 Mamba cache。
- 一个 batch 可包含多个 prompt，每个 request 拥有独立的 `S_ctx`、GTR log 和 raw ring 区域。
- 首期可限制 `max_new_tokens`，raw 记录使用固定 step ring；需要长输出时再增加分层 overflow 分配。
- GTR 记录保留全部 step，因为投影 replay 需要遍历完整祖先链；raw 记录只保留最近 3 步。

## 详细设计

### 状态布局与容量

所有 OneLA 存储由 GR session 持有，按 request 划分，支持最多 8 个 prompt 的 batch 独立执行。

| 缓冲区 | 每 request 布局 | Dtype | 每层每 Beam 大小 |
| --- | --- | --- | --- |
| `S_ctx` | `[layers, 16, 128, 128]`，打包为高、低两个 BF16 平面 | BF16 pair | 每个 request 槽 64 KiB |
| Prompt 卷积尾部 | `[layers, 6144, 3]`，从原生 `conv_state` 复制 | BF16 | 每 request 一次 |
| GTR log | `[layers, steps, rows, 16, (1 + 128 + 128)]`；每层每 Beam 约 4128 个 BF16 值 | BF16 | 每步约 8 KiB |
| Raw QKV ring | `[layers, ring, rows, 6144]` | BF16 | 每步 12 KiB，保留 3~4 步 |
| Ancestry | 现有 parent history 或保留步的紧凑槽位表 | int32 | 小型元数据 |

容量说明：

- `S_ctx` 每个 request、每个 GDN 层只有一份 FP32 状态。打包成两个 BF16 平面可以保持 prompt 快照紧凑，同时保留长 prompt 需要的低位信息。
- GTR 记录只追加，并保留全部 Decode step，因为投影 replay 需要遍历完整祖先链。
- Raw QKV 记录只读取最近 3 帧祖先数据，因此首期可使用固定 ring；长输出需求出现后再增加分层 overflow。
- 行掩码区分活跃 Beam；inactive 行不写也不 replay。

### Replay 数学

对单个 request、GDN 层和 value head，当前步的 query 为 `q_t`、key 为 `k_t`、value 为 `v_t`，计算过程如下：

1. 按模型的 L2 norm 和 epsilon 归一化 `q_t` 和 `k_t`，将 `q_t` 乘以 `1 / sqrt(d_k)`；对 raw QKV 帧 `raw_{t-3..t}` 做 width-4 因果卷积后接 SiLU。
2. 用共享状态初始化两个投影累加器：`u_q = S_ctx q_t`，`u_k = S_ctx k_t`。
3. 按从旧到新的顺序遍历祖先 GTR。对每条记录 `r_j = (alpha_j, delta_j, k_j)`：
   `u_q = alpha_j * u_q + delta_j * (k_j^T q_t)`，
   `u_k = alpha_j * u_k + delta_j * (k_j^T k_t)`。
4. 计算当前转移和输出：
   `delta_t = beta_t * (v_t - alpha_t * u_k)`，
   `o_t = alpha_t * u_q + delta_t * (k_t^T q_t)`。
5. 将 `r_t = (alpha_t, delta_t, k_t)` 追加到 GTR log，将当前 raw QKV 向量追加到 raw ring。

```mermaid
flowchart LR
    S["S_ctx"] --> UQ["u_q = S_ctx q_t"]
    S --> UK["u_k = S_ctx k_t"]
    R["Ancestral GTRs<br/>r_0 ... r_{t-1}"] --> RQ["Replay onto u_q<br/>alpha_j u_q + delta_j (k_j^T q_t)"]
    R --> RK["Replay onto u_k<br/>alpha_j u_k + delta_j (k_j^T k_t)"]
    UQ --> RQ
    UK --> RK
    RQ --> O["delta_t and o_t"]
    RK --> O
    O --> APP["Append r_t = (alpha_t, delta_t, k_t)"]
    classDef shared fill:#d9f2d9,stroke:#2e7d32;
    classDef work fill:#ffe0b2,stroke:#ef6c00;
    classDef state fill:#f8bbd0,stroke:#c2185b;
    classDef output fill:#b2ebf2,stroke:#00838f;
    class S shared;
    class RQ,RK work;
    class R,APP state;
    class UQ,UK,O output;
```

| 颜色 | 含义 |
| --- | --- |
| 绿色 | 共享的 prompt 派生状态。 |
| 橙色 | 投影 replay 计算。 |
| 粉色 | 只追加的 transition 记录。 |
| 青色 | 投影累加器和当前输出。 |

Kernel 必须匹配原生 GDN 门控算术和舍入顺序。Ordered replay 先按原生运算顺序实现；projection 和 compact replay 是同一数学的性能变体。

### Prefill 交接协议

1. 对全部 request group 运行原生 vLLM Prefill forward。forward 期间在 GDN metadata 仍有效时捕获原生 GDN state slot 索引，并应用与采样 logits 行相同的 request 排列。
2. Prefill 完成后，对每个 request、每个 GDN 层：
   - 从原生递推状态 slot 读取 `S_ctx` 并打包；
   - 从原生 `conv_state` 复制 3 帧卷积窗口。
3. 将每个 GDN 层名绑定到对应的 OneLA owner。此后 Decode 不再读写原生 state slot，原生 slot 可按其正常生命周期处理。

交接处校验实际层数、层类型、state shape、dtype 和 cache group 布局；不支持的布局在写入任何状态前拒绝。

### Decode 步骤顺序与 Ancestry

```mermaid
flowchart LR
    S0["S_ctx shared prompt state"]
    subgraph LOG["Append-only GTR and raw records"]
        R00["step 0 row 0"]
        R01["step 0 row 1"]
        R10["step 1 row 0<br/>parent = step 0 row 0"]
        R11["step 1 row 1<br/>parent = step 0 row 0"]
        R12["step 1 row 2<br/>parent = step 0 row 1"]
    end
    S0 --> R00
    S0 --> R01
    R00 --> R10
    R00 --> R11
    R01 --> R12
    R10 -.->|"ancestry lookup"| B["Beam at step 2"]
    R11 -.->|"ancestry lookup"| B
    R12 -.->|"ancestry lookup"| B
    classDef shared fill:#d9f2d9,stroke:#2e7d32;
    classDef state fill:#f8bbd0,stroke:#c2185b;
    classDef output fill:#b2ebf2,stroke:#00838f;
    class S0 shared;
    class R00,R01,R10,R11,R12 state;
    class B output;
```

| 颜色 | 含义 |
| --- | --- |
| 绿色 | 共享的 prompt 派生状态。 |
| 粉色 | 每步每行写一次、不再修改的物理记录。 |
| 青色 | 通过 ancestry 引用记录的逻辑 Beam。 |

fan-out 和复制只改变 ancestry 映射；多个 sibling 行可以引用同一个父记录，无需复制记录本身。

1. 所有 Beam 行通过模型 forward。Full attention 层使用现有共享 prefix 和 suffix pool 路径；GDN 层使用 OneLA replay 并写输出，不物化 per-beam 递推状态。
2. 按现有逻辑执行候选评分、约束和 Beam 选择。
3. 根据选中的父索引更新 ancestry 映射。为活跃行追加当前步的 GTR 和 raw QKV 记录。不重排、不复制任何 GDN 记录。
4. 下一步中，Beam 通过 ancestry 读取 GTR，并通过同一 ancestry 映射 gather 最近 3 帧 raw QKV。

Ancestry 可以直接复用 `history_parent_ids`。如果 kernel 通过 parent history 间接查找代价过高，可以只为保留的 raw 帧预计算紧凑祖先槽位表；该表是派生元数据，不改变记录所有权。

### 多 Prompt Batch 与图执行

- GR batch 最多包含 8 个 prompt。每个 request 拥有独立的 `S_ctx`、GTR log 和 raw ring 区域；Worker 按 request-major 顺序展平行。
- 首个里程碑先使用 eager 执行。数值对齐完成后再做整步 CUDA Graph capture。
- Graph replay 要求 `S_ctx`、GTR、raw ring 和 ancestry buffer 地址固定，replay depth 由设备侧张量提供，祖先表形状固定。不能在 host 侧读取 replay depth。
- 每种支持的 batch size、Beam width 和 replay 模式分别验证图捕获；动态 Beam width 需要单独捕获形状。

### Kernel 结构

融合 GDN Decode kernel 采用 OneLA shared-context 布局：

1. 每个 thread block 负责一个 `B_V` 行 value 维度 tile 和一组 Beam 行。它只加载一次对应的 `S_ctx` tile，并在该 Beam 组内复用。
2. gather 3 帧祖先 raw QKV，做 width-4 depthwise 卷积和 SiLU，并归一化当前 query 和 key。
3. 初始化两个投影累加器，在片上完成祖先 GTR 链 replay。
4. 计算当前转移和输出，写输出，并追加新的 GTR 和 raw 记录。
5. 不物化、不回写任何中间 `d_v * d_k` 状态矩阵。

在启用融合 kernel 之前，保留 ordered torch 或 Triton 参考实现，用于数值测试和 CPU/CI 覆盖。

### 启动校验与配置

Qwen3.5-0.8B OneLA 路径只有在以下条件全部满足时才准入：

- 文本配置为纯文本模式的 `qwen3_5_text`；
- `layer_types` 匹配 6 组“3 个 GDN 层 + 1 个 full attention 层”；
- GDN key/value heads 为 16，K = V = 128，卷积宽度为 4；
- full attention 为 8 个 query heads、2 个 KV heads、head size 256；
- CUDA、BF16、eager 或显式支持的图模式、CUSTOM attention backend、固定 Beam width，且无 prefix caching、LoRA、KV transfer、speculative decoding 或 User KV；
- Worker 在接受 session 前再次校验实际加载的模型、cache groups、state shapes 和 dtypes。

新增配置项：

- replay 模式：`ordered`（默认）、`projection` 或 `compact`；
- `max_new_tokens` 上限或 raw ring 容量；
- 显式 OneLA 开关。

## 代码改动

### 现有阻塞点

| 位置 | 当前行为 | 需要的改动 |
| --- | --- | --- |
| `vllm_gr/config/execution.py` | 拒绝 `is_hybrid` 模型 | 增加 Qwen3.5-0.8B 精确几何校验和 OneLA 准入规则；其他 hybrid 模型继续拒绝 |
| `vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py` | 拒绝 `is_hybrid`；要求单 KV group 且所有层为 `BeamAttentionImpl` | 允许 full-attention + mamba KV groups；分别校验 full attention 层和 GDN 层；Worker 重新校验加载模型和 cache 布局 |
| `vllm_gr/v1/core/sched/beam_async_scheduler.py`、`vllm_gr/v1/beam/dispatch.py` | 假设单 KV group | 显式选择 dense full-attention group；处理 Mamba group 分配、lease、rollback 和释放；dense group 保持 `kv_blocks[request][block]` 形状 |
| `vllm_gr/v1/worker/runner.py`（`initialize_gr_attention`） | 要求所有带 `attn_backend` 的层使用 `BeamAttentionBackend` | 放行 `GDNAttentionBackend` 层，并绑定 GR GDN Decode target |
| `vllm_gr/models/__init__.py`、`vllm_gr/models/qwen3.py` | 仅识别 `qwen3` 和 `qwen3_moe`；投影能力仅 Qwen3 | 增加 `qwen3_5_text` 特征项；对当前模型保持 sliced、transposed 和 streaming head 路径关闭 |
| `vllm_gr/platforms/interface.py`（`get_attn_backend_cls`） | CUSTOM 对所有 attention 层返回 Beam backend | 确认该覆盖只作用于 full attention 层；GDN 层保留原生 backend |
| `vllm_gr/v1/beam/session.py`、`vllm_gr/v1/worker/cuda/beam_state.py` | suffix KV 与 Beam state 重排 | 复用 ancestry；GDN 不参与 KV 重排，改为更新记录 ancestry |
| Attention backend 与 graph capture | 仅面向 full attention | 增加 GDN OneLA metadata、执行和固定地址 graph buffer |

### 新增或扩展模块

| 模块 | 职责 |
| --- | --- |
| `vllm_gr/models/qwen3_5.py` | 模型识别、几何校验、特征项和原生 logits 确认 |
| `vllm_gr/config/execution.py` | 精确能力判断：模型类型、层类型、head 几何、eager/BF16、固定 Beam width |
| GDN Decode 适配层 | 拦截 Qwen GDN Decode 核心并路由到 OneLA，同时保留原生 Prefill |
| OneLA storage | `S_ctx` 快照与打包、GTR 和 raw log 管理、ancestry 路由、ring 与 overflow 策略 |
| OneLA replay ops（`vllm_gr/ops/cuda/`） | ordered / projection / compact replay；融合 shared-context kernel；卷积历史 replay |
| GDN metadata | 每行 request 槽、`S_ctx` 地址、replay depth、祖先表、记录写入位置；与 attention metadata 分离 |
| Graph 支持 | 固定地址 GTR、raw 和 ancestry buffer；设备侧 replay depth；eager 和整步 graph replay |

### 配置与文档

- 按现有配置 schema 增加 replay 模式（ordered、projection、compact）、`max_new_tokens` 或 raw ring 容量，以及 OneLA 准入开关。
- 如果运行时 patch 涉及 vLLM GDN 或 hybrid runner，需要同步更新 `docs/design/runtime_patch_inventory.md` 和 `docs/design/patch_inventory.yaml`。
- 更新配置参考、支持模型矩阵和限制说明。

## 参考实现与移植

项目 fork 中已有一份基于 vLLM 0.34 的 Qwen3.5-0.8B OneLA 实现，应作为移植基线而不是从零重写。其设计与本 RFC 一致：

- 原生 GDN Prefill 产出初始状态；
- 每个 request 每层保存一份 prompt state 快照和卷积窗口；
- Decode 期间按祖先链 replay；
- 卷积窗口使用只追加的 raw pre-conv history；
- 默认 ordered replay，可选 projection 和 compact 模式；
- 支持 eager 执行和 CUDA Graph。

移植到 vLLM 0.36.0rc1 时需要重新验证或适配：

1. Qwen3.5 模型与 GDN 层 API（层名、`forward_cuda`、融合投影和 norm、custom op 调用、`no_compile_layers` 映射）。
2. GDN metadata、Mamba state 布局、state dtype 和 block table 语义。
3. GDN packed Decode 与 ReplaySSM 的算术和舍入顺序。
4. ModelRunner V2、hybrid KV cache manager 和 stage adapter 变化。
5. 应删除而非照搬的 v0.34 特定 workaround。

## 验证与测试

- **CPU / L1**：GTR replay 数学参考测试，覆盖 GQA、fan-out、Beam 重排、输出长度 1、Beam width 1 和 256、非法或空祖先、短 prompt 卷积边界。
- **GPU / L2-L3**：kernel 与 torch 参考对齐；原生 vLLM 与 GR 在 Beam width 1 下逐 token 对齐；GR FullState 与 OneLA 在宽 Beam 下对齐；扫描 head、Beam width 和 batch 形状。
- **Graph / L4**：Prefill graph、整步 Decode graph capture/replay、多 prompt batch、动态 Beam width、长 prompt 短 SID 输出。
- **精度**：FP32 参考误差、BF16 舍入一致性、卷积/SiLU 舍入顺序。
- **性能 / L5**：Decode-forward 加速、持久状态容量、写入量和 DRAM 流量，按项目 benchmark 规范报告。
- 除 OneLA 外，保留 FullState 路径作为回归 oracle。

## 讨论点

1. **Hybrid KV group 归属。** GDN 状态是全程使用原生 `MambaSpec` group 管理，还是 Prefill 使用原生 group、Decode 由 GR 持有状态？本 RFC 建议原生 Prefill 后一次性快照到 GR-owned Decode 存储。请反馈调度器 lease/rollback 语义，以及延长原生 group 生命周期是否更利于分配。
2. **`S_ctx` 精度。** BF16 high/low 打包是否可接受，还是应保持 FP32？需要在内存/带宽和与原生 FP32 状态的一致性之间权衡。
3. **卷积历史上限。** 首期固定 raw ring + 有界 `max_new_tokens` 是否可接受，还是应立即支持分层 overflow？应暴露多大的输出长度上限？
4. **Replay 模式上线顺序。** 首个里程碑只上 ordered replay，还是同时在开关后提供 projection 和 compact？启用 compact 前需要什么精度阈值？
5. **Ancestry 表示。** 直接复用 `history_parent_ids` 是否可接受，还是应始终为最近 3 帧物化紧凑祖先槽位表以简化图 replay？
6. **Graph 范围。** 首个里程碑是否只支持 eager，数值对齐后再加整步 graph capture？首批需要捕获哪些 batch size 和 Beam width？
7. **GDN 拦截点。** 通过 per-forward 层映射拦截 GDN Decode 核心在 vLLM 0.36 上是否稳定，还是应改为显式 GR 模型包装或维护 runtime patch？
8. **多 Prompt Batch 布局。** 每个 prompt 独立存储区域，还是整个 batch 使用一块展平区域？在 Beam width 256 和 1024 下的内存预算需要反馈。
9. **Sliced head 后续。** 后续启用 Qwen3.5 sliced、transposed 或 streaming LM head 需要什么精度和性能证据？
10. **验收阈值。** 与 FP32 FullState oracle 对比的误差阈值如何定（论文报告相对 FP32 FullState 的最大绝对误差为 4.88e-4）？
11. **FullState oracle。** FullState 路径保留为用户可见模式，还是仅作为测试 oracle？
12. **分支与上游化。** 是否先在主仓库 `gdn` 分支实现，以及哪些改动应作为 runtime patch 上游化、哪些留在 vLLM-GR？

## 风险与待确认项

| 风险或待确认项 | 说明 |
| --- | --- |
| 版本升级 | rc0 到 rc1 不涉及这些模块，但仓库 pin 和相关契约仍需更新 |
| Hybrid KV group 改造 | 调度器、分配器和 stage metadata 假设单 KV group；需要验证 scan、session、abort 全生命周期的正确性 |
| GDN 算术顺序 | vLLM 0.36 可能相对 v0.34 改变 packed Decode、ReplaySSM 或融合 norm 顺序，ordered replay 需要重新标定 |
| 数值精度 | `S_ctx` 打包（如 BF16 high + low）影响误差，需定义相对 FP32 的验收阈值 |
| 输出长度上限 | 首期 raw ring 固定，需确定 `max_new_tokens` 上限和溢出行为 |
| 状态生命周期 | 原生 Mamba state slot 在 Prefill 后释放或复用；交接后 Decode 不得再访问 |
| Graph 兼容 | 记录写入地址、可变 replay depth 和多 prompt 布局需满足固定地址 graph 约束 |
| 工作分支 | 计划在主仓库 `gdn` 分支实现，开始前确认 |

## 实施阶段

### P0：环境与版本基线

- 将 `requirements/cuda.txt`、`requirements/npu.txt`、`vllm_gr/platforms/compat.py` 及相关契约测试或 CI resolver 升级到 `0.36.0rc1`。
- 修正运行环境，安装 vLLM 0.36.0rc1；当前环境仍是 vLLM 0.22.1。
- 验收：现有基线和导入检查通过。

### P1：接入骨架

- 放开 hybrid 模型；支持 full-attention + mamba KV group 的调度、分配、释放和 Worker 校验。
- 增加 Qwen3.5-0.8B 精确几何识别；保持原生 `compute_logits`，关闭 sliced head 路径。
- 打通原生 Prefill 和 Prefill → Decode 状态快照。
- 用直白的 FullState 参考路径拦截 GDN Decode，作为正确性 oracle。
- 验收：tiny 或真实 Qwen3.5-0.8B 在 Beam width 1 下与原生 vLLM 逐 token 对齐；多 prompt batch 可运行。

### P2：OneLA 数值基线

- 移植 ordered replay 和分支感知卷积历史（方案 B）。
- 实现 `S_ctx`、GTR、ancestry 和 raw ring 存储与路由。
- 对相同输入和 Beam 决策序列，每步与 FullState 和原生 vLLM 对齐。
- 覆盖输出长度 1~7、Beam width 1/64/128/256、多 prompt、动态宽度、空祖先和短 prompt。
- 验收：精度、显存和带宽报告达到约定阈值。

### P3：性能与图执行

- 增加 projection 和 compact replay 以及融合 shared-context GDN kernel。
- 接入 GR Decode graph：固定 buffer 地址、设备侧 replay depth 和祖先表、整步 capture/replay。
- 测量多 prompt、宽 Beam、长 prompt 短 SID 负载。
- 验收：报告相对 FullState 和 ReplaySSM 的 Decode-forward 加速、状态容量、DRAM 流量和精度。

### P4：配置、文档与回归

- 增加配置项、默认值、启动校验和错误提示。
- 对运行时 patch 更新 patch inventory。
- 添加恰好声明一个 L1-L5 级别且至少一个平台 marker 的测试，`--strict-test-levels` 必须通过。
- 按 benchmark 规范记录硬件、运行时、模型、runner、graph 模式和输出位置，功能、精度和性能结论分开。
