# RFC：vLLM-GR 中 Qwen3.5-0.8B 的 OneLA 解码方案

- 状态：草案，欢迎反馈
- 日期：2026-12-24
- 参考论文：*OneLA: Scaling Linear-Attention Decoding to Large Beams in Generative Recommendation*（arXiv:2609.12399v1）

## 1. 摘要

本 RFC 提出在 vLLM-GR 中支持 Qwen3.5-0.8B 的 Beam Search 推理。Qwen3.5 是混合架构模型：18 层 Gated DeltaNet（GDN）线性注意力加 6 层 full attention。生成式推荐需要大 Beam 解码，如果为每个 Beam 保存完整 GDN 递推状态，显存和带宽开销会随 Beam 宽度线性增长，Beam 选择后的重排和复制又会带来额外状态搬移。

方案的核心分工是：

- **Prefill 复用原生 vLLM。** GDN Prefill kernel、hybrid KV cache 和 Mamba 状态分配全部沿用 vLLM 0.36 原生实现，只在 Prefill 结束时做一次状态快照。
- **Decode 使用 OneLA。** 每个 request、每个 GDN 层只保存一份共享的 prompt 后置状态 `S_ctx`；每个 Beam 的 Decode 历史用只追加的 GDN Transition Record（GTR）记录，按祖先索引在投影上回放，不物化 per-beam 递推状态矩阵，也不在 Beam 选择时搬移或复制记录。
- **卷积历史采用只追加的卷积前 raw QKV。** 每个 Decode 步保存一条 raw 向量，按祖先索引回放最近 3 帧做卷积，避免 per-beam 卷积状态的复制和重排。
- **Full attention 复用现有 GR Beam Attention。** 6 个 full attention 层继续使用共享 prompt KV、每 Beam suffix KV pool 和 cascade attention；调度层只需要适配 hybrid 多 KV cache group。
- **第一期只支持 CUDA 上的 Qwen3.5-0.8B dense 文本路径。** 先保证正确性和 FullState 对齐，再引入 projection/compact 回放、融合 kernel 和 CUDA Graph。

本 RFC 同时给出了状态布局、回放数学、Prefill 交接协议、调度适配、代码改动、验证计划、待讨论问题，以及建议的 PR 拆分。

## 2. 术语约定

为避免中英文混用，本文统一使用下面的说法。首次出现时给出英文，后文使用中文简称。

| 术语 | 本文含义 |
| --- | --- |
| Prompt | 用户历史输入，Prefill 阶段一次性处理。 |
| Prefill | 处理 Prompt、计算初始状态并产生第一个 token 候选的阶段。 |
| Decode | 逐 token 生成 SID 的阶段，每一步对所有活跃 Beam 做一次 forward。 |
| Beam | 一条候选生成序列。Beam 选择会对候选做全局排序、剪枝、重排和 fan-out。 |
| Full attention 层 | 标准注意力层，Qwen3.5-0.8B 有 6 层，使用 paged KV cache。 |
| GDN 层 | Gated DeltaNet 线性注意力层，Qwen3.5-0.8B 有 18 层，使用递推状态。 |
| 共享状态 `S_ctx` | 每个请求、每个 GDN 层在 Prefill 后保存的一份共享递推状态。 |
| GTR | GDN Transition Record，GDN 转移记录，记录一步状态变化 `(alpha, delta, k)`。 |
| 原始 QKV 记录（raw QKV） | GDN 卷积前的 raw mixed QKV 向量，每步每 Beam 一条，用于回放卷积窗口。 |
| 卷积窗口 | 当前 token 及之前最多 3 个 token 的原始 QKV 记录，用于 width-4 因果卷积。 |
| 祖先索引（祖先索引） | 描述当前 Beam 引用哪些历史记录的父子关系；对应 GR 的 `history_parent_ids`。 |
| 投影回放（回放） | 不重建完整状态矩阵，只沿祖先索引把 GTR 作用到 `S q_t`、`S k_t` 两个投影上。 |
| 回放深度 | 沿祖先链回放的 GTR 数量，等于当前 Decode 步数。 |
| 原生状态槽（状态槽） | vLLM 原生 Mamba/GDN 缓存中的状态位置，只在 Prefill 阶段使用。 |
| Prompt KV / suffix KV | Prompt KV 是所有 Beam 共享的 paged KV；suffix KV 是每个 Beam 自己生成的后缀 KV。 |
| KV cache group | vLLM 为不同层类型分组的缓存；本文有 full attention 组和 GDN 状态组两种。 |
| full attention 组（dense group） | 6 个 full attention 层对应的 KV cache group，Beam KV 调度只作用于它。 |
| GDN 状态组（mamba group） | 18 个 GDN 层对应的 `MambaSpec` 状态组，只在 Prefill 阶段使用。 |
| 交接（handoff） | Prefill 结束到 Decode 开始之间的一次性状态快照和绑定过程。 |
| FullState | 每个 Beam 保存完整递推状态的参考实现，本文只作为对照基准。 |
| ReplaySSM | vLLM 上游按 request 管理 GDN 状态的实现，不跨 Beam 共享历史。 |
| ordered / projection / compact 回放 | 同一回放数学的三种实现：严格按原生运算顺序、投影向量化、压缩记录精度。 |
| 对照基准（oracle） | 用于验证 OneLA 正确性的 FullState 参考路径。 |
| ring | 固定大小的循环缓冲区；本文 raw QKV 记录只保留最近 3~4 步。 |
| log | 只追加的记录数组；本文 GTR log 保留全部 Decode 步。 |

## 3. 背景与问题

Qwen3.5-0.8B 的层类型为每 4 层“3 个 GDN + 1 个 full attention”，full attention 位于索引 3、7、11、15、19、23，共 6 层；其余 18 层为 GDN。

当前 vLLM-GR 的假设是均匀的 full-attention decoder：

- 启动校验拒绝 `is_hybrid` 模型；
- persistent GR 要求只有一个均匀 KV cache group，且所有层使用 `BeamAttentionImpl`；
- Beam Decode 只管理共享 prompt KV 和每 Beam suffix KV，并在 Beam 选择后重排 suffix KV。

如果直接把 GDN 层接入现有 Beam 路径，会遇到两个问题：

1. **状态容量随 Beam 宽度膨胀。** 每个 Beam、每个 GDN 层需要完整 `d_v × d_k` 递推状态（0.8B 为 FP32 `[16, 128, 128]`），W 个 Beam 需要 `O(W d_v d_k)` 持久状态。
2. **动态 Beam 选择导致状态搬移。** Beam 选择会重排、剪枝和 fan-out；如果状态绑定在逻辑 Beam 上，就需要复制、散射或重算状态。

OneLA 的观察是：同一 request 的所有 Beam 共享同一个 prompt 后置状态，Decode 阶段只在很短的 SID 后缀上分叉。因此可以把状态表示为“一份共享 `S_ctx` + 只追加的分支转移记录 + 轻量祖先索引”。

## 4. 目标与范围

第一期范围：

- Qwen3.5-0.8B dense（`qwen3_5_text`），纯文本 decoder 路径。
- 仅 CUDA。
- 目标运行时为 vLLM 0.36.0rc1（仓库当前 pin 为 `0.36.0rc0`；rc1 只包含无关的 KV、warmup 和 CI 修复）。
- Prefill 复用原生 vLLM 计算与 KV / Mamba cache 管理。
- Decode 使用 OneLA：共享 `S_ctx`、只追加 GTR、祖先索引、raw 卷积历史。
- Full attention 复用现有 GR Beam Attention 路径。
- 使用原生 `compute_logits`；sliced / transposed / streaming LM head 优化暂不启用。

第一期不包含：

- Qwen3.5 MoE、其他模型尺寸、Ascend NPU。
- MTP / speculative decoding、LoRA、量化、KV transfer、多模态包装。
- 长输出分层 overflow 存储（首期使用固定 raw ring 和 `max_new_tokens` 上限）。

## 5. 权重基线

本 RFC 和后续精度、性能验证固定使用以下 checkpoint：

| 项 | 值 |
| --- | --- |
| 模型 repo | `Qwen/Qwen3.5-0.8B` |
| 固定 revision | `2fc06364715b967f1860aea9cf38778875588b17` |
| 权重 SHA-256 | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` |
| 权重格式 | BF16；GDN recurrent state 为 FP32（`mamba_ssm_dtype: "float32"`） |
| 架构 | 顶层 `Qwen3_5ForConditionalGeneration`；文本 decoder 为 `qwen3_5_text` |
| 文本几何 | 24 层；hidden 1024、intermediate 3584；full attention 8 Q heads / 2 KV heads / head_dim 256；GDN 16 key/value heads、K = V = 128、conv width 4 |
| 其他 | `tie_word_embeddings: true`、`vocab_size: 248320`、`eos_token_id: 248044`、`max_position_embeddings: 262144` |

注意：顶层 checkpoint 是多模态包装类，但本方案只走其纯文本 decoder 路径（`language_model_only`），启动校验会检查这一点。

## 6. 总体方案

整体数据流分为三个阶段：

1. **Prefill。** Prompt 通过原生 vLLM 模型执行：6 个 full attention 层写入共享 prompt KV，18 个 GDN 层执行原生 GDN Prefill 并写入原生 Mamba 状态槽。
2. **Prefill → Decode 交接。** 每个 request、每个 GDN 层只做一次快照：从原生状态槽读取 `S_ctx` 并打包，从原生 `conv_state` 复制 3 帧卷积前 raw QKV 作为 prompt 卷积尾部。交接后 Decode 不再访问原生 Mamba 状态槽。
3. **Decode。** 每个 Decode 步对 W 个 Beam 行执行 forward：
   - full attention 层使用现有共享 prefix KV + suffix pool + cascade attention；
   - GDN 层使用 OneLA 回放：读取 `S_ctx`、沿祖先索引回放 GTR 和最近 3 帧 raw QKV，计算当前步输出并追加新的 GTR/raw 记录；
   - 得到 logits 后执行候选评分、约束和 Beam 选择；
   - Beam 选择只更新祖先映射，不搬移、不复制 GDN 记录。

```mermaid
flowchart LR
    P["Prompt tokens"] --> N["原生 vLLM Prefill<br/>GDN kernel + full attention KV"]
    N --> SNAP["每 request 快照<br/>S_ctx + 3 帧卷积尾部"]
    N --> KV["共享 prompt KV pages"]
    SNAP --> STORE["GR session 存储"]
    KV --> STORE
    STORE --> ATT["Full attention 层<br/>共享 prefix + suffix pool"]
    STORE --> GDN["GDN 层<br/>OneLA 回放"]
    GDN --> OUT["GDN 输出 + 追加 GTR/raw QKV"]
    ATT --> LOGITS["Logits 与候选评分"]
    OUT --> LOGITS
    LOGITS --> SEL["Beam 选择"]
    SEL --> ANC["只更新祖先索引"]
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
| 橙色 | 计算：Prefill、attention 层、GDN 回放、Beam 选择。 |
| 粉色 | 持久状态：快照、GR session storage、祖先索引元数据。 |
| 青色 | 输出：GDN 输出、logits 与候选分数。 |

### 5.1 OneLA 状态表示

OneLA 用三个部分表示每个 Beam 的 GDN 状态：

1. **共享 `S_ctx`。** 每个 request、每个 GDN 层在 Prefill 后保存一份递推状态。
2. **GTR 记录。** GDN 单步写为 `S_t = alpha_t * S_{t-1} + delta_t * k_t^T`，每条记录保存 `(alpha_t, delta_t, k_t)`，开销为 `O(d_v + d_k)`，而不是完整 `d_v × d_k` 矩阵。
3. **祖先索引。** Beam 选择只改变记录引用关系。记录写在原物理槽位，保持只追加，不搬移、不复制。

Decode 时，对当前 query `q_t` 和 key `k_t` 沿祖先链回放：

- 初始化 `u_q = S_ctx q_t`，`u_k = S_ctx k_t`；
- 对每条祖先记录 `r_j = (alpha_j, delta_j, k_j)`：
  `u_q = alpha_j u_q + delta_j (k_j^T q_t)`，
  `u_k = alpha_j u_k + delta_j (k_j^T k_t)`；
- 计算 `delta_t = beta_t (v_t - alpha_t u_k)` 和
  `o_t = alpha_t u_q + delta_t (k_t^T q_t)`；
- 追加新记录 `r_t = (alpha_t, delta_t, k_t)`。

整个过程不物化 per-beam 递推状态矩阵，也不回写完整状态。

### 5.2 卷积状态处理

GDN 的因果卷积依赖最近 3 个卷积前 raw mixed QKV 向量。卷积后的 QKV 无法反推该窗口，因此本方案不保存每 Beam 卷积状态，而是：

- Prefill 后从原生 `conv_state` 复制 3 帧卷积前 raw QKV，作为 prompt 卷积尾部；
- Decode 每步在进入卷积前保存当前 raw QKV 向量（6144 个 BF16 值，12 KiB）；
- 当前步卷积窗口 = prompt 卷积尾部（深度不足 3 时）+ 沿祖先索引找到的最近最多 3 条 raw 记录；
- 对窗口做 width-4 depthwise causal conv 和 SiLU，得到当前步 q/k/v 输入；
- raw 记录只保留最近 3~4 步（ring），GTR 保留全部 step。

这样每步只追加一条 12 KiB 记录，不需要对 per-beam 卷积状态做复制或重排。W = 256、18 层时每步写入约 54 MiB，而 per-beam 卷积状态方案每步需要约 162 MiB 的搬移。

### 5.3 Full Attention 处理

6 个 full attention 层完全复用 GR 现有 Beam Attention 路径：

- 共享 prompt paged KV + 每 Beam suffix KV pool + cascade attention；
- Beam 选择后继续对 full attention 的 suffix KV 做 `select_unshared_kv` 重排；
- 现有 `BeamAttentionImpl` 支持其 8 Q heads / 2 KV heads / head_dim 256 / 无 sliding window / BF16 几何。

平台 attention 选择上，`CUSTOM` 只覆盖这 6 个 full attention 层；GDN 层保留原生 `GDNAttentionBackend`，并在 `initialize_gr_attention` 和 Worker 校验里按层类型分别处理。

### 5.4 调度适配

Qwen3.5 在 vLLM 中会创建两个 KV cache group：

- 1 个 `FullAttentionSpec` group：6 个 full attention 层；
- 1 个 `MambaSpec` group：18 个 GDN 层。

当前 GR 调度器假设单 KV group，需要做以下适配：

1. **放开 hybrid 准入。** 仅对精确匹配的 Qwen3.5-0.8B OneLA 路径允许 `num_kv_cache_groups > 1`；要求 fresh Prefill、关闭 prefix caching、无 User KV。
2. **选择 full attention 组。** 用 `dense_group_index` 选出唯一的 full attention group。现有 `kv_blocks[request][block]` 契约继续只承载 full attention 组的 block table；Beam Decode 的 prefix/suffix block 计算只作用于该 group；原生 Prefill 仍接收所有 group 的 metadata。
3. **管理 GDN 状态组生命周期。** 首次 Prefill 使用 vLLM 原生 hybrid coordinator 计算所有 group 的分配（含 retained pages、watermark、rollback）；Prefill forward 期间捕获 GDN 状态槽映射；在 OneLA 快照完成前保留所有 group 的 lease。快照完成后，GDN 不再参与 Decode KV 调度和 reorder，原生 mamba 状态按正常生命周期释放。
4. **Decode 调度基本不变。** Full attention 层继续走现有 prefix + suffix pool 调度和 `step_complete` 重排；GDN 层只做 OneLA 回放和记录追加，不申请 Decode KV block，不参与 KV reorder；Beam 选择、候选评分、约束和动态宽度逻辑本身不需要重写。
5. **Worker 校验分层。** 允许 full-attention + mamba 多 group；只对 full attention 层检查 `BeamAttentionImpl`、sliding window、KV dtype；对 GDN 层检查 `GDNAttentionBackend`、state shape/dtype、conv 宽度；确认 full attention 组的 block size、层数与 OneLA 参数匹配。

总结：Full attention 的计算和 attention 调度复用现有 GR 路径；调度层需要改的是 hybrid 多 KV group 的准入、分配、lease/释放和 full attention 组选择，以及把 GDN 从 Decode KV reorder 中摘出去。

## 7. 端到端执行流程

```mermaid
sequenceDiagram
    autonumber
    participant E as EngineCore / Scheduler
    participant W as GR Worker
    participant M as 原生 vLLM 模型
    participant G as GDN OneLA 适配层
    participant B as Beam 状态
    E->>W: 下发 prompt batch
    W->>M: 原生 Prefill forward
    M-->>W: hidden 行与 GDN 状态槽索引
    W->>G: 快照 S_ctx 与 3 帧卷积尾部
    W->>B: 初始化 Beam 祖先索引与首批候选
    loop 每个 Decode 步
        E->>W: 下发 W 个 Beam 行
        W->>M: 执行 full attention 与 GDN 层 forward
        M->>G: GDN 层 Decode 调用
        G->>G: 卷积历史 + 投影回放，追加 GTR 与 raw QKV
        G-->>M: GDN 输出
        M-->>W: Logits
        W->>B: 候选评分、约束与 Beam 选择
        B-->>G: 选中的父索引
        G->>G: 只更新祖先索引
    end
```

### 6.1 Prefill

- 对全部 request group 运行原生 vLLM Prefill forward。
- GDN 层继续使用原生 GDN Prefill kernel 和 `MambaSpec` 状态组，不引入新的 Prefill kernel。
- Full attention 层保留现有 GR prompt KV 路径。
- forward 期间在 GDN metadata 仍有效时捕获原生 GDN 状态槽索引，并应用与采样 logits 行相同的 request 排列。

### 6.2 Prefill → Decode 交接

对每个 request、每个 GDN 层：

1. 从原生递推状态 slot 读取 `S_ctx`（FP32 `[16, 128, 128]`）并按 OneLA 格式打包；
2. 从原生 `conv_state` 复制 3 帧卷积窗口作为 prompt 卷积尾部；
3. 将每个 GDN 层名绑定到对应的 OneLA 适配层。

交接处校验实际层数、层类型、state shape、dtype 和 cache group 布局；不支持的布局在写入任何状态前拒绝。此后 Decode 不再读写原生 Mamba 状态槽，原生 slot 可按正常生命周期释放或复用。

### 6.3 Decode 每步

1. 所有 Beam 行通过模型 forward：
   - full attention 层使用现有共享 prefix 和 suffix pool 路径；
   - GDN 层使用 OneLA 回放并写输出，不物化 per-beam 递推状态。
2. 执行候选评分、约束和 Beam 选择。
3. 根据选中的父索引更新祖先映射；为活跃行追加当前步的 GTR 和 raw QKV 记录；不重排、不复制任何 GDN 记录。
4. 下一步中，Beam 通过祖先索引读取 GTR，并通过同一祖先映射 gather 最近 3 帧 raw QKV。

### 6.4 祖先索引与 Beam 选择

```mermaid
flowchart LR
    S0["S_ctx 共享 prompt 状态"]
    subgraph LOG["只追加 GTR 与 raw 记录"]
        R00["第 0 步 row 0"]
        R01["第 0 步 row 1"]
        R10["第 1 步 row 0<br/>parent = 第 0 步 row 0"]
        R11["第 1 步 row 1<br/>parent = 第 0 步 row 0"]
        R12["第 1 步 row 2<br/>parent = 第 0 步 row 1"]
    end
    S0 --> R00
    S0 --> R01
    R00 --> R10
    R00 --> R11
    R01 --> R12
    R10 -.->|"祖先索引查找"| B["第 2 步的 Beam"]
    R11 -.->|"祖先索引查找"| B
    R12 -.->|"祖先索引查找"| B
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
| 青色 | 通过祖先索引引用记录的逻辑 Beam。 |

fan-out 和复制只改变祖先映射；多个 sibling 行可以引用同一个父记录，无需复制记录本身。祖先索引可以直接复用 GR 的 `history_parent_ids`（长度为 n 的记录引用 `history[n - 2, parent]`）。如果 kernel 通过 parent history 间接查找代价过高，可以只为保留的 raw 帧预计算紧凑祖先槽位表；该表是派生元数据，不改变记录所有权。

## 8. 关键设计与容量

### 7.1 状态布局

所有 OneLA 存储由 GR session 持有，按 request 划分，支持最多 8 个 prompt 的 batch 独立执行。

| 缓冲区 | 每 request 布局 | Dtype | 每层每 Beam 大小 |
| --- | --- | --- | --- |
| `S_ctx` | `[layers, 16, 128, 128]`，打包为高、低两个 BF16 平面 | BF16 pair | 每个 request 槽 64 KiB |
| Prompt 卷积尾部 | `[layers, 6144, 3]`，从原生 `conv_state` 复制 | BF16 | 每 request 一次 |
| GTR log | `[layers, steps, rows, 16, (1 + 128 + 128)]`；每层每 Beam 约 4128 个 BF16 值 | BF16 | 每步约 8 KiB |
| Raw QKV ring | `[layers, ring, rows, 6144]` | BF16 | 每步 12 KiB，保留 3~4 步 |
| 祖先索引 | 现有 parent history 或保留步的紧凑槽位表 | int32 | 小型元数据 |

### 7.2 卷积历史与回放图

```mermaid
flowchart LR
    P["Prompt 卷积尾部<br/>3 帧卷积前 raw QKV"] --> W["卷积窗口<br/>raw_{t-3} .. raw_t"]
    H["最近 3 条祖先 raw 记录"] --> W
    C["当前 raw QKV"] --> W
    W --> K["Width-4 depthwise 卷积 + SiLU"]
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

```mermaid
flowchart LR
    S["S_ctx"] --> UQ["u_q = S_ctx q_t"]
    S --> UK["u_k = S_ctx k_t"]
    R["祖先 GTR<br/>r_0 ... r_{t-1}"] --> RQ["回放到 u_q<br/>alpha_j u_q + delta_j (k_j^T q_t)"]
    R --> RK["回放到 u_k<br/>alpha_j u_k + delta_j (k_j^T k_t)"]
    UQ --> RQ
    UK --> RK
    RQ --> O["delta_t 与 o_t"]
    RK --> O
    O --> APP["追加 r_t = (alpha_t, delta_t, k_t)"]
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
| 橙色 | 投影回放计算。 |
| 粉色 | 只追加的 transition 记录。 |
| 青色 | 投影累加器和当前输出。 |

Kernel 必须匹配原生 GDN 门控算术和舍入顺序。Ordered 回放先按原生运算顺序实现；projection 和 compact 回放是同一数学的性能变体。在启用融合 kernel 之前，保留 ordered torch 或 Triton 参考实现，用于数值测试和 CPU/CI 覆盖。

### 7.3 多 Prompt Batch 与图执行

- GR batch 最多包含 8 个 prompt。每个 request 拥有独立的 `S_ctx`、GTR log 和 raw ring 区域；Worker 按 request-major 顺序展平行。
- 首个里程碑先使用 eager 执行。数值对齐完成后再做整步 CUDA Graph capture。
- Graph 回放要求 `S_ctx`、GTR、raw ring 和祖先索引 buffer 地址固定，回放深度由设备侧张量提供，祖先表形状固定；不能在 host 侧读取回放深度。
- 每种支持的 batch size、Beam width 和回放模式分别验证图捕获；动态 Beam width 需要单独捕获形状。

### 7.4 融合 Kernel 结构

融合 GDN Decode kernel 采用 OneLA shared-context 布局：

1. 每个 thread block 负责一个 `B_V` 行 value 维度 tile 和一组 Beam 行；只加载一次对应的 `S_ctx` tile，并在该 Beam 组内复用。
2. gather 3 帧祖先 raw QKV，做 width-4 depthwise 卷积和 SiLU，并归一化当前 query 和 key。
3. 初始化两个投影累加器，在片上完成祖先 GTR 链回放。
4. 计算当前转移和输出，写输出，并追加新的 GTR 和 raw 记录。
5. 不物化、不回写任何中间 `d_v × d_k` 状态矩阵。

## 9. 与现有 vLLM-GR 的差异和代码改动

### 8.1 现有阻塞点

| 位置 | 当前行为 | 需要的改动 |
| --- | --- | --- |
| `vllm_gr/config/execution.py` | 拒绝 `is_hybrid` 模型 | 增加 Qwen3.5-0.8B 精确几何校验和 OneLA 准入规则；其他 hybrid 模型继续拒绝 |
| `vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py` | 拒绝 `is_hybrid`；要求单 KV group 且所有层为 `BeamAttentionImpl` | 允许 full-attention + mamba KV groups；分别校验 full attention 层和 GDN 层；Worker 重新校验加载模型和 cache 布局 |
| `vllm_gr/v1/core/sched/beam_async_scheduler.py`、`vllm_gr/v1/beam/dispatch.py` | 假设单 KV group | 显式选择 dense full-attention group；处理 GDN 状态组分配、lease、rollback 和释放；full attention 组保持 `kv_blocks[request][block]` 形状 |
| `vllm_gr/v1/worker/runner.py`（`initialize_gr_attention`） | 要求所有带 `attn_backend` 的层使用 `BeamAttentionBackend` | 放行 `GDNAttentionBackend` 层，并绑定 GR GDN Decode target |
| `vllm_gr/models/__init__.py`、`vllm_gr/models/qwen3.py` | 仅识别 `qwen3` 和 `qwen3_moe`；投影能力仅 Qwen3 | 增加 `qwen3_5_text` 特征项；对当前模型保持 sliced、transposed 和 streaming head 路径关闭 |
| `vllm_gr/platforms/interface.py`（`get_attn_backend_cls`） | CUSTOM 对所有 attention 层返回 Beam backend | 确认该覆盖只作用于 full attention 层；GDN 层保留原生 backend |
| `vllm_gr/v1/beam/session.py`、`vllm_gr/v1/worker/cuda/beam_state.py` | suffix KV 与 Beam state 重排 | 复用祖先索引；GDN 不参与 KV 重排，改为更新记录祖先索引 |
| Attention backend 与 graph capture | 仅面向 full attention | 增加 GDN OneLA metadata、执行和固定地址 graph buffer |

### 8.2 新增或扩展模块

| 模块 | 职责 |
| --- | --- |
| `vllm_gr/models/qwen3_5.py` | 模型识别、几何校验、特征项和原生 logits 确认 |
| `vllm_gr/config/execution.py` | 精确能力判断：模型类型、层类型、head 几何、eager/BF16、固定 Beam width |
| GDN Decode 适配层 | 拦截 Qwen GDN Decode 核心并路由到 OneLA，同时保留原生 Prefill |
| OneLA storage | `S_ctx` 快照与打包、GTR 和 raw log 管理、祖先路由、ring 与 overflow 策略 |
| OneLA 回放 ops（`vllm_gr/ops/cuda/`） | ordered / projection / compact 回放；融合 shared-context kernel；卷积历史回放 |
| GDN metadata | 每行 request 槽、`S_ctx` 地址、回放深度、祖先表、记录写入位置；与 attention metadata 分离 |
| Graph 支持 | 固定地址 GTR、raw 和祖先索引 buffer；设备侧回放深度；eager 和整步 graph 回放 |

### 8.3 启动校验与配置

Qwen3.5-0.8B OneLA 路径只有在以下条件全部满足时才准入：

- 文本配置为纯文本模式的 `qwen3_5_text`；
- `layer_types` 匹配 6 组“3 个 GDN 层 + 1 个 full attention 层”；
- GDN key/value heads 为 16，K = V = 128，卷积宽度为 4；
- full attention 为 8 个 query heads、2 个 KV heads、head size 256；
- CUDA、BF16、eager 或显式支持的图模式、CUSTOM attention backend、固定 Beam width，且无 prefix caching、LoRA、KV transfer、speculative decoding 或 User KV；
- Worker 在接受 session 前再次校验实际加载的模型、cache groups、state shapes 和 dtypes。

新增配置项：

- 回放模式：`ordered`（默认）、`projection` 或 `compact`；
- `max_new_tokens` 上限或 raw ring 容量；
- 显式 OneLA 开关。

### 8.4 运行时补丁与文档

如果运行时 patch 涉及 vLLM GDN 或 hybrid runner，需要同步更新 `docs/design/runtime_patch_inventory.md` 和 `docs/design/patch_inventory.yaml`；同时更新配置参考、支持模型矩阵和限制说明。

## 10. 参考实现与移植

项目 fork 中已有一份基于 vLLM 0.34 的 Qwen3.5-0.8B OneLA 实现，应作为移植基线而不是从零重写。其设计与本 RFC 一致：

- 原生 GDN Prefill 产出初始状态；
- 每个 request 每层保存一份 prompt state 快照和卷积窗口；
- Decode 期间按祖先链回放；
- 卷积窗口使用只追加的 raw pre-卷积历史；
- 默认 ordered 回放，可选 projection 和 compact 模式；
- 支持 eager 执行和 CUDA Graph。

移植到 vLLM 0.36.0rc1 时需要重新验证或适配：

1. Qwen3.5 模型与 GDN 层 API（层名、`forward_cuda`、融合投影和 norm、custom op 调用、`no_compile_layers` 映射）。
2. GDN metadata、Mamba state 布局、state dtype 和 block table 语义。
3. GDN packed Decode 与 ReplaySSM 的算术和舍入顺序。
4. ModelRunner V2、hybrid KV cache manager 和 stage adapter 变化。
5. 应删除而非照搬的 v0.34 特定 workaround。

## 11. 验证与测试

- **CPU / L1**：GTR 回放数学参考测试，覆盖 GQA、fan-out、Beam 重排、输出长度 1、Beam width 1 和 256、非法或空祖先、短 prompt 卷积边界。
- **GPU / L2-L3**：kernel 与 torch 参考对齐；原生 vLLM 与 GR 在 Beam width 1 下逐 token 对齐；GR FullState 与 OneLA 在宽 Beam 下对齐；扫描 head、Beam width 和 batch 形状。
- **Graph / L4**：Prefill graph、整步 Decode graph capture/回放、多 prompt batch、动态 Beam width、长 prompt 短 SID 输出。
- **精度**：FP32 参考误差、BF16 舍入一致性、卷积/SiLU 舍入顺序；与 FP32 FullState 对照基准对比的误差阈值需讨论（论文报告最大绝对误差 4.88e-4）。
- **性能 / L5**：Decode-forward 加速、持久状态容量、写入量和 DRAM 流量，按项目 benchmark 规范报告。
- 除 OneLA 外，保留 FullState 路径作为回归对照基准。

## 12. 待讨论点

1. **Hybrid KV group 归属。** GDN 状态是全程使用原生 `MambaSpec` group 管理，还是 Prefill 使用原生 group、Decode 由 GR 持有状态？本 RFC 建议原生 Prefill 后一次性快照到 GR-owned Decode 存储。请反馈调度器 lease/rollback 语义，以及延长原生 group 生命周期是否更利于分配。
2. **`S_ctx` 精度。** BF16 high/low 打包是否可接受，还是应保持 FP32？需要在内存/带宽和与原生 FP32 状态的一致性之间权衡。
3. **卷积历史上限。** 首期固定 raw ring + 有界 `max_new_tokens` 是否可接受，还是应立即支持分层 overflow？应暴露多大的输出长度上限？
4. **回放模式上线顺序。** 首个里程碑只上 ordered 回放，还是同时在开关后提供 projection 和 compact？启用 compact 前需要什么精度阈值？
5. **祖先索引表示。** 直接复用 `history_parent_ids` 是否可接受，还是应始终为最近 3 帧物化紧凑祖先槽位表以简化图回放？
6. **Graph 范围。** 首个里程碑是否只支持 eager，数值对齐后再加整步 graph capture？首批需要捕获哪些 batch size 和 Beam width？
7. **GDN 拦截点。** 通过 per-forward 层映射拦截 GDN Decode 核心在 vLLM 0.36 上是否稳定，还是应改为显式 GR 模型包装或维护 runtime patch？
8. **多 Prompt Batch 布局。** 每个 prompt 独立存储区域，还是整个 batch 使用一块展平区域？在 Beam width 256 和 1024 下的内存预算需要反馈。
9. **Sliced head 后续。** 后续启用 Qwen3.5 sliced、transposed 或 streaming LM head 需要什么精度和性能证据？
10. **验收阈值。** 与 FP32 FullState 对照基准对比的误差阈值如何定？
11. **FullState 对照基准。** FullState 路径保留为用户可见模式，还是仅作为测试对照基准？
12. **分支与上游化。** 是否先在主仓库 `gdn` 分支实现，以及哪些改动应作为 runtime patch 上游化、哪些留在 vLLM-GR？

## 13. 风险与待确认项

| 风险或待确认项 | 说明 |
| --- | --- |
| 版本升级 | rc0 到 rc1 不涉及这些模块，但仓库 pin 和相关契约仍需更新 |
| Hybrid KV group 改造 | 调度器、分配器和 stage metadata 假设单 KV group；需要验证 scan、session、abort 全生命周期的正确性 |
| GDN 算术顺序 | vLLM 0.36 可能相对 v0.34 改变 packed Decode、ReplaySSM 或融合 norm 顺序，ordered 回放需要重新标定 |
| 数值精度 | `S_ctx` 打包（如 BF16 high + low）影响误差，需定义相对 FP32 的验收阈值 |
| 输出长度上限 | 首期 raw ring 固定，需确定 `max_new_tokens` 上限和溢出行为 |
| 状态生命周期 | 原生 Mamba 状态槽在 Prefill 后释放或复用；交接后 Decode 不得再访问 |
| Graph 兼容 | 记录写入地址、可变回放深度和多 prompt 布局需满足固定地址 graph 约束 |
| 工作分支 | 计划在主仓库 `gdn` 分支实现，开始前确认 |

## 14. 实施阶段与 PR 拆分

建议拆分为 8 个 PR，每个 PR 可独立 review、合并且不破坏现有 Qwen3 路径：

| PR | 主题 | 主要范围 | 依赖 | 验收 |
| --- | --- | --- | --- | --- |
| 1 | 升级 vLLM 到 0.36.0rc1 | `requirements/cuda.txt`、`requirements/npu.txt`、`vllm_gr/platforms/compat.py`、契约测试/CI resolver | 无 | 现有测试与导入检查通过 |
| 2 | Qwen3.5-0.8B 模型识别与准入校验 | `vllm_gr/models/qwen3_5.py`、`models/__init__.py`、`config/execution.py`、关闭 sliced/transposed/streaming head、`platforms/interface.py`、`runner.py` | 1 | 非目标模型仍拒绝；几何判断单元测试通过 |
| 3 | Hybrid KV group 调度与 Worker 支持 | `beam_async_scheduler.py`、`dispatch.py`、`gpu_beam_stage_runner.py`、`dense_group_index`、GDN 状态组分配/lease/rollback/释放、full attention 组选择、Worker 多 group 校验、GDN 从 decode KV reorder 中摘出 | 2（可与 2 并行） | 仅准入路径可运行；多 KV group 调度与生命周期测试通过 |
| 4 | Prefill 交接 + FullState 参考路径 | Prefill 后 `S_ctx`/conv tail 快照、GDN metadata 状态槽捕获、GDN Decode 拦截、FullState per-beam 状态路径（对照基准）、CPU/GPU 数值对齐测试 | 2、3 | Beam width 1 与原生 vLLM 逐 token 对齐；宽 Beam FullState 可运行 |
| 5 | OneLA 核心：存储 + ordered 回放 | `S_ctx` 打包、GTR log、raw QKV 记录/ring、祖先路由、ordered 回放（torch/Triton 参考实现）、分支感知卷积历史；与 FullState 对齐测试 | 4 | 同输入同 Beam 决策下与 FullState 每步 logits/序列对齐；边界测试通过 |
| 6 | OneLA 性能 kernel | projection / compact 回放、融合 shared-context GDN kernel、卷积历史 gather+conv kernel；性能与精度对比 | 5 | 精度达标；给出相对 FullState/ReplaySSM 的延迟、容量、DRAM 流量数据 |
| 7 | CUDA Graph 与多 Prompt 图执行 | 固定地址 `S_ctx`/GTR/raw/祖先索引 buffer、设备侧回放深度、整步 capture/回放、多 prompt batch、支持宽度捕获 | 5、6 | Graph capture/回放正确；eager 与 graph 结果一致 |
| 8 | 配置、文档、patch inventory 与最终回归 | 配置项/schema/defaults、启动校验错误信息、`runtime_patch_inventory.md` / `patch_inventory.yaml`、支持矩阵与限制文档、完整 L1-L5 回归与 benchmark 报告 | 4–7 | `--strict-test-levels` 通过；文档检查通过；benchmark 报告完整 |

拆分注意点：

- 运行时 patch 和 patch inventory 必须在引入 patch 的 PR 中同步更新（PR 4、5、6 各自负责），不能全部留到 PR 8。
- 新增配置应在引入该配置的功能 PR 中完成 schema、解析、校验、文档和测试。
- PR 2 和 PR 3 可以并行；PR 4 必须等两者合入。
- PR 4 是正确性里程碑：不追求 OneLA 性能，先打通“原生 Prefill → GR Decode → FullState 对照基准”。
- PR 5 和 PR 6 分开：存储/祖先索引/ordered 回放是正确性基础，融合 kernel 与 projection/compact 是性能优化。
- 如果希望 PR 更少，可合并为 6 个：PR 1；PR 2+3；PR 4；PR 5；PR 6+7；PR 8。不建议合并 PR 4 和 PR 5，也不建议把 PR 1 混入功能 PR。
