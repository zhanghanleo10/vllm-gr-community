# RFC: Qwen3.5-0.8B OneLA decoding in vLLM-GR

- Status: Draft, open for feedback
- Date: 2026-12-24
- Reference paper: *OneLA: Scaling Linear-Attention Decoding to Large Beams in Generative Recommendation* (arXiv:2609.12399v1)

## Motivation

Qwen3.5 is a hybrid model: most of its layers use Gated DeltaNet (GDN)
linear attention, and every fourth layer uses full attention. Generative
recommendation serves large beams, so a single prompt can hold hundreds of
live beams at every Decode step. Materializing a full recurrent GDN state
for every beam costs `O(W * d_v * d_k)` persistent state per request and
requires copying, reconstructing or recomputing state whenever beam
selection reorders or duplicates beams.

vLLM-GR currently assumes a uniform full-attention decoder:

- startup validation rejects hybrid models;
- persistent GR requires one uniform KV cache group whose layers all use
  `BeamAttentionImpl`;
- beam Decode manages only the shared prompt KV and per-beam suffix KV,
  and reorders suffix KV after each selection.

OneLA addresses the recurrent-state problem for GDN: all beams of a request
share one post-prefill state `S_ctx`, and each beam's divergent history is
kept as compact, append-only GDN Transition Records (GTRs) replayed onto the
two projections a Decode step actually needs. This RFC defines how to bring
that design to vLLM-GR for Qwen3.5-0.8B on CUDA.

## Scope

In scope for the first implementation:

- Qwen3.5-0.8B dense (`qwen3_5_text`), text-only path.
- CUDA only.
- vLLM 0.36.0rc1 as the target runtime (the repository currently pins
  `0.36.0rc0`; rc1 only carries unrelated KV, warmup and CI fixes).
- Native vLLM Prefill computation and KV/Mamba cache management.
- OneLA Decode with shared prompt state, append-only GTRs and ancestry.
- Branch-aware causal convolution history (Option B below).

Out of scope for this phase:

- Qwen3.5 MoE, other model sizes, Ascend NPU.
- MTP / speculative decoding, LoRA, quantization, KV transfer and the
  multimodal wrapper.
- Sliced, transposed or streaming LM-head optimizations. Decode uses the
  model's native `compute_logits` path until accuracy is established.

## Qwen3.5-0.8B geometry

The geometry below is taken from the Qwen3.5-0.8B configuration and must
still be validated against the loaded model and cache specs at startup.

| Property | Value |
| --- | --- |
| Layers | 24 |
| Layer pattern | Three GDN layers then one full-attention layer; full attention at indices 3, 7, 11, 15, 19 and 23; 18 GDN layers |
| Full attention | 8 query heads, 2 KV heads, head size 256 |
| GDN | 16 key heads, 16 value heads, K = V = 128, convolution width 4 |
| Hidden / intermediate size | 1024 / 3584 |
| GDN recurrent state | FP32 `[16, 128, 128]` per layer and request slot |
| GDN convolution state | `[6144, 3]` (6144 = 2 × 16 × 128 + 16 × 128); layout may be transposed |
| Convolution input | Raw pre-convolution mixed QKV, depthwise causal convolution of width 4 followed by SiLU |

In vLLM 0.36, the text model is `Qwen3_5ForCausalLM` in
`vllm/models/qwen3_5/nvidia/model.py`, which declares `HasInnerState`,
`IsHybrid` and `SupportsReplaySSM`. The GDN layer lives in
`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` and uses
`GDNAttentionBackend` plus a `MambaSpec` KV cache group. Upstream ReplaySSM
(`vllm/config/cache.py`) tracks state per request and does not share replay
history across beams.

## Proposed design

### Architecture overview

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

| Color | Meaning |
| --- | --- |
| Green | Shared input: prompt tokens, shared prompt KV pages. |
| Orange | Computation: Prefill, attention layers, GDN replay, beam selection. |
| Pink | Persistent state: snapshots, GR session storage, ancestry metadata. |
| Cyan | Outputs: GDN output, logits and candidate scores. |

### OneLA summary

OneLA represents the recurrent state of every beam with three components:

1. **Shared context state.** One `S_ctx` per request and GDN layer, captured
   after Prefill. It includes the prompt tail.
2. **GTR and projection replay.** A GDN step is written as
   `S_t = alpha_t * S_{t-1} + delta_t * k_t^T`. OneLA stores
   `(alpha_t, delta_t, k_t)` instead of the full `d_v * d_k` matrix. During
   Decode it replays the ancestral GTR chain directly onto the two
   projections `S q_t` and `S k_t` needed by the current step, without
   materializing intermediate state matrices or writing a full state back.
   Each record costs `O(d_v + d_k)` instead of `O(d_v * d_k)`.
3. **Ancestry index.** Beam selection, reordering and fan-out only change
   which records a beam references. Records stay append-only in their
   physical slots and are never moved or copied.

This maps naturally onto vLLM-GR:

- `BeamSearchState` already stores `parent_ids` and `history_parent_ids`,
  where a record of length `n` refers to `history[n - 2, parent]`. This is
  the beam ancestry OneLA needs.
- GR Decode already uses shared prompt KV plus a per-beam suffix. With
  OneLA, GDN layers no longer participate in suffix-KV reordering; only
  their ancestry mapping changes.
- GR batches contain at most eight prompts, and SID outputs are short
  (three to seven steps in the reference workload), which bounds replay
  depth.

### Prefill and handoff

Prefill stays native:

- GDN layers use the native vLLM GDN Prefill kernels and `MambaSpec` state
  group; no new Prefill kernel is introduced.
- Full-attention layers keep the existing GR prompt KV path.
- At the Prefill-to-Decode boundary, for each request and each GDN layer,
  GR snapshots once:
    - the recurrent state `S_ctx` from the native Mamba state slot
      (FP32 `[16, 128, 128]`), packed for OneLA storage;
    - the native convolution window (three raw pre-convolution QKV frames).

After this handoff, Decode never reads or writes the native Mamba state
slot. This avoids two problems: native packed GDN Decode updates state in
place, so sibling beams sharing one state index would corrupt each other;
and the native state slot lifetime is tied to the native request rather than
the GR session.

### Decode data flow

For each request and GDN layer, GR keeps:

| Data | Contents | Lifetime |
| --- | --- | --- |
| `S_ctx` | Post-Prefill recurrent state in OneLA packing | Whole session |
| Prompt convolution tail | Three raw pre-convolution frames after Prefill | Whole session |
| GTR log | One `(alpha, delta, k)` record per beam per step; about 4128 BF16 values per layer and beam in the reference implementation | All steps, append-only |
| Raw QKV log | One raw pre-convolution vector per beam per step (6144 BF16 values, 12 KiB) | Ring of the last three or four steps |
| Ancestry | Existing GR parent history or a compact ancestor-slot table | Updated on every beam selection |

Each Decode step:

1. Full-attention layers keep the existing shared-prefix, suffix-pool and
   cascade attention path.
2. GDN layers:
   - read `S_ctx` and the beam's ancestral GTRs;
   - replay projections for the current query and key to obtain
     `S_{t-1} q_t` and `S_{t-1} k_t`;
   - gather up to three ancestral raw QKV frames (falling back to the
     prompt convolution tail) and apply the width-4 depthwise convolution
     and SiLU;
   - compute the current step's `alpha_t`, `delta_t` and output `o_t`, then
     append the current GTR and raw QKV record;
   - never materialize a per-beam recurrent state matrix.
3. Beam selection updates only the ancestry mapping. GTR and raw QKV
   records are not moved or copied.

### Convolution state: append-only raw history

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

| Color | Meaning |
| --- | --- |
| Green | Prompt-derived convolution tail. |
| Pink | Raw pre-convolution history and current window. |
| Orange | Depthwise convolution and SiLU. |
| Cyan | Post-convolution QKV inputs to the GDN step. |

The causal convolution depends on the last three **pre-convolution** mixed
QKV vectors. Post-convolution QKV cannot reconstruct that window, so the
design stores one raw vector per step per beam instead of keeping a
per-beam convolution state.

| Dimension | Per-beam convolution state + reorder | Append-only raw history + ancestry (chosen) |
| --- | --- | --- |
| Persistent state per layer and beam | 3 * 6144 BF16 = 36 KiB | One 12 KiB raw record per step, last three or four steps kept |
| Capacity at W = 256, 18 layers | About 162 MiB per request | About 162 MiB per request |
| Writes per step at W = 256 | About 162 MiB plus reorder reads | About 54 MiB, no reorder |
| Beam fan-out | Copy or scatter state | Append current row; children read through ancestry |
| Consistency with OneLA | Reintroduces per-beam state movement | Fully append-only, shares ancestry with GTRs |
| Kernel logic | Read three state frames directly | Gather three ancestral frames, then convolve; replay depth is fixed at three |

Notes:

- Raw records match the native convolution input dtype (BF16). The
  convolution, SiLU and GDN rounding order must be revalidated against the
  vLLM 0.36 GDN kernels; they differ from the v0.34 packed Decode path used
  by the reference implementation.
- Prompts shorter than three tokens must be checked against the native
  Prefill padding behavior so the replay boundary matches.

### Storage and lifecycle

- OneLA storage is owned by the GR session, not the native Mamba cache.
- A batch can contain multiple prompts. Each request gets its own `S_ctx`,
  GTR log and raw ring region.
- First implementation may bound `max_new_tokens` and use a fixed step ring
  for raw records. A tiered overflow allocation can follow once long
  outputs are required.
- GTR records are retained for every step because projection replay walks
  the full ancestry. Raw records are retained for the last three steps
  only.

## Code changes

### Existing blockers

| Location | Current behavior | Required change |
| --- | --- | --- |
| `vllm_gr/config/execution.py` | Rejects `is_hybrid` models | Add an exact Qwen3.5-0.8B geometry check and OneLA admission rules; other hybrid models stay rejected |
| `vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py` | Rejects `is_hybrid`; requires one KV group and `BeamAttentionImpl` on every layer | Allow full-attention plus Mamba KV groups; validate full-attention and GDN layers separately; revalidate loaded model and cache layout on the Worker |
| `vllm_gr/v1/core/sched/beam_async_scheduler.py`, `vllm_gr/v1/beam/dispatch.py` | Assume one KV group | Select the dense full-attention group explicitly; handle Mamba group allocation, leases, rollback and release; keep `kv_blocks[request][block]` shape for the dense group |
| `vllm_gr/v1/worker/runner.py` (`initialize_gr_attention`) | Requires every layer with `attn_backend` to use `BeamAttentionBackend` | Allow `GDNAttentionBackend` layers and bind GR GDN Decode targets to them |
| `vllm_gr/models/__init__.py`, `vllm_gr/models/qwen3.py` | Recognize only `qwen3` and `qwen3_moe`; projection capabilities only for Qwen3 | Add `qwen3_5_text` feature entry; keep sliced, transposed and streaming head paths disabled for this model |
| `vllm_gr/platforms/interface.py` (`get_attn_backend_cls`) | CUSTOM returns the Beam backend for attention layers | Confirm the override applies only to full-attention layers; GDN layers keep their native backend |
| `vllm_gr/v1/beam/session.py`, `vllm_gr/v1/worker/cuda/beam_state.py` | Suffix KV and beam state reordering | Reuse ancestry; exclude GDN from KV reordering and update record ancestry instead |
| Attention backends and graph capture | Full-attention only | Add GDN OneLA metadata, execution and fixed-address graph buffers |

### New or extended modules

| Module | Responsibility |
| --- | --- |
| `vllm_gr/models/qwen3_5.py` | Model identification, geometry validation, feature entry and native logits verification |
| `vllm_gr/config/execution.py` | Exact capability check: model type, layer types, head geometry, eager/BF16, fixed beam width |
| GDN Decode adapter | Intercept Qwen GDN Decode core and route it to OneLA while keeping native Prefill |
| OneLA storage | `S_ctx` snapshot and packing, GTR and raw log management, ancestry routing, ring and overflow policy |
| OneLA replay ops (`vllm_gr/ops/cuda/`) | Ordered, projection and compact replay; fused shared-context kernel; convolution history replay |
| GDN metadata | Per-row request slot, `S_ctx` address, replay depth, ancestor table and record write position; separate from attention metadata |
| Graph support | Fixed-address GTR, raw and ancestry buffers; device-side replay depth; eager and whole-step graph replay |

### Configuration and documentation

- Add configuration for the replay mode (ordered, projection or compact),
  `max_new_tokens` or raw ring capacity, and the OneLA admission switch,
  following the existing configuration schema.
- If any runtime patches target vLLM GDN or hybrid runner code, update
  `docs/design/runtime_patch_inventory.md` and
  `docs/design/patch_inventory.yaml`.
- Update configuration reference, supported-model matrix and limitations.

## Reference implementation

An internal vLLM 0.34 based implementation of Qwen3.5-0.8B OneLA already
exists in a fork of this project. It should be used as a porting baseline
rather than rewritten from scratch. Its design matches this RFC:

- native GDN Prefill produces the initial state;
- one prompt state snapshot plus convolution window per request and layer;
- ancestral replay during Decode;
- append-only raw pre-convolution history for the convolution window;
- ordered replay by default, with optional projection and compact modes;
- eager execution and CUDA Graph support.

Porting to vLLM 0.36.0rc1 requires revalidation or adaptation of:

1. Qwen3.5 model and GDN layer APIs (layer names, `forward_cuda`, fused
   projections and norms, custom-op invocation, `no_compile_layers` mapping).
2. GDN metadata, Mamba state layout, state dtypes and block-table semantics.
3. GDN packed Decode and ReplaySSM arithmetic and rounding order.
4. ModelRunner V2, hybrid KV cache manager and stage adapter changes.
5. v0.34-specific workarounds that should be removed rather than copied.

## Validation and testing

- **CPU / L1:** reference tests for GTR replay mathematics, including GQA,
  fan-out, beam reordering, output length 1, beam width 1 and 256, invalid
  or empty ancestry, and short-prompt convolution boundaries.
- **GPU / L2-L3:** kernel versus torch reference parity; native vLLM versus
  GR at beam width 1 token by token; GR FullState versus OneLA at wide
  beams; shape sweeps over heads, beam widths and batch sizes.
- **Graph / L4:** Prefill graph, whole-step Decode graph capture and
  replay, multi-prompt batches, dynamic beam widths and long prompts with
  short SID outputs.
- **Accuracy:** FP32 reference error, BF16 rounding consistency and
  convolution/SiLU rounding order.
- **Performance / L5:** Decode-forward speedup, persistent state capacity,
  write volume and DRAM traffic, reported using the project benchmark
  policy.
- Keep a FullState path as the regression oracle in addition to OneLA.

## Detailed design

### State layouts and sizing

All OneLA storage is owned by the GR session and laid out per request so a
batch of up to eight prompts can execute independently.

| Buffer | Layout per request | Dtype | Size per layer and beam |
| --- | --- | --- | --- |
| `S_ctx` | `[layers, 16, 128, 128]`, packed as high and low BF16 planes | BF16 pair | 64 KiB per beam-equivalent request slot |
| Prompt convolution tail | `[layers, 6144, 3]` copied from native `conv_state` | BF16 | Once per request |
| GTR log | `[layers, steps, rows, 16, (1 + 128 + 128)]`; about 4128 BF16 values per layer and beam | BF16 | About 8 KiB per step |
| Raw QKV ring | `[layers, ring, rows, 6144]` | BF16 | 12 KiB per step; three or four steps retained |
| Ancestry | Existing parent history or compact slot table for the retained steps | int32 | Small metadata |

Sizing notes:

- `S_ctx` is a single FP32 state per request and GDN layer. Packing it into
  two BF16 planes keeps the prompt snapshot compact without discarding the
  low bits needed by long prompts.
- GTR records are append-only and retained for every Decode step because
  projection replay walks the full ancestry chain.
- Raw QKV records are only read for the last three ancestral frames, so the
  first implementation can keep a fixed ring. A tiered overflow allocation
  can be added when long outputs are required.
- Row masks distinguish active beams; inactive rows are neither written nor
  replayed.

### Replay mathematics

For one request, GDN layer and value head, the current step with query
`q_t`, key `k_t` and value `v_t` proceeds as follows.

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

| Color | Meaning |
| --- | --- |
| Green | Shared prompt-derived state. |
| Orange | Projection replay work. |
| Pink | Append-only transition records. |
| Cyan | Projection accumulators and current output. |

1. Normalize `q_t` and `k_t` with the model's L2 norm and epsilon, scale `q_t`
   by `1 / sqrt(d_k)`, and apply the width-4 causal convolution to the raw
   QKV frames `raw_{t-3..t}` followed by SiLU.
2. Initialize the two projection accumulators from the shared state:
   `u_q = S_ctx q_t`, `u_k = S_ctx k_t`.
3. Walk the ancestral GTRs from oldest to newest. For each record
   `r_j = (alpha_j, delta_j, k_j)`:
   `u_q = alpha_j * u_q + delta_j * (k_j^T q_t)` and
   `u_k = alpha_j * u_k + delta_j * (k_j^T k_t)`.
4. Compute the current transition and output:
   `delta_t = beta_t * (v_t - alpha_t * u_k)` and
   `o_t = alpha_t * u_q + delta_t * (k_t^T q_t)`.
5. Append `r_t = (alpha_t, delta_t, k_t)` to the GTR log and the current
   raw QKV vector to the raw ring.

The kernel must match the native GDN gate arithmetic and rounding order.
Ordered replay follows the native operation order first; projection and
compact replay are performance variants of the same mathematics.

### Prefill handoff protocol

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

1. Run the native vLLM Prefill forward for all request groups. During the
   forward, capture the native GDN state-slot indices from the GDN metadata
   while the forward context is live, and apply the same request
   permutation as the sampled logits rows.
2. After Prefill completes, for each request and GDN layer:
   - gather `S_ctx` from the native recurrent state slot and pack it;
   - copy the three-frame convolution window from the native `conv_state`.
3. Bind each GDN layer name to its OneLA owner. The native state slots are
   then no longer read or written by Decode and may follow their normal
   native lifecycle.

Validation at this boundary checks the actual layer count, layer kinds,
state shapes, dtypes and cache group layout. Unsupported layouts are
rejected before any state is written.

### Decode step ordering and ancestry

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

| Color | Meaning |
| --- | --- |
| Green | Shared prompt-derived state. |
| Pink | Immutable physical records written once per step and row. |
| Cyan | Logical beam that references records through ancestry. |

Fan-out and duplication change only the ancestry mapping; sibling rows can
reference the same parent record without copying it.

1. Forward all beam rows through the model. Full-attention layers use the
   existing shared-prefix and suffix-pool path. GDN layers use OneLA replay
   and write their output; no per-beam recurrent state is materialized.
2. Run candidate scoring, constraints and beam selection as today.
3. Update the ancestry mapping from the selected parent indices. Append the
   new step's GTR and raw QKV records for the active rows. Do not reorder or
   copy any GDN record.
4. For the next step, a beam reads its GTRs through ancestry and gathers its
   last three raw QKV frames through the same ancestry mapping.

The ancestry mapping can reuse `history_parent_ids` directly. If kernel
lookup through the parent history is too indirect, precompute a compact
ancestor-slot table for the retained raw frames only; this table is derived
metadata and does not change record ownership.

### Multi-prompt batch and graph execution

- GR batches contain up to eight prompts. Each request owns an independent
  `S_ctx`, GTR log and raw ring region; the worker flattens rows in
  request-major order.
- First milestone executes eagerly. Whole-step CUDA Graph capture follows
  once numerical parity is established.
- Graph replay requires fixed addresses for `S_ctx`, GTR, raw ring and
  ancestry buffers, a device-side replay-depth value, and fixed-shape
  ancestor tables. Replay depth must not be read on the host.
- Graph capture is validated for each supported batch size, beam width and
  replay mode. Dynamic beam widths require separate captured shapes.

### Kernel structure

The fused GDN Decode kernel follows the OneLA shared-context layout:

1. Each thread block owns a `B_V`-row value-dimension tile and a group of
   beam rows. It loads the corresponding `S_ctx` tile once and reuses it
   across the beam group.
2. It gathers the three ancestral raw QKV frames, performs the width-4
   depthwise convolution and SiLU, and normalizes the current query and key.
3. It initializes the two projection accumulators and replays the ancestral
   GTR chain entirely on chip.
4. It computes the current transition and output, writes the output, and
   appends the new GTR and raw record.
5. No intermediate `d_v * d_k` state matrix is materialized or written back.

An ordered torch or Triton reference implementation is kept for numerical
testing and for CPU/CI coverage before the fused kernel is enabled.

### Startup validation and configuration

The Qwen3.5-0.8B OneLA path is admitted only when all of these hold:

- the text config is `qwen3_5_text` in text-only mode;
- `layer_types` matches three GDN layers followed by one full-attention layer
  for six blocks;
- GDN key and value heads are 16 with K = V = 128 and convolution width 4;
- full attention uses 8 query heads, 2 KV heads and head size 256;
- CUDA, BF16, eager or explicitly supported graph mode, CUSTOM attention
  backend, fixed beam width and no prefix caching, LoRA, KV transfer,
  speculative decoding or User KV;
- the Worker revalidates the loaded model, cache groups, state shapes and
  dtypes before accepting a session.

Configuration additions:

- replay mode: `ordered` (default), `projection` or `compact`;
- `max_new_tokens` bound or raw ring capacity;
- explicit OneLA enable/disable switch.

## Discussion points

1. **Hybrid KV group ownership.** Should GDN state be managed through
   native `MambaSpec` groups for the full session, or should GR own the
   Decode state while only using native groups during Prefill? The RFC
   recommends native Prefill followed by a one-time snapshot into GR-owned
   Decode storage. Feedback is requested on scheduler lease/rollback
   semantics and on whether keeping native groups alive longer would
   simplify allocation.
2. **`S_ctx` precision.** Is a BF16 high/low packing acceptable, or should
   `S_ctx` stay FP32 in GR storage? The tradeoff is memory and bandwidth
   versus exactness against the native FP32 state.
3. **Convolution history limit.** Is a fixed raw ring with a bounded
   `max_new_tokens` acceptable for the first phase, or should tiered
   overflow allocation be included immediately? What output-length bound
   should be exposed?
4. **Replay mode rollout.** Should the first milestone ship ordered replay
   only, or also projection and compact modes behind flags? What accuracy
   threshold is required before enabling compact mode?
5. **Ancestry representation.** Is reusing `history_parent_ids` directly
   acceptable, or should the implementation always materialize compact
   ancestor-slot tables for the last three frames to simplify graph replay?
6. **Graph scope.** Should eager execution be the only supported mode for
   the first milestone, with whole-step graph capture added after parity?
   Which batch sizes and beam widths must be captured first?
7. **GDN interception point.** Is intercepting the GDN Decode core through
   a per-forward layer mapping stable across vLLM 0.36, or should the change
   be an explicit GR model wrapper or a maintained runtime patch?
8. **Multi-prompt batch layout.** Should each prompt own a separate storage
   region, or should one flattened region cover the whole batch? Feedback on
   the memory budget at beam widths 256 and 1024 is welcome.
9. **Sliced head follow-up.** What accuracy and performance evidence should
   gate enabling sliced, transposed or streaming LM-head paths for Qwen3.5
   later?
10. **Acceptance thresholds.** What error tolerance should gate correctness
    against the FP32 FullState oracle (for example, the paper reports a
    maximum absolute error of 4.88e-4 against FP32 FullState)?
11. **FullState oracle.** Should the FullState path remain a user-visible
    mode or only a test oracle?
12. **Branch and upstreaming.** Should the implementation land on the main
    repository `gdn` branch first, and what should be upstreamed as a
    runtime patch versus kept in vLLM-GR?

## Risks and open questions

| Risk or open question | Description |
| --- | --- |
| Version upgrade | rc0 to rc1 does not touch these modules, but the repository pin and related contracts still need updating |
| Hybrid KV group changes | Scheduler, allocator and stage metadata assume one KV group; lifecycle correctness across scan, session and abort must be verified |
| GDN arithmetic order | vLLM 0.36 may change packed Decode, ReplaySSM or fused norm ordering relative to v0.34; ordered replay needs recalibration |
| Numerical precision | Packing `S_ctx` (for example BF16 high plus low) affects error; the acceptable error threshold against FP32 must be defined |
| Output length limit | The first phase uses a fixed raw ring; the `max_new_tokens` bound and overflow behavior must be decided |
| State lifetime | Native Mamba state slots are released or reused after Prefill; Decode must not touch them after the handoff |
| Graph compatibility | Record write addresses, variable replay depth and multi-prompt layout must satisfy fixed-address graph constraints |
| Work branch | Implementation is planned on the `gdn` branch of the main vLLM-GR repository; confirm before starting |

## Implementation phases

### P0: Environment and version baseline

- Update `requirements/cuda.txt`, `requirements/npu.txt`,
  `vllm_gr/platforms/compat.py` and related contract tests or CI resolvers
  to `0.36.0rc1`.
- Fix the runtime environment to install vLLM 0.36.0rc1; the current
  environment still has vLLM 0.22.1.
- Acceptance: existing baseline and import checks pass.

### P1: Integration skeleton

- Allow hybrid models; support scheduling, allocation, release and Worker
  validation for full-attention plus Mamba KV groups.
- Add exact Qwen3.5-0.8B geometry recognition; keep native `compute_logits`
  and disable sliced head paths.
- Wire native Prefill and the Prefill-to-Decode state snapshot.
- Intercept GDN Decode with a straightforward FullState reference path as
  the correctness oracle.
- Acceptance: tiny or real Qwen3.5-0.8B matches native vLLM token by token
  at beam width 1; multi-prompt batches run.

### P2: OneLA numerical baseline

- Port ordered replay and branch-aware convolution history (Option B).
- Implement `S_ctx`, GTR, ancestry and raw ring storage and routing.
- Match FullState and native vLLM for identical inputs and beam decisions
  at every step.
- Cover output lengths 1 to 7, beam widths 1, 64, 128 and 256, multiple
  prompts, dynamic widths, empty ancestry and short prompts.
- Acceptance: accuracy, memory and bandwidth report meets the agreed
  threshold.

### P3: Performance and graph execution

- Add projection and compact replay plus the fused shared-context GDN
  kernel.
- Integrate GR Decode graphs with fixed buffer addresses, device-side
  replay depth and ancestry tables, and whole-step capture and replay.
- Measure multi-prompt, wide-beam and long-prompt short-SID workloads.
- Acceptance: report Decode-forward speedup, state capacity, DRAM traffic
  and accuracy against FullState and ReplaySSM.

### P4: Configuration, documentation and regression

- Add configuration fields, defaults, startup validation and error
  messages.
- Update patch inventory for any runtime patches.
- Add tests with exactly one L1-L5 level and at least one platform marker;
  `--strict-test-levels` must pass.
- Record hardware, runtime, model, runner, graph mode and output location
  per the benchmark policy, keeping functional, accuracy and performance
  claims separate.
