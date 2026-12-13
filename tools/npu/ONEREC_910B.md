# OneRec on Ascend 910B

This experiment uses the V2 graph runner on a single Ascend 910B1. The reference
is vllm-project/vllm-gr at `da17be75e399bddf5cbce8a2ef9bd452116f4216`.
The host scheduler reuses the validated member order and builds rejection
diagnostics lazily. The V2 input builder expands contiguous slot ranges one
KV page at a time, including partial pages and nonzero prefix offsets.
All device fast paths below require explicit opt-in.

## Reproduce the device configuration

Set these variables in the candidate process before importing vLLM-GR.
Leave them unset in the stock process. Restart after changing them.

```bash
export VLLM_GR_NPU_XLLM_ADAPTER=1
export VLLM_GR_NPU_REC_METADATA=1
export VLLM_GR_NPU_SAMPLE_GRAPH=1
export VLLM_GR_NPU_PREFILL_INPUT_CACHE=1
export VLLM_GR_NPU_PACK_PREFILL=1
export VLLM_GR_NPU_DECODE_STEP_CACHE=1
export VLLM_GR_TRITON_CACHE_APPEND=1
export VLLM_GR_TRITON_PREFILL_KV=1
export VLLM_GR_TRITON_GRAPH_ROPE=1
export VLLM_GR_TRITON_QK_NORM=1
export VLLM_GR_NPU_PROJECT_TO_SAMPLE=1
```

| Component | Behavior |
|---|---|
| xLLM adapter | Pack fixed-width candidates and unpack native decisions on device. Keep native ranking and FP32 scores. |
| Compact constraint metadata | Map local prefixes and global token IDs using integer kernels and the active table. |
| Sample graphs | Capture three constrained decisions for BF16, B=4, W=K=128, root 0 and 128 returned sequences. Recheck the version, bank and workspace bindings on reuse. |
| Prefill inputs | Cache two immutable position and row selections per runner. Token IDs, slots and page tables remain live. |
| Prefill upload | Copy live int64 token IDs, int32 slots and the padded int32 block table in one pinned transfer for 512 or 4096 rows with a Beam prefix table and int32 slot capacity. Create the temperature scalar directly on device. |
| Decode inputs | Reuse the first two step scalars and small prompt-length and position tensors keyed by lengths and width schedule. Update the bound step on FULL replay. |
| Decode KV | Append strided BF16 projections directly during capture for B=1 or 4, W=128 and two suffix slots. |
| Prefill KV | Scatter BF16 K/V words to live int32 slots for 512 or 4096 TND rows with eight KV heads of size 128. Preserve the FIA layout, mask and arithmetic. |
| Graph RoPE | Process four live positions per Triton program during Qwen3 graph execution. The capture thread selects the kernel for 512 or 4096 contiguous BF16 rows, 16 query heads, eight KV heads and full NeoX rotation of size 128. Other layouts use the installed operator. |
| Q/K RMSNorm | Read BF16 Q and K projections directly at stride (4096, 128, 1) with 16 or eight heads and epsilon 1e-6. Keep FP32 reduction and inverse RMS. Requires Graph RoPE. |
| LM head | Keep the linear projection, soft cap and scaling. Write padded logits into a compatible sample graph input. Requires sample graphs. |

For the separate generic TopK test, `VLLM_GR_NPU_TOPK_8192=direct` enables one
stable row sort for contiguous BF16 logits of shape [128, 8192] or [512, 8192],
K=128 and tile size 4096. It preserves the two-tile FP32 normalization.
This switch was unset for constrained OneRec measurements.

The RoPE kernel reads the current position IDs on each replay. It computes
both halves in FP32 and rounds on the BF16 store. To check graph replay
against the installed Ascend operator, run the following in the candidate
checkout on an allocated NPU.

```bash
python -m pytest -q tests/kernels/test_graph_rope_npu.py \
    tests/v1/worker/test_ascend_forward_inputs_cpu.py
```

The `GR graph RoPE` log counts calls during two warmups and one capture.
A matching 28-layer model with both flags enabled reports 84 rotations
and 168 normalizations per captured graph. An unrecognized layout or
non-default epsilon uses the installed normalization operator.

## Optional native patch

The measurements also use a private copy of the xLLM operator package with
`select_unshared_kv` rebuilt for Ascend 910B. The patch tiles disjoint layers
in groups of up to 16 and preserves cross-core synchronization. It applies to
the xllm-ops revision pinned by `install_xllm_ops.sh`. Use a separate checkout
and keep the original operator package for the reference process.

```bash
root=$PWD
pin=d5694d2248e24902b5a6331aa909b283a38f5bd6
test "$(git -C "$XLLM_OPS_DIR" rev-parse HEAD)" = "$pin" || exit 1
patch_path="$root/tools/npu/patches/select_unshared_kv_910b.patch"
git -C "$XLLM_OPS_DIR" apply --check "$patch_path" &&
    git -C "$XLLM_OPS_DIR" apply "$patch_path"
```

Build in a matching CANN shell with the xLLM dependencies, including CATLASS,
initialized. From the patched `xllm_ops` subdirectory use a fresh build directory.

```bash
bash build.sh --pkg --ops=select_unshared_kv --soc=ascend910b --build-dir="$BUILD_DIR"
```

Stage the matching kernel objects and JSON descriptors under
`op_impl/ai_core/tbe/kernel/ascend910b/select_unshared_kv` in the private
operator package. Select that copy through `ASCEND_CUSTOM_OPP_PATH` and
its matching `op_api/lib` through `LD_LIBRARY_PATH` only in the candidate
process. The patched header has SHA-256
`6203ebfdba1f47e8f4566bf4e12d16d2555d23f3155c5cd19b1c945bfcb006db`.

## Validation

Use an allocated NPU and separate processes for the stock and candidate arms.
Keep the model, catalog, constraint artifact, prompt and graph configuration
identical. Use the source root of the relevant checkout as the working directory.
Set `MODEL`, `CATALOG`, `CONSTRAINT` and `RESULTS` to absolute paths.
Set `CANDIDATE` to the checkout that contains the patches. Start with a fresh
results directory.

```bash
mkdir -p "$RESULTS"
cp "$CANDIDATE/tests/e2e/run_offline_benchmark_npu.py" "$RESULTS/fullrank.py"
(cd "$RESULTS" && git apply "$CANDIDATE/tools/npu/patches/onerec_rank_audit.patch")
```

Use `ARM=stock` for the upstream checkout and `ARM=opt` for the candidate.
Run this command once for each arm. Verify the reported source path.

```bash
export PARITY_OUT="$RESULTS/$ARM.ranks"
test ! -e "$PARITY_OUT" || exit 1
PYTHONPATH="$PWD:${PYTHONPATH:-}" python "$RESULTS/fullrank.py" \
    --model "$MODEL" --catalog "$CATALOG" --constraint-artifact "$CONSTRAINT" \
    --prompt tests/resources/single_one_rec_prompt.txt --execution graph \
    --batch-size 4 --input-length 1024 --beam-width 128 --num-prompts 400 \
    --warmup-requests 4 --diagnostic-prompts 0 --output "$RESULTS/$ARM.json"
```

The audit writes the last five IDs and hexadecimal cumulative score at every
rank outside the fenced interval. It also runs 32 equal-length prompt variants
twice. Check outputs in order, including warmup, and inspect the separate miss
and hit distributions. Repeat with reversed process order in a fresh directory.

```bash
cmp "$RESULTS/stock.ranks" "$RESULTS/opt.ranks"
cmp "$RESULTS/stock.ranks.variants" "$RESULTS/opt.ranks.variants"
PYTHONPATH="$PWD:${PYTHONPATH:-}" python tools/npu/benchmark_prefill_kv.py \
    --pairs 200 --warmup 20 --out "$RESULTS/prefill.json"
```

For a comparison across both run orders, concatenate the two 100-sample
arrays for each arm and cache state before calculating percentiles. Check
that each stock and candidate run has 100 batches with zero cached tokens
per request on a miss and 896 on a hit. Use a separate diagnostic run with
`--num-prompts 128 --diagnostic-prompts 32` to inspect stage timings.
The stage events include execution and sampling within each stage. The
host residual includes work outside those events. Use only the canonical
wall-time samples for end-to-end comparisons.

The isolated Prefill KV benchmark alternates graph replay order, checks full cache contents
after page permutations and ragged writes, and reports NPU event and synchronized
wall time across 28 layers. Its scope excludes FIA, the rest of the transformer
and host scheduling.

## Longer runs and input diversity

For a larger tail-latency sample, use a separate results directory and run
the same command with `--num-prompts 1600`. This yields 400 logical batches
per cache state. The four warmup pairs are excluded from timing. Keep this
distribution separate from the two 100-batch runs.

For a separate ranking test, prepare a fresh copy of `fullrank.py` with
the rank audit patch as above. From the same clean results directory,
apply the additional patch before running either arm.

```bash
git apply "$CANDIDATE/tools/npu/patches/onerec_sid_history.patch"
```

Run the benchmark command with `--num-prompts 16` and the original batch
size, input length and beam width. This version replaces the text variants
with 128 synthetic histories. Each history resamples complete three-token
semantic IDs from the original prompt, retaining the boundaries and input
length. Each batch runs twice with the same salt per row. Compare the
variant files in order and check that the expected number of ranks is
present.

```bash
cmp "$RESULTS/stock.ranks.variants" "$RESULTS/opt.ranks.variants"
python - "$RESULTS/opt.ranks.variants" <<'PY'
import json
import sys
from pathlib import Path

seen, winners = set(), set()
total = 0
for i, line in enumerate(Path(sys.argv[1]).read_text().splitlines()):
    phase, keys, rows = json.loads(line)
    assert phase == ("cold", "repeat")[i % 2] and len(keys) == len(rows) == 4
    if i % 2:
        assert keys == previous
    else:
        previous = keys
    seen.update(keys)
    for row in rows:
        assert len(row) == 128
        winners.add(tuple(row[0][0]))
        total += len(row)
assert len(seen) == 128 and total == 32768
print(len(seen), "histories,", len(winners), "distinct winners,", total, "ranks")
PY
```

These tests check agreement with the stock runner. Measuring recommendation
quality requires a labeled evaluation set.
