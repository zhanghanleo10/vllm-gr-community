# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Integer-only adapters for xLLM compact constraint tables on Ascend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _local_prefixes(
    prefixes,
    map_first,
    map_second,
    local,
    queries,
    ROWS: tl.constexpr,
    VOCAB: tl.constexpr,
    COMPACT: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = row < ROWS
    a = tl.load(prefixes + row * 3, mask=active, other=0)
    first_ok = (a >= 0) & (a < VOCAB)
    first = tl.load(map_first + tl.where(first_ok, a, 0))
    first = tl.where(first_ok, first, COMPACT - 1)
    if STEP == 2:
        b = tl.load(prefixes + row * 3 + 1, mask=active, other=0)
        second_ok = (b >= 0) & (b < VOCAB)
        second = tl.load(map_second + tl.where(second_ok, b, 0))
        second = tl.where(second_ok, second, COMPACT - 1)
        # Compact IDs are bounded by the admission guard. The final slot
        # is reserved for missing tokens and cannot hit a legal pair.
        query = first * COMPACT + second
    else:
        second = tl.full((BLOCK,), 0, tl.int32)
        query = first
    tl.store(local + row * 3, first, mask=active)
    tl.store(local + row * 3 + 1, second, mask=active)
    tl.store(local + row * 3 + 2, 0, mask=active)
    tl.store(queries + row, query.to(tl.int64), mask=active)


@triton.jit
def _global_tokens(
    local_ids,
    queries,
    positions,
    offsets,
    pair_keys,
    token_map,
    global_ids,
    valid_mask,
    STEP: tl.constexpr,
    N_PAIRS: tl.constexpr,
    MAP_SIZE: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    key = tl.load(queries + row).to(tl.int32)
    if STEP == 2:
        pos = tl.load(positions + row).to(tl.int32)
        safe = tl.minimum(pos, N_PAIRS - 1)
        found = (pos < N_PAIRS) & (tl.load(pair_keys + safe).to(tl.int32) == key)
        degree = tl.load(offsets + safe + 1) - tl.load(offsets + safe)
        count = tl.where(found, degree, 0)
    else:
        count = tl.load(offsets + key + 1) - tl.load(offsets + key)
    lane = tl.arange(0, BLOCK)
    active = lane < K
    index = row * K + lane
    valid = active & (lane < count)
    token = tl.load(local_ids + index, mask=active, other=0)
    safe_id = tl.maximum(0, tl.minimum(token, MAP_SIZE - 1))
    mapped = tl.load(token_map + safe_id).to(tl.int32)
    tl.store(global_ids + index, tl.where(valid, mapped, 0), mask=active)
    tl.store(valid_mask + index, valid, mask=active)


def prepare(prefixes, stage_vocab, step):
    rows = prefixes.shape[0]
    local = torch.empty_like(prefixes)
    queries = torch.empty(rows, dtype=torch.int64, device=prefixes.device)
    block = 64
    _local_prefixes[(triton.cdiv(rows, block),)](
        prefixes,
        *stage_vocab.prefix_token_maps,
        local,
        queries,
        rows,
        stage_vocab.prefix_token_maps[0].numel(),
        stage_vocab.vocab_size,
        step,
        block,
    )
    return local, queries


def finalize(token_ids, valid_mask, queries, tables, stage_vocab, step):
    rows, k = token_ids.shape
    pair_keys = tables[3]
    positions = torch.searchsorted(pair_keys, queries) if step == 2 else queries
    offsets = tables[4] if step == 2 else tables[1]
    mapping = stage_vocab.stage_token_ids[step]
    result = torch.empty_like(token_ids)
    _global_tokens[(rows,)](
        token_ids,
        queries,
        positions,
        offsets,
        pair_keys,
        mapping,
        result,
        valid_mask,
        step,
        pair_keys.numel(),
        mapping.numel(),
        k,
        max(32, triton.next_power_of_2(k)),
    )
    return result
