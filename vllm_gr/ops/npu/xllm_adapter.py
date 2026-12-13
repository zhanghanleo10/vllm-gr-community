# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Pack and unpack fixed-width xLLM inputs on Ascend without changing ranking."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(
    Scores,
    Valid,
    Sequence,
    Logprobs,
    Legal,
    Parents,
    Candidates,
    Padded,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
    COLS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = row < ROWS
    score = tl.load(Scores + row, mask=active, other=0).to(tl.float32)
    valid = tl.load(Valid + row, mask=active, other=0) != 0
    score = tl.where(valid, score, -float("inf"))
    tl.store(Parents + row, score, mask=active)
    for step in tl.static_range(STEPS):
        token = tl.load(Sequence + row * STEPS + step, mask=active, other=0)
        tl.store(Padded + row * (STEPS + 1) + step, token, mask=active)
    tl.store(Padded + row * (STEPS + 1) + STEPS, 0, mask=active)
    col = tl.arange(0, COLS)
    off = row[:, None] * K + col[None, :]
    take = active[:, None] & (col[None, :] < K)
    prob = tl.load(Logprobs + off, mask=take, other=0).to(tl.float32)
    allowed = tl.load(Legal + off, mask=take, other=0) != 0
    # Only test the sum. Native selection adds the parent itself.
    total = score[:, None] + prob
    keep = allowed & (total > -float("inf")) & (total < float("inf"))
    tl.store(Candidates + off, tl.where(keep, prob, -float("inf")), mask=take)


@triton.jit
def _unpack(
    Index,
    Selected,
    Sequence,
    Prefix,
    OldHistory,
    Tokens,
    Scores,
    History,
    Valid,
    RawParent,
    RawPrefix,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    OUT: tl.constexpr,
    STEPS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = slot < N
    base = (slot // OUT) * WIDTH
    index = tl.load(Index + slot, mask=active, other=0).to(tl.int32)
    parent = index - base
    if GROUP:
        # The KV operator consumes all lanes, including masked survivors.
        prefix = tl.load(Prefix + slot, mask=active, other=0).to(tl.int32)
        tl.store(RawParent + slot, parent, mask=active)
        tl.store(RawPrefix + slot, prefix - base, mask=active)
    score = tl.load(Selected + slot, mask=active, other=-float("inf")).to(tl.float32)
    valid = active & (score > -float("inf")) & (score < float("inf"))
    tl.store(Scores + slot, tl.where(valid, score, -float("inf")), mask=active)
    tl.store(Valid + slot, valid, mask=active)
    loc = slot * (STEPS + 1)
    for step in tl.static_range(STEPS + 1):
        token = tl.load(Sequence + loc + step, mask=valid, other=0)
        tl.store(Tokens + loc + step, token, mask=active)
    for step in tl.static_range(STEPS):
        h = tl.load(OldHistory + index * STEPS + step, mask=valid, other=0)
        tl.store(History + loc + step, h, mask=active)
    tl.store(History + loc + STEPS, tl.where(valid, parent, 0), mask=active)


def pack_xllm(
    previous, token_ids, logprobs, valid_mask, workspace
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, width, steps = previous.sequences.shape
    rows, k = batch * width, token_ids.shape[1]
    scratch, sorted_scores, _ = workspace.scores_view(batch, width, k)
    candidates = scratch.view(rows, k)
    parents = sorted_scores.view(-1)[:rows].view(rows, 1)
    padded = torch.empty((batch, width, steps + 1), dtype=torch.int32, device=token_ids.device)
    block = 8
    _pack[(triton.cdiv(rows, block),)](
        previous.scores.contiguous(),
        previous.valid_mask.contiguous(),
        previous.sequences.contiguous(),
        logprobs.contiguous(),
        valid_mask.contiguous(),
        parents,
        candidates,
        padded,
        rows,
        k,
        steps,
        block,
        triton.next_power_of_2(k),
    )
    return parents, token_ids.contiguous(), candidates, padded


def unpack_xllm(previous, indices, selected, sequences, prefix, width, workspace):
    batch, input_width, steps = previous.sequences.shape
    tokens, scores, history, valid, _ = workspace.output_view(
        previous, batch, width, steps + 1, torch.int32
    )
    n = batch * width
    # Native decisions never use the int64 sort permutation. Reuse its bytes
    # for the two int32 KV inputs while leaving both history banks untouched.
    parent, counts = workspace.sorted_indices[:n].view(torch.int32).view(2, n).unbind(0)
    block = 32
    _unpack[(triton.cdiv(n, block),)](
        indices,
        selected,
        sequences,
        indices if prefix is None else prefix,
        previous.parent_history.contiguous(),
        tokens,
        scores,
        history,
        valid,
        parent,
        counts,
        n,
        input_width,
        width,
        steps,
        prefix is not None,
        block,
    )
    return tokens, scores, history, valid, parent, counts
