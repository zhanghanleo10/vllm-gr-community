# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend Beam input uploads and per-runner caches for immutable tensors."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import torch


def make_prefill_cache():
    if os.getenv("VLLM_GR_NPU_PREFILL_INPUT_CACHE") != "1":
        return None

    # Cold and prefix-hit batches can alternate. Cache their exact values,
    # including logical output order, never token IDs, slots or block tables.
    @lru_cache(maxsize=2)
    def load(device, positions: tuple[int, ...], rows: tuple[int, ...] | None):
        return (
            torch.tensor(positions, dtype=torch.long, device=device),
            None if rows is None else torch.tensor(rows, dtype=torch.long, device=device),
        )

    return load


def make_decode_step_cache():
    if os.getenv("VLLM_GR_NPU_DECODE_STEP_CACHE") != "1":
        return None

    @lru_cache(maxsize=2)
    def load(device, step: int):
        # Give each step its own aligned, immutable one-based scalar. A FULL
        # replay still updates the tensor bound to the captured graph.
        return torch.full((1,), step + 1, dtype=torch.int32, device=device)

    return load


def decode_inputs(device, lengths, widths):
    """Return read-only prompt lengths and step-major replicated positions."""
    prefix_lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    positions = tuple(
        p + i for i, width in enumerate(widths) for p in lengths for _ in range(width)
    )
    sizes = tuple(len(lengths) * width for width in widths)
    return prefix_lens, torch.tensor(positions, dtype=torch.long, device=device).split(sizes)


def make_decode_input_cache():
    if os.getenv("VLLM_GR_NPU_DECODE_STEP_CACHE") != "1":
        return None
    return lru_cache(maxsize=2)(decode_inputs)


def upload_prefill_frame(device, token_ids, slots, padded_tables):
    """Copy the three live arrays together without retaining a mutable staging area."""
    rows = len(token_ids)
    batch = len(padded_tables)
    width = len(padded_tables[0])
    # The first two int32 words per token store the complete int64 ID. The
    # other two views are int32 and start on aligned boundaries for both buckets.
    host = torch.empty(
        3 * rows + batch * width,
        dtype=torch.int32,
        device="cpu",
        pin_memory=device.type == "npu",
    )
    words = host.numpy()
    words[: 2 * rows].view(np.int64)[:] = token_ids
    words[2 * rows : 3 * rows] = slots
    words[3 * rows :].reshape(batch, width)[:] = padded_tables
    frame = host.to(device, non_blocking=True)
    return (
        frame[: 2 * rows].view(torch.long),
        frame[2 * rows : 3 * rows],
        frame[3 * rows :].view(batch, width),
    )
