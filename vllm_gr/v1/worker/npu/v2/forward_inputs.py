# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Small per-runner caches for immutable Ascend Beam input tensors."""

from __future__ import annotations

import os
from functools import lru_cache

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
