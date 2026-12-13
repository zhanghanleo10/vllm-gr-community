# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bitwise scatter from strided OneRec projections into paged TND Prefill KV."""

import torch
import triton
import triton.language as tl
from vllm.logger import init_logger

logger = init_logger(__name__)


@triton.jit
def _scatter(
    Key,
    Value,
    KeyCache,
    ValueCache,
    Slots,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    TILE: tl.constexpr,
):
    start = tl.program_id(0) * TILE
    rows = tl.arange(0, TILE)
    cols = tl.arange(0, 1024)
    first = tl.load(Slots + start)
    slots = tl.load(Slots + start + rows)
    # Check the entire tile on device. A replay can cross a request boundary
    # or route padding to scratch pages even when capture used sequential slots.
    breaks = tl.sum((slots != first + rows).to(tl.int32), axis=0)
    if (breaks == 0) & (first >= 0) & (first <= NUM_SLOTS - TILE):
        src = start + rows[:, None]
        dst = (first + rows[:, None]) * 1024 + cols[None, :]
        key = tl.load(Key + src * K_STRIDE + cols[None, :])
        tl.store(KeyCache + dst, key)
        value = tl.load(Value + src * V_STRIDE + cols[None, :])
        tl.store(ValueCache + dst, value)
    else:
        for offset in range(TILE):
            row = start + offset
            slot = tl.load(Slots + row)
            if (slot >= 0) & (slot < NUM_SLOTS):
                out = slot * 1024 + cols
                tl.store(KeyCache + out, tl.load(Key + row * K_STRIDE + cols))
                tl.store(ValueCache + out, tl.load(Value + row * V_STRIDE + cols))


def try_prefill_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots: torch.Tensor,
) -> bool:
    """Return False before any writes for an unsupported capture layout."""
    rows = slots.numel()
    if not (
        rows in (512, 4096)
        and slots.shape == (rows,)
        and slots.dtype == torch.int32
        and slots.is_contiguous()
        and key.device.type == "npu"
        and key.device == value.device == key_cache.device == value_cache.device == slots.device
        and key.dtype == value.dtype == key_cache.dtype == value_cache.dtype == torch.bfloat16
        and key.shape == value.shape == (rows, 8, 128)
        and key.stride()[1:] == value.stride()[1:] == (128, 1)
        and key.stride(0) in (1024, 4096)
        and value.stride(0) == 4096
        and key_cache.shape == value_cache.shape
        and key_cache.shape[1:] == (128, 8, 128)
        and key_cache.is_contiguous()
        and value_cache.is_contiguous()
        and rows * 1024 <= key_cache.numel() < 2**31
    ):
        return False

    # No rounding or NaN canonicalization. Replay reads the live int32 mapping
    # at its fixed graph address, just like npu_scatter_pa_kv_cache.
    tile = 16
    _scatter[(rows // tile,)](
        key.view(torch.int16),
        value.view(torch.int16),
        key_cache.view(torch.int16),
        value_cache.view(torch.int16),
        slots,
        key.stride(0),
        value.stride(0),
        key_cache.numel() // 1024,
        tile,
    )
    logger.info_once("Ascend TND Prefill direct KV scatter for %d rows", rows)
    return True
