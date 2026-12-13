# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Opt-in Ascend V2 K/V append for OneRec. Both metadata tensors stay live on device."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
import triton
import triton.language as tl

_capturing = ContextVar("gr_decode_cache_append", default=False)


@contextmanager
def capture_append():
    token = _capturing.set(True)
    try:
        yield
    finally:
        _capturing.reset(token)


def append_for_capture(pool_k, pool_v, key, value, slots, step):
    if not _capturing.get() or pool_k.shape[:2] not in ((1, 128), (4, 128)):
        return False
    if pool_k.dtype != torch.bfloat16 or pool_k.shape[3] != 2:
        return False
    return try_append(pool_k, pool_v, key, value, slots, step)


@triton.jit
def _append(
    Key,
    Value,
    PoolK,
    PoolV,
    Slots,
    Step,
    WIDTH: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCKS: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    request = pid // (WIDTH // TILE)
    first = pid % (WIDTH // TILE) * TILE
    slot = tl.load(Slots + request)
    pos = tl.load(Step) - 1
    if (slot >= 0) & (slot < BLOCKS) & (pos >= 0) & (pos < STEPS):
        # Source rows may be views of the interleaved per-token QKV projection.
        row = pid * TILE + tl.arange(0, TILE)
        cols = tl.arange(0, 1024)
        key = tl.load(Key + row[:, None] * K_STRIDE + cols[None, :])
        value = tl.load(Value + row[:, None] * V_STRIDE + cols[None, :])
        head = (slot * WIDTH + first) * 8 + tl.arange(0, TILE * 8)
        dst = (head[:, None] * STEPS + pos) * 128 + tl.arange(0, 128)[None, :]
        tl.store(PoolK + dst, tl.reshape(key, (TILE * 8, 128)))
        tl.store(PoolV + dst, tl.reshape(value, (TILE * 8, 128)))


def try_append(pool_k, pool_v, key, value, slots, step, tile=0):
    """Return False before any write for unsupported layouts. Never retry a launch."""
    blocks, width, heads, steps, dim = pool_k.shape
    batch = slots.numel()
    rows = batch * width
    if not (
        pool_k.device.type == "npu"
        and (heads, dim) == (8, 128)
        and width in (32, 64, 128, 256)
        and 1 <= batch <= blocks
        and 1 <= steps <= 8
        and pool_k.numel() < 2**31
        and pool_k.shape == pool_v.shape
        and pool_k.dtype == pool_v.dtype == key.dtype == value.dtype
        and pool_k.dtype in (torch.bfloat16, torch.float16)
        and pool_k.device
        == pool_v.device
        == key.device
        == value.device
        == slots.device
        == step.device
        and pool_k.is_contiguous()
        and pool_v.is_contiguous()
        and key.shape == value.shape == (rows, 8, 128)
        and key.stride()[1:] == value.stride()[1:] == (128, 1)
        and key.stride(0) in (1024, 2048, 3072, 4096)
        and value.stride(0) in (1024, 2048, 3072, 4096)
        and slots.shape == (batch,)
        and step.shape == (1,)
        and slots.dtype == step.dtype == torch.int32
        and slots.is_contiguous()
        and step.is_contiguous()
    ):
        return False
    if not tile:
        tile = 4 if rows <= 128 else (8 if rows <= 256 else 16)
    if tile not in (2, 4, 8, 16):
        raise ValueError("tile must be 0 (auto), 2, 4, 8 or 16")
    # Integer views preserve BF16/FP16 payloads exactly, including NaNs and signed zero.
    _append[(rows // tile,)](
        key.view(torch.int16),
        value.view(torch.int16),
        pool_k.view(torch.int16),
        pool_v.view(torch.int16),
        slots,
        step,
        width,
        steps,
        blocks,
        key.stride(0),
        value.stride(0),
        tile,
    )
    return True
