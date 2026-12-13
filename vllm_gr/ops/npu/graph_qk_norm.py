# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Strided head-wise RMSNorm for Qwen3 Q/K views of a packed QKV projection."""

import torch
import triton
import triton.language as tl


@triton.jit
def _qk_norm(X, Weight, Out, Inv, ROWS: tl.constexpr, HEADS: tl.constexpr):
    start = tl.program_id(0) * ROWS
    head = tl.arange(0, ROWS * HEADS)
    col = tl.arange(0, 128)
    # X already points at Q or K. Skip the other two projections between rows.
    base = (start + head // HEADS) * 4096 + (head % HEADS) * 128
    x = tl.load(X + base[:, None] + col[None, :]).to(tl.float32)
    weight = tl.load(Weight + col).to(tl.float32)
    variance = tl.sum(x * x, 1) * (1.0 / 128) + 1.0e-6
    inv = tl.rsqrt(variance)
    result = (x * inv[:, None]) * weight[None, :]
    out_row = start * HEADS + head
    tl.store(Out + out_row[:, None] * 128 + col[None, :], result)
    tl.store(Inv + out_row, inv)


def try_qk_norm(x, weight):
    """Return contiguous BF16 activations and FP32 inverse RMS, or defer to Ascend."""
    if not (
        x.ndim == 3
        and x.shape[0] in (512, 4096)
        and x.shape[1] in (8, 16)
        and x.shape[2] == 128
        and x.stride() == (4096, 128, 1)
        and x.device.type == "npu"
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.shape == (128,)
        and weight.is_contiguous()
    ):
        return None
    rows, heads, _ = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    inv = torch.empty((rows, heads, 1), device=x.device, dtype=torch.float32)
    _qk_norm[(rows // 4,)](x, weight, out, inv, 4, heads)
    return out, inv
