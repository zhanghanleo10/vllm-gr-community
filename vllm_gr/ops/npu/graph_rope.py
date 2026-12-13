# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Four-token NeoX rotation for BF16 Ascend Beam graph capture."""

import torch
import triton
import triton.language as tl
from torch.utils._python_dispatch import TorchDispatchMode


@triton.jit
def _rotate(X, cos, sin, ROWS: tl.constexpr, HEADS: tl.constexpr):
    offsets = tl.arange(0, ROWS * HEADS)[:, None] * 128 + tl.arange(0, 64)[None, :]
    first = tl.reshape(tl.load(X + offsets), (ROWS, HEADS, 64)).to(tl.float32)
    second = tl.reshape(tl.load(X + offsets + 64), (ROWS, HEADS, 64)).to(tl.float32)
    # Keep the vendor's FP32 product order and round only on BF16 store.
    lo = first * cos - second * sin
    hi = second * cos + first * sin
    tl.store(X + offsets, tl.reshape(lo, (ROWS * HEADS, 64)))
    tl.store(X + offsets + 64, tl.reshape(hi, (ROWS * HEADS, 64)))


@triton.jit
def _rotate_qk(Query, Key, Positions, Cache, ROWS: tl.constexpr):
    start = tl.program_id(0) * ROWS
    positions = tl.load(Positions + start + tl.arange(0, ROWS)).to(tl.int32)
    offsets = positions[:, None] * 128 + tl.arange(0, 64)[None, :]
    cos = tl.load(Cache + offsets).to(tl.float32)[:, None, :]
    sin = tl.load(Cache + offsets + 64).to(tl.float32)[:, None, :]
    _rotate(Query + start * 2048, cos, sin, ROWS, 16)
    _rotate(Key + start * 1024, cos, sin, ROWS, 8)


def try_rotate(positions, query, key, cache, head_size, rotary_dim, neox):
    """Use the live position tensor on every replay, including repeated Beam rows."""
    if not (
        head_size == rotary_dim == 128
        and neox is True
        and key is not None
        and cache is not None
        and positions.ndim == 1
        and positions.numel() in (512, 4096)
        and positions.dtype in (torch.int32, torch.int64)
        and query.device.type == "npu"
        and query.device == key.device == positions.device == cache.device
        and query.dtype == key.dtype == torch.bfloat16
        and cache.dtype in (torch.bfloat16, torch.float32)
        and cache.ndim == 2
        and cache.shape[1] == 128
        and 0 < cache.numel() < 2**31
        and query.shape == (positions.numel(), 2048)
        and key.shape == (positions.numel(), 1024)
        and query.is_contiguous()
        and key.is_contiguous()
        and positions.is_contiguous()
        and cache.is_contiguous()
    ):
        return False

    rows = positions.numel()
    _rotate_qk[(rows // 4,)](query, key, positions, cache, 4)
    return True


class CaptureRoPE(TorchDispatchMode):
    """Scope Q/K normalization and rotation to the capture thread."""

    def __init__(self, *, qk_norm=False):
        super().__init__()
        packet = getattr(torch.ops.vllm, "npu_rotary_embedding", None)
        self._op = getattr(packet, "default", None)
        self.count = 0
        self.norm_count = 0
        self._norm_op = None
        if qk_norm:
            packet = getattr(torch.ops.npu, "npu_rms_norm", None)
            op = getattr(packet, "default", None)
            if op is not None:
                params = op._schema.arguments
                # Default-valued arguments can be omitted by the dispatcher.
                if len(params) == 3 and params[2].default_value == 1e-6:
                    self._norm_op = op

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is self._norm_op and not kwargs and len(args) == 2:
            from .graph_qk_norm import try_qk_norm

            result = try_qk_norm(*args)
            if result is not None:
                self.norm_count += 1
                return result
        if func is self._op and not kwargs and len(args) == 7 and try_rotate(*args):
            self.count += 1
            return args[1], args[2]
        return func(*args, **(kwargs or {}))
