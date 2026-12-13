# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Same-device native vs direct K/V scatter. Timings cover all layers of one Prefill."""

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any

import torch
import torch_npu
import triton

from vllm_gr.ops.npu import prefill_kv


def stats(samples: list[list[float]]) -> dict[str, list[float]]:
    def q(x: list[float]) -> list[float]:
        if not all(math.isfinite(i) and i > 0 for i in x):
            raise RuntimeError("Invalid timing sample")
        return [median(x), sorted(x)[math.ceil(0.99 * len(x)) - 1]]

    a, b = map(q, samples)
    return dict(base_ms=a, opt_ms=b, reduction_pct=[100 * (1 - y / x) for x, y in zip(a, b)])


def capture(fn: Callable[[], None]) -> Callable[[], None]:
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            fn()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            fn()
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()
    return graph.replay


def case(rows: int, args: argparse.Namespace, layers: int = 28) -> dict[str, Any]:
    key = torch.randn(layers, rows, 8, 128, dtype=torch.bfloat16, device="npu")
    value = torch.randn(layers, rows, 32, 128, dtype=torch.bfloat16, device="npu")[:, :, 24:]
    banks = torch.zeros(2, layers, 2, rows // 128 + 2, 128, 8, 128, dtype=key.dtype, device="npu")
    order = torch.arange(rows, dtype=torch.int32)
    slots = order.to("npu")
    views = [list(zip(key, value, bank)) for bank in banks]

    def stock() -> None:
        for k, v, caches in views[0]:
            torch_npu.npu_scatter_pa_kv_cache(
                key=k.contiguous(),
                value=v.contiguous(),
                key_cache=caches[0],
                value_cache=caches[1],
                slot_mapping=slots,
                cache_mode="Norm",
            )

    def direct() -> None:
        for k, v, caches in views[1]:
            if not prefill_kv.try_prefill_kv(k, v, caches[0], caches[1], slots):
                raise RuntimeError("Prefill kernel guard rejected input")

    def check() -> None:
        for layer in range(layers):
            a, b = (bank[layer].view(torch.int16).cpu() for bank in banks)
            if not torch.equal(a, b):
                raise RuntimeError(("KV mismatch", rows, layer))

    runs = [capture(f) for f in (stock, direct)]
    pages = order.view(-1, 128).flip(0).flatten() + 128
    ragged = order.clone()
    ragged[[3, 9]] = ragged[[9, 3]]
    ragged[-5:] += 256
    for mapping in (ragged, pages):
        slots.copy_(mapping.to("npu"))
        banks.zero_()
        for f in runs:
            f()
        check()
    print("EXACT", rows, layers, flush=True)
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    spans: list[list[float]] = [[], []]
    walls: list[list[float]] = [[], []]
    for rep in range(-args.warmup, args.pairs):
        for i in (0, 1) if rep % 2 == 0 else (1, 0):
            t0 = perf_counter_ns()
            start.record()
            runs[i]()
            end.record()
            end.synchronize()
            wall = (perf_counter_ns() - t0) / 1e6
            if rep >= 0:
                spans[i].append(float(start.elapsed_time(end)))
                walls[i].append(wall)
    check()
    result: dict[str, Any] = dict(
        rows=rows,
        layers=layers,
        mode="graph",
        strides=[key.stride(1), value.stride(1)],
        percentiles=[50, 99],
        event=stats(spans),
        wall=stats(walls),
    )
    print("AB", json.dumps(result), flush=True)
    result.update(event_ms=spans, wall_ms=walls)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.pairs < 1 or args.warmup < 0:
        p.error("pairs must be positive and warmup must be nonnegative")
    torch.npu.set_device(0)
    torch.manual_seed(910)
    info: dict[str, Any] = dict(
        module=prefill_kv.__file__,
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        triton=triton.__version__,
        device=torch.npu.get_device_name(0),
        results=[],
        pairs=args.pairs,
        warmup=args.warmup,
    )
    print(info, flush=True)
    with torch.inference_mode():
        for rows in (512, 4096):
            info["results"].append(case(rows, args))
            args.out.write_text(json.dumps(info))
