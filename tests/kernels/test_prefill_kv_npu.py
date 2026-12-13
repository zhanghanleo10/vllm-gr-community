# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,attr-defined,no-untyped-call"
"""Check paged Prefill writes across fixed-address Ascend graph replays."""

import pytest
import torch

pytestmark = [pytest.mark.npu_test, pytest.mark.l2]


@pytest.mark.parametrize("rows", [512, 4096])
def test_tnd_prefill_live_page_mapping(rows: int) -> None:
    torch_npu = pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU is not available")

    from vllm_gr.ops.npu.prefill_kv import try_prefill_kv

    device = torch.device("npu", torch.npu.current_device())
    # Exercise every BF16 bit pattern without performing any floating-point ops.
    words = torch.arange(rows * 1024, dtype=torch.int32).short().view(rows, 8, 128)
    # Keep the first 65,536 words intact but distinguish subsequent pages.
    words[64:, 0, 0] = torch.arange(64, rows, dtype=torch.int16)
    qkv = torch.zeros((rows, 32, 128), dtype=torch.int16)
    qkv[:, 24:] = words.flip(-1)
    key = words.to(device).view(torch.bfloat16)
    value = qkv.to(device).view(torch.bfloat16)[:, 24:]
    cache = torch.zeros((2, rows // 128 + 2, 128, 8, 128), device=device, dtype=key.dtype)
    native = torch.zeros_like(cache)
    order = torch.arange(rows, dtype=torch.int32)
    slots = order.to(device)

    assert not try_prefill_kv(key, value.contiguous(), *cache, slots)
    assert not try_prefill_kv(key, value, *cache, slots.long())
    assert not try_prefill_kv(key, value, *cache, slots.view(-1, 1))
    assert not try_prefill_kv(key, value, *cache.transpose(1, 2), slots)
    assert not try_prefill_kv(key[:-1], value[:-1], *cache, slots[:-1])
    assert not cache.view(torch.int16).cpu().any()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        assert try_prefill_kv(key, value, *cache, slots)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            assert try_prefill_kv(key, value, *cache, slots)
    torch.npu.current_stream().wait_stream(stream)

    # The first reordering moves whole pages. The second exchanges only two
    # interior slots, then redirects a short suffix to the last scratch page.
    pages = order.view(-1, 128).flip(0).flatten() + 128
    split = order.clone()
    split[[3, 9]] = split[[9, 3]]
    split[-5:] += 256
    for mapping in (pages, split):
        cache.zero_()
        native.zero_()
        slots.copy_(mapping.to(device))
        graph.replay()
        torch_npu.npu_scatter_pa_kv_cache(
            key=key.contiguous(),
            value=value.contiguous(),
            key_cache=native[0],
            value_cache=native[1],
            slot_mapping=slots,
            cache_mode="Norm",
        )
        expected = torch.zeros(cache.shape, dtype=torch.int16).view(2, -1, 8, 128)
        expected[0, mapping.long()] = words
        expected[1, mapping.long()] = qkv[:, 24:]
        actual = cache.view(torch.int16).cpu()
        assert torch.equal(actual, expected.view_as(actual))
        assert torch.equal(actual, native.view(torch.int16).cpu())
