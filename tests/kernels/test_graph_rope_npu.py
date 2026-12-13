# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,attr-defined,no-untyped-call"
"""Compare the live graph rotation against the installed Ascend kernel."""

import pytest
import torch

pytestmark = [pytest.mark.npu_test, pytest.mark.l2]


@pytest.mark.parametrize("rows", [512, 4096])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_graph_rope_reads_live_positions(rows: int, dtype: torch.dtype) -> None:
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU is not available")

    from vllm_ascend.ops.triton.rope import rope_forward_triton
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    from vllm_gr.ops.npu.graph_rope import try_rotate

    init_device_properties_triton()
    device = torch.device("npu", torch.npu.current_device())
    table = torch.randn(8192, 128, device=device, dtype=dtype)
    positions = torch.arange(rows, device=device)
    query = torch.randn(rows, 2048, device=device, dtype=torch.bfloat16)
    key = torch.randn(rows, 1024, device=device, dtype=torch.bfloat16)
    args = (positions, query, key, table, 128, 128)
    assert not try_rotate(*args, False)
    assert not try_rotate(*args[:-1], 64, True)
    assert not try_rotate(positions[:-1], *args[1:], True)
    assert not try_rotate(positions, query, key[:, ::2], *args[3:], True)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        assert try_rotate(*args, True)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            assert try_rotate(*args, True)
    torch.npu.current_stream().wait_stream(stream)

    for mapping in (torch.arange(rows) // 128 + 1024, torch.randperm(rows)):
        positions.copy_(mapping.to(device))
        query.normal_()
        key.normal_()
        expected_q, expected_k = rope_forward_triton(
            query.clone().view(rows, 16, 128),
            key.clone().view(rows, 8, 128),
            cos_sin_cache=table,
            positions=positions,
            rope_dim=128,
            is_neox_style=True,
        )
        graph.replay()
        for actual, expected in ((query, expected_q), (key, expected_k)):
            assert torch.equal(
                actual.view(torch.int16).cpu(), expected.view_as(actual).view(torch.int16).cpu()
            )
