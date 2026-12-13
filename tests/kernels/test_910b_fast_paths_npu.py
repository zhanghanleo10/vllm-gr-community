# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,attr-defined,no-untyped-call"
"""Exact parity and dispatch boundaries for Ascend Beam optimizations."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.npu_test, pytest.mark.l2]


@pytest.fixture
def device() -> torch.device:
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU is not available")
    return torch.device("npu", torch.npu.current_device())


@pytest.mark.parametrize("rows", [128, 512])
def test_direct_topk_matches_tiled_merge(
    device: torch.device, monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    from vllm_gr.ops.npu import candidate_topk as op

    host = torch.randn((rows, 8192), generator=torch.Generator().manual_seed(910)).bfloat16()
    host[0].zero_()
    host[1:3].fill_(-torch.inf)
    host[1, 0], host[1, -1] = torch.nan, torch.inf
    host[2, [1, 4095, 4096, 8191]] = 1.0
    logits = host.to(device)
    temperatures = torch.tensor([0.0, 0.5, 1.0, 2.0] * (rows // 4), device=device)
    monkeypatch.setattr(op, "_TOPK_8192", "off")
    assert not op._direct_8192(logits, 128, 4096)
    expected = op.select_npu_candidates(logits, temperatures, 128)

    monkeypatch.setattr(op, "_TOPK_8192", "direct")
    assert op._direct_8192(logits, 128, 4096)
    assert not op._direct_8192(logits[:-1], 128, 4096)
    assert not op._direct_8192(logits.float(), 128, 4096)
    assert not op._direct_8192(logits.T.contiguous().T, 128, 4096)
    assert not op._direct_8192(logits, 64, 4096)
    assert not op._direct_8192(logits, 128, 2048)
    ids, scores, valid = op.select_npu_candidates(logits, temperatures, 128)
    assert torch.equal(ids.cpu(), expected[0].cpu())
    assert torch.equal(scores.cpu().view(torch.int32), expected[1].cpu().view(torch.int32))
    assert torch.equal(valid.cpu(), expected[2].cpu())
    assert ids[0].cpu().tolist() == list(range(128))
    assert not valid[1].cpu().any()
    assert ids[2, :4].cpu().tolist() == [1, 4095, 4096, 8191]


@pytest.mark.parametrize("batch", [1, 4])
def test_capture_append_reads_live_metadata(device: torch.device, batch: int) -> None:
    from vllm_gr.ops.npu.cache_append import append_for_capture, capture_append

    rows = batch * 128
    words = torch.randint(
        -32768,
        32768,
        (2, rows, 8, 128),
        dtype=torch.int16,
        generator=torch.Generator().manual_seed(910),
    )
    # Include signed zero, infinity and NaN payloads in the bitwise comparison.
    words[..., :4] = torch.tensor([0, -32768, 32640, 32705], dtype=torch.int16)
    key = words[0].to(device).view(torch.bfloat16)
    qkv = torch.empty((rows, 32, 128), dtype=torch.bfloat16, device=device)
    value = qkv[:, 24:]
    value.view(torch.int16).copy_(words[1].to(device))
    bank = torch.zeros((2, batch, 128, 8, 2, 128), dtype=torch.bfloat16, device=device)
    pools = bank.unbind()
    order = torch.arange(batch, dtype=torch.int32)
    slots = order.to(device)
    step = torch.ones(1, device=device, dtype=torch.int32)
    assert not append_for_capture(*pools, key, value, slots, step)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with capture_append(), torch.npu.stream(stream):
        assert not append_for_capture(*pools, key, value, slots.long(), step)
        assert append_for_capture(*pools, key, value, slots, step)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            assert append_for_capture(*pools, key, value, slots, step)
    torch.npu.current_stream().wait_stream(stream)
    assert not append_for_capture(*pools, key, value, slots, step)

    bank.zero_()
    expected = torch.zeros(bank.shape, dtype=torch.int16)
    for position, mapping in [(2, order.flip(0)), (1, order)]:
        slots.copy_(mapping.to(device))
        step.fill_(position)
        graph.replay()
        for request, slot in enumerate(mapping.tolist()):
            expected[:, slot, :, :, position - 1] = words[:, request * 128 : (request + 1) * 128]
        assert torch.equal(bank.view(torch.int16).cpu(), expected)


@pytest.mark.parametrize("width", [64, 128])
def test_xllm_final_selection_matches_eager(
    device: torch.device, width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.ops.npu._xllm_loader import has_op
    from vllm_gr.ops.npu.beam_kernel import BeamAdvanceWorkspace
    from vllm_gr.v1.worker.npu.v2 import beam_state

    if not has_op("beam_search_rec_final_select"):
        pytest.skip("xLLM beam_search_rec_final_select is not installed")

    batch, steps = 4, 2
    rows = batch * width
    history = torch.arange(rows * steps).reshape(batch, width, steps)
    previous = beam_state.BeamState(
        history.int().to(device),
        -torch.arange(rows, dtype=torch.float32).reshape(batch, width).to(device),
        (history % width).to(device),
        torch.arange(rows).reshape(batch, width).ne(0).to(device),
    )
    ids = torch.arange(rows * width, dtype=torch.int32).reshape(rows, width)
    logprobs = -ids.float() / 256
    logprobs[1, :3] = torch.tensor([torch.nan, torch.inf, -torch.inf])
    legal = torch.ones_like(ids, dtype=torch.bool)
    legal[-width:, :] = False
    legal[-1, :2] = True
    inputs = (previous, ids.to(device), logprobs.to(device), legal.to(device))
    slots = torch.arange(batch, dtype=torch.int32, device=device)

    def select() -> beam_state.BeamState:
        return beam_state.advance_beams_xllm(
            *inputs,
            result_width=width // 2,
            workspace=BeamAdvanceWorkspace(batch, width, width, steps + 1, device),
            kv_slots=slots,
            suffix=None,
        )

    monkeypatch.setattr(beam_state, "_USE_XLLM_ADAPTER", False)
    expected = select()
    monkeypatch.setattr(beam_state, "_USE_XLLM_ADAPTER", True)
    monkeypatch.setattr(
        beam_state, "_advance_beams_eager", lambda *a, **kw: pytest.fail("unexpected fallback")
    )
    actual = select()
    assert torch.equal(actual.sequences.cpu(), expected.sequences.cpu())
    assert torch.equal(actual.parent_history.cpu(), expected.parent_history.cpu())
    assert torch.equal(actual.valid_mask.cpu(), expected.valid_mask.cpu())
    assert torch.equal(
        actual.scores.cpu().view(torch.int32), expected.scores.cpu().view(torch.int32)
    )
