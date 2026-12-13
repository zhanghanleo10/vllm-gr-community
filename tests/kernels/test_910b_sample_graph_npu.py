# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,attr-defined,no-untyped-call"
"""Exercise replay and fallback on an Ascend stream with a stateful decision."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.npu_test


@pytest.mark.l2
def test_sample_graph_replays_once_and_rejects_stale_bindings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU is not available")

    from vllm_gr.v1.worker.npu.v2 import sample_graph
    from vllm_gr.v1.worker.npu.v2.beam_state import BeamState

    monkeypatch.setattr(sample_graph, "engine_mode", lambda config: "xllm")
    device = torch.device("npu", torch.npu.current_device())
    bank = SimpleNamespace(storage=torch.zeros(512, dtype=torch.bfloat16, device=device))
    manager = SimpleNamespace(
        capture_stream=torch.npu.Stream(), decode_bank=lambda batch, width, steps: bank
    )
    state = BeamState(
        torch.zeros((4, 128, 1), dtype=torch.int32, device=device),
        torch.zeros((4, 128), dtype=torch.float32, device=device),
        torch.zeros((4, 128, 1), dtype=torch.int64, device=device),
        torch.ones((4, 128), dtype=torch.bool, device=device),
    )
    calls = []

    def decide(
        metadata: object,
        view: object,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        *,
        probe: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, bool]:
        # Like native grouping, the decision mutates the suffix bank in place.
        calls.append(probe)
        bank.storage.add_(logits[:, 0] + temperatures.bfloat16())
        return (bank.storage, True) if probe else bank.storage

    owner = SimpleNamespace(
        runner=SimpleNamespace(graph_manager=manager, beam_workspace=object(), vllm_config=None),
        _active_backend=SimpleNamespace(stage_vocab=SimpleNamespace(vocab_size=8320)),
        _active_version=1,
        gr_config=SimpleNamespace(npu_xllm_beam_decision=True),
        _beam_slots=torch.arange(4, dtype=torch.int32, device=device),
        _stop_aware=lambda metadata: False,
        _decide=decide,
        trie_ids=(0,) * 4,
        beams=state,
        suffix=bank,
    )
    metadata = SimpleNamespace(
        stage_index=1, beam_params=SimpleNamespace(max_tokens=3), is_last_stage=False
    )
    view = SimpleNamespace(
        batch_size=4,
        input_width=128,
        output_width=128,
        candidate_top_k=128,
        per_parent_beam_widths=None,
        dynamic_beam_widths=None,
    )
    graphs = sample_graph.SampleGraphs()
    logits = torch.ones((512, 8320), dtype=torch.bfloat16, device=device)
    temperature = torch.ones(1, dtype=torch.float32, device=device)
    inputs = (owner, metadata, view, logits, temperature)

    graphs.run(*inputs)  # warm up
    graphs.run(*inputs)  # capture and first replay
    assert torch.all(bank.storage.cpu() == 4)
    logits.fill_(3)
    temperature.fill_(2)
    graphs.run(*inputs)
    assert torch.all(bank.storage.cpu() == 9)
    assert calls == [True, False]

    owner._beam_slots = owner._beam_slots.clone()
    graphs.run(*inputs)
    assert calls == [True, False, False]
    assert torch.all(bank.storage.cpu() == 14)
    graphs.clear()
