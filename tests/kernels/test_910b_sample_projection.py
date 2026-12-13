# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,attr-defined,no-untyped-call"
"""Exercise projected sample graph inputs without changing projection math."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.npu import require_npu
from vllm_gr.v1.worker.npu.v2.candidates import StageProjection, StageVocabulary
from vllm_gr.v1.worker.npu.v2.sample_graph import SampleGraphs, _Entry


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=[pytest.mark.cpu_test, pytest.mark.l1]),
        pytest.param("npu", marks=[pytest.mark.npu_test, pytest.mark.l2]),
    ],
)
@pytest.mark.parametrize("custom", [False, True])
@torch.inference_mode()
def test_projection_reuses_only_a_matching_input(
    monkeypatch: pytest.MonkeyPatch, device: str, custom: bool
) -> None:
    if device == "npu":
        require_npu()
    monkeypatch.delenv("VLLM_GR_NPU_PROJECT_TO_SAMPLE", raising=False)
    assert not SampleGraphs().project_to_sample
    monkeypatch.setenv("VLLM_GR_NPU_PROJECT_TO_SAMPLE", "1")
    graphs = SampleGraphs()
    assert graphs.project_to_sample
    width = 8320 if device == "npu" else 256
    ids = tuple(torch.arange(n, device=device) for n in (64, width - 128, width - 137))
    rng = torch.Generator().manual_seed(300)
    dtype = torch.bfloat16
    weight = torch.randn(width, 128, generator=rng).to(device=device, dtype=dtype)
    projection = StageProjection(
        weight,
        StageVocabulary(width, width, (ids[0], ids[1], ids[2])),
        bias=weight[:, 0].contiguous() if custom else None,
        scale=0.7 if custom else 1.0,
        soft_cap=12.0 if custom else None,
    )
    graphs.backend = SimpleNamespace(stage_projection=projection)
    owner = SimpleNamespace(_active_backend=graphs.backend, _temperatures=None)
    # Bypass hardware admission only. Verify that a binding miss never writes
    # the captured buffer, including an entry invalidated during admission.
    signature = (1,)
    monkeypatch.setattr(graphs, "_signature", lambda *args: signature)
    for stage in range(3):
        rows = 4 if stage == 0 else 512 if device == "npu" else 8
        meta = SimpleNamespace(stage_index=stage)
        target = weight.new_full((rows, width), 1.0)
        entry = _Entry((1,), None, target, weight.new_ones(1), None)
        for rep in range(3):
            hidden = torch.randn(rows, 128, generator=rng).to(device=device, dtype=dtype)
            expected = projection.compute_logits(hidden, stage)
            if rep == 1:
                graphs.entries[stage] = entry
            target.fill_(2.0)
            actual = graphs.project(owner, meta, None, projection, hidden)
            assert (actual is target) == bool(rep)
            assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16))
            assert actual[:, ids[stage].numel() :].cpu().isneginf().all()
        signature = (2,)
        target.fill_(3.0)
        assert graphs.project(owner, meta, None, projection, hidden) is not target
        assert target.cpu().eq(3).all()
        signature = (1,)

    def replace_bank(*args: object) -> tuple[int, ...]:
        graphs.entries.clear()
        return signature

    monkeypatch.setattr(graphs, "_signature", replace_bank)
    assert graphs.project(owner, meta, None, projection, hidden) is not target
    assert target.cpu().eq(3).all()
