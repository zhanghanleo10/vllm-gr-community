# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host checks for immutable Ascend forward inputs."""

import pytest
import torch

from vllm_gr.v1.worker.npu.v2.forward_inputs import (
    make_decode_input_cache,
    make_decode_step_cache,
    make_prefill_cache,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

_DEVICE = torch.device("cpu")


def test_input_caches_require_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_GR_NPU_PREFILL_INPUT_CACHE", raising=False)
    monkeypatch.setenv("VLLM_GR_NPU_DECODE_STEP_CACHE", "0")
    assert make_prefill_cache() is None
    assert make_decode_step_cache() is None
    assert make_decode_input_cache() is None


def test_prefill_cache_preserves_positions_and_logical_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_GR_NPU_PREFILL_INPUT_CACHE", "1")
    cache = make_prefill_cache()
    assert cache is not None
    cold = (_DEVICE, (0, 1, 0, 1), (1, 3))
    warm = (_DEVICE, (2, 3, 2, 3), (1, 3))
    first = cache(*cold)
    hit = cache(*warm)
    assert first[0].tolist() == [0, 1, 0, 1]
    assert hit[0].tolist() == [2, 3, 2, 3]
    assert cache(*cold) is first
    reversed_rows = cache(_DEVICE, cold[1], (3, 1))
    assert reversed_rows[1].tolist() == [3, 1]
    assert first[1].tolist() == [1, 3]
    assert cache.cache_info().currsize == 2
    assert cache(*warm) is not hit
    assert cache(_DEVICE, (0, 0), None)[1] is None
    assert all(t.dtype == torch.long for t in first)


def test_decode_cache_preserves_independent_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_GR_NPU_DECODE_STEP_CACHE", "1")
    cache = make_decode_step_cache()
    other = make_decode_step_cache()
    assert cache is not None and other is not None
    first = cache(_DEVICE, 0)
    second = cache(_DEVICE, 1)
    assert first is cache(_DEVICE, 0)
    assert first is not other(_DEVICE, 0)
    assert first.dtype == second.dtype == torch.int32
    assert first.tolist() == [1] and second.tolist() == [2]
    cache.cache_clear()
    assert cache(_DEVICE, 0) is not first


def test_decode_positions_follow_order_and_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_GR_NPU_DECODE_STEP_CACHE", "1")
    cache = make_decode_input_cache()
    assert cache is not None
    cold = (_DEVICE, (3, 7), (2, 1))
    lengths, stages = cache(*cold)
    assert lengths.tolist() == [3, 7]
    assert lengths.dtype == torch.int32
    assert [row.tolist() for row in stages] == [[3, 3, 7, 7], [4, 8]]
    assert cache(*cold)[1] is stages
    assert cache(_DEVICE, (7, 3), (2, 1))[1][1].tolist() == [8, 4]
    assert cache(_DEVICE, (3, 7), (1, 2))[1][1].tolist() == [4, 4, 8, 8]
    assert cache.cache_info().currsize == 2
