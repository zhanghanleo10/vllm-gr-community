# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Opt-in, per-runner ACL graphs for fixed-width constrained Beam decisions."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import torch

from vllm_gr.v1.attention.backends.ascend.decode import engine_mode

logger = logging.getLogger(__name__)


@dataclass
class _Entry:
    signature: tuple
    graph: torch.npu.NPUGraph
    logits: torch.Tensor
    temperature: torch.Tensor
    output: object
    padding: torch.Tensor | None = None


class SampleGraphs:
    """Cache at most one geometry per stage. Request bookkeeping stays on the host."""

    def __init__(self):
        self.project_to_sample = os.getenv("VLLM_GR_NPU_PROJECT_TO_SAMPLE") == "1"
        self.entries = {}
        self.warm = {}
        self.backend = None
        self.workspace = None
        self.bank = None

    def clear(self):
        if self.entries:
            torch.npu.synchronize()
        self.entries.clear()
        self.warm.clear()
        self.backend = self.workspace = self.bank = None

    def _signature(self, owner, metadata, view, logits, temperatures):
        backend = owner._active_backend
        runner = owner.runner
        manager = getattr(runner, "graph_manager", None)
        stage = metadata.stage_index
        batch = view.batch_size
        if (
            manager is None
            or getattr(manager, "capture_stream", None) is None
            or backend is None
            or getattr(backend, "stage_vocab", None) is None
            or not owner.gr_config.npu_xllm_beam_decision
            or engine_mode(runner.vllm_config) != "xllm"
            or batch != 4
            or stage not in (0, 1, 2)
            or metadata.beam_params.max_tokens != 3
            or metadata.is_last_stage != (stage == 2)
            or owner._stop_aware(metadata)
            or view.per_parent_beam_widths is not None
            or any(w != 128 for w in view.dynamic_beam_widths or ())
            or view.input_width != (128 if stage else 1)
            or view.output_width != 128
            or view.candidate_top_k != 128
            or (stage == 2 and metadata.output_options.num_return_sequences != 128)
            or owner.trie_ids != (0,) * batch
            or logits.device.type != "npu"
            or logits.dtype != torch.bfloat16
            or logits.shape != (batch * view.input_width, backend.stage_vocab.vocab_size)
            or temperatures.shape != (1,)
            or temperatures.dtype != torch.float32
            or temperatures.device != logits.device
        ):
            return None
        bank = manager.decode_bank(batch, 128, 2)
        if bank is None or bank.storage.dtype != torch.bfloat16:
            return None
        # A new table may use the same device addresses as a retired version.
        # Pin the Python identities until the next session changes them.
        if (
            self.backend is not backend
            or self.workspace is not runner.beam_workspace
            or self.bank is not bank
        ):
            self.clear()
            self.backend = backend
            self.workspace = runner.beam_workspace
            self.bank = bank
        state = owner.beams
        ptrs: tuple = ()
        if stage:
            if (
                owner.suffix is not bank
                or owner._beam_slots is None
                or state is None
                or state.sequences.shape != (batch, 128, stage)
            ):
                return None
            ptrs = tuple(
                (t.data_ptr(), t.dtype, t.shape, t.stride())
                for t in (
                    state.sequences,
                    state.parent_history,
                    state.valid_mask,
                    state.scores,
                    owner._beam_slots,
                    bank.storage,
                )
            )
        elif state is not None:
            return None
        return (logits.device, logits.shape, owner._active_version, ptrs)

    def project(self, owner, metadata, view, projection, hidden):
        """Borrow a captured input only for its owning session and exact binding."""
        stage = metadata.stage_index
        entry = self.entries.get(stage)
        if (
            entry is not None
            and self.backend is owner._active_backend
            and self.backend.stage_projection is projection
            and self._signature(owner, metadata, view, entry.logits, owner._temperatures)
            == entry.signature
            # A workspace or bank replacement can clear entries inside _signature.
            and self.entries.get(stage) is entry
        ):
            target = entry.logits
            pad = projection.vocab_size - projection.weights[stage].shape[0]
            if pad > 0 and hidden.ndim == 2 and hidden.shape[0] == target.shape[0]:
                shape = (target.shape[0], pad)
                fresh = entry.padding is None or entry.padding.shape != shape
                if fresh:
                    entry.padding = target.new_full(shape, -float("inf"))
                result = projection.compute_logits(
                    hidden, stage, sample_buffer=(target, entry.padding)
                )
                if fresh and result is target:
                    logger.info(
                        "GR_SAMPLE_PROJECT stage=%d rows=%d pad=%d", stage, target.shape[0], pad
                    )
                return result
        return projection.compute_logits(hidden, stage)

    def run(self, owner, metadata, view, logits, temperatures):
        sig = self._signature(owner, metadata, view, logits, temperatures)
        stage = metadata.stage_index
        entry = self.entries.get(stage)
        if sig is None or (entry is not None and entry.signature != sig):
            return owner._decide(metadata, view, logits, temperatures)
        if entry is None:
            # Compile Triton specializations and initialize native ops outside capture.
            if self.warm.get(stage) != sig:
                output, native = owner._decide(metadata, view, logits, temperatures, probe=True)
                if native:
                    self.warm[stage] = sig
                return output
            stream = owner.runner.graph_manager.capture_stream
            serving = torch.npu.current_stream()
            fixed = logits.contiguous().clone()
            scalar = temperatures.clone()
            # Native grouping updates the bank in-place. Restore the initial
            # value before first replay even if capture executes the commands.
            assert self.bank is not None  # Required by a successful _signature.
            saved = self.bank.storage.clone() if stage == 1 else None
            stream.wait_stream(serving)
            graph = torch.npu.NPUGraph()
            try:
                with torch.npu.stream(stream), torch.npu.graph(graph, stream=stream):
                    output = owner._decide(metadata, view, fixed, scalar)
            finally:
                serving.wait_stream(stream)
                if saved is not None:
                    self.bank.storage.copy_(saved)
            entry = _Entry(sig, graph, fixed, scalar, output)
            self.entries[stage] = entry
            logger.info("GR_SAMPLE_CAPTURE stage=%d rows=%d", stage, logits.shape[0])
        else:
            if logits is not entry.logits:
                entry.logits.copy_(logits)
            entry.temperature.copy_(temperatures)
        entry.graph.replay()
        return entry.output
