# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import count
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


class AvsgDecodeOwners:
    """Worker-local generations for persistent hot KV. Only consecutive decode steps can share a generation."""

    MAX_BATCH = 128  # Fused LI V2 + AVSG scheduler limit.

    def __init__(self):
        self._generations = count(1)
        self._requests: dict[str, tuple[int, int]] = {}  # request ID -> (owner, next token position)

    def remove_request(self, req_id: str) -> None:
        self._requests.pop(req_id, None)

    def invalidate(self) -> None:
        # A failed forward may have updated some layers' KV or status.
        self._requests.clear()

    def prepare(self, batch: "AscendInputBatch", *, eager: bool, dummy: bool) -> tuple[int, ...] | None:
        if dummy:
            return None
        n = batch.num_reqs
        req_ids = batch.req_ids[:n]
        scheduled = batch.num_scheduled_tokens[:n]
        # PD can tag the last prompt-token recompute as decode for graph dispatch.
        prefilling = batch.is_prefilling_np[:n] | (batch.num_computed_prefill_tokens_np[:n] < batch.prefill_len_np[:n])
        if (
            not eager
            or not 0 < n <= self.MAX_BATCH
            or batch.num_tokens != scheduled.sum()
            or (scheduled <= 0).any()
            or (scheduled[~prefilling] != 1).any()
        ):
            for req_id in req_ids:
                self.remove_request(req_id)
            return None

        owners = []
        for row, req_id in enumerate(req_ids):
            if prefilling[row]:
                self.remove_request(req_id)
                continue
            position = int(batch.num_computed_tokens_np[row])
            previous = self._requests.get(req_id)
            owner = previous[0] if previous is not None and previous[1] == position else next(self._generations)
            self._requests[req_id] = owner, position + 1
            owners.append(owner)
        # Mixed batches use separate staging. Advance continuing requests above
        # so their last hot pages are still usable at the next pure decode.
        return tuple(owners) if len(owners) == n else None
