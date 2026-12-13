# SPDX-License-Identifier: Apache-2.0
"""Translate G's batched Q=1 selection between the index, hot and main KV caches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_ascend.attention.avsg_transport import AvsgDecodeBatch
    from vllm_ascend.attention.sfa_avsg import AscendAvsgSFAImpl

_TOKEN_MASK = 0x00FFFFFF


def shared_decode_sources(layers: list[AscendAvsgSFAImpl]) -> dict[int, int]:
    """Bind static IndexCache readers to the last local writer of their Top-K buffer."""
    writers: dict[int, int] = {}
    sources = {}
    for layer in sorted(layers, key=lambda impl: impl.avsg_layer_id):
        buffer = layer.topk_indices_buffer
        if buffer is None:
            continue
        key = buffer.data_ptr()
        if not layer.skip_topk:
            if layer.supports_fused_decode and layer.use_index_cache:
                writers[key] = layer.avsg_layer_id
            else:
                writers.pop(key, None)
        elif not layer.has_indexer and key in writers:
            # Dynamic skips (including MTP) retain their own indexer.
            sources[layer.avsg_layer_id] = writers[key]
    return sources


@dataclass
class AvsgQ1Selection:
    """SFA consumes request-local slots together with the matching batch.table."""

    slots: torch.Tensor
    mapping: torch.Tensor
    counts: torch.Tensor
    batch: AvsgDecodeBatch

    def _token_ids(self, slots: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # Each slot owns two words. The first packs the lifetime and logical token,
        # the second is a hash bucket and can describe a different slot entirely.
        word_indices = 2 * torch.where(valid, slots, 0).long()
        tokens = self.batch.status.gather(1, word_indices) & _TOKEN_MASK
        return torch.where(valid & (tokens != _TOKEN_MASK), tokens, -1)

    def logical_indices(self) -> torch.Tensor:
        """Recover the original LI selections for layers that share this indexer."""
        slots = self.slots[:, 0]
        # On a rejected sequence length G sets counts to -1 and leaves slots undefined.
        return self._token_ids(slots, (slots >= 0) & (self.counts >= 0)).unsqueeze(1)

    def main_kv_mapping(self, main_table: torch.Tensor, block_size: int) -> torch.Tensor:
        """Return [B,1,K,2] main-KV source/hot destination pairs for the original counts."""
        destinations = self.mapping[:, 0, :, 1]
        valid = torch.arange(destinations.shape[1], device=destinations.device) < self.counts
        # Each owner has a contiguous hot region. G already translated its local
        # miss slot to a physical destination, even when the batch was reordered.
        slots = destinations - self.batch.table[:, :1] * block_size
        tokens = self._token_ids(slots, valid)
        safe_tokens = tokens.clamp_min(0)
        pages = main_table.gather(1, (safe_tokens // block_size).long())
        sources = torch.where(tokens >= 0, pages * block_size + safe_tokens % block_size, -1)
        return torch.stack((sources, torch.where(valid, destinations, -1)), dim=-1).unsqueeze(1)
