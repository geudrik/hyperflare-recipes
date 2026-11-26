# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged 656-byte GLM_NSA latent caches and 21-layer FP8 DSA index caches."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import INDEX_RECORD_BYTES, LATENT_RECORD_BYTES, PAGE_TOKENS, ModelConfig


def target_page_specs(config: ModelConfig):
    latent_bytes = PAGE_TOKENS * LATENT_RECORD_BYTES
    index_bytes = PAGE_TOKENS * INDEX_RECORD_BYTES
    full_layers = set(config.full_indexer_layers)
    for layer in range(config.layers):
        yield f"layer{layer}.latent", (latent_bytes,)
        if layer in full_layers:
            yield f"layer{layer}.index", (index_bytes,)


def page_specs(config: ModelConfig, *, mtp: bool = False):
    yield from target_page_specs(config)
    if mtp:
        yield "draft.latent", (PAGE_TOKENS * LATENT_RECORD_BYTES,)
        yield "draft.index", (PAGE_TOKENS * INDEX_RECORD_BYTES,)


def page_bytes(config: ModelConfig, *, mtp: bool = False) -> int:
    return sum(shape[0] for _, shape in page_specs(config, mtp=mtp))


def continuation_layout(config: ModelConfig, *, mtp: bool = False) -> StateLayout:
    regions = [(name, shape, torch.uint8) for name, shape in target_page_specs(config)]
    if mtp:
        # Shifted draft pages lag the target by one token; snapshots save both the
        # preceding boundary page and the active tail page.
        regions.extend((
            ("draft.latent", (2 * PAGE_TOKENS * LATENT_RECORD_BYTES,), torch.uint8),
            ("draft.index", (2 * PAGE_TOKENS * INDEX_RECORD_BYTES,), torch.uint8),
        ))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    config: ModelConfig
    shard: object

    @classmethod
    def for_model(cls, config: ModelConfig, shard, slots: int, pages: int, device, *, mtp: bool = False, **kwargs):
        backing = PagedStateStorage.allocate(
            continuation_layout(config, mtp=mtp),
            tuple(page_specs(config, mtp=mtp)),
            slots,
            pages,
            device,
            **kwargs,
        )
        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            backing.pages,
            backing.reserved_backing,
            config,
            shard,
        )

    def latent_cache(self, layer: int | str) -> torch.Tensor:
        key = f"layer{layer}.latent" if isinstance(layer, int) else "draft.latent"
        return self.pages[key].view(-1, PAGE_TOKENS, LATENT_RECORD_BYTES)

    def index_cache(self, layer: int | str) -> torch.Tensor:
        key = f"layer{layer}.index" if isinstance(layer, int) else "draft.index"
        return self.pages[key]

    def partial_pages(self):
        for name, tensor in self.pages.items():
            if not name.startswith("draft."):
                yield name, tensor

    def draft_pages(self):
        for name, tensor in self.pages.items():
            if name.startswith("draft."):
                yield name, tensor
