# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 Layer-78 MTP predictor, prefill cache absorption, and `index_share_for_mtp_iteration`."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.rms_norm import PreparedPairedRMSNorm, PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.components.collectives import PreparedAllReduceRMSNorm, WeightedGroupSource
from ignition.preparation.persistent import persistent_copy

from .decoder import PreparedDecoderLayer, PreparedFeedForward, Scratch
from .mla import (
    PreparedGlmDsaMLA,
    append_slot_to_shared_selection,
    compute_token_slots,
)
from .weights import ModelWeights


class PreparedPredictor:
    """Single-layer L78 MTP module (`enorm`, `hnorm`, `eh_proj`, DSA MLA + 256-expert MoE, `shared_head.norm`)."""

    def __init__(
        self,
        weights: ModelWeights,
        scratch: Scratch,
        metadata: Metadata,
        pool,
        *,
        mode: str,
        runtime,
        embedding_runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        overlap: bool = True,
        cache_only: bool = False,
        buffers=None,
    ):
        if weights.draft is None:
            raise ValueError("PreparedPredictor requires loaded L78 MTP weights")
        self.weights = weights
        self.draft = weights.draft
        self.cache_only = cache_only
        config = weights.config
        device = scratch.embedding.device
        tokens = scratch.embedding.shape[0]
        inv_freq = persistent_copy(config.rotary_frequencies(device))

        def zeros(shape, dtype=torch.bfloat16):
            return (
                torch.zeros(shape, dtype=dtype, device=device)
                if buffers is None
                else buffers.zeros(shape, dtype)
            )

        self.embedding = PreparedShardedEmbedding(
            weights.embedding,
            metadata.token_ids,
            scratch.local_embedding,
            scratch.embedding,
            runtime=embedding_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".embedding",
            num_rows=metadata.live_counts[:1],
        ).functional(session=session, dynamic_inputs=True)

        joined_example = zeros((tokens, 2 * config.hidden))
        self.join = PreparedPairedRMSNorm(
            scratch.embedding,
            scratch.residual,
            (self.draft.enorm, self.draft.hnorm),
            joined_example,
            eps=config.rms_norm_eps,
            session=session,
            name=name + ".norm_concat",
            zero_centered=False,
        ).functional()
        self.eh_proj = prepare_projection(
            joined_example,
            self.draft.eh_proj,
            scratch.residual,
            session=session,
            name=name + ".eh_proj",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

        lw = self.draft.layer
        self.attention = PreparedGlmDsaMLA(
            "draft",
            lw.attention,
            config,
            weights.shard,
            scratch.normalized,
            scratch.attention,
            metadata,
            pool,
            inv_freq,
            mode=mode,
            session=session,
            name=name + ".attention",
            workspace=workspace,
            cache_only=cache_only,
            buffers=buffers,
        )
        if cache_only:
            self.input_norm = PreparedRMSNorm(
                scratch.residual,
                lw.input_norm,
                scratch.normalized,
                eps=config.rms_norm_eps,
                session=session,
                name=name + ".input_norm",
                zero_centered=False,
            ).functional()
            self.layer = self.norm = self.head = None
            return

        self.input_norm = None
        fused = PreparedAllReduceRMSNorm.fits(runtime, scratch.partial)
        experts_count = int(config.raw["n_routed_experts"])
        grouped = WeightedGroupSource(
            scratch.expert_routes, scratch.router.weights, scratch.router.ids, experts_count
        )
        route_output = (
            scratch.expert_routes if fused and PreparedAllReduceRMSNorm.fits(runtime, grouped) else None
        )
        ffn = PreparedFeedForward(
            lw,
            config,
            scratch.normalized,
            scratch,
            metadata,
            session=session,
            name=name + ".mlp",
            workspace=workspace,
            overlap=overlap,
            route_output=route_output,
        )
        self.layer = PreparedDecoderLayer(
            self.attention,
            ffn,
            lw,
            scratch,
            epsilon=config.rms_norm_eps,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".layer",
            first=True,
            fused=fused,
            next_norm=self.draft.norm if fused else None,
        )
        self.norm = (
            None
            if fused
            else PreparedRMSNorm(
                scratch.residual,
                self.draft.norm,
                scratch.normalized,
                residual=scratch.reduced,
                eps=config.rms_norm_eps,
                zero_centered=False,
                session=session,
                name=name + ".shared_head_norm",
            ).functional()
        )
        head_weight = self.draft.draft_head if self.draft.draft_head is not None else weights.head
        self.head = PreparedVocabularyProjection(
            scratch.hidden,
            head_weight,
            scratch.local_logits,
            scratch.logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".head",
            activation_mode="auto",
            workspace=workspace,
        ).functional(session=session)

    def __call__(
        self,
        token_ids: torch.Tensor,
        previous_hidden: torch.Tensor,
        *,
        positions: torch.Tensor,
        token_page_table: torch.Tensor,
        num_valid_tokens: torch.Tensor,
        sample_indices: torch.Tensor | None = None,
        shared_selection: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        embedded = self.embedding(token_ids=token_ids, num_rows=num_valid_tokens)
        # Position 0 in the GLM MTP convention masks the token embedding.
        embedded = embedded.masked_fill((positions == 0)[:, None], 0)
        joined = self.join(embedded, previous_hidden)
        residual = self.eh_proj(joined)
        slots = compute_token_slots(positions, token_page_table)

        if self.cache_only:
            normalized = self.input_norm(residual)
            self.attention.write_caches_only(normalized, positions, slots)
            return None, None, shared_selection

        visible = (positions + 1).clamp_min(0).to(torch.int32)
        if shared_selection is not None:
            prev_phys, prev_lens = shared_selection
            shared_selection = append_slot_to_shared_selection(
                prev_phys, prev_lens, slots, positions >= 0
            )
        normalized = self.layer.normalize(residual, None, None)
        out_norm, update, selection = self.layer(
            normalized,
            residual,
            positions=positions,
            token_page_table=token_page_table,
            slots=slots,
            visible=visible,
            num_valid_tokens=num_valid_tokens,
            shared_selection=shared_selection,
        )
        hidden = out_norm if out_norm is not None else self.norm(residual, update)
        hidden = torch.where((positions >= 0)[:, None], hidden, 0)
        selected = hidden if sample_indices is None else hidden[sample_indices]
        return selected, self.head(selected), selection


class PreparedPrefillAbsorb:
    """Prefill context handler absorbing `(token[1:], target_norm[0:-1])` into the L78 draft caches."""

    def __init__(
        self,
        weights: ModelWeights,
        auxiliary: torch.Tensor,
        metadata: Metadata,
        pool,
        *,
        draft_tables: torch.Tensor,
        inputs,
        runtime,
        embedding_runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        buffers=None,
    ):
        del auxiliary
        self.pool = pool
        self.draft_tables = draft_tables
        self.inputs = inputs
        tokens = metadata.token_ids.numel()
        rows = metadata.starts.numel()
        blocks = metadata.page_table.shape[1]
        device = metadata.token_ids.device
        absorb_meta = Metadata.allocate(tokens, rows, blocks, device, samples=rows, buffers=buffers)
        absorb_scratch = Scratch.allocate(weights.config, weights.shard, tokens, rows, device, buffers=buffers)
        self.absorb = PreparedPredictor(
            weights,
            absorb_scratch,
            absorb_meta,
            pool,
            mode="prefill" if rows == 1 and tokens > 1 else "decode",
            runtime=runtime,
            embedding_runtime=embedding_runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".absorb",
            workspace=workspace,
            overlap=False,
            cache_only=True,
            buffers=buffers,
        )

    def functional(self):
        return self

    def __call__(self, auxiliary: torch.Tensor, counts: torch.Tensor, metadata: Metadata):
        rows = metadata.starts.numel()
        tokens = metadata.token_ids.numel()
        previous = auxiliary[:rows]
        target_norm = auxiliary[rows:]
        slot = self.inputs.row_slot_ids[:rows].long().clamp(0, self.draft_tables.shape[0] - 1)
        draft_pages = self.draft_tables[slot]

        if rows == 1:
            before = metadata.starts[0]
            length = counts[0].to(torch.int64)
            skip = (before == 0).to(torch.int64)
            draft_len = (length - skip).clamp_min(0)
            idx = torch.arange(tokens, device=auxiliary.device)
            src_idx = (idx + skip).clamp_max(tokens - 1)
            tok = metadata.token_ids[src_idx]
            hid = target_norm[(src_idx - 1).clamp_min(0)]
            hid = torch.where(((idx == 0) & (before > 0))[:, None], previous, hid)
            pos = torch.where(idx < draft_len, (before - 1).clamp_min(0) + idx, -1)
            valid_count = draft_len.clamp_max(tokens).to(torch.int32).reshape(1)
            page_table = draft_pages.expand(tokens, -1)
        else:
            # 1-token-per-row decode fallback when speculation is enabled with width 1.
            active = (counts > 0) & (metadata.starts > 0)
            tok = torch.where(active, metadata.token_ids[:rows], 0)
            hid = torch.where(active[:, None], previous, 0)
            pos = torch.where(active, metadata.starts - 1, -1)
            valid_count = torch.full((1,), rows, dtype=torch.int32, device=auxiliary.device)
            page_table = draft_pages

        self.absorb(
            tok,
            hid,
            positions=pos,
            token_page_table=page_table,
            num_valid_tokens=valid_count,
        )

    def scratch_tensors(self):
        return ()
