# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared 78-layer GLM-5.3 decoder with cross-layer DSA sharing and shared-expert overlap."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.rms_norm import PreparedIndexedRMSNorm, PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.components.collectives import (
    PreparedAllReduce,
    PreparedAllReduceAdd,
    PreparedAllReduceRMSNorm,
    WeightedGroupSource,
)
from ignition.components.state import gather_rows
from ignition.preparation.persistent import persistent_copy

from .config import ModelConfig
from .mla import AttentionScratch, PreparedGlmDsaMLA, compute_token_slots
from .weights import LayerWeights, ModelWeights


@dataclass(frozen=True)
class Scratch:
    embedding: torch.Tensor
    local_embedding: torch.Tensor
    normalized: torch.Tensor
    residual: torch.Tensor
    reduced: torch.Tensor
    partial: torch.Tensor
    attention: AttentionScratch
    dense: MLPScratch
    shared: MLPScratch
    router_logits: torch.Tensor
    router: RouterScratch
    experts: torch.Tensor
    expert_routes: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(
        cls,
        config: ModelConfig,
        shard,
        tokens: int,
        samples: int,
        device,
        *,
        buffers=None,
    ) -> Scratch:
        def zeros(rows, columns, dtype=torch.bfloat16):
            return (
                torch.zeros((rows, columns), dtype=dtype, device=device)
                if buffers is None
                else buffers.zeros((rows, columns), dtype)
            )

        hidden = config.hidden
        experts_count = int(config.raw["n_routed_experts"])
        top_k = int(config.raw["num_experts_per_tok"])
        vocab_width = config.vocabulary_partition(shard)[2]
        return cls(
            embedding=zeros(tokens, hidden),
            local_embedding=zeros(tokens, hidden // shard.world_size),
            normalized=zeros(tokens, hidden),
            residual=zeros(tokens, hidden),
            reduced=zeros(tokens, hidden),
            partial=zeros(tokens, hidden),
            attention=AttentionScratch.allocate(config, shard, tokens, device, buffers=buffers),
            dense=MLPScratch.allocate(
                tokens, hidden, int(config.raw["intermediate_size"]) // shard.world_size, device, buffers=buffers
            ),
            shared=MLPScratch.allocate(
                tokens, hidden, int(config.raw["moe_intermediate_size"]) // shard.world_size, device, buffers=buffers
            ),
            router_logits=zeros(tokens, experts_count, torch.float32),
            router=RouterScratch.allocate(tokens, device, experts=experts_count, top_k=top_k, buffers=buffers),
            experts=zeros(tokens, hidden),
            expert_routes=(
                torch.zeros((tokens, top_k, hidden), dtype=torch.bfloat16, device=device)
                if buffers is None
                else buffers.zeros((tokens, top_k, hidden), torch.bfloat16)
            ),
            hidden=zeros(samples, hidden),
            local_logits=zeros(samples, vocab_width),
            logits=zeros(samples, config.vocabulary),
        )

    def rows(self, tokens: int, samples: int) -> Scratch:
        return Scratch(
            embedding=self.embedding[:tokens],
            local_embedding=self.local_embedding[:tokens],
            normalized=self.normalized[:tokens],
            residual=self.residual[:tokens],
            reduced=self.reduced[:tokens],
            partial=self.partial[:tokens],
            attention=self.attention.rows(tokens),
            dense=self.dense.rows(tokens),
            shared=self.shared.rows(tokens),
            router_logits=self.router_logits[:tokens],
            router=self.router.rows(tokens),
            experts=self.experts[:tokens],
            expert_routes=self.expert_routes[:tokens],
            hidden=self.hidden[:samples],
            local_logits=self.local_logits[:samples],
            logits=self.logits[:samples],
        )


class PreparedFeedForward:
    """Dense SwiGLU (L0..2) or Shared + 256-expert Routed MoE (L3..77, L78) with stream overlap."""

    def __init__(
        self,
        weights: LayerWeights,
        config: ModelConfig,
        source: torch.Tensor,
        scratch: Scratch,
        metadata,
        *,
        session,
        name: str,
        workspace,
        overlap: bool,
        route_output: torch.Tensor | None = None,
        live_counts: torch.Tensor | None = None,
    ):
        routed = weights.experts is not None
        storage = scratch.shared if routed else scratch.dense
        self.mlp = PreparedMLP(
            source,
            weights.mlp,
            storage.gate_up,
            storage.intermediate,
            storage.output,
            session=session,
            name=name + (".shared" if routed else ".dense"),
            workspace=workspace,
            swiglu_limit=float("inf"),
            round_silu=False,
            activation_mode="auto",
        )
        self.experts = self.concurrent = self.router = self.router_projection = None
        if routed:
            valid_tokens = metadata.live_counts[:1] if live_counts is None else live_counts
            self.router_projection = UnquantizedProjection(
                source,
                weights.router,
                scratch.router_logits,
                session=session,
                name=name + ".router",
            ).functional(session=session)
            self.router = PreparedRouter(
                scratch.router_logits,
                scratch.router,
                session=session,
                name=name + ".route",
                score_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=float(config.raw["routed_scaling_factor"]),
                correction_bias=weights.correction,
                num_valid_tokens=valid_tokens,
            )
            self.experts = PreparedRoutedExperts(
                source,
                weights.experts,
                scratch.router.ids,
                scratch.router.weights,
                scratch.experts,
                session=session,
                name=name + ".experts",
                workspace=workspace,
                router_plan=self.router.plan,
                router=self.router,
                route_output=route_output,
            )
            rows = source.shape[0]
            if overlap and workspace.overlap and rows <= 256:
                self.concurrent = ConcurrentSharedExpert(
                    self.mlp,
                    parallel_plans=(self.router_projection.plan, self.router.plan, self.experts.plan),
                    session=session,
                    workspace=workspace,
                    defer_launch=rows <= 8,
                )
        self.partial_dtype = scratch.partial.dtype
        self.output_source = None if self.experts is None else self.experts.output_source
        if self.concurrent is not None:
            self.concurrent.functional(session=session)
        if self.experts is not None:
            self.experts.functional(session=session)
            self.router.functional(session=session)
        self.mlp.functional(session=session)

    def __call__(self, source: torch.Tensor, *, num_valid_tokens: torch.Tensor, combine_output: bool = True):
        if self.experts is None:
            return self.mlp(source)
        pending = None if self.concurrent is None else self.concurrent.start(source)
        logits = self.router_projection(source)
        routes = self.experts.route(logits, num_valid_tokens=num_valid_tokens)
        routed = self.experts(
            source,
            routes.ids,
            routes.weights,
            router_logits=logits,
            selected_logits=routes.selected_logits,
            num_valid_tokens=num_valid_tokens,
        )
        shared = self.mlp(source) if self.concurrent is None else self.concurrent.finish(pending, routed)
        if not combine_output:
            return routed, shared
        return (routed.float() + shared.float()).to(self.partial_dtype)


class PreparedDecoderLayer:
    """GLM-5.3 decoder layer with fused AllReduce+RMSNorm across TP ranks when eligible."""

    def __init__(
        self,
        attention: PreparedGlmDsaMLA,
        feed_forward: PreparedFeedForward,
        weights: LayerWeights,
        scratch: Scratch,
        *,
        epsilon: float,
        runtime,
        coordinator,
        session,
        name: str,
        first: bool,
        fused: bool,
        next_norm: torch.Tensor | None,
    ):
        self.attention = attention
        self.feed_forward = feed_forward
        self.fused = fused
        self.input_norm = (
            None
            if fused and not first
            else PreparedRMSNorm(
                scratch.residual,
                weights.input_norm,
                scratch.normalized,
                eps=epsilon,
                session=session,
                name=name + ".input_norm",
                zero_centered=False,
                residual=None if first else scratch.reduced,
            ).functional()
        )
        self.attention_reduce = None
        self.output_norm = None
        self.feed_forward_reduce = None
        self.final_reduce = None
        if fused:
            self.post_norm = PreparedAllReduceRMSNorm(
                scratch.attention.output,
                scratch.residual,
                weights.post_attention_norm,
                scratch.normalized,
                eps=epsilon,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".attention_norm",
                zero_centered=False,
                reduction_dtype=torch.bfloat16,
            ).functional(session=session)
            output = scratch.dense.output if weights.experts is None else feed_forward.output_source
            input_addend = None if weights.experts is None else scratch.shared.output
            if next_norm is not None:
                self.output_norm = PreparedAllReduceRMSNorm(
                    output,
                    scratch.residual,
                    next_norm,
                    scratch.normalized,
                    eps=epsilon,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".feed_forward_norm",
                    zero_centered=False,
                    reduction_dtype=torch.bfloat16,
                    input_addend=input_addend,
                ).functional(session=session)
            else:
                self.final_reduce = PreparedAllReduceAdd(
                    output,
                    scratch.residual,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".feed_forward_residual",
                    reduction_dtype=torch.bfloat16,
                    input_addend=input_addend,
                ).functional(session=session)
        else:
            self.attention_reduce = PreparedAllReduce(
                scratch.attention.output,
                scratch.reduced,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".attention_reduce",
            ).functional(session=session)
            self.post_norm = PreparedRMSNorm(
                scratch.residual,
                weights.post_attention_norm,
                scratch.normalized,
                residual=scratch.reduced,
                eps=epsilon,
                zero_centered=False,
                session=session,
                name=name + ".attention_norm",
            ).functional()
        if self.output_norm is None and self.final_reduce is None:
            output = scratch.dense.output if weights.experts is None else scratch.partial
            self.feed_forward_reduce = PreparedAllReduce(
                output,
                scratch.reduced,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".feed_forward_reduce",
            ).functional(session=session)

    def normalize(self, residual: torch.Tensor, update: torch.Tensor | None, normalized: torch.Tensor | None):
        return normalized if self.input_norm is None else self.input_norm(residual, update)

    def __call__(
        self,
        normalized: torch.Tensor,
        residual: torch.Tensor,
        *,
        positions: torch.Tensor,
        token_page_table: torch.Tensor,
        slots: torch.Tensor,
        visible: torch.Tensor,
        num_valid_tokens: torch.Tensor,
        shared_selection: tuple[torch.Tensor, torch.Tensor] | None,
    ):
        attended, selection = self.attention(
            normalized,
            positions=positions,
            token_page_table=token_page_table,
            slots=slots,
            visible=visible,
            shared_selection=shared_selection,
        )
        if self.attention_reduce is not None:
            attended = self.attention_reduce(attended)
        normalized = self.post_norm(attended, residual) if self.fused else self.post_norm(residual, attended)
        fused_ffn = self.output_norm is not None or self.final_reduce is not None
        output = self.feed_forward(normalized, num_valid_tokens=num_valid_tokens, combine_output=not fused_ffn)
        routed, shared = output if isinstance(output, tuple) else (output, None)
        groups = {}
        if isinstance(routed, WeightedGroupSource):
            groups = dict(group_weights=routed.weights, group_ids=routed.ids)
            routed = routed.values
        if self.output_norm is not None:
            return self.output_norm(routed, residual, input_addend=shared, **groups), None, selection
        if self.final_reduce is not None:
            self.final_reduce(routed, residual, input_addend=shared, **groups)
            return None, None, selection
        return None, self.feed_forward_reduce(output), selection


class PreparedDecoder:
    """78-layer target forward threading DSA top-k selections across shared layers."""

    def __init__(
        self,
        weights: ModelWeights,
        scratch: Scratch,
        metadata,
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
        scoring=None,
        buffers=None,
    ):
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        self.mode = mode
        self.has_draft = weights.draft is not None
        config = weights.config
        device = scratch.embedding.device
        inv_freq = persistent_copy(config.rotary_frequencies(device))

        self.auxiliary = (
            (
                torch.zeros(
                    (metadata.starts.numel() + scratch.embedding.shape[0], config.hidden),
                    dtype=torch.bfloat16,
                    device=device,
                )
                if buffers is None
                else buffers.zeros((metadata.starts.numel() + scratch.embedding.shape[0], config.hidden), torch.bfloat16)
            )
            if self.has_draft
            else None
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

        fused = PreparedAllReduceRMSNorm.fits(runtime, scratch.partial)
        self.fused = fused
        experts_count = int(config.raw["n_routed_experts"])
        self.layers = []
        for index, lw in enumerate(weights.layers):
            prefix = f"{name}.layer{index}"
            attention = PreparedGlmDsaMLA(
                index,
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
                name=prefix + ".attention",
                workspace=workspace,
                buffers=buffers,
            )
            following = weights.layers[index + 1].input_norm if fused and index + 1 < len(weights.layers) else None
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
                name=prefix + ".mlp",
                workspace=workspace,
                overlap=overlap,
                route_output=route_output,
            )
            self.layers.append(
                PreparedDecoderLayer(
                    attention,
                    ffn,
                    lw,
                    scratch,
                    epsilon=config.rms_norm_eps,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=prefix,
                    first=index == 0,
                    fused=fused,
                    next_norm=following,
                )
            )

        self.full_norm = (
            PreparedRMSNorm(
                scratch.residual,
                weights.norm,
                scratch.normalized,
                eps=config.rms_norm_eps,
                zero_centered=False,
                session=session,
                name=name + ".full_norm",
            ).functional()
            if self.has_draft or scoring is not None
            else None
        )
        self.sampled_norm = (
            None
            if self.full_norm is not None
            else PreparedIndexedRMSNorm(
                scratch.residual,
                metadata.sample_indices,
                weights.norm,
                scratch.hidden,
                eps=config.rms_norm_eps,
                zero_centered=False,
                session=session,
                name=name + ".norm",
            ).functional()
        )
        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                scratch.embedding,
                weights.head,
                vocabulary=config.vocabulary,
                session=session,
                coordinator=coordinator,
                name=name + ".prompt",
            )
        )
        self.head = PreparedVocabularyProjection(
            scratch.hidden,
            weights.head,
            scratch.local_logits,
            scratch.logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".head",
            activation_mode="auto",
            workspace=workspace,
        ).functional(session=session)

    def __call__(self, metadata):
        previous = None
        if self.has_draft:
            rows = metadata.state_rows.numel()
            previous = torch.empty((rows, self.weights.config.hidden), dtype=torch.bfloat16, device=metadata.token_ids.device)
            gather_rows(self.pool.last_hidden, metadata.state_rows, previous)

        hidden = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        slots = compute_token_slots(metadata.positions, metadata.token_page_table)
        visible = (metadata.positions + 1).clamp_min(0).to(torch.int32)
        num_valid_tokens = metadata.live_counts[:1]

        residual, normalized, update = hidden, None, None
        selection = None
        for layer in self.layers:
            normalized = layer.normalize(residual, update, normalized)
            normalized, update, selection = layer(
                normalized,
                residual,
                positions=metadata.positions,
                token_page_table=metadata.token_page_table,
                slots=slots,
                visible=visible,
                num_valid_tokens=num_valid_tokens,
                shared_selection=None if layer.attention.full_indexer else selection,
            )
        if update is not None:
            residual.add_(update)

        auxiliary = None
        if self.full_norm is not None:
            all_normed = self.full_norm(residual)
            sampled = all_normed[metadata.sample_indices]
            if self.scoring is not None:
                self.scoring(all_normed)
            if self.has_draft:
                # Pack [previous_last_hidden (rows), all_normed (tokens)] so PreparedGeneration's
                # post-save_hidden context callback sees the pre-step last_hidden untouched.
                auxiliary = torch.cat((previous, all_normed), dim=0)
        else:
            sampled = self.sampled_norm(residual, metadata.sample_indices)
        return sampled, self.head(sampled), auxiliary, None

    def commit(self, counts, records, metadata):
        del counts, records, metadata

    def release_outputs(self):
        self.scratch = self.metadata = self.auxiliary = None
        for layer in self.layers:
            layer.feed_forward.output_source = None

    def scratch_tensors(self):
        return ()
