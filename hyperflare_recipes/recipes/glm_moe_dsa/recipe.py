# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoints, serving range, and memory costs for 78-layer GLM-5.3 (GlmMoeDsaForCausalLM)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
    Speculation,
)

from .config import INDEX_RECORD_BYTES, LATENT_RECORD_BYTES, PAGE_TOKENS

# 78 target layers store 64 x 656B GLM_NSA latent records per page; only the 21 "full"
# indexer layers (0, 1, 2, 6, 10, ..., 74) store 64 x 132B FP8 DSA index records.
_TARGET_PAGE_BYTES = 78 * PAGE_TOKENS * LATENT_RECORD_BYTES + 21 * PAGE_TOKENS * INDEX_RECORD_BYTES
_DRAFT_PAGE_BYTES = PAGE_TOKENS * LATENT_RECORD_BYTES + PAGE_TOKENS * INDEX_RECORD_BYTES
# State row holds target partial pages, two shifted draft pages when MTP is enabled,
# last_hidden (6144 BF16 = 12,288B), and consumed_tokens (8B), 256-byte aligned by StateLayout.
_PLAIN_STATE_ROW_BYTES = (_TARGET_PAGE_BYTES + 12_296 + 255) // 256 * 256
_MTP_STATE_ROW_BYTES = (_TARGET_PAGE_BYTES + 2 * _DRAFT_PAGE_BYTES + 12_296 + 255) // 256 * 256
_GRAPH_BYTES = 8 << 30


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs: bool = False,
    core_storage=None,
    ranks=None,
):
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig, prepare_rank
    from .frontend import chat_template_asset

    speculation = plan.speculation
    drafting = (
        {}
        if speculation is None
        else {
            "speculative_widths": speculation.widths,
            "speculative_token_capacity": plan.speculative_token_capacity,
            "speculative_fixed_width": speculation.fixed_width,
        }
    )
    config = PreparationConfig(
        mtp_only=speculation is not None and speculation.mtp_only,
        prompt_logprobs=plan.prompt_logprobs,
        compile_workers=plan.compile_workers,
        autotune_effort=plan.autotune_effort,
        tuning_replica=plan.tuning_replica,
        native_dense_activations=plan.native_dense_activations,
        lock_gpu_clocks=plan.lock_gpu_clocks and plan.autotune_effort != "off",
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        roce_ring=plan.roce_ring,
        roce_chain=plan.roce_chain,
        context=plan.recipe.context,
        max_active=plan.concurrency,
        prefill_chunk_size=plan.prefill_chunk,
        snapshot_budget_bytes=plan.snapshots * plan.costs.state_row_bytes,
        headroom_bytes=plan.headroom_bytes + plan.reserve_bytes,
        compile_decoder=compile_forwards,
        retain_graphs=retain_graphs,
        kernel_cache=kernel_cache,
        mtp=speculation is not None,
        stream_overlap=plan.stream_overlap,
        expert_scale_compression=plan.expert_scale_compression,
        **drafting,
    )
    config = replace(config, chat_template=chat_template_asset(Path(snapshot).resolve(), cache_dir=plan.hub_cache))
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="glm_moe_dsa",
    served_model_name="GLM-5.3",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        ranges={"temperature": SamplingRange(0.95, 1.0), "top_p": SamplingRange(0.95, 1.0)},
    ),
    checkpoints=(
        Checkpoint(
            alias="glm-5.3-exl3-k3-nvfp4",
            repository="geudrik/GLM-5.3-EXL3-K3-NVFP4",
            revision="d7bfda2ea1f9eedb32541826da64002488c0bc2a",
            architecture="GlmMoeDsaForCausalLM",
            stored_bytes=348_383_061_393,
            device_bytes=333_161_883_136,
            draft_bytes=6_800_817_984,
            scale_compressed_device_bytes={"csf": 329_382_311_912},
            expansion_bytes=2 << 30,
        ),
        Checkpoint(
            alias="glm-5.3-exlr8",
            repository="kindlingai/glm-5.3-exlr8-k2-k3-k4",
            revision="c61022955565d143035dd4b0994fb6654c9c4899",
            architecture="GlmMoeDsaForCausalLM",
            stored_bytes=740_881_891_328,
            device_bytes=322_122_547_200,
            draft_bytes=5_905_580_032,
            expansion_bytes=2 << 30,
        ),
        Checkpoint(
            alias="glm-5.3-nvfp4",
            repository="nvidia/GLM-5.3-NVFP4",
            revision="e3b8f9f2fad29727dfa95e766c5cac18ea1414bf",
            architecture="GlmMoeDsaForCausalLM",
            stored_bytes=464_115_789_896,
            device_bytes=438_086_664_192,
            draft_bytes=6_800_817_984,
            scale_compressed_device_bytes={"csf": 412_316_860_416},
            expansion_bytes=2 << 30,
        ),
    ),
    context=1048576,
    page_tokens=PAGE_TOKENS,
    concurrency=32,
    max_concurrency=64,
    prefill_chunk=4096,
    speculation=Speculation(draft_tokens=4, token_capacity=128),
    max_draft_tokens=7,
    verification_rows=0,
    stream_overlap=True,
    ranks=MappingProxyType(
        {world: RankCosts(_MTP_STATE_ROW_BYTES, _TARGET_PAGE_BYTES + _DRAFT_PAGE_BYTES, _GRAPH_BYTES) for world in (2, 4, 8)}
    ),
    plain_ranks=MappingProxyType(
        {world: RankCosts(_PLAIN_STATE_ROW_BYTES, _TARGET_PAGE_BYTES, _GRAPH_BYTES) for world in (2, 4, 8)}
    ),
)
