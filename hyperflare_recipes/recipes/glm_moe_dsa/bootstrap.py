# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare TP2/TP4/TP8 78-layer GLM-5.3 + L78 MTP graphs for the shared native runtime."""

from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_modes,
)
from hyperflare_recipes.components.speculation import SpeculativeRngState
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import VECTOR_TOKENS_FIELD, CompletionOutputs
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import (
    CollectivePreparation,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
    create_roce_runtime,
)
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import GraphBufferPool, ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import PAGE_TOKENS, is_exlr8_snapshot
from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch
from .frontend import prepare_frontend, runtime_assets
from .mtp import PreparedPrefillAbsorb
from .pool import ContinuationPool, continuation_layout, page_bytes
from .speculative import PreparedRound
from .weights import ModelWeights


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    prompt_logprobs: bool = False
    devices: tuple[int, ...] = (0, 1, 2, 3)
    hosts: tuple[str, ...] | None = None
    roce_ring: bool = False
    roce_chain: bool = False
    context: int = 1048576
    mtp: bool = True
    speculative_widths: tuple[int, ...] = (1, 2, 3, 4, 5)
    stream_overlap: bool = True
    expert_scale_compression: str | None = None
    exlr8_profile: str | None = None
    chat_template: dict | None = None

    def __post_init__(self):
        if self.mtp_only and (
            not self.mtp
            or max(self.speculative_widths, default=1) <= 1
            or self.speculative_fixed_width == 1
        ):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("GLM-5.3 expert scale compression must be None or 'csf'")
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if (
            not isinstance(self.devices, tuple)
            or len(self.devices) not in (2, 4, 8)
            or len(set(placements)) != len(self.devices)
            or (self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices)))
            or any(type(d) is not int or d < 0 for d in self.devices)
        ):
            raise ValueError("GLM-5.3 preparation requires two, four, or eight distinct GPUs")
        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        request_capacity(self.max_active)
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("GLM-5.3 context must be 64-aligned in [64, 1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("GLM-5.3 prefill chunk must be 64-aligned and fit the context")
        if self.mtp:
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if max(self.speculative_widths) > 8:
                raise ValueError("GLM-5.3 MTP supports at most seven draft tokens")
            if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
                raise ValueError("fixed verification width must belong to the prepared catalog")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")

    @property
    def speculative_shapes(self):
        return (
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if self.mtp
            else ()
        )

    @property
    def completion_token_capacity(self) -> int:
        return max((width for _, width in self.speculative_shapes), default=1)


def _snapshot_fingerprint(snapshot: Path) -> tuple[object, list[str]]:
    if is_exlr8_snapshot(snapshot):
        from b12x.moe.checkpoints.exlr8 import resolve_exlr8_manifest_path

        manifest_path = resolve_exlr8_manifest_path(snapshot)
        digests = [hashlib.sha256(manifest_path.read_bytes()).hexdigest()]
        return None, digests
    manifest = inspect_indexed_checkpoint(snapshot)
    return manifest, [s.header_sha256 for s in manifest.shards]


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config: PreparationConfig, *, rank: int, group, progress=None, core_storage):
    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest, headers = _snapshot_fingerprint(snapshot)
    weights = ModelWeights.load(
        snapshot if manifest is None else manifest,
        device,
        shard=shard,
        progress=progress,
        mtp=config.mtp,
        exlr8_profile=config.exlr8_profile,
        expert_scale_compression=config.expert_scale_compression,
        core_storage=core_storage,
    )
    del manifest
    release_unused()

    transient = contextlib.ExitStack()
    transient.enter_context(core_storage.transient())
    layout = continuation_layout(weights.config, mtp=config.mtp)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold at least one complete GLM-5.3 continuation")
    slots, blocks = request_capacity(config.max_active), config.context // PAGE_TOKENS
    shapes = config.speculative_shapes
    decode_tokens = max((b * w for b, w in shapes), default=slots)
    tokens = max(config.prefill_chunk_size, decode_tokens)
    state_rows = slots + snapshots
    pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
    p_bytes = page_bytes(weights.config, mtp=config.mtp)
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)

    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(
            weights.config,
            shard,
            state_rows + 1,
            pages,
            device,
            mtp=config.mtp,
            storage=core_storage,
            maximum_pages=total_memory // p_bytes,
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + 2 * slots),
        )
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        draft_tables = torch.full_like(inputs.page_tables, -1) if config.mtp else None
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device
        )
        coordinator = CollectivePreparation(group)
        vocab_cols = weights.config.vocabulary_partition(shard)[2] * shard.world_size
        if coordinator.spans_hosts:
            gather_bytes = max(
                decode_tokens * weights.config.vocabulary_partition(shard)[2] * 2,
                tokens * (weights.config.hidden // shard.world_size) * 2,
            )
            collective = prefill_collective = vocabulary_collective = embedding_collective = create_roce_runtime(
                group,
                device,
                max_tokens=decode_tokens,
                pipe_tokens=tokens,
                hidden_size=weights.config.hidden,
                gather_bytes=gather_bytes,
                ring=config.roce_ring,
                ring_open=config.roce_chain,
                core_storage=core_storage,
            )
        else:
            collective = create_all_reduce_runtime(
                group,
                device,
                max_tokens=decode_tokens,
                hidden_size=weights.config.hidden,
                ipc=core_storage.peer_storage,
            )
            prefill_collective = create_dma_all_reduce_runtime(
                group,
                device,
                max_tokens=tokens,
                hidden_size=weights.config.hidden,
                ipc=core_storage.peer_storage,
            )
            vocabulary_collective = create_all_gather_runtime(
                group,
                device,
                max_rows=decode_tokens,
                columns=vocab_cols,
                ipc=core_storage.peer_storage,
            )
            embedding_collective = create_all_gather_runtime(
                group,
                device,
                max_rows=tokens,
                columns=weights.config.hidden,
                ipc=core_storage.peer_storage,
            )

        identity = hashlib.sha256(
            json.dumps(
                {
                    "config": weights.config.raw,
                    "quantization": weights.config.quantization,
                    "container": weights.config.container,
                    "headers": headers,
                    "world_size": shard.world_size,
                    "mtp": config.mtp,
                    "contract": "glm_moe_dsa.paged-text.v1",
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="glm_moe_dsa",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        register_benchmark_state(
            session, pool.reserved_backing, storage=pool.reserved_backing, restore=pool.clear_for_preparation
        )
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        graph_buffers = GraphBufferPool(device, chunk_bytes=2 << 20)
        private_buffers = GraphBufferPool(device, chunk_bytes=2 << 20)
        with core_storage.scratch_pool() as scratch_pool:
            prefill_storage = Scratch.allocate(
                weights.config, shard, config.prefill_chunk_size, 1, device, buffers=graph_buffers.cursor()
            )
            decode_storage = Scratch.allocate(
                weights.config, shard, decode_tokens, decode_tokens, device, buffers=graph_buffers.cursor()
            )
            draft_storage = (
                Scratch.allocate(
                    weights.config, shard, decode_tokens, decode_tokens, device, buffers=graph_buffers.cursor()
                )
                if config.mtp
                else None
            )

        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        if draft_tables is not None:
            buffers["draft_page_tables"] = draft_tables

        collectives = dict(
            runtime=collective,
            embedding_runtime=embedding_collective,
            vocabulary_runtime=vocabulary_collective,
            coordinator=coordinator,
        )
        speculation = None
        if config.mtp:
            speculation = SimpleNamespace(
                weights=weights,
                pool=pool,
                inputs=inputs,
                draft_tables=draft_tables,
                requests=requests,
                scratch=decode_storage,
                draft_scratch=draft_storage,
                session=session,
                workspace=arena,
                collectives=collectives,
                overlap=config.stream_overlap,
                completion=completion,
                frame=frame,
                sequence=sequence,
                rng=SpeculativeRngState.allocate(device, capacity=slots),
                offset=torch.zeros(slots, dtype=torch.int64, device=device),
                generation=torch.zeros(slots, dtype=torch.int64, device=device),
            )

    scoring = PromptScoring.allocate(
        config,
        device,
        buffers,
        frame=frame,
        group=group,
        ipc=core_storage.peer_storage,
        runtime=collective,
        coordinator=coordinator,
    )
    forwards, signatures, metadata = {}, {}, {}
    prefills, batches = prefill_capacities(config.prefill_chunk_size), batch_capacities(config.max_active)
    modes = serving_modes(config.mtp, config.mtp_only)

    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, tokens_cap, fields, enabled=None):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens_cap, tuple(fields), speculation_enabled=enabled)

        base_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            mode_inputs = (*base_inputs, *(("draft_page_tables",) if enabled else ()))
            for kind, mode, sizes in prefill_modes(prefills, () if enabled else reversed(batches), scoring):
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    name = f"{kind}{capacity}" + (suffix if mode == "prefill" else "")
                    private = private_buffers.cursor()
                    m = metadata[name] = Metadata.allocate(capacity, rows, blocks, device, buffers=private)
                    scratch = (prefill_storage if mode == "prefill" else decode_storage).rows(capacity, rows)
                    exec_collectives = dict(
                        collectives, runtime=prefill_collective if mode == "prefill" else collective
                    )
                    decoder = PreparedDecoder(
                        mode_weights,
                        scratch,
                        m,
                        pool,
                        mode=mode,
                        scoring=scoring if kind == "scored_prefill" else None,
                        session=session,
                        name=name,
                        workspace=arena,
                        overlap=config.stream_overlap,
                        buffers=private,
                        **exec_collectives,
                    )
                    batch = PreparedBatch(
                        inputs,
                        requests,
                        m,
                        mode=mode,
                        shard=shard,
                        pool=pool,
                        page_tokens=PAGE_TOKENS,
                        buffers=private,
                    )
                    context = (
                        partial(
                            PreparedPrefillAbsorb,
                            draft_tables=draft_tables,
                            inputs=inputs,
                            buffers=private,
                            **exec_collectives,
                        )
                        if enabled
                        else None
                    )
                    forward = PreparedGeneration(
                        decoder,
                        batch,
                        completion,
                        frame,
                        sequence,
                        runtime=collective,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".generation",
                        workspace=arena,
                        context_factory=context,
                    )
                    add(name, forward, kind, rows, capacity if mode == "prefill" else 1, mode_inputs, enabled)

        if speculation is not None:
            spec_inputs = (*base_inputs, "draft_page_tables")
            for batch, width in sorted(shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                name = f"speculative{batch}x{width}"
                forward = PreparedRound(speculation, batch, width, name, buffers=private_buffers.cursor())
                forward.prepare()
                add(name, forward, "speculative", batch, width, spec_inputs, True)

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in reversed(batches):
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(
                    mode_weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=capacity,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    activation_mode="auto",
                    workspace=arena,
                )
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(
                        mode,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=collective,
                        coordinator=coordinator,
                        session=session,
                        name=name,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=enabled,
                        page_tokens=PAGE_TOKENS,
                        trailing_pages=tuple(pool.draft_pages()) if enabled else (),
                        trailing_tables=draft_tables if enabled else None,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(
                        name,
                        forward,
                        mode,
                        capacity,
                        1,
                        (*fields, "page_tables", *(("draft_page_tables",) if enabled else ()), *commands.buffers()),
                        enabled,
                    )

    prefill_storage = decode_storage = draft_storage = None
    if speculation is not None:
        speculation.scratch = speculation.draft_scratch = None
    metadata.clear()

    with phase(progress, "Prepare and tune kernels") as stage, transient:
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
    arena.release_preparation()
    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    if config.compile_decoder:
        scratch_pool.release_backing()

    def materialize():
        scratch_pool.materialize()
        pool.clear_for_preparation()

    try:
        graphs, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=collective,
            coordinator=coordinator,
            compile_decoder=config.compile_decoder,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=materialize,
            warmup_storage=core_storage,
            compile_kinds=("prefill", "scored_prefill", "decode", "resume", "speculative"),
        )
    finally:
        scratch_pool.materialize()

    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    assets = runtime_assets(snapshot, chat_template=config.chat_template)
    frontend = prepare_frontend(snapshot, eos_token_ids=weights.config.eos_token_ids)
    server_config = {
        "identity": identity,
        "model_id": RECIPE.served_model_name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": PAGE_TOKENS,
        "frontend": frontend,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": assets,
        "model_contract": prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=vocabulary,
            draft_lag=1 if config.mtp else None,
        ),
    }
    if config.mtp:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_fixed_width=config.speculative_fixed_width,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity
            ),
        )

    free, total = torch.cuda.mem_get_info(device)
    memory = {
        "rank": rank,
        "world_size": shard.world_size,
        "device": config.devices[rank],
        "weights_bytes": weights.allocated_bytes,
        "expert_scale_compression": config.expert_scale_compression,
        "mapped_host_bytes": 0,
        "offloaded_bytes": 0,
        "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * layout.row_bytes,
        "pages": pages,
        "page_bytes": p_bytes,
        "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * p_bytes,
        "kv_dtype": "float8_e4m3fn",
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs),
        "graph_buffer_bytes": graph_buffers.nbytes,
        "private_buffer_bytes": private_buffers.nbytes,
        "prefill_capacities": prefills,
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "tuning": tuning,
        "compiled_decoder": config.compile_decoder,
        "speculative_shapes": shapes,
        "speculative_token_capacity": server_config.get("speculative_token_capacity", 0),
    }
    if scoring is not None:
        memory.update(scoring.memory_report())

    channels = tuple(
        dict.fromkeys(
            c for c in (collective, prefill_collective, vocabulary_collective, embedding_collective) if c is not None
        )
    )
    disposable = [arena.tensor, weights.scale_scratch, graph_buffers.chunks, private_buffers.chunks]
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if hasattr(forward, "scratch_tensors"):
            disposable.append(forward.scratch_tensors())
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)
        if hasattr(forward, "decoder"):
            disposable.append(forward.decoder.scratch_tensors())
        if getattr(forward, "context", None) is not None:
            disposable.append(forward.context.scratch_tensors())

    return PreparedModel(
        rebuild_weights=declare_weights(weights, components=("embedding", "norm", "head", "draft")),
        device=config.devices[rank],
        graphs=graphs,
        buffers=buffers,
        signatures={name: signatures[name] for name in graphs},
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        forwards={name: compiled.get(name, forwards[name]) for name in graphs},
        export_zero_ranges=(
            *(() if scoring is None else scoring.zero_ranges()),
            *storage_ranges(disposable),
            *completion.zero_ranges(),
        ),
        resources=(
            scoring,
            weights,
            pool,
            requests,
            inputs,
            draft_tables,
            admission,
            commands,
            completion,
            arena,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
            coordinator,
            scratch_pool,
            graph_buffers,
            private_buffers,
            speculation,
            *channels,
        ),
        close_resources=(*channels, *((scoring,) if scoring is not None else ())),
    )
