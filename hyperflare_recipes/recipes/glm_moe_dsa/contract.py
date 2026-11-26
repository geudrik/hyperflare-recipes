# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, paged GLM_NSA/DSA cache bindings, and GLM-5.3 frontend contract."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import PAGE_TOKENS

VOCABULARY = 154880
INPUT_VOCABULARY = 154880

FRONTEND = c.frontend(
    tools=p.GLM_ARGUMENT_TAGS,
    assistant_marker="<|assistant|>",
    rejected_tokens=[*range(154830, 154836), 154854, 154855],
    message_end_markers=["<|user|>", "<|system|>", "<|observation|>"],
    prefix_boundary=c.prefix_boundary(
        ["system"],
        append_role="user",
        minimum_messages=0,
        required_start="[gMASK]<sop><|system|>",
        required_end="<|user|>",
    ),
)


def prepare(signatures, buffers, pool, *, vocabulary: int = VOCABULARY, draft_lag: int | None = None):
    kinds = {signature.kind for signature in signatures.values()}
    inputs = {kind: c.text_inputs(kind) for kind in kinds}
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=draft_lag,
        )
    )
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_LATENT, tokens_per_record=1)
        for name, tensor in pool.pages.items()
    ]
    page_tables = [
        dict(buffer="page_tables", page_offset=0),
        *([dict(buffer="draft_page_tables", page_offset=1)] if "draft_page_tables" in buffers else []),
    ]
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=c.state_view("request_pending_token", 8),
        cursor=cursor,
    )
    return c.model_contract(
        vocabulary=vocabulary,
        input_vocabulary=INPUT_VOCABULARY,
        page_tokens=PAGE_TOKENS,
        page_tables=page_tables,
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=graphs,
        vision=None,
        frontend=FRONTEND,
    )
