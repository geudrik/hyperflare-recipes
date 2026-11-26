# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Speculative L78 MTP rounds with `index_share_for_mtp_iteration` and accepted-prefix absorption."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.paged_batch import Metadata, PreparedBatch
from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
)
from ignition.components.collectives import PreparedAllReduce
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.scratch import bind_scratch

from .config import PAGE_TOKENS
from .decoder import PreparedDecoder
from .mtp import PreparedPredictor


class PreparedRound:
    """Propose `width - 1` tokens with L78 MTP, verify in one packed target pass, and absorb accepted KV."""

    def __init__(self, owner, batch: int, width: int, name: str, *, buffers=None):
        self.owner = owner
        self.batch = batch
        self.width = width
        self.name = name
        o, b, w = owner, batch, width
        device = o.pool.backing.device
        blocks = o.inputs.page_tables.shape[1]
        self.blocks = blocks
        self.hidden = o.weights.config.hidden
        self.share_mtp_index = o.weights.config.index_share_for_mtp_iteration

        self.validator = PreparedBatch(
            o.inputs,
            o.requests,
            Metadata.allocate(b, b, blocks, device, buffers=buffers),
            mode="decode",
            shard=o.weights.shard,
            pool=o.pool,
            verification_width=w,
            page_tokens=PAGE_TOKENS,
            buffers=buffers,
        )
        self.validation = PreparedAllReduce(
            self.validator.validation_input,
            self.validator.validation_sum,
            runtime=o.collectives["runtime"],
            coordinator=o.collectives["coordinator"],
            session=o.session,
            name=name + ".validation",
        ).functional(session=o.session)

        common = dict(session=o.session, workspace=o.workspace, buffers=buffers, **o.collectives)
        target_meta = Metadata.allocate(b * w, b, blocks, device, samples=b * w, buffers=buffers)
        target_scratch = o.scratch.rows(b * w, b * w)
        self.decoder = PreparedDecoder(
            o.weights,
            target_scratch,
            target_meta,
            o.pool,
            mode="decode" if w == 1 else "verify",
            name=name + ".target",
            overlap=o.overlap,
            **common,
        )

        self.draft = None
        if w > 1:
            draft_meta = Metadata.allocate(b, b, blocks, device, samples=b, buffers=buffers)
            draft_scratch = o.draft_scratch.rows(b, b)
            self.draft = PreparedPredictor(
                o.weights,
                draft_scratch,
                draft_meta,
                o.pool,
                mode="decode",
                name=name + ".draft",
                overlap=o.overlap,
                cache_only=False,
                **common,
            )

        absorb_meta = Metadata.allocate(b * w, b, blocks, device, samples=b, buffers=buffers)
        absorb_scratch = o.draft_scratch.rows(b * w, b)
        self.absorb = PreparedPredictor(
            o.weights,
            absorb_scratch,
            absorb_meta,
            o.pool,
            mode="decode" if b * w <= 64 else "verify",
            name=name + ".absorb",
            overlap=False,
            cache_only=True,
            **common,
        )

        def zeros(shape, dtype=torch.int64):
            return torch.zeros(shape, dtype=dtype, device=device)

        self.candidates = zeros((b, w))
        self.drafts = zeros((b, w - 1))
        self.probabilities = zeros((b, w - 1, o.requests.vocab_size), torch.float32)
        self.valid = zeros((b, w - 1), torch.bool)
        self.seed, self.offset, self.sampled = (zeros((b,)) for _ in range(3))
        layouts = {
            "target": PreparedSpeculativeDistributions.scratch_layout(b, w, o.requests.vocab_size),
            "verify": PreparedStochasticVerification.scratch_layout(b, w, o.requests.vocab_size),
        }
        if w > 1:
            layouts["proposal"] = PreparedDraftDistribution.scratch_layout(b, 1, o.requests.vocab_size)
        self.sampling_scratch = {stage: bind_scratch(layout, device=device) for stage, layout in layouts.items()}
        self.operations = None

    def prepare(self):
        if self.operations is not None:
            return
        o, b, w = self.owner, self.batch, self.width
        device = o.requests.generation.device
        args = (o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)
        target = PreparedSpeculativeDistributions(
            self.decoder.scratch.logits.view(b, w, -1),
            *args,
            self.drafts,
            workspace=self.sampling_scratch["target"],
        )
        draft_logits = torch.empty((b, o.requests.vocab_size), dtype=torch.bfloat16, device=device)
        proposals = tuple(
            PreparedDraftDistribution(
                draft_logits.view(b, 1, -1),
                *args,
                self.drafts,
                prefix_offset=i,
                seed=self.seed,
                offset=self.offset,
                sampled=self.sampled,
                workspace=self.sampling_scratch["proposal"],
            )
            for i in range(w - 1)
        )
        target.prepare()
        for proposal in proposals:
            proposal.prepare()
        verify = PreparedStochasticVerification(
            self.probabilities,
            self.drafts,
            target.probabilities,
            *args,
            rng=o.rng,
            draft_valid=self.valid,
            target_valid=target.valid,
            token_limits=o.inputs.query_lengths[:b],
            workspace=self.sampling_scratch["verify"],
        )
        verify.prepare()
        prepare_sampling_broadcasts(proposals, verify, collectives=o.collectives, session=o.session, name=self.name)
        commit = PreparedSpeculativeCommit(
            o.requests,
            verify.output,
            self.candidates,
            o.inputs.row_slot_ids[:b],
            o.inputs.row_generations[:b],
            o.inputs.live_rows,
            o.completion,
            o.frame,
            o.sequence,
            logits=self.decoder.scratch.logits.view(b, w, -1),
            rng=o.rng,
            token_limits=o.inputs.query_lengths[:b],
            draft_context_lag=1,
        )
        commit.prepare()
        self.sampling_layout = {
            stage: {name: (tuple(val.shape), val.dtype) for name, val in values.items()}
            for stage, values in self.sampling_scratch.items()
        }
        target.functional(session=o.session)
        for proposal in proposals:
            proposal.functional(session=o.session)
        verify.functional(session=o.session)
        commit.functional(session=o.session)
        self.validator.functional()
        self.decoder.release_outputs()
        self.candidates = self.drafts = self.probabilities = self.valid = None
        self.seed = self.offset = self.sampled = self.sampling_scratch = None
        self.operations = target, proposals, verify, commit

    def __call__(self):
        o, b, w = self.owner, self.batch, self.width
        target, proposals, verify, commit = self.operations
        device = o.inputs.token_ids.device

        slots = o.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        limits = o.inputs.query_lengths[:b]
        validation, present = self.validator.validate()

        # Validate shifted draft page tables alongside target page tables.
        before_raw = o.requests.consumed_tokens[safe]
        draft_end = (before_raw - 1).clamp_min(0) + limits
        draft_pages = o.draft_tables[safe]
        block_ids = torch.arange(draft_pages.shape[1], device=device)
        draft_req = (limits > 0) & ((before_raw > 0) | (limits > 1))
        required_blocks = draft_req[:, None] & (block_ids < (draft_end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
        bad_draft = (required_blocks & ((draft_pages < 0) | (draft_pages >= o.pool.memory_capacity[1]))).any(1)
        slot_ids = torch.arange(o.requests.capacity, device=device)
        validation[0, : o.requests.capacity].add_(
            ((slot_ids[:, None] == slots[None, :]) & bad_draft[None, :]).any(1)
        )

        validated = self.validator.begin(self.validation(validation), present=present)
        active = validated.lengths > 0
        before = o.requests.consumed_tokens[safe]
        eff_limits = torch.where(active, limits, 0)
        states = torch.where(active, o.inputs.request_state_rows[safe, 0], 0)
        pending = o.requests.pending_token[safe]

        previous = torch.empty((b, self.hidden), dtype=torch.bfloat16, device=device)
        gather_rows(o.pool.last_hidden, states, previous)

        candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        candidates[:, 0].copy_(torch.where(active, pending, 0))
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.empty((b, w - 1, o.requests.vocab_size), dtype=torch.float32, device=device)
        valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        base_offset = torch.where(o.generation[safe] == o.requests.generation[safe], o.offset[safe], 0)
        seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        scratch = {
            stage: {name: torch.empty(shape, dtype=dtype, device=device) for name, (shape, dtype) in values.items()}
            for stage, values in self.sampling_layout.items()
        }

        draft_hidden = previous
        shared_mtp_selection = None
        draft_valid_count = torch.full((1,), b, dtype=torch.int32, device=device)
        for i, proposal in enumerate(proposals):
            tok = candidates[:, 0] if i == 0 else drafts[:, i - 1]
            proposing = active & (i < eff_limits - 1) & ((before - 1 + i) >= 0)
            pos = torch.where(proposing, before - 1 + i, -1)
            hid_in = torch.where(proposing[:, None], draft_hidden, 0)
            tok_in = torch.where(proposing, tok, 0)
            step_hidden, step_logits, step_sel = self.draft(
                tok_in,
                hid_in,
                positions=pos,
                token_page_table=draft_pages,
                num_valid_tokens=draft_valid_count,
                shared_selection=shared_mtp_selection if (i > 0 and self.share_mtp_index) else None,
            )
            if self.share_mtp_index:
                shared_mtp_selection = step_sel
            draft_hidden = step_hidden
            sampled = torch.empty((b,), dtype=torch.int64, device=device)
            proposal.run(
                scratch["proposal"],
                step_logits.view(b, 1, -1),
                candidates=drafts,
                seed=seed,
                offset=base_offset + 4 * i,
                sampled=sampled,
            )
            drafts[:, i].copy_(sampled)
            probabilities[:, i].copy_(scratch["proposal"]["probabilities"][:, 0])
            valid[:, i].copy_(scratch["proposal"]["valid"][:, 0] & proposing)

        if w > 1:
            matches = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = matches.any(1)
            base = torch.where(matches, base_offset[None, :], 0).sum(1)
            o.offset.copy_(torch.where(matched, base + 4 * (w - 1), o.offset))
            o.generation.copy_(torch.where(matched, o.requests.generation, o.generation))

        candidates[:, 1:].copy_(drafts)
        metadata = Metadata.pack(
            before,
            eff_limits,
            states,
            o.inputs.page_tables[safe],
            candidates,
            o.inputs.live_rows,
            token_capacity=b * w,
            sample_count=b * w,
            max_query_tokens=w,
        )
        _, logits, auxiliary, _ = self.decoder(metadata)
        all_normed = auxiliary[b:]
        target_probs = target.run(scratch["target"], logits.view(b, w, -1), candidates=drafts)
        acceptance = verify.run(
            scratch["verify"],
            probabilities,
            target_probs,
            scratch["target"]["valid"],
            drafts=drafts,
            draft_valid=valid,
            disjoint=True,
        )
        committed = commit(logits.view(b, w, -1), acceptance=acceptance, inputs=candidates)
        counts = committed.emitted_count

        # Extract accepted target normalized hidden states per request row from packed `all_normed`.
        cols = torch.arange(w, device=device)
        packed_idx = (metadata.query_start_loc[:-1, None] + cols[None, :]).clamp_max(b * w - 1).to(torch.int64)
        per_req_normed = all_normed[packed_idx]
        rows = torch.arange(b, device=device)
        endpoint_hidden = per_req_normed[rows, (counts - 1).clamp_min(0).to(torch.int64)]
        save_hidden(endpoint_hidden, o.pool.last_hidden, states, counts > 0)

        # Absorb true `(candidates[:, :counts], [previous, per_req_normed[:, :-1]])` into L78 draft caches.
        absorb_context = torch.cat((previous[:, None, :], per_req_normed[:, :-1, :]), dim=1)
        pos_grid = (before[:, None] - 1) + cols[None, :]
        absorb_valid = active[:, None] & (cols[None, :] < counts[:, None]) & (pos_grid >= 0)
        absorb_pos = torch.where(absorb_valid, pos_grid, -1).reshape(b * w)
        absorb_tok = torch.where(absorb_valid, candidates, 0).reshape(b * w)
        absorb_hid = torch.where(absorb_valid[..., None], absorb_context, 0).reshape(b * w, self.hidden)
        absorb_pages = draft_pages[:, None, :].expand(b, w, -1).reshape(b * w, -1)
        absorb_count = torch.full((1,), b * w, dtype=torch.int32, device=device)
        self.absorb(
            absorb_tok,
            absorb_hid,
            positions=absorb_pos,
            token_page_table=absorb_pages,
            num_valid_tokens=absorb_count,
        )
        return metadata, acceptance, committed

    def scratch_tensors(self):
        return ()
