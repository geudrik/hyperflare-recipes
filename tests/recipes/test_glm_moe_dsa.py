# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for the 78-layer GLM-5.3 (`glm_moe_dsa`) recipe, pool, contract, and MLA numerics."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaRMSNorm,
    GlmMoeDsaRotaryEmbedding,
    apply_rotary_pos_emb_interleave,
)

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import aliases, resolve
from hyperflare_recipes.recipes.glm_moe_dsa.config import (
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    PAGE_TOKENS,
    ModelConfig,
)
from hyperflare_recipes.recipes.glm_moe_dsa.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.glm_moe_dsa.mla import (
    append_slot_to_shared_selection,
    compute_token_slots,
    index_key_norm_rope_reference,
    logical_to_physical_selection,
    pack_glm_nsa_latent_reference,
    rotary_interleave_reference,
)
from hyperflare_recipes.recipes.glm_moe_dsa.pool import (
    ContinuationPool,
    continuation_layout,
    page_bytes,
    page_specs,
)
from hyperflare_recipes.recipes.glm_moe_dsa.recipe import RECIPE
from ignition.preparation.execution import GraphSignature

_HUB = Path.home() / ".cache" / "huggingface" / "hub"

CACHED_SNAPSHOTS = (
    _HUB / "models--geudrik--GLM-5.3-EXL3-K3-NVFP4" / "snapshots" / "d7bfda2ea1f9eedb32541826da64002488c0bc2a",
    _HUB / "models--kindlingai--glm-5.3-exlr8-k2-k3-k4" / "snapshots" / "c61022955565d143035dd4b0994fb6654c9c4899",
    _HUB / "models--nvidia--GLM-5.3-NVFP4" / "snapshots" / "e3b8f9f2fad29727dfa95e766c5cac18ea1414bf",
)


def _synthetic_config_dict() -> dict:
    return {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "dtype": "bfloat16",
        "eos_token_id": [154820, 154827, 154829],
        "first_k_dense_replace": 3,
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": 6144,
        "index_head_dim": 128,
        "index_n_heads": 32,
        "index_share_for_mtp_iteration": True,
        "index_skip_topk_offset": 3,
        "index_topk": 2048,
        "index_topk_freq": 4,
        "indexer_rope_interleave": True,
        "indexer_types": [
            "full" if i in (0, 1, 2) or (i >= 6 and (i - 6) % 4 == 0) else "shared"
            for i in range(78)
        ],
        "intermediate_size": 12288,
        "kv_lora_rank": 512,
        "max_position_embeddings": 1048576,
        "mlp_bias": False,
        "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 75,
        "model_type": "glm_moe_dsa",
        "moe_intermediate_size": 2048,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 64,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 78,
        "num_key_value_heads": 64,
        "num_nextn_predict_layers": 1,
        "q_lora_rank": 2048,
        "qk_head_dim": 256,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "rms_norm_eps": 1e-5,
        "rope_interleave": True,
        "rope_parameters": {"rope_theta": 8_000_000, "rope_type": "default"},
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "tie_word_embeddings": False,
        "v_head_dim": 256,
        "vocab_size": 154880,
    }


def test_glm_moe_dsa_recipe_registered_and_resolves_all_checkpoints():
    registered = aliases()
    for alias, repo in (
        ("glm-5.3-exl3-k3-nvfp4", "geudrik/GLM-5.3-EXL3-K3-NVFP4"),
        ("glm-5.3-exlr8", "kindlingai/glm-5.3-exlr8-k2-k3-k4"),
        ("glm-5.3-nvfp4", "nvidia/GLM-5.3-NVFP4"),
    ):
        assert alias in registered
        by_alias = resolve(alias)
        by_repo = resolve(repo)
        assert by_alias.recipe is RECIPE
        assert by_repo.recipe is RECIPE
        assert by_alias.checkpoint.repository == repo


@pytest.mark.parametrize("snapshot", CACHED_SNAPSHOTS)
def test_model_config_loads_real_cached_glm53_configs(snapshot: Path):
    if not (snapshot / "config.json").is_file():
        pytest.skip(f"{snapshot} config.json not cached")
    cfg = ModelConfig.load(snapshot)
    assert cfg.layers == 78
    assert cfg.hidden == 6144
    assert cfg.vocabulary == 154880
    assert cfg.has_mtp is True
    assert cfg.index_share_for_mtp_iteration is True
    expected_full = (0, 1, 2, *range(6, 78, 4))
    assert len(expected_full) == 21
    assert cfg.full_indexer_layers == expected_full
    assert cfg.has_full_indexer(78) is True
    assert cfg.is_routed(2) is False
    assert cfg.is_routed(3) is True
    assert cfg.is_routed(78) is True
    for world in (2, 4, 8):
        for rank in range(world):
            shard = TensorParallelShard(rank, world)
            cfg.validate_shard(shard)
            v0, v1, width = cfg.vocabulary_partition(shard)
            assert width % 64 == 0
            assert 0 <= v0 <= v1 <= cfg.vocabulary


def test_pool_and_contract_match_recipe_rank_costs():
    cfg = ModelConfig.from_dict(_synthetic_config_dict())
    specs_plain = list(page_specs(cfg, mtp=False))
    specs_mtp = list(page_specs(cfg, mtp=True))
    assert len(specs_plain) == 78 + 21
    assert len(specs_mtp) == 78 + 21 + 2

    plain_page = page_bytes(cfg, mtp=False)
    mtp_page = page_bytes(cfg, mtp=True)
    assert plain_page == 78 * PAGE_TOKENS * LATENT_RECORD_BYTES + 21 * PAGE_TOKENS * INDEX_RECORD_BYTES
    assert mtp_page == plain_page + PAGE_TOKENS * (LATENT_RECORD_BYTES + INDEX_RECORD_BYTES)
    assert RECIPE.plain_ranks[4].page_bytes == plain_page
    assert RECIPE.ranks[4].page_bytes == mtp_page

    plain_layout = continuation_layout(cfg, mtp=False)
    mtp_layout = continuation_layout(cfg, mtp=True)
    assert RECIPE.plain_ranks[4].state_row_bytes == plain_layout.row_bytes
    assert RECIPE.ranks[4].state_row_bytes == mtp_layout.row_bytes

    pool = ContinuationPool.for_model(cfg, TensorParallelShard(0, 4), slots=4, pages=3, device="cpu", mtp=True)
    assert len(list(pool.partial_pages())) == 78 + 21
    assert [name for name, _ in pool.draft_pages()] == ["draft.latent", "draft.index"]
    assert pool.latent_cache(0).shape == (3, PAGE_TOKENS, LATENT_RECORD_BYTES)
    assert pool.latent_cache("draft").shape == (3, PAGE_TOKENS, LATENT_RECORD_BYTES)
    assert pool.index_cache(6).shape == (3, PAGE_TOKENS * INDEX_RECORD_BYTES)

    buffers = {"draft_page_tables": torch.full((2, 4), -1, dtype=torch.int32)}
    signatures = {
        "prefill128": GraphSignature(
            "prefill", 1, 128, ("token_ids", "page_tables", "draft_page_tables"), speculation_enabled=True
        ),
        "speculative4x5": GraphSignature(
            "speculative", 4, 5, ("page_tables", "draft_page_tables"), speculation_enabled=True
        ),
    }
    contract = prepare_contract(signatures, buffers, pool, draft_lag=1)
    assert contract["cache"]["page_tokens"] == 64
    assert contract["cache"]["page_tables"] == [
        {"buffer": "page_tables", "page_offset": 0},
        {"buffer": "draft_page_tables", "page_offset": 1},
    ]
    spec_graph = next(g for g in contract["graphs"] if g["graph"] == "speculative4x5")
    assert spec_graph["draft_cursor"]["lag_tokens"] == 1


def test_interleaved_rope_and_656b_latent_packing_match_transformers_and_b12x():
    torch.manual_seed(42)
    raw = _synthetic_config_dict()
    cfg = ModelConfig.from_dict(raw)
    hf_cfg = GlmMoeDsaConfig.from_dict(raw)
    rotary = GlmMoeDsaRotaryEmbedding(hf_cfg)
    inv_freq = cfg.rotary_frequencies("cpu")
    torch.testing.assert_close(inv_freq, rotary.inv_freq, rtol=0, atol=0)

    tokens, heads = 7, 16
    positions = torch.tensor([0, 1, 15, 63, 64, 511, 4097], dtype=torch.int64)
    q_rot = torch.randn(1, heads, tokens, 64, dtype=torch.bfloat16)
    k_rot = torch.randn(1, 1, tokens, 64, dtype=torch.bfloat16)
    cos, sin = rotary(q_rot, positions.unsqueeze(0))
    hf_q, hf_k = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)

    our_q = rotary_interleave_reference(q_rot.squeeze(0).transpose(0, 1), positions, inv_freq)
    our_k = rotary_interleave_reference(k_rot.squeeze(0).squeeze(0), positions, inv_freq)
    assert torch.equal(our_q, hf_q.squeeze(0).transpose(0, 1))
    assert torch.equal(our_k, hf_k.squeeze(0).squeeze(0))

    # Verify 656-byte GLM_NSA cache packing against GlmMoeDsaRMSNorm + b12x pack_mla_kv_cache_reference.
    kv_input = torch.randn(tokens, 576, dtype=torch.bfloat16)
    norm = GlmMoeDsaRMSNorm(512, eps=1e-5)
    norm.weight.data = (torch.randn(512, dtype=torch.bfloat16) * 0.2 + 1.0)
    expected_nope = norm(kv_input[:, :512])
    expected_rope = rotary_interleave_reference(kv_input[:, 512:576], positions, inv_freq)
    b12x_packed = pack_mla_kv_cache_reference(expected_nope, expected_rope).squeeze(1)
    our_packed = pack_glm_nsa_latent_reference(kv_input, norm.weight.data, positions, inv_freq, eps=1e-5)
    assert our_packed.shape == (tokens, 656)
    assert torch.equal(our_packed, b12x_packed)

    # Verify indexer key LayerNorm(128) + interleaved RoPE on [0:64].
    raw_wk = torch.randn(tokens, 128, dtype=torch.bfloat16)
    ln = torch.nn.LayerNorm(128, eps=1e-6, dtype=torch.float32)
    ln_out = ln(raw_wk.float()).to(torch.bfloat16)
    expected_k = torch.cat(
        (rotary_interleave_reference(ln_out[:, :64], positions, inv_freq), ln_out[:, 64:]), dim=-1
    )
    actual_k = index_key_norm_rope_reference(
        raw_wk, ln.weight.data.bfloat16(), ln.bias.data.bfloat16(), positions, inv_freq
    )
    torch.testing.assert_close(actual_k, expected_k, rtol=1e-2, atol=2e-2)


def test_slot_mapping_and_mtp_shared_index_append():
    page_table = torch.tensor([[5, 9, -1], [2, -1, -1]], dtype=torch.int32)
    positions = torch.tensor([63, 64, -1], dtype=torch.int64)
    token_tables = page_table[torch.tensor([0, 0, 1])]
    slots = compute_token_slots(positions, token_tables)
    assert slots.tolist() == [5 * 64 + 63, 9 * 64 + 0, -1]

    logical = torch.tensor([[0, 63, 64, -1], [10, 65, -1, -1]], dtype=torch.int32)
    phys = logical_to_physical_selection(logical, page_table)
    assert phys.tolist() == [[5 * 64 + 0, 5 * 64 + 63, 9 * 64 + 0, -1], [2 * 64 + 10, -1, -1, -1]]

    base_phys = torch.full((2, 2048), -1, dtype=torch.int32)
    base_phys[0, :3] = torch.tensor([320, 321, 322], dtype=torch.int32)
    base_phys[1, :2048] = torch.arange(2048, dtype=torch.int32)
    base_lens = torch.tensor([3, 2048], dtype=torch.int32)
    new_slots = torch.tensor([576, 9999], dtype=torch.int64)
    active = torch.tensor([True, True])
    upd_phys, upd_lens = append_slot_to_shared_selection(base_phys, base_lens, new_slots, active)
    assert upd_lens.tolist() == [4, 2048]
    assert upd_phys[0, :4].tolist() == [320, 321, 322, 576]
    assert upd_phys[1, 2047].item() == 9999


def test_prepared_decoder_resets_shared_selection_on_full_indexer_layers():
    from hyperflare_recipes.recipes.glm_moe_dsa.decoder import PreparedDecoder

    seen = []

    class _StubLayer:
        def __init__(self, index: int, full_indexer: bool):
            self.index = index
            self.attention = SimpleNamespace(full_indexer=full_indexer)

        def normalize(self, residual, update, normalized):
            return residual if update is None else residual + update

        def __call__(
            self,
            normalized,
            residual,
            *,
            positions,
            token_page_table,
            slots,
            visible,
            num_valid_tokens,
            shared_selection,
        ):
            seen.append((self.index, self.attention.full_indexer, shared_selection))
            if self.attention.full_indexer:
                assert shared_selection is None
                out_selection = (f"phys-{self.index}", f"len-{self.index}")
            else:
                assert shared_selection is not None
                out_selection = shared_selection
            return normalized, None, out_selection

    decoder = object.__new__(PreparedDecoder)
    decoder.has_draft = False
    decoder.embedding = lambda *, token_ids, num_rows: torch.zeros((token_ids.numel(), 8), dtype=torch.bfloat16)
    decoder.layers = (
        _StubLayer(0, True),
        _StubLayer(1, True),
        _StubLayer(2, True),
        _StubLayer(3, False),
        _StubLayer(4, False),
        _StubLayer(6, True),
        _StubLayer(7, False),
    )
    decoder.full_norm = None
    decoder.sampled_norm = lambda residual, indices: residual[indices]
    decoder.head = lambda sampled: sampled

    metadata = SimpleNamespace(
        token_ids=torch.tensor([1, 2], dtype=torch.int64),
        live_counts=torch.tensor([2], dtype=torch.int32),
        positions=torch.tensor([0, 1], dtype=torch.int64),
        token_page_table=torch.tensor([[0], [0]], dtype=torch.int32),
        sample_indices=torch.tensor([1], dtype=torch.int64),
    )
    decoder(metadata)

    assert seen == [
        (0, True, None),
        (1, True, None),
        (2, True, None),
        (3, False, ("phys-2", "len-2")),
        (4, False, ("phys-2", "len-2")),
        (6, True, None),
        (7, False, ("phys-6", "len-6")),
    ]


def test_fp8_index_key_writer_declares_index_cache_mutation():
    schema = torch.ops.flare.glm_dsa_write_index_keys.default._schema
    mutated = [arg.name for arg in schema.arguments if arg.alias_info is not None and arg.alias_info.is_write]
    assert mutated == ["index_cache"]
