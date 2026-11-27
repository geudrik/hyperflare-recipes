# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 Sparse MLA (656-byte GLM_NSA records) + cross-layer FP8 DSA indexer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from b12x.attention import sparse_mla
from b12x.attention.dsa_indexer._glm_pool_kernels import _write_pool

from hyperflare_recipes.components.fp8_indexer import PreparedFP8Indexer
from hyperflare_recipes.components.linear import (
    BatchedQuantizedProjection,
    BatchedUnquantizedProjection,
    prepare_projection,
)
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.sparse_mla import PreparedSparseMLA
from ignition.preparation.tuning import register_finalizer

from .config import LATENT_RECORD_BYTES, PAGE_TOKENS, ModelConfig
from .weights import AttentionWeights

INDEX_SELECT_ROWS = 2048
INDEX_TOPK = 2048
INDEX_EPS = 1e-6


def rotary_interleave_reference(
    values: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
) -> torch.Tensor:
    """Exact PyTorch reference matching `modeling_glm_moe_dsa.apply_rotary_pos_emb_interleave`."""
    pos = positions.clamp_min(0).to(torch.float32)
    freqs = pos[:, None] * inv_freq.to(device=values.device, dtype=torch.float32)[None, :]
    cos = freqs.cos().to(values.dtype)
    sin = freqs.sin().to(values.dtype)
    while cos.ndim < values.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    x1 = values[..., 0::2]
    x2 = values[..., 1::2]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def pack_glm_nsa_latent_reference(
    kv_input: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Reference `[rows, 656]` uint8 GLM_NSA cache packer (RMSNorm + 4x128 E4M3 + interleaved RoPE)."""
    kv_lora = kv_input[:, :512].to(torch.float32)
    var = kv_lora.square().mean(dim=-1, keepdim=True)
    normed = (kv_lora * torch.rsqrt(var + eps)).to(kv_input.dtype) * kv_norm_weight
    k_rot = rotary_interleave_reference(kv_input[:, 512:576], positions, inv_freq)

    quant_parts = []
    scale_parts = []
    for start in range(0, 512, 128):
        block = normed[:, start : start + 128].to(torch.float32)
        scale = block.abs().amax(dim=1) / 448.0
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = (block / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        quant_parts.append(q.view(torch.uint8))
        scale_parts.append(scale.view(torch.uint8).reshape(block.shape[0], 4))
    rope_bytes = k_rot.contiguous().view(torch.uint8).reshape(kv_input.shape[0], 128)
    return torch.cat((*quant_parts, *scale_parts, rope_bytes), dim=1).contiguous()


def index_key_norm_rope_reference(
    raw_wk: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    eps: float = INDEX_EPS,
) -> torch.Tensor:
    """Reference LayerNorm(128, eps=1e-6) + interleaved RoPE on `[0:64]`."""
    normed = F.layer_norm(raw_wk.float(), (128,), weight.float(), bias.float(), eps).to(raw_wk.dtype)
    rot = rotary_interleave_reference(normed[:, :64], positions, inv_freq)
    return torch.cat((rot, normed[:, 64:128]), dim=-1)


@triton.jit
def _norm_rope_and_write_glm_nsa_kernel(
    KVInput,
    NormWeight,
    Positions,
    InvFreq,
    Slots,
    LatentCache,
    in_stride,
    cache_page_stride,
    cache_slot_stride,
    eps,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row).to(tl.int64)
    if slot < 0:
        return
    page = slot // PAGE_SIZE
    page_off = slot % PAGE_SIZE
    dst = LatentCache + page * cache_page_stride + page_off * cache_slot_stride

    # 1. RMSNorm(512) with BF16 round before affine gain (matches GlmMoeDsaRMSNorm).
    d512 = tl.arange(0, 512)
    kv = tl.load(KVInput + row * in_stride + d512).to(tl.float32)
    var = tl.sum(kv * kv, axis=0) * (1.0 / 512.0)
    rstd = tl.rsqrt(var + eps)
    w = tl.load(NormWeight + d512)
    normed = ((kv * rstd).to(tl.bfloat16) * w).to(tl.float32)

    # 2. 4 groups of 128 -> E4M3 [0:512] + 4xFP32 scales [512:528].
    grouped = tl.reshape(normed, (4, 128))
    amax = tl.max(tl.abs(grouped), axis=1)
    scale = amax * (1.0 / 448.0)
    scale = tl.where(scale > 0.0, scale, 1.0)
    q = tl.minimum(tl.maximum(grouped / scale[:, None], -448.0), 448.0).to(tl.float8e4nv)
    q_flat = tl.reshape(q, (512,))
    tl.store(dst.to(tl.pointer_type(tl.float8e4nv)) + d512, q_flat)
    g4 = tl.arange(0, 4)
    tl.store((dst + 512).to(tl.pointer_type(tl.float32)) + g4, scale)

    # 3. Interleaved RoPE on k_pe [512:576] -> BF16 [528:656].
    pos = tl.maximum(tl.load(Positions + row), 0).to(tl.float32)
    pair = tl.arange(0, 32)
    freq = pos * tl.load(InvFreq + pair).to(tl.float32)
    cos = tl.cos(freq).to(tl.bfloat16).to(tl.float32)
    sin = tl.sin(freq).to(tl.bfloat16).to(tl.float32)
    k1 = tl.load(KVInput + row * in_stride + 512 + 2 * pair).to(tl.float32)
    k2 = tl.load(KVInput + row * in_stride + 512 + 2 * pair + 1).to(tl.float32)
    r_lo = (k1 * cos - k2 * sin).to(tl.bfloat16)
    r_hi = (k2 * cos + k1 * sin).to(tl.bfloat16)
    rope_ptr = (dst + 528).to(tl.pointer_type(tl.bfloat16))
    tl.store(rope_ptr + pair, r_lo)
    tl.store(rope_ptr + 32 + pair, r_hi)


def norm_rope_and_write_glm_nsa_cache(
    kv_input: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    slots: torch.Tensor,
    latent_cache: torch.Tensor,
    *,
    eps: float,
) -> None:
    torch.library.wrap_triton(_norm_rope_and_write_glm_nsa_kernel)[(kv_input.shape[0],)](
        kv_input,
        kv_norm_weight,
        positions,
        inv_freq,
        slots,
        latent_cache,
        kv_input.stride(0),
        latent_cache.stride(0),
        latent_cache.stride(1),
        float(eps),
        PAGE_SIZE=PAGE_TOKENS,
        num_warps=4,
    )


@triton.jit
def _rope_query_into_absorbed_kernel(
    Query,
    Positions,
    InvFreq,
    Absorbed,
    q_row_stride,
    q_head_stride,
    a_row_stride,
    a_head_stride,
    ROPE_SRC_OFFSET: tl.constexpr,
    ROPE_DST_OFFSET: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    pos = tl.maximum(tl.load(Positions + row), 0).to(tl.float32)
    pair = tl.arange(0, 32)
    freq = pos * tl.load(InvFreq + pair).to(tl.float32)
    cos = tl.cos(freq).to(tl.bfloat16).to(tl.float32)
    sin = tl.sin(freq).to(tl.bfloat16).to(tl.float32)
    src = Query + row * q_row_stride + head * q_head_stride + ROPE_SRC_OFFSET
    q1 = tl.load(src + 2 * pair).to(tl.float32)
    q2 = tl.load(src + 2 * pair + 1).to(tl.float32)
    dst = Absorbed + row * a_row_stride + head * a_head_stride + ROPE_DST_OFFSET
    tl.store(dst + pair, (q1 * cos - q2 * sin).to(tl.bfloat16))
    tl.store(dst + 32 + pair, (q2 * cos + q1 * sin).to(tl.bfloat16))


def rope_query_into_absorbed(
    query: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    absorbed: torch.Tensor,
) -> None:
    torch.library.wrap_triton(_rope_query_into_absorbed_kernel)[(query.shape[0], query.shape[1])](
        query,
        positions,
        inv_freq,
        absorbed,
        query.stride(0),
        query.stride(1),
        absorbed.stride(0),
        absorbed.stride(1),
        ROPE_SRC_OFFSET=192,
        ROPE_DST_OFFSET=512,
        num_warps=1,
    )


@triton.jit
def _rope_index_queries_kernel(Query, Positions, InvFreq, q_row_stride, q_head_stride):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    pos = tl.maximum(tl.load(Positions + row), 0).to(tl.float32)
    pair = tl.arange(0, 32)
    freq = pos * tl.load(InvFreq + pair).to(tl.float32)
    cos = tl.cos(freq).to(tl.bfloat16).to(tl.float32)
    sin = tl.sin(freq).to(tl.bfloat16).to(tl.float32)
    base = Query + row * q_row_stride + head * q_head_stride
    q1 = tl.load(base + 2 * pair).to(tl.float32)
    q2 = tl.load(base + 2 * pair + 1).to(tl.float32)
    tl.store(base + pair, (q1 * cos - q2 * sin).to(tl.bfloat16))
    tl.store(base + 32 + pair, (q2 * cos + q1 * sin).to(tl.bfloat16))


def rope_index_queries(query: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> None:
    torch.library.wrap_triton(_rope_index_queries_kernel)[(query.shape[0], query.shape[1])](
        query,
        positions,
        inv_freq,
        query.stride(0),
        query.stride(1),
        num_warps=1,
    )


@triton.jit
def _norm_rope_and_write_fp8_index_keys_kernel(
    RawKeys,
    Weight,
    Bias,
    Positions,
    InvFreq,
    Slots,
    CacheFP8,
    CacheFP32,
    raw_stride,
    cache_stride,
    eps,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row)
    dim = tl.arange(0, 128)
    key = tl.load(RawKeys + row * raw_stride + dim).to(tl.float32)
    mean = tl.sum(key, axis=0) * (1.0 / 128.0)
    centered = key - mean
    variance = tl.sum(centered * centered, axis=0) * (1.0 / 128.0)
    w = tl.load(Weight + dim).to(tl.float32)
    b = tl.load(Bias + dim).to(tl.float32)
    normed = (centered * tl.rsqrt(variance + eps) * w + b).to(tl.bfloat16).to(tl.float32)

    # Apply interleaved RoPE on dims [0:64] while keeping [64:128] unrotated.
    pos = tl.maximum(tl.load(Positions + row), 0).to(tl.float32)
    half_idx = dim % 32
    freq = pos * tl.load(InvFreq + half_idx).to(tl.float32)
    cos = tl.cos(freq).to(tl.bfloat16).to(tl.float32)
    sin = tl.sin(freq).to(tl.bfloat16).to(tl.float32)
    even = tl.gather(normed, 2 * half_idx, axis=0)
    odd = tl.gather(normed, 2 * half_idx + 1, axis=0)
    rot = tl.where(dim < 32, even * cos - odd * sin, odd * cos + even * sin).to(tl.bfloat16)
    final_key = tl.where(dim < 64, rot, normed.to(tl.bfloat16))

    _write_pool(
        CacheFP8,
        CacheFP32,
        slot,
        final_key,
        dim,
        dim < 128,
        slot >= 0,
        cache_stride,
        64,
        128,
        448.0,
        HADAMARD=True,
        POWER_OF_TWO_SCALE=True,
    )


@torch.library.custom_op("flare::glm_dsa_write_index_keys", mutates_args=("index_cache",))
def _norm_rope_and_write_fp8_index_keys_op(
    raw_keys: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    slots: torch.Tensor,
    index_cache: torch.Tensor,
    eps: float,
) -> None:
    _norm_rope_and_write_fp8_index_keys_kernel[(raw_keys.shape[0],)](
        raw_keys,
        weight,
        bias,
        positions,
        inv_freq,
        slots,
        index_cache.view(torch.float8_e4m3fn),
        index_cache.view(torch.float32),
        raw_keys.stride(0),
        index_cache.stride(0),
        float(eps),
        num_warps=4,
    )


@_norm_rope_and_write_fp8_index_keys_op.register_fake
def _fake_norm_rope_and_write_fp8_index_keys_op(
    raw_keys: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    slots: torch.Tensor,
    index_cache: torch.Tensor,
    eps: float,
) -> None:
    pass


def norm_rope_and_write_fp8_index_keys(
    raw_keys: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    slots: torch.Tensor,
    index_cache: torch.Tensor,
    *,
    eps: float = INDEX_EPS,
) -> None:
    _norm_rope_and_write_fp8_index_keys_op(
        raw_keys,
        weight,
        bias,
        positions,
        inv_freq,
        slots,
        index_cache,
        float(eps),
    )


def compute_token_slots(positions: torch.Tensor, token_page_table: torch.Tensor) -> torch.Tensor:
    blocks = token_page_table.shape[1]
    safe_pos = positions.clamp_min(0)
    block_col = (safe_pos // PAGE_TOKENS).clamp_max(blocks - 1)
    pages = token_page_table.gather(1, block_col[:, None]).squeeze(1).to(torch.int64)
    valid = (positions >= 0) & (pages >= 0)
    return torch.where(valid, pages * PAGE_TOKENS + (safe_pos % PAGE_TOKENS), -1)


def logical_to_physical_selection(
    logical: torch.Tensor, token_page_table: torch.Tensor
) -> torch.Tensor:
    blocks = token_page_table.shape[1]
    safe = logical.clamp_min(0).to(torch.int64)
    pages = token_page_table.gather(1, (safe // PAGE_TOKENS).clamp_max(blocks - 1))
    valid = (logical >= 0) & (pages >= 0)
    return torch.where(valid, pages * PAGE_TOKENS + (safe % PAGE_TOKENS).to(torch.int32), -1)


def append_slot_to_shared_selection(
    physical: torch.Tensor,
    selected_lengths: torch.Tensor,
    new_slots: torch.Tensor,
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append one newly written MTP token slot per row (`index_share_for_mtp_iteration`)."""
    updated_physical = physical.clone()
    insert_col = selected_lengths.clamp(0, INDEX_TOPK - 1).to(torch.int64)
    slot_i32 = new_slots.to(torch.int32)
    current = updated_physical.gather(1, insert_col[:, None]).squeeze(1)
    updated_val = torch.where(active & (new_slots >= 0), slot_i32, current)
    updated_physical.scatter_(1, insert_col[:, None], updated_val[:, None])
    updated_lengths = torch.where(
        active & (new_slots >= 0),
        (selected_lengths + 1).clamp_max(INDEX_TOPK),
        selected_lengths,
    )
    return updated_physical, updated_lengths


@dataclass(frozen=True)
class AttentionScratch:
    projected_full: torch.Tensor
    projected_shared: torch.Tensor
    query_low: torch.Tensor
    query: torch.Tensor
    absorbed_query: torch.Tensor
    attended: torch.Tensor
    expanded: torch.Tensor
    output: torch.Tensor
    index_query: torch.Tensor
    index_weights: torch.Tensor
    logical_selected: torch.Tensor
    physical_selected: torch.Tensor
    visible: torch.Tensor
    selected_lengths: torch.Tensor
    active_width: torch.Tensor

    @classmethod
    def allocate(cls, config: ModelConfig, shard, tokens: int, device, *, buffers=None) -> AttentionScratch:
        heads = int(config.raw["num_attention_heads"]) // shard.world_size

        def zeros(shape, dtype=torch.bfloat16):
            return (
                torch.zeros(shape, dtype=dtype, device=device)
                if buffers is None
                else buffers.zeros(shape, dtype)
            )

        projected_full = zeros((tokens, 2784))
        return cls(
            projected_full=projected_full,
            projected_shared=projected_full[:, :2624].contiguous() if buffers is None else zeros((tokens, 2624)),
            query_low=zeros((tokens, 2048)),
            query=zeros((tokens, heads, 256)),
            absorbed_query=zeros((tokens, heads, 576)),
            attended=zeros((tokens, heads, 512)),
            expanded=zeros((tokens, heads, 256)),
            output=zeros((tokens, config.hidden)),
            index_query=zeros((tokens, 32, 128)),
            index_weights=zeros((tokens, 32)),
            logical_selected=zeros((tokens, INDEX_TOPK), torch.int32).fill_(-1),
            physical_selected=zeros((tokens, INDEX_TOPK), torch.int32).fill_(-1),
            visible=zeros((tokens,), torch.int32),
            selected_lengths=zeros((tokens,), torch.int32),
            active_width=zeros((1,), torch.int32),
        )

    def rows(self, tokens: int) -> AttentionScratch:
        return AttentionScratch(
            projected_full=self.projected_full[:tokens],
            projected_shared=self.projected_shared[:tokens],
            query_low=self.query_low[:tokens],
            query=self.query[:tokens],
            absorbed_query=self.absorbed_query[:tokens],
            attended=self.attended[:tokens],
            expanded=self.expanded[:tokens],
            output=self.output[:tokens],
            index_query=self.index_query[:tokens],
            index_weights=self.index_weights[:tokens],
            logical_selected=self.logical_selected[:tokens],
            physical_selected=self.physical_selected[:tokens],
            visible=self.visible[:tokens],
            selected_lengths=self.selected_lengths[:tokens],
            active_width=self.active_width,
        )


class PreparedGlmDsaMLA:
    """One rank's Sparse MLA + optional full FP8 DSA indexer for GLM-5.3."""

    def __init__(
        self,
        layer: int | str,
        weights: AttentionWeights,
        config: ModelConfig,
        shard,
        source: torch.Tensor,
        scratch: AttentionScratch,
        metadata,
        pool,
        inv_freq: torch.Tensor,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        cache_only: bool = False,
        buffers=None,
    ):
        self.layer = layer
        self.config = config
        self.inv_freq = inv_freq
        self.eps = config.rms_norm_eps
        self.mode = mode
        self.cache_only = cache_only
        self.full_indexer = True if isinstance(layer, str) else config.has_full_indexer(layer)
        self.heads = int(config.raw["num_attention_heads"]) // shard.world_size
        rows = source.shape[0]

        self.latent_cache = pool.latent_cache(layer)
        self.index_cache = pool.index_cache(layer) if self.full_indexer else None
        self.kv_a_norm = weights.kv_a_norm
        self.index_k_norm_weight = weights.index_k_norm_weight
        self.index_k_norm_bias = weights.index_k_norm_bias

        projected_target = scratch.projected_full if self.full_indexer else scratch.projected_shared
        self.qkv_a_proj = prepare_projection(
            source,
            weights.qkv_a_proj,
            projected_target,
            session=session,
            name=f"{name}.qkv_a_proj",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

        if cache_only:
            self.q_a_norm = self.q_b_proj = self.query_absorption = None
            self.value_expansion = self.o_proj = self.attention = None
            self.index_wq_b = None
            self.selectors = ()
            return

        self.q_a_norm = PreparedRMSNorm(
            projected_target[:, :2048],
            weights.q_a_norm,
            scratch.query_low,
            eps=self.eps,
            session=session,
            name=f"{name}.q_a_norm",
            zero_centered=False,
        ).functional()
        self.q_b_proj = prepare_projection(
            scratch.query_low,
            weights.q_b_proj,
            scratch.query.view(rows, -1),
            session=session,
            name=f"{name}.q_b_proj",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

        if isinstance(weights.kv_b_proj, torch.Tensor):
            values = weights.kv_b_proj.view(self.heads, 448, 512)
            absorb_w = values[:, :192, :].contiguous()
            expand_w = values[:, 192:, :].contiguous()
            batched_cls = BatchedUnquantizedProjection
        else:
            packed = weights.kv_b_proj.weight
            values = packed.values.view(self.heads, 448, 512)
            scales = packed.scale_rows.view(self.heads, 448, 16)
            absorb_w = (values[:, :192, :], scales[:, :192, :])
            expand_w = (values[:, 192:, :], scales[:, 192:, :])
            batched_cls = BatchedQuantizedProjection

        self.query_absorption = batched_cls(
            scratch.query[:, :, :192].transpose(0, 1),
            absorb_w,
            scratch.absorbed_query[:, :, :512].transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb_query",
        ).functional(session=session)
        self.value_expansion = batched_cls(
            scratch.attended.transpose(0, 1),
            expand_w,
            scratch.expanded.transpose(0, 1),
            major="k",
            session=session,
            name=f"{name}.expand_value",
        ).functional(session=session)
        self.o_proj = prepare_projection(
            scratch.expanded.view(rows, -1),
            weights.o_proj,
            scratch.output,
            session=session,
            name=f"{name}.o_proj",
            workspace=workspace,
            activation_mode="auto",
        ).functional(session=session)

        self.index_wq_b = None
        self.selectors = ()
        if self.full_indexer:
            self.index_wq_b = prepare_projection(
                scratch.query_low,
                weights.index_wq_b,
                scratch.index_query.view(rows, -1),
                session=session,
                name=f"{name}.index_wq_b",
                workspace=workspace,
                activation_mode="auto",
            ).functional(session=session)
            step = INDEX_SELECT_ROWS if mode == "prefill" else rows
            selectors = []
            for start in range(0, rows, step):
                end = min(start + step, rows)
                selectors.append(
                    PreparedFP8Indexer(
                        scratch.index_query[start:end],
                        scratch.index_weights[start:end],
                        self.index_cache,
                        metadata.token_page_table[start:end],
                        scratch.visible[start:end],
                        scratch.active_width if mode != "prefill" else None,
                        scratch.logical_selected[start:end],
                        mode="prefill" if mode == "prefill" else "decode",
                        session=session,
                        name=f"{name}.indexer" if end - start == rows else f"{name}.indexer{start}",
                        workspace=workspace,
                        buffers=buffers,
                        prefill_records_per_call=131072 if mode == "prefill" else None,
                        topk=INDEX_TOPK,
                        hadamard=True,
                        key_power_of_two=True,
                    ).functional(session=session)
                )
            self.selectors = tuple(selectors)

        caps = sparse_mla.Caps(
            device=source.device,
            num_q_heads=self.heads,
            max_q_rows=rows,
            max_width=INDEX_TOPK,
            softmax_scale=256.0 ** -0.5,
            max_batch=rows,
            max_kv_rows=self.latent_cache.shape[0] * PAGE_TOKENS,
            kv_dtype=torch.uint8,
            head_dim=576,
            v_head_dim=512,
            page_size=PAGE_TOKENS,
            model_type=sparse_mla.ModelType.GLM_NSA,
            cache_record_bytes=LATENT_RECORD_BYTES,
            mode="decode" if mode in ("decode", "verify") and rows <= 64 else "extend",
        )
        self.attention = PreparedSparseMLA(
            scratch.absorbed_query,
            self.latent_cache,
            scratch.physical_selected,
            scratch.visible,
            scratch.selected_lengths,
            scratch.attended,
            caps=caps,
            session=session,
            name=f"{name}.attention",
            workspace=workspace,
        ).functional(session=session)
        register_finalizer(session, self._finalize_layouts)

    def _finalize_layouts(self):
        return None

    def write_caches_only(self, source: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor) -> None:
        projected = self.qkv_a_proj(source)
        norm_rope_and_write_glm_nsa_cache(
            projected[:, 2048:2624],
            self.kv_a_norm,
            positions,
            self.inv_freq,
            slots,
            self.latent_cache,
            eps=self.eps,
        )
        if self.full_indexer:
            norm_rope_and_write_fp8_index_keys(
                projected[:, 2624:2752],
                self.index_k_norm_weight,
                self.index_k_norm_bias,
                positions,
                self.inv_freq,
                slots,
                self.index_cache,
            )

    def __call__(
        self,
        source: torch.Tensor,
        *,
        positions: torch.Tensor,
        token_page_table: torch.Tensor,
        slots: torch.Tensor,
        visible: torch.Tensor,
        shared_selection: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        rows = source.shape[0]
        projected = self.qkv_a_proj(source)
        norm_rope_and_write_glm_nsa_cache(
            projected[:, 2048:2624],
            self.kv_a_norm,
            positions,
            self.inv_freq,
            slots,
            self.latent_cache,
            eps=self.eps,
        )
        if self.full_indexer:
            norm_rope_and_write_fp8_index_keys(
                projected[:, 2624:2752],
                self.index_k_norm_weight,
                self.index_k_norm_bias,
                positions,
                self.inv_freq,
                slots,
                self.index_cache,
            )
        if self.cache_only:
            return None, shared_selection

        q_low = self.q_a_norm(projected[:, :2048])
        query = self.q_b_proj(q_low).view(rows, self.heads, 256)
        absorbed = torch.empty((rows, self.heads, 576), dtype=torch.bfloat16, device=source.device)
        self.query_absorption(query[:, :, :192].transpose(0, 1), output=absorbed[:, :, :512].transpose(0, 1))
        rope_query_into_absorbed(query, positions, self.inv_freq, absorbed)

        if self.full_indexer and shared_selection is None:
            idx_q = self.index_wq_b(q_low).view(rows, 32, 128)
            rope_index_queries(idx_q, positions, self.inv_freq)
            idx_w = projected[:, 2752:2784].contiguous()
            active_width = visible.amax().view(1) if self.mode != "prefill" else None
            step = INDEX_SELECT_ROWS if self.mode == "prefill" else rows
            parts = []
            for selector, start in zip(self.selectors, range(0, rows, step), strict=True):
                end = min(start + step, rows)
                parts.append(
                    selector(
                        idx_q[start:end],
                        idx_w[start:end],
                        token_page_table[start:end],
                        visible[start:end],
                        active_width,
                        cache=self.index_cache,
                    )
                )
            logical = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            physical = logical_to_physical_selection(logical, token_page_table)
            selected_lengths = visible.clamp(0, INDEX_TOPK)
            selection = (physical, selected_lengths)
        else:
            if shared_selection is None:
                raise ValueError("shared GLM-5.3 DSA layer requires selection from a preceding full indexer layer")
            selection = shared_selection

        physical, selected_lengths = selection
        attended = self.attention(absorbed, physical, visible, selected_lengths, cache=self.latent_cache)
        expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1).contiguous()
        output = self.o_proj(expanded.view(rows, -1))
        return output, selection
