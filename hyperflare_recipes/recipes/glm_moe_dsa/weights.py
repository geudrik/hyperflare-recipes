# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 weight loading across ModelOpt + EXL3/NVFP4 and native EXLR8 containers."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import mxfp8_draft_head
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    prepare_exlr8_experts,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.planning import SUPPORTED_ARCHITECTURES, SUPPORTED_CAPABILITIES
from ignition.preparation.checkpoint import IndexedCheckpoint, inspect_indexed_checkpoint
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy, persistent_zeros
from ignition.preparation.quantization import expert_format
from ignition.preparation.rebuild_manifest import weight_container
from ignition.progress import phase

from .config import ModelConfig, is_exlr8_snapshot


def _pack_dense_projection(weight: object, *, convert_bf16_to_mxfp8: bool = True):
    if convert_bf16_to_mxfp8 and isinstance(weight, torch.Tensor) and weight.dtype == torch.bfloat16:
        if weight.ndim == 2 and weight.shape[1] % 32 == 0:
            return quantize_bf16_linear_as_mxfp8(weight)
    return weight


def _expert_scales(sources, prefixes) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w13, w2, a1, a2 = [], [], [], []
    for prefix in prefixes:
        values = {}
        for projection in ("gate_proj", "up_proj", "down_proj"):
            for suffix in ("weight_scale_2", "input_scale"):
                name = f"{prefix}.{projection}.{suffix}"
                value = sources[name]
                if (
                    value.device.type != "cpu"
                    or value.dtype != torch.float32
                    or value.numel() != 1
                    or not bool((torch.isfinite(value) & (value > 0)).all())
                ):
                    raise ValueError(f"{name}: expected a finite positive FP32 scalar")
                values[projection, suffix] = value.item()
        if values["gate_proj", "weight_scale_2"] != values["up_proj", "weight_scale_2"]:
            raise ValueError(f"{prefix}: gate/up weight global scales differ")
        w13.append(values["up_proj", "weight_scale_2"])
        w2.append(values["down_proj", "weight_scale_2"])
        a1.append(max(values["gate_proj", "input_scale"], values["up_proj", "input_scale"]))
        a2.append(values["down_proj", "input_scale"])
    return (
        torch.tensor(w13, dtype=torch.float32),
        torch.tensor(w2, dtype=torch.float32),
        torch.tensor(a1, dtype=torch.float32).reciprocal(),
        torch.tensor(a2, dtype=torch.float32).reciprocal(),
    )


@weight_container((
    "qkv_a_proj",
    "q_a_norm",
    "q_b_proj",
    "kv_a_norm",
    "kv_b_proj",
    "o_proj",
    "index_wq_b",
    "index_k_norm_weight",
    "index_k_norm_bias",
))
@dataclass(frozen=True)
class AttentionWeights:
    qkv_a_proj: object
    q_a_norm: torch.Tensor
    q_b_proj: object
    kv_a_norm: torch.Tensor
    kv_b_proj: object
    o_proj: object
    index_wq_b: object | None = None
    index_k_norm_weight: torch.Tensor | None = None
    index_k_norm_bias: torch.Tensor | None = None


@weight_container((
    "attention",
    "input_norm",
    "post_attention_norm",
    "mlp",
    "router",
    "correction",
    "experts",
))
@dataclass(frozen=True)
class LayerWeights:
    attention: AttentionWeights
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights
    router: torch.Tensor | None = None
    correction: torch.Tensor | None = None
    experts: object | None = None


@weight_container(("layer", "enorm", "hnorm", "eh_proj", "norm", "draft_head"))
@dataclass(frozen=True)
class PredictorWeights:
    layer: LayerWeights
    enorm: torch.Tensor
    hnorm: torch.Tensor
    eh_proj: object
    norm: torch.Tensor
    draft_head: object | None = None


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: TensorParallelShard
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    draft: PredictorWeights | None = None
    scale_scratch: tuple[torch.Tensor, ...] = ()

    @classmethod
    def load(
        cls,
        source: IndexedCheckpoint | str | Path,
        device: torch.device | str,
        *,
        shard: TensorParallelShard,
        progress=None,
        mtp: bool = True,
        exlr8_profile: str | None = None,
        expert_scale_compression: str | None = None,
        core_storage=None,
    ) -> ModelWeights:
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("GLM-5.3 weights require a CUDA device")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        if torch.cuda.get_device_capability(device) not in SUPPORTED_CAPABILITIES:
            raise ValueError(f"GLM-5.3 prepared execution requires {SUPPORTED_ARCHITECTURES}")
        snapshot = source.snapshot if isinstance(source, IndexedCheckpoint) else Path(source).resolve()
        config = ModelConfig.load(snapshot)
        config.validate_shard(shard)
        if mtp and not config.has_mtp:
            raise ValueError("GLM-5.3 MTP requested on a checkpoint with num_nextn_predict_layers == 0")
        before = allocated_tensor_bytes(device)
        loading = nullcontext if core_storage is None else core_storage.transient
        with loading():
            if is_exlr8_snapshot(snapshot):
                if expert_scale_compression is not None:
                    raise ValueError("EXLR8 trellis checkpoints do not use FP4 scale compression")
                result = _load_exlr8_model_weights(
                    snapshot,
                    config,
                    device,
                    shard=shard,
                    progress=progress if shard.rank == 0 else None,
                    mtp=mtp,
                    profile=exlr8_profile,
                )
            else:
                manifest = source if isinstance(source, IndexedCheckpoint) else inspect_indexed_checkpoint(snapshot)
                with GlmDsaWeightLoader(
                    manifest,
                    device,
                    config=config,
                    shard=shard,
                    progress=progress if shard.rank == 0 else None,
                    mtp=mtp,
                    exlr8_profile=exlr8_profile,
                    expert_scale_compression=expert_scale_compression,
                ) as loader:
                    h0, h1 = shard.partition(config.hidden, alignment=128)
                    embedding = loader.load_tensor("model.embed_tokens.weight", extent=(slice(None), slice(h0, h1)))
                    norm = loader.load_tensor("model.norm.weight")
                    head = loader.load_head("lm_head")
                    layers = tuple(loader.load_layer(i) for i in range(config.layers))
                    draft = loader.load_predictor(head) if mtp else None
                    scale_scratch = loader.scale_scratch
                result = (embedding, norm, head, layers, draft, scale_scratch)
        torch.cuda.synchronize(device)
        embedding, norm, head, layers, draft, scale_scratch = result
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=layers,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            draft=draft,
            scale_scratch=scale_scratch,
        )


class GlmDsaWeightLoader(DirectWeightLoader):
    """Load sharded GLM-5.3 weights from an indexed safetensors + EXL3/NVFP4 snapshot."""

    def __init__(
        self,
        manifest: IndexedCheckpoint,
        device: torch.device | str,
        *,
        config: ModelConfig,
        shard: TensorParallelShard,
        progress=None,
        prefixes=None,
        mtp: bool = True,
        exlr8_profile: str | None = None,
        expert_scale_compression: str | None = None,
    ):
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)
        self.config = config
        self.shard = shard
        self.mtp = mtp
        self.exlr8_profile = exlr8_profile
        if expert_scale_compression not in (None, "csf"):
            raise ValueError("GLM-5.3 expert scale compression must be None or 'csf'")
        self.expert_scale_compression = expert_scale_compression
        self.scale_scratch: tuple[torch.Tensor, ...] = ()
        if expert_scale_compression is not None:
            i0, i1 = shard.partition(2048, alignment=128)
            local = i1 - i0
            self.scale_scratch = tuple(
                torch.empty(shape, dtype=torch.float8_e4m3fn, device=self.device)
                for shape in ((256, 2 * local, 6144 // 16), (256, 6144, local // 16))
            )

    def _selected_names(self):
        limit = self.config.layers + (1 if self.mtp else 0)

        def keep(name: str) -> bool:
            if name in ("model.embed_tokens.weight", "model.norm.weight") or name.startswith("lm_head."):
                return True
            parts = name.split(".")
            return len(parts) >= 3 and parts[0] == "model" and parts[1] == "layers" and parts[2].isdigit() and int(parts[2]) < limit

        return {name for name in super()._selected_names() if keep(name)}

    def load_head(self, prefix: str):
        first, last, width = self.config.vocabulary_partition(self.shard)
        if last - first == width:
            return self.load_linear(prefix, rows=(first, last))
        source = self._sources[f"{prefix}.weight"]
        if source.dtype != torch.bfloat16 or source.shape != (self.config.vocabulary, self.config.hidden):
            raise ValueError(f"{prefix}: padded vocabulary partition requires a BF16 [vocab, hidden] head")
        target = persistent_zeros((width, self.config.hidden), dtype=torch.bfloat16, device=self.device)
        if last > first:
            self._copy(target[: last - first], source[first:last])
        self._session.flush()
        return target

    def load_attention(self, layer: int) -> AttentionWeights:
        prefix = f"model.layers.{layer}.self_attn"
        full_indexer = self.config.has_full_indexer(layer)
        q_rows = self.shard.partition(64 * 256, alignment=256)
        kv_rows = self.shard.partition(64 * 448, alignment=448)
        input_names = ("q_a_proj", "kv_a_proj_with_mqa") + (
            ("indexer.wk", "indexer.weights_proj") if full_indexer else ()
        )
        # Note: indexer.weights_proj has 32 output rows; pack_dense_projection converts a full
        # coalesced BF16 matrix (2624 or 2784 rows x 6144 cols) into one MXFP8 GEMM.
        qkv_a = _pack_dense_projection(
            self.load_mixed_linear_group(tuple(f"{prefix}.{name}" for name in input_names))
        )
        q_b = _pack_dense_projection(self.load_linear(f"{prefix}.q_b_proj", rows=q_rows))
        kv_b_fmt = self.linear_format(f"{prefix}.kv_b_proj")
        if kv_b_fmt not in ("bfloat16", "mxfp8"):
            raise ValueError(f"{prefix}.kv_b_proj: MLA absorption requires BF16 or MXFP8 storage, got {kv_b_fmt!r}")
        kv_b = _pack_dense_projection(
            self.load_linear_group((f"{prefix}.kv_b_proj",), row_ranges=(kv_rows,))
        )
        o_proj = _pack_dense_projection(self.load_linear(f"{prefix}.o_proj", columns=q_rows))
        q_a_norm = self.load_tensor(f"{prefix}.q_a_layernorm.weight")
        kv_a_norm = self.load_tensor(f"{prefix}.kv_a_layernorm.weight")
        wq_b = k_norm_w = k_norm_b = None
        if full_indexer:
            wq_b = _pack_dense_projection(self.load_linear(f"{prefix}.indexer.wq_b"))
            k_norm_w = self.load_tensor(f"{prefix}.indexer.k_norm.weight")
            k_norm_b = self.load_tensor(f"{prefix}.indexer.k_norm.bias")
        return AttentionWeights(
            qkv_a_proj=qkv_a,
            q_a_norm=q_a_norm,
            q_b_proj=q_b,
            kv_a_norm=kv_a_norm,
            kv_b_proj=kv_b,
            o_proj=o_proj,
            index_wq_b=wq_b,
            index_k_norm_weight=k_norm_w,
            index_k_norm_bias=k_norm_b,
        )

    def _load_tensor_fp8_as_bf16(self, prefix: str, *, rows=None, columns=None) -> torch.Tensor:
        source = self._sources[f"{prefix}.weight"]
        scale_src = self._sources[f"{prefix}.weight_scale"]
        r0, r1 = (0, source.shape[0]) if rows is None else rows
        c0, c1 = (0, source.shape[1]) if columns is None else columns
        w_fp8 = torch.empty((r1 - r0, c1 - c0), dtype=torch.float8_e4m3fn, device=self.device)
        s_fp32 = torch.empty(scale_src.shape, dtype=torch.float32, device=self.device)
        self._copy(w_fp8, source[r0:r1, c0:c1])
        self._copy(s_fp32, scale_src)
        self._session.flush()
        out = (w_fp8.to(torch.float32) * s_fp32.reshape(())).to(torch.bfloat16)
        del w_fp8, s_fp32
        return out

    def _load_mlp_pair(self, prefix: str, intermediate_size: int) -> MLPWeights:
        extent = self.shard.partition(intermediate_size, alignment=128)
        if self.linear_format(f"{prefix}.gate_proj") == "tensor_fp8":
            gate_bf16 = self._load_tensor_fp8_as_bf16(f"{prefix}.gate_proj", rows=extent)
            up_bf16 = self._load_tensor_fp8_as_bf16(f"{prefix}.up_proj", rows=extent)
            gate_up = _pack_dense_projection(torch.cat((gate_bf16, up_bf16), dim=0))
            del gate_bf16, up_bf16
        else:
            gate_up = _pack_dense_projection(
                self.load_linear_group(
                    (f"{prefix}.gate_proj", f"{prefix}.up_proj"),
                    row_ranges=(extent, extent),
                )
            )
        if self.linear_format(f"{prefix}.down_proj") == "tensor_fp8":
            down_bf16 = self._load_tensor_fp8_as_bf16(f"{prefix}.down_proj", columns=extent)
            down = _pack_dense_projection(down_bf16)
            del down_bf16
        else:
            down = _pack_dense_projection(self.load_linear(f"{prefix}.down_proj", columns=extent))
        return MLPWeights(gate_up, down)

    def load_experts(self, layer: int):
        prefix = f"model.layers.{layer}.mlp.experts"
        extent = self.shard.partition(2048, alignment=128)
        scale_scratch = self.scale_scratch or None
        # Layer 78 (MTP) is in ModelOpt `ignore` in nvidia/geudrik checkpoints and stored as 256 BF16 experts.
        if prefix not in self.quantization and f"{prefix}.0.up_proj" not in self.quantization:
            return self.load_bf16_experts_as_nvfp4(
                prefix,
                num_experts=256,
                hidden_size=6144,
                intermediate_size=2048,
                intermediate_range=extent,
                swiglu_limit=None,
                scale_compression=self.expert_scale_compression,
                scale_scratch=scale_scratch,
            )
        fmt, mode = expert_format(self.quantization, prefix)
        if fmt == "exl3":
            manifest_path = self.quantization[prefix]["manifest"]
            return self.load_exl3_experts(
                layer,
                manifest_path=manifest_path,
                num_experts=256,
                hidden_size=6144,
                intermediate_size=2048,
                intermediate_range=extent,
                activation="silu",
                swiglu_limit=None,
                activation_mode=mode,
            )
        if fmt == "exlr8":
            entry = self.quantization[prefix]
            return self.load_exlr8_experts(
                layer,
                profile=entry.get("profile", self.exlr8_profile),
                num_experts=256,
                hidden_size=6144,
                intermediate_size=2048,
                intermediate_range=extent,
                activation="silu",
                swiglu_limit=None,
                activation_mode=mode,
            )
        prefixes = tuple(f"{prefix}.{i}" for i in range(256))
        if fmt == "mxfp8":
            return self.load_mxfp8_experts(
                prefixes,
                hidden_size=6144,
                intermediate_size=2048,
                intermediate_range=extent,
                swiglu_limit=None,
            )
        if fmt == "nvfp4_csf":
            return self.load_nvfp4_experts(
                prefixes,
                hidden_size=6144,
                intermediate_size=2048,
                intermediate_range=extent,
                scale_vectors=_expert_scales(self._sources, prefixes),
                scale_scratch=scale_scratch,
                swiglu_limit=None,
                activation_mode="a16",
            )
        return self.load_fp4_experts(
            prefixes,
            hidden_size=6144,
            intermediate_size=2048,
            format=fmt,
            activation_mode=mode,
            intermediate_range=extent,
            swiglu_limit=None,
            scale_compression=self.expert_scale_compression,
            scale_scratch=scale_scratch,
            scale_vectors=_expert_scales(self._sources, prefixes) if mode == "a4" else None,
        )

    def load_layer(self, layer: int) -> LayerWeights:
        prefix = f"model.layers.{layer}"
        attention = self.load_attention(layer)
        input_norm = self.load_tensor(f"{prefix}.input_layernorm.weight")
        post_norm = self.load_tensor(f"{prefix}.post_attention_layernorm.weight")
        if not self.config.is_routed(layer):
            mlp = self._load_mlp_pair(f"{prefix}.mlp", 12288)
            return LayerWeights(attention, input_norm, post_norm, mlp)
        mlp = self._load_mlp_pair(f"{prefix}.mlp.shared_experts", 2048)
        router = self.load_tensor(f"{prefix}.mlp.gate.weight")
        correction = self.load_tensor(f"{prefix}.mlp.gate.e_score_correction_bias", dtype=torch.float32)
        experts = self.load_experts(layer)
        return LayerWeights(attention, input_norm, post_norm, mlp, router, correction, experts)

    def load_predictor(self, head: object) -> PredictorWeights:
        layer_idx = self.config.layers
        prefix = f"model.layers.{layer_idx}"
        layer = self.load_layer(layer_idx)
        enorm = self.load_tensor(f"{prefix}.enorm.weight")
        hnorm = self.load_tensor(f"{prefix}.hnorm.weight")
        eh_proj = _pack_dense_projection(self.load_linear(f"{prefix}.eh_proj"))
        norm = self.load_tensor(f"{prefix}.shared_head.norm.weight")
        draft_head = mxfp8_draft_head(head) if isinstance(head, torch.Tensor) and head.shape[0] % 64 == 0 else None
        return PredictorWeights(layer=layer, enorm=enorm, hnorm=hnorm, eh_proj=eh_proj, norm=norm, draft_head=draft_head)


def _load_exlr8_model_weights(
    snapshot: Path,
    config: ModelConfig,
    device: torch.device,
    *,
    shard: TensorParallelShard,
    progress=None,
    mtp: bool = True,
    profile: str | None = None,
):
    from b12x.moe.checkpoints.exlr8 import (
        decode_exlr8_shared_expert,
        load_exlr8_dense_layer,
        load_exlr8_vocab,
        read_exlr8_manifest,
    )
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    def keep(tensor: torch.Tensor) -> torch.Tensor:
        out = persistent_copy(tensor.contiguous())
        record_numeric_tensor(out)
        return out

    manifest = read_exlr8_manifest(snapshot, profile=profile)
    total_layers = config.layers + (1 if mtp else 0)
    with phase(progress, f"Load EXLR8 weights ({manifest.name})"):
        vocab = load_exlr8_vocab(snapshot, dtype=torch.bfloat16, device=device)
        h0, h1 = shard.partition(config.hidden, alignment=128)
        embedding = keep(vocab["model.embed_tokens.weight"][:, h0:h1])
        norm = keep(vocab["model.norm.weight"])
        v0, v1, v_width = config.vocabulary_partition(shard)
        head_full = vocab["lm_head.weight"][v0:v1]
        if v1 - v0 == v_width:
            head = keep(head_full)
        else:
            head = persistent_zeros((v_width, config.hidden), dtype=torch.bfloat16, device=device)
            if v1 > v0:
                head[: v1 - v0].copy_(head_full)
            record_numeric_tensor(head)
        del vocab, head_full

        q_rows = shard.partition(64 * 256, alignment=256)
        kv_rows = shard.partition(64 * 448, alignment=448)
        dense_inter = shard.partition(12288, alignment=128)
        moe_inter = shard.partition(2048, alignment=128)

        def build_layer(layer_idx: int) -> tuple[LayerWeights, dict[str, torch.Tensor]]:
            prefix = f"model.layers.{layer_idx}"
            tensors = load_exlr8_dense_layer(
                snapshot, layer_idx, manifest=manifest, dtype=torch.bfloat16, device=device
            )
            full_indexer = config.has_full_indexer(layer_idx)
            attn_prefix = f"{prefix}.self_attn"
            qkv_parts = [
                tensors[f"{attn_prefix}.q_a_proj.weight"],
                tensors[f"{attn_prefix}.kv_a_proj_with_mqa.weight"],
            ]
            if full_indexer:
                qkv_parts.extend((
                    tensors[f"{attn_prefix}.indexer.wk.weight"],
                    tensors[f"{attn_prefix}.indexer.weights_proj.weight"],
                ))
            qkv_a = _pack_dense_projection(torch.cat(qkv_parts, dim=0))
            q_b = _pack_dense_projection(tensors[f"{attn_prefix}.q_b_proj.weight"][q_rows[0] : q_rows[1]])
            kv_b = _pack_dense_projection(tensors[f"{attn_prefix}.kv_b_proj.weight"][kv_rows[0] : kv_rows[1]])
            o_proj = _pack_dense_projection(
                tensors[f"{attn_prefix}.o_proj.weight"][:, q_rows[0] : q_rows[1]].contiguous()
            )
            q_a_norm = keep(tensors[f"{attn_prefix}.q_a_layernorm.weight"])
            kv_a_norm = keep(tensors[f"{attn_prefix}.kv_a_layernorm.weight"])
            wq_b = k_norm_w = k_norm_b = None
            if full_indexer:
                wq_b = _pack_dense_projection(tensors[f"{attn_prefix}.indexer.wq_b.weight"])
                k_norm_w = keep(tensors[f"{attn_prefix}.indexer.k_norm.weight"])
                k_norm_b = keep(tensors[f"{attn_prefix}.indexer.k_norm.bias"])
            attention = AttentionWeights(
                qkv_a_proj=qkv_a,
                q_a_norm=q_a_norm,
                q_b_proj=q_b,
                kv_a_norm=kv_a_norm,
                kv_b_proj=kv_b,
                o_proj=o_proj,
                index_wq_b=wq_b,
                index_k_norm_weight=k_norm_w,
                index_k_norm_bias=k_norm_b,
            )
            input_norm = keep(tensors[f"{prefix}.input_layernorm.weight"])
            post_norm = keep(tensors[f"{prefix}.post_attention_layernorm.weight"])
            if not config.is_routed(layer_idx):
                gate = tensors[f"{prefix}.mlp.gate_proj.weight"][dense_inter[0] : dense_inter[1]]
                up = tensors[f"{prefix}.mlp.up_proj.weight"][dense_inter[0] : dense_inter[1]]
                down = tensors[f"{prefix}.mlp.down_proj.weight"][:, dense_inter[0] : dense_inter[1]].contiguous()
                mlp = MLPWeights(_pack_dense_projection(torch.cat((gate, up), dim=0)), _pack_dense_projection(down))
                return LayerWeights(attention, input_norm, post_norm, mlp), tensors

            shared_tensors = decode_exlr8_shared_expert(
                snapshot, manifest, layer_idx, dtype=torch.bfloat16, device=device
            )
            sg = shared_tensors["gate_proj.weight"][moe_inter[0] : moe_inter[1]]
            su = shared_tensors["up_proj.weight"][moe_inter[0] : moe_inter[1]]
            sd = shared_tensors["down_proj.weight"][:, moe_inter[0] : moe_inter[1]].contiguous()
            mlp = MLPWeights(_pack_dense_projection(torch.cat((sg, su), dim=0)), _pack_dense_projection(sd))
            del shared_tensors
            router = keep(tensors[f"{prefix}.mlp.gate.weight"])
            correction = keep(tensors[f"{prefix}.mlp.gate.e_score_correction_bias"].to(torch.float32))
            experts = prepare_exlr8_experts(
                snapshot,
                layer_idx,
                manifest=manifest,
                device=device,
                num_experts=256,
                hidden_size=6144,
                intermediate_size=2048,
                intermediate_range=moe_inter,
                activation="silu",
                swiglu_limit=None,
            )
            return LayerWeights(attention, input_norm, post_norm, mlp, router, correction, experts), tensors

        layers = []
        for idx in range(config.layers):
            lw, tensors = build_layer(idx)
            del tensors
            layers.append(lw)

        draft = None
        if mtp:
            mtp_idx = config.layers
            mtp_prefix = f"model.layers.{mtp_idx}"
            mtp_layer, mtp_tensors = build_layer(mtp_idx)
            enorm = keep(mtp_tensors[f"{mtp_prefix}.enorm.weight"])
            hnorm = keep(mtp_tensors[f"{mtp_prefix}.hnorm.weight"])
            eh_proj = _pack_dense_projection(mtp_tensors[f"{mtp_prefix}.eh_proj.weight"])
            shared_norm = keep(mtp_tensors[f"{mtp_prefix}.shared_head.norm.weight"])
            del mtp_tensors
            draft_head = mxfp8_draft_head(head) if isinstance(head, torch.Tensor) and head.shape[0] % 64 == 0 else None
            draft = PredictorWeights(
                layer=mtp_layer,
                enorm=enorm,
                hnorm=hnorm,
                eh_proj=eh_proj,
                norm=shared_norm,
                draft_head=draft_head,
            )

    return embedding, norm, head, tuple(layers), draft, ()
