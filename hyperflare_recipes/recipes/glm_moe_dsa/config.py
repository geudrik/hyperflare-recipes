# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 (GlmMoeDsaForCausalLM) geometry, indexer sharing schedule, and container validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

PAGE_TOKENS = 64
LATENT_RECORD_BYTES = 656
INDEX_RECORD_BYTES = 132


def is_exlr8_snapshot(snapshot: str | Path) -> bool:
    manifests = Path(snapshot) / "manifests"
    return manifests.is_dir() and any(manifests.glob("exlr8-manifest-*.json"))


@dataclass(frozen=True)
class ModelConfig:
    raw: dict
    quantization: dict
    container: str
    full_indexer_layers: tuple[int, ...]

    @classmethod
    def load(cls, snapshot: str | Path) -> ModelConfig:
        root = Path(snapshot)
        container = "exlr8" if is_exlr8_snapshot(root) else "indexed"
        return cls.from_dict(json.loads((root / "config.json").read_text()), container=container)

    @classmethod
    def from_dict(cls, config: dict, *, container: str = "indexed") -> ModelConfig:
        if container not in ("indexed", "exlr8"):
            raise ValueError(f"unsupported GLM-5.3 container kind {container!r}")
        if (
            not isinstance(config, dict)
            or config.get("model_type") != "glm_moe_dsa"
            or config.get("architectures") != ["GlmMoeDsaForCausalLM"]
        ):
            raise ValueError("GLM-5.3 DSA preparation requires GlmMoeDsaForCausalLM (model_type='glm_moe_dsa')")
        expected = {
            "vocab_size": 154880,
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 78,
            "first_k_dense_replace": 3,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "scoring_func": "sigmoid",
            "norm_topk_prob": True,
            "routed_scaling_factor": 2.5,
            "hidden_act": "silu",
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "q_lora_rank": 2048,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "qk_head_dim": 256,
            "v_head_dim": 256,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "rope_interleave": True,
            "indexer_rope_interleave": True,
            "attention_bias": False,
            "tie_word_embeddings": False,
        }
        for key, value in expected.items():
            actual = config.get(key)
            if actual != value or (type(value) in (bool, int) and type(actual) is not type(value)):
                raise ValueError(f"GLM-5.3 {key} requires {value!r}, got {actual!r}")
        if config.get("mlp_bias", False) is not False:
            raise ValueError("GLM-5.3 requires unbiased MLP projections")
        nextn = config.get("num_nextn_predict_layers", 0)
        if type(nextn) is not int or nextn not in (0, 1):
            raise ValueError(f"GLM-5.3 num_nextn_predict_layers must be 0 or 1, got {nextn!r}")
        rope = config.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default" or float(rope.get("rope_theta", 0)) != 8_000_000.0:
            raise ValueError(f"unsupported GLM-5.3 rope_parameters: {rope!r}")
        layers = config["num_hidden_layers"]
        layer_types = config.get("layer_types")
        if layer_types is not None and (
            not isinstance(layer_types, list)
            or len(layer_types) != layers
            or any(kind not in ("deepseek_sparse_attention", "indexed_attention") for kind in layer_types)
        ):
            raise ValueError("GLM-5.3 layer_types must all be deepseek_sparse_attention")
        mlp_types = config.get("mlp_layer_types")
        expected_mlp = ["dense"] * 3 + ["sparse"] * (layers - 3)
        if mlp_types is not None and mlp_types != expected_mlp:
            raise ValueError("GLM-5.3 mlp_layer_types must have 3 leading dense layers followed by 75 sparse layers")
        indexer_types = config.get("indexer_types")
        if (
            not isinstance(indexer_types, list)
            or len(indexer_types) != layers
            or any(kind not in ("full", "shared") for kind in indexer_types)
            or indexer_types[0] != "full"
        ):
            raise ValueError("GLM-5.3 indexer_types must declare 78 'full'/'shared' entries starting with 'full'")
        full_indexer_layers = tuple(i for i, kind in enumerate(indexer_types) if kind == "full")
        quantization = config.get("quantization_config") or {}
        if container == "indexed" and quantization:
            if quantization.get("quant_method") not in ("modelopt", "modelopt_mixed"):
                raise ValueError(f"unsupported GLM-5.3 quantization_method: {quantization.get('quant_method')!r}")
        return cls(
            raw=dict(config),
            quantization=dict(quantization),
            container=container,
            full_indexer_layers=full_indexer_layers,
        )

    @property
    def layers(self) -> int:
        return int(self.raw["num_hidden_layers"])

    @property
    def hidden(self) -> int:
        return int(self.raw["hidden_size"])

    @property
    def vocabulary(self) -> int:
        return int(self.raw["vocab_size"])

    @property
    def rms_norm_eps(self) -> float:
        return float(self.raw["rms_norm_eps"])

    @property
    def rope_theta(self) -> float:
        return float(self.raw["rope_parameters"]["rope_theta"])

    @property
    def has_mtp(self) -> bool:
        return int(self.raw.get("num_nextn_predict_layers", 0)) == 1

    @property
    def index_share_for_mtp_iteration(self) -> bool:
        return bool(self.raw.get("index_share_for_mtp_iteration", True))

    @property
    def eos_token_ids(self) -> list[int]:
        eos = self.raw["eos_token_id"]
        return [eos] if type(eos) is int else list(eos)

    def has_full_indexer(self, layer: int) -> bool:
        if layer == self.layers:
            return True
        return self.raw["indexer_types"][layer] == "full"

    def is_routed(self, layer: int) -> bool:
        if layer == self.layers:
            return True
        return layer >= int(self.raw["first_k_dense_replace"])

    def rotary_frequencies(self, device: torch.device | str) -> torch.Tensor:
        import torch

        dim = int(self.raw["qk_rope_head_dim"])
        exponents = torch.arange(0, dim, 2, dtype=torch.float32, device=device) / float(dim)
        return 1.0 / (self.rope_theta ** exponents)

    def validate_shard(self, shard) -> None:
        shard.partition(int(self.raw["num_attention_heads"]))
        shard.partition(self.hidden, alignment=128)
        shard.partition(int(self.raw["intermediate_size"]), alignment=128)
        # Keep local MoE intermediate width 128-aligned so non-cooperative 2-phase W4A8
        # full-rotation trellis kernels remain eligible across TP1, TP2, TP4, and TP8.
        shard.partition(int(self.raw["moe_intermediate_size"]), alignment=128)

    def vocabulary_partition(self, shard) -> tuple[int, int, int]:
        width = (self.vocabulary + shard.world_size * 64 - 1) // (shard.world_size * 64) * 64
        first = shard.rank * width
        last = min((shard.rank + 1) * width, self.vocabulary)
        return first, last, width
