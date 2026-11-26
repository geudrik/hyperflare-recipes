# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 integration tests for DirectWeightLoader EXL3 fusion and TrellisProjection."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.trellis_projection import TrellisProjection
from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.preparation import provenance
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() in ((12, 0), (12, 1))


def _write_synthetic_exl3_ckpt(ckpt: Path, *, shared_suh: bool = True) -> None:
    torch.manual_seed(99)
    h, inter, bits = 256, 256, 3
    pfx = "model.language_model.layers.0.mlp"
    suh_gate = torch.ones((h,), dtype=torch.float16)
    suh_up = suh_gate.clone() if shared_suh else -suh_gate.clone()
    tensors = {
        f"{pfx}.gate_proj.trellis": torch.randint(-32768, 32767, (h // 16, inter // 16, 16 * bits), dtype=torch.int16),
        f"{pfx}.gate_proj.suh": suh_gate,
        f"{pfx}.gate_proj.svh": torch.full((inter,), 0.05, dtype=torch.float16),
        f"{pfx}.up_proj.trellis": torch.randint(-32768, 32767, (h // 16, inter // 16, 16 * bits), dtype=torch.int16),
        f"{pfx}.up_proj.suh": suh_up,
        f"{pfx}.up_proj.svh": torch.full((inter,), 0.05, dtype=torch.float16),
        f"{pfx}.down_proj.trellis": torch.randint(-32768, 32767, (inter // 16, h // 16, 16 * bits), dtype=torch.int16),
        f"{pfx}.down_proj.suh": torch.ones((inter,), dtype=torch.float16),
        f"{pfx}.down_proj.svh": torch.full((h,), 0.05, dtype=torch.float16),
    }
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(ckpt / shard), metadata={"format": "pt"})
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": total_size},
        "weight_map": {k: shard for k in sorted(tensors)},
    }, indent=2))
    decl = {"quant_algo": "EXL3", "codebook": "lut_e4m3", "bits": bits, "group_size": 128}
    (ckpt / "config.json").write_text(json.dumps({
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                f"{pfx}.gate_proj": decl,
                f"{pfx}.up_proj": decl,
                f"{pfx}.down_proj": decl,
            },
        }
    }, indent=2))


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
def test_exl3_loader_fuses_matching_suh_and_rejects_mismatched_suh(tmp_path: Path) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    pfx = "model.language_model.layers.0.mlp"

    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    _write_synthetic_exl3_ckpt(ok_dir, shared_suh=True)
    manifest = inspect_indexed_checkpoint(ok_dir)
    with DirectWeightLoader(manifest, device) as loader:
        assert loader._exl3_calibration(f"{pfx}.gate_proj") == loader._exl3_calibration(f"{pfx}.up_proj")
        fused = loader.load_linear_group((f"{pfx}.gate_proj", f"{pfx}.up_proj"))
    assert (fused.out_features, fused.in_features) == (512, 256)
    prov = provenance.lookup(fused.trellis)
    assert prov is not None and prov["packing"] == "exl3" and len(prov["sources"]) == 2
    gc.collect()

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    _write_synthetic_exl3_ckpt(bad_dir, shared_suh=False)
    bad_manifest = inspect_indexed_checkpoint(bad_dir)
    with DirectWeightLoader(bad_manifest, device) as loader:
        assert loader._exl3_calibration(f"{pfx}.gate_proj") != loader._exl3_calibration(f"{pfx}.up_proj")
        with pytest.raises(ValueError, match="input Hadamard scales"):
            loader.load_linear_group((f"{pfx}.gate_proj", f"{pfx}.up_proj"))


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
@pytest.mark.parametrize("rows", [4, 256])
def test_trellis_projection_decode_and_prefill_paths_match_each_other(tmp_path: Path, rows: int) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    pfx = "model.language_model.layers.0.mlp"
    _write_synthetic_exl3_ckpt(tmp_path, shared_suh=True)
    manifest = inspect_indexed_checkpoint(tmp_path)
    with DirectWeightLoader(manifest, device) as loader:
        fused = loader.load_linear_group((f"{pfx}.gate_proj", f"{pfx}.up_proj"))

    x = torch.randn((rows, 256), dtype=torch.bfloat16, device=device) * 0.2
    y = torch.empty((rows, 512), dtype=torch.bfloat16, device=device)
    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device,
        autotune_effort="default",
        compile_workers=1,
        checkpoint=f"tp_r{rows}",
        workload_schema="test",
        numerical_policy="default",
    ) as session:
        session.register_scratch(arena)
        proj = prepare_projection(x, fused, y, session=session, name=f"gu_r{rows}", workspace=arena).functional(session=session)
        assert isinstance(proj, TrellisProjection)
        assert proj.use_w4a8 is (rows >= 256)
        session.tune()
        arena.release_preparation()
        eager = proj(x).clone()
        compiled = torch.compile(lambda inp: proj(inp), fullgraph=True)(x).clone()
        assert torch.allclose(eager, compiled, atol=2e-2, rtol=2e-2)
