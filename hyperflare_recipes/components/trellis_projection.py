"""Prepared SM120 dense EXL3 Trellis projections with split-K decode and W4A8 prefill."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from b12x import gemm
from b12x._lib.compile_plan import attach_programs
from b12x._lib.quant import lut_e4m3 as lut_e4m3_mod
from b12x.gemm import blockscaled, trellis_linear
from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight
from b12x.preparation import Plan, PreparedCall, plan_from_handle, require_prepared
from b12x.quantization import mxfp8

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena, prime_owners, scratch_storage
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

_W4A8_PREFILL_MIN_ROWS = 256
_PERSISTENT_UNIT_SCALES: dict[tuple[int, int, int], torch.Tensor] = {}
_PREP_W4A8_WEIGHT_EXAMPLES: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_PREP_W4A8_ACT_EXAMPLES: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_PREP_SHARED_C_TMP: dict[int, torch.Tensor] = {}
_PREP_W4A16_BUFFERS: dict[tuple[int, int], torch.Tensor] = {}
_PREP_RELEASE_REGISTERED: set[int] = set()


def _register_prep_release(workspace) -> None:
    if not isinstance(workspace, ScratchArena):
        return
    arena_id = id(workspace)
    if arena_id in _PREP_RELEASE_REGISTERED:
        return
    _PREP_RELEASE_REGISTERED.add(arena_id)

    def _release() -> None:
        _PREP_W4A8_WEIGHT_EXAMPLES.clear()
        _PREP_W4A8_ACT_EXAMPLES.clear()
        _PREP_SHARED_C_TMP.clear()
        _PREP_W4A16_BUFFERS.clear()
        _PREP_RELEASE_REGISTERED.discard(arena_id)

    workspace.register_preparation_release(_release)


def _shared_c_tmp(device: torch.device, min_elems: int) -> torch.Tensor:
    ordinal = torch.cuda.current_device() if device.index is None else device.index
    cur = _PREP_SHARED_C_TMP.get(ordinal)
    if cur is None or cur.numel() < min_elems:
        cur = torch.empty((min_elems,), dtype=torch.float32, device=torch.device("cuda", ordinal))
        _PREP_SHARED_C_TMP[ordinal] = cur
    return cur


def _shared_w4a8_examples(device: torch.device, rows: int, k: int, n: int):
    ordinal = torch.cuda.current_device() if device.index is None else device.index
    resolved = torch.device("cuda", ordinal)
    val_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(rows, k)
    w_val_shape, w_row_shape, _ = mxfp8.dense_rows_storage_shapes(n, k)

    w_key = (ordinal, int(n), int(k))
    w_pair = _PREP_W4A8_WEIGHT_EXAMPLES.get(w_key)
    if w_pair is None:
        w_pair = (
            torch.zeros(w_val_shape, dtype=torch.float8_e4m3fn, device=resolved),
            torch.full(w_row_shape, 127, dtype=torch.uint8, device=resolved),
        )
        _PREP_W4A8_WEIGHT_EXAMPLES[w_key] = w_pair

    a_key = (ordinal, int(rows), int(k), int(n))
    a_quad = _PREP_W4A8_ACT_EXAMPLES.get(a_key)
    if a_quad is None:
        a_quad = (
            torch.zeros(val_shape, dtype=torch.float8_e4m3fn, device=resolved),
            torch.zeros(row_shape, dtype=torch.uint8, device=resolved),
            torch.full(mma_shape, 127, dtype=torch.uint8, device=resolved),
            torch.zeros((rows, n), dtype=torch.bfloat16, device=resolved),
        )
        _PREP_W4A8_ACT_EXAMPLES[a_key] = a_quad
    return (*a_quad, *w_pair)


def _shared_w4a16_buffer(device: torch.device, nbytes: int) -> torch.Tensor:
    ordinal = torch.cuda.current_device() if device.index is None else device.index
    key = (ordinal, int(nbytes))
    buf = _PREP_W4A16_BUFFERS.get(key)
    if buf is None:
        buf = torch.empty((nbytes,), dtype=torch.uint8, device=torch.device("cuda", ordinal))
        _PREP_W4A16_BUFFERS[key] = buf
    return buf


def _ensure_persistent_trellis_luts(device: torch.device, codebook: str, *, need_direct: bool) -> torch.Tensor | None:
    """Place global LUT tables in persistent CoreStorage so transient cleanup never unmaps them."""
    ordinal = torch.cuda.current_device() if device.index is None else device.index
    resolved = torch.device("cuda", ordinal)
    if codebook == "lut_e4m3":
        key = ("cuda", ordinal)
        resident = lut_e4m3_mod._LUT_E4M3_VALUE_TABLE_DEVICE.get(key)
        if resident is None:
            resident = persistent_copy(lut_e4m3_mod.lut_e4m3_value_table_cpu().to(device=resolved))
            lut_e4m3_mod._LUT_E4M3_VALUE_TABLE_DEVICE[key] = resident
        record_numeric_tensor(resident)
        if need_direct:
            direct = persistent_copy(lut_e4m3_mod.lut_e4m3_direct_table_cpu().to(device=resolved))
            record_numeric_tensor(direct)
            return direct
    return None


def _persistent_unit_scale_mma(device: torch.device, rows: int, columns: int) -> torch.Tensor:
    ordinal = torch.cuda.current_device() if device.index is None else device.index
    key = (ordinal, int(rows), int(columns))
    scale_mma = _PERSISTENT_UNIT_SCALES.get(key)
    if scale_mma is None:
        _, _, mma_shape = mxfp8.dense_rows_storage_shapes(rows, columns)
        raw = torch.full(mma_shape, 127, dtype=torch.uint8, device=torch.device("cuda", ordinal))
        scale_mma = persistent_copy(raw)
        _PERSISTENT_UNIT_SCALES[key] = scale_mma
    record_numeric_tensor(scale_mma)
    return scale_mma


def _align256(nbytes: int) -> int:
    return (int(nbytes) + 255) & ~255


def _slice_tensor(workspace: torch.Tensor, offset: int, shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, int]:
    numel = 1
    for dim in shape:
        numel *= int(dim)
    nbytes = numel * dtype.itemsize
    view = workspace[offset : offset + nbytes].view(dtype).reshape(shape)
    return view, offset + _align256(nbytes)


@torch.library.custom_op("flare::trellis_w4a16_projection_out", mutates_args=("output", "workspace"))
def _trellis_w4a16_out(
    source: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    handle: int,
    c_tmp_elements: int,
) -> None:
    del trellis, suh, svh
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.trellis_linear", source.device)
    m = int(source.shape[0])
    k = int(state.query.in_features)
    n = int(state.query.out_features)
    compute_dtype = torch.float16 if state.query.compute_dtype == "float16" else torch.bfloat16

    offset = 0
    c_tmp, offset = _slice_tensor(workspace, offset, (int(c_tmp_elements),), torch.float32)
    gemm_output, offset = _slice_tensor(workspace, offset, (m, n), compute_dtype)
    rotated_f16, offset = _slice_tensor(workspace, offset, (m, k), torch.float16)
    input_f16 = output_f16 = rotated_compute = gemm_output_f16 = None
    if source.dtype != torch.float16:
        input_f16, offset = _slice_tensor(workspace, offset, (m, k), torch.float16)
    if compute_dtype != torch.float16:
        rotated_compute, offset = _slice_tensor(workspace, offset, (m, k), torch.bfloat16)
        gemm_output_f16, offset = _slice_tensor(workspace, offset, (m, n), torch.float16)
    if output.dtype != torch.float16:
        output_f16, offset = _slice_tensor(workspace, offset, (m, n), torch.float16)

    state.launch.c_tmp[: int(c_tmp_elements)].copy_(c_tmp[:1].expand(1)) if False else None
    from b12x.moe._shared.kernels.w4a16.kernel.types import _W4A16GemmLaunch
    from b12x.moe._shared.kernels.w4a16.kernel.execution import run_trellis256_dense

    run_trellis256_dense(
        source,
        state.weight,
        launch=_W4A16GemmLaunch(kernel=state.launch.kernel, c_tmp=c_tmp),
        execution_lut=state.execution_lut,
        grid_cap=state.grid_cap,
        output=output,
        gemm_output=gemm_output,
        input_f16=input_f16,
        rotated_f16=rotated_f16,
        rotated_compute=rotated_compute,
        gemm_output_f16=gemm_output_f16,
        output_f16=output_f16,
        hadamard_128=state.hadamard_128,
    )


@_trellis_w4a16_out.register_fake
def _fake_trellis_w4a16_out(source, trellis, suh, svh, output, workspace, handle, c_tmp_elements):
    pass


@dataclass(frozen=True)
class _W4A8AuxState:
    had_in: object
    had_out: object
    decode_e4m3: object
    direct_lut: torch.Tensor


_W4A8_STATES: dict[int, _W4A8AuxState] = {}


@torch.library.custom_op("flare::trellis_w4a8_projection_out", mutates_args=("output", "staging", "gemm_ws"))
def _trellis_w4a8_out(
    source: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    unit_scale_mma: torch.Tensor,
    output: torch.Tensor,
    staging: torch.Tensor,
    gemm_ws: torch.Tensor,
    quant_handle: int,
    gemm_handle: int,
    aux_id: int,
    bits: int,
) -> None:
    from b12x.gemm.trellis_linear._hadamard import (
        run_trellis_decode_e4m3,
        run_trellis_hadamard_128,
    )

    quant_plan = plan_from_handle(quant_handle)
    gemm_plan = plan_from_handle(gemm_handle)
    aux = _W4A8_STATES[int(aux_id)]
    had_in, had_out, decode_e4m3, direct_lut = (
        aux.had_in,
        aux.had_out,
        aux.decode_e4m3,
        aux.direct_lut,
    )

    m, k = (int(v) for v in source.shape)
    n = int(output.shape[1])
    val_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(m, k)

    offset = 0
    rotated, offset = _slice_tensor(staging, offset, (m, k), torch.bfloat16)
    a_values, offset = _slice_tensor(staging, offset, val_shape, torch.float8_e4m3fn)
    a_scale_rows, offset = _slice_tensor(staging, offset, row_shape, torch.uint8)
    a_scale_mma_raw, offset = _slice_tensor(staging, offset, mma_shape, torch.uint8)
    b_values, offset = _slice_tensor(staging, offset, (n, k), torch.float8_e4m3fn)
    gemm_out, offset = _slice_tensor(staging, offset, (m, n), torch.bfloat16)

    run_trellis_hadamard_128(source, rotated, suh, None, 1.0, launcher=had_in)
    mxfp8.quantize_dense_rows(
        rotated, a_values, a_scale_rows, a_scale_mma_raw, plan=quant_plan
    )
    run_trellis_decode_e4m3(
        trellis,
        b_values,
        bits=int(bits),
        direct_lut=direct_lut,
        launcher=decode_e4m3,
    )
    gemm.mxfp8_mm_bases(
        a_values,
        a_scale_mma_raw,
        b_values,
        unit_scale_mma,
        gemm_out,
        gemm_ws,
        plan=gemm_plan,
    )
    run_trellis_hadamard_128(gemm_out, output, None, svh, 1.0, launcher=had_out)


@_trellis_w4a8_out.register_fake
def _fake_trellis_w4a8_out(
    source, trellis, suh, svh, unit_scale_mma, output, staging, gemm_ws,
    quant_handle, gemm_handle, aux_id, bits,
):
    pass


class TrellisProjection:
    """Prepared dense EXL3 Trellis projection supporting split-K decode and W4A8 prefill."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: PreparedTrellis256DenseWeight,
        output: torch.Tensor,
        *,
        session,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> None:
        if bias is not None:
            raise ValueError(f"{name}: bias is not supported for EXL3 Trellis projections")
        if (
            source.ndim != 2
            or output.ndim != 2
            or source.dtype not in (torch.bfloat16, torch.float16)
            or output.dtype != source.dtype
            or source.device != output.device
            or not source.is_contiguous()
            or not output.is_contiguous()
            or source.shape != (output.shape[0], weight.in_features)
            or output.shape[1] != weight.out_features
        ):
            raise ValueError(f"{name}: TrellisProjection requires contiguous matching 2D matrices")

        self.weight = weight
        self.output = output
        self.bias = None
        self.workspace = workspace
        self.preparation_arena = workspace if isinstance(workspace, ScratchArena) else None
        self.output_layout = None
        self.workspace_nbytes = None

        for tensor in (weight.trellis, weight.suh, weight.svh, weight.scale, weight.global_scale, weight.workspace):
            if tensor is not None:
                record_numeric_tensor(tensor)

        rows, k = (int(v) for v in source.shape)
        n = int(weight.out_features)
        self.use_w4a8 = (
            rows >= _W4A8_PREFILL_MIN_ROWS
            and source.dtype == torch.bfloat16
            and weight.trellis_codebook == "lut_e4m3"
            and weight.trellis_pair_kind is None
            and weight.trellis_bits in (2, 3, 4)
        )
        direct_lut = _ensure_persistent_trellis_luts(
            source.device, weight.trellis_codebook, need_direct=self.use_w4a8
        )
        _register_prep_release(workspace)

        if self.use_w4a8:
            from b12x.gemm.trellis_linear._hadamard import (
                compile_trellis_decode_e4m3,
                compile_trellis_hadamard_128,
            )

            with torch.cuda.device(source.device):
                had_in = compile_trellis_hadamard_128(
                    in_dtype=torch.bfloat16,
                    out_dtype=torch.bfloat16,
                    has_left_scale=True,
                    has_right_scale=False,
                )
                had_out = compile_trellis_hadamard_128(
                    in_dtype=torch.bfloat16,
                    out_dtype=torch.bfloat16,
                    has_left_scale=False,
                    has_right_scale=True,
                )
                decode_e4m3 = compile_trellis_decode_e4m3(bits=weight.trellis_bits)
            assert direct_lut is not None
            self._aux_owner = attach_programs(
                _W4A8AuxState(
                    had_in=had_in,
                    had_out=had_out,
                    decode_e4m3=decode_e4m3,
                    direct_lut=direct_lut,
                ),
                had_in,
                had_out,
                decode_e4m3,
            )
            self._aux_id = id(self._aux_owner)
            _W4A8_STATES[self._aux_id] = self._aux_owner
            self.unit_scale_mma = _persistent_unit_scale_mma(source.device, n, k)

            val_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(rows, k)
            _, _, w_mma_shape = mxfp8.dense_rows_storage_shapes(n, k)
            ex_a_val, ex_a_row, ex_a_mma, ex_gemm_out, ex_b_val, ex_b_row = _shared_w4a8_examples(
                source.device, rows, k, n
            )
            encoded = mxfp8.dense_rows_from_bases(ex_a_val, ex_a_row, ex_a_mma)
            w_encoded = mxfp8.dense_rows_from_bases(
                ex_b_val, ex_b_row, self.unit_scale_mma.view(w_mma_shape)
            )

            self.quantizer_plan = mxfp8.plan(
                mxfp8.query_from_call(
                    source, encoded.values, encoded.scale_rows, encoded.scale_mma
                )
            )
            raw_source = encoded.values.view(rows, k, 1), encoded.scale_mma
            raw_weight = w_encoded.values.view(n, k, 1), w_encoded.scale_mma
            raw_output = ex_gemm_out.view(rows, n, 1)
            gquery = blockscaled.query_from_call(
                raw_source,
                raw_weight,
                out=raw_output,
                ab_dtype="float8_e4m3fn",
                sf_dtype="float8_e8m0fnu",
                sf_vec_size=32,
                allow_bf16_atomic_reduction=False,
            )
            if isinstance(workspace, ScratchArena) or workspace is None:
                gquery = replace(gquery, workspace_form="provided", workspace_nbytes=None)
            self.plan = blockscaled.plan(gquery)

            self._base_w4a8_nbytes = (
                _align256(rows * k * 2)
                + _align256(ex_a_val.numel())
                + _align256(ex_a_row.numel())
                + _align256(ex_a_mma.numel())
                + _align256(n * k)
                + _align256(rows * n * 2)
            )
            self._gemm_ws_nbytes = 0

            def candidate_ws():
                return workspace.tensor if isinstance(workspace, ScratchArena) else workspace

            def prepare_quant(state):
                return PreparedCall(
                    run=lambda: state.run(
                        source, encoded.values, encoded.scale_rows, encoded.scale_mma
                    ),
                    owners=(self._aux_owner, encoded),
                )

            def prepare_gemm(state):
                storage = candidate_ws()
                return PreparedCall(
                    run=lambda: state.run(
                        *raw_source,
                        *raw_weight,
                        None,
                        raw_output,
                        storage.view(torch.float32),
                        torch.bfloat16,
                        None,
                    ),
                    owners=prime_owners(workspace, storage, self._aux_owner, encoded, w_encoded),
                )

            def benchmark_gemm(state):
                def make_inputs():
                    bases = (
                        torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=source.device),
                        torch.empty(row_shape, dtype=torch.uint8, device=source.device),
                        torch.empty(mma_shape, dtype=torch.uint8, device=source.device),
                    )
                    trial = mxfp8.dense_rows_from_bases(*bases)
                    seeds = (
                        torch.ones_like(trial.values),
                        torch.full_like(trial.scale_rows.view(torch.uint8), 127),
                        torch.full_like(trial.scale_mma.view(torch.uint8), 127),
                    )
                    return trial, torch.empty_like(ex_gemm_out), seeds

                trial, t_out, seeds = benchmark_resource(
                    session, ("trellis_w4a8", rows, k, n), make_inputs
                )
                lhs = trial.values.view(rows, k, 1), trial.scale_mma
                out_v = t_out.view(rows, n, 1)
                storage = candidate_ws()

                def produce():
                    trial.values.copy_(seeds[0])
                    trial.scale_rows.view(torch.uint8).copy_(seeds[1])
                    trial.scale_mma.view(torch.uint8).copy_(seeds[2])

                return PreparedCall(
                    run=lambda: state.run(
                        *lhs,
                        *raw_weight,
                        None,
                        out_v,
                        storage.view(torch.float32),
                        torch.bfloat16,
                        None,
                    ),
                    produce=produce,
                    output=t_out,
                    owners=(trial, t_out, seeds, self._aux_owner, w_encoded, *prime_owners(workspace, storage)),
                )

            declare(
                session,
                (
                    self.quantizer_plan.request(name=name + ".activation", prepare_call=prepare_quant),
                    self.plan.request(name=name, prepare_call=prepare_gemm, benchmark_call=benchmark_gemm),
                ),
            )

            def finalize_w4a8():
                self._gemm_ws_nbytes = int(self.plan.memory_requirements().scratch_nbytes)
                self.workspace_nbytes = self._base_w4a8_nbytes
                if self.output is not None:
                    self._w4a8_staging = torch.empty(
                        self._base_w4a8_nbytes, dtype=torch.uint8, device=source.device
                    )
                    self.workspace = scratch_storage(
                        workspace, nbytes=self._gemm_ws_nbytes, device=source.device
                    )
                else:
                    self._w4a8_staging = None

            register_finalizer(session, finalize_w4a8, workspace=workspace)
            return

        compute_dtype = weight.params_dtype
        need_in_f16 = source.dtype != torch.float16
        need_rot_compute = compute_dtype != torch.float16
        need_gemm_f16 = compute_dtype != torch.float16
        need_out_f16 = output.dtype != torch.float16
        query = trellis_linear.query_from_weight(
            weight,
            max_rows=rows,
            input_dtype=source.dtype,
            output_mode="provided",
            c_tmp_mode="provided",
            gemm_output_provided=True,
            input_f16_provided=need_in_f16,
            rotated_f16_provided=True,
            rotated_compute_provided=need_rot_compute,
            gemm_output_f16_provided=need_gemm_f16,
            output_f16_provided=need_out_f16,
        )
        sms = torch.cuda.get_device_properties(source.device).multi_processor_count
        max_c_tmp_elems = max(n * ((rows + 63) // 64) * 64, sms * 8 * 64 * 256)
        dummy_c_tmp = _shared_c_tmp(source.device, max_c_tmp_elems)
        self.plan: Plan = trellis_linear.plan(query, weight=weight, c_tmp=dummy_c_tmp)
        self._c_tmp_elements = 0

        def _make_trial_buffers(c_tmp_elems: int):
            total = (
                _align256(c_tmp_elems * 4)
                + _align256(rows * n * compute_dtype.itemsize)
                + _align256(rows * k * 2)
                + (_align256(rows * k * 2) if need_in_f16 else 0)
                + (_align256(rows * k * 2) if need_rot_compute else 0)
                + (_align256(rows * n * 2) if need_gemm_f16 else 0)
                + (_align256(rows * n * 2) if need_out_f16 else 0)
            )
            buf = (
                scratch_storage(workspace, nbytes=total, device=source.device)
                if isinstance(workspace, ScratchArena) and workspace.tensor is not None and workspace.tensor.numel() >= total
                else _shared_w4a16_buffer(source.device, total)
            )
            off = 0
            c_tmp_v, off = _slice_tensor(buf, off, (c_tmp_elems,), torch.float32)
            gemm_v, off = _slice_tensor(buf, off, (rows, n), compute_dtype)
            rot_v, off = _slice_tensor(buf, off, (rows, k), torch.float16)
            in_f16_v = rot_c_v = gemm_f16_v = out_f16_v = None
            if need_in_f16:
                in_f16_v, off = _slice_tensor(buf, off, (rows, k), torch.float16)
            if need_rot_compute:
                rot_c_v, off = _slice_tensor(buf, off, (rows, k), torch.bfloat16)
                gemm_f16_v, off = _slice_tensor(buf, off, (rows, n), torch.float16)
            if need_out_f16:
                out_f16_v, off = _slice_tensor(buf, off, (rows, n), torch.float16)
            return buf, dict(
                gemm_output=gemm_v,
                input_f16=in_f16_v,
                rotated_f16=rot_v,
                rotated_compute=rot_c_v,
                gemm_output_f16=gemm_f16_v,
                output_f16=out_f16_v,
            )

        def prepare_w4a16(state):
            c_elems = max(int(state.launch.c_tmp.numel()), 16)
            buf, kw = _make_trial_buffers(c_elems)
            return PreparedCall(
                run=lambda: state.run(source, output=output, **kw),
                owners=(buf, weight),
            )

        def benchmark_w4a16(state):
            c_elems = max(int(state.launch.c_tmp.numel()), 16)
            buf, kw = _make_trial_buffers(c_elems)
            t_in, t_out = benchmark_resource(
                session,
                ("trellis_w4a16", rows, k, n, source.dtype),
                lambda: (
                    torch.randn_like(source).mul_(0.05),
                    torch.empty_like(output),
                ),
            )
            return PreparedCall(
                run=lambda: state.run(t_in, output=t_out, **kw),
                produce=lambda: None,
                output=t_out,
                owners=(buf, t_in, t_out, weight),
            )

        declare(
            session,
            (self.plan.request(name=name, prepare_call=prepare_w4a16, benchmark_call=benchmark_w4a16),),
        )

        def finalize_w4a16():
            req = self.plan.memory_requirements()
            specs = req.scratch
            c_tmp_bytes = next(
                (s.nbytes for s in specs if s.name == "trellis_linear.c_tmp"),
                max_c_tmp_elems * 4,
            )
            self._c_tmp_elements = max(int(c_tmp_bytes) // 4, 16)
            total = (
                _align256(self._c_tmp_elements * 4)
                + _align256(rows * n * compute_dtype.itemsize)
                + _align256(rows * k * 2)
                + (_align256(rows * k * 2) if need_in_f16 else 0)
                + (_align256(rows * k * 2) if need_rot_compute else 0)
                + (_align256(rows * n * 2) if need_gemm_f16 else 0)
                + (_align256(rows * n * 2) if need_out_f16 else 0)
            )
            self.workspace_nbytes = total
            if self.output is not None:
                if workspace is not None and total <= int(req.scratch_nbytes):
                    self.workspace = scratch_storage(workspace, nbytes=total, device=source.device)
                else:
                    self.workspace = torch.empty(total, dtype=torch.uint8, device=source.device)

        register_finalizer(session, finalize_w4a16, workspace=workspace)

    def functional(self, *, session):
        del session
        if self.output is not None:
            self.output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.output = None
            self.workspace = None
            self._w4a8_staging = None
            self.preparation_arena = None
        return self

    def __call__(self, source: torch.Tensor, *, encoded_bases=None) -> torch.Tensor:
        del encoded_bases
        output, workspace = self.output, self.workspace
        if self.use_w4a8:
            if output is None:
                if self.workspace_nbytes is None:
                    raise RuntimeError("functional TrellisProjection requires preparation before execution")
                shape, stride, dtype = self.output_layout
                output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                staging = torch.empty(self._base_w4a8_nbytes, dtype=torch.uint8, device=source.device)
                gemm_ws = torch.empty(self._gemm_ws_nbytes, dtype=torch.uint8, device=source.device)
            else:
                staging = self._w4a8_staging
                gemm_ws = workspace
            _trellis_w4a8_out(
                source,
                self.weight.trellis,
                self.weight.suh,
                self.weight.svh,
                self.unit_scale_mma,
                output,
                staging,
                gemm_ws,
                self.quantizer_plan.handle,
                self.plan.handle,
                self._aux_id,
                int(self.weight.trellis_bits),
            )
            return output
        if output is None:
            if self.workspace_nbytes is None:
                raise RuntimeError("functional TrellisProjection requires preparation before execution")
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
        _trellis_w4a16_out(
            source,
            self.weight.trellis,
            self.weight.suh,
            self.weight.svh,
            output,
            workspace,
            self.plan.handle,
            int(self._c_tmp_elements),
        )
        return output
