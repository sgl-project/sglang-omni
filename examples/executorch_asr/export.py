"""Export a speech recognition model and its DFlash draft to ExecuTorch programs for NVIDIA GPUs."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import re
import shutil
import struct
import time
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401  (sends quantized products to Triton kernels)
import torch
import torch._inductor.config as inductor_config
import torch.nn as nn
import triton.language as tl
from draft import Draft, Exchange, Prefill, Round
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.dp4a_planar_int6_tensor import CudaDp4aPlanarInt6Tensor
from executorch.examples.models.gemma4_31b.cuda_packers import (
    pack_embedding_for_cuda,
    pack_linear_for_cuda,
)
from executorch.exir import (
    EdgeCompileConfig,
    ExecutorchBackendConfig,
    to_edge_transform_and_lower,
)
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.passes import MemoryPlanningPass
from executorch.exir.passes.propagate_device_pass import PropagateDeviceConfig
from executorch.extension.llm.export.quant.convert import to_default
from executorch.extension.llm.export.quant.quantize import quantize_weight
from executorch.extension.llm.export.quant.recipe import QuantConfig
from huggingface_hub import snapshot_download
from modules import MossEncoder, MossShortEncoder, QwenEncoder, load_checkpoint
from torch._inductor import cpp_builder
from torch._inductor.decomposition import conv1d_to_conv2d
from torch._inductor.runtime.triton_heuristics import (
    CachingAutotuner,
    _KernelCompileResult,
)
from torch.export import Dim, ExportedProgram, export
from torchao.quantization import IntxUnpackedToInt8Tensor
from transformers import Qwen2TokenizerFast
from triton import Config
from triton.backends.nvidia.compiler import CUDABackend
from triton.language.semantic import TritonSemantic

# note (XXXXRT): a minute of audio, a dictionary of 500 terms and the transcript.
CACHE_LENGTH = 6144
SPARE_CACHE_LENGTH = 4096
MAX_PREFILL_ROWS = 2048
MAX_WINDOWS = 2
# note (XXXXRT): 18 s, above which leaving out silence made the encoder slower on an H100.
MAX_SHORT_ROWS = 227
# note (XXXXRT): lengths that also get a program of their own, because a CUDA graph needs fixed ones.
FIXED_ROWS = (128, 256)
FIXED_OUTPUT_ROWS = 64
FIXED_FRAMES = (240, 480, 920)
# note (XXXXRT): the shared memory that a kernel has on RTX 20, 30, 40 and 50, less than on an H100.
SHARED_MEMORY_BYTES = {"75": 65536, "86": 101376, "89": 101376, "120": 101376}
# note (XXXXRT): the tensor core instruction of RTX 30, which RTX 20 does in two halves.
WIDE_PRODUCT = re.compile(
    r"mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.f16\.f16\.f32 (?P<result>\{[^}]*\}), "
    r"\{(?P<left_1>[^,]+, [^,]+), (?P<left_2>[^,]+, [^}]+)\}, "
    r"\{(?P<right_1>[^,]+), (?P<right_2>[^}]+)\}, (?P<sum>\{[^}]*\});"
)
HALF_PRODUCT = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
MAX_FLOAT16 = 65504.0

IS_TIMED_HERE: ContextVar[bool] = ContextVar("IS_TIMED_HERE", default=False)


@dataclass(kw_only=True)
class ModelSource:
    checkpoint: str
    checkpoint_revision: str
    draft: str
    draft_revision: str
    int6_products: tuple[str, ...]
    is_embedding_int8: bool


MODELS = {
    "qwen3-asr-0.6b": ModelSource(
        checkpoint="Qwen/Qwen3-ASR-0.6B",
        checkpoint_revision="5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
        draft="wilsonzheng0327/Qwen3-ASR-0.6B-dflash",
        draft_revision="fbf0ce97e3b76d8cd9f3da1791a8872c3d4c3a45",
        int6_products=(),
        is_embedding_int8=True,
    ),
    "qwen3-asr-1.7b": ModelSource(
        checkpoint="Qwen/Qwen3-ASR-1.7B",
        checkpoint_revision="7278e1e70fe206f11671096ffdd38061171dd6e5",
        draft="wilsonzheng0327/Qwen3-ASR-1.7B-dflash",
        draft_revision="d62bd4051e68282e02f93de774036a35f22f1373",
        # note (XXXXRT): with int4 products it sometimes starts with a wrong language or none, and then loses or invents text.
        int6_products=(".self_attn.", ".mlp.", "lm_head"),
        is_embedding_int8=True,
    ),
    "moss-transcribe-diarize": ModelSource(
        checkpoint="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        checkpoint_revision="10304d926740cf5a5cee05a268086e3265197910",
        draft="wilsonzheng0327/MOSS-Transcribe-Diarize-dflash",
        draft_revision="2e3f00b0932112e4f92a4ef67a4cd60ee855056c",
        int6_products=(".self_attn.", "lm_head"),
        is_embedding_int8=False,
    ),
}


def least_error_scales(weight: torch.Tensor) -> torch.Tensor:
    """For each group of 16 weights in a row, the int6 scale of the least squared error out of five."""
    groups = weight.view(weight.shape[0], -1, 16, 1)
    peaks = groups.abs().amax(2).clamp(min=1e-8)
    steps = torch.tensor([31.0, 32.0, 33.0, 35.0, 37.0], device=weight.device)
    scales = (peaks / steps).to(torch.bfloat16).float()
    levels = (groups / scales[:, :, None]).round().clamp(-32, 31)
    errors = (levels * scales[:, :, None] - groups).pow(2).sum(2)
    return scales.gather(-1, errors.argmin(-1, keepdim=True))


def quantize_int6(weight: torch.Tensor) -> CudaDp4aPlanarInt6Tensor:
    # note (XXXXRT): in parts, because the output head would need 10 GB of GPU memory at once.
    scales = torch.cat([least_error_scales(x) for x in weight.float().split(8192)])
    levels = (weight.float().view(*scales.shape[:2], 16) / scales).round()
    scales = scales[..., 0].to(torch.bfloat16)
    return CudaDp4aPlanarInt6Tensor._from_intx_int8(
        IntxUnpackedToInt8Tensor(
            levels.clamp(-32, 31).to(torch.int8).view(weight.shape),
            scales,
            torch.zeros_like(scales, dtype=torch.int8),
            torch.int6,
            (1, 16),
            torch.bfloat16,
            None,
        )
    )


def quantize(
    decoder: nn.Module,
    int6_products: tuple[str, ...] = (),
    is_embedding_int8: bool = True,
) -> None:
    """Quantize the products with one of int6_products in their names to int6 and the others to int4.

    int8 products have no kernel for the eight rows of a draft block.
    """
    int4 = QuantConfig(4, 32, False, "hqq")
    for name, module in decoder.named_modules():
        is_int6 = any(part in name for part in int6_products)
        if isinstance(module, nn.Linear) and is_int6:
            packed = quantize_int6(module.weight.cuda()).to("cpu")
            module.weight = nn.Parameter(packed, requires_grad=False)
        elif isinstance(module, nn.Linear):
            weight = to_default(name, quantize_weight(module.weight.cuda(), int4))
            pack_linear_for_cuda(module, {"weight": weight.to("cpu")})
        elif isinstance(module, nn.Embedding) and is_embedding_int8:
            int8 = QuantConfig(8, module.embedding_dim, True, "min_max")
            weight = to_default(name, quantize_weight(module.weight.cuda(), int8))
            pack_embedding_for_cuda(module, {"weight": weight.to("cpu")})


def patch_long_prefill() -> None:
    """Drop a kernel choice that only caches of 16384 rows and more use, but whose comparison limits every exported prefill to 511 rows."""
    attention = importlib.import_module("executorch.backends.cuda.triton.kernels.sdpa")
    assert CACHE_LENGTH < attention._TMA_PREFILL_LKV_THRESHOLD
    attention._tma_prefill_config = lambda head_dim, query_len: None


def target_architecture(architecture: str) -> None:
    """Time kernels on this GPU, but package them for another architecture."""
    os.environ["ET_CUDA_TARGET_SMEM_BYTES"] = str(SHARED_MEMORY_BYTES[architecture])
    inductor_config.cuda.arch = architecture
    is_rtx_20 = architecture == "75"
    if is_rtx_20:
        write_code_for_rtx_20()
    precompile = CachingAutotuner._precompile_config

    def precompile_for_target(
        self: CachingAutotuner, config: Config, *, cc_override: str | int | None = None
    ) -> _KernelCompileResult:
        # note (XXXXRT): a kernel that a worker process compiled returns without its function, which compiling it again needs.
        if cc_override is not None:
            self._ensure_kernel_loaded()
        elif is_rtx_20:
            token = IS_TIMED_HERE.set(True)
            try:
                return precompile(self, config, cc_override=int(architecture))
            finally:
                IS_TIMED_HERE.reset(token)
        return precompile(self, config, cc_override=cc_override)

    CachingAutotuner._precompile_config = precompile_for_target


def write_code_for_rtx_20() -> None:
    """Make Triton use RTX 20's tensor cores, and assemble the code for this GPU while IS_TIMED_HERE.

    Triton uses tensor cores from RTX 30 on. RTX 20 has them as well, but without bf16, without
    asynchronous copies to shared memory, and with half of the inner dimension per instruction.
    """
    # note (XXXXRT): worker processes would compile without these changes.
    inductor_config.compile_worker_mode = "thread"
    major, minor = torch.cuda.get_device_capability()
    parse_options, get_hash = CUDABackend.parse_options, CUDABackend.hash
    make_ttgir, make_ptx = CUDABackend.make_ttgir, CUDABackend.make_ptx
    make_cubin = CUDABackend.make_cubin
    dot, cast, init_range = TritonSemantic.dot, TritonSemantic.cast, tl.range.__init__

    def init_range_without_stages(
        self: tl.range, *limits: object, num_stages: object = None, **options: object
    ) -> None:
        init_range(self, *limits, **options)

    def make_ptx_in_halves(self: CUDABackend, *arguments: object) -> str:
        return WIDE_PRODUCT.sub(split_product, make_ptx(self, *arguments))

    def make_cubin_to_run(
        self: CUDABackend, code: str, metadata: dict, options: object, capability: int
    ) -> bytes:
        if IS_TIMED_HERE.get():
            capability = 10 * major + minor
        return make_cubin(self, code, metadata, options, capability)

    def cast_through_float32(
        self: TritonSemantic, value: tl.tensor, dtype: tl.dtype, *rounding: str | None
    ) -> tl.tensor:
        # note (XXXXRT): Triton converts fp16 to bf16 with an instruction that RTX 20 does not have.
        if value.type.scalar.is_fp16() and dtype.scalar.is_bf16():
            value = cast(self, value, tl.float32)
        return cast(self, value, dtype, *rounding)

    def to_float16(self: TritonSemantic, value: tl.tensor) -> tl.tensor:
        if not value.dtype.is_bf16():
            return value
        value = cast(self, value, tl.float32)
        value = tl.clamp(value, -MAX_FLOAT16, MAX_FLOAT16, _semantic=self)
        return cast(self, value, tl.float16)

    def dot_in_float16(
        self: TritonSemantic,
        left: tl.tensor,
        right: tl.tensor,
        accumulator: tl.tensor | None,
        input_precision: str | None,
        *options: object,
    ) -> tl.tensor:
        # note (XXXXRT): "ieee" because TF32 needs an RTX 30 as well.
        return dot(
            self,
            to_float16(self, left),
            to_float16(self, right),
            accumulator,
            "ieee" if left.dtype.is_fp32() else input_precision,
            *options,
        )

    tl.range.__init__ = init_range_without_stages
    CUDABackend.parse_options = lambda self, options: parse_options(
        self, {**options, "num_stages": 1}
    )
    # note (XXXXRT): this step chooses the tensor cores, and the later ones write the code for RTX 20.
    CUDABackend.make_ttgir = staticmethod(
        lambda code, metadata, options, capability: make_ttgir(
            code, metadata, options, 80
        )
    )
    CUDABackend.make_ptx = make_ptx_in_halves
    CUDABackend.make_cubin = make_cubin_to_run
    CUDABackend.hash = lambda self: f"{get_hash(self)}-{IS_TIMED_HERE.get()}"
    TritonSemantic.cast = cast_through_float32
    TritonSemantic.dot = dot_in_float16


def split_product(product: re.Match) -> str:
    result = product["result"]
    return (
        f"{HALF_PRODUCT} {result}, {{{product['left_1']}}}, {{{product['right_1']}}}, {product['sum']};\n"
        f"{HALF_PRODUCT} {result}, {{{product['left_2']}}}, {{{product['right_2']}}}, {result};"
    )


def compile_for_other_machines(is_for_windows: bool) -> None:
    """Keep the host code of the programs to what other PCs can load and run.

    By default it uses every instruction of this CPU, such as AVX-512, and asks for an
    executable stack, which glibc 2.41 and newer refuse."""
    if platform.machine() == "x86_64":
        inductor_config.cpp.march = "haswell"
    if is_for_windows:
        return
    device_options = cpp_builder.get_cpp_torch_device_options

    def without_executable_stack(*arguments: object, **options: object) -> tuple:
        definitions, includes, compiler_flags, linker_flags, *rest = device_options(
            *arguments, **options
        )
        linker_flags = [*linker_flags, "Wl,-z,noexecstack"]
        return definitions, includes, compiler_flags, linker_flags, *rest

    cpp_builder.get_cpp_torch_device_options = without_executable_stack


def asks_for_executable_stack(program: bytes) -> bool:
    """Whether a Linux library in the program asks for an executable stack, as one without a GNU_STACK header does."""
    for magic in re.finditer(b"\x7fELF\x02\x01", program):
        start = magic.start()
        machine = struct.unpack_from("<H", program, start + 18)[0]
        if machine not in (62, 183):  # x86-64 and AArch64; the others are GPU code
            continue
        first_header = start + struct.unpack_from("<Q", program, start + 32)[0]
        size, count = struct.unpack_from("<HH", program, start + 54)
        headers = [
            struct.unpack_from("<II", program, first_header + index * size)
            for index in range(count)
        ]
        if not any(kind == 0x6474E551 and not flags & 1 for kind, flags in headers):
            return True
    return False


def lower(
    programs: dict[str, ExportedProgram], name: str, output: Path, is_for_windows: bool
) -> None:
    """Compile the programs and write them as one name.pte in the folder of their system, with their weights, which are the same for every system and GPU, in name.ptd."""
    system = "windows" if is_for_windows else "linux"
    started = time.perf_counter()
    partitioners = {
        method: [
            CudaPartitioner(
                [
                    CudaBackend.generate_method_name_compile_spec(method),
                    CudaBackend.generate_data_name_compile_spec(name),
                    CompileSpec("platform", system.encode()),
                ]
            )
        ]
        for method in programs
    }
    edge = to_edge_transform_and_lower(
        programs,
        partitioner=partitioners,
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False, _skip_dim_order=True
        ),
    )
    program = edge.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            emit_mutable_buffer_names=True,
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=False, alloc_graph_output=False
            ),
            propagate_device_config=PropagateDeviceConfig(
                skip_h2d_for_method_inputs=True, skip_d2h_for_method_outputs=True
            ),
        )
    )
    (output / system).mkdir(exist_ok=True)
    path = output / system / f"{name}.pte"
    with path.open("wb") as file:
        program.write_to_file(file)
    if asks_for_executable_stack(path.read_bytes()):
        raise RuntimeError(f"glibc 2.41 and newer refuse the libraries in {path}")
    program.write_tensor_data_to_file(str(output))
    print(f"{name}: exported in {time.perf_counter() - started:.0f} s", flush=True)


def export_short_encoder(encoder: MossEncoder) -> ExportedProgram:
    kept = Dim("kept", min=2, max=1500)
    frame_pairs = Dim("frame_pairs", min=2, max=1500)
    rows = Dim("rows", min=2, max=MAX_SHORT_ROWS)
    kept_frames = torch.arange(400, device="cuda")
    return export(
        MossShortEncoder(encoder),
        (
            torch.zeros(1, 80, 640, dtype=torch.bfloat16, device="cuda"),
            kept_frames.clamp(max=300),
            kept_frames.clone(),
            torch.zeros(400, dtype=torch.bfloat16, device="cuda"),
            torch.arange(4 * 63, device="cuda"),
        ),
        dynamic_shapes=(
            {2: 2 * frame_pairs},
            {0: kept},
            {0: kept},
            {0: kept},
            {0: 4 * rows},
        ),
        strict=True,
    )


def export_fixed_short_encoder(
    encoder: MossEncoder, dense_frames: int
) -> ExportedProgram:
    kept = dense_frames + len(range(dense_frames, 1500, 8))
    numbers = torch.arange(kept, device="cuda")
    mel_frames = 2 * dense_frames + 80
    return export(
        MossShortEncoder(encoder),
        (
            torch.zeros(1, 80, mel_frames, dtype=torch.bfloat16, device="cuda"),
            numbers.clamp(max=dense_frames),
            numbers.clone(),
            torch.zeros(kept, dtype=torch.bfloat16, device="cuda"),
            numbers[: dense_frames - 12].clone(),
        ),
        strict=True,
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--architecture",
        choices=sorted(SHARED_MEMORY_BYTES, key=int),
        help="package for RTX 20 (75), RTX 30 (86), RTX 40 (89) or RTX 50 (120) instead of the GPU in this machine",
    )
    parser.add_argument(
        "--windows",
        action="store_true",
        help="compile for Windows, which needs MinGW and WINDOWS_CUDA_HOME",
    )
    arguments = parser.parse_args()
    source, output = MODELS[arguments.model], arguments.output
    compile_for_other_machines(arguments.windows)
    patch_long_prefill()
    if arguments.architecture:
        target_architecture(arguments.architecture)

    checkpoint = Path(
        snapshot_download(source.checkpoint, revision=source.checkpoint_revision)
    )
    draft_folder = Path(snapshot_download(source.draft, revision=source.draft_revision))
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = Qwen2TokenizerFast.from_pretrained(checkpoint)
    tokenizer.backend_tokenizer.save(str(output / "tokenizer.json"))
    encoder, decoder = load_checkpoint(checkpoint, CACHE_LENGTH)
    hidden_size = decoder.embed_tokens.embedding_dim
    settings = {
        "model": arguments.model,
        "cache_length": CACHE_LENGTH,
        "spare_cache_length": SPARE_CACHE_LENGTH,
        "prefill_rows": MAX_PREFILL_ROWS,
        "encoder_windows": MAX_WINDOWS,
        "hidden_size": hidden_size,
        "fixed_rows": FIXED_ROWS,
        "fixed_output_rows": FIXED_OUTPUT_ROWS,
    }
    if isinstance(encoder, MossEncoder):
        settings |= {"short_rows": MAX_SHORT_ROWS, "fixed_frames": FIXED_FRAMES}
        settings["audio_token_id"] = tokenizer.convert_tokens_to_ids("<|audio_pad|>")
        shutil.copy(checkpoint / "processor_config.json", output)
    (output / "settings.json").write_text(json.dumps(settings))

    encoder.cuda()
    windows = Dim("windows", min=1, max=MAX_WINDOWS)
    if isinstance(encoder, QwenEncoder):
        mel = torch.zeros(2, 128, 800, dtype=torch.bfloat16, device="cuda")
        encoder_inputs = (mel, torch.full((2,), 104, device="cuda"))
    else:
        encoder_inputs = (
            torch.zeros(2, 80, 3000, dtype=torch.bfloat16, device="cuda"),
        )
    encode = export(
        encoder,
        encoder_inputs,
        dynamic_shapes=tuple({0: windows} for _ in encoder_inputs),
        strict=True,
    )
    one_window = tuple(x[:1].clone() for x in encoder_inputs)
    encoder_programs = {
        "encode": encode,
        "encode_one": export(encoder, one_window, strict=True),
    }
    if isinstance(encoder, MossEncoder):
        encoder_programs["encode_short"] = export_short_encoder(encoder)
        for frames in FIXED_FRAMES:
            program = export_fixed_short_encoder(encoder, frames)
            encoder_programs[f"encode_short_{frames}"] = program
    # note (XXXXRT): Triton only has a kernel for two-dimensional convolutions.
    encoder_programs = {
        name: program.run_decompositions(
            {torch.ops.aten.conv1d.default: conv1d_to_conv2d}
        )
        for name, program in encoder_programs.items()
    }
    lower(encoder_programs, "encoder", output, arguments.windows)
    encoder.cpu()

    draft = Draft(draft_folder, CACHE_LENGTH)
    quantize(decoder, source.int6_products, source.is_embedding_int8)
    quantize(draft)
    decoder.cuda()
    draft.cuda()
    rows = Dim("rows", min=2, max=MAX_PREFILL_ROWS)
    audio_rows = Dim("audio_rows", min=2, max=MAX_PREFILL_ROWS)
    output_rows = Dim("output_rows", min=1, max=MAX_PREFILL_ROWS)
    prefill = export(
        Prefill(decoder, draft),
        (
            torch.zeros(1, 300, dtype=torch.long, device="cuda"),
            torch.zeros(208, hidden_size, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(300, dtype=torch.long, device="cuda"),
            torch.arange(300, device="cuda"),
            torch.arange(260, 300, device="cuda"),
        ),
        dynamic_shapes=(
            {1: rows},
            {0: audio_rows},
            {0: rows},
            {0: rows},
            {0: output_rows},
        ),
        strict=True,
    )
    one = torch.zeros(1, dtype=torch.long, device="cuda")
    draft_round = export(Round(decoder, draft), (one, one.clone()), strict=True)
    exchange_caches = Exchange(decoder, draft, SPARE_CACHE_LENGTH)
    exchange_caches.spares.cuda()
    exchange = export(
        exchange_caches,
        (torch.arange(512, device="cuda"),),
        dynamic_shapes=({0: Dim("exchanged", min=2, max=SPARE_CACHE_LENGTH)},),
        strict=True,
    )
    decoder_programs = {"round": draft_round, "prefill": prefill, "exchange": exchange}
    for fixed in FIXED_ROWS:
        numbers = torch.arange(fixed, device="cuda")
        decoder_programs[f"prefill_{fixed}"] = export(
            Prefill(decoder, draft),
            (
                torch.zeros(1, fixed, dtype=torch.long, device="cuda"),
                torch.zeros(fixed, hidden_size, dtype=torch.bfloat16, device="cuda"),
                torch.zeros(fixed, dtype=torch.long, device="cuda"),
                numbers,
                numbers[:FIXED_OUTPUT_ROWS].clone(),
            ),
            strict=True,
        )
    lower(decoder_programs, "decoder", output, arguments.windows)


if __name__ == "__main__":
    main()
