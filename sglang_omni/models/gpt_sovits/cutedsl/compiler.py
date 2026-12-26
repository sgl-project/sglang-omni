# SPDX-License-Identifier: Apache-2.0
"""Compiling host functions for the current GPU, and the fake tensors that stand for their arguments."""

from collections.abc import Hashable
from functools import cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import FunctionType

import cuda.bindings.driver as cuda
import cutlass
import torch
import tvm_ffi
from cutlass import cute
from cutlass.cute.runtime import (
    load_module,
    make_fake_compact_tensor,
    make_fake_stream,
    make_fake_tensor,
)
from sglang.srt.environ import envs

from sglang_omni.models.gpt_sovits.cutedsl.runtime import kernel_target

CUTLASS_PACKAGE = "nvidia-cutlass-dsl"
# note (XXXXRT666): the compiler aborts the process when two threads use it at once, and the stages of a server load on threads of their own.
COMPILE_LOCK = Lock()

Extent = int | cute.SymInt
HostArgument = cute.Tensor | cutlass.Numeric


@cache
def kernel_directory() -> Path:
    """Where compiled objects are kept, named after everything they are built from except the host function and its constants."""
    # note (XXXXRT666): the launch code in an object may use every instruction set of the processor that compiled it, and machines can share a home directory.
    processor = next(
        line
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith(("flags", "Features"))
    )
    digest = sha256(
        f"{version(CUTLASS_PACKAGE)} {kernel_target()} {processor}".encode()
    )
    for source in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source.read_bytes())
    root = Path(envs.SGLANG_CACHE_DIR.get()).expanduser()
    directory = root / "gpt_sovits_cute" / digest.hexdigest()[:16]
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def compile_host(
    host: FunctionType, *arguments: HostArgument, constants: tuple[Hashable, ...]
) -> tvm_ffi.Function:
    """A host function whose last parameters are its stream and the constants compiled in, from the object an earlier process left if there is one."""
    digest = sha256(f"{host.__name__} {constants}".encode()).hexdigest()[:16]
    name = f"{host.__name__}_{digest}"
    path = kernel_directory() / f"{name}.o"
    with COMPILE_LOCK:
        if path.exists():
            return load_module(str(path), enable_tvm_ffi=True)[name]
        else:
            compiled = cute.compile(
                host,
                *arguments,
                make_fake_stream(),
                *constants,
                options=f"--enable-tvm-ffi --gpu-arch={kernel_target().architecture}",
            )
            # note (XXXXRT666): the rename keeps other processes from loading half an object.
            with TemporaryDirectory(dir=path.parent) as directory:
                draft = Path(directory) / path.name
                compiled.export_to_c(str(draft), name)
                draft.rename(path)
            return compiled


def current_stream() -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def fake_tensor(dtype: type[cutlass.Numeric], *shape: Extent) -> cute.Tensor:
    return make_fake_compact_tensor(
        dtype, shape, stride_order=tuple(reversed(range(len(shape))))
    )


def fake_view(
    dtype: type[cutlass.Numeric], *shape: Extent, alignment: int = 16
) -> cute.Tensor:
    """A tensor whose last dimension is dense and whose other strides are known at the launch."""
    strides = (*(cutlass.sym_int64() for _ in shape[1:]), 1)
    return make_fake_tensor(dtype, shape, stride=strides, assumed_align=alignment)
