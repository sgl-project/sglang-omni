# Installation — AMD ROCm

Install SGLang-Omni on Linux with AMD GPUs (ROCm). For NVIDIA GPUs, use the [CUDA installation](../get_started/installation.md).

## Prerequisites

- An AMD GPU with the host ROCm driver and toolkit installed (`/dev/kfd` and `/dev/dri/renderD*` present).
- For [Docker](#option-a-docker): Docker with ROCm device access.
- For [manual installation](#option-b-install-into-an-existing-rocm-env): Python 3.11 or 3.12 (`>=3.11,<3.13`), `uv`, and standard audio runtime libraries (`ffmpeg`, `libsndfile1`, `sox`).

Verify host GPU visibility before continuing:

```bash
rocm-smi --showproductname
hipconfig --version
```

<a id="option-a-docker"></a>

## Docker (recommended)

The ROCm Dockerfile builds on a validated `lmsysorg/sglang` ROCm image and overlays SGLang-Omni using [`pyproject_rocm.toml`](https://github.com/sgl-project/sglang-omni/blob/main/pyproject_rocm.toml) without replacing GPU-coupled packages.

```bash
git clone https://github.com/sgl-project/sglang-omni.git
cd sglang-omni

# Build using the default base image (MI35x), or pass --build-arg SGLANG_IMAGE=...
# for your GPU architecture and host ROCm version.
docker build -f docker/rocm.Dockerfile -t sglang-omni:rocm .

docker run -it --rm \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add video \
  --ipc host \
  --network host \
  --shm-size 32g \
  sglang-omni:rocm
```

<a id="option-b-install-into-an-existing-rocm-env"></a>

## Install into an existing ROCm environment

<a id="why-a-separate-pyproject"></a>

```{note}
A plain editable install (`uv pip install -e .` or `pip install -e .`) reads the CUDA [`pyproject.toml`](https://github.com/sgl-project/sglang-omni/blob/main/pyproject.toml) and replaces ROCm PyTorch with NVIDIA CUDA wheels. Use `scripts/rocm/install_rocm.sh` to install on AMD ROCm instead.
```

Run the installer from the repository root with a ROCm Python environment active (or pass `PYTHON=/path/to/python`). The environment must already contain ROCm PyTorch (`torch.version.hip`), `sgl_kernel`, `aiter`, `packaging>=24.2`, `setuptools>=77.0.0`, and SGLang `v1.0.0` — if you are starting from a fresh environment, follow [SGLang for ROCm (installed separately)](#sglang-for-rocm-installed-separately) below first.

```bash
git clone https://github.com/sgl-project/sglang-omni.git
cd sglang-omni

# Dry-run first — checks prerequisites and shows commands without modifying files
scripts/rocm/install_rocm.sh --check

# Editable install into the active ROCm environment (auto-detects pip or uv)
scripts/rocm/install_rocm.sh
```

Useful options:

- `--extras audar-tts`: install optional extras declared in `pyproject_rocm.toml`.
- `--no-editable`: perform a non-editable install.
- `--installer pip` or `--installer uv`: override auto-detection (`auto` uses `pip` when present, otherwise `uv pip install --python ...`).
- `--skip-device-check`: check installed package metadata only (for container image builds without `/dev/kfd`).

### SGLang for ROCm (installed separately)

`sglang` is intentionally not listed in `pyproject_rocm.toml` because every published PyPI wheel pulls `flashinfer_python[cu13]` and NVIDIA CUDA runtime packages. Therefore, we should install it from source for ROCm following the steps below.

```bash
uv venv .venv -p 3.12 --seed
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/rocm7.0 torch torchvision torchaudio
uv pip install -U "packaging>=24.2" "setuptools>=77.0.0" "setuptools-scm>=8.0" "pybind11>=3.0.1" wheel ninja

# 2. Clone SGLang v1.0.0
git clone --branch v1.0.0 --single-branch https://github.com/sgl-project/sglang.git ../sglang
cd ../sglang

# 3. Build and install ROCm sgl-kernel AOT ops (required by SGLang on ROCm)
cd python/sglang/kernels/aot
cp setup_rocm.py setup.py
cp pyproject_rocm.toml pyproject.toml
uv pip install --no-build-isolation --no-deps .
cd ../../../..

# 4. Install SGLang from pyproject_other.toml (use all_hip or runtime_common depending on your GPU)
cp python/pyproject_other.toml python/pyproject.toml

SGLANG_BUILD_RUST_EXTS=none uv pip install -e "python[runtime_common]" --no-build-isolation

# 5. Install ROCm/aiter in JIT mode
cd ..
git clone --recursive https://github.com/ROCm/aiter.git
cd aiter
git checkout c16d44b93a528b2a4bfd6d8d3409116d465872a9
git submodule update --init --recursive

# Install pip for Flydsl
uv pip install pip

# Set GPU_ARCHS to your AMD GPU target (for example, gfx942 or gfx950)
GPU_ARCHS=<GPU_ARCH> AITER_USE_SYSTEM_TRITON=1 uv pip install --no-build-isolation --no-deps -e .
```

Then return to your `sglang-omni` checkout and run `scripts/rocm/install_rocm.sh`.

```bash
cd ../sglang-omni
bash scripts/rocm/install_rocm.sh
```

If transitive dependencies pull PyPI `triton` over `triton-rocm`, restore the ROCm build:

```bash
uv pip uninstall triton
uv pip install --reinstall --index-url https://download.pytorch.org/whl/rocm7.0 triton-rocm
```

<a id="verify"></a>

## Verify the installation

```bash
python - <<'PY'
import sglang
import sglang_omni
import torch

print("torch:", torch.__version__, "hip:", torch.version.hip)
print("devices:", torch.cuda.device_count())
assert torch.version.hip and torch.cuda.is_available()
print("sglang:", sglang.__version__)
print("sglang_omni:", sglang_omni.__file__)
PY
which sgl-omni
```

Run the installer unit tests

```bash
pytest tests/unit_test/rocm/test_install_script.py -v
```

<a id="serve"></a>

## Serve a model

### Whisper ASR (speech-to-text, single ROCm GPU)

**Launch**

Whisper defaults to the `flashinfer` attention backend (CUDA-only), and SGLang's `triton` backend does not support encoder-decoder cross attention. Pass `--asr.engine.attention_backend torch_native` on ROCm (and `SGLANG_USE_AITER=0` on GPUs where AITER attention is unsupported):

```bash
SGLANG_USE_AITER=0 sgl-omni serve \
  --model-path openai/whisper-large-v3 \
  --host 0.0.0.0 \
  --port 8000 \
  --asr.engine.attention_backend torch_native
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@tests/data/query_to_cars.wav" \
  -F "model=openai/whisper-large-v3"
```

See the [Whisper cookbook](../cookbook/whisper_asr.md) for request parameters and response formats.

### Nemotron 3.5 ASR (speech-to-text, single GPU)

**Launch**
```bash
sgl-omni serve \
   --model-path nvidia/nemotron-3.5-asr-streaming-0.6b \
   --host 0.0.0.0 --port 8000
```

**Request**

```bash
curl -s -X POST http://localhost:8000/v1/audio/transcriptions \
    -F "file=@tests/data/query_to_cars.wav" \
    -F "model=nvidia/nemotron-3.5-asr-streaming-0.6b" \
    -F "language=auto" -F "response_format=verbose_json"
```

See the [Nemotron cookbook](../cookbook/nemotron3_5_asr.md) for request parameters and response formats.
