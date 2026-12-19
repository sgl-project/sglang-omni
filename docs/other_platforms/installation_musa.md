# Installation — MUSA

Install SGLang-Omni on Moore Threads GPUs.

SGLang owns the base MUSA runtime environment. Install or build SGLang's MUSA
environment first, then install SGLang-Omni as an overlay.

## Prerequisites

Install the Moore Threads driver and MUSA runtime on the host first. For the
base SGLang environment, follow the SGLang Moore Threads GPU installation guide.

## Install SGLang-Omni

<a id="option-a-docker"></a>

### Docker

Clone SGLang-Omni first. The installation below is pinned to SGLang `v1.0.0`.

```bash
git clone https://github.com/sgl-project/sglang-omni.git sglang-omni
omni_root="$(cd sglang-omni && pwd)"
git clone --branch v1.0.0 --single-branch \
  https://github.com/sgl-project/sglang.git "${omni_root}/../sglang"
cd "${omni_root}/../sglang"
docker build -f docker/musa.Dockerfile \
  -t sglang:v1.0.0-musa520-s5000 .
cd "${omni_root}"
docker build -f docker/musa.Dockerfile \
  --build-arg SGLANG_MUSA_IMAGE=sglang:v1.0.0-musa520-s5000 \
  -t sglang-omni:main-musa520-s5000 .
```

The base image is built from the immutable `v1.0.0` release tag, which
includes `docker/musa.Dockerfile`.

Run the image with MUSA devices exposed by the host runtime. If `mthreads` is
already configured as the Docker default runtime on your host, omit
`--runtime=mthreads`.

```bash
docker run -it --rm \
  --runtime=mthreads \
  --env MTHREADS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  --env MTHREADS_DRIVER_CAPABILITIES=all \
  --env HF_HOME=/cache/huggingface \
  -v ~/.cache/huggingface:/cache/huggingface \
  --shm-size=32g \
  -p 8000:8000 \
  sglang-omni:main-musa520-s5000
```

<a id="option-b-install-from-source"></a>

### From source

Start from an environment where SGLang `v1.0.0` has been installed with MUSA
support. If you build SGLang from source, clone the pinned tag rather than
`main`:

```bash
git clone --depth 1 --branch v1.0.0 \
  https://github.com/sgl-project/sglang.git sglang
```

```bash
git clone https://github.com/sgl-project/sglang-omni.git
cd sglang-omni
omni_root="$(pwd)"

python -m pip install --upgrade pip "setuptools<82" wheel
sudo apt-get update
sudo apt-get install -y \
  build-essential ca-certificates git libdav1d-dev libmp3lame-dev \
  libsndfile1 libsox-dev libsox-fmt-all libssl-dev libx264-dev nasm \
  pkg-config pybind11-dev sox yasm

ffmpeg_root="$(mktemp -d)"
git clone --depth 1 --branch mt-7.0.2-public \
  https://github.com/MooreThreads/FFmpeg.git "${ffmpeg_root}/FFmpeg"
cd "${ffmpeg_root}/FFmpeg"
mkdir -p build
cd build
../configure \
  --enable-shared \
  --enable-libmp3lame \
  --enable-libdav1d \
  --enable-openssl \
  --enable-libx264 \
  --enable-gpl \
  --enable-nonfree
make -j"$(nproc)"
sudo make install
sudo ldconfig
cd "${omni_root}"

(
  set -e
  pyproject_backup="$(mktemp)"
  cp pyproject.toml "${pyproject_backup}"
  trap 'cp "${pyproject_backup}" pyproject.toml; rm -f "${pyproject_backup}"' EXIT

  cp pyproject_musa.toml pyproject.toml
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  I_CONFIRM_THIS_IS_NOT_A_LICENSE_VIOLATION=1 \
  ENABLE_MUSA=1 \
  python -m pip install --no-build-isolation --no-deps \
    "torchcodec @ git+https://github.com/MooreThreads/torchcodec.git@release/0.5-musa-public" \
    --index-url https://pypi.org/simple \
    --extra-index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple \
    --trusted-host dl.mthreads.com

  python -m pip install -e . \
    --index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple \
    --extra-index-url https://pypi.org/simple \
    --trusted-host dl.mthreads.com

  # qwen-tts pins Transformers 4.57.3 and accelerate 1.12.0, so install it
  # without dependencies to preserve the inherited MUSA stack.
  python -m pip install --no-cache-dir --no-deps qwen-tts==0.1.1
)
```

The subshell restores the original `pyproject.toml` when installation exits, so
the source checkout is not left with the MUSA dependency overlay.

The MUSA pyproject installs only SGLang-Omni overlay dependencies. The base
MUSA torch stack, SGLang, sgl-kernel, Triton, TileLang, and MATE are inherited
from the SGLang MUSA environment.

<a id="verify"></a>

## Verify the installation

```bash
python - <<'PY'
import torch
import torchada  # noqa: F401
import sglang
import sglang_omni

print("torch:", torch.__version__)
print("musa:", torch.version.musa)
print("devices:", torch.musa.device_count())
print("sglang:", sglang.__version__)
print("sglang_omni:", sglang_omni.__file__)
PY
```

Check that `devices` is greater than zero and that both SGLang packages import.

<a id="sglive"></a>

## SGLive (voice computer use, two S5000s)

SGLive's default cascade runs on MUSA without MUSA-specific SGLive code. Serve
Qwen3-ASR-1.7B and Qwen3.8-27B on separate 80 GiB MTT S5000 cards, then run the
CPU gateway from the [SGLive cookbook](../cookbook/sglive.md). The optional
MiniCPM-o full-duplex front is not covered by this recipe.

This recipe requires an SGLang-Omni build with Python 3.10 and Qwen3-ASR MUSA
support, and an SGLang MUSA base image with the vision-attention and Qwen3.8
Gated DeltaNet fixes. The SGLang `v1.0.0` image built above does not include
those fixes yet.

Start one container per model so each service sees one MUSA device. Run these
in two terminals on the same host. Both containers use host networking so a
gateway on the same host can reach their loopback ports.

```bash
docker run --rm \
  --runtime=mthreads \
  --network=host \
  --env MTHREADS_VISIBLE_DEVICES=0 \
  --env MTHREADS_DRIVER_CAPABILITIES=all \
  --env HF_HOME=/cache/huggingface \
  -v ~/.cache/huggingface:/cache/huggingface \
  --shm-size=32g \
  sglang-omni:main-musa520-s5000 \
  sgl-omni serve --model-path Qwen/Qwen3-ASR-1.7B \
  --host 127.0.0.1 --port 28902 --mem-fraction-static 0.25

docker run --rm \
  --runtime=mthreads \
  --network=host \
  --env MTHREADS_VISIBLE_DEVICES=1 \
  --env MTHREADS_DRIVER_CAPABILITIES=all \
  --env HF_HOME=/cache/huggingface \
  -v ~/.cache/huggingface:/cache/huggingface \
  --shm-size=32g \
  sglang-omni:main-musa520-s5000 \
  python3 -m sglang.launch_server --model-path Qwen/Qwen3.8-27B \
  --host 127.0.0.1 --port 28903 --mem-fraction-static 0.85
```

Wait for both services before starting the gateway:

```bash
curl -fsS http://127.0.0.1:28902/health -o /dev/null
curl -fsS http://127.0.0.1:28903/health -o /dev/null
```

Then follow the [gateway instructions](../cookbook/sglive.md#start-the-gateway)
and use the SSH tunnel to open `http://127.0.0.1:8900/`. The gateway runs on
CPU and needs no MUSA changes. Leave `FRONT_WS` unset for the two-model cascade.

Validated on two 80 GiB MTT S5000 cards with MUSA 5.2 and PyTorch
2.11.0.post1+musa5.2.0 using the fixes above. Qwen3-ASR-1.7B transcribed two
SGLive test clips, Qwen3.8-27B returned an expected chat completion, and the
gateway served its page and accepted a WebSocket connection. The MiniCPM-o
front, `DESKTOP=1`, and tensor-parallel Qwen3.8 were not validated.
