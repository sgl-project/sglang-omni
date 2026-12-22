# Installation — Intel CPU

Install SGLang-Omni for CPU-only inference on Intel Xeon. For NVIDIA GPUs,
use the [CUDA installation](../get_started/installation.md).

## Prerequisites

- Python >= 3.10,<3.13
- `uv`
- A CPU build of SGLang from the matching upstream release.
- Standard audio runtime libraries such as `ffmpeg` and `libsndfile`.

<a id="option-a-docker"></a>

## Docker

```bash
# Clone the SGLang-omni repository
git clone https://github.com/sgl-project/sglang-omni.git
cd sglang-omni

# Build the docker image
docker build -f docker/cpu.Dockerfile -t sglang-omni:cpu .

# Initiate a docker container
docker run -it --shm-size 32g --ipc host --network host sglang-omni:cpu
```

The image installs upstream SGLang with its CPU pyproject, then installs `sglang-omni`
with `pyproject_cpu.toml`. It sets `SGLANG_USE_CPU_ENGINE=1` for the runtime.

<a id="option-b-manual-install"></a>

## Manual install

<a id="why-a-separate-pyproject"></a>

```{note}
[`pyproject_cpu.toml`](https://github.com/sgl-project/sglang-omni/blob/main/pyproject_cpu.toml)
selects CPU wheels. A plain editable install uses the CUDA
[`pyproject.toml`](https://github.com/sgl-project/sglang-omni/blob/main/pyproject.toml)
and can replace your CPU torch build. The editable CPU install requires
`--no-build-isolation`.
```

Create and activate an environment first:

```bash
git clone https://github.com/sgl-project/sglang-omni.git
cd sglang-omni
OMNI_DIR="$(pwd)"

uv venv .venv -p 3.12
source .venv/bin/activate
uv pip install --upgrade pip "packaging>=24.2" "setuptools>=77.0.0" wheel
```

Install the matching CPU SGLang build:

```bash
git clone https://github.com/sgl-project/sglang ../sglang
cd ../sglang
git checkout v1.0.1

cd python
cp pyproject_cpu.toml pyproject.toml
uv pip install -e . --no-build-isolation --extra-index-url https://download.pytorch.org/whl/cpu

cd sglang/kernels/aot
cp pyproject_cpu.toml pyproject.toml
uv pip install -e . --no-build-isolation --extra-index-url https://download.pytorch.org/whl/cpu
```

Install `sglang-omni` with the CPU pyproject:

```bash
cd "$OMNI_DIR"
bash scripts/cpu/install_cpu.sh
```

<a id="verify"></a>

## Verify the installation

```bash
python -c "import sglang_omni, torch; print(sglang_omni.__file__, torch.__version__)"
which sgl-omni
```

The torch version should resolve to a CPU build. CPU-specific unit tests live in
one directory, so CI (and you) can select them without touching the accelerator
suites:

```bash
SGLANG_USE_CPU_ENGINE=1 pytest tests/unit_test/cpu -v
```

> SGLang selects its CPU platform when it was installed from
> `python/pyproject_cpu.toml` (the `sglang-cpu` distribution) or when
> `SGLANG_USE_CPU_ENGINE=1` is set. Set the variable when SGLang came from
> another install. Otherwise code that branches on the platform takes the
> accelerator path.

### Audio decoding fails with `libtorchcodec_core*.so`

`utils/audio.py` decodes through `torchcodec`, which loads FFmpeg's shared
libraries at import. An unsupported FFmpeg version can surface as the unhelpful
`Could not load this library` error.

`torchcodec` ships loaders for FFmpeg majors 4–8 only; FFmpeg 9 satisfies none
of them. Pin an older major if needed. Docker users get a supported major from
`apt`.

<a id="serve"></a>

## Serve a model

### Whisper ASR (speech-to-text, Intel Xeon CPU)

Whisper-base and Whisper-large-v3 have been validated on an AMX-capable Intel Xeon CPU. SGLang selects `intel_amx` by default on x86 CPUs and automatically falls back to `torch_native` when AMX is unavailable; graph capture, torch.compile, and async decode are disabled by default on CPU.

Run inside the CPU environment installed above:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path openai/whisper-large-v3 \
  --port 8000
```

To explicitly select PyTorch native attention, including on AMX-capable Xeon CPUs, append `--asr.engine.attention_backend torch_native` to the server command.

See the [Whisper cookbook](../cookbook/whisper_asr.md) for request parameters, supported response formats, and the SeedTTS WER benchmark.

### Qwen3-TTS (text-to-speech, Intel Xeon CPU)

Qwen3-TTS Base has been validated on an AMX-capable Intel Xeon CPU. Install the `qwen-tts` runtime dependency as described in the [Qwen3-TTS cookbook](../cookbook/qwen3_tts.md#prerequisites).

Run inside the CPU environment installed above:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path Qwen/Qwen3-TTS-12Hz-0.6B-Base \
  --port 8000
```

The Base checkpoint requires reference audio for synthesis. The reference transcript is optional. See the [Qwen3-TTS cookbook](../cookbook/qwen3_tts.md) for request examples and other checkpoints.

<a id="numa"></a>

## NUMA placement

Each stage worker process is bound to one NUMA node. By default the launcher
picks the least-used node for each process, and every tensor-parallel rank gets
its own node. Tensor-parallel groups choose their nodes first, then the KV
workers (the processes with an SGLang engine), before the other stages, so start
order does not decide who shares. A warning is logged when two KV workers end
up on the same node, since they then split its cores.

CPU and memory restrictions are independent. With `--cpuset-cpus=0-3,40-43 --cpuset-mems=0`, workers can use both CPU groups, but all KV workers share the memory budget of node 0. If any node in the native memory binding range is outside `Mems_allowed_list`, the worker keeps its CPU affinity and thread count without native per-thread pinning or memory migration.

`SGLANG_OMNI_CPU_NUMA_MAP` pins stages to nodes, using the node ids `lscpu`
reports:

```bash
# one node per stage
SGLANG_OMNI_CPU_NUMA_MAP="thinker=0,talker=2" \
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve --model-path <model> --port 8000

# a stage with tp_size=2 takes two nodes joined by '+', one per tensor-parallel rank
SGLANG_OMNI_CPU_NUMA_MAP="thinker=0+1,talker=2"
```

Nodes named in the map are reserved, so other workers avoid them while free
nodes remain, including nodes named in the `env` of any stage. Only the node a
stage actually resolves to is reserved, so a `--<stage>.gpu` node that the
stage's own map entry overrides stays free. A replica such as
`talker@r0` uses its own map entry if it has one, otherwise the entry of its
stage `talker`. A stage must list either one node or `tp_size` nodes, and an
unknown node id is rejected at startup.

A `--<stage>.gpu` flag on the command line also names NUMA nodes on CPU, so
`--thinker.tp_size 2 --thinker.gpu "[0, 1]" --talker_ar.gpu 2` binds the thinker
ranks to nodes 0 and 1 and the talker to node 2. A stage that
`SGLANG_OMNI_CPU_NUMA_MAP` names, in the environment or a stage `env`, keeps the
map's entry. Preset and YAML `gpu` values are not read this way, so the
automatic placement still applies to them. The CLI node ids do not change the GPU topology of stages sharing a process.

Worker processes that hold a KV cache and land on the same node split its cores
between them, so their engines never pin the same cores. Each such engine runs
one OMP thread per core of its share rather than the host-wide equal share of
all workers. Under a container CPU quota, such an engine is also capped to the
quota divided by the number of KV workers, so light workers do not shrink it.
Other workers on the node keep the whole node.

Setting `SGLANG_CPU_OMP_THREADS_BIND` yourself overrides the placement for that
worker, which still shares the allowed memory nodes with the other KV workers.
The OMP thread count of each worker is capped to the size of its bound CPU set,
restricted to the CPUs the launcher may use, and to its share of the container
CPU quota. A bind list that spans several nodes is applied whole, so
its thread count is the length of the list rather than the OMP cap.

For an AR worker, `SGLANG_CPU_OMP_THREADS_BIND=all` keeps SGLang's default CPU group within the worker's existing affinity, and Omni accounts for the NUMA nodes it covers. Omni does not apply this engine binding to other workers.

## KV cache memory

Unless you set its `engine.mem_fraction_static`, each AR stage (for example the thinker and the
talker) sizes its KV cache from the allowed NUMA memory nodes: their total memory ×
the stage's static fraction × the process's share, minus what the process already
holds there. The share is 1 / the number of KV workers; a worker without an
SGLang engine does not shrink it. The budget assumes every KV worker may allocate
on any node in `Mems_allowed_list`, even when native memory binding was requested:
container restrictions can prevent binding, and allocations need not be evenly
distributed. The result is capped by the worker's share of **each** allowed node's
free memory after the non-static reserve. This conservative cap can substantially
reduce KV capacity on multi-node hosts. It also applies when a stage declares a
`gpu_memory_fraction` (without a separate non-static reserve); workers starting
sequentially may size conservatively. The cap is a snapshot, not an atomic
reservation, so subsequent external allocations can still exhaust a node.
When a cgroup memory limit applies, the container is one pool that every
worker draws on: the limit × the static fraction, minus everything the container
already holds (reclaimable inactive file cache excluded), divided among the KV workers (the processes with an SGLang engine).
With nested limits, the smallest of these budgets over the cgroup and its limited ancestors applies.
Tensor-parallel ranks use the smallest budget among them. A stage
`gpu_memory_fraction` replaces the static fraction × share term; the node free memory,
container and tensor-parallel caps still apply. Against the limit it is a share of the
limit, as on a GPU, also capped by the limit's current headroom divided among the KV
workers. A stage `kv_cache_bytes` takes priority over all of this.

Setting `engine.mem_fraction_static` yourself, with `--mem-fraction-static`, a
`--<stage>.engine.mem_fraction_static` flag, a YAML config or an example launcher's
`--*-mem-fraction-static` flag, keeps SGLang's own
sizing (free memory minus the non-static reserve) for those stages instead of
this budget, as on GPU, unless the stage also declares a `gpu_memory_fraction`.
A model's built-in default does not count as setting it. A pipeline built in Python marks
the stages it sets with `env={"SGLANG_OMNI_CPU_MEM_FRACTION_STATIC_SET": "1"}`. If any
tensor-parallel rank of a stage is not bound to NUMA nodes, the stage keeps SGLang's own sizing too. SGLang reads the host's free memory,
not a container limit, so under a cgroup memory limit the limit × the fraction you
passed, minus what the container already holds and divided among the KV workers,
only ever lowers that size. The cap bounds the hybrid state pool and draft KV ring
together with the KV cache, and a stage `gpu_memory_fraction` is charged with the
process's resident memory. Workers left unbound or whose NUMA binding cannot be
determined still split the container among all KV workers.
Tensor-parallel ranks still use the smallest result.
