# Installation — NPU

Install SGLang-Omni on ARM64 Linux with Ascend A3, A2 / 910B, or 950 / A5 devices.
Choose the Docker image for your device or install into an existing Ascend environment.

## Prerequisites

Both installation methods require Ascend host drivers and firmware compatible
with your hardware and selected CANN release. Follow the
[HDK driver and firmware installation guide](https://www.hiascend.com/hardware/firmware-drivers/community)
and the [Ascend software compatibility guide](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/ascend_npu)
to select and install matching versions. For Docker, match the CANN version in
the image tag.

Verify the host installation before continuing:

```bash
npu-smi info
```

<a id="option-a-docker-recommended"></a>

## Docker (recommended)

The ARM64 image includes SGLang-Omni source, the SGLang/CANN/PyTorch runtime
selected by [`pyproject_npu.toml`](https://github.com/sgl-project/sglang-omni/blob/main/pyproject_npu.toml), and common audio
dependencies. Model weights, host drivers and TorchCodec are not included.
Model support on NPU and optional dependencies must be checked separately.

### A3 image installation

Use an ARM64 Linux host with Docker and Ascend A3 devices.

**1. Pull the image**

Pull the image matching your hardware from Huawei Cloud SWR:

- **Release:** use `v<version>-cann9.2.0-a3` for deployments, replacing
  `v<version>` with a published version tag.
- **Development:** use `main-cann9.2.0-a3` for the latest published development
  build. Scheduled or manual publications update this rolling tag.

```bash
# Release (replace v<version> with a published version):
# IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang-omni:v<version>-cann9.2.0-a3

# Development (A3):
IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang-omni:main-cann9.2.0-a3

docker pull "$IMAGE"
```

For reproducible deployments, set `IMAGE` to
`swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang-omni@sha256:<digest>`.

If authentication is required, run
`docker login swr.cn-southwest-2.myhuaweicloud.com` with credentials supplied
by the registry administrator before pulling.

**2. Start the container**

Download your model weights into a host directory and mount it into the
container. The example exposes device 0; adjust device IDs and driver paths
for your host. `--privileged` grants broad host access and is only suitable for
a trusted host; production deployments should use restricted device access.

```bash
MODEL_DIR=<your_own_path>
docker run --rm -it --name omni-npu \
  --privileged --network host --shm-size 8g \
  --device /dev/davinci0 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$MODEL_DIR:/models:ro" \
  -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e OMP_NUM_THREADS=8 \
  "$IMAGE" bash

# Inside the container:
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

When selecting another device, update both `/dev/davinci0` and
`ASCEND_RT_VISIBLE_DEVICES`. Device indices in the pipeline configuration are
relative to the visible devices (`gpu: 0` selects the first visible device).

### A2 / 910B image installation

<details>
<summary>Show installation instructions</summary>

Use an ARM64 Linux host with Docker and Ascend A2 / 910B devices.

**1. Pull the image**

Use `v<version>-cann9.2.0-910b` for a release, or
`main-cann9.2.0-910b` for the latest published development build.

```bash
# Release (replace v<version> with a published version):
# IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang-omni:v<version>-cann9.2.0-910b

# Development (A2 / 910B):
IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang-omni:main-cann9.2.0-910b

docker pull "$IMAGE"
```

For reproducible deployments, set `IMAGE` to
`swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang-omni@sha256:<digest>`.

**2. Start the container**

Set `MODEL_DIR` to your model directory. The example exposes device 0;
adjust device IDs and driver paths for your host. Use `--privileged` only
on a trusted host; production deployments should use restricted device access.

```bash
MODEL_DIR=<your_own_path>
docker run --rm -it --name omni-npu \
  --privileged --network host --shm-size 8g \
  --device /dev/davinci0 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$MODEL_DIR:/models:ro" \
  -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e OMP_NUM_THREADS=8 \
  "$IMAGE" bash

# Inside the container:
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

When selecting another device, update both `/dev/davinci0` and
`ASCEND_RT_VISIBLE_DEVICES`. Pipeline device indices are relative to the
visible devices (`gpu: 0` selects the first visible device).

</details>

### 950 / A5 image installation

<details>
<summary>Show installation instructions</summary>

Use an ARM64 Linux host with Docker and Ascend 950 / A5 devices.

**1. Pull the image**

Use `v<version>-cann9.2.0-950` for a release, or `main-cann9.2.0-950` for the latest published development build.

```bash
# Release (replace v<version> with a published version):
# IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang-omni:v<version>-cann9.2.0-950

# Development (950 / A5):
IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang-omni:main-cann9.2.0-950

docker pull "$IMAGE"
```

For reproducible deployments, set `IMAGE` to `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang-omni@sha256:<digest>`.

**2. Start the container**

Set `MODEL_DIR` to your model directory. The example exposes device 0; adjust device IDs and driver paths for your host. Use `--privileged` only on a trusted host; production deployments should use restricted device access.

```bash
MODEL_DIR=<your_own_path>
docker run --rm -it --name omni-npu \
  --privileged --network host --shm-size 8g \
  --device /dev/davinci0 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$MODEL_DIR:/models:ro" \
  -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e OMP_NUM_THREADS=8 \
  "$IMAGE" bash

# Inside the container:
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

When selecting another device, update both `/dev/davinci0` and `ASCEND_RT_VISIBLE_DEVICES`. Pipeline device indices are relative to the visible devices (`gpu: 0` selects the first visible device).

</details>

<a id="option-b-manual-install"></a>

## Manual install

Install the Ascend software stack and NPU build of SGLang before installing
`sglang-omni`. The helper script
[`install_npu.sh`](https://github.com/sgl-project/sglang-omni/blob/main/scripts/npu/install_npu.sh) installs only
`sglang-omni` and the Python dependencies declared in
[`pyproject_npu.toml`](https://github.com/sgl-project/sglang-omni/blob/main/pyproject_npu.toml), using the
same installation flow as Docker. Prepare
FFmpeg, libsndfile and SoX separately, or pass `--install-system-deps` as root.
The Ascend software stack and SGLang must already be installed.

<a id="id1"></a>

### Manual installation prerequisites

Select mutually compatible versions for your Ascend hardware by following the
linked documentation. Python 3.11 is the verified configuration.

| Component | Version | Required | Manual installation | Installation |
|-----------|---------|----------|---------------------|--------------|
| CANN toolkit | Compatible release | Yes | Yes | [Official documentation](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/softwareinst/instg/instg_0008.html) |
| PyTorch and `torch_npu` | Matching releases | Yes | Yes | [Official documentation](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download?versionId=177&ids=89dda9ba9de741349efa03687a487678%2C204%2C200%2C1%2C6%2C177%2C) |
| `triton-ascend` | Match the selected PyTorch and CANN releases | Yes | Yes | [Official documentation](https://gitcode.com/Ascend/triton-ascend/blob/main/docs/en/quick_start.md) |
| `sgl-kernel-npu` | Match PyTorch, Python, CANN, hardware, and architecture | Yes | Yes | [Official documentation](https://github.com/sgl-project/sgl-kernel-npu/releases) |
| `memfabric-hybrid` | Compatible release | No (PD disaggregation only) | Yes | [Official documentation](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/ascend_npu) |
| SGLang for NPU | `sglang-version` in [`pyproject_npu.toml`](https://github.com/sgl-project/sglang-omni/blob/main/pyproject_npu.toml) | Yes | Yes | [Official documentation](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/ascend_npu) |

### Install sglang-omni

```bash
git clone https://github.com/sgl-project/sglang-omni.git
cd sglang-omni
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Check the environment and show the installation command without changing files.
bash scripts/npu/install_npu.sh --check

# Install sglang-omni in editable mode.
bash scripts/npu/install_npu.sh
```

The precheck reads the supported SGLang release from
`[tool.sglang-omni.npu]` in `pyproject_npu.toml` before swapping the install
manifest. This includes development, pre-release, post-release and local builds
of that release line. To print the configured release (Python 3.11+, or Python
3.10 with `tomli` installed), run `python scripts/npu/config.py --get sglang-version`.
It rejects other release lines,
including later releases. On a mismatch it reports both the supported line and
the installed version. The precheck also verifies the required Python packages,
matching `torch` and `torch_npu` major-minor versions, NPU availability, and a
small NPU matrix multiplication. Run `bash scripts/npu/install_npu.sh --help`
for optional extras, non-editable installation, and environments where devices
are intentionally not exposed during the build.

## Verify the installation

Run these checks inside the container or the manual installation environment:

```bash
npu-smi info
python -c 'import sglang_omni, torch, torch_npu; print(torch.npu.is_available())'
sgl-omni --help
```

Check that `npu-smi` lists your device, the import prints `True`, and the CLI
prints its help.

### Launch the server

Use the NPU configuration for your model. For Docker, use the container model path under `/models`. Run `sgl-omni serve --help` for CLI flags and see the [model notes](#model-notes) below for NPU examples and requirements.

## Qwen3-ASR graph execution

Qwen3-ASR pre-LM encoding and language-model execution submit work on separate NPU streams. With encoder, decode, or prefill graphs enabled, a shared Host task queue can couple those submission paths and cause stalls. Per-stream Host queues let each stream submit work independently; they do not replace device-stream synchronization.

For normal pipeline launches, `PER_STREAM_QUEUE=1` is set by default before spawning the worker process. Leave `TASK_QUEUE_ENABLE` unset (its runtime default is `1`) or explicitly set it to `1`, and leave `ASCEND_LAUNCH_BLOCKING` unset or set it to `0` to retain asynchronous launches. Existing shell and pipeline environment settings take precedence over the default.

When pre-LM encoding and any encoder, decode, or prefill graph backend are enabled on NPU, startup rejects incompatible queue or launch-blocking settings instead of silently overriding them. This check does not apply when pre-LM encoding is disabled or all three graph paths are disabled. For direct engine construction outside the pipeline launcher, configure these variables before initializing the NPU runtime; the engine validates them but does not supply the pipeline's default.

Use a torch_npu build that supports per-stream Host task queues. The feature is experimental and does not support process-level online recovery. Although per-stream queues support TaskQueue modes `1` and `2`, NPU graph capture rejects mode `2`; this graph configuration therefore requires mode `1`. Mode `0` disables the per-stream queues required by this path. Additional queue threads and cross-stream event ordering may add overhead. See the [TorchNPU stream-level TaskQueue documentation](https://www.hiascend.com/document/detail/en/Pytorch/2610/devguide/fwfeatures/docs/en/framework_feature_guide_pytorch/stream_taskqueue_parallel_delivery.md) for runtime constraints.

## Model notes

### TorchCodec installation for TTS models

Some TTS models use `torchcodec` for audio decoding. The NPU Docker images
already include the Qwen3-TTS dependencies; skip the Cookbook dependency
installation and do not run this stack upgrade inside those containers.

The helper script `scripts/npu/install_npu_torchcodec.sh` automatically installs:
* **Audio codec:** `ffmpeg`
* **CANN 9.2.0 stack:** `toolkit`, `A3-ops`, `nnal`
* **PyTorch 2.13 stack:** `torch`, `torchvision`, `torchaudio`, `torch_npu`, `torchcodec`

To run the installation:

```bash
# Specify your device type as the first argument (910b or A3)
bash scripts/npu/install_npu_torchcodec.sh A3
```

### MiniCPM-o

MiniCPM-o runs on Ascend 910 with its NPU pipeline configuration:

```bash
python -m sglang_omni.cli serve \
  --model-path openbmb/MiniCPM-o-4_5 \
  --config examples/configs/minicpm_o_npu.yaml \
  --port 8000
```

The configuration uses SGLang's `ascend` attention backend, keeps AR decode
graphs enabled, and runs the image and audio encoders on their own NPU stream.
On NPU the reference audio for voice cloning is decoded through the soundfile
fallback because torchcodec is not usable in NPU images. Validated on Ascend
910 / CANN 9.1.0 / torch 2.10 / torch_npu 2.10.0.post6 / SGLang 0.5.22.

For [native full-duplex sessions](../cookbook/minicpm_o_4_5.md#full-duplex) on Ascend 910C, the eager speech vocoder can use queue level 2 to reduce host dispatch overhead. The recipe was validated with four concurrent sessions, FP32 Speech and five Flow steps on CANN 9.1.0 and torch_npu 2.10.0.post6.

Stage environment settings are defaults: an existing value in the launching shell takes precedence. Leave the three queue variables unset in the shell (including any `TASK_QUEUE_ENABLE=1` exported for another model). The following command clears them for this launch and scopes level 2 to the Speech worker, keeping the Thinker and Talker NPU decode graphs on their graph-compatible settings.

```bash
env -u TASK_QUEUE_ENABLE -u PER_STREAM_QUEUE -u ASCEND_LAUNCH_BLOCKING \
  sgl-omni serve --model-path openbmb/MiniCPM-o-4_5 \
    --variant session --enable-realtime --port 8000 \
    --speech.dtype float32 --speech.n_timesteps 5 \
    --speech.enable_chunk_cuda_graph false \
    --speech.env.PER_STREAM_QUEUE 1 \
    --speech.env.TASK_QUEUE_ENABLE 2 \
    --speech.env.ASCEND_LAUNCH_BLOCKING 0
```

Do not export queue level 2 globally. To compare against level 1, change only `--speech.env.TASK_QUEUE_ENABLE 2` to `--speech.env.TASK_QUEUE_ENABLE 1`, restart the server, and repeat the same [full-duplex serving sweep](../developer_reference/full_duplex_guide.md#serving-metrics). Check playback metrics and audio quality on your target workload; the C4 result does not establish a benefit at every concurrency or dtype.

### MiniCPM-o full-duplex CPU affinity

If the server can run on several NUMA nodes, test whether keeping the four stage workers on one node reduces latency. Inspect the launching shell's CPU list and the host topology inside the serving container. Find the selected NPU's `Bus-Id` in `npu-smi info` and replace the example PCI address below with that value.

```bash
taskset -pc $$
lscpu -e=CPU,CORE,SOCKET,NODE
npu-smi info
NPU_PCI_BUS_ID=0000:89:00.0
cat "/sys/bus/pci/devices/${NPU_PCI_BUS_ID,,}/numa_node"
cat "/sys/bus/pci/devices/${NPU_PCI_BUS_ID,,}/local_cpulist"
```

Choose CPU IDs from the shell's allowed list on a single node. If the device reports a node, start with allowed CPUs on that node that also appear in `local_cpulist`. With `numa_node` set to `-1`, compare candidate nodes on your host. Pick one hardware thread per physical core (one row per socket and core pair) and set `SERVER_CPUS` to that list. For example, `SERVER_CPUS=88-150:2` selected every second CPU from 88 through 150 on one Ascend 910 host with a 32-CPU quota. CPU numbering and quotas vary.

Apply `taskset` to the server at launch. Keep `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` identical in both runs. With `OMP_NUM_THREADS` unset, a smaller CPU mask can also reduce the number of OpenMP threads assigned by the worker's fallback plan. This example sets all three values to 1 as in the reference run, uses [Speech Flow graph replay](../cookbook/minicpm_o_4_5.md#ascend-npu) and disables the sliding window for a short benchmark.

```bash
env -u TASK_QUEUE_ENABLE -u PER_STREAM_QUEUE -u ASCEND_LAUNCH_BLOCKING \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  taskset -c "${SERVER_CPUS:?Select CPUs from the allowed list}" \
  python -m sglang_omni.cli serve --model-path openbmb/MiniCPM-o-4_5 \
    --variant session --enable-realtime --max_sessions 4 --port 8000 \
    --window.sliding_window_mode off \
    --speech.enable_chunk_npu_graph true --speech.enable_chunk_cuda_graph false \
    --talker.env.PER_STREAM_QUEUE 1 --talker.env.TASK_QUEUE_ENABLE 1 \
    --talker.env.ASCEND_LAUNCH_BLOCKING 0 \
    --speech.env.PER_STREAM_QUEUE 1 --speech.env.TASK_QUEUE_ENABLE 1 \
    --speech.env.ASCEND_LAUNCH_BLOCKING 0
```

Workers inherit the CPU list. This leaves memory placement to the OS and reserves no cores. Check that each worker's `OMP_NUM_THREADS` matches across both runs in the `Worker spawn environment` logs. For each worker PID in the `StageGroup` startup logs, run `taskset -apc PID` to check the affinity of all its threads.

Run the same [serving sweep](../developer_reference/full_duplex_guide.md#serving-metrics) from a separate shell with `--concurrency 1,4`. Compare fresh starts with and without the `taskset` line, keeping all other settings fixed. Check first audio and unit lag alongside deadline misses, playback underruns and single-session latency. To restore inherited affinity, remove the `taskset` line and restart.

### MiniMax-Music3

See the [MiniMax Music 3 cookbook](../cookbook/minimax_music3.md#ascend-npu) for the Ascend NPU launch command.

### ELLSA 2

Follow the [ELLSA 2 prerequisites](../cookbook/ellsa2.md#prerequisites) to download `tsinghua-ee/ELLSA2` and the style clip from `tsinghua-ee/ELLSA2_data`. On Ascend NPU the `ellsa2_motion` stage loads the generator in bfloat16 and runs under bfloat16 autocast as on CUDA and XPU, restores float32 backbone rotary frequencies, keeps the RVQ motion tokenizers in float32, and runs the filterbank and the conversion of decoded rotations to SMPL-H pose on the CPU. `--ellsa2_motion.gpu` selects the visible NPU index.

Because `ellsa2_motion` runs in its own stage process without NPU graph capture, scoping `--ellsa2_motion.env.TASK_QUEUE_ENABLE 2` to that worker reduces host dispatch overhead without affecting graph-capturing services. Clear any shell-exported queue variables at launch so the stage default applies, and set `--ellsa2_motion.factory.max_open_sessions` to `4` with queue level 2 (or `3` at the default queue level 1); the bundled profile's `6` was measured on an H100. For multi-device deployments, start the `chat`, `asr`, `tts` and CPU forced-alignment services on the profile's ports first as described in the [cookbook](../cookbook/ellsa2.md#launch), and the cascade will reuse them.

**Launch**

```bash
env -u TASK_QUEUE_ENABLE -u PER_STREAM_QUEUE -u ASCEND_LAUNCH_BLOCKING \
  python -m sglang_omni.cli serve \
    --config examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-base-clone-motion/launch.yaml \
    --enable-realtime --port 8765 \
    --ellsa2_motion.factory.model_path /path/to/ELLSA2 \
    --ellsa2_motion.factory.data_path /path/to/ELLSA2_data \
    --ellsa2_motion.factory.max_open_sessions 4 \
    --ellsa2_motion.env.TASK_QUEUE_ENABLE 2 \
    --ellsa2_motion.gpu 0
```

**Request**

```bash
curl -fS http://127.0.0.1:8765/v1/realtime/capabilities
```

**Expected result:** The response contains `"plugin_output_ports":[{"modality":"motion","format":"smplh_flame_motion","params":{"fps":30,"follows_replies":true,"reply_media_wait_ms":1000}}]`. Measured on one 64 GiB Ascend 910B (`Ascend910_9362`) with CANN 9.0.0, torch 2.10.0, torch_npu 2.10.0 and SGLang 1.0.0, a motion-only Session graph was ready 35 to 37 s after launch (3.3 to 4.2 s of it the stage's warm-up) and held 2.79 GiB allocated (3.18 to 3.41 GiB reserved; about 6.6 to 6.7 GiB device HBM in `npu-smi` including the CANN runtime context), against 5.01 GiB allocated (5.72 GiB reserved) in float32.

With the stage alone on one Ascend 910B, `benchmarks/eval/ellsa2_streaming.py --device npu:0` measured p50 226 to 233 ms and p95 230 to 241 ms per 0.8 s block for one Session at the default queue level 1, keeping 3 concurrent Sessions inside the 0.8 s block (p95 246 to 252 ms; 4 Sessions fell behind at p95 3856 to 3980 ms). With `--ellsa2_motion.env.TASK_QUEUE_ENABLE 2`, one Session took p50 180 to 186 ms and p95 192 to 196 ms in interleaved fresh-process runs, keeping 4 concurrent Sessions inside the 0.8 s block (p95 197 to 200 ms; 5 Sessions fell behind at p95 3234 to 3364 ms). Over `/v1/session` against the live motion-stage server, 3 concurrent 28-block Sessions at queue level 1 and 4 concurrent 28-block Sessions at queue level 2 each delivered all 28 blocks of 24 finite frames on contiguous 800 ms timestamps with zero errors and rejected an extra concurrent Session when full.

Over 12 test clips covering every duplex category and multi-clip semantic scene (25 blocks each, 32400 code decisions), given the CPU float32 reference history, NPU float32 agreed on 32214 of 32400 codes (99.4 percent, max logit difference 0.189 from Cube float32 accumulation) and NPU bfloat16 agreed on 30656 of 32400 codes (94.6 percent, max logit difference 1.05, all 1744 disagreements where the reference top-1 to top-2 margin was at most 0.67, median 0.042 against 0.475 where they agreed). Both NPU float32 and NPU bfloat16 reproduced 32400 of 32400 free-running codes and every decoded motion row bit for bit across fresh processes, and queue levels 1 and 2 matched bit for bit. Decoded rows kept the root and legs at rest, stayed finite, and matched the float32 kinematic distribution (mean pose amplitude 35.0 degrees against 34.3 in NPU float32 and 33.2 in CPU float32; median rotation distance to recorded clip motion 12.1 / 20.0 degrees at upper body / hands against 11.1 / 18.2 and 11.3 / 18.8; pooled free-running geodesic rotation distance between NPU float32 and NPU bfloat16 p50 11.3, p90 34.3 and p95 46.1 degrees). Encoding the 12 style clips in float32 on NPU flipped 174 of 32400 style codes relative to CPU float32 (79 with `torch.npu.conv.allow_hf32 = False`).

**Unverified on NPU.** The bundled profile's full multi-service launch co-hosting `Qwen3-4B-Instruct-2507`, `Qwen3-ASR-1.7B`, `Qwen3-TTS-12Hz-1.7B-Base` and the forced-alignment worker alongside `ellsa2_motion` was not run together here; only the `ellsa2_motion` stage and its motion-only `/v1/session` server were measured on Ascend 910B, and no outputs were visually inspected or compared against a CUDA run.
