# Same-GPU Data Parallelism with CUDA MPS

> TL;DR: Same-GPU DP with CUDA MPS can substantially increase throughput. In the pinned Higgs TTS tests below, saturated DP2 and DP3 configurations reached 1.4 to 2.1x the tuned single-replica throughput; the multi-family case studies further down span roughly 1.7 to 3.4x at DP3.

A common data-parallel deployment assigns one GPU to each replica. When a tuned replica still leaves substantial GPU headroom, colocating multiple replicas on the same GPU can improve per-GPU throughput.

Same-GPU data parallelism runs several complete serving replicas on one GPU and lets [CUDA MPS](https://docs.nvidia.com/deploy/mps/index.html) share the GPU between them. This is a conditional and ongoing optimization. We are excited to share it and call for the community to join the exploration.

![Multiple host chains plus CUDA MPS filling the idle GPU](../_static/image/same-gpu-dp-mps.svg)

## Native runtime support (`--mps`)

The runtime can manage MPS itself for the processes of **one pipeline**. When a
pipeline colocates two or more single-GPU stage processes on one GPU (for
example a frontend process next to the generation process, or process-level
replicas), pass `--mps auto`:

```bash
sgl-omni serve --model-path <model> --mps auto
```

Modes (`--mps` on the CLI or `mps:` in the pipeline config; default `off`, except where a measured replica profile applies, as described under [Default replica counts on a B200](#default-replica-counts-on-a-b200), [on an RTX 4090 D](#default-replica-counts-on-an-rtx-4090-d), [on an H200](#default-replica-counts-on-an-h200) and [on an H100](#default-replica-counts-on-an-h100). MOSS-TTS Local defaults to `auto` in every layout, and the Qwen3-Omni H100 BF16 colocated config sets `auto` ([Qwen3-Omni speech deployment](../cookbook/qwen3_omni.md#launch-a-speech-server))):

* `off`: MPS is never touched.
* `auto`: MPS is enabled on every GPU that hosts two or more single-GPU,
  non-TP CUDA processes of this pipeline. GPUs with one process and TP groups
  run without MPS.
* `on`: a single eligible process is enough, and an MPS-incapable platform is
  a hard error instead of a warning. Use `on` for same-GPU data parallelism:
  every `serve --mps on` on one GPU joins the same daemon.

Both `auto` and `on` reject startup before acquiring MPS state when one process's
resolved placement spans more than one physical GPU; use `mps=off` for that
placement. Factory CUDA devices use the narrowed worker's local namespace:
`cuda:0` is compatible with any single-GPU placement, while a nonzero `cuda:N`
is excluded because narrowing a worker to one UUID makes its only valid CUDA
ordinal `cuda:0`.
Pipeline-edge transport remains the responsibility of the existing router and
relay layers; it does not participate in MPS eligibility.

The daemon is shared per physical GPU (keyed by device UUID): MPS merges
kernels only for clients of one server, so the first serve creates the
daemon, later serves join it, and the last one to leave drains the clients
and quits it. Logical GPU ordinals are resolved once against the parent
process's CUDA visibility and then grouped by physical UUID; `auto` counts the
combined client processes in each physical group. Pipeline or stage
environment defaults must not override `CUDA_VISIBLE_DEVICES` or
`CUDA_DEVICE_ORDER` while native MPS is enabled; set them on the parent command
instead, or use `mps=off`. Same-GPU DP is therefore just N serve commands:

```bash
sgl-omni serve --model-path <model> --mps on --mem-fraction-static 0.35 --port 8807
sgl-omni serve --model-path <model> --mps on --mem-fraction-static 0.35 --port 8808
```

Start replicas one after another and give each an explicit memory budget
(`--mem-fraction-static` or the stage-qualified
`--<engine-stage>.engine.max_total_tokens`), for the same KV-sizing
reasons described under the script recipe below. Route traffic with the
[Omni Router](omni_router.md).

Process-level replicas can size their pools in bytes instead, with
`engine.kv_cache_bytes` per stage and `total_reserve_bytes` for the replica's
full footprint. The budgets are then checked against the card before any
replica is spawned: colocation requires a declared footprint, the summed
reserves and fractions must fit the card, and the summed KV pools alone must
too. `engine.kv_cache_bytes` and `engine.max_total_tokens` are mutually
exclusive on one stage, since the lower token cap would silently shrink the
byte-derived pool.

The runtime owns the full lifecycle. Every managed process is verified against
the daemon's client list before serving starts, because a process that misses
the pipe directory silently falls back to time slicing. A watchdog fails the
pipeline if daemon identity or control access is lost mid-serving. Shutdown
re-evaluates the current client list, drains this serve's clients, and quits the
daemon only when no other serve still owns it.

If a managed worker does not exit before the shutdown timeout, the runtime
terminates that directly owned child process and reaps it before the launcher
exits, even when that directly owned worker is also an MPS client. It sends no
additional signal based on an MPS snapshot or client PID, and never
automatically signals the daemon, an unknown descendant, or a GPU-wide process
set. Process ownership and shared MPS state are handled independently: if
daemon identity, client ownership, or control state cannot be proved after the
workers are gone, the owner file is marked `retained`, its lock is released,
and the state directory is preserved. The current command then exits with a
detailed non-zero error instead of keeping a CLI owner alive.

Dirty state is never repaired automatically. A join requires the native
`nvidia-cuda-mps-control.pid` identity, a responsive control socket, and every
published owner lease to still be held. After a hard kill (SIGKILL, OOM kill,
node crash), even an idle daemon or one dead co-owner makes the next start
preserve the state and fail with owner/client details and safe cleanup guidance.
An unlocked or retained owner blocks every later start until an operator has
inspected and cleaned the state. Existing healthy co-owners keep serving, but
new owners cannot join and no process retries cleanup automatically. Clean up
and start again. A normal shutdown leaves nothing behind.

Operator notes: state lives under `/tmp/sglang-omni-mps-<user>/<gpu-uuid>/`
(`SGLANG_OMNI_MPS_STATE_ROOT` overrides it). Serves that are meant to share
one GPU must use the same state root, or they cannot discover each other's
daemon and will run separate MPS servers that time-slice against each other.
The state root is created with mode `0700`; an existing root must already be a
non-symlink directory owned by the current user with that mode. Native MPS
rejects `CUDA_MPS_PIPE_DIRECTORY` in the parent, pipeline, or stage environment
instead of overwriting or joining an external daemon. It likewise rejects
`SGLANG_OMNI_WEIGHT_SHARE` in those locations: inside one pipeline, CUDA IPC
weight sharing is requested with `--weight-share on` and the runtime assigns
replica roles itself, while the `examples/mps_dp/launch.sh` recipe below sets
that variable for its own separate serve processes.

## Deploy

The steps below are one continuous flow. We provide `examples/mps_dp/launch.sh` to manage the private MPS daemon and serving replicas for one run. It records replica processes, ports, and logs, starts replicas sequentially, verifies their KV capacity and MPS attachment, and tears down only the run it recorded. Detailed instructions are as follows:

1. **Choose the GPU and NUMA node.**

```bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
export GPU_ID=0
BUS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $GPU_ID)
BUS=${BUS,,}; BUS=${BUS:4}
NODE=$(cat /sys/bus/pci/devices/$BUS/numa_node)   # if -1, set the node explicitly
numactl -H | grep "node $NODE cpus"
```

Pick a GPU that is idle, then find its NUMA node from the PCI bus id (drm card ordinals do not always match nvidia-smi ordinals). Choose non-overlapping physical CPU-core blocks from that node, one block per replica.

2. **Launch the replicas.**

```bash
CONFIG=examples/mps_dp/configs/higgs_h100_dp3.yaml N=3 CORE_BLOCKS="0-9 10-19 20-29" bash examples/mps_dp/launch.sh up
```

The command above is the validated H100 Higgs DP3 recipe. For the validated H200 Higgs DP8 recipe, use:

```bash
CONFIG=examples/mps_dp/configs/higgs_h200_dp8.yaml N=8 CORE_BLOCKS="0-3 4-7 8-11 12-15 16-19 20-23 24-27 28-31" bash examples/mps_dp/launch.sh up
```

The pipeline config supplies the model and per-replica runtime settings. The launcher environment supplies host-local placement, including the GPU, replica count, and CPU blocks. The launcher resolves the GPU's NUMA node, assigns local ports automatically, starts a private MPS daemon, waits for each replica's health check before starting the next, and verifies MPS attachment. The CPU blocks above are specific to the tested hosts; derive the correct non-overlapping blocks for your own CPU topology.

Both profiles set `mem_fraction_static` to `0.85`; `MF` can override it. When `CONFIG` is unset, the existing `MODEL` and `MAX_TOTAL_TOKENS` interface remains available. Launching replicas sequentially avoids overlapping memory profiling and CUDA-graph capture during startup.

Identical `--mem-fraction-static` flags do **not** mean identical KV capacity. `--mem-fraction-static` budgets model weights and the KV pool against the GPU memory available when each replica starts. Roughly, the profiled KV memory is the requested fraction of free memory measured before model loading, minus model and fixed runtime allocations. It is a per-replica budget, not an additive share of the card. Because replicas start sequentially, earlier ones have already reserved memory, so later ones see a smaller free pool and allocate fewer KV tokens even when every flag is the same (in one run, three sequential `mf=0.27` replicas received 97,503 / 53,149 / 20,961 KV tokens).

![What same-GPU DP spends in VRAM and what it reclaims](../_static/image/same-gpu-dp-vram.svg)

Memory profiling does not coordinate KV allocation across independent replica processes. For `N > 1`, every replica must resolve the same KV capacity, which can come from either sizing knob but never both:

* `engine.kv_cache_bytes` in the pipeline config sizes every replica's pool deterministically; the launcher verifies all replicas resolved the same capacity and rejects a simultaneous `MAX_TOTAL_TOKENS`, since a lower token cap would silently shrink the byte-derived pool.
* Without a byte budget, the launcher requires one common `max_total_tokens` value, from the pipeline config or from `MAX_TOTAL_TOKENS`, and rejects startup unless every replica resolves exactly that capacity.

Either cap applies independently to each replica; it is not divided across the pool. It is also independent of the request-level `max_new_tokens` limit and does not distribute requests between replicas.

The H100 Higgs DP3 profile uses `100000` tokens per replica. The H200 Higgs DP8 profile uses `30000` tokens per replica, preserving GPU memory headroom for non-KV runtime allocations, including the colocated audio encoder and vocoder. These values are specific to their configurations, not universal hardware defaults. Recalculate the cap after changing the model, GPU, runtime, replica count, memory settings, or CUDA-graph settings. If a replica cannot allocate the common cap, lower it or reduce the replica count.

The H200 profile's `30000`-token KV pool is smaller than the worst-case demand from 64 requests each generating up to 2048 new tokens, even before accounting for input tokens. Therefore, `max_running_requests=64` is an admission ceiling rather than a guarantee that 64 long requests can decode concurrently. If the pool fills, SGLang retracts requests and returns them to the waiting queue until KV capacity becomes available.

3. **Drive every replica to saturation.**

The case study used one dedicated client per replica and drove all replicas in parallel. The measured goal is to keep every replica saturated. With equivalent replicas, random or round-robin routing can distribute a shared ingress across the pool; fill-one-then-next is another possible strategy, but the study did not compare them. Equal KV capacity makes the replicas comparable, but it does not by itself balance their queues. Validate the routing policy and per-replica saturation under your workload.

4. **Verify MPS attachment.**

MPS should be verified carefully. Four things are easy to conflate: environment variables set, daemon running, an MPS server exists, and the replica processes you launched are actually attached as clients. Only the last makes the comparison valid, and a replica that missed the pipe directory falls back to time-slicing without any error. The launcher verifies every replica against the MPS client list, writes the server-to-client PID mapping to `mps_attach.txt`, and fails startup if any replica is not attached.

5. **Route traffic.**

For easy deployment, configure each replica endpoint in the [Omni Router](omni_router.md). Set `server.max_connections` for the expected client connections and `admission.global` and the relevant service admission limit for the offered request concurrency. The case study did not benchmark router scheduling policies, so confirm that the selected policy keeps every replica driven and meets your workload's latency and throughput requirements.

6. **Tear down safely.**

Stop new traffic, then run the teardown command printed by the launcher:

```bash
bash examples/mps_dp/launch.sh down <RUN_ID>
```

On a shared host, only touch processes you launched, and never treat "the GPU is empty" as the success condition. The launcher stops only the replica processes recorded for the selected run, waits for their MPS clients to detach, and then stops the private MPS daemon. It keeps the run state whenever cleanup cannot be confirmed.

Setting up and tearing down MPS is more involved than running a single replica, but in the pinned H100 Higgs tests the throughput gain was substantial. The table below shows the nominal completed-run ranges; the full accounting, including the failed and degraded runs, is in the case study.


| Configuration | Nominal throughput | Relative to single |
|---|---:|---:|
| Single c96 | 21.7 to 22.1 qps | 1.0x |
| DP2 + MPS, 2 x c64 | 31.5 to 37.7 qps | 1.4 to 1.7x |
| DP3 + MPS, 3 x c64 | 39.9 to 46.9 qps | 1.8 to 2.1x |

The throughput results in the table and H100 case study are from an 80 GB H100 with Higgs. The H200 DP8 profile was validated separately on the full SeedTTS English dataset at concurrency 64 per replica. Re-evaluate replica count, CPU allocation, token capacity, and saturation concurrency before applying either profile to different hardware or workloads.

## Default replica counts on a B200

On an NVIDIA B200, `sgl-omni serve --model-path <model>` serves each model below as several replicas on one GPU under native MPS, with no other flag. The launch identifies the GPU through NVML and applies the replica count and per-replica settings measured on that GPU, and the log says what it did:

```bash
sgl-omni serve --model-path openai/whisper-large-v3
```

```text
Serving 6 replicas of openai/whisper-large-v3 on GPU 0 (NVIDIA B200) under MPS, the count measured for this GPU; --mps off serves one replica
```

The measured settings apply only when all of the following hold. Otherwise the launch serves the model's own config, as before, and the log line names the reason.

* The GPU is the measured model: NVML reports `NVIDIA B200` with 183,359 MiB of memory, within 2%.
* Native MPS can start on it: the platform is NVIDIA CUDA, `nvidia-cuda-mps-control` is on `PATH`, MIG mode is off, the environment sets neither `CUDA_MPS_PIPE_DIRECTORY` nor `SGLANG_OMNI_WEIGHT_SHARE`, and no earlier run left MPS state on the GPU that a new launch cannot join, as a serve killed with SIGKILL does. The section on native runtime support says how to inspect and clean that state.
* The pipeline runs on that one GPU without tensor parallelism, every process the profile replicates has a stage on that GPU, and the memory the replicas reserve, as fractions or as `total_reserve_bytes`, is free.
* No config file or flag sizes or places the replicas itself: nothing under `processes`, no `--mps off`, no stage `process`, `tp_size`, `gpu_memory_fraction` or `total_reserve_bytes`, no engine `mem_fraction_static` (including `--mem-fraction-static`), `max_total_tokens` or `kv_cache_bytes`, and none of the settings the profile writes. Moving the pipeline to another GPU with `--<stage>.gpu` keeps the profile, and the replicas follow it.
* The launch accepts the config with the profile applied: it passes the config's own validation, such as Fish Audio Drama 3's `stateful_decode`, which needs one replica, the placement limit `placement.max_total_gpu_memory_fraction_per_gpu` and the `placement_policy`, if the config sets one.

`sgl-omni config resolve --model-path <model>` prints the config a launch on the same host would use, and `sgl-omni config explain processes.<process>.num_replicas --model-path <model>` names the measured profile as the source of the count. The profiles live in `sglang_omni/mps/replica_profiles.py`.

| Model | Default replicas | Goodput at 0.5 / 1 / 3 s | One replica at 0.5 / 1 / 3 s | More replicas for a looser target |
|---|---:|---:|---:|---|
| Qwen3-TTS 1.7B Base | 9 | 459 / 459 / 459 | 54 / 86 / 86 | |
| Qwen3-TTS 1.7B CustomVoice | 7 | 444 / 444 / 444 | 131 / 131 / 131 | 8 at 1 and 3 s: 461 |
| MOSS-TTS Local Transformer v1.5 | 5 | 163 / 163 / 163 | 46 / 73 / 73 | |
| MOSS-TTS v1.5 | 2 | 77 / 99 / 111 | 33 / 50 / 67 | 3 at 1 s: 100 |
| Ming-3.0-tts 0.5B | 2 | 83 / 100 / 100 | 33 / 50 / 55 | 3 at 1 s: 100, 6 at 3 s: 113 |
| Fish Audio Drama 3 | 2 | 45 / 53 / 57 | 26 / 34 / 34 | |
| Whisper large-v3 | 6 | 1110 / 1110 / 1110 | 268 / 268 / 268 | 12 at 1 and 3 s: 1117 |
| Qwen3-ASR 1.7B | 5 | 2008 / 2008 / 2008 | 923 / 923 / 923 | |
| MOSS-Transcribe-Diarize | 7 | 1854 / 1993 / 1993 | 510 / 510 / 510 | |
| Nemotron 3.5 ASR Streaming 0.6B | 8 | 1224 / 1359 / 1359 | 205 / 205 / 227 | 14 at 1 and 3 s: 1373 |

Goodput is audio seconds per second: generated audio for TTS, transcribed input audio for ASR. For TTS the latency is the p99 stall-free start, the time from a request's arrival to its first audio packet plus the smallest client buffer that plays the rest without a stall. For ASR it is the p99 request latency from arrival. The one-replica column is one replica with the per-replica settings of the measured configs, such as at most 16 running requests. It is not the model's own config, one replica on the whole GPU with the engine's default concurrency, which this table did not measure; the paragraph after the methods compares the Whisper, Qwen3-ASR and MOSS-Transcribe-Diarize defaults with it.

The default is the count with the most audio within the strictest target, 0.5 s. It keeps at least 88% of the best count's audio at 1 s and 3 s, the lowest being Ming-3.0-tts at 3 s, so one default holds for all three targets. `examples/mps_dp/b200/` has every measured config as `<model>_b200_dp<N>.yaml`, the defaults and the larger counts in the last column; `sgl-omni serve --config <file>` serves one as written. A file is also the way to change one setting and keep the others, because a flag that sets one of the settings above drops the whole profile.

Every count from 1 to the most that fit on the GPU was served at eight or more open-loop Poisson arrival rates, 1,024 requests per rate, once for each of three arrival seeds. The requests come from the SeedTTS evaluation set, and the ASR models transcribe its reference clips. Each replica admits up to 16 running requests. A rate counts when at most 1% of its requests fail and the backlog does not grow: the median latency of the last quarter of requests is at most 1.15 times that of the second quarter. A count's goodput is the most audio among its counted rates whose p99 latency meets the target, averaged over the three seeds. Each count in the table, the default at 0.5 s and a looser target's count at that target, is within 90% of the best count on every seed. Every rate sent the same 1,024 clips, and Whisper, Qwen3-ASR and MOSS-Transcribe-Diarize cache their audio encoder's output by the decoded waveform, so a clip that a replica had seen before skipped its encoder: the goodputs of these three models in this table include those requests, which a server gets only when audio repeats, and so do the ones in the other sections, except those measured with a waveform of its own for every request, which are MOSS-Transcribe-Diarize on an H200, an H100 and an RTX 4090 D, Whisper large-v3 on an H200 and an H100, and Qwen3-ASR 1.7B on an H200. Nemotron 3.5 ASR keeps no such cache, only each streaming session's state, so its rows are not affected.

Measured again on main d36c1c37a with a waveform of its own for every request, so that no encoder cache hit, each of these three defaults served more than the model's own config (`--mps off`) on every arrival seed at 0.5 s: Whisper large-v3's 6 replicas 406 / 427 / 367 against 220 / 296 / 306, Qwen3-ASR 1.7B's 5 replicas 2011 / 2180 / 1923 against 906 / 992 / 844, and MOSS-Transcribe-Diarize's 7 replicas 1550 / 1187 / 1374 against 723 / 744 / 791, the last two with their default DFlash drafts in both configs. At 1 and 3 s, Qwen3-ASR served 2038 on average against 988 and 1069, and MOSS-Transcribe-Diarize 1651 against 888 at both. Whisper served 498 and 518 against 437 and 506, behind on the second seed at both, 427 against 429 and 569: at every rate above 87 requests/s, more than 1% of that seed's requests were turned away by the replicas' 16-request queues, while the model's own config has no queue cap and failed none. Each config ran pinned to 16 CPU threads of its GPU's NUMA node, with other tenants on the host's other six GPUs.

The Nemotron 3.5 ASR profile caps `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` at 4 in the stage environment, as measured. Under the runtime's default thread plan, which sets only `OMP_NUM_THREADS`, each replica process grew to 130 to 140 threads on the 288-core host, and in a closed-loop pass at 16 requests in flight per replica, 12 replicas served 31 requests/s against 239 with the caps. The cap is not a general setting: it slowed MOSS-TTS Local Transformer by 36% at its default 5 replicas. A thread variable set in the parent environment still wins over the profile's.

CosyVoice3 has no profile: its speech tokenizer runs on onnxruntime-gpu, whose 1.32.0 build has no sm_100 kernels, so it did not serve on the B200 without a local change that moves the tokenizer to the CPU.

The measurements used sglang-omni 8848e500, sglang 0.5.23, torch 2.14.1 with CUDA 13.0 and NVIDIA driver 590.48.01. The host had 288 CPU cores, its other seven GPUs ran other measurements at the same time, and replicas were not pinned to cores. A new GPU model gets its defaults the same way: measure it, then add its entries to `sglang_omni/mps/replica_profiles.py` and its configs to `examples/mps_dp/<gpu>/`, which `tests/unit_test/mps/test_mps_replica_profiles.py` keeps equal.

## Default replica counts on an RTX 4090 D

On a 24 GB NVIDIA GeForce RTX 4090 D, NVML reporting 24,564 MiB, `sgl-omni serve --model-path OpenMOSS-Team/MOSS-Transcribe-Diarize` serves 2 replicas under native MPS, under the same conditions as on a B200, and so does `nvidia/nemotron-3.5-asr-streaming-0.6b`. Qwen3-ASR 1.7B keeps its own config there, one replica with the engine's default concurrency, because no replica count beat it, and so does CosyVoice3, where two replicas did not beat one. `examples/mps_dp/rtx4090d/` has the measured configs.

| Model | Model's own config | Best replica count | Goodput of that count |
|---|---:|---:|---:|
| Qwen3-ASR 1.7B | 1571 / 1398 | 2 at 32 running requests each | 1132 / 1161 |
| MOSS-Transcribe-Diarize | 209 / 238 / 189 | 2 | 246 / 237 / 227 |
| Nemotron 3.5 ASR Streaming 0.6B | 100 / 103 / 0 | 2 | 293 / 303 / 289 |

Goodput is audio seconds per second of transcribed input audio at a p99 request latency from arrival of at most 0.5 s, one value per arrival seed, counted with the rules of the B200 table. Unlike the B200 table, the comparison here includes the model's own config. MOSS-Transcribe-Diarize was measured on main 7ac7e3f22 with a waveform of its own for every request, so that its encoder cache never hit, and with its default DFlash draft in both configs. Its 2 replicas served 1.12 times the model's own config at 0.5 s, tying on the second seed at 237 against 238, 1.02 times at 1 s and 1.15 times at 3 s, ahead there on every seed (383 / 397 / 387 against 334 / 347 / 330). Each of its replicas keeps the engine's 64 running requests and no queue cap, with a 32,768 token KV pool. In the search, which sent the same clips at every rate, 3 replicas with the B200 caps of 16 and 16 rejected requests from 100 requests/s and served less than one replica of the model's own config. Qwen3-ASR runs its default DFlash draft, so two replicas fit only at 32 running requests each. For CosyVoice3, at the same per replica caps, two replicas served 17.7 and 26.8 audio s/s of generated audio at a p99 stall-free start of 1 and 3 s, against 17.8 and 26.9 for one. Nemotron 3.5 ASR's 2 replicas run without the B200 thread caps and also beat its own config on every seed at 1 and 3 s (362 against 123 at both).

The measurements used sglang-omni a385eac6, and main 7ac7e3f22 for MOSS-Transcribe-Diarize, with sglang 0.5.23, torch 2.14.1 with CUDA 13.0 and NVIDIA driver 595.58.03. The host's other GPUs ran other measurements at the same time. Each Nemotron and MOSS-Transcribe-Diarize cell ran on 16 CPU threads of its GPU's NUMA node; the Qwen3-ASR and CosyVoice3 replicas were not pinned to cores.

## Default replica counts on an H200

On a 141 GB NVIDIA H200, NVML reporting 143,771 MiB, the models below serve several replicas under native MPS, under the same conditions as on a B200. `examples/mps_dp/h200/` has the measured configs.

| Model | Model's own config | Default replicas | Goodput of that count |
|---|---:|---:|---:|
| MOSS-Transcribe-Diarize | 908 / 1027 / 889 | 2 | 1159 / 909 / 1088 |

Goodput is one value per arrival seed at 0.5 s p99 request latency, counted as in the RTX 4090 D table. MOSS-Transcribe-Diarize was measured with a waveform of its own for every request, so its encoder cache never hit, and with its default DFlash draft in both configs. Its 2 replicas served 1.12 times the model's own config at 0.5 s and 1.18 times at 1 and 3 s, where they are ahead on every seed (1394 / 1320 / 1294 against 1079 / 1189 / 1140); at 0.5 s the second seed, 909 against 1027, is within one step of the rate grid. Each MOSS-Transcribe-Diarize replica keeps the engine's 64 running requests and no queue cap, with the GPU's memory split evenly. In the search, which sent the same clips at every rate, 4 replicas with the B200 caps of 16, 16 and a 16,384 token pool served less than the model's own config at 0.5 s, and 4 replicas on the engine's own settings lost to it on two seeds. Other models keep their own config on an H200 until they have been measured there.

The measurements used main 96e99a8cc, sglang 0.5.23, torch 2.14.1 with CUDA 13.0 and NVIDIA driver 595.71.05, with other tenants on the host's other GPUs. Each cell ran on 16 CPU threads of its GPU's NUMA node.

Measured with the engine's [decode lookahead and mixed prefills](../cookbook/qwen3_tts/tuning.md#decode-lookahead-and-mixed-prefills) against the model's own config (`--mps off`), all five Qwen3-TTS checkpoints serve 2 replicas by default on an H200.

| Model | Model's own config | Default replicas | Request limits per replica | Goodput of that count |
|---|---:|---:|---|---:|
| Qwen3-TTS 1.7B Base | 243 / 221 / 203 | 2 | the engine's own | 498 / 500 / 459 |
| Qwen3-TTS 1.7B CustomVoice | 268 / 297 / 274 | 2 | the engine's own | 537 / 606 / 499 |
| Qwen3-TTS 1.7B VoiceDesign | 153 / 167 / 152 | 2 | the engine's own | 577 / 558 / 560 |
| Qwen3-TTS 0.6B Base | 241 / 225 / 125 | 2 | the engine's own | 534 / 509 / 500 |
| Qwen3-TTS 0.6B CustomVoice | 219 / 178 / 267 | 2 | the engine's own | 568 / 611 / 588 |

Goodput is one value per arrival seed at a p99 stall-free start of 0.5 s, and each default also beats the model's own config on every seed at 1 and 3 s. Each replica runs preprocessing, the engine and the vocoder in three processes, so no Python interpreter holds up the engine's next step, and admits 64 running and 64 queued requests. New requests go to the first replica until it has 32 unfinished ones ([`fill_requests`](process_topology.md)), so a small load stays in one batch; at fixed arrival rates of 110 to 140 requests/s on one server, that rule and round robin served the same. For 1.7B Base, 3 such replicas served 482 / 482 / 450 against 494 / 492 / 462 for 2, both under round robin, and at 1 and 3 s 2% and 3% more than 2 on average, so the smaller count is the default. For VoiceDesign and both 0.6B checkpoints, 3 replicas were slower than 2 at 16, 64 and 128 concurrent requests. The KV pool of a CustomVoice or VoiceDesign replica holds 262,144 tokens against 98,304 for Base, because its requests reserve room for up to 8,192 new tokens each. The defaults reserve 87 GiB for Base and 110 GiB for the others, of which they take 47 to 52 GiB and 80 to 84 GiB, and are ready in about 2 to 3 minutes, against 60 to 90 s for one replica.

These measurements used sglang 1.0.0, torch 2.14.1 with CUDA 13.0 and NVIDIA driver 595.71.05, on two hosts with other tenants, whose jobs kept the load average between about 15 and 180 on 224 CPU threads. Each config ran pinned to 16 CPU threads of its GPU's NUMA node.

Measured on main d36c1c37a against the model's own config (`--mps off`), two more models serve several replicas by default on an H200, and Ming-3.0-tts 0.5B keeps its own config there.

| Model | Model's own config | Default replicas | Request limits per replica | Goodput of that count |
|---|---:|---:|---|---:|
| MOSS-TTS Local Transformer v1.5 | 53 / 54 / 40 | 4 | 16 running, 16 queued | 120 / 136 / 129 |
| Nemotron 3.5 ASR Streaming 0.6B | 115 / 130 / 0 | 6 | 16 operations at a time, 4 threads | 640 / 666 / 631 |

Goodput is counted as in the table above, one value per arrival seed at 0.5 s: p99 request latency for Nemotron, p99 stall-free start of generated audio for the TTS models. The 0 is a seed on which the model's own config missed 0.5 s at the lowest rate measured. Each default also beats the model's own config on every seed at 1 and 3 s. MOSS-TTS Local and Nemotron keep each stage's B200 budget in GB. Nemotron's 16 limits the operations each replica runs at a time, such as transcription requests and appends to streaming sessions; open streaming sessions keep the engine's limit of 64. At that budget 5 MOSS-TTS Local replicas do not fit on the GPU, and 3 served 131 / 134 / 117, about as much as 4 at 0.5 s but less at 1 and 3 s, 137 and 160 against 146 and 173 on average. Nemotron as 4, 5, 7 and 8 replicas served 559, 606, 588 and 581 at 0.5 s on average, against 646 for 6; at 1 and 3 s, 7 replicas served the most, 959 against 873 for 6. Ming-3.0-tts 0.5B as 2 replicas with the B200 limits served 29 / 33 / 29 at 0.5 s against its own config's 32 / 33 / 32, and 3 replicas met 0.5 s at no rate, although both served more than its own config at 1 and 3 s, for example 73 / 74 / 73 against 50 / 52 / 55 for 3 replicas at 3 s.

These measurements used sglang-omni d36c1c37a, sglang 0.5.23, torch 2.14.1 with CUDA 13.0 and NVIDIA driver 595.71.05. Each config ran pinned to 16 CPU threads of its GPU's NUMA node, with the other configs of this measurement on three other GPUs of the host at the same time.

Measured on main 2748ec0b3 against the model's own config (`--mps off`), three more models serve 2 replicas by default on an H200, and MOSS-TTS v1.5 keeps its own config there.

| Model | Default replicas | Request limits per replica | Goodput at 0.5 / 1 / 3 s | Model's own config at 0.5 / 1 / 3 s |
|---|---:|---|---:|---:|
| Whisper large-v3 | 2 | the engine's own | 287 / 374 / 453 | 188 / 251 / 373 |
| Qwen3-ASR 1.7B | 2 | the engine's own | 1628 / 1628 / 1628 | 908 / 970 / 970 |
| Fish Audio Drama 3 | 2 | 16 running, 16 queued | 47 / 52 / 59 | 31 / 42 / 44 |

Goodput is counted as in the tables above, averaged over three arrival seeds: p99 request latency for the ASR models, each request with a waveform of its own so that no encoder cache hit, and p99 stall-free start of generated audio for Drama 3. Each default beats the model's own config on every seed at 0.5, 1 and 3 s. Each Whisper and Qwen3-ASR replica keeps the engine's 64 running requests and no queue cap, with the GPU's memory split evenly, and Qwen3-ASR runs its default DFlash draft in both configs; Drama 3 keeps each stage's B200 budget in GB. With the B200 limits of 16 running and 16 queued requests, Whisper as 4 and 6 replicas served 252 and 238 at 0.5 s, and Qwen3-ASR as 3 and 5 replicas 1593 and 1628. On the engine's own limits, 4 Whisper replicas served 251 / 373 / 474, less than 2 at 0.5 s, and 3 Qwen3-ASR replicas served 1631 / 1638 / 1638, within 1% of 2, so the smaller count is the default. MOSS-TTS v1.5 as 2 and 3 replicas with the B200 limits met 0.5 s at no rate, which its own config meets at 35, although they served 80 and 62 against 49 at 1 s and 85 and 104 against 58 at 3 s.

Qwen3-ASR as 2 and as 3 replicas both stopped at about 350 requests/s however high the arrival rate, against about 250 for its own config, with the server on 16 CPU threads and the load generator on two of them. Its gain is therefore a lower bound, and these runs do not rank the counts above 2.

Each replica loads the model and warms up, so a launch with 2 replicas takes longer to become ready: in these runs 210 s against 150 s for Qwen3-ASR, 250 s against 185 s for Drama 3, and 805 s against 560 s for Whisper, which still compiled its decoder with `torch.compile` by default then. `--mps off` serves one replica, the model's own config.

These measurements used sglang-omni 2748ec0b3, sglang 0.5.23, torch 2.14.1 with CUDA 13.0 and NVIDIA driver 595.71.05. Each config ran pinned to 16 CPU threads of its GPU's NUMA node, with the other configs of this measurement on three other GPUs of the host at the same time.

## Default replica counts on an H100

On an 80 GB NVIDIA H100, NVML reporting `NVIDIA H100 80GB HBM3` with 81,559 MiB, `sgl-omni serve --model-path <model>` serves each model below as several replicas under native MPS, under the same conditions as on a B200. A search on sglang-omni 8848e500 compared every replica count that fits with the model's own config, one replica on the whole GPU with the model's own request limits, and a count is the default only if it served more audio than that config on every arrival seed at 0.5 s. The table measures each default again on main, against the model's own config (`--mps off`). `examples/mps_dp/h100/` has each default as `<model>_h100_dp<N>.yaml`.

| Model | Default replicas | Request limits per replica | Goodput at 0.5 / 1 / 3 s | Model's own config at 0.5 / 1 / 3 s |
|---|---:|---|---:|---:|
| Ming-3.0-tts 0.5B | 2 | 16 running, 16 queued | 44 / 71 / 81 | 37 / 52 / 60 |
| Nemotron 3.5 ASR Streaming 0.6B | 6 | 16 operations at a time, 4 threads | 829 / 990 / 990 | 160 / 189 / 262 |

Goodput and the rules that count a rate are those of the B200 table, averaged over three arrival seeds. On main, each default beats the model's own config on every seed at 0.5, 1 and 3 s; the closest is Ming-3.0-tts 0.5B at 0.5 s, 44 against 40 on one seed. In the search, each default also kept at least 92% of the best count's audio at 1 and 3 s, the lowest being Nemotron 3.5 ASR at 1 s, where 7 replicas served 1081.

MOSS-Transcribe-Diarize keeps its own config on an H100. Measured on main 38e8a268e with a waveform of its own for every request, so that its encoder cache never hit, and with its default DFlash draft in both configs, 2 replicas on the engine's own request limits served 1117 / 976 / 942 at 0.5 s against 1158 / 1077 / 1223 for the model's own config, behind it on every seed. At 1 and 3 s they served 1273 / 1301 / 1241 against the same 1158 / 1077 / 1223. With the same clips sent at every rate, the same 2 replicas had served 2647 against 1506 at 0.5 s on main c9e8e34e6.

Eight other measured models keep their own config on an H100. Three TTS models served more at 0.5, 1 and 3 s as several replicas, but one instance is faster at the loads of the TTS CI on an H100. The two Qwen3-TTS 1.7B models, as 3 replicas on the engine's own request limits of 64 running and 64 queued requests, served Base 329 / 333 / 333 against 269 / 269 / 269 on main and CustomVoice 419 / 430 / 430 against 317 / 317 / 317. With 16 concurrent streaming requests, the 3 replicas of Base served 29.9 requests/s against the CI gate's 33.0, at a mean latency of 0.53 s against 0.45 s, and at 20 requests/s their median first audio took 47 ms against 33 ms. MOSS-TTS Local Transformer v1.5, as 2 replicas with 16 running and 16 queued requests each, served 100 / 114 / 130 against 54 / 62 / 68, but with 16 concurrent streaming requests the 2 replicas took 0.82 s on average against the gate's 0.79 s. Whisper large-v3 at 4 replicas on the engine's own request limits, measured with a waveform of its own for every request, served 241 / 231 / 203 at 0.5 s against 265 / 276 / 240 for its own config, and less than it at 1 and 3 s as well; with the same clips sent at every rate, it had served 897 against 468 at 0.5 s. In the search, Qwen3-ASR 1.7B at 3 replicas served 2842 against 2768 at 0.5 s, but less than its own config on one seed, 2854 against 2951. For CosyVoice3, the model's own config served 93 / 116 / 120, more than any count at every target. MOSS-TTS v1.5 at 2 replicas missed 0.5 s, which its own config meets at 23, although it served 53 against 43 at 1 s and 75 against 55 at 3 s. Fish Audio Drama 3 was not measured, because only one replica fits in 80 GB.

Each measured config ran pinned to the 16 CPU threads, of the host's 128, on its GPU's NUMA node, so that the configs measured at the same time on the host's other GPUs did not take CPU from it. The search used sglang-omni 8848e500 and the table main c9e8e34e6 with these profiles, both with sglang 0.5.23, torch 2.14.1 with CUDA 13.0 and NVIDIA driver 580.126.20.

## Shared weights across replicas (opt-in, default off)

By default every replica loads its own full copy of the AR backbone (7.60 GiB for Higgs 3-4B — about a third of a DP3 footprint). Since all replicas run the same read-only weights on the same GPU, the launcher can instead share **one** copy over CUDA IPC:

> If your replicas live inside one pipeline (`processes.<name>.num_replicas` with a repeated `replica_devices` entry), prefer `sgl-omni serve --weight-share on`: the runtime assigns leader and follower roles, orders startup and shutdown around them, and needs no environment variable. See [Process Topology, Replicas, and GPU Sharing](process_topology.md). The `WEIGHT_SHARE=1` recipe below covers the other shape, several independent `serve` processes supervised by the script; the architecture support table applies to both.

**Scope and contract.** This is opt-in (`WEIGHT_SHARE=1`, default off) and gated to **validated architectures with tp=pp=1**; anything else is rejected before any resource is created, because a model that writes per-request state into a shared parameter would corrupt co-located replicas. An architecture audit alone does not enable sharing: a model is supported only after the documented launcher command passed end-to-end validation (shared N=2 boot under MPS, health, attach verification, concurrent-request correctness, clean teardown) at the current revision. `WEIGHT_SHARE=1` requires `CONFIG`, so the supported-config check runs in preflight, before the MPS daemon, state directory, or any replica exists. Each supported architecture carries a share policy: registered tensors the model writes at serving time (per-step decode staging scratch) are classified **replica-private** — every replica keeps its own storage for them and only the immutable weights alias one storage. Leader and follower derive the classification from the same policy and fail closed on any disagreement (it is part of the manifest). Sharing is a whole-group lifecycle: the leader must outlive followers, restart the whole run together (never a single replica), online weight updates are refused while sharing is active, and each follower requires an explicit `MAX_TOTAL_TOKENS` (its dummy weights are freed before KV profiling, so KV sizing must be pinned). `autodp.sh` sizes a **maximum *estimated*** DP (boot-validated), not an absolute safe maximum; because its sizing assumes sharing, it defaults `WEIGHT_SHARE=1`, while `launch.sh` itself defaults off.

A model is either **supported** or **not supported**; there is no intermediate tier. Supported means all of the following passed at the current revision, with commands and logs recorded in the PR: the documented `launch.sh` command boots `N=2` with `WEIGHT_SHARE=1` under a private MPS daemon, every replica passes its health check and MPS attach verification, the follower attaches the leader's weights over CUDA IPC and holds no second resident copy of the shared weights after boot, concurrent requests across replicas return correct outputs (byte-identical audio to the single-replica baseline for TTS; word-identical transcripts for ASR, where timestamp fields may jitter under batching), and teardown leaves no replica process or MPS client behind. This is one-H100 end-to-end smoke validation — executable support evidence at the current revision, not a long-term stability or CI claim.

| Architecture | Status | Config | Replica-private | Shared weight mass |
|---|---|---|---|---|
| MOSS TTS delay (`MossTTSDelaySGLangModel`) | Supported | `moss_delay_h100_dp2.yaml` | `_decode_input_embedding.weight` (per-step decode staging) | Qwen3-8B backbone, embeddings, heads (17.05 GiB) |
| Higgs TTS (`HiggsMultimodalQwen3ForConditionalGeneration`) | Supported | `higgs_h100_dp3.yaml` | none identified | all registered parameters/buffers (7.55 GiB) |
| MOSS TTS local (`MossTTSLocalSGLangModel`) | Supported | `moss_local_h100_dp2.yaml` | `_decode_input_embedding.weight` (per-step decode staging) | AR backbone, embeddings, local transformer, rope buffers (8.44 GiB) |
| Whisper (`WhisperForConditionalGeneration`) | Supported | `whisper_h100_dp2.yaml` | none identified | all registered tensors (1.51 GiB) |
| MOSS Transcribe-Diarize (`MossTranscribeDiarizeForConditionalGeneration`) | Supported | `moss_td_h100_dp2.yaml` | none identified | all registered tensors (1.75 GiB) |
| Qwen3-ASR (`Qwen3ASRForConditionalGeneration`) | Supported | `qwen3_asr_h100_dp2.yaml` | none identified | all registered tensors (3.83 GiB) |
| FunASR Nano (`FunAsrNanoForConditionalGeneration`) | Supported | `fun_asr_h100_dp2.yaml` | none identified | all registered tensors (1.57 GiB) |

Validation update for #1401 Part 1: at code revision [`5e7a8c7`](https://github.com/sgl-project/sglang-omni/pull/1557/commits/5e7a8c717b9ec85b1f72aa7d3444f9f5ff7ec72e), MOSS TTS local and MOSS TTS delay passed `N=2`, `WEIGHT_SHARE=1` health, MPS attachment, leader/follower byte-identity, request completion, and clean teardown on H200. Other Supported rows were not revalidated.

Each supported model launches with its config from `examples/mps_dp/configs/` and the same command shape, for example:

```bash
CONFIG=examples/mps_dp/configs/moss_delay_h100_dp2.yaml N=2 WEIGHT_SHARE=1 CORE_BLOCKS="0-7 8-15" bash examples/mps_dp/launch.sh up
```

Everything else is **not supported** and is rejected in preflight, before the MPS daemon, state directory, handle file, or any replica process exists. For these, a completed architecture audit is recorded where one exists, but support is still in progress:

* Ming TTS (`MingTTSSGLangModel`): audit complete; blocked on VRAM (the 16.8B leader alone reaches the 80 GB card edge), pending an H200 pass.
* Voxtral TTS (`VoxtralSGLangTTSModel`), Fish S2-Pro (`S2ProSGLangTextModel`): audit complete; shared boots were observed in exploratory runs, but concurrent-request correctness needs each model's own client, which this validation does not have yet.
* Qwen3-TTS (`Qwen3TTSTalker`): audit complete. At code revision [`cd45a47`](https://github.com/sgl-project/sglang-omni/commit/cd45a47a1838017c89fb2178f167aac0cd7412a3), deterministic inference passed the `N=2`, `WEIGHT_SHARE=1` concurrent byte-identity qualification on H200 with a 30,000-token cap. It remains not supported because that result requires `enable_deterministic_inference: true`, which serializes preprocessing and vocoder decoding and disables Talker compilation and the initial vocoder CUDA graph, materially reducing throughput. Default-mode inference has not passed the byte-identity contract, so the launcher continues to reject weight sharing for this pipeline.
* LLaDA2 (`LLaDA2MoeModelLM`): audit complete; its pipeline declares no generation SGLang stage, so the launcher cannot drive it at any `N`.
* Qwen3-Omni (`Qwen3OmniThinkerForCausalLM`, `Qwen3OmniTalker`): audit of both engines complete; the speech pipeline runs two SGLang engines and the text pipeline declares no generation stage, so the launcher cannot drive either.
* Ming-Omni thinker (`BailingMoeV2ForCausalLM`) and every other architecture: no completed audit; adding one requires a post-load mutation audit, a policy entry, and the full launcher validation above.

For MOSS, sharing covers the SGLang AR engine only: the preprocessing and vocoder codec instances keep loading per replica by design (they hold streaming state), so they are outside both the share and its memory savings.

The measurements below are performance context from this PR's validation campaign (one 80 GB H100, post-boot VRAM, one measurement pass per cell unless noted); the support decision above rests on the current-revision end-to-end runs, not on these cells. Only supported models are shown.

| Model | Validated DP, IPC off | Validated DP, IPC on | VRAM, off | VRAM, on | Saved per follower | Throughput (aggregate across replicas), off vs on |
|---|---|---|---:|---:|---:|---|
| MOSS TTS delay | **DP1** (unshared DP2: replica 1 cannot fit its own weight copy in the remaining budget) | **DP2** | n/a | 42.4 GB | 17.05 GiB | single 5.7 to shared DP2 agg 7.5 qps (+32%, per replica 3.8, single run); aligned-history outputs byte-identical; leader and follower processes 29.9 and 12.4 GB |
| Higgs TTS 3-4B | DP3 (100k cap; unshared DP4 needs 98 GB) | **DP4** (74.9 GB idle, 78.4 under load) | 73.7 GB at DP3 | 58.1 GB at DP3 | 7.55 GiB | shared DP4 beats shared DP3 by +10% to +40% round-matched on this H100 driver; separately, the author's H200 series showed parity at every N |
| MOSS TTS local | DP3 at the card edge, vocoder graphs partly eager | DP3 with 13.3 GB headroom, full graphs | 78.0 GB | 61.8 GB | 8.44 GiB | measured parity: DP2 agg 17.9 vs 18.2 (per replica 9.0 vs 9.1), DP3 agg 23.4 vs 23.4 (per replica 7.8) qps |
| Whisper large-v3-turbo | DP3 (40k cap) | **DP6** (19.7 GB) | 14.1 GB at DP3 | 10.7 GB at DP3 | 1.51 GiB | parity at DP3 (agg 67.8 vs 68.0); shared DP6 reaches agg 95.3 cold qps, +40% over DP3 |
| MOSS Transcribe-Diarize | DP3 (40k cap) | DP3 | 23.9 GB | 20.2 GB | 1.75 GiB | parity: agg 75.7 vs 70.9 cold qps (per replica 25.2 vs 23.6; 192 unique clips) |
| Qwen3-ASR 1.7B | DP3 (40k cap) | DP3 | 28.2 GB | 20.2 GB | 3.83 GiB | parity: agg 67.5 vs 64.5 (per replica 22.5 vs 21.5) |
| FunASR Nano | DP2 (30k cap) | DP2 | 11.8 GB | 10.2 GB | 1.57 GiB | parity: agg 40.6 vs 42.5 cold qps (per replica 20.3 vs 21.3) |

The validated-DP columns show the highest configuration each mode booted and served in these runs, not proven ceilings: Whisper kept scaling to DP6 and its knee is still unfound, so treat the small models' DP as CPU-core-limited, not VRAM-limited. For the ASR models the ceiling is host-bound, not VRAM-bound, so sharing does not move it; sharing moves the ceiling exactly where weights bind: MOSS delay (DP1 to DP2) and MOSS local (edge DP3 to operable DP3). Fixed-N parity is the mechanism-level expectation (same kernels over the same weight values either way); the single-run ASR pairs differ by under 7% with no consistent direction and MOSS local's repeated rounds match, but treat single-pass cells as observations pending repetition. The throughput gains come from the extra replicas or KV the freed memory funds (delay DP2 +32% over its single replica, local DP3 +29% over DP2, Higgs DP4 +10% to +40% over DP3).

Correctness scope for the smoke validation: TTS byte-identity holds for a replica serving the seeded sequence as its first traffic, for both leader and follower and with the peer under concurrent load; the MOSS samplers are additionally sensitive to their own serving history, at identical rates with sharing off and on (measured controls), so byte comparisons require aligned histories, and no evidence points at cross-replica sharing pollution. FunASR: 63/63 admissible clips exact; the 64th corpus clip exceeds the model's own 30-second VAD limit and is rejected identically by the baseline and both shared replicas.

VRAM saved per follower is the byte count the leader exports and each follower aliases instead of allocating; the off and on columns differ by roughly (N-1) times this value. ASR throughput used 64 unique synthesized clips per replica with the cold round reported (a warm rerun is cache-inflated). Sharing leaves throughput at parity at a fixed N everywhere it was paired; the wins are fit (MOSS delay DP2, previously impossible), margin (MOSS local DP3: 13.3 GB headroom and full graphs versus 0.33 GB and graph fallback), and follower memory.

## How We Found This

This recipe grew out of the serving profiling in [#907](https://github.com/sgl-project/sglang-omni/issues/907). Our profiling found substantial unused GPU capacity across several omni serving workloads, with strong host-dispatch-bound evidence in the tested ASR setup. From there we ran same-GPU DP experiments on [Higgs](https://sgl-project.github.io/sglang-omni/cookbook/higgs_tts.html) and [Moss](https://sgl-project.github.io/sglang-omni/cookbook/moss_tts_local.html) TTS models.

![The bottleneck is host-side dispatch, not GPU compute](../_static/image/same-gpu-dp-host-bound.svg)

| Experiment | GPU signal | Controlled observation | Result | Interpretation |
|---|---|---|---|---|
| ASR single replica | GPU timeline 94.3% idle | throughput 0.90x at SM clock 0.455x; 0.31x at host CPU near 0.25x | sensitive to CPU, not to GPU compute | strong host-dispatch-bound causal evidence in this ASR setup |
| Higgs tuned single | SM Active about 29%, GPU idle about 71% | throughput plateaued, worker fully driven | 1.00x normalized | clear reclaimable GPU headroom, but not the full ASR causal closure |
| Higgs DP2 without MPS | SM Active about 37 to 38%, GPU idle about 62 to 63% | added a second same-card server process | about 1.24x normalized | the second process reclaims part of the idle gap; host scheduling and long-tail batching can both contribute |
| Higgs DP with MPS | see the pinned case study in Evaluate | each replica saturated, MPS attachment confirmed | 1.4 to 2.1x nominal, repeated | MPS-enabled saturated runs produced the largest gains observed in the later pinned tests. |

ASR is the strongest host-bound evidence. Higgs started as a gray zone but clearly leaves GPU headroom at a tuned single replica. Running several replicas as separate processes changes host execution, scheduling, and long-tail behavior, and it is not the same as enlarging one replica's batch. Without MPS the CUDA contexts mostly time-slice and recover only part of the idle; MPS lets kernels from different processes run concurrently when resources permit, and the later MPS-enabled saturated runs produced the largest gains observed in the pinned tests.

## Common questions

**Throughput has plateaued, so why is the GPU still idle?**

Serving throughput depends on more than the GPU's peak compute. It also depends on how much parallel work a single replica exposes per step, how fast the host side handles scheduling and stage handoffs, and the request-length and batching distribution. A single Higgs replica can have a full request queue and still sit at about 29% SM Active; adding a second independent replica improves GPU idle and throughput together. So one process's serving path is not keeping the card fed, but the cause is not a single CPU function: multiple host execution paths, batching behavior, and a latency-bounded decode shape can all contribute.

**Replicating the weights costs VRAM. What does that buy?**

Same-GPU DP does not save VRAM; it spends more of it. It copies the weights per replica and gives each replica its own, smaller KV pool. What it buys is the otherwise idle compute, reclaimed. That trade pays off only when a tuned single replica leaves the GPU idle (so there are idle SMs to fill) and the model is small enough that its weights are a modest slice of the card, so two or three full replicas still fit. On a compute-bound model, or one too large to hold several weight copies, extra replicas buy little. (Weight sharing over CUDA IPC relaxes the fit constraint — followers attach the leader's copy instead of loading their own — but not the idle-compute precondition.)

**Why does this pay for TTS models and not for general LLM serving?**

Memory fit is the enabling condition, not the cause. The cause is idle that a single engine cannot reclaim, and TTS-style AR audio models produce it on two axes at once:

- *Latency-capped batch shapes.* Streaming first-chunk latency pins the per-replica batch small, and a 0.6–4B talker at that batch runs low-occupancy kernels. The usual LLM remedy — batch deeper in one engine — spends the latency budget the product is built around.
- *Host-heavy serving path.* Sampler pools, vocoder scheduling, chunk assembly, and HTTP streaming do per-step host work that rivals the GPU step time, so a single process idles the card temporally between launches. N processes overlap one replica's dispatch bubble with another's kernels; this is also why same-GPU DP scaling is sensitive to the CPU cores allotted per replica.

A large dense transformer inverts every part of this: its decode batch can grow until the GEMMs saturate the SM array (continuous batching in one engine already multiplexes requests over one weight copy), SM utilization is high at serving batch sizes so MPS has no idle to harvest — only contention to add — and at tens of GiB per weight copy, same-card replicas stop fitting at all. The scaling tools there are TP/PP/EP within one engine, not DP behind MPS. Rule of thumb: colocate replicas when a tuned single replica holds roughly ≤60% SM-active under its latency SLO and N× the footprint fits (weight sharing extends the fit); otherwise scale the batch, not the process count.

## Reproduce the results

We release our early results and the guidance to reproduce them below.

### Prepare the baseline

The single-replica baseline decides whether same-GPU DP is worth it, and an under-driven baseline makes DP look better than it is. Tune and measure one replica first, then treat its throughput, latency, and GPU utilization as the number every DP configuration has to beat.

* **Sweep concurrency to the plateau.** Raise client concurrency until throughput stops climbing, and read the scheduler log lines (`#running-req`, `#queue-req`) at each step rather than assuming a good operating point.
* **Know the admission limit.** Higgs serves with `max_running_requests=64` and `cuda_graph_max_bs=64` by default; both can be raised via `sgl-omni serve --max_running_requests N --cuda_graph_max_bs N` (the CUDA-graph capture range must cover the admission limit, and raising it costs capture memory). Whether the default cap binds depends on the runtime, so check the queue, do not assume.
* **Separate client from server.** Client concurrency is not the active generation batch: requests beyond the admission limit wait in the scheduler queue, and requests also spend time in the other pipeline stages.
* **Prerequisites.** NVIDIA CUDA MPS available with GPU compute mode `Default`, so a per-user daemon needs no root; enough GPU memory for every replica's common KV cap plus roughly fixed per-replica overhead (weights, codec, MPS context); non-overlapping CPU core blocks, one per replica, on the GPU's NUMA node (on SMT machines logical CPUs `N` and `N + ncores` are often the same physical core, so check `lscpu -e=CPU,CORE,NODE`); and enough offered concurrency to saturate each replica, not just the pool.


### Evaluate

Whether same-GPU DP helps is easy to measure incorrectly, so hold the comparison to the same discipline for every configuration:

| Control | Why it matters |
|---|---|
| tune the single replica to its throughput plateau | keeps the baseline from being artificially weak |
| hold total GPU and CPU resources fixed | separates replica splitting from simply adding resources |
| give each replica dedicated CPU cores | keeps replicas from contending for host dispatch |
| saturate each replica separately | keeps the DP pool from being under-fed |
| pin software and runtime settings | makes the comparison reproducible |
| report latency and unsuccessful runs | avoids showing only the best throughput |

## Case Study on H100 with Higgs TTS Model

One H100 80 GB (driver 580.126.20 / CUDA 13), sglang-omni `a78de4cb`, sglang `0.5.12.post1`, `bosonai/higgs-tts-3-4b` (snapshot `7556c17e`), `/v1/audio/speech`, seed-tts-eval EN, 300 samples per client, default `max_running_requests=64` / `cuda_graph_max_bs=64`, 32 server cores of the GPU's NUMA node split per replica, one client per replica on the SMT-sibling cores, fresh servers per run, interleaved on a shared host. Every attempted run is reported.

| Configuration | Nominal throughput | Relative to single | Run outcome |
|---|---:|---:|---|
| Single c96 | 21.7 to 22.1 qps | 1.0x | 4/4 completed |
| DP2 + MPS, 2 x c64 | 31.5 to 37.7 qps | 1.4 to 1.7x | 3 nominal of 5 attempts |
| DP3 + MPS, 3 x c64 | 39.9 to 46.9 qps | 1.8 to 2.1x | 2 nominal and 1 degraded of 4 attempts |

The failures: one DP2 benchmark run hit `cudaErrorMpsRpcFailure`, and one DP2 and one DP3 replica failed to start, all coinciding with host-load spikes. One DP3 run completed every request but at 13.3 qps, so it is marked degraded rather than excluded. The core-pinned single stayed within a few percent across all runs, and DP3 was not clearly repeatably better than DP2.

Note: the `MAX_TOTAL_TOKENS` setting makes per-replica KV sizing more explicit and comparable. It is not a direct fix for `cudaErrorMpsRpcFailure`, and the launch and runtime failure rate has not been re-measured with it in place; the failures in the table reflect the runs as recorded.

The #907 profiling, this repeated case study, and the reviewer verification below are three separate measurement series. They ran on different dates and load, and in some cases different software, so they should not be compared by absolute QPS; the differences between roughly 61, 21, and 29.9 qps are not attributed to a single cause.

> A separate reviewer verification on the same pinned software revision measured 29.9, 59.7, and 64.5 qps for single, DP2, and DP3. Absolute throughput differed between the two runtime environments, including different observed admission behavior, so the two series should not be combined. Both nevertheless showed a clear DP gain once every configuration was saturated.

To measure your own setup, check whether one tuned replica is below GPU saturation under your real workload before adopting DP:

```bash
nvidia-smi dmon -i $GPU_ID -s um -d 5                        # coarse utilization
nsys profile --gpu-metrics-devices $GPU_ID --gpu-metrics-set gh100 \
  -d 60 -o one_replica -f true sleep 63                      # device-level SM-active
```

Low SM activity at the tuned single replica's peak may indicate reclaimable headroom; confirm it with a controlled DP comparison before relying on it. If SM activity is already near the ceiling, stop here.

## Case studies across model families (ASR and TTS)

The recipe generalizes beyond Higgs, but not uniformly, so we measured it per family. Method for
every row: single replica first (loop-segment timing plus DCGM to establish whether the GPU is
actually idle), then N replicas behind MPS with per-replica `mem_fraction_static`, one
closed-loop client per replica, direct-to-replica aggregate throughput. cN below means N
concurrent requests per replica on the client side. One H100 80 GB, seed-tts-eval EN
(movies800times for MOSS-Transcribe-Diarize), 128-512 samples per client per point, fresh
servers per point, host load logged. Qwen3-ASR single/DP2 are triplicate (CV under 1 percent);
other rows are single long runs. Scaling ratios are computed from unrounded per-run values, so recomputing them from the rounded qps printed here can differ by about 0.02.
Software revisions, per-row memory fractions, and the full profiling behind these rows are on
[#921](https://github.com/sgl-project/sglang-omni/issues/921#issuecomment-5029329363) and the
[all-family fingerprint comment](https://github.com/sgl-project/sglang-omni/issues/921#issuecomment-5030103336).
Every attempted configuration is reported, including the failures.

| family | single | DP2 + MPS | DP3 + MPS | notes (per-replica mem fractions) |
|---|---:|---:|---:|---|
| Qwen3-ASR-1.7B (c32) | 104 qps | 190 qps (1.83x) | 277 qps (**2.67x**) | prefill-loop-bound; 0.80/0.40/0.25; per-replica throughput -12 percent at DP3. DP4 + MPS at 0.19: 347 qps (**3.34x**), per-replica -17 percent, so the gain continues past three replicas for this family |
| whisper-large-v3-turbo (c16) | 46 qps | 76 qps (1.65x) | 96 qps (**2.07x**) | prefill-loop-bound; 0.35 per replica; the first DP3 attempt lost replicas at MPS bring-up, clean on retry |
| Higgs-TTS-3-4B (c32) | 19.4 qps | 31.6 qps (1.63x) | 36.9 qps (**1.91x**) | decode-launch-bound; 0.85/0.40/0.27; consistent with the pinned case study above (1.8-2.1x) |
| MOSS-TTS-Local (c16) | 9.0 qps | 13.4 qps (1.50x) | 16.8 qps (**1.88x**) | decode-launch-bound; 0.75/0.35/0.24; DP3 failed to boot at 0.27, booted at 0.24 |
| MOSS-Transcribe-Diarize (c8) | 2.5 qps | 3.7 qps (1.49x) | 4.25 qps (**1.70x**) | the GPU-side outlier (memory-bound decode backbone); 0.80/0.40/0.25; per-replica throughput -43 percent at DP3. A controlled repeat at matched fractions landed at 1.35x, so treat this family's DP3 gain as 1.35-1.70x: run-to-run variance is high in the contended regime |
| Voxtral-4B-TTS (c16) | 12.4 qps | 23.0 qps (1.86x) | 28.8 qps (**2.33x**) | sync-decode-heavy mixed host/GPU; 0.85/0.40/0.27 injected through the config route below (this pipeline rejects the CLI flag) |
| Fish-S2-Pro (c8) | 1.29 qps | 2.33 qps (1.81x) | 2.85 qps (**2.22x**) | mixed host/GPU; 0.85/0.40/0.27 via the config route; the single-replica baseline varies 1.3-1.8 qps across runs, so read the ratio, not the absolutes |
| Qwen3-TTS-0.6B (c8) | 2.36 qps | 4.58 qps (1.94x) | 7.91 qps (**3.36x**) | host-bound (eager per-token code predictor, [#1119](https://github.com/sgl-project/sglang-omni/issues/1119)); 0.85/0.40/0.27 via the config route; the N1 baseline is straggler-noisy (the best single-replica run, 3.43 qps, still gives 2.31x) |
| MOSS-TTS-v1.5 delay (c16) | 2.3 qps | did not fit | did not fit | combined DP2 allocations (weights + roughly 10 GB codec + engine pool per replica) exceed 80 GB at every per-replica fraction tried (0.42, 0.32, 0.24) |
| Fun-ASR-Nano (c32) | (single-replica only, mem fraction 0.5; 0.8 OOM-kills at encoder init) | failed | failed | DP replicas at 0.40 die at MPS bring-up; see [#1115](https://github.com/sgl-project/sglang-omni/issues/1115) |

Observations from these runs (measured on the configurations above, not general laws):

1. **`nvidia-smi` SM-util overstated saturation on every family we checked; use deeper signals.**
   In these runs the family drawing 22 percent of TDP (Qwen3-ASR) scaled 2.67x while the one at
   71 percent (MOSS-TD) capped at 1.35-1.70x; DCGM `SMOCC`/`TENSO`/`DRAMA` are device-level counters
   that keep working under MPS and show which engine will contend. Sampling method is in the
   #921 comments linked above.
2. **The two prefill-loop-bound ASR families landed at 2.07x and 2.67x at DP3; the two
   decode-launch-bound TTS families at 1.88x and 1.91x; the three later-measured TTS families
   (Fish, Voxtral, Qwen3-TTS; mixed host/GPU to host-bound) at 2.22x, 2.33x, and roughly
   2.3-3.4x; the GPU-busy family still
   gained 1.35-1.70x across repeats** because its low-occupancy decode kernels leave warp slots
   MPS can fill, at the cost of a large per-replica throughput loss (-43 percent).
3. **Density limits arrived from three directions in practice:** KV sizing (this guide),
   per-replica fixed assets (MOSS-TTS-v1.5 above), and bring-up robustness under MPS (both
   encoder-heavy families we ran: Whisper lost replicas on its first attempt, Fun-ASR could not
   boot at all, #1115).
4. **Plumbing:** pipelines without a mem-fraction target reject `--mem-fraction-static`; inject
   it through a config file instead. The ASR pipelines take
   `runtime_overrides.<stage>.mem_fraction_static` directly; pipelines whose stage factory
   forwards SGLang server args take
   `runtime_overrides.<stage>.server_args_overrides.mem_fraction_static`, where `<stage>` is
   the generation stage name from the pipeline config: `tts_engine` for Fish and Qwen3-TTS,
   `tts_generation` for Voxtral. Clean up leaked MPS daemons
   between runs (`echo quit | nvidia-cuda-mps-control`, remove the pipe directory), and kill the
   spawn stage-worker children before stopping MPS on teardown.

## Limits and next steps

1. **Generality is not fully validated.** Beyond the pinned H100 Higgs case study, we also ran related experiments on H200 and used SGLang to serve Qwen3-4B directly; both lines of work largely confirmed the same-GPU DP gains. Space and time limit how completely we can present those results here, and the measurements are not yet as polished as we would like. We believe same-GPU DP is a promising direction for smaller models on GPUs with ample memory and compute headroom, but the experimental coverage is still incomplete.

2. **KV sizing is hardware- and workload-specific.** The launcher enforces equal per-replica KV capacity through a common `MAX_TOTAL_TOKENS`. A sizing procedure that generalizes across models, runtimes, and GPU configurations still requires further study.

3. **Router and scheduler still need a deeper dive.** Both the router and the SGLang Omni scheduler need further optimization. On the router side, better routing strategies for a colocated pool are clearly required. On the scheduler side, a more ambitious question is whether we can borrow the spirit of LLM prefill–decode (PD) disaggregation: keep one large shared KV cache and let multiple replicas share it. That direction is extremely challenging, and we believe the potential payoff is correspondingly large.

Same-GPU DP with MPS can recover idle GPU time on host- or dispatch-bound serving today, but broader validation and the work above are still unfinished. If this direction interests you, or you have results from other models, GPUs, or workloads that confirm or challenge these findings, we would like to work with you.
